module SimulationModule

using KernelAbstractions: CPU, synchronize
using StaticArrays: SMatrix, SVector
using TimerOutputs: TimerOutput, reset_timer!, print_timer
using ..Boundaries:
    BounceBackBoundary,
    ConductingWallBoundary,
    DomainBoundaries,
    FreeSlipBoundary,
    InsulatingWallBoundary,
    PeriodicBoundary,
    SupersonicInflowBoundary,
    ThermalWallBoundary,
    apply_compressible_macro_bcs!,
    apply_compressible_population_bcs!,
    apply_energy_bcs!,
    apply_magnetic_bcs!,
    apply_population_bcs!,
    apply_transverse_bcs!,
    apply_velocity_bcs!,
    materialize_bcs
using ..Bouzidi:
    apply_obstacle_energy_bcs!,
    apply_obstacle_macro_bcs!,
    apply_obstacle_magnetic_bcs!,
    apply_obstacle_pop_bcs!,
    apply_obstacle_transverse_bcs!,
    build_obstacle_bundle
using ..Collisions:
    AbstractCollisionModel, HRRCollision, collision_tau, needs_grad_u
using ..CompressibleConfig: CompressibleParams
using ..Distributions:
    active_dst, active_src, allocate_state_bundle
using ..Equilibrium:
    compute_energy_flux_and_tensor,
    compute_stress_deviator,
    compute_transverse_flux,
    equilibrium_energy,
    equilibrium_hydro,
    equilibrium_magnetic,
    equilibrium_transverse,
    hermite3_compressible_equilibrium_term
using ..FieldSplitting:
    AbstractBackgroundField, NoBackgroundField, evaluate_B0, has_field_splitting, populate_B0!
using ..Forcing:
    AbstractForcing, AbstractForcingScheme, GuoForcing, NoForcing
using ..Grids: UniformGrid, cell_coord, interior_ranges
using ..LatticeGLM: equilibrium_magnetic_glm
using ..KernelsCompressible:
    compressible_collide_cpu!,
    compressible_collide_ka!,
    compressible_pull_moments_cpu!,
    compressible_pull_moments_ka!,
    compressible_stabilize_cpu!,
    compressible_stabilize_ka!
using ..KernelsHydroCPU:
    _write_pop!,
    _write_scalar!,
    _write_vec!,
    compute_grad_u_cpu!,
    hrr_collide_hydro_cpu!,
    hrr_pull_moments_hydro_cpu!,
    step_hydro_cpu!
using ..KernelsHydroKA:
    compute_grad_u_ka!,
    hrr_collide_hydro_ka!,
    hrr_pull_moments_hydro_ka!,
    step_hydro_ka!
using ..KernelsMHDCPU:
    _write_mag!,
    hrr_collide_mhd_cpu!,
    hrr_pull_moments_mhd_cpu!,
    step_mhd_cpu!
using ..KernelsMHDKA:
    hrr_collide_mhd_ka!,
    hrr_pull_moments_mhd_ka!,
    step_mhd_ka!
using ..Lattices: D1Q3, D1Q3_mag, D2Q5, D2Q9, D3Q7, D3Q19, VelocitySet
using ..TimerUtils: @optional_timeit
using ..TurbulenceLES: AbstractTurbulenceModel, NoTurbulenceModel
using ..Units: LBMUnits
using ..Workspace: create_step_workspace

export Simulation,
    init_fields!,
    step!,
    run_simulation!,
    total_magnetic_field,
    reset_timer!,
    print_timer

"""
    Simulation{D, C, FT, HasMHD, SplitB0, ...}

High-level LBM simulation state bundling grid, compile-time velocity sets, double-buffered
SoA state arrays, collision/forcing/turbulence operators, boundary conditions, background
magnetic field splitting, units, backend, and zero-allocation workspace.
"""
mutable struct Simulation{
        D,
        C,
        FT <: AbstractFloat,
        HasMHD,
        SplitB0,
        Grid,
        Lat,
        LatT,
        LatM,
        State,
        Coll,
        Force,
        Scheme,
        LES,
        BCs,
        Obs,
        BgField,
        UnitsT,
        Backend,
        Work,
        CompParams,
    }
    grid::Grid
    lattice::Lat
    transverse_lattice::LatT
    magnetic_lattice::LatM
    state::State
    collision::Coll
    forcing::Force
    forcing_scheme::Scheme
    les::LES
    bcs::BCs
    obstacles::Obs
    field_splitting::BgField
    tau_g::FT
    inv_mu0::FT
    comp_params::CompParams
    units::UnitsT
    backend::Backend
    work::Work
    use_ka_on_cpu::Bool
    parity::Bool
    t::FT
    step::Int
    dt::FT
    timer::Union{Nothing, TimerOutput}
    metadata::Dict{String, Any}
end

function _default_hydro_lattice(dim::Int, ::Type{FT}) where {FT <: AbstractFloat}
    if dim == 1
        return D1Q3(FT)
    elseif dim == 2
        return D2Q9(FT)
    elseif dim == 3
        return D3Q19(FT)
    else
        throw(ArgumentError("dim must be 1, 2, or 3, got $dim"))
    end
end

function _default_transverse_lattice(dim::Int, lat::VelocitySet, ::Type{FT}) where {FT <: AbstractFloat}
    if dim == 1
        return isapprox(lat.cs2, FT(1 // 3); atol = FT(1.0e-6)) ? D1Q3(FT) : D1Q3_mag(FT; cs2 = Float64(lat.cs2))
    elseif dim == 2
        return isapprox(lat.cs2, FT(1 // 3); atol = FT(1.0e-6)) ? D2Q5(FT) : D2Q5(FT; cs2 = Float64(lat.cs2))
    else
        throw(ArgumentError("Transverse auxiliary lattice undefined for D=$dim"))
    end
end

function _default_magnetic_lattice(dim::Int, ::Type{FT}) where {FT <: AbstractFloat}
    if dim == 1
        return D1Q3_mag(FT)
    elseif dim == 2
        return D2Q5(FT)
    elseif dim == 3
        return D3Q7(FT)
    else
        throw(ArgumentError("dim must be 1, 2, or 3, got $dim"))
    end
end

function Simulation(
        backend = CPU();
        dim::Integer = 2,
        n_comp::Integer = dim,
        N::Union{Integer, Tuple{Vararg{Integer}}} = ntuple(_ -> 16, Int(dim)),
        bounds::Union{Nothing, Tuple{Vararg{Tuple{Real, Real}}}} = nothing,
        dx::Union{Nothing, Real} = nothing,
        lattice::Union{Nothing, VelocitySet} = nothing,
        transverse_lattice::Union{Nothing, VelocitySet} = nothing,
        magnetic_lattice::Union{Nothing, VelocitySet} = nothing,
        collision::Union{Nothing, AbstractCollisionModel} = nothing,
        forcing::AbstractForcing = NoForcing(),
        forcing_scheme::AbstractForcingScheme = GuoForcing(),
        les::AbstractTurbulenceModel = NoTurbulenceModel(),
        bcs::Union{Nothing, DomainBoundaries} = nothing,
        obstacles = (),
        obstacle_mode::Symbol = :bouzidi_linear,
        mhd::Bool = false,
        field_splitting::AbstractBackgroundField = NoBackgroundField(),
        tau_g::Union{Nothing, Real} = nothing,
        mu0::Union{Nothing, Real} = nothing,
        compressible::Bool = false,
        gamma::Real = 1.4,
        prandtl::Real = 0.71,
        R_gas::Union{Nothing, Real} = nothing,
        mu_visc::Union{Nothing, Real} = nothing,
        zeta_visc::Real = 0.0,
        constant_transport::Bool = true,
        cubic_defect::Bool = true,
        shock_sensor::Bool = false,
        glm::Bool = false,
        glm_alpha::Real = 0.08,
        glm_ch::Union{Nothing, Real} = nothing,
        tau_psi::Union{Nothing, Real} = nothing,
        rho_floor::Real = 1.0e-8,
        p_floor::Real = 1.0e-8,
        chi_th::Real = 0.01,
        chi_sat::Real = 0.12,
        c_art_bulk::Real = 0.8,
        c_art_shear::Real = 0.25,
        c_art_kappa::Real = 0.3,
        c_art_eta::Real = 0.2,
        c_hyper::Union{Nothing, Real} = nothing,
        tau_max::Real = 5.0,
        U0::Union{Nothing, Tuple{Vararg{Integer}}, SVector{<:Any, <:Integer}, AbstractVector{<:Integer}} = nothing,
        units::Union{Nothing, LBMUnits} = nothing,
        use_ka_on_cpu::Bool = false,
        enable_timer::Bool = false,
        FT::Type{<:AbstractFloat} = Float64,
        metadata::Dict{String, Any} = Dict{String, Any}(),
    )
    D = Int(dim)
    C = Int(n_comp)
    1 <= D <= C <= 3 || throw(ArgumentError("Must satisfy 1 <= dim <= n_comp <= 3, got D=$D, C=$C"))

    split_b0 = mhd && has_field_splitting(field_splitting)
    lat = lattice === nothing ? _default_hydro_lattice(D, FT) : lattice
    lat_t = C > D ? (transverse_lattice === nothing ? _default_transverse_lattice(D, lat, FT) : transverse_lattice) : lat
    lat_m = mhd ? (magnetic_lattice === nothing ? _default_magnetic_lattice(D, FT) : magnetic_lattice) : lat

    U0_vec = U0 === nothing ? zero(SVector{D, Int}) : begin
            length(U0) == D || throw(ArgumentError("U0 must have length D=$D, got $(length(U0))"))
            SVector{D, Int}(ntuple(d -> Int(U0[d]), D))
        end
    use_glm = mhd && glm
    use_sensor = compressible && shock_sensor

    halo_req = max(lat.halo, lat_t.halo, lat_m.halo) + (compressible ? maximum(abs, U0_vec) : 0)
    N_tup = N isa Integer ? ntuple(_ -> Int(N), D) : NTuple{D, Int}(Int.(N))
    grid = UniformGrid(N_tup; halo = halo_req, bounds = bounds, dx = dx, FT = FT)

    coll = collision === nothing ? HRRCollision(; tau = 0.8, FT = FT) : collision
    bcs_raw = bcs === nothing ? DomainBoundaries(D) : bcs
    bcs_resolved = materialize_bcs(bcs_raw, grid, Val(C), backend)
    if compressible
        for d in 1:D
            if U0_vec[d] != 0
                f_lo = bcs_resolved.faces[2 * d - 1]
                f_hi = bcs_resolved.faces[2 * d]
                wall_u = Union{
                    BounceBackBoundary,
                    ConductingWallBoundary,
                    FreeSlipBoundary,
                    InsulatingWallBoundary,
                    ThermalWallBoundary,
                }
                if f_lo isa wall_u || f_hi isa wall_u
                    throw(
                        ArgumentError(
                            "Nonzero Galilean shift U0[$d]=$(U0_vec[d]) cannot cross a solid/free-slip wall on axis $d; align U0 parallel to walls or use open/periodic faces.",
                        ),
                    )
                end
            end
        end
    end

    tau_f_val = FT(collision_tau(coll))
    tau_g_val = tau_g === nothing ? (units === nothing ? tau_f_val : FT(units.tau_g)) : FT(tau_g)
    tau_g_val > FT(0.5) || throw(ArgumentError("tau_g must be > 0.5, got $tau_g_val"))

    mu0_val = mu0 === nothing ? (units === nothing ? one(FT) : FT(units.mu0_lat)) : FT(mu0)
    mu0_val > zero(FT) || throw(ArgumentError("mu0 must be positive, got $mu0_val"))
    inv_mu0_val = one(FT) / mu0_val

    units_resolved = if units === nothing
        nu_val = lat.cs2 * (tau_f_val - FT(0.5))
        eta_val = lat_m.cs2 * (tau_g_val - FT(0.5))
        LBMUnits(;
            dx = grid.dx,
            dt = FT(1),
            mu0_lat = mu0_val,
            nu_lat = nu_val,
            eta_lat = eta_val,
            tau_f = tau_f_val,
            tau_g = tau_g_val,
            FT = FT,
        )
    else
        units
    end

    periodic_axes = ntuple(d -> bcs_resolved.faces[2 * d - 1] isa PeriodicBoundary, Val(D))
    obs_bundle = build_obstacle_bundle(
        obstacles, grid, lat, lat_t, lat_m, Val(C), mhd, field_splitting, periodic_axes, backend;
        mode = obstacle_mode,
    )
    if obs_bundle !== nothing && any(!=(0), U0_vec)
        throw(ArgumentError("Internal obstacles require U0 == 0; nonzero Galilean shift U0=$U0_vec is incompatible with fixed geometry."))
    end

    cparams = if compressible
        gamma_val = FT(gamma)
        gamma_val > one(FT) || throw(ArgumentError("gamma must be > 1, got $gamma_val"))
        pr_val = FT(prandtl)
        pr_val > zero(FT) || throw(ArgumentError("prandtl must be > 0, got $pr_val"))
        R_val = R_gas === nothing ? lat.cs2 : FT(R_gas)
        R_val > zero(FT) || throw(ArgumentError("R_gas must be > 0, got $R_val"))
        mu_0_val = mu_visc === nothing ? (R_val * (tau_f_val - FT(0.5))) : FT(mu_visc)
        tau_h_val = FT(0.5) + (tau_f_val - FT(0.5)) / pr_val
        sigma_val = coll isa HRRCollision ? FT(coll.sigma) : FT(0.98)
        if tau_psi !== nothing
            FT(tau_psi) > FT(0.5) || throw(ArgumentError("tau_psi must be > 0.5, got $tau_psi"))
        end
        ch_default = (D <= 2 ? FT(0.45) : FT(0.38)) * sqrt(lat_m.cs2)
        ch_val = glm_ch === nothing ? ch_default : FT(glm_ch)
        tau_psi_val = tau_psi === nothing ? zero(FT) : FT(tau_psi)
        d_psi = use_glm ? exp(-FT(glm_alpha) * ch_val) : one(FT)
        c_hyper_val = if c_hyper !== nothing
            v = FT(c_hyper)
            v >= zero(FT) || throw(ArgumentError("c_hyper must be >= 0, got $v"))
            v
        else
            has_supersonic_inflow = any(f -> f isa SupersonicInflowBoundary, bcs_resolved.faces)
            (obs_bundle !== nothing && all(==(0), U0_vec) && has_supersonic_inflow) ? FT(0.25) : zero(FT)
        end
        CompressibleParams{D, C, FT, mhd, split_b0, use_glm, use_sensor}(
            ;
            gamma = gamma_val,
            R_gas = R_val,
            prandtl = pr_val,
            mu_0_visc = mu_0_val,
            zeta_0_visc = FT(zeta_visc),
            tau_f = tau_f_val,
            tau_h = tau_h_val,
            tau_g = tau_g_val,
            tau_psi = tau_psi_val,
            sigma_hrr = sigma_val,
            inv_mu0 = inv_mu0_val,
            rho_floor = FT(rho_floor),
            p_floor = FT(p_floor),
            glm_ch2 = ch_val * ch_val,
            glm_damping = d_psi,
            chi_th = FT(chi_th),
            chi_sat = FT(chi_sat),
            c_art_bulk = FT(c_art_bulk),
            c_art_shear = FT(c_art_shear),
            c_art_kappa = FT(c_art_kappa),
            c_art_eta = FT(c_art_eta),
            c_hyper = c_hyper_val,
            tau_max = FT(tau_max),
            constant_transport = constant_transport,
            cubic_corr = cubic_defect,
            U0 = U0_vec,
        )
    else
        nothing
    end

    state = allocate_state_bundle(
        backend,
        grid,
        lat,
        Val(C);
        lat_trans = C > D ? lat_t : nothing,
        lat_m = mhd ? lat_m : nothing,
        compressible = compressible,
        mhd = mhd,
        field_splitting = split_b0,
        glm = use_glm,
        shock_sensor = use_sensor,
    )
    need_grad = needs_grad_u(coll) || compressible
    work = create_step_workspace(backend, grid, Val(C); need_grad_u = need_grad)
    timer = enable_timer ? TimerOutput() : nothing

    return Simulation{
        D,
        C,
        FT,
        mhd,
        split_b0,
        typeof(grid),
        typeof(lat),
        typeof(lat_t),
        typeof(lat_m),
        typeof(state),
        typeof(coll),
        typeof(forcing),
        typeof(forcing_scheme),
        typeof(les),
        typeof(bcs_resolved),
        typeof(obs_bundle),
        typeof(field_splitting),
        typeof(units_resolved),
        typeof(backend),
        typeof(work),
        typeof(cparams),
    }(
        grid,
        lat,
        lat_t,
        lat_m,
        state,
        coll,
        forcing,
        forcing_scheme,
        les,
        bcs_resolved,
        obs_bundle,
        field_splitting,
        tau_g_val,
        inv_mu0_val,
        cparams,
        units_resolved,
        backend,
        work,
        use_ka_on_cpu,
        false,
        zero(FT),
        0,
        units_resolved.dt,
        timer,
        metadata,
    )
end

@inline function _coerce_vec(val, x::SVector{D, FT}, ::Val{C}, ::Type{FT}) where {D, C, FT}
    if val isa Function
        raw = val(x)
        return raw isa Number ? SVector{C, FT}(ntuple(a -> a == 1 ? FT(raw) : zero(FT), Val(C))) :
            SVector{C, FT}(FT.(raw))
    elseif val isa Real
        return SVector{C, FT}(ntuple(a -> a == 1 ? FT(val) : zero(FT), Val(C)))
    else
        return SVector{C, FT}(FT.(val))
    end
end

"""
    init_fields!(sim::Simulation{D, C, FT, HasMHD, SplitB0};
                 rho=1.0, u=0.0, p=nothing, T=nothing, B=0.0, psi=0.0)

Initialize macroscopic fields, background `B0`, and post-collision equilibrium populations
`(f*, ϕ*, [h*,] g*)` consistently across all grid points (and synchronize boundary ghost halos).
"""
function init_fields!(
        sim::Simulation{D, C, FT, HasMHD, SplitB0};
        rho::Union{Real, Function} = one(FT),
        u::Union{Real, NTuple{C, Real}, SVector{C, <:Real}, AbstractVector{<:Real}, Function} = ntuple(_ -> zero(FT), C),
        p::Union{Nothing, Real, Function} = nothing,
        T::Union{Nothing, Real, Function} = nothing,
        B::Union{Real, NTuple{C, Real}, SVector{C, <:Real}, AbstractVector{<:Real}, Function} = ntuple(_ -> zero(FT), C),
        psi::Union{Real, Function} = zero(FT),
    ) where {D, C, FT, HasMHD, SplitB0}
    grid = sim.grid
    lat = sim.lattice
    lat_t = sim.transverse_lattice
    lat_m = sim.magnetic_lattice
    cparams = sim.comp_params
    is_comp = cparams !== nothing
    f_src = active_src(sim.state.f, sim.parity)
    f_dst = active_dst(sim.state.f, sim.parity)
    fields = sim.state.fields
    Q = length(lat.w)
    Qt = length(lat_t.w)
    Qm = length(lat_m.w)

    if HasMHD && SplitB0
        populate_B0!(fields.B0, grid, sim.field_splitting, Val(C))
    end
    fill!(sim.work.floor_hits, 0)

    is_host = sim.backend isa CPU && f_src isa Array
    f_host = is_host ? f_src : zeros(FT, size(f_src)...)
    rho_host = is_host ? fields.rho : zeros(FT, size(fields.rho)...)
    u_host = is_host ? fields.u : zeros(FT, size(fields.u)...)
    p_host = is_host ? fields.p : zeros(FT, size(fields.p)...)
    T_host = is_comp ? (is_host ? fields.T : zeros(FT, size(fields.T)...)) : zeros(FT, ntuple(_ -> 0, D)...)
    E_host = is_comp ? (is_host ? fields.E_tot : zeros(FT, size(fields.E_tot)...)) : zeros(FT, ntuple(_ -> 0, D)...)
    B_host = HasMHD ? (is_host ? fields.B : zeros(FT, size(fields.B)...)) : zeros(FT, ntuple(_ -> 0, D)..., C)
    has_glm = HasMHD && is_comp && !isempty(fields.psi)
    psi_host = has_glm ? (is_host ? fields.psi : zeros(FT, size(fields.psi)...)) : zeros(FT, ntuple(_ -> 0, D)...)

    phi1_src = (C - D >= 1) ? active_src(sim.state.phi[1], sim.parity) : nothing
    phi1_dst = (C - D >= 1) ? active_dst(sim.state.phi[1], sim.parity) : nothing
    phi2_src = (C - D >= 2) ? active_src(sim.state.phi[2], sim.parity) : nothing
    phi2_dst = (C - D >= 2) ? active_dst(sim.state.phi[2], sim.parity) : nothing
    phi1_host = phi1_src === nothing ? nothing : (is_host ? phi1_src : zeros(FT, size(phi1_src)...))
    phi2_host = phi2_src === nothing ? nothing : (is_host ? phi2_src : zeros(FT, size(phi2_src)...))

    h_src = is_comp ? active_src(sim.state.h, sim.parity) : nothing
    h_dst = is_comp ? active_dst(sim.state.h, sim.parity) : nothing
    h_host = h_src === nothing ? nothing : (is_host ? h_src : zeros(FT, size(h_src)...))

    g_src = HasMHD ? active_src(sim.state.g, sim.parity) : nothing
    g_dst = HasMHD ? active_dst(sim.state.g, sim.parity) : nothing
    g_host = g_src === nothing ? nothing : (is_host ? g_src : zeros(FT, size(g_src)...))

    h_w = grid.halo
    inv_mu0 = sim.inv_mu0
    obs = sim.obstacles
    solid_mask_host = obs === nothing ? nothing : (obs.solid_mask isa Array ? obs.solid_mask : Array(obs.solid_mask))
    for I in CartesianIndices(interior_ranges(grid))
        is_sol = solid_mask_host !== nothing && @inbounds(solid_mask_host[I])
        x = SVector{D, FT}(ntuple(d -> cell_coord(grid, d, I[d] - h_w), Val(D)))
        rho_val = is_sol ? one(FT) : (rho isa Function ? FT(rho(x)) : FT(rho))
        u_val = is_sol ? zero(SVector{C, FT}) : _coerce_vec(u, x, Val(C), FT)
        B_val = (HasMHD && !is_sol) ? _coerce_vec(B, x, Val(C), FT) : zero(SVector{C, FT})
        B0_val = (HasMHD && SplitB0 && !is_sol) ? evaluate_B0(sim.field_splitting, x, Val(C)) : zero(SVector{C, FT})

        u_tilde = is_comp ? (u_val - cparams.U0_ft) : u_val
        p_val, T_val = if is_comp
            if is_sol
                (cparams.R_gas, one(FT))
            elseif p !== nothing
                pv = p isa Function ? FT(p(x)) : FT(p)
                (pv, pv / (rho_val * cparams.R_gas))
            elseif T !== nothing
                tv = T isa Function ? FT(T(x)) : FT(T)
                (rho_val * cparams.R_gas * tv, tv)
            else
                (rho_val * cparams.R_gas, one(FT))
            end
        else
            (is_sol ? lat.cs2 : (p === nothing ? rho_val * lat.cs2 : (p isa Function ? FT(p(x)) : FT(p))), one(FT))
        end

        _write_scalar!(rho_host, I, rho_val)
        _write_scalar!(p_host, I, p_val)
        _write_vec!(u_host, I, u_val)
        if HasMHD
            _write_vec!(B_host, I, B_val)
        end

        pi_dev = compute_stress_deviator(
            rho_val, u_tilde, p_val, B_val, B0_val, inv_mu0, lat.cs2,
            Val(D), Val(HasMHD), Val(SplitB0),
        )
        f_eq = SVector{Q, FT}(
            ntuple(Val(Q)) do i
                base = equilibrium_hydro(lat, i, rho_val, u_tilde, pi_dev, Val(false))
                if is_comp && D > 1
                    @inbounds base + lat.w[i] * hermite3_compressible_equilibrium_term(lat, i, rho_val, u_tilde, p_val)
                else
                    base
                end
            end,
        )
        _write_pop!(f_host, I, f_eq)

        if is_comp && h_host !== nothing
            B_tot = B_val + B0_val
            u_sq_tilde = zero(FT)
            u_sq_lab = zero(FT)
            b_sq_evol = zero(FT)
            b_sq_tot = zero(FT)
            @inbounds for a in 1:C
                u_sq_tilde += u_tilde[a] * u_tilde[a]
                u_sq_lab += u_val[a] * u_val[a]
                if HasMHD
                    b_sq_evol += B_val[a] * B_val[a]
                    b_sq_tot += B_tot[a] * B_tot[a]
                end
            end
            e_mag_evol = HasMHD ? FT(0.5) * inv_mu0 * b_sq_evol : zero(FT)
            e_mag_tot = HasMHD ? FT(0.5) * inv_mu0 * b_sq_tot : zero(FT)
            E_tilde = p_val / (cparams.gamma - one(FT)) + FT(0.5) * rho_val * u_sq_tilde +
                (SplitB0 ? e_mag_evol : e_mag_tot)
            E_lab = p_val / (cparams.gamma - one(FT)) + FT(0.5) * rho_val * u_sq_lab + e_mag_tot
            _write_scalar!(T_host, I, T_val)
            _write_scalar!(E_host, I, E_lab)
            q_E, R_E_dev = compute_energy_flux_and_tensor(
                E_tilde, rho_val, u_tilde, p_val, SplitB0 ? B_val : B_tot, B0_val,
                inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0),
            )
            h_eq = SVector{Q, FT}(
                ntuple(i -> equilibrium_energy(lat, i, E_tilde, q_E, R_E_dev), Val(Q)),
            )
            _write_pop!(h_host, I, h_eq)
        end

        if C - D >= 1 && phi1_host !== nothing
            a = D + 1
            flux1 = compute_transverse_flux(
                rho_val, u_tilde[a], u_tilde, B_val[a], B_val, B0_val[a], B0_val,
                inv_mu0, Val(D), Val(HasMHD), Val(SplitB0),
            )
            phi1_eq = SVector{Qt, FT}(
                ntuple(k -> equilibrium_transverse(lat_t, k, rho_val * u_tilde[a], flux1), Val(Qt)),
            )
            _write_pop!(phi1_host, I, phi1_eq)
        end
        if C - D >= 2 && phi2_host !== nothing
            a = D + 2
            flux2 = compute_transverse_flux(
                rho_val, u_tilde[a], u_tilde, B_val[a], B_val, B0_val[a], B0_val,
                inv_mu0, Val(D), Val(HasMHD), Val(SplitB0),
            )
            phi2_eq = SVector{Qt, FT}(
                ntuple(k -> equilibrium_transverse(lat_t, k, rho_val * u_tilde[a], flux2), Val(Qt)),
            )
            _write_pop!(phi2_host, I, phi2_eq)
        end
        if HasMHD && g_host !== nothing
            B_tot = B_val + B0_val
            if has_glm
                psi_val = is_sol ? zero(FT) : (psi isa Function ? FT(psi(x)) : FT(psi))
                _write_scalar!(psi_host, I, psi_val)
                g_eq_vecs = ntuple(
                    k -> equilibrium_magnetic_glm(
                        lat_m, k, u_tilde, B_val, B_tot, psi_val, cparams.glm_ch2, cparams.U0_ft, Val(C + 1),
                    ),
                    Val(Qm),
                )
                g_mat = SMatrix{Qm, C + 1, FT, Qm * (C + 1)}(
                    ntuple(Val(Qm * (C + 1))) do idx
                        k = mod1(idx, Qm)
                        a = fld1(idx, Qm)
                        @inbounds g_eq_vecs[k][a]
                    end,
                )
                _write_mag!(g_host, I, g_mat)
            else
                g_eq_vecs = ntuple(k -> equilibrium_magnetic(lat_m, k, u_tilde, B_val, B_tot), Val(Qm))
                g_mat = SMatrix{Qm, C, FT, Qm * C}(
                    ntuple(Val(Qm * C)) do idx
                        k = mod1(idx, Qm)
                        a = fld1(idx, Qm)
                        @inbounds g_eq_vecs[k][a]
                    end,
                )
                _write_mag!(g_host, I, g_mat)
            end
        end
    end

    if !is_host
        copyto!(f_src, f_host)
        copyto!(fields.rho, rho_host)
        copyto!(fields.u, u_host)
        copyto!(fields.p, p_host)
        if is_comp
            copyto!(fields.T, T_host)
            copyto!(fields.E_tot, E_host)
            h_src !== nothing && copyto!(h_src, h_host)
        end
        HasMHD && copyto!(fields.B, B_host)
        has_glm && copyto!(fields.psi, psi_host)
        phi1_src !== nothing && copyto!(phi1_src, phi1_host)
        phi2_src !== nothing && copyto!(phi2_src, phi2_host)
        g_src !== nothing && copyto!(g_src, g_host)
    end

    copyto!(f_dst, f_src)
    h_src !== nothing && copyto!(h_dst, h_src)
    phi1_src !== nothing && copyto!(phi1_dst, phi1_src)
    phi2_src !== nothing && copyto!(phi2_dst, phi2_src)
    g_src !== nothing && copyto!(g_dst, g_src)

    if is_comp
        apply_compressible_population_bcs!(
            f_src, fields.rho, fields.u, fields.p, grid, lat, sim.bcs, cparams, Val(C), sim.backend;
            use_ka = sim.use_ka_on_cpu,
        )
    else
        apply_population_bcs!(
            f_src, fields.rho, fields.u, grid, lat, sim.bcs, Val(C), sim.backend; use_ka = sim.use_ka_on_cpu
        )
    end
    if C - D >= 1 && phi1_src !== nothing
        apply_transverse_bcs!(
            phi1_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t, sim.bcs,
            D + 1, Val(C), Val(HasMHD), Val(SplitB0), sim.backend;
            use_ka = sim.use_ka_on_cpu,
            u_shift = is_comp ? cparams.U0_ft : zero(SVector{C, FT}),
        )
    end
    if C - D >= 2 && phi2_src !== nothing
        apply_transverse_bcs!(
            phi2_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t, sim.bcs,
            D + 2, Val(C), Val(HasMHD), Val(SplitB0), sim.backend;
            use_ka = sim.use_ka_on_cpu,
            u_shift = is_comp ? cparams.U0_ft : zero(SVector{C, FT}),
        )
    end
    if is_comp && h_src !== nothing
        apply_energy_bcs!(
            h_src, fields.rho, fields.u, fields.p, fields.B, fields.B0,
            grid, lat, sim.bcs, cparams, Val(C), sim.backend; use_ka = sim.use_ka_on_cpu,
        )
    end
    if HasMHD && g_src !== nothing
        apply_magnetic_bcs!(
            g_src, grid, lat_m, sim.bcs, Val(C), sim.backend;
            use_ka = sim.use_ka_on_cpu,
            ch2 = is_comp ? cparams.glm_ch2 : lat_m.cs2,
            u_shift = is_comp ? cparams.U0_ft : zero(SVector{C, FT}),
        )
    end
    if is_comp
        apply_compressible_macro_bcs!(
            fields.rho, fields.u, fields.p, fields.T, fields.B, fields.psi,
            grid, sim.bcs, cparams, Val(C), sim.backend; use_ka = sim.use_ka_on_cpu,
        )
    else
        apply_velocity_bcs!(fields.u, grid, sim.bcs, Val(C), sim.backend; use_ka = sim.use_ka_on_cpu)
    end
    if obs !== nothing
        apply_obstacle_macro_bcs!(
            fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
            obs, Val(C), Val(HasMHD), Val(is_comp), sim.backend; use_ka = sim.use_ka_on_cpu,
        )
        apply_obstacle_pop_bcs!(f_src, fields.rho, lat, obs, sim.backend; use_ka = sim.use_ka_on_cpu)
        if C - D >= 1 && phi1_src !== nothing
            apply_obstacle_transverse_bcs!(
                phi1_src, fields.rho, lat_t, obs, D + 1, sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
        if C - D >= 2 && phi2_src !== nothing
            apply_obstacle_transverse_bcs!(
                phi2_src, fields.rho, lat_t, obs, D + 2, sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
        if is_comp && h_src !== nothing
            apply_obstacle_energy_bcs!(
                h_src, fields.p, fields.B, fields.B0, lat, cparams, obs, sim.backend;
                use_ka = sim.use_ka_on_cpu,
            )
        end
        if HasMHD && g_src !== nothing
            apply_obstacle_magnetic_bcs!(
                g_src, lat_m, obs, Val(C), sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
    end
    return sim
end

function _step_compressible!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    grid = sim.grid
    lat = sim.lattice
    lat_t = sim.transverse_lattice
    lat_m = sim.magnetic_lattice
    cparams = sim.comp_params
    obs = sim.obstacles
    solid_mask = obs === nothing ? nothing : obs.solid_mask
    f_src = active_src(sim.state.f, sim.parity)
    f_dst = active_dst(sim.state.f, sim.parity)
    h_src = active_src(sim.state.h, sim.parity)
    h_dst = active_dst(sim.state.h, sim.parity)
    fields = sim.state.fields
    use_cpu_fast = !sim.use_ka_on_cpu && sim.backend isa CPU && f_src isa Array
    vc = Val(C)
    vmhd = Val(HasMHD)
    vsplit = Val(SplitB0)
    inv_mu0 = sim.inv_mu0

    phi1_dst, phi1_src, phi2_dst, phi2_src = if C - D == 0
        (nothing, nothing, nothing, nothing)
    elseif C - D == 1
        (active_dst(sim.state.phi[1], sim.parity), active_src(sim.state.phi[1], sim.parity), nothing, nothing)
    else
        (
            active_dst(sim.state.phi[1], sim.parity),
            active_src(sim.state.phi[1], sim.parity),
            active_dst(sim.state.phi[2], sim.parity),
            active_src(sim.state.phi[2], sim.parity),
        )
    end
    g_dst = HasMHD ? active_dst(sim.state.g, sim.parity) : nothing
    g_src = HasMHD ? active_src(sim.state.g, sim.parity) : nothing

    @optional_timeit sim.timer "comp_bcs" begin
        apply_compressible_population_bcs!(
            f_src, fields.rho, fields.u, fields.p, grid, lat, sim.bcs, cparams, vc, sim.backend;
            use_ka = sim.use_ka_on_cpu,
        )
        if C - D >= 1 && phi1_src !== nothing
            apply_transverse_bcs!(
                phi1_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t,
                sim.bcs, D + 1, vc, vmhd, vsplit, sim.backend;
                use_ka = sim.use_ka_on_cpu, u_shift = cparams.U0_ft,
            )
        end
        if C - D >= 2 && phi2_src !== nothing
            apply_transverse_bcs!(
                phi2_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t,
                sim.bcs, D + 2, vc, vmhd, vsplit, sim.backend;
                use_ka = sim.use_ka_on_cpu, u_shift = cparams.U0_ft,
            )
        end
        apply_energy_bcs!(
            h_src, fields.rho, fields.u, fields.p, fields.B, fields.B0,
            grid, lat, sim.bcs, cparams, vc, sim.backend; use_ka = sim.use_ka_on_cpu,
        )
        if HasMHD && g_src !== nothing
            apply_magnetic_bcs!(
                g_src, grid, lat_m, sim.bcs, vc, sim.backend;
                use_ka = sim.use_ka_on_cpu, ch2 = cparams.glm_ch2, u_shift = cparams.U0_ft,
            )
        end
        if obs !== nothing
            apply_obstacle_pop_bcs!(f_src, fields.rho, lat, obs, sim.backend; use_ka = sim.use_ka_on_cpu)
            if C - D >= 1 && phi1_src !== nothing
                apply_obstacle_transverse_bcs!(
                    phi1_src, fields.rho, lat_t, obs, D + 1, sim.backend; use_ka = sim.use_ka_on_cpu,
                )
            end
            if C - D >= 2 && phi2_src !== nothing
                apply_obstacle_transverse_bcs!(
                    phi2_src, fields.rho, lat_t, obs, D + 2, sim.backend; use_ka = sim.use_ka_on_cpu,
                )
            end
            apply_obstacle_energy_bcs!(
                h_src, fields.p, fields.B, fields.B0, lat, cparams, obs, sim.backend;
                use_ka = sim.use_ka_on_cpu,
            )
            if HasMHD && g_src !== nothing
                apply_obstacle_magnetic_bcs!(
                    g_src, lat_m, obs, vc, sim.backend; use_ka = sim.use_ka_on_cpu,
                )
            end
        end
    end

    @optional_timeit sim.timer "comp_pull_moments" begin
        if use_cpu_fast
            compressible_pull_moments_cpu!(
                f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, g_dst, g_src,
                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.B0,
                fields.psi, sim.work.floor_hits, grid, lat, lat_t, lat_m, cparams, sim.forcing, vc,
                solid_mask,
            )
        else
            compressible_pull_moments_ka!(
                sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src,
                g_dst, g_src, fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B,
                fields.B0, fields.psi, sim.work.floor_hits, grid, lat, lat_t, lat_m, cparams,
                sim.forcing, vc, solid_mask,
            )
        end
    end

    @optional_timeit sim.timer "comp_macro_bcs" begin
        apply_compressible_macro_bcs!(
            fields.rho, fields.u, fields.p, fields.T, fields.B, fields.psi,
            grid, sim.bcs, cparams, vc, sim.backend; use_ka = sim.use_ka_on_cpu,
        )
        if obs !== nothing
            apply_obstacle_macro_bcs!(
                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                obs, vc, vmhd, Val(true), sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
    end

    @optional_timeit sim.timer "comp_collide" begin
        if cparams.c_hyper > zero(FT)
            if use_cpu_fast
                compressible_collide_cpu!(
                    f_src, f_dst, phi1_dst, phi2_dst, h_src, h_dst, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask,
                )
                compressible_stabilize_cpu!(
                    f_dst, f_src, h_dst, h_src, fields.shock_sensor,
                    grid, lat, cparams, solid_mask,
                )
            else
                compressible_collide_ka!(
                    sim.backend, f_src, f_dst, phi1_dst, phi2_dst, h_src, h_dst, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask,
                )
                compressible_stabilize_ka!(
                    sim.backend, f_dst, f_src, h_dst, h_src, fields.shock_sensor,
                    grid, lat, cparams, solid_mask,
                )
            end
        else
            if use_cpu_fast
                compressible_collide_cpu!(
                    f_dst, f_dst, phi1_dst, phi2_dst, h_dst, h_dst, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask,
                )
            else
                compressible_collide_ka!(
                    sim.backend, f_dst, f_dst, phi1_dst, phi2_dst, h_dst, h_dst, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask,
                )
            end
        end
    end
    return nothing
end

"""
    step!(sim::Simulation{D, C, FT, HasMHD, SplitB0})

Advance the simulation by one lattice time step `Δt_lat = 1` (`sim.dt` in physical time).
"""
function step!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    if sim.comp_params !== nothing
        _step_compressible!(sim)
        if !(sim.backend isa CPU)
            synchronize(sim.backend)
        end
        sim.parity = !sim.parity
        sim.step += 1
        sim.t += sim.dt
        return sim
    end

    grid = sim.grid
    lat = sim.lattice
    obs = sim.obstacles
    solid_mask = obs === nothing ? nothing : obs.solid_mask
    f_src = active_src(sim.state.f, sim.parity)
    f_dst = active_dst(sim.state.f, sim.parity)
    fields = sim.state.fields
    use_cpu_fast = !sim.use_ka_on_cpu && sim.backend isa CPU && f_src isa Array
    vc = Val(C)

    @optional_timeit sim.timer "bcs" begin
        apply_population_bcs!(
            f_src, fields.rho, fields.u, grid, lat, sim.bcs, vc, sim.backend;
            use_ka = sim.use_ka_on_cpu,
        )
        if obs !== nothing
            apply_obstacle_pop_bcs!(
                f_src, fields.rho, lat, obs, sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
    end

    if !HasMHD && C == D
        if sim.collision isa HRRCollision
            @optional_timeit sim.timer "hrr_pull_moments" begin
                if use_cpu_fast
                    hrr_pull_moments_hydro_cpu!(
                        f_dst, f_src, fields.rho, fields.u, fields.p, grid, lat, sim.forcing, vc,
                        solid_mask,
                    )
                else
                    hrr_pull_moments_hydro_ka!(
                        sim.backend, f_dst, f_src, fields.rho, fields.u, fields.p, grid, lat, sim.forcing, vc,
                        solid_mask,
                    )
                end
            end
            @optional_timeit sim.timer "hrr_grad_u" begin
                apply_velocity_bcs!(
                    fields.u, grid, sim.bcs, vc, sim.backend; use_ka = sim.use_ka_on_cpu
                )
                if obs !== nothing
                    apply_obstacle_macro_bcs!(
                        fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                        obs, vc, Val(false), Val(false), sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
                if use_cpu_fast
                    compute_grad_u_cpu!(sim.work.grad_u, fields.u, grid, vc, solid_mask)
                else
                    compute_grad_u_ka!(sim.backend, sim.work.grad_u, fields.u, grid, vc, solid_mask)
                end
            end
            @optional_timeit sim.timer "hrr_collide" begin
                if use_cpu_fast
                    hrr_collide_hydro_cpu!(
                        f_dst, fields.rho, fields.u, fields.p, sim.work.grad_u,
                        grid, lat, sim.collision, sim.forcing, sim.forcing_scheme, sim.les, vc,
                        solid_mask,
                    )
                else
                    hrr_collide_hydro_ka!(
                        sim.backend, f_dst, fields.rho, fields.u, fields.p, sim.work.grad_u,
                        grid, lat, sim.collision, sim.forcing, sim.forcing_scheme, sim.les, vc,
                        solid_mask,
                    )
                end
            end
        else
            @optional_timeit sim.timer "pull_collide" begin
                if use_cpu_fast
                    step_hydro_cpu!(
                        f_dst, f_src, fields.rho, fields.u, fields.p,
                        grid, lat, sim.collision, sim.forcing, sim.forcing_scheme, sim.les, vc,
                        solid_mask,
                    )
                else
                    step_hydro_ka!(
                        sim.backend, f_dst, f_src, fields.rho, fields.u, fields.p,
                        grid, lat, sim.collision, sim.forcing, sim.forcing_scheme, sim.les, vc,
                        solid_mask,
                    )
                end
            end
        end
    else
        lat_t = sim.transverse_lattice
        lat_m = sim.magnetic_lattice
        vmhd = Val(HasMHD)
        vsplit = Val(SplitB0)
        inv_mu0 = sim.inv_mu0
        tau_g = sim.tau_g

        phi1_dst, phi1_src, phi2_dst, phi2_src = if C - D == 0
            (nothing, nothing, nothing, nothing)
        elseif C - D == 1
            (active_dst(sim.state.phi[1], sim.parity), active_src(sim.state.phi[1], sim.parity), nothing, nothing)
        else
            (
                active_dst(sim.state.phi[1], sim.parity),
                active_src(sim.state.phi[1], sim.parity),
                active_dst(sim.state.phi[2], sim.parity),
                active_src(sim.state.phi[2], sim.parity),
            )
        end
        g_dst = HasMHD ? active_dst(sim.state.g, sim.parity) : nothing
        g_src = HasMHD ? active_src(sim.state.g, sim.parity) : nothing

        @optional_timeit sim.timer "mhd_bcs" begin
            if C - D >= 1 && phi1_src !== nothing
                apply_transverse_bcs!(
                    phi1_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t,
                    sim.bcs, D + 1, vc, vmhd, vsplit, sim.backend; use_ka = sim.use_ka_on_cpu,
                )
            end
            if C - D >= 2 && phi2_src !== nothing
                apply_transverse_bcs!(
                    phi2_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t,
                    sim.bcs, D + 2, vc, vmhd, vsplit, sim.backend; use_ka = sim.use_ka_on_cpu,
                )
            end
            if HasMHD && g_src !== nothing
                apply_magnetic_bcs!(
                    g_src, grid, lat_m, sim.bcs, vc, sim.backend; use_ka = sim.use_ka_on_cpu
                )
            end
            if obs !== nothing
                if C - D >= 1 && phi1_src !== nothing
                    apply_obstacle_transverse_bcs!(
                        phi1_src, fields.rho, lat_t, obs, D + 1, sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
                if C - D >= 2 && phi2_src !== nothing
                    apply_obstacle_transverse_bcs!(
                        phi2_src, fields.rho, lat_t, obs, D + 2, sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
                if HasMHD && g_src !== nothing
                    apply_obstacle_magnetic_bcs!(
                        g_src, lat_m, obs, vc, sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
            end
        end

        if sim.collision isa HRRCollision
            @optional_timeit sim.timer "hrr_pull_moments_mhd" begin
                if use_cpu_fast
                    hrr_pull_moments_mhd_cpu!(
                        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                        fields.rho, fields.u, fields.p, fields.B,
                        grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask,
                    )
                else
                    hrr_pull_moments_mhd_ka!(
                        sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                        fields.rho, fields.u, fields.p, fields.B,
                        grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask,
                    )
                end
            end
            @optional_timeit sim.timer "hrr_grad_u" begin
                apply_velocity_bcs!(
                    fields.u, grid, sim.bcs, vc, sim.backend; use_ka = sim.use_ka_on_cpu
                )
                if obs !== nothing
                    apply_obstacle_macro_bcs!(
                        fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                        obs, vc, vmhd, Val(false), sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
                if use_cpu_fast
                    compute_grad_u_cpu!(sim.work.grad_u, fields.u, grid, vc, solid_mask)
                else
                    compute_grad_u_ka!(sim.backend, sim.work.grad_u, fields.u, grid, vc, solid_mask)
                end
            end
            @optional_timeit sim.timer "hrr_collide_mhd" begin
                if use_cpu_fast
                    hrr_collide_mhd_cpu!(
                        f_dst, phi1_dst, phi2_dst, g_dst,
                        fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                        grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                        sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask,
                    )
                else
                    hrr_collide_mhd_ka!(
                        sim.backend, f_dst, phi1_dst, phi2_dst, g_dst,
                        fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                        grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                        sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask,
                    )
                end
            end
        else
            @optional_timeit sim.timer "pull_collide_mhd" begin
                if use_cpu_fast
                    step_mhd_cpu!(
                        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                        fields.rho, fields.u, fields.p, fields.B, fields.B0,
                        grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                        sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask,
                    )
                else
                    step_mhd_ka!(
                        sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                        fields.rho, fields.u, fields.p, fields.B, fields.B0,
                        grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                        sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask,
                    )
                end
            end
        end
    end

    if !(sim.backend isa CPU)
        synchronize(sim.backend)
    end

    sim.parity = !sim.parity
    sim.step += 1
    sim.t += sim.dt
    return sim
end

"""
    total_magnetic_field(sim::Simulation) -> Array{FT}

Return total magnetic field `B_tot = B₀ + B₁` (or `B` when no splitting is active) as a host `Array`.
"""
function total_magnetic_field(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    HasMHD || throw(ArgumentError("Simulation does not have MHD enabled"))
    return SplitB0 ? (Array(sim.state.fields.B) .+ Array(sim.state.fields.B0)) : copy(Array(sim.state.fields.B))
end

"""
    run_simulation!(sim::Simulation; nsteps=nothing, t_end=nothing, callbacks=())

Run the simulation for `nsteps` lattice steps or until `sim.t >= t_end`.
"""
function run_simulation!(
        sim::Simulation; nsteps::Union{Nothing, Integer} = nothing, t_end::Union{Nothing, Real} = nothing, callbacks = ()
    )
    nsteps !== nothing || t_end !== nothing || throw(ArgumentError("Specify nsteps or t_end"))
    n_target = nsteps === nothing ? typemax(Int) : Int(nsteps)
    t_target = t_end === nothing ? typemax(sim.t) : typeof(sim.t)(t_end)

    count = 0
    while count < n_target && sim.t < t_target
        step!(sim)
        count += 1
        for cb in callbacks
            cb(sim)
        end
    end
    return sim
end

function Base.show(io::IO, sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    n_obs = sim.obstacles === nothing ? 0 : length(sim.obstacles.obstacles)
    comp_flag = sim.comp_params !== nothing
    print(
        io,
        "Simulation($(D)D$(C)C, $FT, N=$(sim.grid.N), comp=$comp_flag, mhd=$HasMHD, splitB0=$SplitB0, obs=$n_obs, step=$(sim.step), t=$(sim.t))",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    n_obs = sim.obstacles === nothing ? 0 : length(sim.obstacles.obstacles)
    comp_flag = sim.comp_params !== nothing
    print(
        io,
        "Simulation{$(D)D$(C)C, $FT}(N=$(sim.grid.N), compressible=$comp_flag, mhd=$HasMHD, split_b0=$SplitB0, obstacles=$n_obs, step=$(sim.step), t=$(sim.t))",
    )
    return nothing
end

end # module SimulationModule
