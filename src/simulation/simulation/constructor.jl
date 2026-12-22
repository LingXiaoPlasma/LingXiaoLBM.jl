"""
    DistributedSimContext{D, FT, Part, Ex, Comm}

Concretely typed distributed execution context attached to `Simulation.dist` when
constructed with an MPI or `SimulatedMPIComm` communicator.
"""
struct DistributedSimContext{D, FT <: AbstractFloat, Part <: CartesianPartition{D, FT}, Ex, Comm}
    partition::Part
    exchange::Ex
    comm::Comm
    stabilize_bounds::NTuple{D, Tuple{Int, Int}}
end

"""
    Simulation{D, C, FT, HasMHD, SplitB0, ...}

High-level LBM simulation state bundling grid, compile-time velocity sets, double-buffered
SoA state arrays, collision/forcing/turbulence operators, boundary conditions, background
magnetic field splitting, units, backend, zero-allocation workspace, compressible config,
and optional distributed context (`dist`).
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
        Source,
        LES,
        BCs,
        Obs,
        BgField,
        UnitsT,
        Backend,
        Work,
        CompParams,
        Dist,
        Iono,
        Fine,
    } <: AbstractPlasmaSimulation
    grid::Grid
    lattice::Lat
    transverse_lattice::LatT
    magnetic_lattice::LatM
    state::State
    collision::Coll
    forcing::Force
    forcing_scheme::Scheme
    source::Source
    les::LES
    bcs::BCs
    obstacles::Obs
    field_splitting::BgField
    tau_g::FT
    inv_mu0::FT
    hall_di::FT
    tau_psi::FT
    glm_ch2::FT
    glm_damping::FT
    comp_params::CompParams
    units::UnitsT
    backend::Backend
    work::Work
    dist::Dist
    ionosphere::Iono
    fine::Fine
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

function _default_vectorial_lattice(dim::Int, ::Type{FT}) where {FT <: AbstractFloat}
    if dim == 1
        return D1Q3_mag(FT; cs2 = 4 // 5)
    elseif dim == 2
        return D2Q5(FT; cs2 = 9 // 20)
    elseif dim == 3
        return D3Q7(FT; cs2 = 3 // 10)
    else
        throw(ArgumentError("dim must be 1, 2, or 3, got $dim"))
    end
end

@inline function _has_obstacles(obstacles)
    if obstacles === nothing
        return false
    elseif obstacles isa UnionObstacle
        return !isempty(obstacles.obstacles)
    elseif obstacles isa AbstractObstacle
        return true
    else
        return !isempty(obstacles)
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
        source::AbstractSourceModel = NoSource(),
        les::AbstractTurbulenceModel = NoTurbulenceModel(),
        bcs::Union{Nothing, DomainBoundaries} = nothing,
        obstacles = (),
        obstacle_mode::Symbol = :bouzidi_linear,
        ionosphere = nothing,
        refinement::Union{Nothing, NestedRefinementConfig} = nothing,
        mhd::Bool = false,
        field_splitting::AbstractBackgroundField = NoBackgroundField(),
        tau_g::Union{Nothing, Real} = nothing,
        mu0::Union{Nothing, Real} = nothing,
        hall_di::Real = 0.0,
        compressible::Bool = false,
        compressible_scheme::Symbol = :hermite,
        boris_cA::Union{Nothing, Real} = nothing,
        tau_v::Real = 0.502,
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
        c_hyper_B::Real = 0.0,
        c_filter::Union{Nothing, Real} = nothing,
        tau_max::Real = 5.0,
        U0::Union{Nothing, Tuple{Vararg{Integer}}, SVector{<:Any, <:Integer}, AbstractVector{<:Integer}} = nothing,
        units::Union{Nothing, LBMUnits} = nothing,
        comm = nothing,
        procs::Union{Nothing, Tuple{Vararg{Integer}}} = nothing,
        partition::Union{Nothing, CartesianPartition} = nothing,
        gpu_aware_mpi::Union{Bool, Symbol} = false,
        use_ka_on_cpu::Bool = false,
        enable_timer::Bool = false,
        FT::Type{<:AbstractFloat} = Float64,
        metadata::Dict{String, Any} = Dict{String, Any}(),
        _dt_scale::Real = 1.0,
        _is_nested_child::Bool = false,
    )
    D = Int(dim)
    C = Int(n_comp)
    1 <= D <= C <= 3 || throw(ArgumentError("Must satisfy 1 <= dim <= n_comp <= 3, got D=$D, C=$C"))

    split_b0 = mhd && has_field_splitting(field_splitting)
    compressible_scheme in (:hermite, :vectorial) || throw(
        ArgumentError("compressible_scheme must be :hermite or :vectorial, got $(repr(compressible_scheme))"),
    )
    (!compressible && compressible_scheme !== :hermite) && throw(
        ArgumentError("compressible_scheme=:vectorial requires compressible=true"),
    )
    is_vec = compressible && compressible_scheme === :vectorial
    tau_v_val = FT(tau_v)
    tau_v_val > FT(0.5) || throw(ArgumentError("tau_v must be > 0.5, got $tau_v_val"))
    tau_v_val <= FT(tau_max) || throw(ArgumentError("tau_v ($tau_v_val) must be <= tau_max ($tau_max)"))
    if compressible
        forcing_scheme isa GuoForcing || throw(
            ArgumentError("compressible=true supports GuoForcing() only, got $(typeof(forcing_scheme))"),
        )
    end
    if is_vec
        les isa NoTurbulenceModel || throw(
            ArgumentError("compressible_scheme=:vectorial does not support subgrid LES ($(typeof(les))); use NoTurbulenceModel()"),
        )
    end
    boris_inv_cA2_val = if boris_cA !== nothing
        (compressible && compressible_scheme === :vectorial && mhd) || throw(
            ArgumentError("boris_cA requires compressible=true, compressible_scheme=:vectorial, and mhd=true"),
        )
        cA_val = FT(boris_cA)
        cA_val > zero(FT) || throw(ArgumentError("boris_cA must be > 0, got $cA_val"))
        one(FT) / (cA_val * cA_val)
    else
        zero(FT)
    end
    hall_di_val = FT(hall_di)
    hall_di_val >= zero(FT) || throw(ArgumentError("hall_di must be >= 0, got $hall_di_val"))
    if hall_di_val > zero(FT)
        mhd || throw(ArgumentError("hall_di > 0 requires mhd = true"))
        C == 3 || throw(ArgumentError("hall_di > 0 requires n_comp == 3 (1D3C, 2D3C, or 3D3C) to represent out-of-plane Hall currents and quadrupolar B_z"))
    end
    lat = lattice === nothing ? (is_vec ? _default_vectorial_lattice(D, FT) : _default_hydro_lattice(D, FT)) : lattice
    lat_t = (C > D && !is_vec) ? (transverse_lattice === nothing ? _default_transverse_lattice(D, lat, FT) : transverse_lattice) : lat
    lat_m = mhd ? (magnetic_lattice === nothing ? (is_vec ? _default_vectorial_lattice(D, FT) : _default_magnetic_lattice(D, FT)) : magnetic_lattice) : lat

    U0_vec = U0 === nothing ? zero(SVector{D, Int}) : begin
            length(U0) == D || throw(ArgumentError("U0 must have length D=$D, got $(length(U0))"))
            SVector{D, Int}(ntuple(d -> Int(U0[d]), D))
        end
    if is_vec && mhd && any(!=(0), U0_vec)
        throw(
            ArgumentError(
                "Nonzero Galilean shift U0 with compressible_scheme=:vectorial is supported for hydrodynamic runs (mhd=false) only; integer |U0| >= 1 exceeds the 1-hop Dellar magnetic subcharacteristic speed.",
            ),
        )
    end
    use_glm = mhd && glm
    use_sensor = compressible && shock_sensor

    bcs_raw = bcs === nothing ? DomainBoundaries(D) : bcs
    _validate_periodic_pairs(bcs_raw)
    global_periodic = ntuple(d -> bcs_raw.faces[2 * d - 1] isa PeriodicBoundary, Val(D))

    is_dist = (comm !== nothing || partition !== nothing)
    nr = is_dist ? (partition !== nothing ? partition.n_ranks : comm_size(comm)) : 1
    if is_dist && comm !== nothing && partition !== nothing
        (partition.n_ranks == comm_size(comm) && partition.rank == comm_rank(comm)) ||
            throw(ArgumentError("Provided partition (rank=$(partition.rank), n_ranks=$(partition.n_ranks)) does not match comm"))
    end

    halo_req = max(lat.halo, lat_t.halo, lat_m.halo) + (compressible ? maximum(abs, U0_vec) : 0)
    if (is_dist && nr > 1 && (_has_obstacles(obstacles) || refinement !== nothing)) || ionosphere !== nothing
        halo_req = max(halo_req, 2)
    end
    N_tup = N isa Integer ? ntuple(_ -> Int(N), D) : NTuple{D, Int}(Int.(N))

    if compressible
        for d in 1:D
            if U0_vec[d] != 0
                f_lo = bcs_raw.faces[2 * d - 1]
                f_hi = bcs_raw.faces[2 * d]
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
    if is_vec && any(!=(0), U0_vec)
        for f in bcs_raw.faces
            if !(f isa Union{PeriodicBoundary, FreeSlipBoundary, SupersonicInflowBoundary, ExtrapolationOutflowBoundary})
                throw(
                    ArgumentError(
                        "Nonzero Galilean shift U0 with compressible_scheme=:vectorial requires PeriodicBoundary, FreeSlipBoundary, SupersonicInflowBoundary, or ExtrapolationOutflowBoundary faces; got $(typeof(f))",
                    ),
                )
            end
        end
    end

    part = if is_dist
        if partition !== nothing
            partition isa CartesianPartition{D, FT} ||
                throw(ArgumentError("Provided partition type $(typeof(partition)) incompatible with dim=$D, FT=$FT"))
            partition.local_grid.halo >= halo_req ||
                throw(ArgumentError("Provided partition halo $(partition.local_grid.halo) < required halo $halo_req"))
            partition
        else
            procs_or_nr = if procs === nothing
                nr
            else
                length(procs) == D || throw(ArgumentError("procs must have length D=$D, got $(length(procs))"))
                prod(Int.(procs)) == nr ||
                    throw(ArgumentError("prod(procs)=$(prod(procs)) must equal comm_size=$nr"))
                NTuple{D, Int}(Int.(procs))
            end
            CartesianPartition(
                comm_rank(comm),
                procs_or_nr,
                N_tup;
                halo = halo_req,
                bounds = bounds,
                dx = dx,
                periodic = global_periodic,
                FT = FT,
            )
        end
    else
        nothing
    end

    grid = part !== nothing ? part.local_grid : UniformGrid(N_tup; halo = halo_req, bounds = bounds, dx = dx, FT = FT)

    coll = collision === nothing ? HRRCollision(; tau = 0.8, FT = FT) : collision
    if compressible && !is_vec && !(coll isa HRRCollision)
        @warn "compressible=true with compressible_scheme=:hermite uses the compressible HRR operator (using tau=$(collision_tau(coll)) and sigma_hrr=0.98; $(typeof(coll)) details beyond tau are ignored)"
    end
    bcs_resolved = if part !== nothing
        rank_faces_bcs = ntuple(2 * D) do f
            d = (f + 1) ÷ 2
            if global_periodic[d] || (part.procs[d] > 1 && part.neighbors[f] >= 0)
                InternalRankBoundary()
            else
                bcs_raw.faces[f]
            end
        end
        materialize_bcs(DomainBoundaries{D}(rank_faces_bcs), grid, Val(C), backend)
    else
        materialize_bcs(bcs_raw, grid, Val(C), backend)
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

    rank_faces_6 = if part !== nothing
        ntuple(Val(6)) do f
            d = (f + 1) ÷ 2
            d <= D && part.procs[d] > 1 && part.neighbors[f] >= 0
        end
    else
        ntuple(_ -> false, Val(6))
    end
    mask_sync_fn = (part !== nothing && comm !== nothing) ? (m -> exchange_bool_halos!(m, part, comm)) : nothing
    R_gas_eff = compressible ? (R_gas === nothing ? lat.cs2 : FT(R_gas)) : lat.cs2
    if refinement !== nothing
        refinement isa NestedRefinementConfig{D} || throw(
            ArgumentError("refinement must be NestedRefinementConfig{$D}, got $(typeof(refinement))."),
        )
        any(!=(0), U0_vec) && throw(
            ArgumentError("NestedRefinementConfig requires U0 == 0; nonzero Galilean shift U0=$U0_vec is incompatible with stationary nested interfaces."),
        )
    end
    has_fine = refinement !== nothing
    obs_local = has_fine ? () : obstacles
    iono_local = has_fine ? nothing : ionosphere

    obs_bundle = build_obstacle_bundle(
        obs_local, grid, lat, lat_t, lat_m, Val(C), mhd, field_splitting, global_periodic, backend;
        mode = obstacle_mode,
        rank_faces = rank_faces_6,
        global_N = part !== nothing ? part.global_N : grid.N,
        global_origin = part !== nothing ? part.global_origin : grid.origin,
        index_offset = part !== nothing ? part.index_offset : ntuple(_ -> 0, Val(D)),
        mask_sync_fn = mask_sync_fn,
        R_gas = R_gas_eff,
    )
    if !compressible && any(f -> f isa SupersonicInflowBoundary && f.profile !== nothing, bcs_raw.faces)
        throw(ArgumentError("Time-varying SupersonicInflowBoundary(profile) requires compressible = true; use RegularizedInflowBoundary for isothermal flows."))
    end
    if obs_bundle !== nothing && any(o -> hasproperty(o, :hydro_bc) && o.hydro_bc === :magnetosphere_inner, obs_bundle.obstacles) && !(compressible && is_vec)
        throw(ArgumentError("hydro_bc = :magnetosphere_inner requires compressible = true and compressible_scheme = :vectorial."))
    end
    if obs_bundle !== nothing && any(!=(0), U0_vec)
        throw(ArgumentError("Internal obstacles require U0 == 0; nonzero Galilean shift U0=$U0_vec is incompatible with fixed geometry."))
    end
    if _is_nested_child && obs_bundle !== nothing
        # Ensure obstacles lie strictly inside the finest nested patch (at least 2 cells from every coarse-fine interface)
        h_mask = Array(obs_bundle.solid_mask)
        has_solid_local = any(h_mask)
        has_solid = comm !== nothing ? (global_reduce(has_solid_local ? 1 : 0, +, comm) > 0) : has_solid_local
        has_solid || throw(
            ArgumentError("Obstacles specified with NestedRefinementConfig do not intersect the finest nested level bounds $(grid.bounds)."),
        )
        hg = grid.halo
        bad_margin_local = false
        for ci in CartesianIndices(interior_ranges(grid))
            @inbounds if h_mask[ci]
                for d in 1:D
                    k_int = ci[d] - hg
                    check_lo = (part === nothing) || (part.neighbors[2 * d - 1] == -1)
                    check_hi = (part === nothing) || (part.neighbors[2 * d] == -1)
                    if (check_lo && k_int <= 2) || (check_hi && k_int >= grid.N[d] - 1)
                        bad_margin_local = true
                        break
                    end
                end
                bad_margin_local && break
            end
        end
        bad_margin = comm !== nothing ? (global_reduce(bad_margin_local ? 1 : 0, +, comm) > 0) : bad_margin_local
        bad_margin && throw(
            ArgumentError("Obstacles with NestedRefinementConfig must lie strictly inside the finest nested level with >= 2 cells margin from every coarse-fine interface."),
        )
    end
    iono_coupler = if iono_local !== nothing
        (D == 3 && C == 3 && mhd && compressible && is_vec) || throw(
            ArgumentError("IonosphereConfig requires dim=3, n_comp=3, mhd=true, compressible=true, and compressible_scheme=:vectorial."),
        )
        field_splitting isa DipoleField || throw(
            ArgumentError("IonosphereConfig requires field_splitting::DipoleField, got $(typeof(field_splitting))."),
        )
        obs_bundle !== nothing || throw(
            ArgumentError("IonosphereConfig requires a SphereObstacle with hydro_bc = :magnetosphere_inner."),
        )
        n_res = count(o -> hasproperty(o, :hydro_bc) && o.hydro_bc === :magnetosphere_inner, obs_bundle.obstacles)
        n_res == 1 || throw(
            ArgumentError("IonosphereConfig requires exactly one :magnetosphere_inner SphereObstacle, got $n_res."),
        )
        sph_idx = findfirst(o -> o isa SphereObstacle && o.hydro_bc === :magnetosphere_inner, obs_bundle.obstacles)
        sph_idx !== nothing || throw(
            ArgumentError("IonosphereConfig requires a SphereObstacle with hydro_bc = :magnetosphere_inner."),
        )
        sph_obs = obs_bundle.obstacles[sph_idx]::SphereObstacle
        dip = field_splitting::DipoleField
        any(!iszero, dip.moment) || throw(
            ArgumentError("IonosphereConfig requires a non-zero DipoleField moment, got $(dip.moment)."),
        )
        (dip.center[1] == sph_obs.center[1] && dip.center[2] == sph_obs.center[2] && dip.center[3] == sph_obs.center[3]) || throw(
            ArgumentError("IonosphereConfig requires DipoleField center $(dip.center) to match SphereObstacle center $(sph_obs.center)."),
        )
        (all(iszero, sph_obs.velocity) && all(iszero, sph_obs.omega)) || throw(
            ArgumentError("IonosphereConfig requires a stationary SphereObstacle (velocity == 0 and omega == 0)."),
        )
        coupler = build_ionosphere_coupler(
            iono_local, obs_bundle, grid, backend;
            r_inner = sph_obs.radius,
            center = (sph_obs.center[1], sph_obs.center[2], sph_obs.center[3]),
            dipole_moment = (dip.moment[1], dip.moment[2], dip.moment[3]),
            FT = FT,
        )
        coupler.r_sample * coupler.r_sample > dip.r_min_sq || throw(
            ArgumentError("IonosphereConfig requires r_sample ($(coupler.r_sample)) > DipoleField.r_min ($(sqrt(dip.r_min_sq)))."),
        )
        coupler
    else
        nothing
    end

    if tau_psi !== nothing
        FT(tau_psi) > FT(0.5) || throw(ArgumentError("tau_psi must be > 0.5, got $tau_psi"))
    end
    ch_default = (D <= 2 ? FT(0.45) : FT(0.38)) * sqrt(lat_m.cs2)
    ch_val = glm_ch === nothing ? ch_default : FT(glm_ch)
    glm_ch2_val = ch_val * ch_val
    glm_damping_val = use_glm ? exp(-FT(glm_alpha) * ch_val) : one(FT)
    tau_psi_iso_val = tau_psi === nothing ? tau_g_val : FT(tau_psi)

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
        tau_psi_val = tau_psi === nothing ? zero(FT) : FT(tau_psi)
        c_hyper_val = if c_hyper !== nothing
            v = FT(c_hyper)
            v >= zero(FT) || throw(ArgumentError("c_hyper must be >= 0, got $v"))
            v
        elseif is_vec
            zero(FT)
        else
            has_supersonic_inflow = any(f -> f isa SupersonicInflowBoundary, bcs_raw.faces)
            (obs_bundle !== nothing && all(==(0), U0_vec) && has_supersonic_inflow) ? FT(0.25) : zero(FT)
        end
        c_hyper_B_val = FT(c_hyper_B)
        c_hyper_B_val >= zero(FT) || throw(ArgumentError("c_hyper_B must be >= 0, got $c_hyper_B_val"))
        if c_hyper_B_val > zero(FT)
            (is_vec && mhd) || throw(
                ArgumentError("c_hyper_B > 0 requires compressible=true, compressible_scheme=:vectorial, and mhd=true"),
            )
        end
        c_filter_val = if c_filter !== nothing
            v = FT(c_filter)
            v >= zero(FT) || throw(ArgumentError("c_filter must be >= 0, got $v"))
            v
        elseif is_vec
            zero(FT)
        else
            (use_sensor && !(c_hyper_val > zero(FT))) ? FT(0.13) : zero(FT)
        end
        CompressibleParams{D, C, FT, mhd, split_b0, use_glm, use_sensor, is_vec}(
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
            tau_v = tau_v_val,
            sigma_hrr = sigma_val,
            inv_mu0 = inv_mu0_val,
            boris_inv_cA2 = boris_inv_cA2_val,
            hall_di = hall_di_val,
            rho_floor = FT(rho_floor),
            p_floor = FT(p_floor),
            glm_ch2 = glm_ch2_val,
            glm_damping = glm_damping_val,
            chi_th = FT(chi_th),
            chi_sat = FT(chi_sat),
            c_art_bulk = FT(c_art_bulk),
            c_art_shear = FT(c_art_shear),
            c_art_kappa = FT(c_art_kappa),
            c_art_eta = FT(c_art_eta),
            c_hyper = c_hyper_val,
            c_hyper_B = c_hyper_B_val,
            c_filter = c_filter_val,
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
        lat_trans = (C > D && !is_vec) ? lat_t : nothing,
        lat_m = mhd ? lat_m : nothing,
        compressible = compressible,
        mhd = mhd,
        field_splitting = split_b0,
        glm = use_glm,
        shock_sensor = use_sensor,
        vectorial = is_vec,
    )
    need_grad = !is_vec && (needs_grad_u(coll) || compressible)
    need_filt = compressible && !is_vec && (cparams.c_filter > zero(FT))
    work = create_step_workspace(
        backend, grid, Val(C); need_grad_u = need_grad, need_filt_weight = need_filt,
    )
    (gpu_aware_mpi isa Bool || gpu_aware_mpi === :auto) || throw(
        ArgumentError("gpu_aware_mpi must be `false`, `true`, or `:auto`, got $(repr(gpu_aware_mpi))"),
    )
    use_gpu_mpi = if gpu_aware_mpi === true
        if part !== nothing && !(backend isa CPU) && !mpi_has_cuda(comm)
            throw(
                ArgumentError(
                    "gpu_aware_mpi=true requested on non-CPU backend $(typeof(backend)), " *
                        "but mpi_has_cuda(comm) is false (MPI library is not CUDA-aware).",
                ),
            )
        end
        !(backend isa CPU)
    elseif gpu_aware_mpi === :auto
        !(backend isa CPU) && comm !== nothing && mpi_has_cuda(comm)
    else
        false
    end
    dist_ctx = if part !== nothing
        max_comp = max(
            is_vec ? length(lat.w) * (C + 2) : length(lat.w),
            (C > D && !is_vec) ? length(lat_t.w) : 1,
            mhd ? length(lat_m.w) * (use_glm ? C + 1 : C) : 1,
            C,
        )
        ex = create_ghost_exchange(grid, backend; max_comp = max_comp, gpu_aware = use_gpu_mpi)
        h_grid = grid.halo
        stab_bounds = ntuple(Val(D)) do d
            lo_d = first(part.global_ranges[d]) > 1 ? h_grid : (h_grid + 1)
            hi_d = last(part.global_ranges[d]) < part.global_N[d] ? (h_grid + grid.N[d] + 1) : (h_grid + grid.N[d])
            (lo_d, hi_d)
        end
        DistributedSimContext{D, FT, typeof(part), typeof(ex), typeof(comm)}(
            part, ex, comm, stab_bounds,
        )
    else
        nothing
    end
    timer = enable_timer ? TimerOutput() : nothing

    fine_level = if has_fine
        margin_req = max(2, grid.halo)
        level_boxes = refinement.levels[1]
        n_sub_rem = length(refinement.levels)
        sub_ref_single = n_sub_rem > 1 ?
            NestedRefinementConfig{D}(refinement.levels[2:end], refinement.reflux, refinement.repartition) : nothing

        function _build_one_patch(box1, sub_ref_p, obs_p, iono_p; do_repartition::Bool = false)
            is_active_fine = true
            child_comm = comm
            rep_plan = nothing
            if part !== nothing
                global_parent_grid = UniformGrid(
                    part.global_N; halo = grid.halo, origin = part.global_origin, dx = grid.dx, FT = FT
                )
                global_p_ranges = resolve_nested_ranges(box1, global_parent_grid; margin = margin_req)
                if do_repartition && part.n_ranks > 1
                    span_c = ntuple(d -> length(global_p_ranges[d]), Val(D))
                    fine_procs = NTuple{D, Int}(compute_process_dims(part.n_ranks, D, span_c))
                    for d in 1:D
                        (span_c[d] >= fine_procs[d] && 2 * (span_c[d] ÷ fine_procs[d]) >= grid.halo) || throw(
                            ArgumentError(
                                "Repartitioned fine NestedBox (coarse span $span_c) is too small along axis $d " *
                                    "for fine_procs=$fine_procs and halo=$(grid.halo).",
                            ),
                        )
                    end
                    fc = _rank_coords(part.rank, fine_procs)
                    c_own_rel = ntuple(d -> _split_1d(span_c[d], fine_procs[d], fc[d]), Val(D))
                    c_own_glob = ntuple(d -> (first(global_p_ranges[d]) - 1 + first(c_own_rel[d])):(first(global_p_ranges[d]) - 1 + last(c_own_rel[d])), Val(D))
                    fine_global_ranges = ntuple(d -> (2 * (first(c_own_rel[d]) - 1) + 1):(2 * last(c_own_rel[d])), Val(D))
                    N_fine = ntuple(d -> 2 * span_c[d], Val(D))
                    bounds_fine = ntuple(Val(D)) do d
                        ox = part.global_origin[d]
                        dx_c = grid.dx
                        (ox + FT(first(global_p_ranges[d]) - 1) * dx_c, ox + FT(last(global_p_ranges[d])) * dx_c)
                    end
                    part_fine = CartesianPartition(
                        part.rank,
                        fine_procs,
                        N_fine;
                        halo = grid.halo,
                        bounds = bounds_fine,
                        periodic = ntuple(_ -> false, Val(D)),
                        local_ranges = fine_global_ranges,
                        FT = FT,
                    )
                    cf_mask = ntuple(Val(6)) do f
                        d = (f + 1) ÷ 2
                        d <= D && part_fine.neighbors[f] == -1
                    end
                    stage_N = ntuple(d -> length(c_own_rel[d]), Val(D))
                    stage_orig = ntuple(d -> part.global_origin[d] + FT(first(c_own_glob[d]) - 1) * grid.dx, Val(D))
                    stage_bnds = ntuple(d -> (stage_orig[d], stage_orig[d] + FT(stage_N[d]) * grid.dx), Val(D))
                    stage_grid = UniformGrid(stage_N; halo = grid.halo, origin = stage_orig, bounds = stage_bnds, dx = grid.dx, FT = FT)
                    stage_state = allocate_state_bundle(
                        backend, stage_grid, lat, Val(C);
                        lat_trans = (C > D && !is_vec) ? lat_t : nothing,
                        lat_m = mhd ? lat_m : nothing,
                        compressible = compressible,
                        mhd = mhd,
                        field_splitting = split_b0,
                        glm = use_glm,
                        shock_sensor = false,
                        vectorial = is_vec,
                    )
                    if mhd && split_b0
                        populate_B0!(
                            stage_state.fields.B0, stage_grid, field_splitting, Val(C);
                            global_origin = part.global_origin,
                            index_offset = ntuple(d -> first(c_own_glob[d]) - 1, Val(D)),
                        )
                    end
                    stage_sim = CoarseStageSim(
                        stage_grid, lat, lat_t, lat_m, stage_state, coll, forcing, cparams,
                        inv_mu0_val, backend, work, nothing, nothing, use_ka_on_cpu, false,
                    )
                    max_comp_rep = max(
                        is_vec ? length(lat.w) * (C + 2) : length(lat.w),
                        (C > D && !is_vec) ? length(lat_t.w) : 1,
                        mhd ? length(lat_m.w) * (use_glm ? C + 1 : C) : 1,
                        C,
                    )
                    rep_plan = build_repartition_plan(
                        part, comm, fine_procs, global_p_ranges, stage_sim,
                        is_vec && refinement.reflux, max_comp_rep, FT,
                    )
                    p_ranges = ntuple(d -> 1:stage_N[d], Val(D))
                else
                    ov_lens = ntuple(Val(D)) do d
                        lo_g = max(first(global_p_ranges[d]), first(part.global_ranges[d]))
                        hi_g = min(last(global_p_ranges[d]), last(part.global_ranges[d]))
                        hi_g - lo_g + 1
                    end
                    is_active_fine = all(>(0), ov_lens)
                    n_active = comm !== nothing ? global_reduce(is_active_fine ? 1 : 0, +, comm) : (is_active_fine ? 1 : 0)
                    n_active >= 1 || throw(
                        ArgumentError("NestedBox (global coarse cells $global_p_ranges) does not intersect any MPI rank."),
                    )
                    local_min_ov = is_active_fine ? minimum(ov_lens) : typemax(Int)
                    min_ov = comm !== nothing ? global_reduce(local_min_ov, min, comm) : local_min_ov
                    min_ov >= margin_req || throw(
                        ArgumentError(
                            "NestedBox (global coarse cells $global_p_ranges) overlaps an active MPI rank slice by $min_ov cells (< required $margin_req). " *
                                "Every MPI rank that intersects a NestedBox must overlap it by at least $margin_req coarse cells along every axis.",
                        ),
                    )
                    bad_reflux_seam_local = false
                    if is_active_fine && is_vec && refinement.reflux && n_active < part.n_ranks
                        for d in 1:D
                            lo_g = max(first(global_p_ranges[d]), first(part.global_ranges[d]))
                            hi_g = min(last(global_p_ranges[d]), last(part.global_ranges[d]))
                            if (lo_g == first(global_p_ranges[d]) && lo_g == first(part.global_ranges[d])) ||
                                    (hi_g == last(global_p_ranges[d]) && hi_g == last(part.global_ranges[d]))
                                bad_reflux_seam_local = true
                                break
                            end
                        end
                    end
                    bad_reflux_seam = comm !== nothing ? (global_reduce(bad_reflux_seam_local ? 1 : 0, +, comm) > 0) : bad_reflux_seam_local
                    bad_reflux_seam && throw(
                        ArgumentError(
                            "Partial-overlap MPI nested refinement with reflux=true requires coarse-fine faces of NestedBox " *
                                "$global_p_ranges to lie at least 1 coarse cell inside active ranks (not flush on an inactive-rank MPI seam); " *
                                "shift the NestedBox by 1 coarse cell or pass reflux=false.",
                        ),
                    )

                    if n_active < part.n_ranks
                        c_lo = ntuple(
                            d -> global_reduce(is_active_fine ? part.coords[d] : typemax(Int), min, comm), Val(D),
                        )
                        c_hi = ntuple(
                            d -> global_reduce(is_active_fine ? part.coords[d] : -1, max, comm), Val(D),
                        )
                        sub_procs = ntuple(d -> c_hi[d] - c_lo[d] + 1, Val(D))
                        sub_rank = if is_active_fine
                            sc = ntuple(d -> part.coords[d] - c_lo[d], Val(D))
                            sc[1] + (D >= 2 ? sub_procs[1] * sc[2] : 0) + (D == 3 ? sub_procs[1] * sub_procs[2] * sc[3] : 0)
                        else
                            0
                        end
                        child_comm = comm_split(comm, is_active_fine ? 1 : -1, sub_rank)
                    else
                        sub_procs = part.procs
                        sub_rank = part.rank
                    end

                    if is_active_fine
                        p_ranges = ntuple(Val(D)) do d
                            lo_g = max(first(global_p_ranges[d]), first(part.global_ranges[d]))
                            hi_g = min(last(global_p_ranges[d]), last(part.global_ranges[d]))
                            (lo_g - part.index_offset[d]):(hi_g - part.index_offset[d])
                        end
                        fine_global_ranges = ntuple(Val(D)) do d
                            lo_g = max(first(global_p_ranges[d]), first(part.global_ranges[d]))
                            hi_g = min(last(global_p_ranges[d]), last(part.global_ranges[d]))
                            g0 = first(global_p_ranges[d])
                            (2 * (lo_g - g0) + 1):(2 * (hi_g - g0 + 1))
                        end
                        N_fine = ntuple(d -> 2 * length(global_p_ranges[d]), Val(D))
                        bounds_fine = ntuple(Val(D)) do d
                            ox = part.global_origin[d]
                            dx_c = grid.dx
                            (ox + FT(first(global_p_ranges[d]) - 1) * dx_c, ox + FT(last(global_p_ranges[d])) * dx_c)
                        end
                        part_fine = CartesianPartition(
                            sub_rank,
                            sub_procs,
                            N_fine;
                            halo = grid.halo,
                            bounds = bounds_fine,
                            periodic = ntuple(_ -> false, Val(D)),
                            local_ranges = fine_global_ranges,
                            FT = FT,
                        )
                        cf_mask = ntuple(Val(6)) do f
                            d = (f + 1) ÷ 2
                            d <= D && part_fine.neighbors[f] == -1
                        end
                    else
                        p_ranges = ntuple(_ -> 1:0, Val(D))
                        N_fine = ntuple(_ -> 0, Val(D))
                        bounds_fine = ntuple(_ -> (zero(FT), zero(FT)), Val(D))
                        part_fine = nothing
                        cf_mask = ntuple(_ -> false, Val(6))
                    end
                end
            else
                p_ranges = resolve_nested_ranges(box1, grid; margin = margin_req)
                N_fine = ntuple(d -> 2 * length(p_ranges[d]), Val(D))
                bounds_fine = ntuple(Val(D)) do d
                    ox = grid.origin[d]
                    dx_c = grid.dx
                    (ox + FT(first(p_ranges[d]) - 1) * dx_c, ox + FT(last(p_ranges[d])) * dx_c)
                end
                part_fine = nothing
                cf_mask = ntuple(_ -> true, Val(6))
            end
            if !is_active_fine
                n_finest_p = length(refinement.levels[end])
                return NestedInactiveLevel{D}(n_sub_rem, n_finest_p)
            end
            coll_fine = rescale_collision_2to1(coll)
            tau_f_fine = collision_tau(coll_fine)
            tau_g_fine = mhd ? (FT(0.5) + FT(2) * (tau_g_val - FT(0.5))) : nothing
            forcing_fine = forcing isa FieldForcing ?
                rescale_forcing_2to1(forcing, p_ranges, grid.halo, grid.halo, N_fine) :
                rescale_forcing_2to1(forcing)
            source_fine = rescale_source_2to1(source)
            mu_visc_fine = mu_visc === nothing ? nothing : (FT(2) * FT(mu_visc))
            zeta_visc_fine = FT(2) * FT(zeta_visc)
            tau_psi_fine = tau_psi === nothing ? nothing : (FT(0.5) + FT(2) * (FT(tau_psi) - FT(0.5)))
            tau_max_fine = max(FT(tau_max), tau_f_fine + one(FT))
            units_fine = units === nothing ? nothing : LBMUnits{FT}(
                    units.L_phys,
                    units.U_phys,
                    units.rho_phys,
                    units.B_phys,
                    units.mu0_phys,
                    FT(0.5) * units.dx,
                    FT(0.5) * units.dt,
                    units.c_lat,
                    units.mu0_lat,
                    units.u_lat,
                    units.B_lat,
                    FT(2) * units.nu_lat,
                    FT(2) * units.eta_lat,
                    tau_f_fine,
                    tau_g_fine === nothing ? units.tau_g : tau_g_fine,
                )
            bcs_fine = DomainBoundaries(D; faces = ntuple(_ -> InternalRankBoundary(), 2 * D))
            fine_sim = Simulation(
                backend;
                dim = D,
                n_comp = C,
                N = N_fine,
                bounds = bounds_fine,
                lattice = lattice,
                transverse_lattice = transverse_lattice,
                magnetic_lattice = magnetic_lattice,
                collision = coll_fine,
                forcing = forcing_fine,
                forcing_scheme = forcing_scheme,
                source = source_fine,
                les = les,
                bcs = bcs_fine,
                obstacles = obs_p,
                obstacle_mode = obstacle_mode,
                ionosphere = iono_p,
                refinement = sub_ref_p,
                mhd = mhd,
                field_splitting = field_splitting,
                tau_g = tau_g_fine,
                mu0 = mu0,
                hall_di = FT(2) * hall_di_val,
                compressible = compressible,
                compressible_scheme = compressible_scheme,
                boris_cA = boris_cA,
                tau_v = tau_v,
                gamma = gamma,
                prandtl = prandtl,
                R_gas = R_gas,
                mu_visc = mu_visc_fine,
                zeta_visc = zeta_visc_fine,
                constant_transport = constant_transport,
                cubic_defect = cubic_defect,
                shock_sensor = shock_sensor,
                glm = glm,
                glm_alpha = FT(0.5) * FT(glm_alpha),
                glm_ch = glm_ch,
                tau_psi = tau_psi_fine,
                rho_floor = rho_floor,
                p_floor = p_floor,
                chi_th = chi_th,
                chi_sat = chi_sat,
                c_art_bulk = c_art_bulk,
                c_art_shear = c_art_shear,
                c_art_kappa = c_art_kappa,
                c_art_eta = c_art_eta,
                c_hyper = c_hyper,
                c_hyper_B = c_hyper_B,
                c_filter = c_filter,
                tau_max = tau_max_fine,
                units = units_fine,
                comm = child_comm,
                partition = part_fine,
                gpu_aware_mpi = gpu_aware_mpi,
                use_ka_on_cpu = use_ka_on_cpu,
                enable_timer = enable_timer,
                FT = FT,
                metadata = copy(metadata),
                _dt_scale = units === nothing ? (FT(0.5) * FT(_dt_scale)) : one(FT),
                _is_nested_child = true,
            )
            t_rat = is_vec ? one(FT) : (tau_f_fine / (FT(2) * tau_f_val))
            reflux_reg = (is_vec && refinement.reflux) ?
                build_reflux_register(p_ranges, lat, lat_m, C + 2, C, mhd, backend, FT) : nothing
            return NestedLevel{D, typeof(fine_sim), FT}(
                fine_sim, p_ranges, t_rat, one(FT) / t_rat, cf_mask, reflux_reg, rep_plan,
            )
        end

        if length(level_boxes) == 1
            _build_one_patch(level_boxes[1], sub_ref_single, obstacles, ionosphere; do_repartition = refinement.repartition)
        else
            refinement.repartition && throw(
                ArgumentError("repartition=true is currently supported for single-box nested levels only (not multi-patch sibling tuples)."),
            )
            ref_grid_g = part === nothing ? grid : UniformGrid(
                    part.global_N; halo = grid.halo, origin = part.global_origin, dx = grid.dx, FT = FT
                )
            all_g_ranges = [resolve_nested_ranges(bx, ref_grid_g; margin = margin_req) for bx in level_boxes]
            validate_sibling_ranges(all_g_ranges; min_gap = 2)
            if _has_obstacles(obstacles) || ionosphere !== nothing
                throw(
                    ArgumentError(
                        "Obstacles and IonosphereConfig are not yet supported on multi-patch sibling levels; " *
                            "use a single finest NestedBox around the obstacle.",
                    ),
                )
            end
            patches_tup = Tuple(_build_one_patch(bx, nothing, nothing, nothing) for bx in level_boxes)
            NestedPatchGroup{D, typeof(patches_tup)}(patches_tup)
        end
    else
        nothing
    end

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
        typeof(source),
        typeof(les),
        typeof(bcs_resolved),
        typeof(obs_bundle),
        typeof(field_splitting),
        typeof(units_resolved),
        typeof(backend),
        typeof(work),
        typeof(cparams),
        typeof(dist_ctx),
        typeof(iono_coupler),
        typeof(fine_level),
    }(
        grid,
        lat,
        lat_t,
        lat_m,
        state,
        coll,
        forcing,
        forcing_scheme,
        source,
        les,
        bcs_resolved,
        obs_bundle,
        field_splitting,
        tau_g_val,
        inv_mu0_val,
        hall_di_val,
        tau_psi_iso_val,
        glm_ch2_val,
        glm_damping_val,
        cparams,
        units_resolved,
        backend,
        work,
        dist_ctx,
        iono_coupler,
        fine_level,
        use_ka_on_cpu,
        false,
        zero(FT),
        0,
        units_resolved.dt * FT(_dt_scale),
        timer,
        metadata,
    )
end
