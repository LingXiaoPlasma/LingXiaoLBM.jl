module SimulationModule

using KernelAbstractions: CPU, synchronize
using StaticArrays: SMatrix, SVector
using TimerOutputs: TimerOutputs, TimerOutput, reset_timer!, print_timer
using ..Boundaries:
    BounceBackBoundary,
    ConductingWallBoundary,
    DomainBoundaries,
    ExtrapolationOutflowBoundary,
    FreeSlipBoundary,
    InsulatingWallBoundary,
    InternalRankBoundary,
    PeriodicBoundary,
    SupersonicInflowBoundary,
    ThermalWallBoundary,
    _apply_periodic_mag_sweep!,
    _apply_periodic_scalar_sweep!,
    _apply_periodic_sweep!,
    _validate_periodic_pairs,
    apply_compressible_macro_bcs!,
    apply_compressible_population_bcs!,
    apply_energy_bcs!,
    apply_magnetic_bcs!,
    apply_magnetic_field_bcs!,
    apply_population_bcs!,
    apply_transverse_bcs!,
    apply_vectorial_hydro_bcs!,
    apply_velocity_bcs!,
    materialize_bcs,
    update_inflow_bcs!
using ..Bouzidi:
    apply_obstacle_energy_bcs!,
    apply_obstacle_macro_bcs!,
    apply_obstacle_magnetic_bcs!,
    apply_obstacle_pop_bcs!,
    apply_obstacle_transverse_bcs!,
    apply_obstacle_vectorial_bcs!,
    build_obstacle_bundle
using ..Collisions:
    AbstractCollisionModel, HRRCollision, collision_tau, needs_grad_u
using ..CompressibleConfig: CompressibleParams
using ..DistributedDomain:
    CartesianPartition,
    comm_rank,
    comm_size,
    comm_split,
    create_ghost_exchange,
    exchange_bool_halos!,
    exchange_halos!,
    global_reduce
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
    equilibrium_vectorial,
    hermite3_compressible_equilibrium_term,
    vectorial_state_and_flux
using ..FieldSplitting:
    AbstractBackgroundField, DipoleField, NoBackgroundField, evaluate_B0, has_field_splitting, populate_B0!
using ..Ionosphere:
    Ionosphere,
    IonosphereModel,
    build_ionosphere_coupler,
    compute_cross_polar_cap_potential,
    update_ionosphere!
using ..Obstacles: SphereObstacle
using ..Forcing:
    AbstractForcing, AbstractForcingScheme, GuoForcing, NoForcing
using ..Grids: UniformGrid, interior_ranges
using ..LatticeGLM: equilibrium_magnetic_glm
using ..KernelsCompressible:
    compressible_collide_cpu!,
    compressible_collide_ka!,
    compressible_filter_cpu!,
    compressible_filter_ka!,
    compressible_pull_moments_cpu!,
    compressible_pull_moments_ka!,
    compressible_stabilize_cpu!,
    compressible_stabilize_ka!
using ..KernelsVectorial:
    vectorial_collide_cpu!,
    vectorial_collide_ka!,
    vectorial_pull_moments_cpu!,
    vectorial_pull_moments_ka!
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
using ..NestedRefinement:
    NestedInactiveLevel,
    NestedLevel,
    NestedRefinementConfig,
    build_reflux_register,
    finest_level,
    num_levels,
    prolongate_ghost_halo!,
    reflux_apply_coarse!,
    reflux_record_coarse!,
    reflux_record_fine!,
    rescale_collision_2to1,
    rescale_forcing_2to1,
    resolve_nested_ranges,
    restrict_to_coarse!
using ..Obstacles: AbstractObstacle, UnionObstacle
using ..TimerUtils: @optional_timeit
using ..TurbulenceLES: AbstractTurbulenceModel, NoTurbulenceModel
using ..Units: LBMUnits
using ..Workspace: create_step_workspace

export DistributedSimContext,
    Simulation,
    init_fields!,
    step!,
    run_simulation!,
    total_magnetic_field,
    reset_timer!,
    print_timer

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
        les::AbstractTurbulenceModel = NoTurbulenceModel(),
        bcs::Union{Nothing, DomainBoundaries} = nothing,
        obstacles = (),
        obstacle_mode::Symbol = :bouzidi_linear,
        ionosphere::Union{Nothing, IonosphereModel} = nothing,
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
        c_filter::Union{Nothing, Real} = nothing,
        tau_max::Real = 5.0,
        U0::Union{Nothing, Tuple{Vararg{Integer}}, SVector{<:Any, <:Integer}, AbstractVector{<:Integer}} = nothing,
        units::Union{Nothing, LBMUnits} = nothing,
        comm = nothing,
        procs::Union{Nothing, Tuple{Vararg{Integer}}} = nothing,
        partition::Union{Nothing, CartesianPartition} = nothing,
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
            ArgumentError("IonosphereModel requires dim=3, n_comp=3, mhd=true, compressible=true, and compressible_scheme=:vectorial."),
        )
        field_splitting isa DipoleField || throw(
            ArgumentError("IonosphereModel requires field_splitting::DipoleField, got $(typeof(field_splitting))."),
        )
        obs_bundle !== nothing || throw(
            ArgumentError("IonosphereModel requires a SphereObstacle with hydro_bc = :magnetosphere_inner."),
        )
        n_res = count(o -> hasproperty(o, :hydro_bc) && o.hydro_bc === :magnetosphere_inner, obs_bundle.obstacles)
        n_res == 1 || throw(
            ArgumentError("IonosphereModel requires exactly one :magnetosphere_inner SphereObstacle, got $n_res."),
        )
        sph_idx = findfirst(o -> o isa SphereObstacle && o.hydro_bc === :magnetosphere_inner, obs_bundle.obstacles)
        sph_idx !== nothing || throw(
            ArgumentError("IonosphereModel requires a SphereObstacle with hydro_bc = :magnetosphere_inner."),
        )
        sph_obs = obs_bundle.obstacles[sph_idx]::SphereObstacle
        dip = field_splitting::DipoleField
        any(!iszero, dip.moment) || throw(
            ArgumentError("IonosphereModel requires a non-zero DipoleField moment, got $(dip.moment)."),
        )
        (dip.center[1] == sph_obs.center[1] && dip.center[2] == sph_obs.center[2] && dip.center[3] == sph_obs.center[3]) || throw(
            ArgumentError("IonosphereModel requires DipoleField center $(dip.center) to match SphereObstacle center $(sph_obs.center)."),
        )
        (all(iszero, sph_obs.velocity) && all(iszero, sph_obs.omega)) || throw(
            ArgumentError("IonosphereModel requires a stationary SphereObstacle (velocity == 0 and omega == 0)."),
        )
        coupler = build_ionosphere_coupler(
            iono_local, obs_bundle, grid, backend;
            r_inner = sph_obs.radius,
            center = (sph_obs.center[1], sph_obs.center[2], sph_obs.center[3]),
            dipole_moment = (dip.moment[1], dip.moment[2], dip.moment[3]),
            FT = FT,
        )
        coupler.r_sample * coupler.r_sample > dip.r_min_sq || throw(
            ArgumentError("IonosphereModel requires r_sample ($(coupler.r_sample)) > DipoleField.r_min ($(sqrt(dip.r_min_sq)))."),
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
    dist_ctx = if part !== nothing
        max_comp = max(
            is_vec ? length(lat.w) * (C + 2) : length(lat.w),
            (C > D && !is_vec) ? length(lat_t.w) : 1,
            mhd ? length(lat_m.w) * (use_glm ? C + 1 : C) : 1,
            C,
        )
        ex = create_ghost_exchange(grid, backend; max_comp = max_comp)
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
        box1 = refinement.boxes[1]
        margin_req = max(2, grid.halo)
        is_active_fine = true
        child_comm = comm
        if part !== nothing
            global_parent_grid = UniformGrid(
                part.global_N; halo = grid.halo, origin = part.global_origin, dx = grid.dx, FT = FT
            )
            global_p_ranges = resolve_nested_ranges(box1, global_parent_grid; margin = margin_req)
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
            NestedInactiveLevel{D}(length(refinement.boxes))
        else
            coll_fine = rescale_collision_2to1(coll)
            tau_f_fine = collision_tau(coll_fine)
            tau_g_fine = mhd ? (FT(0.5) + FT(2) * (tau_g_val - FT(0.5))) : nothing
            forcing_fine = rescale_forcing_2to1(forcing)
            mu_visc_fine = mu_visc === nothing ? nothing : (FT(2) * FT(mu_visc))
            zeta_visc_fine = FT(2) * FT(zeta_visc)
            tau_psi_fine = tau_psi === nothing ? nothing : (FT(0.5) + FT(2) * (FT(tau_psi) - FT(0.5)))
            tau_max_fine = max(FT(tau_max), tau_f_fine + one(FT))
            units_fine = units === nothing ? nothing : LBMUnits{FT}(
                    units.L_ref,
                    units.u_ref,
                    units.rho_ref,
                    units.B_ref,
                    units.p_ref,
                    FT(0.5) * units.dx,
                    FT(0.5) * units.dt,
                    units.mu0_lat,
                    FT(2) * units.nu_lat,
                    FT(2) * units.eta_lat,
                    tau_f_fine,
                    tau_g_fine === nothing ? units.tau_g : tau_g_fine,
                )
            bcs_fine = DomainBoundaries(D; faces = ntuple(_ -> InternalRankBoundary(), 2 * D))
            sub_ref = length(refinement.boxes) > 1 ?
                NestedRefinementConfig(refinement.boxes[2:end]; reflux = refinement.reflux) : nothing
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
                les = les,
                bcs = bcs_fine,
                obstacles = obstacles,
                obstacle_mode = obstacle_mode,
                ionosphere = ionosphere,
                refinement = sub_ref,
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
                c_filter = c_filter,
                tau_max = tau_max_fine,
                units = units_fine,
                comm = child_comm,
                partition = part_fine,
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
            NestedLevel{D, typeof(fine_sim), FT}(fine_sim, p_ranges, t_rat, one(FT) / t_rat, cf_mask, reflux_reg)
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

@inline _sync_pop_halos!(::Nothing, backend, use_ka::Bool, f_src, phi1_src, phi2_src, h_src, g_src) = nothing

@inline function _sync_pop_halos!(
        dist::DistributedSimContext, backend, use_ka::Bool, f_src, phi1_src, phi2_src, h_src, g_src
    )
    ex = dist.exchange
    part = dist.partition
    comm = dist.comm
    f_src !== nothing && exchange_halos!(f_src, ex, part, comm, backend; use_ka = use_ka, tag_base = 410)
    phi1_src !== nothing && exchange_halos!(phi1_src, ex, part, comm, backend; use_ka = use_ka, tag_base = 420)
    phi2_src !== nothing && exchange_halos!(phi2_src, ex, part, comm, backend; use_ka = use_ka, tag_base = 430)
    h_src !== nothing && exchange_halos!(h_src, ex, part, comm, backend; use_ka = use_ka, tag_base = 440)
    g_src !== nothing && exchange_halos!(g_src, ex, part, comm, backend; use_ka = use_ka, tag_base = 450)
    return nothing
end

@inline _sync_macro_halos!(::Nothing, backend, use_ka::Bool, rho, u, p, T, E_tot, B, psi, ::Val, ::Val) = nothing

@inline function _sync_macro_halos!(
        dist::DistributedSimContext, backend, use_ka::Bool,
        rho, u, p, T, E_tot, B, psi, ::Val{IsComp}, ::Val{HasMHD}
    ) where {IsComp, HasMHD}
    ex = dist.exchange
    part = dist.partition
    comm = dist.comm
    exchange_halos!(u, ex, part, comm, backend; use_ka = use_ka, tag_base = 510)
    if IsComp
        exchange_halos!(rho, ex, part, comm, backend; use_ka = use_ka, tag_base = 520)
        exchange_halos!(p, ex, part, comm, backend; use_ka = use_ka, tag_base = 530)
        exchange_halos!(T, ex, part, comm, backend; use_ka = use_ka, tag_base = 540)
        !isempty(E_tot) && exchange_halos!(E_tot, ex, part, comm, backend; use_ka = use_ka, tag_base = 550)
        HasMHD && !isempty(B) && exchange_halos!(B, ex, part, comm, backend; use_ka = use_ka, tag_base = 560)
        !isempty(psi) && exchange_halos!(psi, ex, part, comm, backend; use_ka = use_ka, tag_base = 570)
    else
        !isempty(rho) && exchange_halos!(rho, ex, part, comm, backend; use_ka = use_ka, tag_base = 520)
        !isempty(p) && exchange_halos!(p, ex, part, comm, backend; use_ka = use_ka, tag_base = 530)
        HasMHD && !isempty(B) && exchange_halos!(B, ex, part, comm, backend; use_ka = use_ka, tag_base = 560)
        HasMHD && !isempty(psi) && exchange_halos!(psi, ex, part, comm, backend; use_ka = use_ka, tag_base = 570)
    end
    return nothing
end

@inline _sync_vel_only_halos!(::Nothing, backend, use_ka::Bool, u) = nothing

@inline function _sync_vel_only_halos!(
        dist::DistributedSimContext, backend, use_ka::Bool, u
    )
    exchange_halos!(u, dist.exchange, dist.partition, dist.comm, backend; use_ka = use_ka, tag_base = 580)
    return nothing
end

@inline _sync_stabilize_halos!(::Nothing, backend, use_ka::Bool, f_buf, h_buf, sensor_arr) = nothing

@inline function _sync_stabilize_halos!(
        dist::DistributedSimContext, backend, use_ka::Bool, f_buf, h_buf, sensor_arr
    )
    ex = dist.exchange
    part = dist.partition
    comm = dist.comm
    exchange_halos!(f_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = false, tag_base = 610)
    exchange_halos!(h_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = false, tag_base = 620)
    !isempty(sensor_arr) && exchange_halos!(
        sensor_arr, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = false, tag_base = 630,
    )
    return nothing
end

@inline _nq(::VelocitySet{D, Q}) where {D, Q} = Val(Q)
@inline _glm_flag(::CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM}) where {D, C, FT, HasMHD, SplitB0, HasGLM} =
    HasGLM
@inline _is_vectorial(
    ::CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor, IsVectorial}
) where {D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor, IsVectorial} = IsVectorial

@inline _sync_filter_halos!(::Nothing, backend, use_ka::Bool, f_buf, phi1_buf, phi2_buf, h_buf, g_buf, filt_arr) =
    nothing

@inline function _sync_filter_halos!(
        dist::DistributedSimContext{D}, backend, use_ka::Bool,
        f_buf, phi1_buf, phi2_buf, h_buf, g_buf, filt_arr,
    ) where {D}
    ex = dist.exchange
    part = dist.partition
    comm = dist.comm
    exchange_halos!(f_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = true, tag_base = 710)
    phi1_buf !== nothing && exchange_halos!(
        phi1_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = true, tag_base = 720,
    )
    phi2_buf !== nothing && exchange_halos!(
        phi2_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = true, tag_base = 730,
    )
    exchange_halos!(h_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = true, tag_base = 740)
    if D == 1 && g_buf !== nothing
        exchange_halos!(g_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = true, tag_base = 750)
    end
    exchange_halos!(filt_arr, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = true, tag_base = 760)
    return nothing
end

@inline function _wrap_periodic_filter_halos!(
        grid::UniformGrid{1, FT}, bcs, backend, use_ka::Bool,
        f_buf, phi1_buf, phi2_buf, h_buf, g_buf, filt_arr,
        ::Val{Q}, ::Val{Qt}, ::Val{Qm}, ::Val{C_mag},
    ) where {FT, Q, Qt, Qm, C_mag}
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(f_buf, grid, Q, backend, use_ka)
        phi1_buf !== nothing && _apply_periodic_sweep!(phi1_buf, grid, Qt, backend, use_ka)
        phi2_buf !== nothing && _apply_periodic_sweep!(phi2_buf, grid, Qt, backend, use_ka)
        _apply_periodic_sweep!(h_buf, grid, Q, backend, use_ka)
        g_buf !== nothing && _apply_periodic_mag_sweep!(g_buf, grid, Qm, C_mag, backend, use_ka)
        _apply_periodic_scalar_sweep!(filt_arr, grid, backend, use_ka)
        if use_ka || !(backend isa CPU)
            synchronize(backend)
        end
    end
    return nothing
end

@inline function _wrap_periodic_filter_halos!(
        grid::UniformGrid{2, FT}, bcs, backend, use_ka::Bool,
        f_buf, phi1_buf, phi2_buf, h_buf, g_buf, filt_arr,
        ::Val{Q}, ::Val{Qt}, ::Val{Qm}, ::Val{C_mag},
    ) where {FT, Q, Qt, Qm, C_mag}
    px = bcs.faces[1] isa PeriodicBoundary
    py = bcs.faces[3] isa PeriodicBoundary
    if px || py
        _apply_periodic_sweep!(f_buf, grid, Q, backend, use_ka; per_x = px, per_y = py)
        phi1_buf !== nothing && _apply_periodic_sweep!(phi1_buf, grid, Qt, backend, use_ka; per_x = px, per_y = py)
        phi2_buf !== nothing && _apply_periodic_sweep!(phi2_buf, grid, Qt, backend, use_ka; per_x = px, per_y = py)
        _apply_periodic_sweep!(h_buf, grid, Q, backend, use_ka; per_x = px, per_y = py)
        _apply_periodic_scalar_sweep!(filt_arr, grid, backend, use_ka; per_x = px, per_y = py)
        if use_ka || !(backend isa CPU)
            synchronize(backend)
        end
    end
    return nothing
end

@inline function _wrap_periodic_filter_halos!(
        grid::UniformGrid{3, FT}, bcs, backend, use_ka::Bool,
        f_buf, phi1_buf, phi2_buf, h_buf, g_buf, filt_arr,
        ::Val{Q}, ::Val{Qt}, ::Val{Qm}, ::Val{C_mag},
    ) where {FT, Q, Qt, Qm, C_mag}
    px = bcs.faces[1] isa PeriodicBoundary
    py = bcs.faces[3] isa PeriodicBoundary
    pz = bcs.faces[5] isa PeriodicBoundary
    if px || py || pz
        _apply_periodic_sweep!(f_buf, grid, Q, backend, use_ka; per_x = px, per_y = py, per_z = pz)
        _apply_periodic_sweep!(h_buf, grid, Q, backend, use_ka; per_x = px, per_y = py, per_z = pz)
        _apply_periodic_scalar_sweep!(filt_arr, grid, backend, use_ka; per_x = px, per_y = py, per_z = pz)
        if use_ka || !(backend isa CPU)
            synchronize(backend)
        end
    end
    return nothing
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
    is_vec = is_comp && _is_vectorial(cparams)
    f_src = active_src(sim.state.f, sim.parity)
    f_dst = active_dst(sim.state.f, sim.parity)
    fields = sim.state.fields
    Q = length(lat.w)
    Qt = length(lat_t.w)
    Qm = length(lat_m.w)

    if HasMHD && SplitB0
        if sim.dist === nothing
            populate_B0!(fields.B0, grid, sim.field_splitting, Val(C))
        else
            populate_B0!(
                fields.B0,
                grid,
                sim.field_splitting,
                Val(C);
                global_origin = sim.dist.partition.global_origin,
                index_offset = sim.dist.partition.index_offset,
            )
        end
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
    has_glm = HasMHD && !isempty(fields.psi)
    psi_host = has_glm ? (is_host ? fields.psi : zeros(FT, size(fields.psi)...)) : zeros(FT, ntuple(_ -> 0, D)...)

    phi1_src = (C - D >= 1 && sim.state.phi !== nothing) ? active_src(sim.state.phi[1], sim.parity) : nothing
    phi1_dst = (C - D >= 1 && sim.state.phi !== nothing) ? active_dst(sim.state.phi[1], sim.parity) : nothing
    phi2_src = (C - D >= 2 && sim.state.phi !== nothing) ? active_src(sim.state.phi[2], sim.parity) : nothing
    phi2_dst = (C - D >= 2 && sim.state.phi !== nothing) ? active_dst(sim.state.phi[2], sim.parity) : nothing
    phi1_host = phi1_src === nothing ? nothing : (is_host ? phi1_src : zeros(FT, size(phi1_src)...))
    phi2_host = phi2_src === nothing ? nothing : (is_host ? phi2_src : zeros(FT, size(phi2_src)...))

    h_src = (is_comp && sim.state.h !== nothing) ? active_src(sim.state.h, sim.parity) : nothing
    h_dst = (is_comp && sim.state.h !== nothing) ? active_dst(sim.state.h, sim.parity) : nothing
    h_host = h_src === nothing ? nothing : (is_host ? h_src : zeros(FT, size(h_src)...))

    g_src = HasMHD ? active_src(sim.state.g, sim.parity) : nothing
    g_dst = HasMHD ? active_dst(sim.state.g, sim.parity) : nothing
    g_host = g_src === nothing ? nothing : (is_host ? g_src : zeros(FT, size(g_src)...))

    h_w = grid.halo
    inv_mu0 = sim.inv_mu0
    obs = sim.obstacles
    g_orig = sim.dist === nothing ? grid.origin : sim.dist.partition.global_origin
    idx_off = sim.dist === nothing ? ntuple(_ -> 0, Val(D)) : sim.dist.partition.index_offset
    solid_mask_host = obs === nothing ? nothing : (obs.solid_mask isa Array ? obs.solid_mask : Array(obs.solid_mask))
    for I in CartesianIndices(interior_ranges(grid))
        is_sol = solid_mask_host !== nothing && @inbounds(solid_mask_host[I])
        x = SVector{D, FT}(
            ntuple(d -> g_orig[d] + (FT(idx_off[d] + I[d] - h_w) - FT(0.5)) * grid.dx, Val(D)),
        )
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

        if is_vec
            U_vec, F_vec = vectorial_state_and_flux(
                rho_val, u_val, p_val, B_val, B0_val, cparams.gamma, inv_mu0, cparams.boris_inv_cA2,
                cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
            )
            f_mat = SMatrix{Q, C + 2, FT, Q * (C + 2)}(
                ntuple(Val(Q * (C + 2))) do idx
                    i = mod1(idx, Q)
                    m = fld1(idx, Q)
                    equilibrium_vectorial(lat, i, m, U_vec, F_vec)
                end,
            )
            _write_mag!(f_host, I, f_mat)
            B_tot = B_val + B0_val
            u_sq_lab = zero(FT)
            b_sq_tot = zero(FT)
            @inbounds for a in 1:C
                u_sq_lab += u_val[a] * u_val[a]
                if HasMHD
                    b_sq_tot += B_tot[a] * B_tot[a]
                end
            end
            e_mag_tot = HasMHD ? FT(0.5) * inv_mu0 * b_sq_tot : zero(FT)
            E_lab = p_val / (cparams.gamma - one(FT)) + FT(0.5) * rho_val * u_sq_lab + e_mag_tot
            _write_scalar!(T_host, I, T_val)
            _write_scalar!(E_host, I, E_lab)
        else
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
                u0_mag = is_comp ? cparams.U0_ft : zero(SVector{D, FT})
                g_eq_vecs = ntuple(
                    k -> equilibrium_magnetic_glm(
                        lat_m, k, u_tilde, B_val, B_tot, psi_val, sim.glm_ch2, u0_mag, Val(C + 1),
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
                u0_mag = is_comp ? cparams.U0_ft : zero(SVector{D, FT})
                g_eq_vecs = ntuple(k -> equilibrium_magnetic(lat_m, k, u_tilde, B_val, B_tot, u0_mag), Val(Qm))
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

    if sim.dist !== nothing
        _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, phi1_src, phi2_src, h_src, g_src)
        _sync_macro_halos!(
            sim.dist, sim.backend, sim.use_ka_on_cpu,
            fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
            Val(is_comp), Val(HasMHD),
        )
    end

    update_inflow_bcs!(sim.bcs, grid, sim.t, Val(C), sim.backend)
    if is_vec
        apply_vectorial_hydro_bcs!(
            f_src, fields.rho, fields.u, fields.p, fields.B, fields.B0, grid, lat, sim.bcs, cparams,
            Val(C), sim.backend; use_ka = sim.use_ka_on_cpu,
        )
    elseif is_comp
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
            ch2 = sim.glm_ch2,
            u_shift = is_comp ? cparams.U0_ft : zero(SVector{C, FT}),
            B0_arr = (HasMHD && SplitB0) ? fields.B0 : nothing,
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
        if sim.ionosphere !== nothing
            Ionosphere.reset_ionosphere!(sim.ionosphere, obs, sim.backend)
        end
        apply_obstacle_macro_bcs!(
            fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
            obs, Val(C), Val(HasMHD), Val(is_comp), sim.backend; use_ka = sim.use_ka_on_cpu,
        )
        if is_vec
            apply_obstacle_vectorial_bcs!(
                f_src, fields.rho, fields.p, fields.B, fields.B0,
                lat, cparams, obs, sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        else
            apply_obstacle_pop_bcs!(f_src, fields.rho, lat, obs, sim.backend; use_ka = sim.use_ka_on_cpu)
        end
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
    if sim.fine isa NestedInactiveLevel
        if !is_comp && !HasMHD && sim.dist !== nothing
            exchange_halos!(
                fields.u, sim.dist.exchange, sim.dist.partition, sim.dist.comm, sim.backend;
                use_ka = sim.use_ka_on_cpu, tag_base = 610,
            )
        end
        _sync_nested_parent_halos!(sim)
    elseif sim.fine !== nothing
        init_fields!(sim.fine.sim; rho = rho, u = u, p = p, T = T, B = B, psi = psi)
        restrict_to_coarse!(sim, sim.fine)
        _sync_nested_parent_halos!(sim)
        prolongate_ghost_halo!(sim.fine, sim, zero(FT))
    end
    return sim
end

@inline function _filter_bounds(dist::Nothing, bcs, grid, ::Val{D}) where {D}
    return ntuple(
        d -> (bcs.faces[2 * d - 1] isa PeriodicBoundary) ?
            (grid.halo, grid.halo + grid.N[d] + 1) :
            (grid.halo + 1, grid.halo + grid.N[d]),
        Val(D),
    )
end

@inline function _filter_bounds(dist::DistributedSimContext, bcs, grid, ::Val{D}) where {D}
    part = dist.partition
    stab = dist.stabilize_bounds
    return ntuple(
        d -> part.periodic[d] ? (grid.halo, grid.halo + grid.N[d] + 1) : stab[d],
        Val(D),
    )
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
        update_inflow_bcs!(sim.bcs, grid, sim.t, vc, sim.backend)
        if sim.dist !== nothing
            @optional_timeit sim.timer "mpi_halo" begin
                _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, phi1_src, phi2_src, h_src, g_src)
            end
        end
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
        if sim.dist !== nothing
            @optional_timeit sim.timer "mpi_halo" begin
                _sync_macro_halos!(
                    sim.dist, sim.backend, sim.use_ka_on_cpu,
                    fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                    Val(true), vmhd,
                )
            end
        end
        apply_compressible_macro_bcs!(
            fields.rho, fields.u, fields.p, fields.T, fields.B, fields.psi,
            grid, sim.bcs, cparams, vc, sim.backend; use_ka = sim.use_ka_on_cpu,
        )
        if sim.ionosphere !== nothing && (sim.step % sim.ionosphere.couple_every == 0)
            comm_eff = sim.dist === nothing ? nothing : sim.dist.comm
            update_ionosphere!(
                sim.ionosphere, fields.B, sim.field_splitting, obs, grid,
                cparams.inv_mu0, comm_eff, sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
        if obs !== nothing
            apply_obstacle_macro_bcs!(
                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                obs, vc, vmhd, Val(true), sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
    end

    @optional_timeit sim.timer "comp_collide" begin
        stab_bounds = sim.dist === nothing ? nothing : sim.dist.stabilize_bounds
        if cparams.c_hyper > zero(FT)
            if use_cpu_fast
                compressible_collide_cpu!(
                    f_src, f_dst, phi1_dst, phi2_dst, h_src, h_dst, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask,
                )
                if sim.dist !== nothing
                    @optional_timeit sim.timer "mpi_halo" begin
                        _sync_stabilize_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, h_src, fields.shock_sensor)
                    end
                end
                compressible_stabilize_cpu!(
                    f_dst, f_src, h_dst, h_src, fields.shock_sensor,
                    grid, lat, cparams, solid_mask;
                    ir_bounds_override = stab_bounds,
                )
            else
                compressible_collide_ka!(
                    sim.backend, f_src, f_dst, phi1_dst, phi2_dst, h_src, h_dst, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask,
                )
                if sim.dist !== nothing
                    @optional_timeit sim.timer "mpi_halo" begin
                        _sync_stabilize_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, h_src, fields.shock_sensor)
                    end
                end
                compressible_stabilize_ka!(
                    sim.backend, f_dst, f_src, h_dst, h_src, fields.shock_sensor,
                    grid, lat, cparams, solid_mask;
                    ir_bounds_override = stab_bounds,
                )
            end
        elseif cparams.c_filter > zero(FT)
            g_coll_out = D == 1 ? g_src : g_dst
            if use_cpu_fast
                compressible_collide_cpu!(
                    f_src, f_dst, phi1_src, phi1_dst, phi2_src, phi2_dst, h_src, h_dst, g_coll_out, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor, sim.work.filt_weight,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask,
                )
            else
                compressible_collide_ka!(
                    sim.backend, f_src, f_dst, phi1_src, phi1_dst, phi2_src, phi2_dst, h_src, h_dst, g_coll_out, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor, sim.work.filt_weight,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask,
                )
            end
            if sim.dist !== nothing
                @optional_timeit sim.timer "mpi_halo" begin
                    _sync_filter_halos!(
                        sim.dist, sim.backend, sim.use_ka_on_cpu,
                        f_src, phi1_src, phi2_src, h_src, g_src, sim.work.filt_weight,
                    )
                end
            else
                c_mag_v = Val(_glm_flag(cparams) ? C + 1 : C)
                _wrap_periodic_filter_halos!(
                    grid, sim.bcs, sim.backend, sim.use_ka_on_cpu,
                    f_src, phi1_src, phi2_src, h_src, g_src, sim.work.filt_weight,
                    _nq(lat), _nq(lat_t), _nq(lat_m), c_mag_v,
                )
            end
            filt_bounds = _filter_bounds(sim.dist, sim.bcs, grid, Val(D))
            if use_cpu_fast
                compressible_filter_cpu!(
                    f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, g_dst, g_src,
                    sim.work.filt_weight, grid, lat, lat_t, lat_m, cparams, vc, solid_mask;
                    ir_bounds_override = filt_bounds,
                )
            else
                compressible_filter_ka!(
                    sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, g_dst, g_src,
                    sim.work.filt_weight, grid, lat, lat_t, lat_m, cparams, vc, solid_mask;
                    ir_bounds_override = filt_bounds,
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

function _step_vectorial!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    grid = sim.grid
    lat = sim.lattice
    lat_m = sim.magnetic_lattice
    cparams = sim.comp_params
    obs = sim.obstacles
    solid_mask = obs === nothing ? nothing : obs.solid_mask
    f_src = active_src(sim.state.f, sim.parity)
    f_dst = active_dst(sim.state.f, sim.parity)
    g_dst = HasMHD ? active_dst(sim.state.g, sim.parity) : nothing
    g_src = HasMHD ? active_src(sim.state.g, sim.parity) : nothing
    fields = sim.state.fields
    use_cpu_fast = !sim.use_ka_on_cpu && sim.backend isa CPU && f_src isa Array
    vc = Val(C)
    vmhd = Val(HasMHD)

    @optional_timeit sim.timer "vec_bcs" begin
        update_inflow_bcs!(sim.bcs, grid, sim.t, vc, sim.backend)
        if sim.dist !== nothing
            @optional_timeit sim.timer "mpi_halo" begin
                _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, nothing, nothing, nothing, g_src)
            end
        end
        apply_vectorial_hydro_bcs!(
            f_src, fields.rho, fields.u, fields.p, fields.B, fields.B0,
            grid, lat, sim.bcs, cparams, vc, sim.backend; use_ka = sim.use_ka_on_cpu,
        )
        if HasMHD && g_src !== nothing
            apply_magnetic_bcs!(
                g_src, grid, lat_m, sim.bcs, vc, sim.backend;
                use_ka = sim.use_ka_on_cpu,
                ch2 = cparams.glm_ch2,
                u_shift = cparams.U0_ft,
                B0_arr = SplitB0 ? fields.B0 : nothing,
            )
        end
        if obs !== nothing
            apply_obstacle_vectorial_bcs!(
                f_src, fields.rho, fields.p, fields.B, fields.B0,
                lat, cparams, obs, sim.backend; use_ka = sim.use_ka_on_cpu,
            )
            if HasMHD && g_src !== nothing
                apply_obstacle_magnetic_bcs!(
                    g_src, lat_m, obs, vc, sim.backend; use_ka = sim.use_ka_on_cpu,
                )
            end
        end
    end

    @optional_timeit sim.timer "vec_pull_moments" begin
        if use_cpu_fast
            vectorial_pull_moments_cpu!(
                f_dst, f_src, g_dst, g_src,
                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B,
                fields.B0, fields.psi, sim.work.floor_hits, grid, lat, lat_m, cparams, sim.forcing, vc,
                solid_mask,
            )
        else
            vectorial_pull_moments_ka!(
                sim.backend, f_dst, f_src, g_dst, g_src,
                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B,
                fields.B0, fields.psi, sim.work.floor_hits, grid, lat, lat_m, cparams, sim.forcing, vc,
                solid_mask,
            )
        end
    end

    @optional_timeit sim.timer "vec_macro_bcs" begin
        if sim.dist !== nothing
            @optional_timeit sim.timer "mpi_halo" begin
                _sync_macro_halos!(
                    sim.dist, sim.backend, sim.use_ka_on_cpu,
                    fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                    Val(true), vmhd,
                )
            end
        end
        apply_compressible_macro_bcs!(
            fields.rho, fields.u, fields.p, fields.T, fields.B, fields.psi,
            grid, sim.bcs, cparams, vc, sim.backend; use_ka = sim.use_ka_on_cpu,
        )
        if sim.ionosphere !== nothing && (sim.step % sim.ionosphere.couple_every == 0)
            comm_eff = sim.dist === nothing ? nothing : sim.dist.comm
            update_ionosphere!(
                sim.ionosphere, fields.B, sim.field_splitting, obs, grid,
                cparams.inv_mu0, comm_eff, sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
        if obs !== nothing
            apply_obstacle_macro_bcs!(
                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                obs, vc, vmhd, Val(true), sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
    end

    @optional_timeit sim.timer "vec_collide" begin
        if use_cpu_fast
            vectorial_collide_cpu!(
                f_dst, g_dst, fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                fields.psi, fields.shock_sensor, grid, lat, lat_m, cparams, sim.forcing, vc,
                solid_mask,
            )
        else
            vectorial_collide_ka!(
                sim.backend, f_dst, g_dst, fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                fields.psi, fields.shock_sensor, grid, lat, lat_m, cparams, sim.forcing, vc,
                solid_mask,
            )
        end
    end
    return nothing
end

function _sync_nested_parent_halos!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    sim.dist === nothing && return nothing
    is_comp = sim.comp_params !== nothing
    is_vec = is_comp && _is_vectorial(sim.comp_params)
    f_src = active_src(sim.state.f, sim.parity)
    phi1_src = (C - D >= 1 && !is_vec && sim.state.phi !== nothing) ? active_src(sim.state.phi[1], sim.parity) : nothing
    phi2_src = (C - D >= 2 && !is_vec && sim.state.phi !== nothing) ? active_src(sim.state.phi[2], sim.parity) : nothing
    h_src = (is_comp && !is_vec && sim.state.h !== nothing) ? active_src(sim.state.h, sim.parity) : nothing
    g_src = HasMHD ? active_src(sim.state.g, sim.parity) : nothing
    fields = sim.state.fields
    @optional_timeit sim.timer "mpi_halo" begin
        _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, phi1_src, phi2_src, h_src, g_src)
        _sync_macro_halos!(
            sim.dist, sim.backend, sim.use_ka_on_cpu,
            fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
            Val(is_comp), Val(HasMHD),
        )
    end
    return nothing
end

"""
    step!(sim::Simulation{D, C, FT, HasMHD, SplitB0})

Advance the simulation by one lattice time step `Δt_lat = 1` (`sim.dt` in physical time).
When `sim` has `2:1` nested refinement levels (`sim.fine !== nothing`), executes recursive
acoustic-scaling Berger–Oliger sub-cycling (2 fine sub-steps per coarse step with
space-time prolongation and conservative fine-to-coarse restriction).
"""
function step!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    if sim.fine === nothing
        return _step_single_level!(sim)
    elseif sim.fine isa NestedInactiveLevel
        _step_single_level!(sim)
        _sync_nested_parent_halos!(sim)
        if sim.comp_params === nothing && !HasMHD && sim.dist !== nothing
            exchange_halos!(
                sim.state.fields.u, sim.dist.exchange, sim.dist.partition, sim.dist.comm, sim.backend;
                use_ka = sim.use_ka_on_cpu, tag_base = 610,
            )
        end
        _sync_nested_parent_halos!(sim)
        return sim
    end
    @optional_timeit sim.timer "nested_prolong" prolongate_ghost_halo!(sim.fine, sim, zero(FT))
    @optional_timeit sim.timer "nested_reflux" begin
        reflux_record_coarse!(sim, sim.fine)
        reflux_record_fine!(sim.fine)
    end
    _step_single_level!(sim)
    step!(sim.fine.sim)
    _sync_nested_parent_halos!(sim)
    @optional_timeit sim.timer "nested_prolong" prolongate_ghost_halo!(sim.fine, sim, FT(0.5))
    @optional_timeit sim.timer "nested_reflux" reflux_record_fine!(sim.fine)
    step!(sim.fine.sim)
    @optional_timeit sim.timer "nested_restrict" restrict_to_coarse!(sim, sim.fine)
    @optional_timeit sim.timer "nested_reflux" reflux_apply_coarse!(sim, sim.fine)
    _sync_nested_parent_halos!(sim)
    return sim
end

function _step_single_level!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    if sim.comp_params !== nothing
        if _is_vectorial(sim.comp_params)
            _step_vectorial!(sim)
        else
            _step_compressible!(sim)
        end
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
        if sim.dist !== nothing
            @optional_timeit sim.timer "mpi_halo" begin
                _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, nothing, nothing, nothing, nothing)
            end
        end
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
                if sim.dist !== nothing
                    @optional_timeit sim.timer "mpi_halo" begin
                        if obs !== nothing
                            _sync_macro_halos!(
                                sim.dist, sim.backend, sim.use_ka_on_cpu,
                                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                                Val(false), Val(false),
                            )
                        else
                            _sync_vel_only_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, fields.u)
                        end
                    end
                end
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
            if sim.dist !== nothing
                @optional_timeit sim.timer "mpi_halo" begin
                    _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, nothing, phi1_src, phi2_src, nothing, g_src)
                end
            end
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
                    g_src, grid, lat_m, sim.bcs, vc, sim.backend;
                    use_ka = sim.use_ka_on_cpu, ch2 = sim.glm_ch2,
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

        has_hall = HasMHD && sim.hall_di > zero(FT)
        has_glm = HasMHD && !isempty(fields.psi)
        d_psi_half = has_glm ? sqrt(sim.glm_damping) : one(FT)
        if sim.collision isa HRRCollision || has_hall
            @optional_timeit sim.timer "hrr_pull_moments_mhd" begin
                if use_cpu_fast
                    if has_glm
                        hrr_pull_moments_mhd_cpu!(
                            f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B,
                            grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask,
                            fields.psi, d_psi_half, Val(true),
                        )
                    else
                        hrr_pull_moments_mhd_cpu!(
                            f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B,
                            grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask,
                        )
                    end
                else
                    if has_glm
                        hrr_pull_moments_mhd_ka!(
                            sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B,
                            grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask,
                            fields.psi, d_psi_half, Val(true),
                        )
                    else
                        hrr_pull_moments_mhd_ka!(
                            sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B,
                            grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask,
                        )
                    end
                end
            end
            @optional_timeit sim.timer "hrr_grad_u" begin
                if sim.dist !== nothing
                    @optional_timeit sim.timer "mpi_halo" begin
                        if obs !== nothing || has_hall
                            _sync_macro_halos!(
                                sim.dist, sim.backend, sim.use_ka_on_cpu,
                                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                                Val(false), vmhd,
                            )
                        else
                            _sync_vel_only_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, fields.u)
                        end
                    end
                end
                if sim.collision isa HRRCollision
                    apply_velocity_bcs!(
                        fields.u, grid, sim.bcs, vc, sim.backend; use_ka = sim.use_ka_on_cpu
                    )
                end
                if has_hall
                    apply_magnetic_field_bcs!(
                        fields.B, grid, sim.bcs, vc, sim.backend; use_ka = sim.use_ka_on_cpu
                    )
                end
                if obs !== nothing
                    apply_obstacle_macro_bcs!(
                        fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                        obs, vc, vmhd, Val(false), sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
                if sim.collision isa HRRCollision
                    if use_cpu_fast
                        compute_grad_u_cpu!(sim.work.grad_u, fields.u, grid, vc, solid_mask)
                    else
                        compute_grad_u_ka!(sim.backend, sim.work.grad_u, fields.u, grid, vc, solid_mask)
                    end
                end
            end
            @optional_timeit sim.timer "hrr_collide_mhd" begin
                if use_cpu_fast
                    if has_glm
                        hrr_collide_mhd_cpu!(
                            f_dst, phi1_dst, phi2_dst, g_dst,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask, sim.hall_di,
                            fields.psi, sim.tau_psi, sim.glm_ch2, d_psi_half, Val(true),
                        )
                    else
                        hrr_collide_mhd_cpu!(
                            f_dst, phi1_dst, phi2_dst, g_dst,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask, sim.hall_di,
                        )
                    end
                else
                    if has_glm
                        hrr_collide_mhd_ka!(
                            sim.backend, f_dst, phi1_dst, phi2_dst, g_dst,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask, sim.hall_di,
                            fields.psi, sim.tau_psi, sim.glm_ch2, d_psi_half, Val(true),
                        )
                    else
                        hrr_collide_mhd_ka!(
                            sim.backend, f_dst, phi1_dst, phi2_dst, g_dst,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask, sim.hall_di,
                        )
                    end
                end
            end
        else
            @optional_timeit sim.timer "pull_collide_mhd" begin
                if use_cpu_fast
                    if has_glm
                        step_mhd_cpu!(
                            f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask,
                            fields.psi, sim.tau_psi, sim.glm_ch2, d_psi_half, Val(true),
                        )
                    else
                        step_mhd_cpu!(
                            f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask,
                        )
                    end
                else
                    if has_glm
                        step_mhd_ka!(
                            sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask,
                            fields.psi, sim.tau_psi, sim.glm_ch2, d_psi_half, Val(true),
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
    n_lvl = num_levels(sim)
    has_iono = finest_level(sim).ionosphere !== nothing
    lvl_str = n_lvl > 1 ? ", levels=$n_lvl" : ""
    iono_str = has_iono ? ", iono=true" : ""
    print(
        io,
        "Simulation($(D)D$(C)C, $FT, N=$(sim.grid.N), comp=$comp_flag, mhd=$HasMHD, splitB0=$SplitB0, obs=$n_obs$(lvl_str)$(iono_str), step=$(sim.step), t=$(sim.t))",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    n_obs = sim.obstacles === nothing ? 0 : length(sim.obstacles.obstacles)
    comp_flag = sim.comp_params !== nothing
    n_lvl = num_levels(sim)
    has_iono = finest_level(sim).ionosphere !== nothing
    lvl_str = n_lvl > 1 ? ", levels=$n_lvl" : ""
    iono_str = has_iono ? ", ionosphere=true" : ""
    print(
        io,
        "Simulation{$(D)D$(C)C, $FT}(N=$(sim.grid.N), compressible=$comp_flag, mhd=$HasMHD, split_b0=$SplitB0, obstacles=$n_obs$(lvl_str)$(iono_str), step=$(sim.step), t=$(sim.t))",
    )
    return nothing
end

"""
    reset_timer!(sim::Simulation)
    reset_timer!(to::TimerOutput)

Reset timing counters on `sim.timer` (recursively across active nested levels; no-op if
`sim.timer === nothing`) or on `TimerOutput`.
"""
function TimerOutputs.reset_timer!(sim::Simulation)
    sim.timer === nothing || TimerOutputs.reset_timer!(sim.timer)
    if sim.fine isa NestedLevel
        TimerOutputs.reset_timer!(sim.fine.sim)
    end
    return nothing
end

"""
    print_timer([io::IO = stdout, ] sim::Simulation; kwargs...)
    print_timer([io::IO = stdout, ] to::TimerOutput; kwargs...)

Print formatted `TimerOutputs` breakdown for `sim.timer` (or notify when profiling is disabled).
"""
function TimerOutputs.print_timer(io::IO, sim::Simulation; kwargs...)
    if sim.timer === nothing
        println(io, "Simulation timer profiling is disabled (construct Simulation(..., enable_timer=true)).")
        return nothing
    end
    TimerOutputs.print_timer(io, sim.timer; kwargs...)
    return nothing
end
TimerOutputs.print_timer(sim::Simulation; kwargs...) = TimerOutputs.print_timer(stdout, sim; kwargs...)

function Ionosphere.compute_cross_polar_cap_potential(sim::Simulation)
    leaf = finest_level(sim)
    if sim.dist === nothing
        leaf.ionosphere !== nothing || throw(ArgumentError("Simulation has no IonosphereModel attached."))
        return compute_cross_polar_cap_potential(leaf.ionosphere)
    end
    comm = sim.dist.comm
    has_any = global_reduce(leaf.ionosphere !== nothing ? 1 : 0, +, comm) > 0
    has_any || throw(ArgumentError("Simulation has no IonosphereModel attached."))
    loc = leaf.ionosphere !== nothing ? compute_cross_polar_cap_potential(leaf.ionosphere) : (north = 0.0, south = 0.0)
    return (
        north = global_reduce(Float64(loc.north), max, comm),
        south = global_reduce(Float64(loc.south), max, comm),
    )
end

end # module SimulationModule
