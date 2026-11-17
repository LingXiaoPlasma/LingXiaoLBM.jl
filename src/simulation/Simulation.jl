module SimulationModule

using KernelAbstractions: CPU, synchronize
using StaticArrays: SVector
using TimerOutputs: TimerOutput, reset_timer!, print_timer
using ..Boundaries: DomainBoundaries, apply_population_bcs!, apply_velocity_bcs!, materialize_bcs
using ..Collisions:
    AbstractCollisionModel, HRRCollision, collision_tau, needs_grad_u
using ..Distributions:
    active_dst, active_src, allocate_state_bundle
using ..Equilibrium: compute_stress_deviator, equilibrium_hydro
using ..Forcing:
    AbstractForcing, AbstractForcingScheme, GuoForcing, NoForcing
using ..Grids: UniformGrid, cell_coord, interior_ranges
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
using ..Lattices: D1Q3, D2Q9, D3Q19, VelocitySet
using ..TimerUtils: @optional_timeit
using ..TurbulenceLES: AbstractTurbulenceModel, NoTurbulenceModel
using ..Units: LBMUnits
using ..Workspace: create_step_workspace

export Simulation,
    init_fields!,
    step!,
    run_simulation!,
    reset_timer!,
    print_timer

"""
    Simulation{D, C, FT, Grid, Lat, State, Coll, Force, Scheme, LES, BCs, Units, Backend, Work}

High-level LBM simulation state bundling grid, compile-time velocity sets, double-buffered
SoA state arrays, collision/forcing/turbulence operators, boundary conditions, units,
backend, and zero-allocation workspace. Internal field and population arrays operate in
lattice units (`dx_lat = 1, dt_lat = 1`); `units` converts to/from physical units.
"""
mutable struct Simulation{
        D,
        C,
        FT <: AbstractFloat,
        Grid,
        Lat,
        State,
        Coll,
        Force,
        Scheme,
        LES,
        BCs,
        UnitsT,
        Backend,
        Work,
    }
    grid::Grid
    lattice::Lat
    state::State
    collision::Coll
    forcing::Force
    forcing_scheme::Scheme
    les::LES
    bcs::BCs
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

function Simulation(
        backend = CPU();
        dim::Integer = 2,
        n_comp::Integer = dim,
        N::Union{Integer, Tuple{Vararg{Integer}}} = ntuple(_ -> 16, Int(dim)),
        bounds::Union{Nothing, Tuple{Vararg{Tuple{Real, Real}}}} = nothing,
        dx::Union{Nothing, Real} = nothing,
        lattice::Union{Nothing, VelocitySet} = nothing,
        collision::Union{Nothing, AbstractCollisionModel} = nothing,
        forcing::AbstractForcing = NoForcing(),
        forcing_scheme::AbstractForcingScheme = GuoForcing(),
        les::AbstractTurbulenceModel = NoTurbulenceModel(),
        bcs::Union{Nothing, DomainBoundaries} = nothing,
        units::Union{Nothing, LBMUnits} = nothing,
        use_ka_on_cpu::Bool = false,
        enable_timer::Bool = false,
        FT::Type{<:AbstractFloat} = Float64,
        metadata::Dict{String, Any} = Dict{String, Any}(),
    )
    D = Int(dim)
    C = Int(n_comp)
    1 <= D <= C <= 3 || throw(ArgumentError("Must satisfy 1 <= dim <= n_comp <= 3, got D=$D, C=$C"))

    lat = lattice === nothing ? _default_hydro_lattice(D, FT) : lattice
    N_tup = N isa Integer ? ntuple(_ -> Int(N), D) : NTuple{D, Int}(Int.(N))
    grid = UniformGrid(N_tup; halo = lat.halo, bounds = bounds, dx = dx, FT = FT)

    coll = collision === nothing ? HRRCollision(; tau = 0.8, FT = FT) : collision
    bcs_raw = bcs === nothing ? DomainBoundaries(D) : bcs
    bcs_resolved = materialize_bcs(bcs_raw, grid, Val(C), backend)
    units_resolved = if units === nothing
        tau_val = collision_tau(coll)
        nu_val = lat.cs2 * (tau_val - FT(0.5))
        LBMUnits(; dx = grid.dx, dt = FT(1), nu_lat = nu_val, tau_f = tau_val, FT = FT)
    else
        units
    end

    state = allocate_state_bundle(backend, grid, lat, Val(C))
    work = create_step_workspace(backend, grid, Val(C); need_grad_u = needs_grad_u(coll))
    timer = enable_timer ? TimerOutput() : nothing

    return Simulation{
        D,
        C,
        FT,
        typeof(grid),
        typeof(lat),
        typeof(state),
        typeof(coll),
        typeof(forcing),
        typeof(forcing_scheme),
        typeof(les),
        typeof(bcs_resolved),
        typeof(units_resolved),
        typeof(backend),
        typeof(work),
    }(
        grid,
        lat,
        state,
        coll,
        forcing,
        forcing_scheme,
        les,
        bcs_resolved,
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

"""
    init_fields!(sim::Simulation{D, C, FT}; rho=1.0, u=0.0)

Initialize macroscopic fields and post-collision equilibrium populations `f*` consistently
across all grid points (and synchronize boundary ghost halos). `rho` and `u` may be constants
or callables `f(x::SVector{D, FT})` returning lattice-unit values.
"""
function init_fields!(
        sim::Simulation{D, C, FT};
        rho::Union{Real, Function} = one(FT),
        u::Union{Real, NTuple{C, Real}, SVector{C, <:Real}, Function} = ntuple(_ -> zero(FT), C),
    ) where {D, C, FT}
    grid = sim.grid
    lat = sim.lattice
    f_src = active_src(sim.state.f, sim.parity)
    f_dst = active_dst(sim.state.f, sim.parity)
    fields = sim.state.fields
    Q = length(lat.w)
    z_vec = zero(SVector{C, FT})

    is_host = sim.backend isa CPU && f_src isa Array
    f_host = is_host ? f_src : zeros(FT, size(f_src)...)
    rho_host = is_host ? fields.rho : zeros(FT, size(fields.rho)...)
    u_host = is_host ? fields.u : zeros(FT, size(fields.u)...)
    p_host = is_host ? fields.p : zeros(FT, size(fields.p)...)

    h = grid.halo
    for I in CartesianIndices(interior_ranges(grid))
        x = SVector{D, FT}(ntuple(d -> cell_coord(grid, d, I[d] - h), Val(D)))
        rho_val = rho isa Function ? FT(rho(x)) : FT(rho)
        u_val = if u isa Function
            raw = u(x)
            raw isa Number ? SVector{C, FT}(ntuple(a -> a == 1 ? FT(raw) : zero(FT), Val(C))) :
                SVector{C, FT}(FT.(raw))
        elseif u isa Real
            SVector{C, FT}(ntuple(a -> a == 1 ? FT(u) : zero(FT), Val(C)))
        else
            SVector{C, FT}(FT.(u))
        end

        p_val = rho_val * lat.cs2
        _write_scalar!(rho_host, I, rho_val)
        _write_scalar!(p_host, I, p_val)
        _write_vec!(u_host, I, u_val)

        pi_dev = compute_stress_deviator(
            rho_val, u_val, p_val, z_vec, z_vec, one(FT), lat.cs2, Val(D), Val(false), Val(false)
        )
        f_eq = SVector{Q, FT}(
            ntuple(i -> equilibrium_hydro(lat, i, rho_val, u_val, pi_dev, Val(false)), Val(Q)),
        )
        _write_pop!(f_host, I, f_eq)
    end

    if !is_host
        copyto!(f_src, f_host)
        copyto!(fields.rho, rho_host)
        copyto!(fields.u, u_host)
        copyto!(fields.p, p_host)
    end
    copyto!(f_dst, f_src)
    apply_population_bcs!(
        f_src, fields.rho, fields.u, grid, lat, sim.bcs, Val(C), sim.backend; use_ka = sim.use_ka_on_cpu
    )
    apply_velocity_bcs!(fields.u, grid, sim.bcs, Val(C), sim.backend; use_ka = sim.use_ka_on_cpu)
    return sim
end

"""
    step!(sim::Simulation{D, C, FT})

Advance the simulation by one lattice time step `Δt_lat = 1` (`sim.dt` in physical time).
"""
function step!(sim::Simulation{D, C, FT}) where {D, C, FT}
    grid = sim.grid
    lat = sim.lattice
    f_src = active_src(sim.state.f, sim.parity)
    f_dst = active_dst(sim.state.f, sim.parity)
    fields = sim.state.fields
    use_cpu_fast = !sim.use_ka_on_cpu && sim.backend isa CPU && f_src isa Array

    @optional_timeit sim.timer "bcs" begin
        apply_population_bcs!(
            f_src, fields.rho, fields.u, grid, lat, sim.bcs, Val(C), sim.backend;
            use_ka = sim.use_ka_on_cpu,
        )
    end

    if sim.collision isa HRRCollision
        @optional_timeit sim.timer "hrr_pull_moments" begin
            if use_cpu_fast
                hrr_pull_moments_hydro_cpu!(
                    f_dst, f_src, fields.rho, fields.u, fields.p, grid, lat, sim.forcing, Val(C)
                )
            else
                hrr_pull_moments_hydro_ka!(
                    sim.backend, f_dst, f_src, fields.rho, fields.u, fields.p, grid, lat, sim.forcing, Val(C)
                )
            end
        end
        @optional_timeit sim.timer "hrr_grad_u" begin
            apply_velocity_bcs!(
                fields.u, grid, sim.bcs, Val(C), sim.backend; use_ka = sim.use_ka_on_cpu
            )
            if use_cpu_fast
                compute_grad_u_cpu!(sim.work.grad_u, fields.u, grid, Val(C))
            else
                compute_grad_u_ka!(sim.backend, sim.work.grad_u, fields.u, grid, Val(C))
            end
        end
        @optional_timeit sim.timer "hrr_collide" begin
            if use_cpu_fast
                hrr_collide_hydro_cpu!(
                    f_dst,
                    fields.rho,
                    fields.u,
                    fields.p,
                    sim.work.grad_u,
                    grid,
                    lat,
                    sim.collision,
                    sim.forcing,
                    sim.forcing_scheme,
                    sim.les,
                    Val(C),
                )
            else
                hrr_collide_hydro_ka!(
                    sim.backend,
                    f_dst,
                    fields.rho,
                    fields.u,
                    fields.p,
                    sim.work.grad_u,
                    grid,
                    lat,
                    sim.collision,
                    sim.forcing,
                    sim.forcing_scheme,
                    sim.les,
                    Val(C),
                )
            end
        end
    else
        @optional_timeit sim.timer "pull_collide" begin
            if use_cpu_fast
                step_hydro_cpu!(
                    f_dst,
                    f_src,
                    fields.rho,
                    fields.u,
                    fields.p,
                    grid,
                    lat,
                    sim.collision,
                    sim.forcing,
                    sim.forcing_scheme,
                    sim.les,
                    Val(C),
                )
            else
                step_hydro_ka!(
                    sim.backend,
                    f_dst,
                    f_src,
                    fields.rho,
                    fields.u,
                    fields.p,
                    grid,
                    lat,
                    sim.collision,
                    sim.forcing,
                    sim.forcing_scheme,
                    sim.les,
                    Val(C),
                )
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

end # module SimulationModule
