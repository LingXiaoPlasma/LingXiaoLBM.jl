module Diagnostics

using StaticArrays: SVector
using ..Boundaries: InternalRankBoundary, PeriodicBoundary
using ..Bouzidi: compute_obstacle_force, compute_obstacle_torque
using ..DistributedDomain: exchange_halos!, global_reduce
using ..Grids: UniformGrid, interior_ranges
using ..NestedRefinement: NestedInactiveLevel, NestedLevel, NestedPatchGroup
using ..SimulationModule: Simulation

export compute_total_mass,
    compute_total_momentum,
    compute_kinetic_energy,
    compute_magnetic_energy,
    compute_internal_energy,
    compute_total_energy,
    compute_divergence_B,
    compute_current_density_field,
    compute_reconnection_rate,
    compute_obstacle_force,
    compute_obstacle_torque

@inline _as_host(a::Array) = a
@inline _as_host(a::AbstractArray) = Array(a)

@inline _read_s(arr::Array{FT, 1}, I::CartesianIndex{1}) where {FT} = @inbounds arr[I[1]]
@inline _read_s(arr::Array{FT, 2}, I::CartesianIndex{2}) where {FT} = @inbounds arr[I[1], I[2]]
@inline _read_s(arr::Array{FT, 3}, I::CartesianIndex{3}) where {FT} = @inbounds arr[I[1], I[2], I[3]]

@inline _read_vc(arr::Array{FT, 2}, I::CartesianIndex{1}, a::Int) where {FT} = @inbounds arr[I[1], a]
@inline _read_vc(arr::Array{FT, 3}, I::CartesianIndex{2}, a::Int) where {FT} = @inbounds arr[I[1], I[2], a]
@inline _read_vc(arr::Array{FT, 4}, I::CartesianIndex{3}, a::Int) where {FT} = @inbounds arr[I[1], I[2], I[3], a]

@inline _shift(I::CartesianIndex{1}, ::Int, s::Int) = CartesianIndex(I[1] + s)
@inline _shift(I::CartesianIndex{2}, d::Int, s::Int) =
    d == 1 ? CartesianIndex(I[1] + s, I[2]) : CartesianIndex(I[1], I[2] + s)
@inline _shift(I::CartesianIndex{3}, d::Int, s::Int) =
    d == 1 ? CartesianIndex(I[1] + s, I[2], I[3]) :
    (d == 2 ? CartesianIndex(I[1], I[2] + s, I[3]) : CartesianIndex(I[1], I[2], I[3] + s))

@inline function _solid_host(sim::Simulation)
    obs = sim.obstacles
    return obs === nothing ? nothing : _as_host(obs.solid_mask)
end

@inline function _is_solid_cell(mask::Nothing, ::CartesianIndex)
    return false
end

@inline function _is_solid_cell(mask::Array{Bool, D}, I::CartesianIndex{D}) where {D}
    return @inbounds mask[I]
end

function _wrap_periodic_host_b!(B::Array{FT, 2}, bcs, grid::UniformGrid{1, FT}) where {FT}
    h = grid.halo
    N1 = grid.N[1]
    C = size(B, 2)
    if bcs.faces[1] isa PeriodicBoundary
        @inbounds for c in 1:C, k in 1:h
            B[h + 1 - k, c] = B[h + N1 + 1 - k, c]
            B[h + N1 + k, c] = B[h + k, c]
        end
    end
    return B
end

function _wrap_periodic_host_b!(B::Array{FT, 3}, bcs, grid::UniformGrid{2, FT}) where {FT}
    h = grid.halo
    N1, N2 = grid.N
    N1_tot, N2_tot = grid.N_tot
    C = size(B, 3)
    if bcs.faces[1] isa PeriodicBoundary
        @inbounds for c in 1:C, iy in 1:N2_tot, k in 1:h
            B[h + 1 - k, iy, c] = B[h + N1 + 1 - k, iy, c]
            B[h + N1 + k, iy, c] = B[h + k, iy, c]
        end
    end
    if bcs.faces[3] isa PeriodicBoundary
        @inbounds for c in 1:C, k in 1:h, ix in 1:N1_tot
            B[ix, h + 1 - k, c] = B[ix, h + N2 + 1 - k, c]
            B[ix, h + N2 + k, c] = B[ix, h + k, c]
        end
    end
    return B
end

function _wrap_periodic_host_b!(B::Array{FT, 4}, bcs, grid::UniformGrid{3, FT}) where {FT}
    h = grid.halo
    N1, N2, N3 = grid.N
    N1_tot, N2_tot, N3_tot = grid.N_tot
    C = size(B, 4)
    if bcs.faces[1] isa PeriodicBoundary
        @inbounds for c in 1:C, iz in 1:N3_tot, iy in 1:N2_tot, k in 1:h
            B[h + 1 - k, iy, iz, c] = B[h + N1 + 1 - k, iy, iz, c]
            B[h + N1 + k, iy, iz, c] = B[h + k, iy, iz, c]
        end
    end
    if bcs.faces[3] isa PeriodicBoundary
        @inbounds for c in 1:C, iz in 1:N3_tot, k in 1:h, ix in 1:N1_tot
            B[ix, h + 1 - k, iz, c] = B[ix, h + N2 + 1 - k, iz, c]
            B[ix, h + N2 + k, iz, c] = B[ix, h + k, iz, c]
        end
    end
    if bcs.faces[5] isa PeriodicBoundary
        @inbounds for c in 1:C, k in 1:h, iy in 1:N2_tot, ix in 1:N1_tot
            B[ix, iy, h + 1 - k, c] = B[ix, iy, h + N3 + 1 - k, c]
            B[ix, iy, h + N3 + k, c] = B[ix, iy, h + k, c]
        end
    end
    return B
end

function _host_B_with_halos(sim::Simulation)
    if sim.comp_params === nothing
        if sim.dist !== nothing
            exchange_halos!(
                sim.state.fields.B, sim.dist.exchange, sim.dist.partition, sim.dist.comm, sim.backend;
                use_ka = sim.use_ka_on_cpu,
            )
            return _as_host(sim.state.fields.B)
        else
            B = copy(_as_host(sim.state.fields.B))
            return _wrap_periodic_host_b!(B, sim.bcs, sim.grid)
        end
    else
        return _as_host(sim.state.fields.B)
    end
end

@inline _is_covered_cell(::Nothing, ::CartesianIndex) = false
@inline _is_covered_cell(cov::AbstractArray{Bool}, I::CartesianIndex) = @inbounds cov[I]

function _covered_host_mask(sim::Simulation{D}, multilevel::Bool) where {D}
    if !multilevel || sim.fine === nothing || sim.fine isa NestedInactiveLevel
        return nothing
    end
    cov = falses(sim.grid.N_tot...)
    h = sim.grid.halo
    patches = sim.fine isa NestedPatchGroup ? sim.fine.patches : (sim.fine,)
    for lvl in patches
        lvl isa NestedLevel || continue
        ranges = if lvl.repartition === nothing
            ntuple(d -> (first(lvl.parent_ranges[d]) + h):(last(lvl.parent_ranges[d]) + h), Val(D))
        else
            c_own = lvl.repartition.c_own_global
            g_pr = lvl.repartition.global_p_ranges
            off = sim.dist.partition.index_offset
            ntuple(
                d -> (max(first(c_own[d]), first(g_pr[d])) - off[d] + h):(min(last(c_own[d]), last(g_pr[d])) - off[d] + h),
                Val(D),
            )
        end
        if all(r -> first(r) <= last(r), ranges)
            @inbounds cov[ranges...] .= true
        end
    end
    return cov
end

@inline function _accum_fine_levels(f, sim::Simulation, acc::T, multilevel::Bool) where {T}
    if !multilevel || sim.fine === nothing || sim.fine isa NestedInactiveLevel
        return acc
    end
    patches = sim.fine isa NestedPatchGroup ? sim.fine.patches : (sim.fine,)
    out = acc
    for lvl in patches
        lvl isa NestedLevel || continue
        out = out + f(lvl.sim, true)
    end
    return out
end

@inline _solid_device(sim::Simulation) = sim.obstacles === nothing ? nothing : sim.obstacles.solid_mask

function _device_sum_scalar(arr, ir, mask)
    if mask === nothing
        return mapreduce(Float64, +, @view(arr[ir...]); init = 0.0)
    else
        return mapreduce(
            (v, mk) -> ifelse(mk, 0.0, Float64(v)), +,
            @view(arr[ir...]), @view(mask[ir...]); init = 0.0,
        )
    end
end

function _local_total_mass(sim::Simulation{D, C, FT}, multilevel::Bool) where {D, C, FT}
    cov = _covered_host_mask(sim, multilevel)
    acc = if !(sim.state.fields.rho isa Array) && cov === nothing
        ir = interior_ranges(sim.grid)
        _device_sum_scalar(sim.state.fields.rho, ir, _solid_device(sim))
    else
        rho = _as_host(sim.state.fields.rho)
        mask = _solid_host(sim)
        s = 0.0
        for I in CartesianIndices(interior_ranges(sim.grid))
            (_is_solid_cell(mask, I) || _is_covered_cell(cov, I)) && continue
            s += Float64(_read_s(rho, I))
        end
        s
    end
    val = acc * (Float64(sim.grid.dx)^D)
    return _accum_fine_levels(_local_total_mass, sim, val, multilevel)
end

function _local_total_momentum(sim::Simulation{D, C, FT}, multilevel::Bool) where {D, C, FT}
    cov = _covered_host_mask(sim, multilevel)
    acc = if !(sim.state.fields.rho isa Array) && cov === nothing
        ir = interior_ranges(sim.grid)
        rho_d = sim.state.fields.rho
        u_d = sim.state.fields.u
        mask_d = _solid_device(sim)
        SVector{C, Float64}(
            ntuple(Val(C)) do a
                if mask_d === nothing
                    mapreduce(
                        (r, ua) -> Float64(r) * Float64(ua), +,
                        @view(rho_d[ir...]), @view(u_d[ir..., a]); init = 0.0,
                    )
                else
                    mapreduce(
                        (r, ua, mk) -> ifelse(mk, 0.0, Float64(r) * Float64(ua)), +,
                        @view(rho_d[ir...]), @view(u_d[ir..., a]), @view(mask_d[ir...]); init = 0.0,
                    )
                end
            end,
        )
    else
        rho = _as_host(sim.state.fields.rho)
        u = _as_host(sim.state.fields.u)
        mask = _solid_host(sim)
        s = zero(SVector{C, Float64})
        for I in CartesianIndices(interior_ranges(sim.grid))
            (_is_solid_cell(mask, I) || _is_covered_cell(cov, I)) && continue
            r = Float64(_read_s(rho, I))
            uv = SVector{C, Float64}(ntuple(a -> Float64(_read_vc(u, I, a)), Val(C)))
            s += r * uv
        end
        s
    end
    val = acc * (Float64(sim.grid.dx)^D)
    return _accum_fine_levels(_local_total_momentum, sim, val, multilevel)
end

function _local_kinetic_energy(sim::Simulation{D, C, FT}, multilevel::Bool) where {D, C, FT}
    cov = _covered_host_mask(sim, multilevel)
    acc = if !(sim.state.fields.rho isa Array) && cov === nothing
        ir = interior_ranges(sim.grid)
        rho_d = sim.state.fields.rho
        u_d = sim.state.fields.u
        mask_d = _solid_device(sim)
        s = 0.0
        for a in 1:C
            s += if mask_d === nothing
                mapreduce(
                    (r, ua) -> Float64(r) * Float64(ua) * Float64(ua), +,
                    @view(rho_d[ir...]), @view(u_d[ir..., a]); init = 0.0,
                )
            else
                mapreduce(
                    (r, ua, mk) -> ifelse(mk, 0.0, Float64(r) * Float64(ua) * Float64(ua)), +,
                    @view(rho_d[ir...]), @view(u_d[ir..., a]), @view(mask_d[ir...]); init = 0.0,
                )
            end
        end
        0.5 * s
    else
        rho = _as_host(sim.state.fields.rho)
        u = _as_host(sim.state.fields.u)
        mask = _solid_host(sim)
        s = 0.0
        for I in CartesianIndices(interior_ranges(sim.grid))
            (_is_solid_cell(mask, I) || _is_covered_cell(cov, I)) && continue
            r = Float64(_read_s(rho, I))
            usq = 0.0
            for a in 1:C
                ua = Float64(_read_vc(u, I, a))
                usq += ua * ua
            end
            s += 0.5 * r * usq
        end
        s
    end
    val = acc * (Float64(sim.grid.dx)^D)
    return _accum_fine_levels(_local_kinetic_energy, sim, val, multilevel)
end

function _local_magnetic_energy(sim::Simulation{D, C, FT, HasMHD, SplitB0}, total_field::Bool, multilevel::Bool) where {D, C, FT, HasMHD, SplitB0}
    HasMHD || return 0.0
    cov = _covered_host_mask(sim, multilevel)
    acc = if !(sim.state.fields.rho isa Array) && cov === nothing
        ir = interior_ranges(sim.grid)
        B_d = sim.state.fields.B
        B0_d = (SplitB0 && total_field) ? sim.state.fields.B0 : nothing
        mask_d = _solid_device(sim)
        s = 0.0
        for a in 1:C
            s += if B0_d === nothing
                if mask_d === nothing
                    mapreduce(b -> Float64(b) * Float64(b), +, @view(B_d[ir..., a]); init = 0.0)
                else
                    mapreduce(
                        (b, mk) -> ifelse(mk, 0.0, Float64(b) * Float64(b)), +,
                        @view(B_d[ir..., a]), @view(mask_d[ir...]); init = 0.0,
                    )
                end
            else
                if mask_d === nothing
                    mapreduce(
                        (b, b0) -> (Float64(b) + Float64(b0))^2, +,
                        @view(B_d[ir..., a]), @view(B0_d[ir..., a]); init = 0.0,
                    )
                else
                    mapreduce(
                        (b, b0, mk) -> ifelse(mk, 0.0, (Float64(b) + Float64(b0))^2), +,
                        @view(B_d[ir..., a]), @view(B0_d[ir..., a]), @view(mask_d[ir...]); init = 0.0,
                    )
                end
            end
        end
        0.5 * Float64(sim.inv_mu0) * s
    else
        B = _as_host(sim.state.fields.B)
        B0 = (SplitB0 && total_field) ? _as_host(sim.state.fields.B0) : nothing
        mask = _solid_host(sim)
        s = 0.0
        for I in CartesianIndices(interior_ranges(sim.grid))
            (_is_solid_cell(mask, I) || _is_covered_cell(cov, I)) && continue
            bsq = 0.0
            for a in 1:C
                ba = Float64(_read_vc(B, I, a))
                if B0 !== nothing
                    ba += Float64(_read_vc(B0, I, a))
                end
                bsq += ba * ba
            end
            s += 0.5 * Float64(sim.inv_mu0) * bsq
        end
        s
    end
    val = acc * (Float64(sim.grid.dx)^D)
    if multilevel && sim.fine !== nothing && !(sim.fine isa NestedInactiveLevel)
        patches = sim.fine isa NestedPatchGroup ? sim.fine.patches : (sim.fine,)
        for lvl in patches
            lvl isa NestedLevel || continue
            val += _local_magnetic_energy(lvl.sim, total_field, true)
        end
    end
    return val
end

function _local_internal_energy(sim::Simulation{D, C, FT}, multilevel::Bool) where {D, C, FT}
    cparams = sim.comp_params
    cparams === nothing && return 0.0
    cov = _covered_host_mask(sim, multilevel)
    inv_gm1 = 1.0 / Float64(cparams.gamma - one(FT))
    acc = if !(sim.state.fields.rho isa Array) && cov === nothing
        ir = interior_ranges(sim.grid)
        _device_sum_scalar(sim.state.fields.p, ir, _solid_device(sim)) * inv_gm1
    else
        p = _as_host(sim.state.fields.p)
        mask = _solid_host(sim)
        s = 0.0
        for I in CartesianIndices(interior_ranges(sim.grid))
            (_is_solid_cell(mask, I) || _is_covered_cell(cov, I)) && continue
            s += Float64(_read_s(p, I)) * inv_gm1
        end
        s
    end
    val = acc * (Float64(sim.grid.dx)^D)
    return _accum_fine_levels(_local_internal_energy, sim, val, multilevel)
end

function _local_total_energy(sim::Simulation{D, C, FT}, multilevel::Bool) where {D, C, FT}
    cov = _covered_host_mask(sim, multilevel)
    acc = if !(sim.state.fields.rho isa Array) && cov === nothing
        ir = interior_ranges(sim.grid)
        _device_sum_scalar(sim.state.fields.E_tot, ir, _solid_device(sim))
    else
        Etot = _as_host(sim.state.fields.E_tot)
        mask = _solid_host(sim)
        s = 0.0
        for I in CartesianIndices(interior_ranges(sim.grid))
            (_is_solid_cell(mask, I) || _is_covered_cell(cov, I)) && continue
            s += Float64(_read_s(Etot, I))
        end
        s
    end
    val = acc * (Float64(sim.grid.dx)^D)
    return _accum_fine_levels(_local_total_energy, sim, val, multilevel)
end

function _local_divB_stats(sim::Simulation{D, C, FT, HasMHD, SplitB0}, total_field::Bool, multilevel::Bool) where {D, C, FT, HasMHD, SplitB0}
    HasMHD || return (0.0, 0, 0.0, 0.0, 0)
    B = _host_B_with_halos(sim)
    B0 = (SplitB0 && total_field) ? _as_host(sim.state.fields.B0) : nothing
    mask = _solid_host(sim)
    cov = _covered_host_mask(sim, multilevel)
    inv_2dx = 0.5 / Float64(sim.grid.dx)

    sum_div2 = 0.0
    max_div = 0.0
    n_div = 0
    sum_b2 = 0.0
    n_b = 0

    for I in CartesianIndices(interior_ranges(sim.grid))
        (_is_solid_cell(mask, I) || _is_covered_cell(cov, I)) && continue
        n_b += 1
        for a in 1:C
            ba = Float64(_read_vc(B, I, a))
            if B0 !== nothing
                ba += Float64(_read_vc(B0, I, a))
            end
            sum_b2 += ba * ba
        end

        all_fluid_nbrs = true
        for d in 1:D
            if _is_solid_cell(mask, _shift(I, d, -1)) || _is_solid_cell(mask, _shift(I, d, 1))
                all_fluid_nbrs = false
                break
            end
        end
        all_fluid_nbrs || continue

        div_b = 0.0
        for d in 1:D
            Ip = _shift(I, d, 1)
            Im = _shift(I, d, -1)
            bp = Float64(_read_vc(B, Ip, d))
            bm = Float64(_read_vc(B, Im, d))
            if B0 !== nothing
                bp += Float64(_read_vc(B0, Ip, d))
                bm += Float64(_read_vc(B0, Im, d))
            end
            div_b += (bp - bm) * inv_2dx
        end
        ad = abs(div_b)
        max_div = max(max_div, ad)
        sum_div2 += div_b * div_b
        n_div += 1
    end

    if multilevel && sim.fine !== nothing && !(sim.fine isa NestedInactiveLevel)
        patches = sim.fine isa NestedPatchGroup ? sim.fine.patches : (sim.fine,)
        for lvl in patches
            lvl isa NestedLevel || continue
            s_d2, nd, md, s_b2, nb = _local_divB_stats(lvl.sim, total_field, true)
            sum_div2 += s_d2
            n_div += nd
            max_div = max(max_div, md)
            sum_b2 += s_b2
            n_b += nb
        end
    end
    return (sum_div2, n_div, max_div, sum_b2, n_b)
end

"""
    compute_total_mass(sim::Simulation{D, C, FT}; multilevel=true) -> FT

Integrate total fluid mass `∫ ρ dV` over all uncovered interior fluid cells (`!solid_mask`).
"""
function compute_total_mass(sim::Simulation{D, C, FT}; multilevel::Bool = true) where {D, C, FT}
    acc = _local_total_mass(sim, multilevel)
    if sim.dist !== nothing
        acc = global_reduce(acc, +, sim.dist.comm)
    end
    return FT(acc)
end

"""
    compute_total_momentum(sim::Simulation{D, C, FT}; multilevel=true) -> SVector{C, FT}

Integrate total fluid momentum `∫ ρ u dV` over all uncovered interior fluid cells.
"""
function compute_total_momentum(sim::Simulation{D, C, FT}; multilevel::Bool = true) where {D, C, FT}
    acc = _local_total_momentum(sim, multilevel)
    if sim.dist !== nothing
        acc = global_reduce(acc, +, sim.dist.comm)
    end
    return SVector{C, FT}(acc)
end

"""
    compute_kinetic_energy(sim::Simulation{D, C, FT}; multilevel=true) -> FT

Integrate total kinetic energy `∫ 0.5 ρ |u|² dV` over all uncovered interior fluid cells.
"""
function compute_kinetic_energy(sim::Simulation{D, C, FT}; multilevel::Bool = true) where {D, C, FT}
    acc = _local_kinetic_energy(sim, multilevel)
    if sim.dist !== nothing
        acc = global_reduce(acc, +, sim.dist.comm)
    end
    return FT(acc)
end

"""
    compute_magnetic_energy(sim::Simulation{D, C, FT, HasMHD, SplitB0}; total_field=true, multilevel=true) -> FT

Integrate magnetic energy `∫ |B|² / (2 μ₀) dV` over all uncovered interior fluid cells (`0` if `!HasMHD`).
When `SplitB0 && total_field`, uses total `B = B₀ + B₁`; otherwise uses perturbation `B₁`.
"""
function compute_magnetic_energy(
        sim::Simulation{D, C, FT, HasMHD, SplitB0};
        total_field::Bool = true,
        multilevel::Bool = true,
    ) where {D, C, FT, HasMHD, SplitB0}
    HasMHD || return zero(FT)
    acc = _local_magnetic_energy(sim, total_field, multilevel)
    if sim.dist !== nothing
        acc = global_reduce(acc, +, sim.dist.comm)
    end
    return FT(acc)
end

"""
    compute_internal_energy(sim::Simulation{D, C, FT}; multilevel=true) -> FT

Integrate internal thermal energy `∫ p / (γ - 1) dV` over uncovered interior fluid cells for
compressible runs (returns `0` in isothermal mode).
"""
function compute_internal_energy(sim::Simulation{D, C, FT}; multilevel::Bool = true) where {D, C, FT}
    sim.comp_params === nothing && return zero(FT)
    acc = _local_internal_energy(sim, multilevel)
    if sim.dist !== nothing
        acc = global_reduce(acc, +, sim.dist.comm)
    end
    return FT(acc)
end

"""
    compute_total_energy(sim::Simulation{D, C, FT}; multilevel=true) -> FT

Integrate total energy over all uncovered interior fluid cells (`∫ ρE dV` when compressible, or
`E_kin + E_mag` in isothermal mode).
"""
function compute_total_energy(sim::Simulation{D, C, FT}; multilevel::Bool = true) where {D, C, FT}
    if sim.comp_params === nothing
        return compute_kinetic_energy(sim; multilevel = multilevel) +
            compute_magnetic_energy(sim; multilevel = multilevel)
    end
    acc = _local_total_energy(sim, multilevel)
    if sim.dist !== nothing
        acc = global_reduce(acc, +, sim.dist.comm)
    end
    return FT(acc)
end

"""
    compute_divergence_B(sim::Simulation{D, C, FT, HasMHD, SplitB0}; total_field=false, multilevel=true)
        -> NamedTuple{(:l2, :linf, :rel_l2), Tuple{FT, FT, FT}}

Compute centered finite-difference `∇ ⋅ B` norms `(l2, linf, rel_l2)` over uncovered interior
fluid cells whose axial neighbors are also fluid. Returns zeros when `!HasMHD`.
"""
function compute_divergence_B(
        sim::Simulation{D, C, FT, HasMHD, SplitB0};
        total_field::Bool = false,
        multilevel::Bool = true,
    ) where {D, C, FT, HasMHD, SplitB0}
    if !HasMHD
        z = zero(FT)
        return (l2 = z, linf = z, rel_l2 = z)
    end
    sum_div2, n_div, max_div, sum_b2, n_b = _local_divB_stats(sim, total_field, multilevel)

    if sim.dist !== nothing
        comm = sim.dist.comm
        sum_div2 = global_reduce(sum_div2, +, comm)
        n_div = global_reduce(n_div, +, comm)
        max_div = global_reduce(max_div, max, comm)
        sum_b2 = global_reduce(sum_b2, +, comm)
        n_b = global_reduce(n_b, +, comm)
    end

    l2 = sqrt(sum_div2 / max(n_div, 1))
    b_rms = sqrt(sum_b2 / max(n_b, 1))
    return (l2 = FT(l2), linf = FT(max_div), rel_l2 = FT(l2 / max(b_rms, Float64(eps(FT)))))
end

@inline function _b_tot_comp(
        B::Array{FT}, B0, I::CartesianIndex, c::Int, ::Type{FT}
    ) where {FT}
    v = _read_vc(B, I, c)
    return B0 === nothing ? v : (v + _read_vc(B0, I, c))
end

@inline function _partial_b(
        B::Array{FT}, B0, mask, I::CartesianIndex{D}, d::Int, c::Int, C::Int, inv_2dx::FT, inv_dx::FT, ::Type{FT},
        open_lo::NTuple{D, Bool}, open_hi::NTuple{D, Bool}, h::Int, N::NTuple{D, Int},
    ) where {D, FT}
    c <= C || return zero(FT)
    d <= D || return zero(FT)
    Ip = _shift(I, d, 1)
    Im = _shift(I, d, -1)
    sp = _is_solid_cell(mask, Ip) || (@inbounds(open_hi[d]) && @inbounds(I[d] == h + N[d]))
    sm = _is_solid_cell(mask, Im) || (@inbounds(open_lo[d]) && @inbounds(I[d] == h + 1))
    if !sp && !sm
        return (_b_tot_comp(B, B0, Ip, c, FT) - _b_tot_comp(B, B0, Im, c, FT)) * inv_2dx
    elseif !sp && sm
        return (_b_tot_comp(B, B0, Ip, c, FT) - _b_tot_comp(B, B0, I, c, FT)) * inv_dx
    elseif sp && !sm
        return (_b_tot_comp(B, B0, I, c, FT) - _b_tot_comp(B, B0, Im, c, FT)) * inv_dx
    else
        return zero(FT)
    end
end

"""
    compute_current_density_field(sim::Simulation{D, C, FT, HasMHD, SplitB0}) -> Array{FT}

Compute the electric current density `J = (∇ × B_tot) / μ₀` at every interior cell via
centered finite differences (one-sided adjacent to solids and non-periodic isothermal domain
faces; zero inside solids or `!HasMHD`), returning an array of shape `(sim.grid.N..., 3)`.
"""
function compute_current_density_field(
        sim::Simulation{D, C, FT, HasMHD, SplitB0}
    ) where {D, C, FT, HasMHD, SplitB0}
    J = zeros(FT, sim.grid.N..., 3)
    HasMHD || return J
    B = _host_B_with_halos(sim)
    B0 = SplitB0 ? _as_host(sim.state.fields.B0) : nothing
    mask = _solid_host(sim)
    h = sim.grid.halo
    N = sim.grid.N
    is_iso = sim.comp_params === nothing
    open_lo = ntuple(
        d -> is_iso && !(sim.bcs.faces[2 * d - 1] isa Union{PeriodicBoundary, InternalRankBoundary}),
        Val(D),
    )
    open_hi = ntuple(
        d -> is_iso && !(sim.bcs.faces[2 * d] isa Union{PeriodicBoundary, InternalRankBoundary}),
        Val(D),
    )
    inv_mu0 = sim.inv_mu0
    inv_dx = one(FT) / sim.grid.dx
    inv_2dx = FT(0.5) * inv_dx
    ir = interior_ranges(sim.grid)

    for I in CartesianIndices(ir)
        _is_solid_cell(mask, I) && continue
        I_int = CartesianIndex(ntuple(d -> I[d] - h, Val(D)))
        d2B3 = _partial_b(B, B0, mask, I, 2, 3, C, inv_2dx, inv_dx, FT, open_lo, open_hi, h, N)
        d3B2 = _partial_b(B, B0, mask, I, 3, 2, C, inv_2dx, inv_dx, FT, open_lo, open_hi, h, N)
        d3B1 = _partial_b(B, B0, mask, I, 3, 1, C, inv_2dx, inv_dx, FT, open_lo, open_hi, h, N)
        d1B3 = _partial_b(B, B0, mask, I, 1, 3, C, inv_2dx, inv_dx, FT, open_lo, open_hi, h, N)
        d1B2 = _partial_b(B, B0, mask, I, 1, 2, C, inv_2dx, inv_dx, FT, open_lo, open_hi, h, N)
        d2B1 = _partial_b(B, B0, mask, I, 2, 1, C, inv_2dx, inv_dx, FT, open_lo, open_hi, h, N)
        if D == 1
            @inbounds begin
                J[I_int[1], 1] = zero(FT)
                J[I_int[1], 2] = -inv_mu0 * d1B3
                J[I_int[1], 3] = inv_mu0 * d1B2
            end
        elseif D == 2
            @inbounds begin
                J[I_int[1], I_int[2], 1] = inv_mu0 * d2B3
                J[I_int[1], I_int[2], 2] = -inv_mu0 * d1B3
                J[I_int[1], I_int[2], 3] = inv_mu0 * (d1B2 - d2B1)
            end
        else
            @inbounds begin
                J[I_int[1], I_int[2], I_int[3], 1] = inv_mu0 * (d2B3 - d3B2)
                J[I_int[1], I_int[2], I_int[3], 2] = inv_mu0 * (d3B1 - d1B3)
                J[I_int[1], I_int[2], I_int[3], 3] = inv_mu0 * (d1B2 - d2B1)
            end
        end
    end
    return J
end

"""
    compute_reconnection_rate(sim::Simulation{D, C, FT, HasMHD}; x_point=nothing)
        -> NamedTuple{(:reconnected_flux, :Jz_xpoint, :E_rec, :max_Jz), Tuple{FT, FT, FT, FT}}

Diagnose 2D/3D magnetic reconnection metrics: integrated half-plane reconnected flux
`Φ = 0.5 ∫ |B_y(x, y_x)| dx`, out-of-plane current `J_z` at `x_point` (defaults to domain
center), resistive reconnection electric field `E_rec = η J_z(X)`, and `max |J_z|`.
"""
function compute_reconnection_rate(
        sim::Simulation{D, C, FT, HasMHD, SplitB0}; x_point = nothing
    ) where {D, C, FT, HasMHD, SplitB0}
    (HasMHD && D >= 2 && C >= 2) ||
        throw(ArgumentError("compute_reconnection_rate requires MHD with dim >= 2 and n_comp >= 2"))
    grid = sim.grid
    B = _as_host(sim.state.fields.B)
    B0 = SplitB0 ? _as_host(sim.state.fields.B0) : nothing
    J = compute_current_density_field(sim)

    gbounds = sim.dist === nothing ? grid.bounds : sim.dist.partition.global_bounds
    gorigin = sim.dist === nothing ? grid.origin : sim.dist.partition.global_origin
    gN = sim.dist === nothing ? grid.N : sim.dist.partition.global_N
    gr = sim.dist === nothing ? ntuple(d -> 1:grid.N[d], Val(D)) : sim.dist.partition.global_ranges

    xp = x_point === nothing ? ntuple(d -> FT(0.5) * (gbounds[d][1] + gbounds[d][2]), Val(D)) :
        ntuple(d -> FT(x_point[d]), Val(D))
    gidx_x = ntuple(Val(D)) do d
        best_k = 1
        best_dist = FT(Inf)
        for k in 1:gN[d]
            xc = gorigin[d] + (FT(k) - FT(0.5)) * grid.dx
            dist = abs(xc - xp[d])
            if dist < best_dist
                best_dist = dist
                best_k = k
            end
        end
        best_k
    end

    h = grid.halo
    flux_acc = 0.0
    owns_y = gidx_x[2] in gr[2]
    owns_z = D < 3 || (gidx_x[3] in gr[3])
    if owns_y && owns_z
        iy_mid_tot = h + (gidx_x[2] - first(gr[2]) + 1)
        iz_mid_tot = D == 3 ? (h + (gidx_x[3] - first(gr[3]) + 1)) : 1
        @inbounds for ix in 1:grid.N[1]
            by = D == 2 ? B[h + ix, iy_mid_tot, 2] + (B0 === nothing ? zero(FT) : B0[h + ix, iy_mid_tot, 2]) :
                B[h + ix, iy_mid_tot, iz_mid_tot, 2] + (B0 === nothing ? zero(FT) : B0[h + ix, iy_mid_tot, iz_mid_tot, 2])
            flux_acc += Float64(abs(by))
        end
    end

    owns_xpoint = all(d -> gidx_x[d] in gr[d], 1:D)
    Jz_x_loc = if owns_xpoint
        ixl = gidx_x[1] - first(gr[1]) + 1
        iyl = gidx_x[2] - first(gr[2]) + 1
        D == 2 ? Float64(@inbounds(J[ixl, iyl, 3])) : Float64(@inbounds(J[ixl, iyl, gidx_x[3] - first(gr[3]) + 1, 3]))
    else
        0.0
    end

    max_Jz_loc = 0.0
    if D == 2
        @inbounds for j in 1:grid.N[2], i in 1:grid.N[1]
            max_Jz_loc = max(max_Jz_loc, Float64(abs(J[i, j, 3])))
        end
    else
        @inbounds for k in 1:grid.N[3], j in 1:grid.N[2], i in 1:grid.N[1]
            max_Jz_loc = max(max_Jz_loc, Float64(abs(J[i, j, k, 3])))
        end
    end

    if sim.dist !== nothing
        comm = sim.dist.comm
        flux_acc = global_reduce(flux_acc, +, comm)
        Jz_x_loc = global_reduce(Jz_x_loc, +, comm)
        max_Jz_loc = global_reduce(max_Jz_loc, max, comm)
    end

    reconnected_flux = FT(0.5) * FT(flux_acc) * grid.dx
    Jz_x = FT(Jz_x_loc)
    max_Jz = FT(max_Jz_loc)

    eta_lat = sim.magnetic_lattice.cs2 * (sim.tau_g - FT(0.5))
    eta_phys = eta_lat * (grid.dx^2) / sim.dt
    E_rec = eta_phys * Jz_x
    return (reconnected_flux = reconnected_flux, Jz_xpoint = Jz_x, E_rec = E_rec, max_Jz = max_Jz)
end

end # module Diagnostics
