module NestedRefinement

using Atomix: Atomix
using KernelAbstractions: @Const, @index, @kernel, CPU, KernelAbstractions, synchronize
using StaticArrays: SMatrix, SVector
using ..Collisions: BGKCollision, HRRCollision, MRTCollision, TRTCollision, collision_tau
using ..DistributedDomain: exchange_halos!
using ..Distributions:
    MacroscopicFields,
    PopulationBuffer,
    active_dst,
    active_src
using ..Equilibrium: boris_project, equilibrium_hydro
using ..Forcing: ConstantBodyForce, NoForcing, eval_body_force, guo_raw_term, has_forcing
using ..Grids: UniformGrid
using ..Lattices: VelocitySet
using ..TimerUtils: @_cpu_batch

export NestedBox,
    NestedRefinementConfig,
    NestedLevel,
    resolve_nested_ranges,
    rescale_collision_2to1,
    rescale_forcing_2to1,
    prolongate_ghost_halo!,
    restrict_to_coarse!,
    num_levels,
    level_sim,
    finest_level,
    is_level_active

"""
    NestedBox(ranges::NTuple{D, UnitRange{Int}})
    NestedBox(bounds::NTuple{D, Tuple{Real, Real}})

Specification of one `2:1` nested refinement box inside its parent level, given either as
explicit parent interior cell ranges `ranges` (1-based) or physical coordinate `bounds`
(which are snapped to enclosing parent coarse cell boundaries during `Simulation` setup).
"""
struct NestedBox{D, Spec}
    spec::Spec
end

NestedBox(::Tuple{}) = throw(ArgumentError("NestedBox dimension must be 1, 2, or 3, got 0"))

function NestedBox(ranges::NTuple{D, UnitRange{Int}}) where {D}
    1 <= D <= 3 || throw(ArgumentError("NestedBox dimension must be 1, 2, or 3, got $D"))
    for d in 1:D
        length(ranges[d]) >= 4 || throw(
            ArgumentError("NestedBox coarse span along axis $d must be >= 4 cells, got $(ranges[d])"),
        )
    end
    return NestedBox{D, NTuple{D, UnitRange{Int}}}(ranges)
end

function NestedBox(bounds::NTuple{D, Tuple{Real, Real}}) where {D}
    1 <= D <= 3 || throw(ArgumentError("NestedBox dimension must be 1, 2, or 3, got $D"))
    b_f64 = ntuple(d -> (Float64(bounds[d][1]), Float64(bounds[d][2])), D)
    for d in 1:D
        b_f64[d][2] > b_f64[d][1] || throw(
            ArgumentError("NestedBox bounds along axis $d must satisfy hi > lo, got $(b_f64[d])"),
        )
    end
    return NestedBox{D, NTuple{D, Tuple{Float64, Float64}}}(b_f64)
end

NestedBox(r::UnitRange{Int}) = NestedBox((r,))
NestedBox(b::Tuple{Real, Real}) = NestedBox((b,))

"""
    NestedRefinementConfig(boxes...; reflux=true)

Ordered hierarchy of strictly nested `2:1` [`NestedBox`](@ref) regions (`boxes[1]` refines
root level 0, `boxes[2]` refines level 1, etc.) for static telescopic multi-level LBM
refinement via `Simulation(; ..., refinement = NestedRefinementConfig(...))`.

When `reflux = true` (default) and `compressible_scheme = :vectorial`, enables conservative
Berger–Colella coarse–fine flux refluxing across all `2:1` interfaces for mass, momentum,
total energy, and magnetic flux conservation.
"""
struct NestedRefinementConfig{D}
    boxes::Vector{NestedBox{D}}
    reflux::Bool
    function NestedRefinementConfig{D}(boxes::Vector{NestedBox{D}}, reflux::Bool = true) where {D}
        isempty(boxes) && throw(ArgumentError("NestedRefinementConfig requires at least one NestedBox"))
        return new{D}(boxes, reflux)
    end
end

function NestedRefinementConfig(boxes::AbstractVector{<:NestedBox{D}}; reflux::Bool = true) where {D}
    isempty(boxes) && throw(ArgumentError("NestedRefinementConfig requires at least one NestedBox"))
    return NestedRefinementConfig{D}(NestedBox{D}[b for b in boxes], reflux)
end

function NestedRefinementConfig(box1::NestedBox{D}, rest::NestedBox{D}...; reflux::Bool = true) where {D}
    return NestedRefinementConfig{D}(NestedBox{D}[box1, rest...], reflux)
end

"""
    RefluxRegister{D, FT, Arr3, Arr3G}

Preallocated per-face flux-defect register for conservative Berger–Colella coarse–fine
refluxing on axial `:vectorial` lattices (`D1Q3`, `D2Q5`, `D3Q7`).
"""
struct RefluxRegister{D, FT <: AbstractFloat, Arr3, Arr3G}
    df_f::NTuple{6, Arr3}
    df_g::Arr3G
    q_pos::NTuple{D, Int}
    q_neg::NTuple{D, Int}
    qm_pos::NTuple{D, Int}
    qm_neg::NTuple{D, Int}
end

function _axial_link_indices(lat::VelocitySet{D, Q, FT, Name}) where {D, Q, FT, Name}
    Q == 2 * D + 1 || throw(
        ArgumentError(
            "Conservative coarse-fine flux refluxing requires an axial stencil (Q = 2D + 1: D1Q3, D2Q5, or D3Q7); " *
                "got $Name with Q = $Q. Pass `reflux = false` in `NestedRefinementConfig` for non-axial lattices.",
        ),
    )
    q_pos = ntuple(Val(D)) do d
        found = 0
        for q in 2:Q
            ok = lat.c[d, q] == 1
            if ok
                for d2 in 1:D
                    d2 == d && continue
                    lat.c[d2, q] == 0 || (ok = false)
                end
            end
            if ok
                found = q
                break
            end
        end
        found > 0 || throw(ArgumentError("RefluxRegister requires axial +e_$d velocity link in lattice $Name"))
        found
    end
    q_neg = ntuple(d -> lat.opp[q_pos[d]], Val(D))
    return q_pos, q_neg
end

@inline function _face_transverse_spans(spans::NTuple{1, Int}, ::Int)
    return (1, 1)
end

@inline function _face_transverse_spans(spans::NTuple{2, Int}, d::Int)
    return (d == 1 ? spans[2] : spans[1], 1)
end

@inline function _face_transverse_spans(spans::NTuple{3, Int}, d::Int)
    if d == 1
        return (spans[2], spans[3])
    elseif d == 2
        return (spans[1], spans[3])
    else
        return (spans[1], spans[2])
    end
end

function build_reflux_register(
        parent_ranges::NTuple{D, UnitRange{Int}},
        lat::VelocitySet{D, Q, FT},
        lat_m::VelocitySet{D, Qm, FT},
        M_f::Int,
        M_g::Int,
        has_mhd::Bool,
        backend,
        ::Type{FT},
    ) where {D, Q, Qm, FT <: AbstractFloat}
    q_pos, q_neg = _axial_link_indices(lat)
    qm_pos, qm_neg = has_mhd ? _axial_link_indices(lat_m) : (q_pos, q_neg)
    spans = ntuple(d -> length(parent_ranges[d]), Val(D))
    df_f = ntuple(Val(6)) do f_id
        d = (f_id + 1) ÷ 2
        if d <= D
            nt1, nt2 = _face_transverse_spans(spans, d)
            KernelAbstractions.zeros(backend, FT, nt1, nt2, M_f)
        else
            KernelAbstractions.zeros(backend, FT, 0, 0, 0)
        end
    end
    df_g = if has_mhd
        ntuple(Val(6)) do f_id
            d = (f_id + 1) ÷ 2
            if d <= D
                nt1, nt2 = _face_transverse_spans(spans, d)
                KernelAbstractions.zeros(backend, FT, nt1, nt2, M_g)
            else
                KernelAbstractions.zeros(backend, FT, 0, 0, 0)
            end
        end
    else
        nothing
    end
    return RefluxRegister{D, FT, typeof(df_f[1]), typeof(df_g)}(
        df_f, df_g, q_pos, q_neg, qm_pos, qm_neg,
    )
end

"""
    NestedLevel{D, SimT, FT, RefluxT}

Runtime child-level container stored in `sim.fine`, holding the `2:1` refined child
`Simulation`, its parent coarse interior cell ranges `parent_ranges`, the acoustic-scaling
non-equilibrium rescaling ratios `(tau_ratio, inv_tau_ratio)`, coarse–fine face mask
`cf_mask`, and optional conservative flux `reflux` register.
"""
struct NestedLevel{D, SimT, FT <: AbstractFloat, RefluxT}
    sim::SimT
    parent_ranges::NTuple{D, UnitRange{Int}}
    tau_ratio::FT
    inv_tau_ratio::FT
    cf_mask::NTuple{6, Bool}
    reflux::RefluxT
end

function NestedLevel{D, SimT, FT}(
        sim::SimT, parent_ranges::NTuple{D, UnitRange{Int}}, tau_ratio::FT, inv_tau_ratio::FT,
        cf_mask::NTuple{6, Bool} = ntuple(_ -> true, 6),
        reflux = nothing,
    ) where {D, SimT, FT <: AbstractFloat}
    return NestedLevel{D, SimT, FT, typeof(reflux)}(sim, parent_ranges, tau_ratio, inv_tau_ratio, cf_mask, reflux)
end

"""
    NestedInactiveLevel{D}

Lightweight marker stored in `sim.fine` on outer MPI ranks that do not intersect a nested
patch, keeping parent-level halo collectives in lockstep with active inner ranks while
allocating zero fine-level memory.
"""
struct NestedInactiveLevel{D}
    n_sub_levels::Int
end

"""
    resolve_nested_ranges(box::NestedBox{D}, parent_grid::UniformGrid{D, FT}; margin=2) -> NTuple{D, UnitRange{Int}}

Resolve and validate a [`NestedBox`](@ref) against `parent_grid`, returning exact 1-based
parent coarse interior cell ranges with at least `margin` coarse cells on every side.
"""
function resolve_nested_ranges(
        box::NestedBox{D, NTuple{D, UnitRange{Int}}},
        parent_grid::UniformGrid{D, FT};
        margin::Int = 2,
    ) where {D, FT <: AbstractFloat}
    ranges = box.spec
    for d in 1:D
        r = ranges[d]
        lo, hi = first(r), last(r)
        hi - lo + 1 >= 4 || throw(
            ArgumentError("NestedBox axis $d must span >= 4 coarse cells, got $r"),
        )
        (lo >= 1 + margin && hi <= parent_grid.N[d] - margin) || throw(
            ArgumentError(
                "NestedBox axis $d range $r must lie inside parent interior $(1 + margin):$(parent_grid.N[d] - margin) (margin=$margin).",
            ),
        )
    end
    return ranges
end

function resolve_nested_ranges(
        box::NestedBox{D, NTuple{D, Tuple{Float64, Float64}}},
        parent_grid::UniformGrid{D, FT};
        margin::Int = 2,
    ) where {D, FT <: AbstractFloat}
    bnds = box.spec
    ranges = ntuple(D) do d
        ox = Float64(parent_grid.origin[d])
        dx = Float64(parent_grid.dx)
        lo = floor(Int, (bnds[d][1] - ox) / dx + 1.0e-12) + 1
        hi = ceil(Int, (bnds[d][2] - ox) / dx - 1.0e-12)
        lo:hi
    end
    return resolve_nested_ranges(NestedBox(ranges), parent_grid; margin = margin)
end

"""
    rescale_collision_2to1(coll)

Return the `2:1` acoustic-scaling child collision operator preserving physical kinematic
viscosity `ν_phys = c_s² (τ - 1/2) λ Δx` via `τ_fine = 0.5 + 2 * (τ_coarse - 0.5)`.
"""
function rescale_collision_2to1(c::BGKCollision{FT}) where {FT}
    tau_f = FT(0.5) + FT(2) * (c.tau - FT(0.5))
    return BGKCollision(; tau = tau_f, FT = FT)
end

function rescale_collision_2to1(c::TRTCollision{FT}) where {FT}
    tau_f = FT(0.5) + FT(2) * (c.tau - FT(0.5))
    return TRTCollision(; tau = tau_f, magic = c.magic, FT = FT)
end

function rescale_collision_2to1(c::MRTCollision{FT}) where {FT}
    tau_f = FT(0.5) + FT(2) * (c.tau - FT(0.5))
    tau_b_f = FT(0.5) + FT(2) * (c.tau_bulk - FT(0.5))
    return MRTCollision(; tau = tau_f, tau_bulk = tau_b_f, s_ghost = c.s_ghost, FT = FT)
end

function rescale_collision_2to1(c::HRRCollision{FT}) where {FT}
    tau_f = FT(0.5) + FT(2) * (c.tau - FT(0.5))
    return HRRCollision(; tau = tau_f, sigma = c.sigma, FT = FT)
end

"""
    rescale_forcing_2to1(forcing)

Rescale body forcing for a `2:1` fine child level (`Δt_fine = Δt_coarse / 2`,
`Δx_fine = Δx_coarse / 2` ⇒ `F_lat_fine = 0.5 * F_lat_coarse`).
"""
rescale_forcing_2to1(f::NoForcing) = f

function rescale_forcing_2to1(f::ConstantBodyForce{C, FT}) where {C, FT}
    return ConstantBodyForce(f.F .* FT(0.5))
end

@inline _macro_ncomp(::MacroscopicFields{D, C}) where {D, C} = Val(C)

# ------------------------------------------------------------------------------
# Multilinear interpolation helpers on UniformGrid{D, FT}
# ------------------------------------------------------------------------------
@inline function _fine_to_coarse_coord(i_f::Int, i_start::Int, h_c::Int, ::Type{FT}) where {FT}
    sc = FT(h_c + i_start - 1) + FT(0.5) * (FT(i_f) + FT(0.5))
    i0 = floor(Int, sc)
    w = sc - FT(i0)
    return i0, w
end

@inline function _interp_1d(arr, i0::Int, w::FT, tail::Vararg{Int}) where {FT}
    @inbounds return arr[i0, tail...] * (one(FT) - w) + arr[i0 + 1, tail...] * w
end

@inline function _interp_2d(arr, i0::Int, wx::FT, j0::Int, wy::FT, tail::Vararg{Int}) where {FT}
    @inbounds begin
        v00 = arr[i0, j0, tail...]
        v10 = arr[i0 + 1, j0, tail...]
        v01 = arr[i0, j0 + 1, tail...]
        v11 = arr[i0 + 1, j0 + 1, tail...]
        return (v00 * (one(FT) - wx) + v10 * wx) * (one(FT) - wy) +
            (v01 * (one(FT) - wx) + v11 * wx) * wy
    end
end

@inline function _interp_3d(
        arr, i0::Int, wx::FT, j0::Int, wy::FT, k0::Int, wz::FT, tail::Vararg{Int}
    ) where {FT}
    @inbounds begin
        c00 = arr[i0, j0, k0, tail...] * (one(FT) - wx) + arr[i0 + 1, j0, k0, tail...] * wx
        c10 = arr[i0, j0 + 1, k0, tail...] * (one(FT) - wx) + arr[i0 + 1, j0 + 1, k0, tail...] * wx
        c01 = arr[i0, j0, k0 + 1, tail...] * (one(FT) - wx) + arr[i0 + 1, j0, k0 + 1, tail...] * wx
        c11 = arr[i0, j0 + 1, k0 + 1, tail...] * (one(FT) - wx) + arr[i0 + 1, j0 + 1, k0 + 1, tail...] * wx
        c0 = c00 * (one(FT) - wy) + c10 * wy
        c1 = c01 * (one(FT) - wy) + c11 * wy
        return c0 * (one(FT) - wz) + c1 * wz
    end
end

@inline function _is_cf_ghost_cell(
        idx::NTuple{D, Int}, h_f::Int, N_f::NTuple{D, Int}, cf_mask::NTuple{6, Bool}
    ) where {D}
    on_cf = false
    @inbounds for d in 1:D
        if idx[d] <= h_f
            if cf_mask[2 * d - 1]
                on_cf = true
            elseif idx[d] < h_f
                return false
            end
        elseif idx[d] > h_f + N_f[d]
            if cf_mask[2 * d]
                on_cf = true
            elseif idx[d] > h_f + N_f[d] + 1
                return false
            end
        end
    end
    return on_cf
end

# ------------------------------------------------------------------------------
# Exact Chapman-Enskog post-collision reconstruction for isothermal populations:
#   f*_q = f_eq(rho, u) - ((tau - 1) * w_q / cs2) * rho * (Q_q : S) + 0.5 * S_q^Guo(u, F)
# Handles ALL tau > 0.5 (including tau_c = 1.0 where f*_c - f_eq == 0!) and Guo forcing!
# ------------------------------------------------------------------------------
@inline function _strain_rate_at_cell(u_arr, idx::NTuple{1, Int}, ::Type{FT}) where {FT}
    i = clamp(idx[1], 2, size(u_arr, 1) - 1)
    @inbounds s11 = FT(0.5) * (u_arr[i + 1, 1] - u_arr[i - 1, 1])
    return SMatrix{1, 1, FT}(s11)
end

@inline function _strain_rate_at_cell(u_arr, idx::NTuple{2, Int}, ::Type{FT}) where {FT}
    i = clamp(idx[1], 2, size(u_arr, 1) - 1)
    j = clamp(idx[2], 2, size(u_arr, 2) - 1)
    @inbounds begin
        dux_dx = FT(0.5) * (u_arr[i + 1, j, 1] - u_arr[i - 1, j, 1])
        duy_dy = FT(0.5) * (u_arr[i, j + 1, 2] - u_arr[i, j - 1, 2])
        dux_dy = FT(0.5) * (u_arr[i, j + 1, 1] - u_arr[i, j - 1, 1])
        duy_dx = FT(0.5) * (u_arr[i + 1, j, 2] - u_arr[i - 1, j, 2])
        sxy = FT(0.5) * (dux_dy + duy_dx)
        return SMatrix{2, 2, FT}(dux_dx, sxy, sxy, duy_dy)
    end
end

@inline function _strain_rate_at_cell(u_arr, idx::NTuple{3, Int}, ::Type{FT}) where {FT}
    i = clamp(idx[1], 2, size(u_arr, 1) - 1)
    j = clamp(idx[2], 2, size(u_arr, 2) - 1)
    k = clamp(idx[3], 2, size(u_arr, 3) - 1)
    @inbounds begin
        dux_dx = FT(0.5) * (u_arr[i + 1, j, k, 1] - u_arr[i - 1, j, k, 1])
        duy_dy = FT(0.5) * (u_arr[i, j + 1, k, 2] - u_arr[i, j - 1, k, 2])
        duz_dz = FT(0.5) * (u_arr[i, j, k + 1, 3] - u_arr[i, j, k - 1, 3])
        sxy = FT(0.25) * ((u_arr[i, j + 1, k, 1] - u_arr[i, j - 1, k, 1]) + (u_arr[i + 1, j, k, 2] - u_arr[i - 1, j, k, 2]))
        sxz = FT(0.25) * ((u_arr[i, j, k + 1, 1] - u_arr[i, j, k - 1, 1]) + (u_arr[i + 1, j, k, 3] - u_arr[i - 1, j, k, 3]))
        syz = FT(0.25) * ((u_arr[i, j, k + 1, 2] - u_arr[i, j, k - 1, 2]) + (u_arr[i, j + 1, k, 3] - u_arr[i, j - 1, k, 3]))
        return SMatrix{3, 3, FT}(dux_dx, sxy, sxz, sxy, duy_dy, syz, sxz, syz, duz_dz)
    end
end

@inline function _interp_strain_rate_1d(u_arr, i0::Int, wx::FT) where {FT}
    s0 = _strain_rate_at_cell(u_arr, (i0,), FT)
    s1 = _strain_rate_at_cell(u_arr, (i0 + 1,), FT)
    return s0 * (one(FT) - wx) + s1 * wx
end

@inline function _interp_strain_rate_2d(u_arr, i0::Int, wx::FT, j0::Int, wy::FT) where {FT}
    s00 = _strain_rate_at_cell(u_arr, (i0, j0), FT)
    s10 = _strain_rate_at_cell(u_arr, (i0 + 1, j0), FT)
    s01 = _strain_rate_at_cell(u_arr, (i0, j0 + 1), FT)
    s11 = _strain_rate_at_cell(u_arr, (i0 + 1, j0 + 1), FT)
    return (s00 * (one(FT) - wx) + s10 * wx) * (one(FT) - wy) +
        (s01 * (one(FT) - wx) + s11 * wx) * wy
end

@inline function _interp_strain_rate_3d(u_arr, i0::Int, wx::FT, j0::Int, wy::FT, k0::Int, wz::FT) where {FT}
    c00 = _strain_rate_at_cell(u_arr, (i0, j0, k0), FT) * (one(FT) - wx) +
        _strain_rate_at_cell(u_arr, (i0 + 1, j0, k0), FT) * wx
    c10 = _strain_rate_at_cell(u_arr, (i0, j0 + 1, k0), FT) * (one(FT) - wx) +
        _strain_rate_at_cell(u_arr, (i0 + 1, j0 + 1, k0), FT) * wx
    c01 = _strain_rate_at_cell(u_arr, (i0, j0, k0 + 1), FT) * (one(FT) - wx) +
        _strain_rate_at_cell(u_arr, (i0 + 1, j0, k0 + 1), FT) * wx
    c11 = _strain_rate_at_cell(u_arr, (i0, j0 + 1, k0 + 1), FT) * (one(FT) - wx) +
        _strain_rate_at_cell(u_arr, (i0 + 1, j0 + 1, k0 + 1), FT) * wx
    c0 = c00 * (one(FT) - wy) + c10 * wy
    c1 = c01 * (one(FT) - wy) + c11 * wy
    return c0 * (one(FT) - wz) + c1 * wz
end

@inline function _eval_post_iso_q(
        lat::VelocitySet{D, Q, FT}, q::Int, rho::FT, u_vec::SVector{D, FT},
        S_lat::SMatrix{D, D, FT}, tau_tgt::FT, F_tgt::SVector{D, FT}, use_force::Bool,
    ) where {D, Q, FT}
    M_stress = rho * (u_vec * transpose(u_vec))
    feq = equilibrium_hydro(lat, q, rho, u_vec, M_stress, Val(false))
    cs2 = lat.cs2
    q_dot_s = zero(FT)
    @inbounds for b in 1:D, a in 1:D
        q_ab = FT(lat.c[a, q] * lat.c[b, q]) - (a == b ? cs2 : zero(FT))
        q_dot_s += q_ab * S_lat[a, b]
    end
    f_neq = -((tau_tgt - one(FT)) * lat.w[q] / cs2) * rho * q_dot_s
    f_frc = use_force ? (FT(0.5) * guo_raw_term(lat, q, u_vec, F_tgt)) : zero(FT)
    return feq + f_neq + f_frc
end

@inline function _reconstruct_iso_prolong_cell!(
        dst, f_old, alpha_t::FT, c_rho, c_u, lat::VelocitySet{D, Q, FT},
        tau_f::FT, F_f::SVector{D, FT}, use_force::Bool,
        idx::NTuple{D, Int}, h_f::Int, h_c::Int, starts::NTuple{D, Int},
    ) where {D, Q, FT}
    rho, u_vec, S_c = if D == 1
        i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
        (
            _interp_1d(c_rho, i0, wx),
            SVector{1, FT}(_interp_1d(c_u, i0, wx, 1)),
            _interp_strain_rate_1d(c_u, i0, wx),
        )
    elseif D == 2
        i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
        j0, wy = _fine_to_coarse_coord(idx[2] - h_f, starts[2], h_c, FT)
        (
            _interp_2d(c_rho, i0, wx, j0, wy),
            SVector{2, FT}(_interp_2d(c_u, i0, wx, j0, wy, 1), _interp_2d(c_u, i0, wx, j0, wy, 2)),
            _interp_strain_rate_2d(c_u, i0, wx, j0, wy),
        )
    else
        i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
        j0, wy = _fine_to_coarse_coord(idx[2] - h_f, starts[2], h_c, FT)
        k0, wz = _fine_to_coarse_coord(idx[3] - h_f, starts[3], h_c, FT)
        (
            _interp_3d(c_rho, i0, wx, j0, wy, k0, wz),
            SVector{3, FT}(
                _interp_3d(c_u, i0, wx, j0, wy, k0, wz, 1),
                _interp_3d(c_u, i0, wx, j0, wy, k0, wz, 2),
                _interp_3d(c_u, i0, wx, j0, wy, k0, wz, 3),
            ),
            _interp_strain_rate_3d(c_u, i0, wx, j0, wy, k0, wz),
        )
    end
    # dx_fine = 0.5 * dx_coarse => S_fine_lat = 0.5 * S_coarse_lat
    S_f = FT(0.5) * S_c
    @inbounds for q in 1:Q
        v_new = _eval_post_iso_q(lat, q, rho, u_vec, S_f, tau_f, F_f, use_force)
        dst[idx..., q] = alpha_t == zero(FT) ? v_new : ((one(FT) - alpha_t) * f_old[idx..., q] + alpha_t * v_new)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Space-Time Prolongation: Coarse -> Fine Outer Ghost Halo (CPU & KA/CUDA)
# Uses fine's own previous ghost halo (active_dst(fine, p_f)) at alpha_t = 0.5,
# so coarse scratch overwrites (c_hyper / c_filter) never corrupt t_n!
# ------------------------------------------------------------------------------
@inline function _prolongate_pop_cell!(
        dst, f_old, c_new, alpha_t::FT, idx::NTuple{1, Int},
        h_f::Int, h_c::Int, starts::NTuple{1, Int}, n_last::Int,
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
    @inbounds for k in 1:n_last
        v_new = _interp_1d(c_new, i0, wx, k)
        dst[idx[1], k] = alpha_t == zero(FT) ? v_new : ((one(FT) - alpha_t) * f_old[idx[1], k] + alpha_t * v_new)
    end
    return nothing
end

@inline function _prolongate_pop_cell!(
        dst, f_old, c_new, alpha_t::FT, idx::NTuple{2, Int},
        h_f::Int, h_c::Int, starts::NTuple{2, Int}, n_last::Int,
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
    j0, wy = _fine_to_coarse_coord(idx[2] - h_f, starts[2], h_c, FT)
    @inbounds for k in 1:n_last
        v_new = _interp_2d(c_new, i0, wx, j0, wy, k)
        dst[idx[1], idx[2], k] = alpha_t == zero(FT) ? v_new : ((one(FT) - alpha_t) * f_old[idx[1], idx[2], k] + alpha_t * v_new)
    end
    return nothing
end

@inline function _prolongate_pop_cell!(
        dst, f_old, c_new, alpha_t::FT, idx::NTuple{3, Int},
        h_f::Int, h_c::Int, starts::NTuple{3, Int}, n_last::Int,
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
    j0, wy = _fine_to_coarse_coord(idx[2] - h_f, starts[2], h_c, FT)
    k0, wz = _fine_to_coarse_coord(idx[3] - h_f, starts[3], h_c, FT)
    @inbounds for m in 1:n_last
        v_new = _interp_3d(c_new, i0, wx, j0, wy, k0, wz, m)
        dst[idx[1], idx[2], idx[3], m] = alpha_t == zero(FT) ? v_new : ((one(FT) - alpha_t) * f_old[idx[1], idx[2], idx[3], m] + alpha_t * v_new)
    end
    return nothing
end

@inline function _prolongate_mag_cell!(
        dst, f_old, c_new, alpha_t::FT, idx::NTuple{1, Int},
        h_f::Int, h_c::Int, starts::NTuple{1, Int}, n1::Int, n2::Int,
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
    @inbounds for a in 1:n2, k in 1:n1
        v_new = _interp_1d(c_new, i0, wx, k, a)
        dst[idx[1], k, a] = alpha_t == zero(FT) ? v_new : ((one(FT) - alpha_t) * f_old[idx[1], k, a] + alpha_t * v_new)
    end
    return nothing
end

@inline function _prolongate_mag_cell!(
        dst, f_old, c_new, alpha_t::FT, idx::NTuple{2, Int},
        h_f::Int, h_c::Int, starts::NTuple{2, Int}, n1::Int, n2::Int,
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
    j0, wy = _fine_to_coarse_coord(idx[2] - h_f, starts[2], h_c, FT)
    @inbounds for a in 1:n2, k in 1:n1
        v_new = _interp_2d(c_new, i0, wx, j0, wy, k, a)
        dst[idx[1], idx[2], k, a] = alpha_t == zero(FT) ? v_new : ((one(FT) - alpha_t) * f_old[idx[1], idx[2], k, a] + alpha_t * v_new)
    end
    return nothing
end

@inline function _prolongate_mag_cell!(
        dst, f_old, c_new, alpha_t::FT, idx::NTuple{3, Int},
        h_f::Int, h_c::Int, starts::NTuple{3, Int}, n1::Int, n2::Int,
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
    j0, wy = _fine_to_coarse_coord(idx[2] - h_f, starts[2], h_c, FT)
    k0, wz = _fine_to_coarse_coord(idx[3] - h_f, starts[3], h_c, FT)
    @inbounds for a in 1:n2, k in 1:n1
        v_new = _interp_3d(c_new, i0, wx, j0, wy, k0, wz, k, a)
        dst[idx[1], idx[2], idx[3], k, a] = alpha_t == zero(FT) ? v_new : ((one(FT) - alpha_t) * f_old[idx[1], idx[2], idx[3], k, a] + alpha_t * v_new)
    end
    return nothing
end

@inline function _prolongate_scalar_cell!(
        dst, c_arr, alpha_t::FT, idx::NTuple{1, Int},
        h_f::Int, h_c::Int, starts::NTuple{1, Int},
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
    v_new = _interp_1d(c_arr, i0, wx)
    @inbounds dst[idx[1]] = alpha_t == zero(FT) ? v_new : ((one(FT) - alpha_t) * dst[idx[1]] + alpha_t * v_new)
    return nothing
end

@inline function _prolongate_scalar_cell!(
        dst, c_arr, alpha_t::FT, idx::NTuple{2, Int},
        h_f::Int, h_c::Int, starts::NTuple{2, Int},
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
    j0, wy = _fine_to_coarse_coord(idx[2] - h_f, starts[2], h_c, FT)
    v_new = _interp_2d(c_arr, i0, wx, j0, wy)
    @inbounds dst[idx[1], idx[2]] = alpha_t == zero(FT) ? v_new : ((one(FT) - alpha_t) * dst[idx[1], idx[2]] + alpha_t * v_new)
    return nothing
end

@inline function _prolongate_scalar_cell!(
        dst, c_arr, alpha_t::FT, idx::NTuple{3, Int},
        h_f::Int, h_c::Int, starts::NTuple{3, Int},
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
    j0, wy = _fine_to_coarse_coord(idx[2] - h_f, starts[2], h_c, FT)
    k0, wz = _fine_to_coarse_coord(idx[3] - h_f, starts[3], h_c, FT)
    v_new = _interp_3d(c_arr, i0, wx, j0, wy, k0, wz)
    @inbounds dst[idx[1], idx[2], idx[3]] = alpha_t == zero(FT) ? v_new : ((one(FT) - alpha_t) * dst[idx[1], idx[2], idx[3]] + alpha_t * v_new)
    return nothing
end

@inline function _prolongate_vec_cell!(
        dst, c_arr, alpha_t::FT, idx::NTuple{1, Int},
        h_f::Int, h_c::Int, starts::NTuple{1, Int}, n_c::Int,
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
    @inbounds for a in 1:n_c
        v_new = _interp_1d(c_arr, i0, wx, a)
        dst[idx[1], a] = alpha_t == zero(FT) ? v_new : ((one(FT) - alpha_t) * dst[idx[1], a] + alpha_t * v_new)
    end
    return nothing
end

@inline function _prolongate_vec_cell!(
        dst, c_arr, alpha_t::FT, idx::NTuple{2, Int},
        h_f::Int, h_c::Int, starts::NTuple{2, Int}, n_c::Int,
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
    j0, wy = _fine_to_coarse_coord(idx[2] - h_f, starts[2], h_c, FT)
    @inbounds for a in 1:n_c
        v_new = _interp_2d(c_arr, i0, wx, j0, wy, a)
        dst[idx[1], idx[2], a] = alpha_t == zero(FT) ? v_new : ((one(FT) - alpha_t) * dst[idx[1], idx[2], a] + alpha_t * v_new)
    end
    return nothing
end

@inline function _prolongate_vec_cell!(
        dst, c_arr, alpha_t::FT, idx::NTuple{3, Int},
        h_f::Int, h_c::Int, starts::NTuple{3, Int}, n_c::Int,
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(idx[1] - h_f, starts[1], h_c, FT)
    j0, wy = _fine_to_coarse_coord(idx[2] - h_f, starts[2], h_c, FT)
    k0, wz = _fine_to_coarse_coord(idx[3] - h_f, starts[3], h_c, FT)
    @inbounds for a in 1:n_c
        v_new = _interp_3d(c_arr, i0, wx, j0, wy, k0, wz, a)
        dst[idx[1], idx[2], idx[3], a] = alpha_t == zero(FT) ? v_new : ((one(FT) - alpha_t) * dst[idx[1], idx[2], idx[3], a] + alpha_t * v_new)
    end
    return nothing
end

@kernel function _prolongate_pop_kernel!(
        dst, @Const(f_old), @Const(c_new), alpha_t::FT,
        h_f::Int, N_f::NTuple{D, Int}, h_c::Int, starts::NTuple{D, Int}, n_last::Int,
        cf_mask::NTuple{6, Bool},
    ) where {D, FT}
    idx = @index(Global, NTuple)
    if _is_cf_ghost_cell(idx, h_f, N_f, cf_mask)
        _prolongate_pop_cell!(dst, f_old, c_new, alpha_t, idx, h_f, h_c, starts, n_last)
    end
end

@kernel function _prolongate_pop_iso_kernel!(
        dst, @Const(f_old), @Const(c_rho), @Const(c_u), alpha_t::FT,
        lat::VelocitySet{D, Q, FT}, tau_f::FT, F_f::SVector{D, FT}, use_force::Bool,
        h_f::Int, N_f::NTuple{D, Int}, h_c::Int, starts::NTuple{D, Int},
        cf_mask::NTuple{6, Bool},
    ) where {D, Q, FT}
    idx = @index(Global, NTuple)
    if _is_cf_ghost_cell(idx, h_f, N_f, cf_mask)
        _reconstruct_iso_prolong_cell!(
            dst, f_old, alpha_t, c_rho, c_u, lat, tau_f, F_f, use_force, idx, h_f, h_c, starts,
        )
    end
end

@kernel function _prolongate_mag_kernel!(
        dst, @Const(f_old), @Const(c_new), alpha_t::FT,
        h_f::Int, N_f::NTuple{D, Int}, h_c::Int, starts::NTuple{D, Int}, n1::Int, n2::Int,
        cf_mask::NTuple{6, Bool},
    ) where {D, FT}
    idx = @index(Global, NTuple)
    if _is_cf_ghost_cell(idx, h_f, N_f, cf_mask)
        _prolongate_mag_cell!(dst, f_old, c_new, alpha_t, idx, h_f, h_c, starts, n1, n2)
    end
end

@kernel function _prolongate_scalar_kernel!(
        dst, @Const(c_arr), alpha_t::FT,
        h_f::Int, N_f::NTuple{D, Int}, h_c::Int, starts::NTuple{D, Int},
        cf_mask::NTuple{6, Bool},
    ) where {D, FT}
    idx = @index(Global, NTuple)
    if _is_cf_ghost_cell(idx, h_f, N_f, cf_mask)
        _prolongate_scalar_cell!(dst, c_arr, alpha_t, idx, h_f, h_c, starts)
    end
end

@kernel function _prolongate_vec_kernel!(
        dst, @Const(c_arr), alpha_t::FT,
        h_f::Int, N_f::NTuple{D, Int}, h_c::Int, starts::NTuple{D, Int}, n_c::Int,
        cf_mask::NTuple{6, Bool},
    ) where {D, FT}
    idx = @index(Global, NTuple)
    if _is_cf_ghost_cell(idx, h_f, N_f, cf_mask)
        _prolongate_vec_cell!(dst, c_arr, alpha_t, idx, h_f, h_c, starts, n_c)
    end
end

@inline function _cf_slab_ranges(
        d::Int, is_lo::Bool, h_f::Int, N_f::NTuple{D, Int}, cf_mask::NTuple{6, Bool}
    ) where {D}
    return ntuple(Val(D)) do ax
        @inbounds if ax == d
            is_lo ? (1:h_f) : ((h_f + N_f[ax] + 1):(2 * h_f + N_f[ax]))
        elseif ax < d
            lo = cf_mask[2 * ax - 1] ? (h_f + 1) : h_f
            hi = cf_mask[2 * ax] ? (h_f + N_f[ax]) : (h_f + N_f[ax] + 1)
            lo:hi
        else
            lo = cf_mask[2 * ax - 1] ? 1 : h_f
            hi = cf_mask[2 * ax] ? (2 * h_f + N_f[ax]) : (h_f + N_f[ax] + 1)
            lo:hi
        end
    end
end

function _prolongate_pop_slab_cpu!(
        dst, f_old, c_new, alpha_t::FT, r::NTuple{1, UnitRange{Int}},
        h_f::Int, h_c::Int, starts::NTuple{1, Int}, n_last::Int,
    ) where {FT}
    rx = r[1]
    @inbounds for i in rx
        _prolongate_pop_cell!(dst, f_old, c_new, alpha_t, (i,), h_f, h_c, starts, n_last)
    end
    return nothing
end

function _prolongate_pop_slab_cpu!(
        dst, f_old, c_new, alpha_t::FT, r::NTuple{2, UnitRange{Int}},
        h_f::Int, h_c::Int, starts::NTuple{2, Int}, n_last::Int,
    ) where {FT}
    rx_lo, rx_hi = first(r[1]), last(r[1])
    ry_lo, ry_hi = first(r[2]), last(r[2])
    @_cpu_batch for j in ry_lo:ry_hi
        @inbounds for i in rx_lo:rx_hi
            _prolongate_pop_cell!(dst, f_old, c_new, alpha_t, (i, j), h_f, h_c, starts, n_last)
        end
    end
    return nothing
end

function _prolongate_pop_slab_cpu!(
        dst, f_old, c_new, alpha_t::FT, r::NTuple{3, UnitRange{Int}},
        h_f::Int, h_c::Int, starts::NTuple{3, Int}, n_last::Int,
    ) where {FT}
    rx_lo, rx_hi = first(r[1]), last(r[1])
    ry_lo, ry_hi = first(r[2]), last(r[2])
    rz_lo, rz_hi = first(r[3]), last(r[3])
    @_cpu_batch for k in rz_lo:rz_hi
        @inbounds for j in ry_lo:ry_hi, i in rx_lo:rx_hi
            _prolongate_pop_cell!(dst, f_old, c_new, alpha_t, (i, j, k), h_f, h_c, starts, n_last)
        end
    end
    return nothing
end

function _prolongate_pop_iso_slab_cpu!(
        dst, f_old, c_rho, c_u, alpha_t::FT, lat::VelocitySet{1, Q, FT},
        tau_f::FT, F_f::SVector{1, FT}, use_force::Bool,
        r::NTuple{1, UnitRange{Int}}, h_f::Int, h_c::Int, starts::NTuple{1, Int},
    ) where {Q, FT}
    rx = r[1]
    @inbounds for i in rx
        _reconstruct_iso_prolong_cell!(
            dst, f_old, alpha_t, c_rho, c_u, lat, tau_f, F_f, use_force, (i,), h_f, h_c, starts,
        )
    end
    return nothing
end

function _prolongate_pop_iso_slab_cpu!(
        dst, f_old, c_rho, c_u, alpha_t::FT, lat::VelocitySet{2, Q, FT},
        tau_f::FT, F_f::SVector{2, FT}, use_force::Bool,
        r::NTuple{2, UnitRange{Int}}, h_f::Int, h_c::Int, starts::NTuple{2, Int},
    ) where {Q, FT}
    rx_lo, rx_hi = first(r[1]), last(r[1])
    ry_lo, ry_hi = first(r[2]), last(r[2])
    @_cpu_batch for j in ry_lo:ry_hi
        @inbounds for i in rx_lo:rx_hi
            _reconstruct_iso_prolong_cell!(
                dst, f_old, alpha_t, c_rho, c_u, lat, tau_f, F_f, use_force, (i, j), h_f, h_c, starts,
            )
        end
    end
    return nothing
end

function _prolongate_pop_iso_slab_cpu!(
        dst, f_old, c_rho, c_u, alpha_t::FT, lat::VelocitySet{3, Q, FT},
        tau_f::FT, F_f::SVector{3, FT}, use_force::Bool,
        r::NTuple{3, UnitRange{Int}}, h_f::Int, h_c::Int, starts::NTuple{3, Int},
    ) where {Q, FT}
    rx_lo, rx_hi = first(r[1]), last(r[1])
    ry_lo, ry_hi = first(r[2]), last(r[2])
    rz_lo, rz_hi = first(r[3]), last(r[3])
    @_cpu_batch for k in rz_lo:rz_hi
        @inbounds for j in ry_lo:ry_hi, i in rx_lo:rx_hi
            _reconstruct_iso_prolong_cell!(
                dst, f_old, alpha_t, c_rho, c_u, lat, tau_f, F_f, use_force, (i, j, k), h_f, h_c, starts,
            )
        end
    end
    return nothing
end

function _prolongate_mag_slab_cpu!(
        dst, f_old, c_new, alpha_t::FT, r::NTuple{1, UnitRange{Int}},
        h_f::Int, h_c::Int, starts::NTuple{1, Int}, n1::Int, n2::Int,
    ) where {FT}
    rx = r[1]
    @inbounds for i in rx
        _prolongate_mag_cell!(dst, f_old, c_new, alpha_t, (i,), h_f, h_c, starts, n1, n2)
    end
    return nothing
end

function _prolongate_mag_slab_cpu!(
        dst, f_old, c_new, alpha_t::FT, r::NTuple{2, UnitRange{Int}},
        h_f::Int, h_c::Int, starts::NTuple{2, Int}, n1::Int, n2::Int,
    ) where {FT}
    rx_lo, rx_hi = first(r[1]), last(r[1])
    ry_lo, ry_hi = first(r[2]), last(r[2])
    @_cpu_batch for j in ry_lo:ry_hi
        @inbounds for i in rx_lo:rx_hi
            _prolongate_mag_cell!(dst, f_old, c_new, alpha_t, (i, j), h_f, h_c, starts, n1, n2)
        end
    end
    return nothing
end

function _prolongate_mag_slab_cpu!(
        dst, f_old, c_new, alpha_t::FT, r::NTuple{3, UnitRange{Int}},
        h_f::Int, h_c::Int, starts::NTuple{3, Int}, n1::Int, n2::Int,
    ) where {FT}
    rx_lo, rx_hi = first(r[1]), last(r[1])
    ry_lo, ry_hi = first(r[2]), last(r[2])
    rz_lo, rz_hi = first(r[3]), last(r[3])
    @_cpu_batch for k in rz_lo:rz_hi
        @inbounds for j in ry_lo:ry_hi, i in rx_lo:rx_hi
            _prolongate_mag_cell!(dst, f_old, c_new, alpha_t, (i, j, k), h_f, h_c, starts, n1, n2)
        end
    end
    return nothing
end

@inline function _prolongate_macro_cell_1d!(
        f_rho, f_u, f_p, f_T, f_E, f_B, f_psi,
        c_rho, c_u, c_p, c_T, c_E, c_B, c_psi,
        alpha_t::FT, i::Int, h_f::Int, h_c::Int, starts::NTuple{1, Int},
        C::Int, has_p::Bool, has_T::Bool, has_E::Bool, has_B::Bool, has_psi::Bool,
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(i - h_f, starts[1], h_c, FT)
    oma = one(FT) - alpha_t
    is_zero = alpha_t == zero(FT)
    @inbounds begin
        vr = _interp_1d(c_rho, i0, wx)
        f_rho[i] = is_zero ? vr : (oma * f_rho[i] + alpha_t * vr)
        for a in 1:C
            vu = _interp_1d(c_u, i0, wx, a)
            f_u[i, a] = is_zero ? vu : (oma * f_u[i, a] + alpha_t * vu)
        end
        if has_p
            vp = _interp_1d(c_p, i0, wx)
            f_p[i] = is_zero ? vp : (oma * f_p[i] + alpha_t * vp)
        end
        if has_T
            vT = _interp_1d(c_T, i0, wx)
            f_T[i] = is_zero ? vT : (oma * f_T[i] + alpha_t * vT)
        end
        if has_E
            vE = _interp_1d(c_E, i0, wx)
            f_E[i] = is_zero ? vE : (oma * f_E[i] + alpha_t * vE)
        end
        if has_B
            for a in 1:C
                vB = _interp_1d(c_B, i0, wx, a)
                f_B[i, a] = is_zero ? vB : (oma * f_B[i, a] + alpha_t * vB)
            end
        end
        if has_psi
            vpsi = _interp_1d(c_psi, i0, wx)
            f_psi[i] = is_zero ? vpsi : (oma * f_psi[i] + alpha_t * vpsi)
        end
    end
    return nothing
end

@inline function _prolongate_macro_cell_2d!(
        f_rho, f_u, f_p, f_T, f_E, f_B, f_psi,
        c_rho, c_u, c_p, c_T, c_E, c_B, c_psi,
        alpha_t::FT, i::Int, j::Int, h_f::Int, h_c::Int, starts::NTuple{2, Int},
        C::Int, has_p::Bool, has_T::Bool, has_E::Bool, has_B::Bool, has_psi::Bool,
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(i - h_f, starts[1], h_c, FT)
    j0, wy = _fine_to_coarse_coord(j - h_f, starts[2], h_c, FT)
    oma = one(FT) - alpha_t
    is_zero = alpha_t == zero(FT)
    @inbounds begin
        vr = _interp_2d(c_rho, i0, wx, j0, wy)
        f_rho[i, j] = is_zero ? vr : (oma * f_rho[i, j] + alpha_t * vr)
        for a in 1:C
            vu = _interp_2d(c_u, i0, wx, j0, wy, a)
            f_u[i, j, a] = is_zero ? vu : (oma * f_u[i, j, a] + alpha_t * vu)
        end
        if has_p
            vp = _interp_2d(c_p, i0, wx, j0, wy)
            f_p[i, j] = is_zero ? vp : (oma * f_p[i, j] + alpha_t * vp)
        end
        if has_T
            vT = _interp_2d(c_T, i0, wx, j0, wy)
            f_T[i, j] = is_zero ? vT : (oma * f_T[i, j] + alpha_t * vT)
        end
        if has_E
            vE = _interp_2d(c_E, i0, wx, j0, wy)
            f_E[i, j] = is_zero ? vE : (oma * f_E[i, j] + alpha_t * vE)
        end
        if has_B
            for a in 1:C
                vB = _interp_2d(c_B, i0, wx, j0, wy, a)
                f_B[i, j, a] = is_zero ? vB : (oma * f_B[i, j, a] + alpha_t * vB)
            end
        end
        if has_psi
            vpsi = _interp_2d(c_psi, i0, wx, j0, wy)
            f_psi[i, j] = is_zero ? vpsi : (oma * f_psi[i, j] + alpha_t * vpsi)
        end
    end
    return nothing
end

@inline function _prolongate_macro_cell_3d!(
        f_rho, f_u, f_p, f_T, f_E, f_B, f_psi,
        c_rho, c_u, c_p, c_T, c_E, c_B, c_psi,
        alpha_t::FT, i::Int, j::Int, k::Int, h_f::Int, h_c::Int, starts::NTuple{3, Int},
        C::Int, has_p::Bool, has_T::Bool, has_E::Bool, has_B::Bool, has_psi::Bool,
    ) where {FT}
    i0, wx = _fine_to_coarse_coord(i - h_f, starts[1], h_c, FT)
    j0, wy = _fine_to_coarse_coord(j - h_f, starts[2], h_c, FT)
    k0, wz = _fine_to_coarse_coord(k - h_f, starts[3], h_c, FT)
    oma = one(FT) - alpha_t
    is_zero = alpha_t == zero(FT)
    @inbounds begin
        vr = _interp_3d(c_rho, i0, wx, j0, wy, k0, wz)
        f_rho[i, j, k] = is_zero ? vr : (oma * f_rho[i, j, k] + alpha_t * vr)
        for a in 1:C
            vu = _interp_3d(c_u, i0, wx, j0, wy, k0, wz, a)
            f_u[i, j, k, a] = is_zero ? vu : (oma * f_u[i, j, k, a] + alpha_t * vu)
        end
        if has_p
            vp = _interp_3d(c_p, i0, wx, j0, wy, k0, wz)
            f_p[i, j, k] = is_zero ? vp : (oma * f_p[i, j, k] + alpha_t * vp)
        end
        if has_T
            vT = _interp_3d(c_T, i0, wx, j0, wy, k0, wz)
            f_T[i, j, k] = is_zero ? vT : (oma * f_T[i, j, k] + alpha_t * vT)
        end
        if has_E
            vE = _interp_3d(c_E, i0, wx, j0, wy, k0, wz)
            f_E[i, j, k] = is_zero ? vE : (oma * f_E[i, j, k] + alpha_t * vE)
        end
        if has_B
            for a in 1:C
                vB = _interp_3d(c_B, i0, wx, j0, wy, k0, wz, a)
                f_B[i, j, k, a] = is_zero ? vB : (oma * f_B[i, j, k, a] + alpha_t * vB)
            end
        end
        if has_psi
            vpsi = _interp_3d(c_psi, i0, wx, j0, wy, k0, wz)
            f_psi[i, j, k] = is_zero ? vpsi : (oma * f_psi[i, j, k] + alpha_t * vpsi)
        end
    end
    return nothing
end

function _prolongate_macro_slab_cpu!(
        ff, cf, alpha_t::FT, r::NTuple{1, UnitRange{Int}}, h_f::Int, h_c::Int, starts::NTuple{1, Int},
        C::Int, has_p::Bool, has_T::Bool, has_E::Bool, has_B::Bool, has_psi::Bool,
    ) where {FT}
    rx = r[1]
    @inbounds for i in rx
        _prolongate_macro_cell_1d!(
            ff.rho, ff.u, ff.p, ff.T, ff.E_tot, ff.B, ff.psi,
            cf.rho, cf.u, cf.p, cf.T, cf.E_tot, cf.B, cf.psi,
            alpha_t, i, h_f, h_c, starts, C, has_p, has_T, has_E, has_B, has_psi,
        )
    end
    return nothing
end

function _prolongate_macro_slab_cpu!(
        ff, cf, alpha_t::FT, r::NTuple{2, UnitRange{Int}}, h_f::Int, h_c::Int, starts::NTuple{2, Int},
        C::Int, has_p::Bool, has_T::Bool, has_E::Bool, has_B::Bool, has_psi::Bool,
    ) where {FT}
    rx_lo, rx_hi = first(r[1]), last(r[1])
    ry_lo, ry_hi = first(r[2]), last(r[2])
    f_rho = ff.rho; f_u = ff.u; f_p = ff.p; f_T = ff.T; f_E = ff.E_tot; f_B = ff.B; f_psi = ff.psi
    c_rho = cf.rho; c_u = cf.u; c_p = cf.p; c_T = cf.T; c_E = cf.E_tot; c_B = cf.B; c_psi = cf.psi
    @_cpu_batch for j in ry_lo:ry_hi
        @inbounds for i in rx_lo:rx_hi
            _prolongate_macro_cell_2d!(
                f_rho, f_u, f_p, f_T, f_E, f_B, f_psi,
                c_rho, c_u, c_p, c_T, c_E, c_B, c_psi,
                alpha_t, i, j, h_f, h_c, starts, C, has_p, has_T, has_E, has_B, has_psi,
            )
        end
    end
    return nothing
end

function _prolongate_macro_slab_cpu!(
        ff, cf, alpha_t::FT, r::NTuple{3, UnitRange{Int}}, h_f::Int, h_c::Int, starts::NTuple{3, Int},
        C::Int, has_p::Bool, has_T::Bool, has_E::Bool, has_B::Bool, has_psi::Bool,
    ) where {FT}
    rx_lo, rx_hi = first(r[1]), last(r[1])
    ry_lo, ry_hi = first(r[2]), last(r[2])
    rz_lo, rz_hi = first(r[3]), last(r[3])
    f_rho = ff.rho; f_u = ff.u; f_p = ff.p; f_T = ff.T; f_E = ff.E_tot; f_B = ff.B; f_psi = ff.psi
    c_rho = cf.rho; c_u = cf.u; c_p = cf.p; c_T = cf.T; c_E = cf.E_tot; c_B = cf.B; c_psi = cf.psi
    @_cpu_batch for k in rz_lo:rz_hi
        @inbounds for j in ry_lo:ry_hi, i in rx_lo:rx_hi
            _prolongate_macro_cell_3d!(
                f_rho, f_u, f_p, f_T, f_E, f_B, f_psi,
                c_rho, c_u, c_p, c_T, c_E, c_B, c_psi,
                alpha_t, i, j, k, h_f, h_c, starts, C, has_p, has_T, has_E, has_B, has_psi,
            )
        end
    end
    return nothing
end

function _launch_prolongate_pop!(
        dst, f_old, c_new, alpha_t::FT, grid_f::UniformGrid{D, FT}, h_c::Int, starts::NTuple{D, Int},
        n_last::Int, cf_mask::NTuple{6, Bool}, backend, use_ka::Bool,
    ) where {D, FT}
    h_f = grid_f.halo
    N_f = grid_f.N
    if !use_ka && backend isa CPU && dst isa Array
        for f_id in 1:(2 * D)
            @inbounds cf_mask[f_id] || continue
            r = _cf_slab_ranges((f_id + 1) ÷ 2, isodd(f_id), h_f, N_f, cf_mask)
            _prolongate_pop_slab_cpu!(dst, f_old, c_new, alpha_t, r, h_f, h_c, starts, n_last)
        end
    else
        _prolongate_pop_kernel!(backend)(
            dst, f_old, c_new, alpha_t, h_f, N_f, h_c, starts, n_last, cf_mask; ndrange = grid_f.N_tot,
        )
        synchronize(backend)
    end
    return nothing
end

function _launch_prolongate_pop_iso!(
        dst, f_old, c_rho, c_u, alpha_t::FT, lat::VelocitySet{D, Q, FT},
        tau_f::FT, F_f::SVector{D, FT}, use_force::Bool,
        grid_f::UniformGrid{D, FT}, h_c::Int, starts::NTuple{D, Int},
        cf_mask::NTuple{6, Bool}, backend, use_ka::Bool,
    ) where {D, Q, FT}
    h_f = grid_f.halo
    N_f = grid_f.N
    if !use_ka && backend isa CPU && dst isa Array
        for f_id in 1:(2 * D)
            @inbounds cf_mask[f_id] || continue
            r = _cf_slab_ranges((f_id + 1) ÷ 2, isodd(f_id), h_f, N_f, cf_mask)
            _prolongate_pop_iso_slab_cpu!(
                dst, f_old, c_rho, c_u, alpha_t, lat, tau_f, F_f, use_force, r, h_f, h_c, starts,
            )
        end
    else
        _prolongate_pop_iso_kernel!(backend)(
            dst, f_old, c_rho, c_u, alpha_t, lat, tau_f, F_f, use_force, h_f, N_f, h_c, starts, cf_mask;
            ndrange = grid_f.N_tot,
        )
        synchronize(backend)
    end
    return nothing
end

function _launch_prolongate_mag!(
        dst, f_old, c_new, alpha_t::FT, grid_f::UniformGrid{D, FT}, h_c::Int, starts::NTuple{D, Int},
        n1::Int, n2::Int, cf_mask::NTuple{6, Bool}, backend, use_ka::Bool,
    ) where {D, FT}
    h_f = grid_f.halo
    N_f = grid_f.N
    if !use_ka && backend isa CPU && dst isa Array
        for f_id in 1:(2 * D)
            @inbounds cf_mask[f_id] || continue
            r = _cf_slab_ranges((f_id + 1) ÷ 2, isodd(f_id), h_f, N_f, cf_mask)
            _prolongate_mag_slab_cpu!(dst, f_old, c_new, alpha_t, r, h_f, h_c, starts, n1, n2)
        end
    else
        _prolongate_mag_kernel!(backend)(
            dst, f_old, c_new, alpha_t, h_f, N_f, h_c, starts, n1, n2, cf_mask; ndrange = grid_f.N_tot,
        )
        synchronize(backend)
    end
    return nothing
end

function _launch_prolongate_scalar!(
        dst, c_arr, alpha_t::FT, grid_f::UniformGrid{D, FT}, h_c::Int, starts::NTuple{D, Int},
        cf_mask::NTuple{6, Bool}, backend, use_ka::Bool,
    ) where {D, FT}
    length(dst) == 0 && return nothing
    h_f = grid_f.halo
    N_f = grid_f.N
    _prolongate_scalar_kernel!(backend)(
        dst, c_arr, alpha_t, h_f, N_f, h_c, starts, cf_mask; ndrange = grid_f.N_tot,
    )
    synchronize(backend)
    return nothing
end

function _launch_prolongate_vec!(
        dst, c_arr, alpha_t::FT, grid_f::UniformGrid{D, FT}, h_c::Int, starts::NTuple{D, Int},
        n_c::Int, cf_mask::NTuple{6, Bool}, backend, use_ka::Bool,
    ) where {D, FT}
    length(dst) == 0 && return nothing
    h_f = grid_f.halo
    N_f = grid_f.N
    _prolongate_vec_kernel!(backend)(
        dst, c_arr, alpha_t, h_f, N_f, h_c, starts, n_c, cf_mask; ndrange = grid_f.N_tot,
    )
    synchronize(backend)
    return nothing
end

"""
    prolongate_ghost_halo!(fine_level::NestedLevel, coarse_sim, alpha_t)

Space-time prolongate distributions and macroscopic fields from `coarse_sim` onto the outer
ghost halo of `fine_level.sim`:
- `alpha_t == 0`: read `coarse_sim` at `t_n` (`active_src` before coarse advance).
- `alpha_t == 0.5`: linearly time-interpolate `0.5 * fine_old(t_n) + 0.5 * new(t_n + dt_c)`
  using `fine_level.sim`'s own previous ghost halo (`active_dst` after fine sub-step 1), so
  coarse scratch overwrites (`c_hyper` / `c_filter`) never corrupt the `t_n` state.
- For isothermal hydrodynamic `f`, applies exact Chapman–Enskog post-collision
  reconstruction from `(ρ, u, ∇u, τ_fine, F_fine)` so viscous stress and Guo forcing are
  continuous across the `2:1` interface for all `τ > 0.5` (including `τ_coarse = 1.0`).
"""
function prolongate_ghost_halo!(
        fine_level::NestedLevel{D, SimF, FT},
        coarse_sim,
        alpha_t::FT,
    ) where {D, SimF, FT <: AbstractFloat}
    fine_sim = fine_level.sim
    grid_f = fine_sim.grid
    h_c = coarse_sim.grid.halo
    starts = ntuple(d -> first(fine_level.parent_ranges[d]), Val(D))
    cf_mask = fine_level.cf_mask
    be = fine_sim.backend
    use_ka = fine_sim.use_ka_on_cpu
    p_c = coarse_sim.parity
    p_f = fine_sim.parity

    cf = coarse_sim.state.fields
    ff = fine_sim.state.fields

    c_new_f = active_src(coarse_sim.state.f, p_c)
    f_dst = active_src(fine_sim.state.f, p_f)
    f_old = active_dst(fine_sim.state.f, p_f)

    if fine_sim.state.f isa PopulationBuffer
        Q = size(f_dst, D + 1)
        if fine_sim.comp_params === nothing && length(cf.B) == 0
            tau_f = collision_tau(fine_sim.collision)
            use_force = has_forcing(fine_sim.forcing)
            F_f = eval_body_force(fine_sim.forcing, Val(D), FT)
            _launch_prolongate_pop_iso!(
                f_dst, f_old, cf.rho, cf.u, alpha_t, fine_sim.lattice,
                tau_f, F_f, use_force, grid_f, h_c, starts, cf_mask, be, use_ka,
            )
        else
            _launch_prolongate_pop!(
                f_dst, f_old, c_new_f, alpha_t, grid_f, h_c, starts, Q, cf_mask, be, use_ka,
            )
        end
    else
        n1 = size(f_dst, D + 1)
        n2 = size(f_dst, D + 2)
        _launch_prolongate_mag!(
            f_dst, f_old, c_new_f, alpha_t, grid_f, h_c, starts, n1, n2, cf_mask, be, use_ka,
        )
    end

    if fine_sim.state.phi !== nothing
        for k in eachindex(fine_sim.state.phi)
            phi_f_buf = fine_sim.state.phi[k]
            phi_c_buf = coarse_sim.state.phi[k]
            c_new_p = active_src(phi_c_buf, p_c)
            p_dst = active_src(phi_f_buf, p_f)
            p_old = active_dst(phi_f_buf, p_f)
            _launch_prolongate_pop!(
                p_dst, p_old, c_new_p, alpha_t, grid_f, h_c, starts, size(p_dst, D + 1), cf_mask, be, use_ka,
            )
        end
    end

    if fine_sim.state.h !== nothing
        c_new_h = active_src(coarse_sim.state.h, p_c)
        h_dst = active_src(fine_sim.state.h, p_f)
        h_old = active_dst(fine_sim.state.h, p_f)
        _launch_prolongate_pop!(
            h_dst, h_old, c_new_h, alpha_t, grid_f, h_c, starts, size(h_dst, D + 1), cf_mask, be, use_ka,
        )
    end

    if fine_sim.state.g !== nothing
        c_new_g = active_src(coarse_sim.state.g, p_c)
        g_dst = active_src(fine_sim.state.g, p_f)
        g_old = active_dst(fine_sim.state.g, p_f)
        _launch_prolongate_mag!(
            g_dst, g_old, c_new_g, alpha_t, grid_f, h_c, starts,
            size(g_dst, D + 1), size(g_dst, D + 2), cf_mask, be, use_ka,
        )
    end

    C = size(ff.u, D + 1)
    if !use_ka && be isa CPU && ff.rho isa Array
        h_f = grid_f.halo
        N_f = grid_f.N
        has_p = length(ff.p) > 0
        has_T = length(ff.T) > 0
        has_E = length(ff.E_tot) > 0
        has_B = length(ff.B) > 0
        has_psi = length(ff.psi) > 0
        for f_id in 1:(2 * D)
            @inbounds cf_mask[f_id] || continue
            r = _cf_slab_ranges((f_id + 1) ÷ 2, isodd(f_id), h_f, N_f, cf_mask)
            _prolongate_macro_slab_cpu!(
                ff, cf, alpha_t, r, h_f, h_c, starts, C, has_p, has_T, has_E, has_B, has_psi,
            )
        end
    else
        _launch_prolongate_scalar!(ff.rho, cf.rho, alpha_t, grid_f, h_c, starts, cf_mask, be, use_ka)
        _launch_prolongate_vec!(ff.u, cf.u, alpha_t, grid_f, h_c, starts, C, cf_mask, be, use_ka)
        _launch_prolongate_scalar!(ff.p, cf.p, alpha_t, grid_f, h_c, starts, cf_mask, be, use_ka)
        _launch_prolongate_scalar!(ff.T, cf.T, alpha_t, grid_f, h_c, starts, cf_mask, be, use_ka)
        _launch_prolongate_scalar!(ff.E_tot, cf.E_tot, alpha_t, grid_f, h_c, starts, cf_mask, be, use_ka)
        _launch_prolongate_vec!(ff.B, cf.B, alpha_t, grid_f, h_c, starts, C, cf_mask, be, use_ka)
        _launch_prolongate_scalar!(ff.psi, cf.psi, alpha_t, grid_f, h_c, starts, cf_mask, be, use_ka)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Conservative Fine-to-Coarse Restriction (2^D volumetric averaging, CPU & KA)
# ------------------------------------------------------------------------------
@inline function _avg_2d_block(arr, fx::Int, fy::Int, tail::Vararg{Int})
    @inbounds return (
        arr[fx, fy, tail...] + arr[fx + 1, fy, tail...] +
            arr[fx, fy + 1, tail...] + arr[fx + 1, fy + 1, tail...]
    ) * eltype(arr)(0.25)
end

@inline function _avg_3d_block(arr, fx::Int, fy::Int, fz::Int, tail::Vararg{Int})
    @inbounds return (
        arr[fx, fy, fz, tail...] + arr[fx + 1, fy, fz, tail...] +
            arr[fx, fy + 1, fz, tail...] + arr[fx + 1, fy + 1, fz, tail...] +
            arr[fx, fy, fz + 1, tail...] + arr[fx + 1, fy, fz + 1, tail...] +
            arr[fx, fy + 1, fz + 1, tail...] + arr[fx + 1, fy + 1, fz + 1, tail...]
    ) * eltype(arr)(0.125)
end

@inline function _avg_block(arr, f_idx::NTuple{1, Int}, tail::Vararg{Int})
    @inbounds return (arr[f_idx[1], tail...] + arr[f_idx[1] + 1, tail...]) * eltype(arr)(0.5)
end
@inline _avg_block(arr, f_idx::NTuple{2, Int}, tail::Vararg{Int}) = _avg_2d_block(arr, f_idx[1], f_idx[2], tail...)
@inline _avg_block(arr, f_idx::NTuple{3, Int}, tail::Vararg{Int}) = _avg_3d_block(arr, f_idx[1], f_idx[2], f_idx[3], tail...)

@inline function _mass_weighted_u(rho_f, u_f, f_idx::NTuple{1, Int}, a::Int, inv_rho_c::FT) where {FT}
    @inbounds return (
        rho_f[f_idx[1]] * u_f[f_idx[1], a] +
            rho_f[f_idx[1] + 1] * u_f[f_idx[1] + 1, a]
    ) * FT(0.5) * inv_rho_c
end

@inline function _mass_weighted_u(rho_f, u_f, f_idx::NTuple{2, Int}, a::Int, inv_rho_c::FT) where {FT}
    fx, fy = f_idx
    @inbounds return (
        rho_f[fx, fy] * u_f[fx, fy, a] +
            rho_f[fx + 1, fy] * u_f[fx + 1, fy, a] +
            rho_f[fx, fy + 1] * u_f[fx, fy + 1, a] +
            rho_f[fx + 1, fy + 1] * u_f[fx + 1, fy + 1, a]
    ) * FT(0.25) * inv_rho_c
end

@inline function _mass_weighted_u(rho_f, u_f, f_idx::NTuple{3, Int}, a::Int, inv_rho_c::FT) where {FT}
    fx, fy, fz = f_idx
    @inbounds return (
        rho_f[fx, fy, fz] * u_f[fx, fy, fz, a] +
            rho_f[fx + 1, fy, fz] * u_f[fx + 1, fy, fz, a] +
            rho_f[fx, fy + 1, fz] * u_f[fx, fy + 1, fz, a] +
            rho_f[fx + 1, fy + 1, fz] * u_f[fx + 1, fy + 1, fz, a] +
            rho_f[fx, fy, fz + 1] * u_f[fx, fy, fz + 1, a] +
            rho_f[fx + 1, fy, fz + 1] * u_f[fx + 1, fy, fz + 1, a] +
            rho_f[fx, fy + 1, fz + 1] * u_f[fx, fy + 1, fz + 1, a] +
            rho_f[fx + 1, fy + 1, fz + 1] * u_f[fx + 1, fy + 1, fz + 1, a]
    ) * FT(0.125) * inv_rho_c
end

@kernel function _restrict_pop_kernel!(
        c_arr, @Const(f_arr), h_c::Int, h_f::Int, starts::NTuple{D, Int}, n_last::Int
    ) where {D}
    rel = @index(Global, NTuple)
    c_idx = ntuple(d -> h_c + starts[d] - 1 + rel[d], Val(D))
    f_idx = ntuple(d -> h_f + 2 * (rel[d] - 1) + 1, Val(D))
    @inbounds for k in 1:n_last
        c_arr[c_idx..., k] = _avg_block(f_arr, f_idx, k)
    end
end

@kernel function _restrict_pop_iso_kernel!(
        c_arr, @Const(c_rho), @Const(c_u), lat::VelocitySet{D, Q, FT},
        tau_c::FT, F_c::SVector{D, FT}, use_force::Bool,
        h_c::Int, starts::NTuple{D, Int},
    ) where {D, Q, FT}
    rel = @index(Global, NTuple)
    c_idx = ntuple(d -> h_c + starts[d] - 1 + rel[d], Val(D))
    @inbounds begin
        rho = c_rho[c_idx...]
        u_vec = if D == 1
            SVector{1, FT}(c_u[c_idx[1], 1])
        elseif D == 2
            SVector{2, FT}(c_u[c_idx[1], c_idx[2], 1], c_u[c_idx[1], c_idx[2], 2])
        else
            SVector{3, FT}(
                c_u[c_idx[1], c_idx[2], c_idx[3], 1],
                c_u[c_idx[1], c_idx[2], c_idx[3], 2],
                c_u[c_idx[1], c_idx[2], c_idx[3], 3],
            )
        end
        S_c = _strain_rate_at_cell(c_u, c_idx, FT)
        for q in 1:Q
            c_arr[c_idx..., q] = _eval_post_iso_q(lat, q, rho, u_vec, S_c, tau_c, F_c, use_force)
        end
    end
end

@kernel function _restrict_mag_kernel!(
        c_arr, @Const(f_arr), h_c::Int, h_f::Int, starts::NTuple{D, Int}, n1::Int, n2::Int
    ) where {D}
    rel = @index(Global, NTuple)
    c_idx = ntuple(d -> h_c + starts[d] - 1 + rel[d], Val(D))
    f_idx = ntuple(d -> h_f + 2 * (rel[d] - 1) + 1, Val(D))
    @inbounds for a in 1:n2, k in 1:n1
        c_arr[c_idx..., k, a] = _avg_block(f_arr, f_idx, k, a)
    end
end

@kernel function _restrict_fields_kernel!(
        c_rho, c_u, c_p, c_T, c_E, c_B, @Const(c_B0), c_psi,
        @Const(f_rho), @Const(f_u), @Const(f_p), @Const(f_T), @Const(f_E), @Const(f_B), @Const(f_psi),
        is_comp::Bool, has_mhd::Bool, split_b0::Bool, has_psi::Bool,
        gamma::FT, inv_R::FT, inv_mu0::FT, p_floor::FT,
        h_c::Int, h_f::Int, starts::NTuple{D, Int}, ::Val{C},
    ) where {D, C, FT}
    rel = @index(Global, NTuple)
    c_idx = ntuple(d -> h_c + starts[d] - 1 + rel[d], Val(D))
    f_idx = ntuple(d -> h_f + 2 * (rel[d] - 1) + 1, Val(D))
    @inbounds begin
        rho_c = _avg_block(f_rho, f_idx)
        c_rho[c_idx...] = rho_c
        inv_rho_c = rho_c > FT(1.0e-30) ? (one(FT) / rho_c) : zero(FT)
        u2 = zero(FT)
        for a in 1:C
            ua = _mass_weighted_u(f_rho, f_u, f_idx, a, inv_rho_c)
            c_u[c_idx..., a] = ua
            u2 += ua * ua
        end
        B2 = zero(FT)
        if has_mhd
            for a in 1:C
                ba = _avg_block(f_B, f_idx, a)
                c_B[c_idx..., a] = ba
                bt = split_b0 ? (ba + c_B0[c_idx..., a]) : ba
                B2 += bt * bt
            end
        end
        if has_psi
            c_psi[c_idx...] = _avg_block(f_psi, f_idx)
        end
        if is_comp
            E_c = _avg_block(f_E, f_idx)
            c_E[c_idx...] = E_c
            p_c = max((gamma - one(FT)) * (E_c - FT(0.5) * rho_c * u2 - FT(0.5) * inv_mu0 * B2), p_floor)
            c_p[c_idx...] = p_c
            c_T[c_idx...] = p_c * inv_rho_c * inv_R
        elseif length(c_p) > 0
            c_p[c_idx...] = _avg_block(f_p, f_idx)
        end
    end
end

function _restrict_pop_cpu!(c_arr, f_arr, h_c::Int, h_f::Int, starts::NTuple{1, Int}, spans::NTuple{1, Int}, n_last::Int)
    nx = spans[1]
    s1 = h_c + starts[1] - 1
    @inbounds for ix in 1:nx
        cx = s1 + ix
        fx = h_f + 2 * (ix - 1) + 1
        for k in 1:n_last
            c_arr[cx, k] = _avg_block(f_arr, (fx,), k)
        end
    end
    return nothing
end

function _restrict_pop_cpu!(c_arr, f_arr, h_c::Int, h_f::Int, starts::NTuple{2, Int}, spans::NTuple{2, Int}, n_last::Int)
    nx, ny = spans
    s1 = h_c + starts[1] - 1
    s2 = h_c + starts[2] - 1
    @_cpu_batch for iy in 1:ny
        cy = s2 + iy
        fy = h_f + 2 * (iy - 1) + 1
        @inbounds for ix in 1:nx
            cx = s1 + ix
            fx = h_f + 2 * (ix - 1) + 1
            for k in 1:n_last
                c_arr[cx, cy, k] = _avg_2d_block(f_arr, fx, fy, k)
            end
        end
    end
    return nothing
end

function _restrict_pop_cpu!(c_arr, f_arr, h_c::Int, h_f::Int, starts::NTuple{3, Int}, spans::NTuple{3, Int}, n_last::Int)
    nx, ny, nz = spans
    s1 = h_c + starts[1] - 1
    s2 = h_c + starts[2] - 1
    s3 = h_c + starts[3] - 1
    @_cpu_batch for iz in 1:nz
        cz = s3 + iz
        fz = h_f + 2 * (iz - 1) + 1
        @inbounds for iy in 1:ny
            cy = s2 + iy
            fy = h_f + 2 * (iy - 1) + 1
            for ix in 1:nx
                cx = s1 + ix
                fx = h_f + 2 * (ix - 1) + 1
                for k in 1:n_last
                    c_arr[cx, cy, cz, k] = _avg_3d_block(f_arr, fx, fy, fz, k)
                end
            end
        end
    end
    return nothing
end

function _launch_restrict_pop!(
        c_arr, f_arr, h_c::Int, h_f::Int, starts::NTuple{D, Int}, spans::NTuple{D, Int},
        n_last::Int, backend, use_ka::Bool,
    ) where {D}
    if !use_ka && backend isa CPU && c_arr isa Array
        _restrict_pop_cpu!(c_arr, f_arr, h_c, h_f, starts, spans, n_last)
    else
        _restrict_pop_kernel!(backend)(
            c_arr, f_arr, h_c, h_f, starts, n_last; ndrange = spans,
        )
        synchronize(backend)
    end
    return nothing
end

function _restrict_pop_iso_cpu!(
        c_arr, c_rho, c_u, lat::VelocitySet{1, Q, FT}, tau_c::FT, F_c::SVector{1, FT}, use_force::Bool,
        h_c::Int, starts::NTuple{1, Int}, spans::NTuple{1, Int},
    ) where {Q, FT}
    nx = spans[1]
    s1 = h_c + starts[1] - 1
    @inbounds for ix in 1:nx
        cx = s1 + ix
        rho = c_rho[cx]
        u_vec = SVector{1, FT}(c_u[cx, 1])
        S_c = _strain_rate_at_cell(c_u, (cx,), FT)
        for q in 1:Q
            c_arr[cx, q] = _eval_post_iso_q(lat, q, rho, u_vec, S_c, tau_c, F_c, use_force)
        end
    end
    return nothing
end

function _restrict_pop_iso_cpu!(
        c_arr, c_rho, c_u, lat::VelocitySet{2, Q, FT}, tau_c::FT, F_c::SVector{2, FT}, use_force::Bool,
        h_c::Int, starts::NTuple{2, Int}, spans::NTuple{2, Int},
    ) where {Q, FT}
    nx, ny = spans
    s1 = h_c + starts[1] - 1
    s2 = h_c + starts[2] - 1
    @_cpu_batch for iy in 1:ny
        cy = s2 + iy
        @inbounds for ix in 1:nx
            cx = s1 + ix
            rho = c_rho[cx, cy]
            u_vec = SVector{2, FT}(c_u[cx, cy, 1], c_u[cx, cy, 2])
            S_c = _strain_rate_at_cell(c_u, (cx, cy), FT)
            for q in 1:Q
                c_arr[cx, cy, q] = _eval_post_iso_q(lat, q, rho, u_vec, S_c, tau_c, F_c, use_force)
            end
        end
    end
    return nothing
end

function _restrict_pop_iso_cpu!(
        c_arr, c_rho, c_u, lat::VelocitySet{3, Q, FT}, tau_c::FT, F_c::SVector{3, FT}, use_force::Bool,
        h_c::Int, starts::NTuple{3, Int}, spans::NTuple{3, Int},
    ) where {Q, FT}
    nx, ny, nz = spans
    s1 = h_c + starts[1] - 1
    s2 = h_c + starts[2] - 1
    s3 = h_c + starts[3] - 1
    @_cpu_batch for iz in 1:nz
        cz = s3 + iz
        @inbounds for iy in 1:ny
            cy = s2 + iy
            for ix in 1:nx
                cx = s1 + ix
                rho = c_rho[cx, cy, cz]
                u_vec = SVector{3, FT}(c_u[cx, cy, cz, 1], c_u[cx, cy, cz, 2], c_u[cx, cy, cz, 3])
                S_c = _strain_rate_at_cell(c_u, (cx, cy, cz), FT)
                for q in 1:Q
                    c_arr[cx, cy, cz, q] = _eval_post_iso_q(lat, q, rho, u_vec, S_c, tau_c, F_c, use_force)
                end
            end
        end
    end
    return nothing
end

function _launch_restrict_pop_iso!(
        c_arr, c_rho, c_u, lat::VelocitySet{D, Q, FT},
        tau_c::FT, F_c::SVector{D, FT}, use_force::Bool,
        h_c::Int, starts::NTuple{D, Int}, spans::NTuple{D, Int}, backend, use_ka::Bool,
    ) where {D, Q, FT}
    if !use_ka && backend isa CPU && c_arr isa Array
        _restrict_pop_iso_cpu!(c_arr, c_rho, c_u, lat, tau_c, F_c, use_force, h_c, starts, spans)
    else
        _restrict_pop_iso_kernel!(backend)(
            c_arr, c_rho, c_u, lat, tau_c, F_c, use_force, h_c, starts; ndrange = spans,
        )
        synchronize(backend)
    end
    return nothing
end

function _restrict_mag_cpu!(c_arr, f_arr, h_c::Int, h_f::Int, starts::NTuple{1, Int}, spans::NTuple{1, Int}, n1::Int, n2::Int)
    nx = spans[1]
    s1 = h_c + starts[1] - 1
    @inbounds for ix in 1:nx
        cx = s1 + ix
        fx = h_f + 2 * (ix - 1) + 1
        for a in 1:n2, k in 1:n1
            c_arr[cx, k, a] = _avg_block(f_arr, (fx,), k, a)
        end
    end
    return nothing
end

function _restrict_mag_cpu!(c_arr, f_arr, h_c::Int, h_f::Int, starts::NTuple{2, Int}, spans::NTuple{2, Int}, n1::Int, n2::Int)
    nx, ny = spans
    s1 = h_c + starts[1] - 1
    s2 = h_c + starts[2] - 1
    @_cpu_batch for iy in 1:ny
        cy = s2 + iy
        fy = h_f + 2 * (iy - 1) + 1
        @inbounds for ix in 1:nx
            cx = s1 + ix
            fx = h_f + 2 * (ix - 1) + 1
            for a in 1:n2, k in 1:n1
                c_arr[cx, cy, k, a] = _avg_2d_block(f_arr, fx, fy, k, a)
            end
        end
    end
    return nothing
end

function _restrict_mag_cpu!(c_arr, f_arr, h_c::Int, h_f::Int, starts::NTuple{3, Int}, spans::NTuple{3, Int}, n1::Int, n2::Int)
    nx, ny, nz = spans
    s1 = h_c + starts[1] - 1
    s2 = h_c + starts[2] - 1
    s3 = h_c + starts[3] - 1
    @_cpu_batch for iz in 1:nz
        cz = s3 + iz
        fz = h_f + 2 * (iz - 1) + 1
        @inbounds for iy in 1:ny
            cy = s2 + iy
            fy = h_f + 2 * (iy - 1) + 1
            for ix in 1:nx
                cx = s1 + ix
                fx = h_f + 2 * (ix - 1) + 1
                for a in 1:n2, k in 1:n1
                    c_arr[cx, cy, cz, k, a] = _avg_3d_block(f_arr, fx, fy, fz, k, a)
                end
            end
        end
    end
    return nothing
end

function _launch_restrict_mag!(
        c_arr, f_arr, h_c::Int, h_f::Int, starts::NTuple{D, Int}, spans::NTuple{D, Int},
        n1::Int, n2::Int, backend, use_ka::Bool,
    ) where {D}
    if !use_ka && backend isa CPU && c_arr isa Array
        _restrict_mag_cpu!(c_arr, f_arr, h_c, h_f, starts, spans, n1, n2)
    else
        _restrict_mag_kernel!(backend)(
            c_arr, f_arr, h_c, h_f, starts, n1, n2; ndrange = spans,
        )
        synchronize(backend)
    end
    return nothing
end

@inline function _restrict_fields_cell!(
        c_rho, c_u, c_p, c_T, c_E, c_B, c_B0, c_psi,
        f_rho, f_u, f_p, f_T, f_E, f_B, f_psi,
        c_idx::NTuple{D, Int}, f_idx::NTuple{D, Int},
        C::Int, is_comp::Bool, has_mhd::Bool, split_b0::Bool, has_psi::Bool,
        gamma::FT, inv_R::FT, inv_mu0::FT, p_floor::FT,
    ) where {D, FT}
    @inbounds begin
        rho_c = _avg_block(f_rho, f_idx)
        c_rho[c_idx...] = rho_c
        inv_rho_c = rho_c > FT(1.0e-30) ? (one(FT) / rho_c) : zero(FT)
        u2 = zero(FT)
        for a in 1:C
            ua = _mass_weighted_u(f_rho, f_u, f_idx, a, inv_rho_c)
            c_u[c_idx..., a] = ua
            u2 += ua * ua
        end
        B2 = zero(FT)
        if has_mhd
            for a in 1:C
                ba = _avg_block(f_B, f_idx, a)
                c_B[c_idx..., a] = ba
                bt = split_b0 ? (ba + c_B0[c_idx..., a]) : ba
                B2 += bt * bt
            end
        end
        if has_psi
            c_psi[c_idx...] = _avg_block(f_psi, f_idx)
        end
        if is_comp
            E_c = _avg_block(f_E, f_idx)
            c_E[c_idx...] = E_c
            p_val = max((gamma - one(FT)) * (E_c - FT(0.5) * rho_c * u2 - FT(0.5) * inv_mu0 * B2), p_floor)
            c_p[c_idx...] = p_val
            c_T[c_idx...] = p_val * inv_rho_c * inv_R
        elseif length(c_p) > 0
            c_p[c_idx...] = _avg_block(f_p, f_idx)
        end
    end
    return nothing
end

function _restrict_fields_cpu!(
        cf, ff, h_c::Int, h_f::Int, starts::NTuple{1, Int}, spans::NTuple{1, Int},
        C::Int, is_comp::Bool, has_mhd::Bool, split_b0::Bool, has_psi::Bool,
        gamma::FT, inv_R::FT, inv_mu0::FT, p_floor::FT,
    ) where {FT}
    nx = spans[1]
    s1 = h_c + starts[1] - 1
    c_rho = cf.rho; c_u = cf.u; c_p = cf.p; c_T = cf.T; c_E = cf.E_tot; c_B = cf.B; c_B0 = cf.B0; c_psi = cf.psi
    f_rho = ff.rho; f_u = ff.u; f_p = ff.p; f_T = ff.T; f_E = ff.E_tot; f_B = ff.B; f_psi = ff.psi
    for ix in 1:nx
        _restrict_fields_cell!(
            c_rho, c_u, c_p, c_T, c_E, c_B, c_B0, c_psi,
            f_rho, f_u, f_p, f_T, f_E, f_B, f_psi,
            (s1 + ix,), (h_f + 2 * (ix - 1) + 1,),
            C, is_comp, has_mhd, split_b0, has_psi, gamma, inv_R, inv_mu0, p_floor,
        )
    end
    return nothing
end

function _restrict_fields_cpu!(
        cf, ff, h_c::Int, h_f::Int, starts::NTuple{2, Int}, spans::NTuple{2, Int},
        C::Int, is_comp::Bool, has_mhd::Bool, split_b0::Bool, has_psi::Bool,
        gamma::FT, inv_R::FT, inv_mu0::FT, p_floor::FT,
    ) where {FT}
    nx, ny = spans
    s1 = h_c + starts[1] - 1
    s2 = h_c + starts[2] - 1
    flags = (is_comp, has_mhd, split_b0, has_psi)
    params = (gamma, inv_R, inv_mu0, p_floor)
    meta = (nx, s1, s2, h_f, C)
    c_rho = cf.rho; c_u = cf.u; c_p = cf.p; c_T = cf.T; c_E = cf.E_tot; c_B = cf.B; c_B0 = cf.B0; c_psi = cf.psi
    f_rho = ff.rho; f_u = ff.u; f_p = ff.p; f_T = ff.T; f_E = ff.E_tot; f_B = ff.B; f_psi = ff.psi
    @_cpu_batch for iy in 1:ny
        cy = meta[3] + iy
        fy = meta[4] + 2 * (iy - 1) + 1
        for ix in 1:meta[1]
            _restrict_fields_cell!(
                c_rho, c_u, c_p, c_T, c_E, c_B, c_B0, c_psi,
                f_rho, f_u, f_p, f_T, f_E, f_B, f_psi,
                (meta[2] + ix, cy), (meta[4] + 2 * (ix - 1) + 1, fy),
                meta[5], flags[1], flags[2], flags[3], flags[4],
                params[1], params[2], params[3], params[4],
            )
        end
    end
    return nothing
end

function _restrict_fields_cpu!(
        cf, ff, h_c::Int, h_f::Int, starts::NTuple{3, Int}, spans::NTuple{3, Int},
        C::Int, is_comp::Bool, has_mhd::Bool, split_b0::Bool, has_psi::Bool,
        gamma::FT, inv_R::FT, inv_mu0::FT, p_floor::FT,
    ) where {FT}
    nx, ny, nz = spans
    s1 = h_c + starts[1] - 1
    s2 = h_c + starts[2] - 1
    s3 = h_c + starts[3] - 1
    flags = (is_comp, has_mhd, split_b0, has_psi)
    params = (gamma, inv_R, inv_mu0, p_floor)
    meta = (nx, ny, s1, s2, s3, h_f, C)
    c_rho = cf.rho; c_u = cf.u; c_p = cf.p; c_T = cf.T; c_E = cf.E_tot; c_B = cf.B; c_B0 = cf.B0; c_psi = cf.psi
    f_rho = ff.rho; f_u = ff.u; f_p = ff.p; f_T = ff.T; f_E = ff.E_tot; f_B = ff.B; f_psi = ff.psi
    @_cpu_batch for iz in 1:nz
        cz = meta[5] + iz
        fz = meta[6] + 2 * (iz - 1) + 1
        for iy in 1:meta[2]
            cy = meta[4] + iy
            fy = meta[6] + 2 * (iy - 1) + 1
            for ix in 1:meta[1]
                _restrict_fields_cell!(
                    c_rho, c_u, c_p, c_T, c_E, c_B, c_B0, c_psi,
                    f_rho, f_u, f_p, f_T, f_E, f_B, f_psi,
                    (meta[3] + ix, cy, cz), (meta[6] + 2 * (ix - 1) + 1, fy, fz),
                    meta[7], flags[1], flags[2], flags[3], flags[4],
                    params[1], params[2], params[3], params[4],
                )
            end
        end
    end
    return nothing
end

"""
    restrict_to_coarse!(coarse_sim, fine_level::NestedLevel)

Conservatively restrict `fine_level.sim` interior macroscopic fields and populations onto
the overlapped `fine_level.parent_ranges` of `coarse_sim` via exact `2^D` volumetric
averaging (with mass-weighted momentum, energy-consistent pressure recomputation for
compressible flows, and exact post-collision Chapman–Enskog reconstruction for isothermal
hydrodynamics).
"""
function restrict_to_coarse!(
        coarse_sim,
        fine_level::NestedLevel{D, SimF, FT},
    ) where {D, SimF, FT <: AbstractFloat}
    fine_sim = fine_level.sim
    h_c = coarse_sim.grid.halo
    h_f = fine_sim.grid.halo
    starts = ntuple(d -> first(fine_level.parent_ranges[d]), Val(D))
    spans = ntuple(d -> length(fine_level.parent_ranges[d]), Val(D))
    be = coarse_sim.backend
    use_ka = coarse_sim.use_ka_on_cpu
    p_c = coarse_sim.parity
    p_f = fine_sim.parity

    # 1. Restrict macroscopic fields first so isothermal post-collision reconstruction can read cf.rho & cf.u
    cf = coarse_sim.state.fields
    ff = fine_sim.state.fields
    vc = _macro_ncomp(cf)
    C = size(cf.u, D + 1)
    is_comp = coarse_sim.comp_params !== nothing
    has_mhd = length(cf.B) > 0
    split_b0 = has_mhd && !isempty(cf.B0)
    has_psi = length(cf.psi) > 0
    gamma = is_comp ? coarse_sim.comp_params.gamma : FT(5 / 3)
    inv_R = is_comp ? (one(FT) / coarse_sim.comp_params.R_gas) : one(FT)
    p_floor = is_comp ? coarse_sim.comp_params.p_floor : FT(1.0e-12)
    inv_mu0 = coarse_sim.inv_mu0

    if !use_ka && be isa CPU && cf.rho isa Array
        _restrict_fields_cpu!(
            cf, ff, h_c, h_f, starts, spans,
            C, is_comp, has_mhd, split_b0, has_psi, gamma, inv_R, inv_mu0, p_floor,
        )
    else
        _restrict_fields_kernel!(be)(
            cf.rho, cf.u, cf.p, cf.T, cf.E_tot, cf.B, cf.B0, cf.psi,
            ff.rho, ff.u, ff.p, ff.T, ff.E_tot, ff.B, ff.psi,
            is_comp, has_mhd, split_b0, has_psi, gamma, inv_R, inv_mu0, p_floor,
            h_c, h_f, starts, vc; ndrange = spans,
        )
        synchronize(be)
    end

    # 2. Restrict populations onto coarse active_src
    c_f = active_src(coarse_sim.state.f, p_c)
    f_f = active_src(fine_sim.state.f, p_f)
    if coarse_sim.state.f isa PopulationBuffer
        if !is_comp && !has_mhd
            if coarse_sim.dist !== nothing
                exchange_halos!(
                    cf.u, coarse_sim.dist.exchange, coarse_sim.dist.partition, coarse_sim.dist.comm, be;
                    use_ka = use_ka, tag_base = 610,
                )
            end
            tau_c = collision_tau(coarse_sim.collision)
            use_force = has_forcing(coarse_sim.forcing)
            F_c = eval_body_force(coarse_sim.forcing, Val(D), FT)
            _launch_restrict_pop_iso!(
                c_f, cf.rho, cf.u, coarse_sim.lattice,
                tau_c, F_c, use_force, h_c, starts, spans, be, use_ka,
            )
        else
            _launch_restrict_pop!(
                c_f, f_f, h_c, h_f, starts, spans, size(c_f, D + 1), be, use_ka,
            )
        end
    else
        _launch_restrict_mag!(
            c_f, f_f, h_c, h_f, starts, spans, size(c_f, D + 1), size(c_f, D + 2), be, use_ka,
        )
    end

    if coarse_sim.state.phi !== nothing
        for k in eachindex(coarse_sim.state.phi)
            c_p = active_src(coarse_sim.state.phi[k], p_c)
            f_p = active_src(fine_sim.state.phi[k], p_f)
            _launch_restrict_pop!(
                c_p, f_p, h_c, h_f, starts, spans, size(c_p, D + 1), be, use_ka,
            )
        end
    end

    if coarse_sim.state.h !== nothing
        c_h = active_src(coarse_sim.state.h, p_c)
        f_h = active_src(fine_sim.state.h, p_f)
        _launch_restrict_pop!(
            c_h, f_h, h_c, h_f, starts, spans, size(c_h, D + 1), be, use_ka,
        )
    end

    if coarse_sim.state.g !== nothing
        c_g = active_src(coarse_sim.state.g, p_c)
        f_g = active_src(fine_sim.state.g, p_f)
        _launch_restrict_mag!(
            c_g, f_g, h_c, h_f, starts, spans, size(c_g, D + 1), size(c_g, D + 2), be, use_ka,
        )
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Conservative Berger–Colella Coarse–Fine Flux Refluxing (:vectorial axial stencils)
# ------------------------------------------------------------------------------
@inline function _face_coarse_idx(
        ::Int, c_ax::Int, ::NTuple{1, Int}, ::Int, ::Int, ::Int
    )
    return (c_ax,)
end

@inline function _face_coarse_idx(
        d::Int, c_ax::Int, starts::NTuple{2, Int}, h_c::Int, it1::Int, ::Int
    )
    return d == 1 ? (c_ax, h_c + starts[2] - 1 + it1) : (h_c + starts[1] - 1 + it1, c_ax)
end

@inline function _face_coarse_idx(
        d::Int, c_ax::Int, starts::NTuple{3, Int}, h_c::Int, it1::Int, it2::Int
    )
    if d == 1
        return (c_ax, h_c + starts[2] - 1 + it1, h_c + starts[3] - 1 + it2)
    elseif d == 2
        return (h_c + starts[1] - 1 + it1, c_ax, h_c + starts[3] - 1 + it2)
    else
        return (h_c + starts[1] - 1 + it1, h_c + starts[2] - 1 + it2, c_ax)
    end
end

@inline function _fine_face_flux_sum(
        arr, ::Val{1}, ::Int, f_int_d::Int, f_gh_d::Int, ::Int, ::Int, ::Int,
        q_out::Int, q_in::Int, m::Int, ::Type{FT},
    ) where {FT}
    @inbounds return arr[f_int_d, q_out, m] - arr[f_gh_d, q_in, m]
end

@inline function _fine_face_flux_sum(
        arr, ::Val{2}, d::Int, f_int_d::Int, f_gh_d::Int, h_f::Int, it1::Int, ::Int,
        q_out::Int, q_in::Int, m::Int, ::Type{FT},
    ) where {FT}
    ft0 = h_f + 2 * (it1 - 1) + 1
    @inbounds if d == 1
        return (arr[f_int_d, ft0, q_out, m] - arr[f_gh_d, ft0, q_in, m]) +
            (arr[f_int_d, ft0 + 1, q_out, m] - arr[f_gh_d, ft0 + 1, q_in, m])
    else
        return (arr[ft0, f_int_d, q_out, m] - arr[ft0, f_gh_d, q_in, m]) +
            (arr[ft0 + 1, f_int_d, q_out, m] - arr[ft0 + 1, f_gh_d, q_in, m])
    end
end

@inline function _fine_face_flux_sum(
        arr, ::Val{3}, d::Int, f_int_d::Int, f_gh_d::Int, h_f::Int, it1::Int, it2::Int,
        q_out::Int, q_in::Int, m::Int, ::Type{FT},
    ) where {FT}
    ft1 = h_f + 2 * (it1 - 1) + 1
    ft2 = h_f + 2 * (it2 - 1) + 1
    acc = zero(FT)
    @inbounds for o2 in 0:1, o1 in 0:1
        if d == 1
            acc += arr[f_int_d, ft1 + o1, ft2 + o2, q_out, m] - arr[f_gh_d, ft1 + o1, ft2 + o2, q_in, m]
        elseif d == 2
            acc += arr[ft1 + o1, f_int_d, ft2 + o2, q_out, m] - arr[ft1 + o1, f_gh_d, ft2 + o2, q_in, m]
        else
            acc += arr[ft1 + o1, ft2 + o2, f_int_d, q_out, m] - arr[ft1 + o1, ft2 + o2, f_gh_d, q_in, m]
        end
    end
    return acc
end

@kernel function _reflux_record_coarse_kernel!(
        df_arr, @Const(c_arr), d::Int, c_ext_d::Int, c_int_d::Int,
        q_in::Int, q_out::Int, starts::NTuple{D, Int}, h_c::Int, n_comp::Int,
    ) where {D}
    it1, it2 = @index(Global, NTuple)
    c_ext = _face_coarse_idx(d, c_ext_d, starts, h_c, it1, it2)
    c_int = _face_coarse_idx(d, c_int_d, starts, h_c, it1, it2)
    @inbounds for m in 1:n_comp
        df_arr[it1, it2, m] = c_arr[c_ext..., q_in, m] - c_arr[c_int..., q_out, m]
    end
end

@kernel function _reflux_record_fine_kernel!(
        df_arr, @Const(f_arr), d::Int, f_int_d::Int, f_gh_d::Int,
        q_out::Int, q_in::Int, h_f::Int, vol_wt::FT, n_comp::Int, ::Val{D},
    ) where {D, FT}
    it1, it2 = @index(Global, NTuple)
    @inbounds for m in 1:n_comp
        df_arr[it1, it2, m] += vol_wt * _fine_face_flux_sum(
            f_arr, Val(D), d, f_int_d, f_gh_d, h_f, it1, it2, q_out, q_in, m, FT,
        )
    end
end

@inline function _reflux_apply_cell!(
        c_f, c_g, df_f, df_g,
        rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, floor_hits, solid_mask,
        lat::VelocitySet{D, Q, FT}, lat_m::VelocitySet{D, Qm, FT},
        c_ext::NTuple{D, Int}, it1::Int, it2::Int,
        gamma::FT, inv_R::FT, rho_floor::FT, p_floor::FT, inv_mu0::FT, boris_inv_cA2::FT,
        F_vec::SVector{C, FT}, use_force::Bool,
        ::Val{C}, has_mhd::Bool, split_b0::Bool,
    ) where {D, Q, Qm, C, FT <: AbstractFloat}
    if solid_mask !== nothing && @inbounds(solid_mask[c_ext...])
        return nothing
    end
    @inbounds begin
        for m in 1:(C + 2)
            dm = df_f[it1, it2, m]
            for q in 1:Q
                c_f[c_ext..., q, m] += lat.w[q] * dm
            end
        end
        B_evol = if has_mhd && c_g !== nothing && df_g !== nothing
            for a in 1:C
                da = df_g[it1, it2, a]
                for k in 1:Qm
                    c_g[c_ext..., k, a] += lat_m.w[k] * da
                end
            end
            SVector{C, FT}(
                ntuple(Val(C)) do a
                    sb = zero(FT)
                    for k in 1:Qm
                        sb += c_g[c_ext..., k, a]
                    end
                    B_arr[c_ext..., a] = sb
                    sb
                end,
            )
        else
            zero(SVector{C, FT})
        end

        rho_raw = zero(FT)
        E_raw = zero(FT)
        for q in 1:Q
            rho_raw += c_f[c_ext..., q, 1]
            E_raw += c_f[c_ext..., q, C + 2]
        end
        hit_rho = rho_raw < rho_floor
        rho = hit_rho ? rho_floor : rho_raw
        m_raw = SVector{C, FT}(
            ntuple(Val(C)) do a
                sm = zero(FT)
                for q in 1:Q
                    sm += c_f[c_ext..., q, 1 + a]
                end
                sm
            end,
        )
        m_phys = use_force ? (m_raw - FT(0.5) * F_vec) : m_raw
        B0_vec = (has_mhd && split_b0) ? SVector{C, FT}(ntuple(a -> B0_arr[c_ext..., a], Val(C))) : zero(SVector{C, FT})
        B_tot = (has_mhd && split_b0) ? (B_evol + B0_vec) : B_evol

        u_tilde = m_phys / rho
        if has_mhd && boris_inv_cA2 > zero(FT)
            u_prev = SVector{C, FT}(ntuple(a -> u_arr[c_ext..., a], Val(C)))
            m_base = rho * u_prev
            m_new = m_base + boris_project(rho, m_phys - m_base, B_tot, inv_mu0, boris_inv_cA2)
            u_lab = m_new / rho
        else
            m_new = m_phys
            u_lab = u_tilde
        end

        u_dot_F = zero(FT)
        kin_e = zero(FT)
        mag_e_pert = zero(FT)
        mag_e_tot = zero(FT)
        u_lab_sq = zero(FT)
        for a in 1:C
            if use_force
                u_dot_F += u_tilde[a] * F_vec[a]
            end
            kin_e += u_tilde[a] * m_phys[a]
            u_lab_sq += u_lab[a] * u_lab[a]
            if has_mhd
                mag_e_pert += B_evol[a] * B_evol[a]
                mag_e_tot += B_tot[a] * B_tot[a]
            end
        end
        kin_e *= FT(0.5)
        mag_e_pert *= FT(0.5) * inv_mu0
        mag_e_tot *= FT(0.5) * inv_mu0

        E_phys = use_force ? (E_raw - FT(0.5) * u_dot_F) : E_raw
        p_raw = (gamma - one(FT)) * (E_phys - kin_e - mag_e_pert)
        hit_p = p_raw < p_floor
        p = hit_p ? p_floor : p_raw
        T = p * inv_R / rho
        if hit_rho || hit_p
            Atomix.@atomic floor_hits[1] += 1
        end
        E_lab = p / (gamma - one(FT)) + FT(0.5) * rho * u_lab_sq + mag_e_tot

        if has_mhd && boris_inv_cA2 > zero(FT)
            dE_b = FT(0.5) * rho * u_lab_sq - kin_e
            for q in 1:Q
                wq = lat.w[q]
                for a in 1:C
                    c_f[c_ext..., q, 1 + a] += wq * (m_new[a] - m_phys[a])
                end
                c_f[c_ext..., q, C + 2] += wq * dE_b
            end
        end

        rho_arr[c_ext...] = rho
        for a in 1:C
            u_arr[c_ext..., a] = u_lab[a]
        end
        p_arr[c_ext...] = p
        T_arr[c_ext...] = T
        E_arr[c_ext...] = E_lab
    end
    return nothing
end

@kernel function _reflux_apply_coarse_kernel!(
        c_f, c_g, @Const(df_f), @Const(df_g),
        rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, @Const(B0_arr), floor_hits, @Const(solid_mask),
        lat::VelocitySet{D, Q, FT}, lat_m::VelocitySet{D, Qm, FT},
        d::Int, c_ext_d::Int, starts::NTuple{D, Int}, h_c::Int,
        gamma::FT, inv_R::FT, rho_floor::FT, p_floor::FT, inv_mu0::FT, boris_inv_cA2::FT,
        F_vec::SVector{C, FT}, use_force::Bool,
        vc::Val{C}, has_mhd::Bool, split_b0::Bool,
    ) where {D, Q, Qm, C, FT}
    it1, it2 = @index(Global, NTuple)
    c_ext = _face_coarse_idx(d, c_ext_d, starts, h_c, it1, it2)
    _reflux_apply_cell!(
        c_f, c_g, df_f, df_g,
        rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, floor_hits, solid_mask,
        lat, lat_m, c_ext, it1, it2,
        gamma, inv_R, rho_floor, p_floor, inv_mu0, boris_inv_cA2,
        F_vec, use_force, vc, has_mhd, split_b0,
    )
end

function reflux_record_coarse!(coarse_sim, fine_level::NestedLevel{D, SimF, FT, Nothing}) where {D, SimF, FT}
    return nothing
end

function reflux_record_coarse!(
        coarse_sim, fine_level::NestedLevel{D, SimF, FT, <:RefluxRegister{D, FT}}
    ) where {D, SimF, FT}
    reg = fine_level.reflux
    p_ranges = fine_level.parent_ranges
    starts = ntuple(d -> first(p_ranges[d]), Val(D))
    spans = ntuple(d -> length(p_ranges[d]), Val(D))
    h_c = coarse_sim.grid.halo
    be = coarse_sim.backend
    use_ka = coarse_sim.use_ka_on_cpu
    c_f = active_src(coarse_sim.state.f, coarse_sim.parity)
    c_g = (reg.df_g !== nothing && coarse_sim.state.g !== nothing) ? active_src(coarse_sim.state.g, coarse_sim.parity) : nothing
    M_f = size(c_f, D + 2)
    C_g = size(coarse_sim.state.fields.u, D + 1)
    is_cpu_fast = !use_ka && be isa CPU && c_f isa Array

    for f_id in 1:(2 * D)
        @inbounds fine_level.cf_mask[f_id] || continue
        d = (f_id + 1) ÷ 2
        is_lo = isodd(f_id)
        c_ext_d = is_lo ? (h_c + first(p_ranges[d]) - 1) : (h_c + last(p_ranges[d]) + 1)
        c_int_d = is_lo ? (h_c + first(p_ranges[d])) : (h_c + last(p_ranges[d]))
        q_in = is_lo ? reg.q_pos[d] : reg.q_neg[d]
        q_out = is_lo ? reg.q_neg[d] : reg.q_pos[d]
        nt1, nt2 = _face_transverse_spans(spans, d)
        df_f_face = reg.df_f[f_id]
        if is_cpu_fast
            @inbounds for it2 in 1:nt2, it1 in 1:nt1
                c_ext = _face_coarse_idx(d, c_ext_d, starts, h_c, it1, it2)
                c_int = _face_coarse_idx(d, c_int_d, starts, h_c, it1, it2)
                for m in 1:M_f
                    df_f_face[it1, it2, m] = c_f[c_ext..., q_in, m] - c_f[c_int..., q_out, m]
                end
            end
        else
            _reflux_record_coarse_kernel!(be)(
                df_f_face, c_f, d, c_ext_d, c_int_d, q_in, q_out, starts, h_c, M_f;
                ndrange = (nt1, nt2),
            )
        end
        if c_g !== nothing && reg.df_g !== nothing
            qm_in = is_lo ? reg.qm_pos[d] : reg.qm_neg[d]
            qm_out = is_lo ? reg.qm_neg[d] : reg.qm_pos[d]
            df_g_face = reg.df_g[f_id]
            if is_cpu_fast
                @inbounds for it2 in 1:nt2, it1 in 1:nt1
                    c_ext = _face_coarse_idx(d, c_ext_d, starts, h_c, it1, it2)
                    c_int = _face_coarse_idx(d, c_int_d, starts, h_c, it1, it2)
                    for a in 1:C_g
                        df_g_face[it1, it2, a] = c_g[c_ext..., qm_in, a] - c_g[c_int..., qm_out, a]
                    end
                end
            else
                _reflux_record_coarse_kernel!(be)(
                    df_g_face, c_g, d, c_ext_d, c_int_d, qm_in, qm_out, starts, h_c, C_g;
                    ndrange = (nt1, nt2),
                )
            end
        end
    end
    is_cpu_fast || synchronize(be)
    return nothing
end

function reflux_record_fine!(fine_level::NestedLevel{D, SimF, FT, Nothing}) where {D, SimF, FT}
    return nothing
end

function reflux_record_fine!(
        fine_level::NestedLevel{D, SimF, FT, <:RefluxRegister{D, FT}}
    ) where {D, SimF, FT}
    reg = fine_level.reflux
    fine_sim = fine_level.sim
    spans = ntuple(d -> length(fine_level.parent_ranges[d]), Val(D))
    h_f = fine_sim.grid.halo
    N_f = fine_sim.grid.N
    be = fine_sim.backend
    use_ka = fine_sim.use_ka_on_cpu
    f_f = active_src(fine_sim.state.f, fine_sim.parity)
    f_g = (reg.df_g !== nothing && fine_sim.state.g !== nothing) ? active_src(fine_sim.state.g, fine_sim.parity) : nothing
    M_f = size(f_f, D + 2)
    C_g = size(fine_sim.state.fields.u, D + 1)
    vol_wt = one(FT) / FT(1 << D)
    is_cpu_fast = !use_ka && be isa CPU && f_f isa Array

    for f_id in 1:(2 * D)
        @inbounds fine_level.cf_mask[f_id] || continue
        d = (f_id + 1) ÷ 2
        is_lo = isodd(f_id)
        f_int_d = is_lo ? (h_f + 1) : (h_f + N_f[d])
        f_gh_d = is_lo ? h_f : (h_f + N_f[d] + 1)
        q_in = is_lo ? reg.q_pos[d] : reg.q_neg[d]
        q_out = is_lo ? reg.q_neg[d] : reg.q_pos[d]
        nt1, nt2 = _face_transverse_spans(spans, d)
        df_f_face = reg.df_f[f_id]
        if is_cpu_fast
            @inbounds for it2 in 1:nt2, it1 in 1:nt1
                for m in 1:M_f
                    df_f_face[it1, it2, m] += vol_wt * _fine_face_flux_sum(
                        f_f, Val(D), d, f_int_d, f_gh_d, h_f, it1, it2, q_out, q_in, m, FT,
                    )
                end
            end
        else
            _reflux_record_fine_kernel!(be)(
                df_f_face, f_f, d, f_int_d, f_gh_d, q_out, q_in, h_f, vol_wt, M_f, Val(D);
                ndrange = (nt1, nt2),
            )
        end
        if f_g !== nothing && reg.df_g !== nothing
            qm_in = is_lo ? reg.qm_pos[d] : reg.qm_neg[d]
            qm_out = is_lo ? reg.qm_neg[d] : reg.qm_pos[d]
            df_g_face = reg.df_g[f_id]
            if is_cpu_fast
                @inbounds for it2 in 1:nt2, it1 in 1:nt1
                    for a in 1:C_g
                        df_g_face[it1, it2, a] += vol_wt * _fine_face_flux_sum(
                            f_g, Val(D), d, f_int_d, f_gh_d, h_f, it1, it2, qm_out, qm_in, a, FT,
                        )
                    end
                end
            else
                _reflux_record_fine_kernel!(be)(
                    df_g_face, f_g, d, f_int_d, f_gh_d, qm_out, qm_in, h_f, vol_wt, C_g, Val(D);
                    ndrange = (nt1, nt2),
                )
            end
        end
    end
    is_cpu_fast || synchronize(be)
    return nothing
end

function reflux_apply_coarse!(coarse_sim, fine_level::NestedLevel{D, SimF, FT, Nothing}) where {D, SimF, FT}
    return nothing
end

function reflux_apply_coarse!(
        coarse_sim, fine_level::NestedLevel{D, SimF, FT, <:RefluxRegister{D, FT}}
    ) where {D, SimF, FT}
    reg = fine_level.reflux
    p_ranges = fine_level.parent_ranges
    starts = ntuple(d -> first(p_ranges[d]), Val(D))
    spans = ntuple(d -> length(p_ranges[d]), Val(D))
    h_c = coarse_sim.grid.halo
    be = coarse_sim.backend
    use_ka = coarse_sim.use_ka_on_cpu
    c_f = active_src(coarse_sim.state.f, coarse_sim.parity)
    c_g = (reg.df_g !== nothing && coarse_sim.state.g !== nothing) ? active_src(coarse_sim.state.g, coarse_sim.parity) : nothing
    cf = coarse_sim.state.fields
    cparams = coarse_sim.comp_params
    lat = coarse_sim.lattice
    lat_m = coarse_sim.magnetic_lattice
    solid_mask = coarse_sim.obstacles === nothing ? nothing : coarse_sim.obstacles.solid_mask
    vc = _macro_ncomp(cf)
    has_mhd = c_g !== nothing
    split_b0 = !isempty(cf.B0)
    use_force = has_forcing(coarse_sim.forcing)
    F_vec = eval_body_force(coarse_sim.forcing, vc, FT)
    floor_hits = coarse_sim.work.floor_hits
    gamma = cparams.gamma
    inv_R = one(FT) / cparams.R_gas
    rho_floor = cparams.rho_floor
    p_floor = cparams.p_floor
    inv_mu0 = coarse_sim.inv_mu0
    boris_inv_cA2 = cparams.boris_inv_cA2
    is_cpu_fast = !use_ka && be isa CPU && c_f isa Array

    for f_id in 1:(2 * D)
        @inbounds fine_level.cf_mask[f_id] || continue
        d = (f_id + 1) ÷ 2
        is_lo = isodd(f_id)
        c_ext_d = is_lo ? (h_c + first(p_ranges[d]) - 1) : (h_c + last(p_ranges[d]) + 1)
        nt1, nt2 = _face_transverse_spans(spans, d)
        df_f_face = reg.df_f[f_id]
        df_g_face = reg.df_g === nothing ? nothing : reg.df_g[f_id]
        if is_cpu_fast
            for it2 in 1:nt2, it1 in 1:nt1
                c_ext = _face_coarse_idx(d, c_ext_d, starts, h_c, it1, it2)
                _reflux_apply_cell!(
                    c_f, c_g, df_f_face, df_g_face,
                    cf.rho, cf.u, cf.p, cf.T, cf.E_tot, cf.B, cf.B0, floor_hits, solid_mask,
                    lat, lat_m, c_ext, it1, it2,
                    gamma, inv_R, rho_floor, p_floor, inv_mu0, boris_inv_cA2,
                    F_vec, use_force, vc, has_mhd, split_b0,
                )
            end
        else
            _reflux_apply_coarse_kernel!(be)(
                c_f, c_g, df_f_face, df_g_face,
                cf.rho, cf.u, cf.p, cf.T, cf.E_tot, cf.B, cf.B0, floor_hits, solid_mask,
                lat, lat_m, d, c_ext_d, starts, h_c,
                gamma, inv_R, rho_floor, p_floor, inv_mu0, boris_inv_cA2,
                F_vec, use_force, vc, has_mhd, split_b0;
                ndrange = (nt1, nt2),
            )
        end
    end
    is_cpu_fast || synchronize(be)
    return nothing
end

"""
    num_levels(sim) -> Int

Return the total number of grid levels in `sim` (`1` for a uniform grid, `L >= 2` for a
nested multi-level simulation).
"""
function num_levels(sim)
    sim.fine === nothing && return 1
    sim.fine isa NestedInactiveLevel && return 1 + sim.fine.n_sub_levels
    return 1 + num_levels(sim.fine.sim)
end

"""
    level_sim(sim, level::Int)

Return the `Simulation` at 0-based refinement level `level` (`0` is the root coarse level,
`num_levels(sim) - 1` is the finest level).
"""
function level_sim(sim, level::Int)
    level >= 0 || throw(ArgumentError("Refinement level must be >= 0, got $level"))
    level == 0 && return sim
    sim.fine === nothing && throw(ArgumentError("Requested level $level exceeds num_levels(sim) - 1"))
    sim.fine isa NestedInactiveLevel && throw(ArgumentError("Current MPI rank does not own refinement level $level"))
    return level_sim(sim.fine.sim, level - 1)
end

"""
    finest_level(sim)

Return the finest-level `Simulation` owned by this rank in `sim` (returns `sim` itself for a
uniform grid or an inactive outer MPI rank).
"""
function finest_level(sim)
    return (sim.fine === nothing || sim.fine isa NestedInactiveLevel) ? sim : finest_level(sim.fine.sim)
end

"""
    is_level_active(sim, level::Int) -> Bool

Return `true` if the current rank owns 0-based refinement level `level` (always `true` for
`level == 0`, and `false` on outer MPI ranks holding a `NestedInactiveLevel` placeholder for
partial-overlap nested patches). Throws `ArgumentError` if `level < 0` or `level >= num_levels(sim)`.
"""
function is_level_active(sim, level::Int)
    level >= 0 || throw(ArgumentError("Refinement level must be >= 0, got $level"))
    level < num_levels(sim) || throw(ArgumentError("Requested level $level exceeds num_levels(sim) - 1"))
    level == 0 && return true
    sim.fine isa NestedInactiveLevel && return false
    return is_level_active(sim.fine.sim, level - 1)
end

end # module NestedRefinement
