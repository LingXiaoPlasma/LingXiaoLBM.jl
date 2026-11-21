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
