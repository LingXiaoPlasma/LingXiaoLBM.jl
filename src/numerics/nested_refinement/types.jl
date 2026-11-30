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
    NestedRefinementConfig(levels...; reflux=true)

Ordered hierarchy of `2:1` [`NestedBox`](@ref) refinement levels for static telescopic and
multi-patch LBM refinement via `Simulation(; ..., refinement = NestedRefinementConfig(...))`.

Each level entry is either a single `NestedBox{D}` or (at the finest level) a `Tuple` of
disjoint sibling `NestedBox{D}` patches separated by at least 2 coarse cells along at least
one axis (e.g., `NestedRefinementConfig((box_a, box_b))` or
`NestedRefinementConfig(outer_box, (inner_a, inner_b))`).

When `reflux = true` (default) and `compressible_scheme = :vectorial`, enables conservative
Berger–Colella coarse–fine flux refluxing across all `2:1` interfaces for mass, momentum,
total energy, and magnetic flux conservation.
"""
struct NestedRefinementConfig{D}
    levels::Vector{Vector{NestedBox{D}}}
    reflux::Bool
    repartition::Bool
    function NestedRefinementConfig{D}(
            levels::Vector{Vector{NestedBox{D}}}, reflux::Bool = true, repartition::Bool = false
        ) where {D}
        isempty(levels) && throw(ArgumentError("NestedRefinementConfig requires at least one NestedBox"))
        for (k, lv) in enumerate(levels)
            isempty(lv) && throw(ArgumentError("Refinement level $k must contain at least one NestedBox"))
            if length(lv) > 1 && k < length(levels)
                throw(
                    ArgumentError(
                        "Multi-patch sibling tuples are supported at the finest refinement level only " *
                            "(level $k has $(length(lv)) patches with child levels beneath it).",
                    ),
                )
            end
        end
        return new{D}(levels, reflux, repartition)
    end
end

function _coerce_level_entry(::Type{Val{D}}, b::NestedBox{D}) where {D}
    return NestedBox{D}[b]
end

function _coerce_level_entry(::Type{Val{D}}, tup::Tuple{NestedBox{D}, Vararg{NestedBox{D}}}) where {D}
    return NestedBox{D}[b for b in tup]
end

function _coerce_level_entry(::Type{Val{D}}, ::Tuple{}) where {D}
    throw(ArgumentError("Sibling patch tuple must contain at least one NestedBox{$D}"))
end

function _coerce_level_entry(::Type{Val{D}}, x) where {D}
    throw(ArgumentError("Expected NestedBox{$D} or Tuple of NestedBox{$D}, got $(typeof(x))"))
end

function NestedRefinementConfig(
        boxes::AbstractVector{<:NestedBox{D}}; reflux::Bool = true, repartition::Bool = false
    ) where {D}
    isempty(boxes) && throw(ArgumentError("NestedRefinementConfig requires at least one NestedBox"))
    return NestedRefinementConfig{D}([NestedBox{D}[b] for b in boxes], reflux, repartition)
end

function NestedRefinementConfig(
        box1::NestedBox{D}, rest...; reflux::Bool = true, repartition::Bool = false
    ) where {D}
    lvls = Vector{NestedBox{D}}[NestedBox{D}[box1]]
    for entry in rest
        push!(lvls, _coerce_level_entry(Val{D}, entry))
    end
    return NestedRefinementConfig{D}(lvls, reflux, repartition)
end

function NestedRefinementConfig(
        tup1::Tuple{NestedBox{D}, Vararg{NestedBox{D}}}, rest...;
        reflux::Bool = true, repartition::Bool = false,
    ) where {D}
    lvls = Vector{NestedBox{D}}[NestedBox{D}[b for b in tup1]]
    for entry in rest
        push!(lvls, _coerce_level_entry(Val{D}, entry))
    end
    return NestedRefinementConfig{D}(lvls, reflux, repartition)
end

function NestedRefinementConfig(::Tuple{}; reflux::Bool = true, repartition::Bool = false)
    throw(ArgumentError("NestedRefinementConfig requires at least one NestedBox"))
end

function validate_sibling_ranges(
        ranges_list::Vector{NTuple{D, UnitRange{Int}}}; min_gap::Int = 2
    ) where {D}
    n = length(ranges_list)
    for i in 1:(n - 1), j in (i + 1):n
        ri = ranges_list[i]
        rj = ranges_list[j]
        separated = false
        for d in 1:D
            if first(rj[d]) - last(ri[d]) - 1 >= min_gap || first(ri[d]) - last(rj[d]) - 1 >= min_gap
                separated = true
                break
            end
        end
        separated || throw(
            ArgumentError(
                "Sibling NestedBox patches $i ($ri) and $j ($rj) must be disjoint with at least " *
                    "$min_gap coarse cells separation along at least one axis.",
            ),
        )
    end
    return nothing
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
struct NestedLevel{D, SimT, FT <: AbstractFloat, RefluxT, RepT}
    sim::SimT
    parent_ranges::NTuple{D, UnitRange{Int}}
    tau_ratio::FT
    inv_tau_ratio::FT
    cf_mask::NTuple{6, Bool}
    reflux::RefluxT
    repartition::RepT
end

function NestedLevel{D, SimT, FT}(
        sim::SimT, parent_ranges::NTuple{D, UnitRange{Int}}, tau_ratio::FT, inv_tau_ratio::FT,
        cf_mask::NTuple{6, Bool} = ntuple(_ -> true, 6),
        reflux = nothing,
        repartition = nothing,
    ) where {D, SimT, FT <: AbstractFloat}
    return NestedLevel{D, SimT, FT, typeof(reflux), typeof(repartition)}(
        sim, parent_ranges, tau_ratio, inv_tau_ratio, cf_mask, reflux, repartition,
    )
end

"""
    NestedInactiveLevel{D}

Lightweight marker stored in `sim.fine` on outer MPI ranks that do not intersect a nested
patch, keeping parent-level halo collectives in lockstep with active inner ranks while
allocating zero fine-level memory.
"""
struct NestedInactiveLevel{D}
    n_sub_levels::Int
    n_finest_patches::Int
end
NestedInactiveLevel{D}(n_sub_levels::Int) where {D} = NestedInactiveLevel{D}(n_sub_levels, 1)

"""
    NestedPatchGroup{D, PatchesT <: Tuple}

Runtime container stored in `sim.fine` when a refinement level holds `M >= 2` disjoint
sibling `2:1` patches (`NestedLevel` or `NestedInactiveLevel` per patch). Storing sibling
patches as a concrete `Tuple` preserves type stability and `0 B` CPU steady-state
allocations during Berger–Oliger sub-cycling.
"""
struct NestedPatchGroup{D, PatchesT <: Tuple}
    patches::PatchesT
end

@inline _foreach_patch(f, ::Tuple{}) = nothing
@inline function _foreach_patch(f, t::Tuple)
    f(first(t))
    _foreach_patch(f, Base.tail(t))
    return nothing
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

function rescale_collision_2to1(c::CumulantCollision{FT}) where {FT}
    tau_f = FT(0.5) + FT(2) * (c.tau - FT(0.5))
    tau_b_f = FT(0.5) + FT(2) * (c.tau_bulk - FT(0.5))
    return CumulantCollision(; tau = tau_f, tau_bulk = tau_b_f, omega_high = c.omega_high, FT = FT)
end

function rescale_collision_2to1(c::EntropicCollision{FT}) where {FT}
    tau_f = FT(0.5) + FT(2) * (c.tau - FT(0.5))
    return EntropicCollision(;
        tau = tau_f, mode = c.mode, alpha_min = c.alpha_min, alpha_max = c.alpha_max, FT = FT,
    )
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

function rescale_forcing_2to1(f::AnalyticForcing)
    return AnalyticForcing(f.fn; scale = f.scale * typeof(f.scale)(0.5), FT = typeof(f.scale))
end

@kernel function _rescale_field_forcing_2to1_kernel!(
        F_f,
        @Const(F_c),
        pr_first::NTuple{D, Int},
        h_c::Int,
        h_f::Int,
        ::Val{C},
    ) where {D, C}
    I_int = @index(Global, Cartesian)
    I_f = CartesianIndex(ntuple(@inline(d -> @inbounds(I_int[d]) + h_f), Val(D)))
    I_c = CartesianIndex(ntuple(@inline(d -> h_c + @inbounds(pr_first[d]) + (@inbounds(I_int[d]) - 1) ÷ 2), Val(D)))
    @inbounds for a in 1:C
        F_f[I_f, a] = F_c[I_c, a]
    end
end

function rescale_forcing_2to1(
        f::FieldForcing{D, C, FT},
        parent_ranges::NTuple{D, UnitRange{Int}},
        h_c::Int,
        h_f::Int,
        N_fine::NTuple{D, Int},
    ) where {D, C, FT}
    N_tot_f = ntuple(d -> N_fine[d] + 2 * h_f, Val(D))
    if f.F isa Array
        F_c = f.F
        F_f = zeros(FT, N_tot_f..., C)
        @inbounds for I_f in CartesianIndices(ntuple(d -> (h_f + 1):(h_f + N_fine[d]), Val(D)))
            c_tup = ntuple(Val(D)) do d
                h_c + first(parent_ranges[d]) + (I_f[d] - h_f - 1) ÷ 2
            end
            for a in 1:C
                F_f[I_f, a] = F_c[c_tup..., a]
            end
        end
        return FieldForcing(F_f; scale = f.scale * FT(0.5))
    else
        F_f = similar(f.F, FT, N_tot_f..., C)
        fill!(F_f, zero(FT))
        be = get_backend(f.F)
        pr_first = ntuple(d -> first(parent_ranges[d]), Val(D))
        k = _launch_ka(_rescale_field_forcing_2to1_kernel!, be, Val(D))
        k(F_f, f.F, pr_first, h_c, h_f, Val(C); ndrange = N_fine)
        _sync_cpu_ka!(be)
        return FieldForcing(F_f; scale = f.scale * FT(0.5))
    end
end

"""
    rescale_source_2to1(source)

Rescale volumetric mass/momentum/energy source model for a `2:1` fine child level
(`Δt_fine = 0.5 * Δt_coarse` ⇒ `S_lat_fine = 0.5 * S_lat_coarse`).
"""
rescale_source_2to1(s::NoSource) = s
rescale_source_2to1(s::AnalyticSource) =
    AnalyticSource(s.fn; scale = s.scale * typeof(s.scale)(0.5), FT = typeof(s.scale))
function rescale_source_2to1(s::ExosphereMassLoading{M, Ch, FT}) where {M, Ch, FT}
    return ExosphereMassLoading(
        s.model, s.channels;
        m_ion = s.m_ion, kB = s.kB, dt_scale = s.dt_scale * FT(0.5),
        rho_scale = s.rho_scale, u_scale = s.u_scale, E_scale = s.E_scale,
        species = s.species, scale = s.scale, FT = FT,
    )
end

@inline _macro_ncomp(::MacroscopicFields{D, C}) where {D, C} = Val(C)
