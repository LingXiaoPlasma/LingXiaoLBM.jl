module Bouzidi

using Adapt: Adapt
using KernelAbstractions: KernelAbstractions, @Const, @index, @kernel, synchronize
using StaticArrays: SVector
using ..CompressibleConfig: CompressibleParams
using ..DistributedDomain: exchange_halos!, global_reduce
using ..Distributions: StateBundle
using ..Equilibrium:
    compute_energy_flux_and_tensor,
    equilibrium_energy,
    equilibrium_vectorial,
    vectorial_state_and_flux,
    vectorial_total_energy
using ..FieldSplitting: AbstractBackgroundField, evaluate_B0, has_field_splitting
using ..Grids: UniformGrid, interior_ranges
using ..Lattices: VelocitySet
using ..Obstacles:
    AbstractObstacle,
    UnionObstacle,
    obstacle_hydro_bc,
    obstacle_magnetic_bc,
    obstacle_normal,
    obstacle_temperature,
    obstacle_velocity,
    signed_distance
using ..TimerUtils: @_cpu_batch, @_fma

export BoundaryLinkList,
    SolidBoundaryMap,
    ObstacleBundle,
    build_boundary_links,
    build_obstacle_bundle,
    apply_obstacle_pop_bcs!,
    apply_obstacle_transverse_bcs!,
    apply_obstacle_energy_bcs!,
    apply_obstacle_magnetic_bcs!,
    apply_obstacle_macro_bcs!,
    apply_obstacle_vectorial_bcs!,
    compute_obstacle_force,
    compute_obstacle_torque

const MODE_BOUNCE_BACK = 0
const MODE_BOUZIDI_LINEAR = 1
const MODE_BOUZIDI_QUADRATIC = 2

const THERMAL_ADIABATIC = 0
const THERMAL_ISOTHERMAL = 1

const MAG_INSULATING = 0
const MAG_CONDUCTING = 1
const MAG_NEUMANN = 2

const HYDRO_NO_SLIP = 0
const HYDRO_RESERVOIR = 1

@inline function _mode_to_int(mode::Symbol)
    if mode === :bounce_back
        return MODE_BOUNCE_BACK
    elseif mode === :bouzidi_linear
        return MODE_BOUZIDI_LINEAR
    elseif mode === :bouzidi_quadratic
        return MODE_BOUZIDI_QUADRATIC
    else
        throw(ArgumentError("Unsupported obstacle mode :$mode; use :bouzidi_linear, :bouzidi_quadratic, or :bounce_back"))
    end
end

"""
    BoundaryLinkList{D, C, FT, IntArr, FloatVec, FloatMat}

Flat Structure-of-Arrays list of cut lattice links connecting fluid cells (`fluid_idx`)
to adjacent solid cells (`solid_idx`) along outgoing lattice vector `c_{dir_i}`, with
bisected wall intersection fraction `q ∈ (0, 1]` and pre-evaluated wall boundary data.
"""
struct BoundaryLinkList{
        D,
        C,
        FT <: AbstractFloat,
        IntArr <: AbstractVector{Int},
        FloatVec <: AbstractVector{FT},
        FloatMat <: AbstractMatrix{FT},
    }
    n_links::Int
    n_spatial::Int
    n_vel::Int
    fluid_idx::IntArr
    solid_idx::IntArr
    upstream_idx::IntArr
    upstream2_idx::IntArr
    dir_i::IntArr
    opp_i::IntArr
    is_valid_up::IntArr
    obstacle_id::IntArr
    thermal_kind::IntArr
    mag_kind::IntArr
    hydro_kind::IntArr
    q::FloatVec
    wall_T::FloatVec
    wall_rho::FloatVec
    wall_p::FloatVec
    cut_pos::FloatMat
    wall_normal::FloatMat
    wall_u::FloatMat
    wall_B::FloatMat
end

function Adapt.adapt_structure(to, b::BoundaryLinkList{D, C, FT}) where {D, C, FT}
    f_idx = Adapt.adapt(to, b.fluid_idx)
    s_idx = Adapt.adapt(to, b.solid_idx)
    u1_idx = Adapt.adapt(to, b.upstream_idx)
    u2_idx = Adapt.adapt(to, b.upstream2_idx)
    di = Adapt.adapt(to, b.dir_i)
    oi = Adapt.adapt(to, b.opp_i)
    vup = Adapt.adapt(to, b.is_valid_up)
    oid = Adapt.adapt(to, b.obstacle_id)
    tk = Adapt.adapt(to, b.thermal_kind)
    mk = Adapt.adapt(to, b.mag_kind)
    hk = Adapt.adapt(to, b.hydro_kind)
    qv = Adapt.adapt(to, b.q)
    wt = Adapt.adapt(to, b.wall_T)
    wr = Adapt.adapt(to, b.wall_rho)
    wp = Adapt.adapt(to, b.wall_p)
    cp = Adapt.adapt(to, b.cut_pos)
    wn = Adapt.adapt(to, b.wall_normal)
    wu = Adapt.adapt(to, b.wall_u)
    wb = Adapt.adapt(to, b.wall_B)
    return BoundaryLinkList{D, C, FT, typeof(f_idx), typeof(qv), typeof(wu)}(
        b.n_links,
        b.n_spatial,
        b.n_vel,
        f_idx,
        s_idx,
        u1_idx,
        u2_idx,
        di,
        oi,
        vup,
        oid,
        tk,
        mk,
        hk,
        qv,
        wt,
        wr,
        wp,
        cp,
        wn,
        wu,
        wb,
    )
end

"""
    SolidBoundaryMap{FT, IntArr, FloatVec, FloatMat}

Precomputed map from each fluid-adjacent solid cell `solid_idx` to its nearest fluid
neighbor `fluid_idx`, enabling clean wall-adjacent extrapolation of macroscopic fields for
centered finite-difference stencils (`grad_u`, `ShockSensor`, `CubicDefect`).
"""
struct SolidBoundaryMap{
        FT <: AbstractFloat,
        IntArr <: AbstractVector{Int},
        FloatVec <: AbstractVector{FT},
        FloatMat <: AbstractMatrix{FT},
    }
    n_cells::Int
    n_spatial::Int
    solid_idx::IntArr
    fluid_idx::IntArr
    thermal_kind::IntArr
    mag_kind::IntArr
    hydro_kind::IntArr
    wall_T::FloatVec
    wall_rho::FloatVec
    wall_p::FloatVec
    wall_u::FloatMat
    wall_B::FloatMat
end

function Adapt.adapt_structure(to, s::SolidBoundaryMap{FT}) where {FT}
    s_idx = Adapt.adapt(to, s.solid_idx)
    f_idx = Adapt.adapt(to, s.fluid_idx)
    tk = Adapt.adapt(to, s.thermal_kind)
    mk = Adapt.adapt(to, s.mag_kind)
    hk = Adapt.adapt(to, s.hydro_kind)
    wt = Adapt.adapt(to, s.wall_T)
    wr = Adapt.adapt(to, s.wall_rho)
    wp = Adapt.adapt(to, s.wall_p)
    wu = Adapt.adapt(to, s.wall_u)
    wb = Adapt.adapt(to, s.wall_B)
    return SolidBoundaryMap{FT, typeof(s_idx), typeof(wt), typeof(wu)}(
        s.n_cells, s.n_spatial, s_idx, f_idx, tk, mk, hk, wt, wr, wp, wu, wb,
    )
end

"""
    ObstacleBundle{D, C, FT, ObsTup, MaskArr, Lf, Lt, Lm, SMap}

Precomputed obstacle geometry, binary solid mask, cut-link lists for active lattices,
and solid-boundary macroscopic extrapolation map owned by `Simulation`.
"""
struct ObstacleBundle{
        D,
        C,
        FT <: AbstractFloat,
        ObsTup <: Tuple,
        MaskArr <: AbstractArray{Bool, D},
        Lf,
        Lt,
        Lm,
        SMap,
    }
    obstacles::ObsTup
    solid_mask::MaskArr
    links_f::Lf
    links_t::Lt
    links_m::Lm
    solid_bmap::SMap
    mode::Symbol
end

function Adapt.adapt_structure(to, obs::ObstacleBundle{D, C, FT}) where {D, C, FT}
    sm = Adapt.adapt(to, obs.solid_mask)
    lf = Adapt.adapt(to, obs.links_f)
    lt = obs.links_t === nothing ? nothing : Adapt.adapt(to, obs.links_t)
    lm = obs.links_m === nothing ? nothing : Adapt.adapt(to, obs.links_m)
    sb = Adapt.adapt(to, obs.solid_bmap)
    return ObstacleBundle{
        D, C, FT, typeof(obs.obstacles), typeof(sm), typeof(lf), typeof(lt), typeof(lm), typeof(sb),
    }(
        obs.obstacles, sm, lf, lt, lm, sb, obs.mode,
    )
end

function _flatten_obstacles!(flat::Vector{AbstractObstacle}, ob)
    if ob isa UnionObstacle
        for sub in ob.obstacles
            _flatten_obstacles!(flat, sub)
        end
    elseif ob isa AbstractObstacle
        push!(flat, ob)
    else
        throw(ArgumentError("Invalid obstacle element of type $(typeof(ob))"))
    end
    return flat
end

@inline function _normalize_obstacles(obstacles)
    if obstacles === nothing
        return ()
    elseif obstacles isa UnionObstacle
        flat = AbstractObstacle[]
        _flatten_obstacles!(flat, obstacles)
        return Tuple(flat)
    elseif obstacles isa AbstractObstacle
        return (obstacles,)
    else
        flat = AbstractObstacle[]
        for ob in obstacles
            _flatten_obstacles!(flat, ob)
        end
        return Tuple(flat)
    end
end

function _bisect_cut_fraction(
        obs::AbstractObstacle{D, FT}, xf::SVector{D, FT}, xs::SVector{D, FT}
    ) where {D, FT <: AbstractFloat}
    a = zero(FT)
    b = one(FT)
    fa = signed_distance(obs, xf)
    fb = signed_distance(obs, xs)
    fa > zero(FT) || return FT(0.5)
    fb <= zero(FT) || return one(FT)
    dx_vec = xs - xf
    n_iter = FT === Float64 ? 54 : 30
    @inbounds for _ in 1:n_iter
        mid = FT(0.5) * (a + b)
        fm = signed_distance(obs, xf + mid * dx_vec)
        if fm > zero(FT)
            a = mid
        else
            b = mid
        end
    end
    return clamp(FT(0.5) * (a + b), FT(1.0e-9), one(FT))
end

@inline function _cell_phys_coord(
        grid::UniformGrid{D, FT},
        I::CartesianIndex{D},
        global_origin::NTuple{D, FT} = grid.origin,
        index_offset::NTuple{D, Int} = ntuple(_ -> 0, Val(D)),
    ) where {D, FT}
    h = grid.halo
    return SVector{D, FT}(
        ntuple(
            d -> global_origin[d] + (FT(index_offset[d] + I[d] - h) - FT(0.5)) * grid.dx,
            Val(D),
        ),
    )
end

@inline function _wrap_or_check_coord(
        coord::Int, N_d::Int, h::Int, is_periodic::Bool, rf_lo::Bool = false, rf_hi::Bool = false
    )
    if coord >= h + 1 && coord <= h + N_d
        return (true, coord)
    elseif rf_lo && coord >= 1 && coord <= h
        return (true, coord)
    elseif rf_hi && coord >= h + N_d + 1 && coord <= 2 * h + N_d
        return (true, coord)
    elseif is_periodic && !rf_lo && !rf_hi
        return (true, h + mod1(coord - h, N_d))
    else
        return (false, 0)
    end
end

@inline function _shifted_fluid_ci(
        I::CartesianIndex{D},
        step_vec::SVector{D, Int},
        mult::Int,
        grid::UniformGrid{D},
        periodic_axes::NTuple{D, Bool},
        rank_faces::NTuple{6, Bool} = ntuple(_ -> false, Val(6)),
    ) where {D}
    h = grid.halo
    ok_all = true
    coords = ntuple(Val(D)) do d
        ok, c = _wrap_or_check_coord(
            I[d] + mult * step_vec[d],
            grid.N[d],
            h,
            periodic_axes[d],
            rank_faces[2 * d - 1],
            rank_faces[2 * d],
        )
        ok_all = ok_all & ok
        c
    end
    return (ok_all, CartesianIndex{D}(coords))
end

@inline function _shifted_solid_ci(
        I::CartesianIndex{D},
        c_vec::SVector{D, Int},
        grid::UniformGrid{D},
        periodic_axes::NTuple{D, Bool},
    ) where {D}
    h = grid.halo
    ok_all = true
    coords = ntuple(Val(D)) do d
        raw = I[d] + c_vec[d]
        if periodic_axes[d]
            if raw < 1 || raw > grid.N_tot[d]
                ok_all = false
                1
            else
                raw
            end
        elseif raw < 1 || raw > grid.N_tot[d]
            ok_all = false
            1
        else
            raw
        end
    end
    return (ok_all, CartesianIndex{D}(coords))
end

@inline function _closest_obs_member(obs_tup::Tuple, x::SVector{D, FT}) where {D, FT}
    best_id = 1
    best_d = FT(Inf)
    for id in eachindex(obs_tup)
        d = signed_distance(obs_tup[id], x)
        if d < best_d
            best_d = d
            best_id = id
        end
    end
    return best_id, best_d
end

@inline function _eval_link_wall_B(
        obs::AbstractObstacle{D, FT},
        x_w::SVector{D, FT},
        field_splitting::AbstractBackgroundField,
        vc::Val{C},
    ) where {D, C, FT}
    mag_sym, bw = obstacle_magnetic_bc(obs, x_w, vc)
    if mag_sym === :insulating
        return MAG_INSULATING, bw
    elseif mag_sym === :prescribed_B
        b_evol = has_field_splitting(field_splitting) ? (bw - evaluate_B0(field_splitting, x_w, vc)) : bw
        return MAG_INSULATING, b_evol
    elseif mag_sym === :conducting
        return MAG_CONDUCTING, bw
    else
        return MAG_NEUMANN, bw
    end
end

function _alloc_device_vec(backend, v::Vector{T}) where {T}
    if backend isa KernelAbstractions.CPU
        return v
    end
    d = KernelAbstractions.zeros(backend, T, length(v))
    copyto!(d, v)
    return d
end

function _alloc_device_mat(backend, m::Matrix{T}) where {T}
    if backend isa KernelAbstractions.CPU
        return m
    end
    d = KernelAbstractions.zeros(backend, T, size(m)...)
    copyto!(d, m)
    return d
end

function _alloc_device_arr(backend, a::Array{T, N}) where {T, N}
    if backend isa KernelAbstractions.CPU
        return a
    end
    d = KernelAbstractions.zeros(backend, T, size(a)...)
    copyto!(d, a)
    return d
end

"""
    build_boundary_links(obs_tup, solid_mask_host, grid, lat, ::Val{C}, field_splitting, backend;
                         periodic_axes=ntuple(_ -> false, D)) -> BoundaryLinkList

Scan interior fluid cells for lattice links entering `solid_mask_host`, bisect `signed_distance`
to machine precision along each cut link, and stage flat SoA arrays onto `backend`.
"""
function build_boundary_links(
        obs_tup::Tuple,
        solid_mask_host::Array{Bool, D},
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        vc::Val{C},
        field_splitting::AbstractBackgroundField,
        backend;
        periodic_axes::NTuple{D, Bool} = ntuple(_ -> false, Val(D)),
        rank_faces::NTuple{6, Bool} = ntuple(_ -> false, Val(6)),
        global_origin::NTuple{D, FT} = grid.origin,
        index_offset::NTuple{D, Int} = ntuple(_ -> 0, Val(D)),
        R_gas::FT = lat.cs2,
    ) where {D, Q, C, FT}
    lin_idx = LinearIndices(grid.N_tot)
    n_spatial = length(lin_idx)

    fluid_idx = Int[]
    solid_idx = Int[]
    upstream_idx = Int[]
    upstream2_idx = Int[]
    dir_i = Int[]
    opp_i = Int[]
    is_valid_up = Int[]
    obstacle_id = Int[]
    thermal_kind = Int[]
    mag_kind = Int[]
    hydro_kind = Int[]
    q_vec = FT[]
    wall_T_vec = FT[]
    wall_rho_vec = FT[]
    wall_p_vec = FT[]
    cut_pos_rows = SVector{D, FT}[]
    normal_rows = SVector{D, FT}[]
    wall_u_rows = SVector{C, FT}[]
    wall_B_rows = SVector{C, FT}[]

    for I_f in CartesianIndices(interior_ranges(grid))
        @inbounds solid_mask_host[I_f] && continue
        xf = _cell_phys_coord(grid, I_f, global_origin, index_offset)
        sf = lin_idx[I_f]

        for i in 1:Q
            c_vec = SVector{D, Int}(ntuple(d -> @inbounds(lat.c[d, i]), Val(D)))
            all(==(0), c_vec) && continue
            ok_s, I_s = _shifted_solid_ci(I_f, c_vec, grid, periodic_axes)
            ok_s || continue
            @inbounds solid_mask_host[I_s] || continue

            xs = _cell_phys_coord(grid, I_s, global_origin, index_offset)
            ss = lin_idx[I_s]

            obs_id, _ = _closest_obs_member(obs_tup, xs)
            obs = obs_tup[obs_id]
            # Refine member if xf's nearest point belongs to another obstacle inside overlapping union
            if length(obs_tup) > 1
                id_mid, _ = _closest_obs_member(obs_tup, FT(0.5) * (xf + xs))
                if signed_distance(obs_tup[id_mid], xs) <= zero(FT)
                    obs_id = id_mid
                    obs = obs_tup[obs_id]
                end
            end

            q_val = _bisect_cut_fraction(obs, xf, xs)
            xw = xf + q_val * (xs - xf)
            if length(obs_tup) > 1
                obs_id, _ = _closest_obs_member(obs_tup, xw)
                obs = obs_tup[obs_id]
            end

            n_vec = obstacle_normal(obs, xw)
            u_w = obstacle_velocity(obs, xw, vc)
            th_sym, T_w = obstacle_temperature(obs, xw)
            th_code = th_sym === :isothermal ? THERMAL_ISOTHERMAL : THERMAL_ADIABATIC
            mg_code, B_w = _eval_link_wall_B(obs, xw, field_splitting, vc)
            h_sym, rho_w_val, p_w_raw = obstacle_hydro_bc(obs, xw)
            h_code = h_sym === :magnetosphere_inner ? HYDRO_RESERVOIR : HYDRO_NO_SLIP
            T_ref = T_w > zero(FT) ? T_w : one(FT)
            p_w_val = p_w_raw > zero(FT) ? p_w_raw : (rho_w_val * R_gas * T_ref)

            ok1, I_up1 = _shifted_fluid_ci(I_f, -c_vec, 1, grid, periodic_axes, rank_faces)
            valid1 = ok1 && @inbounds(!solid_mask_host[I_up1])
            ok2, I_up2 = valid1 ? _shifted_fluid_ci(I_f, -c_vec, 2, grid, periodic_axes, rank_faces) : (false, I_f)
            valid2 = valid1 && ok2 && @inbounds(!solid_mask_host[I_up2])

            up_code = valid2 ? 2 : (valid1 ? 1 : 0)
            s_up1 = valid1 ? lin_idx[I_up1] : sf
            s_up2 = valid2 ? lin_idx[I_up2] : s_up1

            push!(fluid_idx, sf)
            push!(solid_idx, ss)
            push!(upstream_idx, s_up1)
            push!(upstream2_idx, s_up2)
            push!(dir_i, i)
            push!(opp_i, @inbounds(lat.opp[i]))
            push!(is_valid_up, up_code)
            push!(obstacle_id, obs_id)
            push!(thermal_kind, th_code)
            push!(mag_kind, mg_code)
            push!(hydro_kind, h_code)
            push!(q_vec, q_val)
            push!(wall_T_vec, T_w)
            push!(wall_rho_vec, rho_w_val)
            push!(wall_p_vec, p_w_val)
            push!(cut_pos_rows, xw)
            push!(normal_rows, n_vec)
            push!(wall_u_rows, u_w)
            push!(wall_B_rows, B_w)
        end
    end

    n_links = length(fluid_idx)
    cut_pos_mat = Matrix{FT}(undef, n_links, D)
    normal_mat = Matrix{FT}(undef, n_links, D)
    wall_u_mat = Matrix{FT}(undef, n_links, C)
    wall_B_mat = Matrix{FT}(undef, n_links, C)
    @inbounds for l in 1:n_links
        for d in 1:D
            cut_pos_mat[l, d] = cut_pos_rows[l][d]
            normal_mat[l, d] = normal_rows[l][d]
        end
        for c in 1:C
            wall_u_mat[l, c] = wall_u_rows[l][c]
            wall_B_mat[l, c] = wall_B_rows[l][c]
        end
    end

    f_dev = _alloc_device_vec(backend, fluid_idx)
    s_dev = _alloc_device_vec(backend, solid_idx)
    u1_dev = _alloc_device_vec(backend, upstream_idx)
    u2_dev = _alloc_device_vec(backend, upstream2_idx)
    di_dev = _alloc_device_vec(backend, dir_i)
    oi_dev = _alloc_device_vec(backend, opp_i)
    vu_dev = _alloc_device_vec(backend, is_valid_up)
    oid_dev = _alloc_device_vec(backend, obstacle_id)
    tk_dev = _alloc_device_vec(backend, thermal_kind)
    mk_dev = _alloc_device_vec(backend, mag_kind)
    hk_dev = _alloc_device_vec(backend, hydro_kind)
    q_dev = _alloc_device_vec(backend, q_vec)
    wt_dev = _alloc_device_vec(backend, wall_T_vec)
    wr_dev = _alloc_device_vec(backend, wall_rho_vec)
    wp_dev = _alloc_device_vec(backend, wall_p_vec)
    cp_dev = _alloc_device_mat(backend, cut_pos_mat)
    wn_dev = _alloc_device_mat(backend, normal_mat)
    wu_dev = _alloc_device_mat(backend, wall_u_mat)
    wb_dev = _alloc_device_mat(backend, wall_B_mat)

    return BoundaryLinkList{D, C, FT, typeof(f_dev), typeof(q_dev), typeof(wu_dev)}(
        n_links, n_spatial, Q,
        f_dev, s_dev, u1_dev, u2_dev,
        di_dev, oi_dev, vu_dev, oid_dev, tk_dev, mk_dev, hk_dev,
        q_dev, wt_dev, wr_dev, wp_dev, cp_dev, wn_dev, wu_dev, wb_dev,
    )
end

function _build_solid_boundary_map(
        obs_tup::Tuple,
        solid_mask_host::Array{Bool, D},
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        vc::Val{C},
        field_splitting::AbstractBackgroundField,
        backend;
        periodic_axes::NTuple{D, Bool} = ntuple(_ -> false, Val(D)),
        rank_faces::NTuple{6, Bool} = ntuple(_ -> false, Val(6)),
        global_N::NTuple{D, Int} = grid.N,
        global_origin::NTuple{D, FT} = grid.origin,
        index_offset::NTuple{D, Int} = ntuple(_ -> 0, Val(D)),
        R_gas::FT = lat.cs2,
    ) where {D, Q, C, FT}
    lin_idx = LinearIndices(grid.N_tot)
    n_spatial = length(lin_idx)

    # Track unique solid cells adjacent to at least one interior fluid cell via shortest lattice link
    best_fluid_for_solid = Dict{Int, Tuple{CartesianIndex{D}, CartesianIndex{D}, Int, Tuple{Int, Int, Int}}}()
    if !any(rank_faces)
        for I_f in CartesianIndices(interior_ranges(grid))
            @inbounds solid_mask_host[I_f] && continue
            flin = lin_idx[I_f]
            for i in 1:Q
                c_vec = SVector{D, Int}(ntuple(d -> @inbounds(lat.c[d, i]), Val(D)))
                c_sq = sum(abs2, c_vec)
                c_sq == 0 && continue
                ok_s, I_s = _shifted_solid_ci(I_f, c_vec, grid, periodic_axes)
                ok_s || continue
                @inbounds solid_mask_host[I_s] || continue
                ss = lin_idx[I_s]
                score = (c_sq, flin, i)
                if !haskey(best_fluid_for_solid, ss) || score < best_fluid_for_solid[ss][4]
                    best_fluid_for_solid[ss] = (I_s, I_f, i, score)
                end
            end
        end
    else
        h = grid.halo
        g_lin_idx = LinearIndices(global_N)
        s_ranges = ntuple(Val(D)) do d
            rf_lo = rank_faces[2 * d - 1]
            rf_hi = rank_faces[2 * d]
            self_per = periodic_axes[d] && !rf_lo && !rf_hi
            lo = (rf_lo || self_per) ? h : (h + 1)
            hi = (rf_hi || self_per) ? (h + grid.N[d] + 1) : (h + grid.N[d])
            lo:hi
        end
        f_cand_ranges = ntuple(Val(D)) do d
            rf_lo = rank_faces[2 * d - 1]
            rf_hi = rank_faces[2 * d]
            lo = rf_lo ? max(1, h - 1) : (h + 1)
            hi = rf_hi ? min(grid.N_tot[d], h + grid.N[d] + 2) : (h + grid.N[d])
            lo:hi
        end
        for I_f in CartesianIndices(f_cand_ranges)
            @inbounds solid_mask_host[I_f] && continue
            valid_f = true
            kg = ntuple(Val(D)) do d
                raw = index_offset[d] + I_f[d] - h
                if !periodic_axes[d] && (raw < 1 || raw > global_N[d])
                    valid_f = false
                    1
                elseif periodic_axes[d]
                    mod1(raw, global_N[d])
                else
                    raw
                end
            end
            valid_f || continue
            flin = g_lin_idx[CartesianIndex{D}(kg)]
            for i in 1:Q
                c_vec = SVector{D, Int}(ntuple(d -> @inbounds(lat.c[d, i]), Val(D)))
                c_sq = sum(abs2, c_vec)
                c_sq == 0 && continue
                I_s = I_f + CartesianIndex{D}(Tuple(c_vec))
                in_s = true
                @inbounds for d in 1:D
                    if I_s[d] < first(s_ranges[d]) || I_s[d] > last(s_ranges[d])
                        in_s = false
                        break
                    end
                end
                in_s || continue
                @inbounds solid_mask_host[I_s] || continue
                ss = lin_idx[I_s]
                score = (c_sq, flin, i)
                if !haskey(best_fluid_for_solid, ss) || score < best_fluid_for_solid[ss][4]
                    best_fluid_for_solid[ss] = (I_s, I_f, i, score)
                end
            end
        end
    end

    solid_cells = sort!(collect(keys(best_fluid_for_solid)))
    n_cells = length(solid_cells)
    solid_idx = Vector{Int}(undef, n_cells)
    fluid_idx = Vector{Int}(undef, n_cells)
    thermal_kind = Vector{Int}(undef, n_cells)
    mag_kind = Vector{Int}(undef, n_cells)
    hydro_kind = Vector{Int}(undef, n_cells)
    wall_T = Vector{FT}(undef, n_cells)
    wall_rho = Vector{FT}(undef, n_cells)
    wall_p = Vector{FT}(undef, n_cells)
    wall_u = Matrix{FT}(undef, n_cells, C)
    wall_B = Matrix{FT}(undef, n_cells, C)

    for (idx, ss) in enumerate(solid_cells)
        I_s, I_f, _i, _dm = best_fluid_for_solid[ss]
        xf = _cell_phys_coord(grid, I_f, global_origin, index_offset)
        xs = _cell_phys_coord(grid, I_s, global_origin, index_offset)
        obs_id, _ = _closest_obs_member(obs_tup, xs)
        obs = obs_tup[obs_id]
        q_val = _bisect_cut_fraction(obs, xf, xs)
        xw = xf + q_val * (xs - xf)
        if length(obs_tup) > 1
            obs_id, _ = _closest_obs_member(obs_tup, xw)
            obs = obs_tup[obs_id]
        end

        u_w = obstacle_velocity(obs, xw, vc)
        th_sym, T_w = obstacle_temperature(obs, xw)
        mg_code, B_w = _eval_link_wall_B(obs, xw, field_splitting, vc)
        h_sym, rho_w_val, p_w_raw = obstacle_hydro_bc(obs, xw)
        h_code = h_sym === :magnetosphere_inner ? HYDRO_RESERVOIR : HYDRO_NO_SLIP
        T_ref = T_w > zero(FT) ? T_w : one(FT)
        p_w_val = p_w_raw > zero(FT) ? p_w_raw : (rho_w_val * R_gas * T_ref)

        solid_idx[idx] = ss
        fluid_idx[idx] = lin_idx[I_f]
        thermal_kind[idx] = th_sym === :isothermal ? THERMAL_ISOTHERMAL : THERMAL_ADIABATIC
        mag_kind[idx] = mg_code
        hydro_kind[idx] = h_code
        wall_T[idx] = h_code == HYDRO_RESERVOIR ? (p_w_val / (rho_w_val * R_gas)) : T_w
        wall_rho[idx] = rho_w_val
        wall_p[idx] = p_w_val
        @inbounds for c in 1:C
            wall_u[idx, c] = u_w[c]
            wall_B[idx, c] = B_w[c]
        end
    end

    s_dev = _alloc_device_vec(backend, solid_idx)
    f_dev = _alloc_device_vec(backend, fluid_idx)
    tk_dev = _alloc_device_vec(backend, thermal_kind)
    mk_dev = _alloc_device_vec(backend, mag_kind)
    hk_dev = _alloc_device_vec(backend, hydro_kind)
    wt_dev = _alloc_device_vec(backend, wall_T)
    wr_dev = _alloc_device_vec(backend, wall_rho)
    wp_dev = _alloc_device_vec(backend, wall_p)
    wu_dev = _alloc_device_mat(backend, wall_u)
    wb_dev = _alloc_device_mat(backend, wall_B)

    return SolidBoundaryMap{FT, typeof(s_dev), typeof(wt_dev), typeof(wu_dev)}(
        n_cells, n_spatial, s_dev, f_dev, tk_dev, mk_dev, hk_dev, wt_dev, wr_dev, wp_dev, wu_dev, wb_dev,
    )
end

"""
    build_obstacle_bundle(obstacles, grid, lat, lat_t, lat_m, vc, mhd, field_splitting,
                          periodic_axes, backend; mode=:bouzidi_linear, ...) -> Union{Nothing, ObstacleBundle}

Construct the complete `ObstacleBundle` for `Simulation` (`nothing` when `obstacles` is empty).
"""
function build_obstacle_bundle(
        obstacles,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        vc::Val{C},
        mhd::Bool,
        field_splitting::AbstractBackgroundField,
        periodic_axes::NTuple{D, Bool},
        backend;
        mode::Symbol = :bouzidi_linear,
        rank_faces::NTuple{6, Bool} = ntuple(_ -> false, Val(6)),
        global_N::NTuple{D, Int} = grid.N,
        global_origin::NTuple{D, FT} = grid.origin,
        index_offset::NTuple{D, Int} = ntuple(_ -> 0, Val(D)),
        mask_sync_fn = nothing,
        R_gas::FT = lat.cs2,
    ) where {D, Q, Qt, Qm, C, FT}
    obs_tup = _normalize_obstacles(obstacles)
    isempty(obs_tup) && return nothing
    _mode_to_int(mode)

    solid_mask_host = zeros(Bool, grid.N_tot...)
    for I in CartesianIndices(grid.N_tot)
        x = _cell_phys_coord(grid, I, global_origin, index_offset)
        _, d_min = _closest_obs_member(obs_tup, x)
        @inbounds solid_mask_host[I] = d_min <= zero(FT)
    end

    # Synchronize ghost layers along periodic axes (or across MPI ranks)
    if mask_sync_fn !== nothing
        mask_sync_fn(solid_mask_host)
    else
        h = grid.halo
        for d in 1:D
            if periodic_axes[d] && !rank_faces[2 * d - 1] && !rank_faces[2 * d]
                N_d = grid.N[d]
                pre_colons = ntuple(_ -> Colon(), d - 1)
                post_colons = ntuple(_ -> Colon(), D - d)
                for k in 1:h
                    @views solid_mask_host[pre_colons..., h + 1 - k, post_colons...] .=
                        solid_mask_host[pre_colons..., h + N_d + 1 - k, post_colons...]
                    @views solid_mask_host[pre_colons..., h + N_d + k, post_colons...] .=
                        solid_mask_host[pre_colons..., h + k, post_colons...]
                end
            end
        end
    end

    links_f = build_boundary_links(
        obs_tup, solid_mask_host, grid, lat, vc, field_splitting, backend;
        periodic_axes = periodic_axes,
        rank_faces = rank_faces,
        global_origin = global_origin,
        index_offset = index_offset,
        R_gas = R_gas,
    )
    links_t = if C > D
        build_boundary_links(
            obs_tup, solid_mask_host, grid, lat_t, vc, field_splitting, backend;
            periodic_axes = periodic_axes,
            rank_faces = rank_faces,
            global_origin = global_origin,
            index_offset = index_offset,
            R_gas = R_gas,
        )
    else
        nothing
    end
    links_m = if mhd
        build_boundary_links(
            obs_tup, solid_mask_host, grid, lat_m, vc, field_splitting, backend;
            periodic_axes = periodic_axes,
            rank_faces = rank_faces,
            global_origin = global_origin,
            index_offset = index_offset,
            R_gas = R_gas,
        )
    else
        nothing
    end
    solid_bmap = _build_solid_boundary_map(
        obs_tup, solid_mask_host, grid, lat, vc, field_splitting, backend;
        periodic_axes = periodic_axes,
        rank_faces = rank_faces,
        global_N = global_N,
        global_origin = global_origin,
        index_offset = index_offset,
        R_gas = R_gas,
    )
    solid_mask = _alloc_device_arr(backend, solid_mask_host)

    return ObstacleBundle{
        D,
        C,
        FT,
        typeof(obs_tup),
        typeof(solid_mask),
        typeof(links_f),
        typeof(links_t),
        typeof(links_m),
        typeof(solid_bmap),
    }(
        obs_tup, solid_mask, links_f, links_t, links_m, solid_bmap, mode,
    )
end

# ------------------------------------------------------------------------------
# Curved-wall reflection formulas (Bouzidi 2001 & Zhang 2012 anti-bounce-back)
# ------------------------------------------------------------------------------
@inline function _bouzidi_pop_value(
        f_f::FT,
        f_ff::FT,
        f_fff::FT,
        f_fo::FT,
        f_off::FT,
        delta_w::FT,
        q::FT,
        valid_up::Int,
        mode_code::Int,
    ) where {FT <: AbstractFloat}
    two = FT(2)
    if mode_code == MODE_BOUNCE_BACK || (q < FT(0.5) && valid_up == 0)
        return f_f - two * delta_w
    elseif mode_code == MODE_BOUZIDI_QUADRATIC && valid_up >= 2
        if q < FT(0.5)
            w0 = q * (one(FT) + two * q)
            w1 = one(FT) - FT(4) * q * q
            w2 = -q * (one(FT) - two * q)
            return @_fma(w0, f_f, @_fma(w1, f_ff, w2 * f_fff)) - two * delta_w
        else
            inv_denom = one(FT) / (q * (one(FT) + two * q))
            w1 = (two * q - one(FT)) / q
            w2 = (one(FT) - two * q) / (one(FT) + two * q)
            return inv_denom * f_f + @_fma(w1, f_fo, w2 * f_off) - (two * inv_denom) * delta_w
        end
    else
        # Linear Bouzidi (or quadratic automatic fallback when valid_up == 1)
        if q < FT(0.5)
            two_q = two * q
            return @_fma(two_q, f_f, (one(FT) - two_q) * f_ff) - two * delta_w
        else
            inv_2q = one(FT) / (two * q)
            return inv_2q * f_f + ((two * q - one(FT)) * inv_2q) * f_fo - (delta_w / q)
        end
    end
end

@inline function _curved_abb(
        psi_f::FT,
        psi_ff::FT,
        psi_fo::FT,
        psi_sym_w::FT,
        q::FT,
        valid_up::Int,
        use_curved::Bool,
    ) where {FT <: AbstractFloat}
    if !use_curved || (q < FT(0.5) && valid_up == 0)
        return psi_sym_w - psi_f
    elseif q < FT(0.5)
        two_q = FT(2) * q
        return psi_sym_w - @_fma(two_q, psi_f, (one(FT) - two_q) * psi_ff)
    else
        inv_2q = one(FT) / (FT(2) * q)
        return inv_2q * (psi_sym_w - psi_f) + ((FT(2) * q - one(FT)) * inv_2q) * psi_fo
    end
end

@inline function _link_arrays(links::BoundaryLinkList)
    return (
        links.fluid_idx,
        links.solid_idx,
        links.upstream_idx,
        links.upstream2_idx,
        links.dir_i,
        links.opp_i,
        links.is_valid_up,
        links.thermal_kind,
        links.mag_kind,
        links.q,
        links.wall_T,
        links.wall_normal,
        links.wall_u,
        links.wall_B,
        links.hydro_kind,
        links.wall_rho,
        links.wall_p,
    )
end

@inline function _smap_arrays(smap::SolidBoundaryMap)
    return (
        smap.solid_idx,
        smap.fluid_idx,
        smap.thermal_kind,
        smap.mag_kind,
        smap.wall_T,
        smap.wall_u,
        smap.wall_B,
        smap.hydro_kind,
        smap.wall_rho,
        smap.wall_p,
    )
end

# ------------------------------------------------------------------------------
# 1. Hydrodynamic population f_* curved-wall closure
# ------------------------------------------------------------------------------
@inline function _link_pop_bc_raw!(
        f_src,
        rho_arr,
        larrs::Tuple,
        n_sp::Int,
        lat::VelocitySet{D, Q, FT},
        mode_code::Int,
        l::Int,
    ) where {D, Q, FT}
    fluid_idx, solid_idx, upstream_idx, upstream2_idx, dir_i, opp_i, is_valid_up, _, _, q_arr, _, _, wall_u, _, hydro_kind, wall_rho, wall_p = larrs
    @inbounds begin
        sf = fluid_idx[l]
        ss = solid_idx[l]
        sff = upstream_idx[l]
        sfff = upstream2_idx[l]
        i = dir_i[l]
        oi = opp_i[l]
        q = q_arr[l]
        vup = is_valid_up[l]

        i_off = (i - 1) * n_sp
        oi_off = (oi - 1) * n_sp
        f_f = f_src[sf + i_off]
        f_ff = f_src[sff + i_off]
        f_fff = f_src[sfff + i_off]
        f_fo = f_src[sf + oi_off]
        f_off = f_src[sff + oi_off]

        c_dot_u = zero(FT)
        for d in 1:D
            c_dot_u = @_fma(FT(lat.c[d, i]), wall_u[l, d], c_dot_u)
        end
        delta_w = lat.w[i] * rho_arr[sf] * c_dot_u * lat.inv_cs2
        f_src[ss + oi_off] = _bouzidi_pop_value(f_f, f_ff, f_fff, f_fo, f_off, delta_w, q, vup, mode_code)
    end
    return nothing
end

@inline function _link_pop_bc!(
        f_src,
        rho_arr,
        links::BoundaryLinkList,
        lat::VelocitySet,
        mode_code::Int,
        l::Int,
    )
    return _link_pop_bc_raw!(f_src, rho_arr, _link_arrays(links), links.n_spatial, lat, mode_code, l)
end

@kernel function _obstacle_pop_bc_kernel!(
        f_src, @Const(rho_arr), links::BoundaryLinkList, lat::VelocitySet, mode_code::Int
    )
    l = @index(Global, Linear)
    _link_pop_bc!(f_src, rho_arr, links, lat, mode_code, l)
end

"""
    apply_obstacle_pop_bcs!(f_src, rho_arr, lat, obs::ObstacleBundle, backend; use_ka=false)

Enforce no-slip wall bounce-back or linear/quadratic Bouzidi curved-wall interpolation on
the primary distribution `f_src` across all solid-fluid links in `obs.links_f`.
"""
function apply_obstacle_pop_bcs!(
        f_src,
        rho_arr,
        lat::VelocitySet{D, Q, FT},
        obs::ObstacleBundle{D, C, FT},
        backend;
        use_ka::Bool = false,
    ) where {D, Q, C, FT}
    links = obs.links_f
    links.n_links == 0 && return nothing
    mode_code = _mode_to_int(obs.mode)
    if !use_ka && backend isa KernelAbstractions.CPU && f_src isa Array
        larrs = _link_arrays(links)
        n_sp = links.n_spatial
        n_links = links.n_links
        @_cpu_batch for l in 1:n_links
            _link_pop_bc_raw!(f_src, rho_arr, larrs, n_sp, lat, mode_code, l)
        end
    else
        k = _obstacle_pop_bc_kernel!(backend)
        k(f_src, rho_arr, links, lat, mode_code; ndrange = links.n_links)
        synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 2. Transverse auxiliary population phi_{a,k} curved-wall closure
# ------------------------------------------------------------------------------
@inline function _link_transverse_bc_raw!(
        phi_src,
        rho_arr,
        larrs::Tuple,
        n_sp::Int,
        lat_t::VelocitySet{D, Qt, FT},
        a_comp::Int,
        use_curved::Bool,
        l::Int,
    ) where {D, Qt, FT}
    fluid_idx, solid_idx, upstream_idx, _, dir_i, opp_i, is_valid_up, _, _, q_arr, _, _, wall_u, _, hydro_kind, wall_rho, _ = larrs
    @inbounds begin
        sf = fluid_idx[l]
        ss = solid_idx[l]
        sff = upstream_idx[l]
        k = dir_i[l]
        ok = opp_i[l]
        q = q_arr[l]
        vup = is_valid_up[l]

        k_off = (k - 1) * n_sp
        ok_off = (ok - 1) * n_sp
        psi_f = phi_src[sf + k_off]
        psi_ff = phi_src[sff + k_off]
        psi_fo = phi_src[sf + ok_off]
        psi_sym = FT(2) * lat_t.w[k] * rho_arr[sf] * wall_u[l, a_comp]
        phi_src[ss + ok_off] = _curved_abb(psi_f, psi_ff, psi_fo, psi_sym, q, vup, use_curved)
    end
    return nothing
end

@inline function _link_transverse_bc!(
        phi_src,
        rho_arr,
        links::BoundaryLinkList,
        lat_t::VelocitySet,
        a_comp::Int,
        use_curved::Bool,
        l::Int,
    )
    return _link_transverse_bc_raw!(phi_src, rho_arr, _link_arrays(links), links.n_spatial, lat_t, a_comp, use_curved, l)
end

@kernel function _obstacle_trans_bc_kernel!(
        phi_src, @Const(rho_arr), links::BoundaryLinkList, lat_t::VelocitySet, a_comp::Int, use_curved::Bool
    )
    l = @index(Global, Linear)
    _link_transverse_bc!(phi_src, rho_arr, links, lat_t, a_comp, use_curved, l)
end

"""
    apply_obstacle_transverse_bcs!(phi_src, rho_arr, lat_t, obs::ObstacleBundle, a_comp, backend; use_ka=false)

Enforce no-slip transverse velocity anti-bounce-back (and Bouzidi curved-wall interpolation)
on auxiliary transverse distribution `phi_{a_comp}` across `obs.links_t`.
"""
function apply_obstacle_transverse_bcs!(
        phi_src,
        rho_arr,
        lat_t::VelocitySet{D, Qt, FT},
        obs::ObstacleBundle{D, C, FT},
        a_comp::Int,
        backend;
        use_ka::Bool = false,
    ) where {D, Qt, C, FT}
    links = obs.links_t
    (links === nothing || links.n_links == 0) && return nothing
    use_curved = obs.mode !== :bounce_back
    if !use_ka && backend isa KernelAbstractions.CPU && phi_src isa Array
        larrs = _link_arrays(links)
        n_sp = links.n_spatial
        n_links = links.n_links
        @_cpu_batch for l in 1:n_links
            _link_transverse_bc_raw!(phi_src, rho_arr, larrs, n_sp, lat_t, a_comp, use_curved, l)
        end
    else
        k = _obstacle_trans_bc_kernel!(backend)
        k(phi_src, rho_arr, links, lat_t, a_comp, use_curved; ndrange = links.n_links)
        synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 3. Total-energy h_i curved-wall closure (isothermal & adiabatic)
# ------------------------------------------------------------------------------
@inline function _link_energy_bc_raw!(
        h_src,
        p_arr,
        B_arr,
        B0_arr,
        larrs::Tuple,
        n_sp::Int,
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        use_curved::Bool,
        mode_code::Int,
        l::Int,
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    fluid_idx, solid_idx, upstream_idx, upstream2_idx, dir_i, opp_i, is_valid_up, thermal_kind, _, q_arr, wall_T, _, wall_u, _, hydro_kind, wall_rho, wall_p = larrs
    @inbounds begin
        sf = fluid_idx[l]
        ss = solid_idx[l]
        sff = upstream_idx[l]
        sfff = upstream2_idx[l]
        i = dir_i[l]
        oi = opp_i[l]
        i_off = (i - 1) * n_sp
        oi_off = (oi - 1) * n_sp

        if thermal_kind[l] == THERMAL_ADIABATIC
            h_f = h_src[sf + i_off]
            h_ff = h_src[sff + i_off]
            h_fff = h_src[sfff + i_off]
            h_fo = h_src[sf + oi_off]
            h_off = h_src[sff + oi_off]
            h_src[ss + oi_off] = _bouzidi_pop_value(
                h_f, h_ff, h_fff, h_fo, h_off, zero(FT), q_arr[l], is_valid_up[l], mode_code,
            )
        else
            p_w = max(p_arr[sf], cparams.p_floor)
            rho_w = max(p_w / (cparams.R_gas * wall_T[l]), cparams.rho_floor)
            u_w = SVector{C, FT}(ntuple(a -> wall_u[l, a], Val(C)))
            B_evol_w = if HasMHD
                SVector{C, FT}(ntuple(a -> B_arr[sf + (a - 1) * n_sp], Val(C)))
            else
                zero(SVector{C, FT})
            end
            B0_w = if HasMHD && SplitB0
                SVector{C, FT}(ntuple(a -> B0_arr[sf + (a - 1) * n_sp], Val(C)))
            else
                zero(SVector{C, FT})
            end
            u_sq = zero(FT)
            b_sq = zero(FT)
            for a in 1:C
                u_sq = @_fma(u_w[a], u_w[a], u_sq)
                if HasMHD
                    b_sq = @_fma(B_evol_w[a], B_evol_w[a], b_sq)
                end
            end
            E_w = p_w / (cparams.gamma - one(FT)) + FT(0.5) * rho_w * u_sq +
                (HasMHD ? FT(0.5) * cparams.inv_mu0 * b_sq : zero(FT))
            q_Ew, R_Ew = compute_energy_flux_and_tensor(
                E_w, rho_w, u_w, p_w, B_evol_w, B0_w, cparams.inv_mu0, lat.cs2,
                Val(D), Val(HasMHD), Val(SplitB0),
            )
            psi_sym = equilibrium_energy(lat, i, E_w, q_Ew, R_Ew) +
                equilibrium_energy(lat, oi, E_w, q_Ew, R_Ew)
            h_f = h_src[sf + i_off]
            h_ff = h_src[sff + i_off]
            h_fo = h_src[sf + oi_off]
            h_src[ss + oi_off] = _curved_abb(
                h_f, h_ff, h_fo, psi_sym, q_arr[l], is_valid_up[l], use_curved,
            )
        end
    end
    return nothing
end

@inline function _link_energy_bc!(
        h_src,
        p_arr,
        B_arr,
        B0_arr,
        links::BoundaryLinkList,
        lat::VelocitySet,
        cparams::CompressibleParams,
        use_curved::Bool,
        mode_code::Int,
        l::Int,
    )
    return _link_energy_bc_raw!(
        h_src, p_arr, B_arr, B0_arr, _link_arrays(links), links.n_spatial, lat, cparams, use_curved, mode_code, l,
    )
end

@kernel function _obstacle_energy_bc_kernel!(
        h_src,
        @Const(p_arr),
        @Const(B_arr),
        @Const(B0_arr),
        links::BoundaryLinkList,
        lat::VelocitySet,
        cparams::CompressibleParams,
        use_curved::Bool,
        mode_code::Int,
    )
    l = @index(Global, Linear)
    _link_energy_bc!(h_src, p_arr, B_arr, B0_arr, links, lat, cparams, use_curved, mode_code, l)
end

"""
    apply_obstacle_energy_bcs!(h_src, p_arr, B_arr, B0_arr, lat, cparams, obs::ObstacleBundle, backend; use_ka=false)

Enforce adiabatic (Neumann) or isothermal (anti-bounce-back / Bouzidi curved-wall)
thermal boundary conditions on the total-energy population `h_src` across `obs.links_f`.
"""
function apply_obstacle_energy_bcs!(
        h_src,
        p_arr,
        B_arr,
        B0_arr,
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT},
        obs::ObstacleBundle{D, C, FT},
        backend;
        use_ka::Bool = false,
    ) where {D, Q, C, FT}
    links = obs.links_f
    links.n_links == 0 && return nothing
    use_curved = obs.mode !== :bounce_back
    mode_code = _mode_to_int(obs.mode)
    if !use_ka && backend isa KernelAbstractions.CPU && h_src isa Array
        larrs = _link_arrays(links)
        n_sp = links.n_spatial
        n_links = links.n_links
        @_cpu_batch for l in 1:n_links
            _link_energy_bc_raw!(h_src, p_arr, B_arr, B0_arr, larrs, n_sp, lat, cparams, use_curved, mode_code, l)
        end
    else
        k = _obstacle_energy_bc_kernel!(backend)
        k(h_src, p_arr, B_arr, B0_arr, links, lat, cparams, use_curved, mode_code; ndrange = links.n_links)
        synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 4. Vector magnetic g_k (+ GLM ψ) curved-wall closure
# ------------------------------------------------------------------------------
@inline _mag_ncomp_lin(g::AbstractArray{<:Any, 3}) = size(g, 3)
@inline _mag_ncomp_lin(g::AbstractArray{<:Any, 4}) = size(g, 4)
@inline _mag_ncomp_lin(g::AbstractArray{<:Any, 5}) = size(g, 5)

@inline function _link_magnetic_bc_raw!(
        g_src,
        larrs::Tuple,
        n_sp::Int,
        lat_m::VelocitySet{D, Qm, FT},
        use_curved::Bool,
        vc::Val{C},
        l::Int,
    ) where {D, Qm, C, FT}
    fluid_idx, solid_idx, upstream_idx, _, dir_i, opp_i, is_valid_up, _, mag_kind, q_arr, _, wall_normal, _, wall_B, _, _, _ = larrs
    C_mag = _mag_ncomp_lin(g_src)
    @inbounds begin
        sf = fluid_idx[l]
        ss = solid_idx[l]
        sff = upstream_idx[l]
        k = dir_i[l]
        ok = opp_i[l]
        q = q_arr[l]
        vup = is_valid_up[l]
        mk = mag_kind[l]
        two_wk = FT(2) * lat_m.w[k]

        if mk == MAG_INSULATING
            for c in 1:C
                col_f = (k - 1 + Qm * (c - 1)) * n_sp
                col_o = (ok - 1 + Qm * (c - 1)) * n_sp
                psi_sym = two_wk * wall_B[l, c]
                g_src[ss + col_o] = _curved_abb(
                    g_src[sf + col_f], g_src[sff + col_f], g_src[sf + col_o],
                    psi_sym, q, vup, use_curved,
                )
            end
            if C_mag > C
                col_f = (k - 1 + Qm * C) * n_sp
                col_o = (ok - 1 + Qm * C) * n_sp
                g_src[ss + col_o] = _curved_abb(
                    g_src[sf + col_f], g_src[sff + col_f], g_src[sf + col_o],
                    zero(FT), q, vup, use_curved,
                )
            end
        elseif mk == MAG_CONDUCTING
            n_pad = SVector{C, FT}(ntuple(c -> c <= D ? wall_normal[l, c] : zero(FT), vc))
            gf_vec = SVector{C, FT}(ntuple(c -> g_src[sf + (k - 1 + Qm * (c - 1)) * n_sp], vc))
            gff_vec = SVector{C, FT}(ntuple(c -> g_src[sff + (k - 1 + Qm * (c - 1)) * n_sp], vc))
            gfo_vec = SVector{C, FT}(ntuple(c -> g_src[sf + (ok - 1 + Qm * (c - 1)) * n_sp], vc))
            bw_vec = SVector{C, FT}(ntuple(c -> wall_B[l, c], vc))

            gf_n = zero(FT)
            gff_n = zero(FT)
            gfo_n = zero(FT)
            bw_n = zero(FT)
            for c in 1:C
                nc = n_pad[c]
                gf_n = @_fma(gf_vec[c], nc, gf_n)
                gff_n = @_fma(gff_vec[c], nc, gff_n)
                gfo_n = @_fma(gfo_vec[c], nc, gfo_n)
                bw_n = @_fma(bw_vec[c], nc, bw_n)
            end
            gin_n = _curved_abb(gf_n, gff_n, gfo_n, two_wk * bw_n, q, vup, use_curved)
            for c in 1:C
                col_o = (ok - 1 + Qm * (c - 1)) * n_sp
                gt_fc = gf_vec[c] - gf_n * n_pad[c]
                g_src[ss + col_o] = @_fma(gin_n, n_pad[c], gt_fc)
            end
            if C_mag > C
                col_f = (k - 1 + Qm * C) * n_sp
                col_o = (ok - 1 + Qm * C) * n_sp
                g_src[ss + col_o] = g_src[sf + col_f]
            end
        else
            for c in 1:C_mag
                col_f = (k - 1 + Qm * (c - 1)) * n_sp
                col_o = (ok - 1 + Qm * (c - 1)) * n_sp
                g_src[ss + col_o] = g_src[sf + col_f]
            end
        end
    end
    return nothing
end

@inline function _link_magnetic_bc!(
        g_src,
        links::BoundaryLinkList,
        lat_m::VelocitySet,
        use_curved::Bool,
        vc::Val{C},
        l::Int,
    ) where {C}
    return _link_magnetic_bc_raw!(g_src, _link_arrays(links), links.n_spatial, lat_m, use_curved, vc, l)
end

@kernel function _obstacle_mag_bc_kernel!(
        g_src, links::BoundaryLinkList, lat_m::VelocitySet, use_curved::Bool, vc::Val{C}
    ) where {C}
    l = @index(Global, Linear)
    _link_magnetic_bc!(g_src, links, lat_m, use_curved, vc, l)
end

"""
    apply_obstacle_magnetic_bcs!(g_src, lat_m, obs::ObstacleBundle, vc, backend; use_ka=false)

Enforce insulating, prescribed-`B`, conducting, or Neumann surface magnetic boundary
conditions on Dellar vector buffer `g_src` across `obs.links_m`.
"""
function apply_obstacle_magnetic_bcs!(
        g_src,
        lat_m::VelocitySet{D, Qm, FT},
        obs::ObstacleBundle{D, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {D, Qm, C, FT}
    links = obs.links_m
    (links === nothing || links.n_links == 0) && return nothing
    use_curved = obs.mode !== :bounce_back
    if !use_ka && backend isa KernelAbstractions.CPU && g_src isa Array
        larrs = _link_arrays(links)
        n_sp = links.n_spatial
        n_links = links.n_links
        @_cpu_batch for l in 1:n_links
            _link_magnetic_bc_raw!(g_src, larrs, n_sp, lat_m, use_curved, vc, l)
        end
    else
        k = _obstacle_mag_bc_kernel!(backend)
        k(g_src, links, lat_m, use_curved, vc; ndrange = links.n_links)
        synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 4b. Vectorial Jin-Xin / Bouchut Obstacle Boundary Conditions (f_src: Q x (C+2))
# ------------------------------------------------------------------------------
@inline function _link_vectorial_bc_raw!(
        f_src,
        rho_arr,
        p_arr,
        B_arr,
        B0_arr,
        larrs,
        n_sp::Int,
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        use_curved::Bool,
        mode_code::Int,
        l::Int,
    ) where {D, Q, C, FT <: AbstractFloat, HasMHD, SplitB0}
    (fluid_idx, solid_idx, upstream_idx, upstream2_idx, dir_i, opp_i, is_valid_up, thermal_kind, _, q_arr, wall_T, _, wall_u, _, hydro_kind, wall_rho, wall_p) = larrs
    @inbounds begin
        sf = fluid_idx[l]
        ss = solid_idx[l]
        sff = upstream_idx[l]
        sfff = upstream2_idx[l]
        i = dir_i[l]
        oi = opp_i[l]
        q_val = q_arr[l]
        vup = is_valid_up[l]

        u_w = SVector{C, FT}(ntuple(a -> wall_u[l, a], Val(C)))
        B_evol_w = HasMHD ? SVector{C, FT}(ntuple(a -> B_arr[sf + (a - 1) * n_sp], Val(C))) : zero(SVector{C, FT})
        B0_w = (HasMHD && SplitB0) ? SVector{C, FT}(ntuple(a -> B0_arr[sf + (a - 1) * n_sp], Val(C))) : zero(SVector{C, FT})

        if hydro_kind[l] == HYDRO_RESERVOIR
            rho_r = wall_rho[l]
            p_r = wall_p[l]
            U_r, F_r = vectorial_state_and_flux(
                rho_r, u_w, p_r, B_evol_w, B0_w, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
                cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
            )
            for m in 1:(C + 2)
                col_om = (oi - 1 + Q * (m - 1)) * n_sp
                f_src[ss + col_om] = equilibrium_vectorial(lat, oi, m, U_r, F_r)
            end
            return nothing
        end

        rho_f = max(rho_arr[sf], cparams.rho_floor)
        is_iso = thermal_kind[l] != THERMAL_ADIABATIC
        p_w = max(p_arr[sf], cparams.p_floor)
        rho_w = is_iso ? max(p_w / (cparams.R_gas * wall_T[l]), cparams.rho_floor) : rho_f

        c_dot_u = zero(FT)
        for d in 1:D
            c_dot_u = @_fma(FT(lat.c[d, i]), u_w[d], c_dot_u)
        end
        delta_mass = lat.w[i] * rho_w * c_dot_u * lat.inv_cs2
        col_f1 = (i - 1) * n_sp
        col_o1 = (oi - 1) * n_sp
        f_src[ss + col_o1] = _bouzidi_pop_value(
            f_src[sf + col_f1], f_src[sff + col_f1], f_src[sfff + col_f1],
            f_src[sf + col_o1], f_src[sff + col_o1], delta_mass, q_val, vup, mode_code,
        )

        B_tot_w = (HasMHD && SplitB0) ? (B_evol_w + B0_w) : B_evol_w
        m_Bw = rho_w * u_w
        two_w = FT(2) * lat.w[i]

        for a in 1:C
            m = 1 + a
            col_fm = (i - 1 + Q * (m - 1)) * n_sp
            col_om = (oi - 1 + Q * (m - 1)) * n_sp
            psi_sym = two_w * m_Bw[a]
            f_src[ss + col_om] = _curved_abb(
                f_src[sf + col_fm], f_src[sff + col_fm], f_src[sf + col_om],
                psi_sym, q_val, vup, use_curved,
            )
        end

        mE = C + 2
        col_fE = (i - 1 + Q * (mE - 1)) * n_sp
        col_oE = (oi - 1 + Q * (mE - 1)) * n_sp
        if !is_iso
            E_w_ad = vectorial_total_energy(
                rho_w, u_w, p_w, B_evol_w, B_tot_w, cparams.gamma, cparams.inv_mu0, zero(FT), Val(HasMHD),
            )
            delta_E = lat.w[i] * (E_w_ad + p_w) * c_dot_u * lat.inv_cs2
            f_src[ss + col_oE] = _bouzidi_pop_value(
                f_src[sf + col_fE], f_src[sff + col_fE], f_src[sfff + col_fE],
                f_src[sf + col_oE], f_src[sff + col_oE], delta_E, q_val, vup, mode_code,
            )
        else
            E_w = vectorial_total_energy(
                rho_w, u_w, p_w, B_evol_w, B_tot_w, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2, Val(HasMHD),
            )
            psi_sym_E = two_w * E_w
            f_src[ss + col_oE] = _curved_abb(
                f_src[sf + col_fE], f_src[sff + col_fE], f_src[sf + col_oE],
                psi_sym_E, q_val, vup, use_curved,
            )
        end
    end
    return nothing
end

@kernel function _obstacle_vectorial_bc_kernel!(
        f_src, @Const(rho_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr),
        links::BoundaryLinkList, lat::VelocitySet, cparams::CompressibleParams,
        use_curved::Bool, mode_code::Int,
    )
    l = @index(Global, Linear)
    _link_vectorial_bc_raw!(
        f_src, rho_arr, p_arr, B_arr, B0_arr, _link_arrays(links), links.n_spatial,
        lat, cparams, use_curved, mode_code, l,
    )
end

"""
    apply_obstacle_vectorial_bcs!(f_src, rho_arr, p_arr, B_arr, B0_arr, lat, cparams, obs::ObstacleBundle, backend; use_ka=false)

Enforce no-slip velocity, isothermal/adiabatic thermal, and Boris-MHD curved-wall
Bouzidi boundary conditions on the vectorial Jin–Xin buffer `f_src` across `obs.links_f`.
"""
function apply_obstacle_vectorial_bcs!(
        f_src,
        rho_arr,
        p_arr,
        B_arr,
        B0_arr,
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT},
        obs::ObstacleBundle{D, C, FT},
        backend;
        use_ka::Bool = false,
    ) where {D, Q, C, FT}
    links = obs.links_f
    links.n_links == 0 && return nothing
    use_curved = obs.mode !== :bounce_back
    mode_code = _mode_to_int(obs.mode)
    if !use_ka && backend isa KernelAbstractions.CPU && f_src isa Array
        larrs = _link_arrays(links)
        n_sp = links.n_spatial
        n_links = links.n_links
        @_cpu_batch for l in 1:n_links
            _link_vectorial_bc_raw!(
                f_src, rho_arr, p_arr, B_arr, B0_arr, larrs, n_sp,
                lat, cparams, use_curved, mode_code, l,
            )
        end
    else
        k = _obstacle_vectorial_bc_kernel!(backend)
        k(f_src, rho_arr, p_arr, B_arr, B0_arr, links, lat, cparams, use_curved, mode_code; ndrange = links.n_links)
        synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 5. Solid boundary macroscopic extrapolation (guards centered FD stencils)
# ------------------------------------------------------------------------------
@inline function _cell_obstacle_macro_bc_raw!(
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        psi_arr,
        sarrs::Tuple,
        n_sp::Int,
        ::Val{C},
        ::Val{HasMHD},
        ::Val{IsComp},
        idx::Int,
        ::Type{FT},
    ) where {C, FT, HasMHD, IsComp}
    solid_idx, fluid_idx, thermal_kind, mag_kind, wall_T, wall_u, wall_B, hydro_kind, wall_rho, wall_p = sarrs
    @inbounds begin
        ss = solid_idx[idx]
        sf = fluid_idx[idx]

        if hydro_kind[idx] == HYDRO_RESERVOIR
            rho_arr[ss] = wall_rho[idx]
            p_arr[ss] = wall_p[idx]
            for c in 1:C
                off_s = ss + (c - 1) * n_sp
                u_arr[off_s] = wall_u[idx, c]
            end
            if IsComp
                T_arr[ss] = wall_T[idx]
                E_arr[ss] = E_arr[sf]
            end
        else
            rho_arr[ss] = rho_arr[sf]
            p_arr[ss] = p_arr[sf]
            for c in 1:C
                off_s = ss + (c - 1) * n_sp
                off_f = sf + (c - 1) * n_sp
                u_arr[off_s] = FT(2) * wall_u[idx, c] - u_arr[off_f]
            end

            if IsComp
                if thermal_kind[idx] == THERMAL_ISOTHERMAL
                    Tw = wall_T[idx]
                    T_ext = FT(2) * Tw - T_arr[sf]
                    T_arr[ss] = max(T_ext, FT(0.25) * Tw)
                else
                    T_arr[ss] = T_arr[sf]
                end
                E_arr[ss] = E_arr[sf]
            end
        end

        if HasMHD && !isempty(B_arr)
            mk = mag_kind[idx]
            if mk == MAG_INSULATING
                for c in 1:C
                    off_s = ss + (c - 1) * n_sp
                    off_f = sf + (c - 1) * n_sp
                    B_arr[off_s] = FT(2) * wall_B[idx, c] - B_arr[off_f]
                end
            else
                for c in 1:C
                    off_s = ss + (c - 1) * n_sp
                    off_f = sf + (c - 1) * n_sp
                    B_arr[off_s] = B_arr[off_f]
                end
            end
            if !isempty(psi_arr)
                psi_arr[ss] = zero(FT)
            end
        end
    end
    return nothing
end

@inline function _cell_obstacle_macro_bc!(
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        psi_arr,
        smap::SolidBoundaryMap{FT},
        vc::Val{C},
        vmhd::Val{HasMHD},
        vcomp::Val{IsComp},
        idx::Int,
    ) where {C, FT, HasMHD, IsComp}
    return _cell_obstacle_macro_bc_raw!(
        rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, psi_arr,
        _smap_arrays(smap), smap.n_spatial, vc, vmhd, vcomp, idx, FT,
    )
end

@kernel function _obstacle_macro_bc_kernel!(
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        psi_arr,
        smap::SolidBoundaryMap,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vcomp::Val{IsComp},
    ) where {C, HasMHD, IsComp}
    idx = @index(Global, Linear)
    _cell_obstacle_macro_bc!(rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, psi_arr, smap, vc, vmhd, vcomp, idx)
end

"""
    apply_obstacle_macro_bcs!(rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, psi_arr,
                              obs::ObstacleBundle, vc, vmhd, vcomp, backend; use_ka=false)

Populate solid boundary cells adjacent to fluid cells (`obs.solid_bmap`) with interior
velocity/temperature/magnetic boundary values so Pass-2 finite-difference stencils (`∇u`,
`∇T`, shock sensor, and div-B diagnostics) see consistent surface data.
"""
function apply_obstacle_macro_bcs!(
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        psi_arr,
        obs::ObstacleBundle{D, C, FT},
        vc::Val{C},
        vmhd::Val{HasMHD},
        vcomp::Val{IsComp},
        backend;
        use_ka::Bool = false,
    ) where {D, C, FT, HasMHD, IsComp}
    smap = obs.solid_bmap
    smap.n_cells == 0 && return nothing
    if !use_ka && backend isa KernelAbstractions.CPU && u_arr isa Array
        sarrs = _smap_arrays(smap)
        n_sp = smap.n_spatial
        n_cells = smap.n_cells
        arr_bufs = (rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, psi_arr)
        @_cpu_batch for idx in 1:n_cells
            _cell_obstacle_macro_bc_raw!(
                arr_bufs[1], arr_bufs[2], arr_bufs[3], arr_bufs[4], arr_bufs[5], arr_bufs[6], arr_bufs[7],
                sarrs, n_sp, vc, vmhd, vcomp, idx, FT,
            )
        end
    else
        k = _obstacle_macro_bc_kernel!(backend)
        k(rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, psi_arr, smap, vc, vmhd, vcomp; ndrange = smap.n_cells)
        synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 6. Galilean-invariant surface force & torque diagnostics
# ------------------------------------------------------------------------------
function _force_scale_factor(sim, scale::Symbol, ::Val{D}, ::Type{FT}) where {D, FT <: AbstractFloat}
    dx = sim.grid.dx
    area_scale = D == 1 ? one(FT) : (D == 2 ? dx : dx * dx)
    if scale === :lattice
        return one(FT)
    elseif scale === :grid
        return area_scale
    elseif scale === :physical
        u = sim.units
        return u.rho_phys * (u.c_lat^2) * area_scale
    else
        throw(ArgumentError("scale must be :grid, :lattice, or :physical, got :$scale"))
    end
end

@inline _as_host(a::Array) = a
@inline _as_host(a::AbstractArray) = Array(a)

function _extract_active_host_arrays(sim)
    fields = sim.state.fields
    f_src = _as_host(sim.parity ? sim.state.f.b : sim.state.f.a)
    rho_h = _as_host(fields.rho)
    B_h = _as_host(fields.B)
    B0_h = _as_host(fields.B0)
    phi = sim.state.phi
    phi_tup = phi === nothing ? () : map(p -> _as_host(sim.parity ? p.b : p.a), phi)
    return f_src, phi_tup, rho_h, B_h, B0_h
end

@inline function _eval_link_f_in(
        f_h::Array{FT},
        rho_h::Array{FT},
        links::BoundaryLinkList{D, C, FT},
        lat::VelocitySet{D, Q, FT},
        mode_code::Int,
        l::Int,
    ) where {D, Q, C, FT}
    n_sp = links.n_spatial
    @inbounds begin
        sf = links.fluid_idx[l]
        sff = links.upstream_idx[l]
        sfff = links.upstream2_idx[l]
        i = links.dir_i[l]
        oi = links.opp_i[l]
        q = links.q[l]
        vup = links.is_valid_up[l]

        i_off = (i - 1) * n_sp
        oi_off = (oi - 1) * n_sp
        f_f = f_h[sf + i_off]
        f_ff = f_h[sff + i_off]
        f_fff = f_h[sfff + i_off]
        f_fo = f_h[sf + oi_off]
        f_off = f_h[sff + oi_off]

        c_dot_u = zero(FT)
        for d in 1:D
            c_dot_u = @_fma(FT(lat.c[d, i]), links.wall_u[l, d], c_dot_u)
        end
        delta_w = lat.w[i] * rho_h[sf] * c_dot_u * lat.inv_cs2
        f_in = _bouzidi_pop_value(f_f, f_ff, f_fff, f_fo, f_off, delta_w, q, vup, mode_code)
        return f_f, f_in
    end
end

@inline function _maxwell_link_traction(
        B1::SVector{C, FT},
        B0::SVector{C, FT},
        dS::SVector{D, FT},
        b1_ds::FT,
        b0_ds::FT,
        half_bsq::FT,
        inv_mu0::FT,
        split_b0::Bool,
    ) where {D, C, FT}
    return SVector{C, FT}(
        ntuple(Val(C)) do a
            tension = split_b0 ?
                ((B0[a] + B1[a]) * b1_ds + B1[a] * b0_ds) :
                (B1[a] * b1_ds)
            inv_mu0 * (tension - (a <= D ? half_bsq * dS[a] : zero(FT)))
        end,
    )
end

@inline function _link_force_lattice(
        f_h::Array{FT},
        rho_h::Array{FT},
        B_h::Array{FT},
        B0_h::Array{FT},
        links::BoundaryLinkList{D, C, FT},
        lat::VelocitySet{D, Q, FT},
        inv_mu0::FT,
        mode_code::Int,
        has_mhd::Bool,
        split_b0::Bool,
        include_maxwell::Bool,
        l::Int,
    ) where {D, Q, C, FT}
    f_f, f_in = _eval_link_f_in(f_h, rho_h, links, lat, mode_code, l)
    n_sp = links.n_spatial
    return @inbounds begin
        i = links.dir_i[l]
        sf = links.fluid_idx[l]
        F_lat = SVector{C, FT}(
            ntuple(Val(C)) do a
                uw_a = links.wall_u[l, a]
                if a <= D
                    ca = FT(lat.c[a, i])
                    (ca - uw_a) * f_f + (ca + uw_a) * f_in
                else
                    -uw_a * (f_f - f_in)
                end
            end,
        )
        if !has_mhd || include_maxwell
            return F_lat
        else
            B1 = SVector{C, FT}(ntuple(a -> B_h[sf + (a - 1) * n_sp], Val(C)))
            B0 = split_b0 ?
                SVector{C, FT}(ntuple(a -> B0_h[sf + (a - 1) * n_sp], Val(C))) :
                zero(SVector{C, FT})
            b_sq_pert = sum(abs2, B1)
            if split_b0
                for a in 1:C
                    b_sq_pert = @_fma(FT(2) * B0[a], B1[a], b_sq_pert)
                end
            end
            dS = SVector{D, FT}(ntuple(d -> -FT(2) * lat.w[i] * lat.inv_cs2 * FT(lat.c[d, i]), Val(D)))
            b1_dot_acc = zero(FT)
            b0_dot_acc = zero(FT)
            for d in 1:D
                b1_dot_acc = @_fma(B1[d], dS[d], b1_dot_acc)
                if split_b0
                    b0_dot_acc = @_fma(B0[d], dS[d], b0_dot_acc)
                end
            end
            half_bsq = FT(0.5) * b_sq_pert
            F_max_pert = _maxwell_link_traction(
                B1, B0, dS, b1_dot_acc, b0_dot_acc, half_bsq, inv_mu0, split_b0,
            )
            return F_lat - F_max_pert
        end
    end
end

@inline _zero_force_from_state(::StateBundle{D, C, FT}) where {D, C, FT} = zero(SVector{C, FT})

function _sync_force_halos!(sim)
    dist = sim.dist
    dist === nothing && return nothing
    f_src = sim.parity ? sim.state.f.b : sim.state.f.a
    exchange_halos!(
        f_src, dist.exchange, dist.partition, dist.comm, sim.backend; use_ka = sim.use_ka_on_cpu,
    )
    phi = sim.state.phi
    if phi !== nothing
        for p in phi
            p_src = sim.parity ? p.b : p.a
            exchange_halos!(
                p_src, dist.exchange, dist.partition, dist.comm, sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
    end
    return nothing
end

function _link_force_vectorial_lattice(
        f_h::Array{FT},
        rho_h::Array{FT},
        p_h::Array{FT},
        B_h::Array{FT},
        B0_h::Array{FT},
        links::BoundaryLinkList{D, C, FT},
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        inv_mu0::FT,
        mode_code::Int,
        has_mhd::Bool,
        split_b0::Bool,
        include_maxwell::Bool,
        l::Int,
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    n_sp = links.n_spatial
    use_curved = mode_code != MODE_BOUNCE_BACK
    return @inbounds begin
        sf = links.fluid_idx[l]
        sff = links.upstream_idx[l]
        sfff = links.upstream2_idx[l]
        i = links.dir_i[l]
        oi = links.opp_i[l]
        q_val = links.q[l]
        vup = links.is_valid_up[l]

        B1 = has_mhd ? SVector{C, FT}(ntuple(a -> B_h[sf + (a - 1) * n_sp], Val(C))) : zero(SVector{C, FT})
        B0 = (has_mhd && split_b0) ? SVector{C, FT}(ntuple(a -> B0_h[sf + (a - 1) * n_sp], Val(C))) : zero(SVector{C, FT})
        u_w = SVector{C, FT}(ntuple(a -> links.wall_u[l, a], Val(C)))

        F_lat = if links.hydro_kind[l] == HYDRO_RESERVOIR
            rho_r = links.wall_rho[l]
            p_r = links.wall_p[l]
            U_r, F_r = vectorial_state_and_flux(
                rho_r, u_w, p_r, B1, B0, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
                cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
            )
            col_f1 = (i - 1) * n_sp
            f_f_1 = f_h[sf + col_f1]
            f_in_1 = equilibrium_vectorial(lat, oi, 1, U_r, F_r)
            dm_flux_r = f_f_1 - f_in_1
            SVector{C, FT}(
                ntuple(Val(C)) do a
                    m = 1 + a
                    col_fm = (i - 1 + Q * (m - 1)) * n_sp
                    f_fa = f_h[sf + col_fm]
                    f_ina = equilibrium_vectorial(lat, oi, m, U_r, F_r)
                    (f_fa - f_ina) - u_w[a] * dm_flux_r
                end,
            )
        else
            rho_f = max(rho_h[sf], cparams.rho_floor)
            is_iso = links.thermal_kind[l] != THERMAL_ADIABATIC
            p_w = max(p_h[sf], cparams.p_floor)
            rho_w = is_iso ? max(p_w / (cparams.R_gas * links.wall_T[l]), cparams.rho_floor) : rho_f

            c_dot_u = zero(FT)
            for d in 1:D
                c_dot_u = @_fma(FT(lat.c[d, i]), u_w[d], c_dot_u)
            end
            delta_mass = lat.w[i] * rho_w * c_dot_u * lat.inv_cs2
            col_f1 = (i - 1) * n_sp
            col_o1 = (oi - 1) * n_sp
            f_f_1 = f_h[sf + col_f1]
            f_in_1 = _bouzidi_pop_value(
                f_f_1, f_h[sff + col_f1], f_h[sfff + col_f1],
                f_h[sf + col_o1], f_h[sff + col_o1], delta_mass, q_val, vup, mode_code,
            )
            dm_flux_w = f_f_1 - f_in_1

            m_Bw = rho_w * u_w
            two_w = FT(2) * lat.w[i]

            SVector{C, FT}(
                ntuple(Val(C)) do a
                    m = 1 + a
                    col_fm = (i - 1 + Q * (m - 1)) * n_sp
                    col_om = (oi - 1 + Q * (m - 1)) * n_sp
                    f_fa = f_h[sf + col_fm]
                    f_ina = _curved_abb(
                        f_fa, f_h[sff + col_fm], f_h[sf + col_om],
                        two_w * m_Bw[a], q_val, vup, use_curved,
                    )
                    (f_fa - f_ina) - u_w[a] * dm_flux_w
                end,
            )
        end

        if !has_mhd || include_maxwell
            return F_lat
        else
            b_sq_pert = sum(abs2, B1)
            if split_b0
                for a in 1:C
                    b_sq_pert = @_fma(FT(2) * B0[a], B1[a], b_sq_pert)
                end
            end
            dS = SVector{D, FT}(ntuple(d -> -FT(2) * lat.w[i] * lat.inv_cs2 * FT(lat.c[d, i]), Val(D)))
            b1_dot_acc = zero(FT)
            b0_dot_acc = zero(FT)
            for d in 1:D
                b1_dot_acc = @_fma(B1[d], dS[d], b1_dot_acc)
                if split_b0
                    b0_dot_acc = @_fma(B0[d], dS[d], b0_dot_acc)
                end
            end
            half_bsq = FT(0.5) * b_sq_pert
            F_max_pert = _maxwell_link_traction(
                B1, B0, dS, b1_dot_acc, b0_dot_acc, half_bsq, inv_mu0, split_b0,
            )
            return F_lat - F_max_pert
        end
    end
end

function _compute_obstacle_force_bundle(
        sim,
        obs::ObstacleBundle{D, C, FT},
        obstacle_id::Union{Nothing, Integer},
        include_maxwell::Bool,
        scale::Symbol,
        reduce_comm,
    ) where {D, C, FT}
    _sync_force_halos!(sim)
    f_h, phi_tup, rho_h, B_h, B0_h = _extract_active_host_arrays(sim)
    is_vec = ndims(f_h) == D + 2
    p_h = is_vec ? (sim.state.fields.p isa Array ? sim.state.fields.p : Array(sim.state.fields.p)) : FT[]
    cparams = sim.comp_params
    links = obs.links_f
    lat = sim.lattice
    mode_code = _mode_to_int(obs.mode)
    has_mhd = !isempty(B_h)
    split_b0 = !isempty(B0_h)
    inv_mu0 = sim.inv_mu0
    target_id = obstacle_id === nothing ? 0 : Int(obstacle_id)
    links_h_f = _to_host_links(links)
    F_tot = zero(SVector{C, FT})
    @inbounds for l in 1:links_h_f.n_links
        if target_id == 0 || links_h_f.obstacle_id[l] == target_id
            F_tot += if is_vec
                _link_force_vectorial_lattice(
                    f_h, rho_h, p_h, B_h, B0_h, links_h_f, lat, cparams, inv_mu0, mode_code,
                    has_mhd, split_b0, include_maxwell, l,
                )
            else
                _link_force_lattice(
                    f_h, rho_h, B_h, B0_h, links_h_f, lat, inv_mu0, mode_code,
                    has_mhd, split_b0, include_maxwell, l,
                )
            end
        end
    end

    if !is_vec && C > D && obs.links_t !== nothing && !isempty(phi_tup)
        links_t_h = _to_host_links(obs.links_t)
        lat_t = sim.transverse_lattice
        use_curved = mode_code != MODE_BOUNCE_BACK
        n_sp = links_t_h.n_spatial
        @inbounds for l in 1:links_t_h.n_links
            if target_id == 0 || links_t_h.obstacle_id[l] == target_id
                sf = links_t_h.fluid_idx[l]
                sff = links_t_h.upstream_idx[l]
                k = links_t_h.dir_i[l]
                ok = links_t_h.opp_i[l]
                q = links_t_h.q[l]
                vup = links_t_h.is_valid_up[l]
                k_off = (k - 1) * n_sp
                ok_off = (ok - 1) * n_sp
                rho_f = rho_h[sf]
                for m in 1:(C - D)
                    phi_arr = phi_tup[m]
                    a_comp = D + m
                    p_f = phi_arr[sf + k_off]
                    p_ff = phi_arr[sff + k_off]
                    p_fo = phi_arr[sf + ok_off]
                    psi_sym = FT(2) * lat_t.w[k] * rho_f * links_t_h.wall_u[l, a_comp]
                    p_in = _curved_abb(p_f, p_ff, p_fo, psi_sym, q, vup, use_curved)
                    # Outward transverse momentum exchange along cut link: shear flux across wall is proportional to phi_f - phi_in
                    F_tot = Base.setindex(F_tot, F_tot[a_comp] + (p_f - p_in), a_comp)
                end
            end
        end
    end

    F_scaled = F_tot * _force_scale_factor(sim, scale, Val(D), FT)
    if reduce_comm !== nothing
        F_scaled = SVector{C, FT}(global_reduce(SVector{C, Float64}(F_scaled), +, reduce_comm))
    end
    return F_scaled
end

"""
    compute_obstacle_force(sim; obstacle_id=nothing, include_maxwell=true, scale=:grid) -> SVector{C, FT}

Compute total hydrodynamic (Wen et al. 2014 Galilean-invariant momentum exchange across
`BoundaryLinkList`) and magnetic Maxwell stress force exerted by the fluid on obstacles
matching `obstacle_id` (or all obstacles when `obstacle_id === nothing`).
"""
function compute_obstacle_force(
        sim;
        obstacle_id::Union{Nothing, Integer} = nothing,
        include_maxwell::Bool = true,
        scale::Symbol = :grid,
        _reduce_comm = nothing,
    )
    rcomm = _reduce_comm === nothing ? (sim.dist === nothing ? nothing : sim.dist.comm) : _reduce_comm
    obs = sim.obstacles
    if obs === nothing && hasproperty(sim, :fine) && sim.fine !== nothing
        if hasproperty(sim.fine, :sim)
            return compute_obstacle_force(
                sim.fine.sim;
                obstacle_id = obstacle_id,
                include_maxwell = include_maxwell,
                scale = scale,
                _reduce_comm = rcomm,
            )
        end
        z = _zero_force_from_state(sim.state)
        if rcomm !== nothing
            C = length(z)
            FT = eltype(z)
            return SVector{C, FT}(global_reduce(SVector{C, Float64}(z), +, rcomm))
        end
        return z
    end
    obs === nothing && return _zero_force_from_state(sim.state)
    return _compute_obstacle_force_bundle(sim, obs, obstacle_id, include_maxwell, scale, rcomm)
end

function _to_host_links(links::BoundaryLinkList{D, C, FT, Vector{Int}, Vector{FT}, Matrix{FT}}) where {D, C, FT}
    return links
end

function _to_host_links(links::BoundaryLinkList{D, C, FT}) where {D, C, FT}
    return BoundaryLinkList{D, C, FT, Vector{Int}, Vector{FT}, Matrix{FT}}(
        links.n_links,
        links.n_spatial,
        links.n_vel,
        Array(links.fluid_idx),
        Array(links.solid_idx),
        Array(links.upstream_idx),
        Array(links.upstream2_idx),
        Array(links.dir_i),
        Array(links.opp_i),
        Array(links.is_valid_up),
        Array(links.obstacle_id),
        Array(links.thermal_kind),
        Array(links.mag_kind),
        Array(links.hydro_kind),
        Array(links.q),
        Array(links.wall_T),
        Array(links.wall_rho),
        Array(links.wall_p),
        Array(links.cut_pos),
        Array(links.wall_normal),
        Array(links.wall_u),
        Array(links.wall_B),
    )
end

@inline function _zero_torque_from_state(::StateBundle{D, C, FT}) where {D, C, FT}
    D >= 2 || throw(ArgumentError("Torque is undefined for 1D geometry"))
    return D == 2 ? zero(FT) : zero(SVector{3, FT})
end

@inline function _single_obs_center(o, fallback::SVector{D, FT}) where {D, FT}
    return hasproperty(o, :center) ? SVector{D, FT}(getproperty(o, :center)) : fallback
end

@inline _tuple_obs_center(::Tuple{}, ::Int, ::Int, fallback::SVector{D, FT}) where {D, FT} = fallback

@inline function _tuple_obs_center(tup::Tuple, idx::Int, cur::Int, fallback::SVector{D, FT}) where {D, FT}
    cur == idx && return _single_obs_center(first(tup), fallback)
    return _tuple_obs_center(Base.tail(tup), idx, cur + 1, fallback)
end

function _compute_obstacle_torque_bundle(
        sim,
        obs::ObstacleBundle{D, C, FT},
        center,
        obstacle_id::Union{Nothing, Integer},
        include_maxwell::Bool,
        scale::Symbol,
        reduce_comm,
    ) where {D, C, FT}
    D >= 2 || throw(ArgumentError("Torque is undefined for 1D geometry"))
    _sync_force_halos!(sim)
    bnds = sim.dist === nothing ? sim.grid.bounds : sim.dist.partition.global_bounds
    fallback = SVector{D, FT}(ntuple(d -> FT(0.5) * (bnds[d][1] + bnds[d][2]), Val(D)))
    c_vec = if center !== nothing
        SVector{D, FT}(ntuple(d -> FT(center[d]), Val(D)))
    else
        target_c = obstacle_id === nothing ? 1 : Int(obstacle_id)
        _tuple_obs_center(obs.obstacles, target_c, 1, fallback)
    end

    f_h, _, rho_h, B_h, B0_h = _extract_active_host_arrays(sim)
    is_vec = ndims(f_h) == D + 2
    p_h = is_vec ? (sim.state.fields.p isa Array ? sim.state.fields.p : Array(sim.state.fields.p)) : FT[]
    cparams = sim.comp_params
    links_h = _to_host_links(obs.links_f)
    lat = sim.lattice
    mode_code = _mode_to_int(obs.mode)
    has_mhd = !isempty(B_h)
    split_b0 = !isempty(B0_h)
    inv_mu0 = sim.inv_mu0
    target_id = obstacle_id === nothing ? 0 : Int(obstacle_id)

    force_scale = _force_scale_factor(sim, scale, Val(D), FT)
    lever_scale = scale === :lattice ? (one(FT) / sim.grid.dx) : one(FT)

    if D == 2
        tau_z = zero(FT)
        @inbounds for l in 1:links_h.n_links
            if target_id == 0 || links_h.obstacle_id[l] == target_id
                Fl = if is_vec
                    _link_force_vectorial_lattice(
                        f_h, rho_h, p_h, B_h, B0_h, links_h, lat, cparams, inv_mu0, mode_code,
                        has_mhd, split_b0, include_maxwell, l,
                    )
                else
                    _link_force_lattice(
                        f_h, rho_h, B_h, B0_h, links_h, lat, inv_mu0, mode_code,
                        has_mhd, split_b0, include_maxwell, l,
                    )
                end
                rx = (links_h.cut_pos[l, 1] - c_vec[1]) * lever_scale
                ry = (links_h.cut_pos[l, 2] - c_vec[2]) * lever_scale
                tau_z += rx * Fl[2] - ry * Fl[1]
            end
        end
        tau_z_scaled = tau_z * force_scale
        if reduce_comm !== nothing
            tau_z_scaled = FT(global_reduce(Float64(tau_z_scaled), +, reduce_comm))
        end
        return tau_z_scaled
    else
        tau = zero(SVector{3, FT})
        @inbounds for l in 1:links_h.n_links
            if target_id == 0 || links_h.obstacle_id[l] == target_id
                Fl = if is_vec
                    _link_force_vectorial_lattice(
                        f_h, rho_h, p_h, B_h, B0_h, links_h, lat, cparams, inv_mu0, mode_code,
                        has_mhd, split_b0, include_maxwell, l,
                    )
                else
                    _link_force_lattice(
                        f_h, rho_h, B_h, B0_h, links_h, lat, inv_mu0, mode_code,
                        has_mhd, split_b0, include_maxwell, l,
                    )
                end
                rx = (links_h.cut_pos[l, 1] - c_vec[1]) * lever_scale
                ry = (links_h.cut_pos[l, 2] - c_vec[2]) * lever_scale
                rz = (links_h.cut_pos[l, 3] - c_vec[3]) * lever_scale
                fx = Fl[1]
                fy = Fl[2]
                fz = C >= 3 ? Fl[3] : zero(FT)
                tau += SVector{3, FT}(ry * fz - rz * fy, rz * fx - rx * fz, rx * fy - ry * fx)
            end
        end
        tau_scaled = tau * force_scale
        if reduce_comm !== nothing
            tau_scaled = SVector{3, FT}(global_reduce(SVector{3, Float64}(tau_scaled), +, reduce_comm))
        end
        return tau_scaled
    end
end

"""
    compute_obstacle_torque(sim, center=nothing; obstacle_id=nothing, include_maxwell=true, scale=:grid)

Compute hydrodynamic + magnetic torque around `center` (defaults to the referenced obstacle's
`center` when available, or grid center) at exact cut points `x_w = cut_pos[l]`.
Returns scalar torque `τ_z` in `D=2` and `SVector{3, FT}` in `D=3`.
"""
function compute_obstacle_torque(
        sim,
        center = nothing;
        obstacle_id::Union{Nothing, Integer} = nothing,
        include_maxwell::Bool = true,
        scale::Symbol = :grid,
        _reduce_comm = nothing,
    )
    rcomm = _reduce_comm === nothing ? (sim.dist === nothing ? nothing : sim.dist.comm) : _reduce_comm
    obs = sim.obstacles
    if obs === nothing && hasproperty(sim, :fine) && sim.fine !== nothing
        if hasproperty(sim.fine, :sim)
            return compute_obstacle_torque(
                sim.fine.sim,
                center;
                obstacle_id = obstacle_id,
                include_maxwell = include_maxwell,
                scale = scale,
                _reduce_comm = rcomm,
            )
        end
        z = _zero_torque_from_state(sim.state)
        if rcomm !== nothing
            if z isa SVector
                FT = eltype(z)
                return SVector{3, FT}(global_reduce(SVector{3, Float64}(z), +, rcomm))
            else
                FT = typeof(z)
                return FT(global_reduce(Float64(z), +, rcomm))
            end
        end
        return z
    end
    obs === nothing && return _zero_torque_from_state(sim.state)
    return _compute_obstacle_torque_bundle(sim, obs, center, obstacle_id, include_maxwell, scale, rcomm)
end

end # module Bouzidi
