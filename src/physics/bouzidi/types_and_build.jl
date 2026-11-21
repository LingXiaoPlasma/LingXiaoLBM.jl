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
