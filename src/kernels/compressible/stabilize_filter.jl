# ------------------------------------------------------------------------------
# Conservative Pass 2b telescoping fluid-fluid stabilization (for c_hyper > 0)
# ------------------------------------------------------------------------------
@inline _get_pop_q(arr, I::CartesianIndex{1}, q::Int) = @inbounds arr[I[1], q]
@inline _get_pop_q(arr, I::CartesianIndex{2}, q::Int) = @inbounds arr[I[1], I[2], q]
@inline _get_pop_q(arr, I::CartesianIndex{3}, q::Int) = @inbounds arr[I[1], I[2], I[3], q]

@inline _set_pop_q!(arr, I::CartesianIndex{1}, q::Int, v) = (@inbounds arr[I[1], q] = v; nothing)
@inline _set_pop_q!(arr, I::CartesianIndex{2}, q::Int, v) = (@inbounds arr[I[1], I[2], q] = v; nothing)
@inline _set_pop_q!(arr, I::CartesianIndex{3}, q::Int, v) = (@inbounds arr[I[1], I[2], I[3], q] = v; nothing)

@inline function _cell_stabilize!(
        f_dst,
        f_src,
        h_dst,
        h_src,
        sensor_arr,
        I::CartesianIndex{D},
        ir_bounds::NTuple{D, Tuple{Int, Int}},
        ::Val{Q},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor},
        solid_mask,
    ) where {D, Q, C, FT, HasMHD, SplitB0, HasGLM, HasSensor}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    s_c = HasSensor ? _read_scalar(sensor_arr, I) : zero(FT)
    c_base = FT(0.04) * cparams.c_hyper
    c_shock = FT(0.32) * cparams.c_hyper
    alphas = ntuple(
        (
            @inline function (dir)

                d = (dir + 1) >> 1
                side = isodd(dir) ? -1 : 1
                lo_d, hi_d = @inbounds ir_bounds[d]
                valid_bnd = side == -1 ? (@inbounds(I[d]) > lo_d) : (@inbounds(I[d]) < hi_d)
                valid_bnd || return zero(FT)
                Jn = _shift_axis_ci(I, d, side)
                if solid_mask !== nothing && @inbounds(solid_mask[Jn])
                    return zero(FT)
                end
                s_max = HasSensor ? max(s_c, _read_scalar(sensor_arr, Jn)) : zero(FT)
                return @_fma(c_shock, s_max, c_base)

            end
        ), Val(2 * D)
    )
    @inbounds for q in 1:Q
        fc = _get_pop_q(f_src, I, q)
        hc = _get_pop_q(h_src, I, q)
        df = zero(FT)
        dh = zero(FT)
        for d in 1:D
            alp_m = alphas[2 * d - 1]
            if alp_m > zero(FT)
                Jm = _shift_axis_ci(I, d, -1)
                df = @_fma(alp_m, _get_pop_q(f_src, Jm, q) - fc, df)
                dh = @_fma(alp_m, _get_pop_q(h_src, Jm, q) - hc, dh)
            end
            alp_p = alphas[2 * d]
            if alp_p > zero(FT)
                Jp = _shift_axis_ci(I, d, 1)
                df = @_fma(alp_p, _get_pop_q(f_src, Jp, q) - fc, df)
                dh = @_fma(alp_p, _get_pop_q(h_src, Jp, q) - hc, dh)
            end
        end
        _set_pop_q!(f_dst, I, q, fc + df)
        _set_pop_q!(h_dst, I, q, hc + dh)
    end
    return nothing
end

function compressible_stabilize_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        h_dst::Array{FT},
        h_src::Array{FT},
        sensor_arr::Array{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{1, Tuple{Int, Int}}} = nothing,
    ) where {Q, C, FT}
    xr = interior_range(grid, 1)
    ir_b = ir_bounds_override === nothing ? ((first(xr), last(xr)),) : ir_bounds_override
    bufs = (f_dst, f_src, h_dst, h_src, sensor_arr, solid_mask)
    cfg = (ir_b, Val(Q), cparams)
    @_cpu_batch for ix in xr
        _cell_stabilize!(
            bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
            CartesianIndex(ix), cfg[1], cfg[2], cfg[3], bufs[6],
        )
    end
    return nothing
end

function compressible_stabilize_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        h_dst::Array{FT},
        h_src::Array{FT},
        sensor_arr::Array{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{2, Tuple{Int, Int}}} = nothing,
    ) where {Q, C, FT}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    ir_b = ir_bounds_override === nothing ? ((first(xr), last(xr)), (first(yr), last(yr))) : ir_bounds_override
    bufs = (f_dst, f_src, h_dst, h_src, sensor_arr, solid_mask)
    cfg = (ir_b, Val(Q), cparams)
    @_cpu_batch for iy in yr
        for ix in xr
            _cell_stabilize!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
                CartesianIndex(ix, iy), cfg[1], cfg[2], cfg[3], bufs[6],
            )
        end
    end
    return nothing
end

function compressible_stabilize_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        h_dst::Array{FT},
        h_src::Array{FT},
        sensor_arr::Array{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{3, Tuple{Int, Int}}} = nothing,
    ) where {Q, C, FT}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    zr = interior_range(grid, 3)
    ir_b = ir_bounds_override === nothing ?
        ((first(xr), last(xr)), (first(yr), last(yr)), (first(zr), last(zr))) :
        ir_bounds_override
    Ny = grid.N[2]
    nyz = Ny * grid.N[3]
    h = grid.halo
    bufs = (f_dst, f_src, h_dst, h_src, sensor_arr, solid_mask)
    cfg = (ir_b, Val(Q), cparams)
    @_cpu_batch for lin_yz in 1:nyz
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            _cell_stabilize!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5],
                CartesianIndex(ix, iy, iz), cfg[1], cfg[2], cfg[3], bufs[6],
            )
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Conservative Pass 2b discontinuity-gated 1-hop population filter (c_filter > 0)
# ------------------------------------------------------------------------------
@inline _get_mag_q(arr, I::CartesianIndex{1}, k::Int, a::Int) = @inbounds arr[I[1], k, a]
@inline _set_mag_q!(arr, I::CartesianIndex{1}, k::Int, a::Int, v) = (@inbounds arr[I[1], k, a] = v; nothing)

@inline function _filter_pop_axis!(
        dst,
        src,
        I::CartesianIndex{D},
        alps,
        ::Val{Q},
        ::Type{FT},
    ) where {D, Q, FT}
    @inbounds for q in 1:Q
        vc_q = _get_pop_q(src, I, q)
        dv = zero(FT)
        for d in 1:D
            alp_m = alps[2 * d - 1]
            if alp_m > zero(FT)
                Jm = _shift_axis_ci(I, d, -1)
                dv = @_fma(alp_m, _get_pop_q(src, Jm, q) - vc_q, dv)
            end
            alp_p = alps[2 * d]
            if alp_p > zero(FT)
                Jp = _shift_axis_ci(I, d, 1)
                dv = @_fma(alp_p, _get_pop_q(src, Jp, q) - vc_q, dv)
            end
        end
        _set_pop_q!(dst, I, q, vc_q + dv)
    end
    return nothing
end

@inline _filter_mag_1d!(
    g_dst, g_src, I::CartesianIndex{D}, alps, ::Val{Qm}, ::Val{C_mag}
) where {D, Qm, C_mag} = nothing

@inline function _filter_mag_1d!(
        g_dst,
        g_src,
        I::CartesianIndex{1},
        alps::NTuple{2, FT},
        ::Val{Qm},
        ::Val{C_mag},
    ) where {Qm, C_mag, FT}
    alp_m, alp_p = alps[1], alps[2]
    Im = _shift_axis_ci(I, 1, -1)
    Ip = _shift_axis_ci(I, 1, 1)
    @inbounds for a in 1:C_mag, k in 1:Qm
        gc = _get_mag_q(g_src, I, k, a)
        dg = zero(FT)
        if alp_m > zero(FT)
            dg = @_fma(alp_m, _get_mag_q(g_src, Im, k, a) - gc, dg)
        end
        if alp_p > zero(FT)
            dg = @_fma(alp_p, _get_mag_q(g_src, Ip, k, a) - gc, dg)
        end
        _set_mag_q!(g_dst, I, k, a, gc + dg)
    end
    return nothing
end

@inline function _cell_filter!(
        f_dst,
        f_src,
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        h_dst,
        h_src,
        g_dst,
        g_src,
        filt_arr,
        I::CartesianIndex{D},
        ir_bounds::NTuple{D, Tuple{Int, Int}},
        ::Val{Q},
        ::Val{Qt},
        ::Val{Qm},
        ::Val{C},
        ::CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM},
        solid_mask,
    ) where {D, Q, Qt, Qm, C, FT, HasMHD, SplitB0, HasGLM}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    w_c = _read_scalar(filt_arr, I)
    alps = ntuple(
        (
            @inline function (dir)

                d = (dir + 1) >> 1
                side = isodd(dir) ? -1 : 1
                lo_d, hi_d = @inbounds ir_bounds[d]
                valid_bnd = side == -1 ? (@inbounds(I[d]) > lo_d) : (@inbounds(I[d]) < hi_d)
                valid_bnd || return zero(FT)
                Jn = _shift_axis_ci(I, d, side)
                if solid_mask !== nothing && @inbounds(solid_mask[Jn])
                    return zero(FT)
                end
                return max(w_c, _read_scalar(filt_arr, Jn))

            end
        ), Val(2 * D)
    )
    _filter_pop_axis!(f_dst, f_src, I, alps, Val(Q), FT)
    _filter_pop_axis!(h_dst, h_src, I, alps, Val(Q), FT)
    if C - D >= 1 && phi1_dst !== nothing && phi1_src !== nothing
        _filter_pop_axis!(phi1_dst, phi1_src, I, alps, Val(Qt), FT)
    end
    if C - D >= 2 && phi2_dst !== nothing && phi2_src !== nothing
        _filter_pop_axis!(phi2_dst, phi2_src, I, alps, Val(Qt), FT)
    end
    if D == 1 && HasMHD && g_dst !== nothing && g_src !== nothing
        _filter_mag_1d!(g_dst, g_src, I, alps, Val(Qm), Val(HasGLM ? C + 1 : C))
    end
    return nothing
end

function compressible_filter_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        h_dst::Array{FT},
        h_src::Array{FT},
        g_dst,
        g_src,
        filt_arr::Array{FT},
        grid::UniformGrid{1, FT},
        ::VelocitySet{1, Q, FT},
        ::VelocitySet{1, Qt, FT},
        ::VelocitySet{1, Qm, FT},
        cparams::CompressibleParams{1, C, FT},
        ::Val{C},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{1, Tuple{Int, Int}}} = nothing,
    ) where {Q, Qt, Qm, C, FT}
    xr = interior_range(grid, 1)
    ir_b = ir_bounds_override === nothing ? ((first(xr), last(xr)),) : ir_bounds_override
    bufs = (f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, g_dst, g_src, filt_arr, solid_mask)
    cfg = (ir_b, Val(Q), Val(Qt), Val(Qm), Val(C), cparams)
    @_cpu_batch for ix in xr
        _cell_filter!(
            bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
            bufs[7], bufs[8], bufs[9], bufs[10], bufs[11],
            CartesianIndex(ix), cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[6], bufs[12],
        )
    end
    return nothing
end

function compressible_filter_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        h_dst::Array{FT},
        h_src::Array{FT},
        g_dst,
        g_src,
        filt_arr::Array{FT},
        grid::UniformGrid{2, FT},
        ::VelocitySet{2, Q, FT},
        ::VelocitySet{2, Qt, FT},
        ::VelocitySet{2, Qm, FT},
        cparams::CompressibleParams{2, C, FT},
        ::Val{C},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{2, Tuple{Int, Int}}} = nothing,
    ) where {Q, Qt, Qm, C, FT}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    ir_b = ir_bounds_override === nothing ? ((first(xr), last(xr)), (first(yr), last(yr))) : ir_bounds_override
    bufs = (f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, g_dst, g_src, filt_arr, solid_mask)
    cfg = (ir_b, Val(Q), Val(Qt), Val(Qm), Val(C), cparams)
    @_cpu_batch for iy in yr
        for ix in xr
            _cell_filter!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
                bufs[7], bufs[8], bufs[9], bufs[10], bufs[11],
                CartesianIndex(ix, iy), cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[6], bufs[12],
            )
        end
    end
    return nothing
end

function compressible_filter_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        h_dst::Array{FT},
        h_src::Array{FT},
        g_dst,
        g_src,
        filt_arr::Array{FT},
        grid::UniformGrid{3, FT},
        ::VelocitySet{3, Q, FT},
        ::VelocitySet{3, Qt, FT},
        ::VelocitySet{3, Qm, FT},
        cparams::CompressibleParams{3, C, FT},
        ::Val{C},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{3, Tuple{Int, Int}}} = nothing,
    ) where {Q, Qt, Qm, C, FT}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    zr = interior_range(grid, 3)
    ir_b = ir_bounds_override === nothing ?
        ((first(xr), last(xr)), (first(yr), last(yr)), (first(zr), last(zr))) :
        ir_bounds_override
    Ny = grid.N[2]
    nyz = Ny * grid.N[3]
    h = grid.halo
    bufs = (f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, g_dst, g_src, filt_arr, solid_mask)
    cfg = (ir_b, Val(Q), Val(Qt), Val(Qm), Val(C), cparams)
    @_cpu_batch for lin_yz in 1:nyz
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            _cell_filter!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
                bufs[7], bufs[8], bufs[9], bufs[10], bufs[11],
                CartesianIndex(ix, iy, iz), cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[6], bufs[12],
            )
        end
    end
    return nothing
end
