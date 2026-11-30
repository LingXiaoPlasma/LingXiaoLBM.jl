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
        _launch_ka(_prolongate_pop_kernel!, backend, Val(D))(
            dst, f_old, c_new, alpha_t, h_f, N_f, h_c, starts, n_last, cf_mask; ndrange = grid_f.N_tot,
        )
        _sync_cpu_ka!(backend)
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
        _launch_ka(_prolongate_pop_iso_kernel!, backend, Val(D))(
            dst, f_old, c_rho, c_u, alpha_t, _gpu_lat(backend, lat), tau_f, F_f, use_force, h_f, N_f, h_c, starts, cf_mask;
            ndrange = grid_f.N_tot,
        )
        _sync_cpu_ka!(backend)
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
        _launch_ka(_prolongate_mag_kernel!, backend, Val(D))(
            dst, f_old, c_new, alpha_t, h_f, N_f, h_c, starts, n1, n2, cf_mask; ndrange = grid_f.N_tot,
        )
        _sync_cpu_ka!(backend)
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
    _launch_ka(_prolongate_scalar_kernel!, backend, Val(D))(
        dst, c_arr, alpha_t, h_f, N_f, h_c, starts, cf_mask; ndrange = grid_f.N_tot,
    )
    _sync_cpu_ka!(backend)
    return nothing
end

function _launch_prolongate_vec!(
        dst, c_arr, alpha_t::FT, grid_f::UniformGrid{D, FT}, h_c::Int, starts::NTuple{D, Int},
        n_c::Int, cf_mask::NTuple{6, Bool}, backend, use_ka::Bool,
    ) where {D, FT}
    length(dst) == 0 && return nothing
    h_f = grid_f.halo
    N_f = grid_f.N
    _launch_ka(_prolongate_vec_kernel!, backend, Val(D))(
        dst, c_arr, alpha_t, h_f, N_f, h_c, starts, n_c, cf_mask; ndrange = grid_f.N_tot,
    )
    _sync_cpu_ka!(backend)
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
