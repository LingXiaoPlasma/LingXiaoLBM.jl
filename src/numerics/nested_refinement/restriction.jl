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
        _launch_ka(_restrict_pop_kernel!, backend, Val(D))(
            c_arr, f_arr, h_c, h_f, starts, n_last; ndrange = spans,
        )
        _sync_cpu_ka!(backend)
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
        _launch_ka(_restrict_pop_iso_kernel!, backend, Val(D))(
            c_arr, c_rho, c_u, _gpu_lat(backend, lat), tau_c, F_c, use_force, h_c, starts; ndrange = spans,
        )
        _sync_cpu_ka!(backend)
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
        _launch_ka(_restrict_mag_kernel!, backend, Val(D))(
            c_arr, f_arr, h_c, h_f, starts, n1, n2; ndrange = spans,
        )
        _sync_cpu_ka!(backend)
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
        _launch_ka(_restrict_fields_kernel!, be, Val(D))(
            cf.rho, cf.u, cf.p, cf.T, cf.E_tot, cf.B, cf.B0, cf.psi,
            ff.rho, ff.u, ff.p, ff.T, ff.E_tot, ff.B, ff.psi,
            is_comp, has_mhd, split_b0, has_psi, gamma, inv_R, inv_mu0, p_floor,
            h_c, h_f, starts, vc; ndrange = spans,
        )
        _sync_cpu_ka!(be)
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
