# ------------------------------------------------------------------------------
# Vectorial Jin-Xin / Bouchut Distribution Boundary Conditions
# ------------------------------------------------------------------------------
@inline function _vec_eq_cell(
        lat::VelocitySet{D, Q, FT},
        rho::FT,
        u::SVector{C, FT},
        p::FT,
        B_evol::SVector{C, FT},
        B0_vec::SVector{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    U, F = vectorial_state_and_flux(
        rho, u, p, B_evol, B0_vec, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
        cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
    )
    return SMatrix{Q, C + 2, FT, Q * (C + 2)}(
        ntuple(Val(Q * (C + 2))) do idx
            q = mod1(idx, Q)
            m = fld1(idx, Q)
            equilibrium_vectorial(lat, q, m, U, F)
        end,
    )
end

@inline function _cell_vectorial_wall_bc!(
        f_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        bc::WallBounceDomainBC,
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        axis::Int,
        inward_sign::Int,
        vc::Val{C},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    rho_b = max(_get_rho(rho_arr, I_b), cparams.rho_floor)
    p_b = max(_get_rho(p_arr, I_b), cparams.p_floor)
    is_iso = bc isa ThermalWallBoundary && !bc.adiabatic
    rho_w = is_iso ? max(p_b / (cparams.R_gas * bc.T_wall), cparams.rho_floor) : rho_b
    u_w = bc.u_wall
    u_w_tilde = u_w - cparams.U0_ft
    B_evol_b = HasMHD ? _read_u_vec(B_arr, I_b, vc) : zero(SVector{C, FT})
    B0_b = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, I_b, vc) : zero(SVector{C, FT})
    B_tot_b = (HasMHD && SplitB0) ? (B_evol_b + B0_b) : B_evol_b
    m_Bw = rho_w * u_w
    E_w = is_iso ? vectorial_total_energy(
            rho_w, u_w, p_b, B_evol_b, B_tot_b, cparams.gamma, cparams.inv_mu0, zero(FT), Val(HasMHD),
        ) : zero(FT)

    q_E_wall = zero(FT)
    if !is_iso
        w_sq = zero(FT)
        @inbounds for a in 1:C
            w_sq = @_fma(u_w[a], u_w[a], w_sq)
        end
        if w_sq > zero(FT)
            I_2 = _adj_interior_ci(I_b, axis, inward_sign)
            u_b = _read_u_vec(u_arr, I_b, vc)
            u_2 = _read_u_vec(u_arr, I_2, vc)
            mu_w = cparams.constant_transport ? cparams.mu_0_visc : p_b * (cparams.tau_f - FT(0.5))
            @inbounds for a in 1:C
                du_da = FT(inward_sign) * (FT(3) * u_b[a] - (FT(1) / FT(3)) * u_2[a] - (FT(8) / FT(3)) * u_w[a])
                tau_na = (a == axis) ? (FT(4) / FT(3)) * mu_w * du_da : mu_w * du_da
                q_E_wall -= u_w[a] * tau_na
            end
        end
    end

    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            I_g = _shift_ci(I_b, lat, q)
            oq = lat.opp[q]
            c_dot_uw = zero(FT)
            for d in 1:D
                c_dot_uw = @_fma(FT(lat.c[d, q]), u_w_tilde[d], c_dot_uw)
            end
            mass_val = @_fma(FT(2) * lat.w[q] * lat.inv_cs2 * rho_w, c_dot_uw, _get_mag(f_src, I_b, oq, 1))
            _set_mag!(f_src, I_g, q, 1, mass_val)
            two_w = FT(2) * lat.w[q]
            for a in 1:C
                _set_mag!(f_src, I_g, q, 1 + a, @_fma(two_w, m_Bw[a], -_get_mag(f_src, I_b, oq, 1 + a)))
            end
            e_val = if is_iso
                @_fma(two_w, E_w, -_get_mag(f_src, I_b, oq, C + 2))
            else
                @_fma(two_w * lat.inv_cs2 * FT(lat.c[axis, q]), q_E_wall, _get_mag(f_src, I_b, oq, C + 2))
            end
            _set_mag!(f_src, I_g, q, C + 2, e_val)
        end
    end
    return nothing
end

@inline function _direct_vec_free_slip_cell!(
        f_src,
        I_g::CartesianIndex{D},
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        axis::Int,
        inward_sign::Int,
        ::Val{C},
    ) where {D, Q, C, FT}
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            rk = refl[q]
            for m in 1:(C + 2)
                val = (m == 1 + axis) ? -_get_mag(f_src, I_b, rk, m) : _get_mag(f_src, I_b, rk, m)
                _set_mag!(f_src, I_g, q, m, val)
            end
        end
    end
    return nothing
end

@inline function _cell_vec_reg_bc!(
        f_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        spec,
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        axis::Int,
        inward_sign::Int,
        t1::Int,
        t2::Int,
        vc::Val{C},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    rho_b = max(_get_rho(rho_arr, I_b), cparams.rho_floor)
    u_b = _read_u_vec(u_arr, I_b, vc)
    p_b = max(_get_rho(p_arr, I_b), cparams.p_floor)
    B_evol_b = HasMHD ? _read_u_vec(B_arr, I_b, vc) : zero(SVector{C, FT})
    B0_b = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, I_b, vc) : zero(SVector{C, FT})

    rho_t, u_t, p_t = if spec isa RegularizedOutflowBoundary
        rho_out = FT(spec.rho_out)
        p_out = max(rho_out * p_b / rho_b, cparams.p_floor)
        u_out = spec.extrapolate_tangential ? u_b :
            SVector{C, FT}(ntuple(a -> a == axis ? @inbounds(u_b[a]) : zero(FT), vc))
        (rho_out, u_out, p_out)
    else
        u_in = _inflow_vec(spec, t1, t2, vc, FT)
        (rho_b, u_in, p_b)
    end

    U_t, F_t = vectorial_state_and_flux(
        rho_t, u_t, p_t, B_evol_b, B0_b, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
        cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
    )
    U_b, F_b = vectorial_state_and_flux(
        rho_b, u_b, p_b, B_evol_b, B0_b, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
        cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
    )
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            I_g = _shift_ci(I_b, lat, q)
            for m in 1:(C + 2)
                eq_t = equilibrium_vectorial(lat, q, m, U_t, F_t)
                eq_b = equilibrium_vectorial(lat, q, m, U_b, F_b)
                _set_mag!(f_src, I_g, q, m, eq_t + (_get_mag(f_src, I_b, q, m) - eq_b))
            end
        end
    end
    return nothing
end

@inline function _sponge_vec_cell!(
        f_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        axis::Int,
        outward_sign::Int,
        s::FT,
        vc::Val{C},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    rho_loc = max(_get_rho(rho_arr, I), cparams.rho_floor)
    u_loc = _read_u_vec(u_arr, I, vc)
    p_loc = max(_get_rho(p_arr, I), cparams.p_floor)
    B_evol = HasMHD ? _read_u_vec(B_arr, I, vc) : zero(SVector{C, FT})
    B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, I, vc) : zero(SVector{C, FT})
    u_clamped = SVector{C, FT}(
        ntuple(vc) do a
            a == axis ? FT(outward_sign) * max(FT(outward_sign) * @inbounds(u_loc[a]), zero(FT)) : @inbounds(u_loc[a])
        end,
    )
    U, F = vectorial_state_and_flux(
        rho_loc, u_clamped, p_loc, B_evol, B0_vec, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
        cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
    )
    one_m_s = one(FT) - s
    @inbounds for m in 1:(C + 2), q in 1:Q
        f_eq = equilibrium_vectorial(lat, q, m, U, F)
        _set_mag!(f_src, I, q, m, @_fma(one_m_s, _get_mag(f_src, I, q, m), s * f_eq))
    end
    return nothing
end

@kernel function _vec_wall_1d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{1, Q, FT}, bc, cparams::CompressibleParams{1, C, FT}, k_b::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_vectorial_wall_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_b), lat, bc, cparams, 1, inward_sign, vc)
    end
end
@kernel function _vec_wall_2d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{2, Q, FT}, bc, cparams::CompressibleParams{2, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    _cell_vectorial_wall_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_2d(axis, k_b, h + kt), lat, bc, cparams, axis, inward_sign, vc)
end
@kernel function _vec_wall_3d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{3, Q, FT}, bc, cparams::CompressibleParams{3, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    _cell_vectorial_wall_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_3d(axis, k_b, h + k1, h + k2), lat, bc, cparams, axis, inward_sign, vc)
end

@kernel function _vec_fs_1d_kernel!(f_src, lat::VelocitySet{1, Q, FT}, refl::SVector{Q, Int}, k_g::Int, k_b::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _direct_vec_free_slip_cell!(f_src, CartesianIndex(k_g), CartesianIndex(k_b), lat, refl, 1, inward_sign, vc)
    end
end
@kernel function _vec_fs_2d_kernel!(f_src, lat::VelocitySet{2, Q, FT}, refl::SVector{Q, Int}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _direct_vec_free_slip_cell!(f_src, _make_ci_2d(axis, k_g, kt), _make_ci_2d(axis, k_b, kt), lat, refl, axis, inward_sign, vc)
end
@kernel function _vec_fs_3d_kernel!(f_src, lat::VelocitySet{3, Q, FT}, refl::SVector{Q, Int}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _direct_vec_free_slip_cell!(f_src, _make_ci_3d(axis, k_g, k1, k2), _make_ci_3d(axis, k_b, k1, k2), lat, refl, axis, inward_sign, vc)
end

@kernel function _vec_reg_1d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{1, Q, FT}, spec, cparams::CompressibleParams{1, C, FT}, k_b::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_vec_reg_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_b), lat, spec, cparams, 1, inward_sign, 1, 1, vc)
    end
end
@kernel function _vec_reg_2d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{2, Q, FT}, spec, cparams::CompressibleParams{2, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    _cell_vec_reg_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_2d(axis, k_b, h + kt), lat, spec, cparams, axis, inward_sign, kt, 1, vc)
end
@kernel function _vec_reg_3d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{3, Q, FT}, spec, cparams::CompressibleParams{3, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    _cell_vec_reg_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_3d(axis, k_b, h + k1, h + k2), lat, spec, cparams, axis, inward_sign, k1, k2, vc)
end

@kernel function _vec_split_super_1d_kernel!(f_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT}, lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT}, k0::Int, vc::Val{C}) where {Q, C, FT}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    B0_vec = _read_u_vec(B0_arr, Ig, vc)
    _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, B0_vec, cparams))
end
@kernel function _vec_split_super_2d_kernel!(f_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT}, lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {Q, C, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, B0_vec, cparams))
    end
end
@kernel function _vec_split_super_3d_kernel!(f_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT}, lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, B0_vec, cparams))
    end
end

@kernel function _sponge_vec_1d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT}, k_edge::Int, step_in::Int, outward_sign::Int, W::Int, sigma::FT, vc::Val{C}) where {Q, C, FT}
    idx = @index(Global, Linear)
    dist = idx - 1
    inv_W = one(FT) / FT(W)
    s = sigma * ((FT(W - dist) * inv_W)^2)
    _sponge_vec_cell!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_edge + step_in * dist), lat, cparams, 1, outward_sign, s, vc)
end
@kernel function _sponge_vec_2d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT}, sigma::FT, cfg::NTuple{6, Int}, vc::Val{C}) where {Q, C, FT}
    kt = @index(Global, Linear)
    h, axis, outward_sign, k_edge, step_in, W = cfg
    inv_W = one(FT) / FT(W)
    for dist in 0:(W - 1)
        s = sigma * ((FT(W - dist) * inv_W)^2)
        _sponge_vec_cell!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_2d(axis, k_edge + step_in * dist, h + kt), lat, cparams, axis, outward_sign, s, vc)
    end
end
@kernel function _sponge_vec_3d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT}, sigma::FT, cfg::NTuple{6, Int}, vc::Val{C}) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    h, axis, outward_sign, k_edge, step_in, W = cfg
    inv_W = one(FT) / FT(W)
    for dist in 0:(W - 1)
        s = sigma * ((FT(W - dist) * inv_W)^2)
        _sponge_vec_cell!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_3d(axis, k_edge + step_in * dist, h + k1, h + k2), lat, cparams, axis, outward_sign, s, vc)
    end
end

@inline _apply_face_vec_bc!(::PeriodicBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, axis::Int, side::Int, vc, backend, use_ka::Bool) = nothing
@inline _apply_face_vec_bc!(::InternalRankBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, axis::Int, side::Int, vc, backend, use_ka::Bool) = nothing

function _apply_face_vec_bc!(
        bc::WallBounceDomainBC, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    if !use_ka && backend isa CPU && f_src isa Array
        _cell_vectorial_wall_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_b), lat, bc, cparams, 1, inward, vc)
    else
        k = _vec_wall_1d_kernel!(backend)
        k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, bc, cparams, k_b, inward, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::WallBounceDomainBC, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    if !use_ka && backend isa CPU && f_src isa Array
        args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, bc, cparams, h, k_b, axis, inward)
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(args[12], args[11], args[10] + kt)
            _cell_vectorial_wall_bc!(args[1], args[2], args[3], args[4], args[5], args[6], I_b, args[7], args[8], args[9], args[12], args[13], vc)
        end
    else
        k = _launch_ka(_vec_wall_2d_kernel!, backend, Val(1))
        k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, bc, cparams, h, N_ax, axis, side, inward, vc; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::WallBounceDomainBC, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    if !use_ka && backend isa CPU && f_src isa Array
        args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, bc, cparams, h, k_b, axis, inward, N1)
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, args[14])
            k2 = fld1(lin, args[14])
            I_b = _make_ci_3d(args[12], args[11], args[10] + k1, args[10] + k2)
            _cell_vectorial_wall_bc!(args[1], args[2], args[3], args[4], args[5], args[6], I_b, args[7], args[8], args[9], args[12], args[13], vc)
        end
    else
        k = _launch_ka(_vec_wall_3d_kernel!, backend, Val(2))
        k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, bc, cparams, h, N_ax, axis, side, inward, vc; ndrange = (N1, N2))
    end
    return nothing
end

function _apply_face_vec_bc!(
        ::FreeSlipBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    k_g = side == 1 ? h : (h + grid.N[1] + 1)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, 1)
    if !use_ka && backend isa CPU && f_src isa Array
        _direct_vec_free_slip_cell!(f_src, CartesianIndex(k_g), CartesianIndex(k_b), lat, refl, 1, inward, vc)
    else
        k = _vec_fs_1d_kernel!(backend)
        k(f_src, lat, refl, k_g, k_b, inward, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        ::FreeSlipBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, axis)
    if !use_ka && backend isa CPU && f_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            _direct_vec_free_slip_cell!(f_src, _make_ci_2d(axis, k_g, kt), _make_ci_2d(axis, k_b, kt), lat, refl, axis, inward, vc)
        end
    else
        k = _launch_ka(_vec_fs_2d_kernel!, backend, Val(1))
        k(f_src, lat, refl, h, N_ax, axis, side, inward, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        ::FreeSlipBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, axis)
    if !use_ka && backend isa CPU && f_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            _direct_vec_free_slip_cell!(f_src, _make_ci_3d(axis, k_g, k1, k2), _make_ci_3d(axis, k_b, k1, k2), lat, refl, axis, inward, vc)
        end
    else
        k = _launch_ka(_vec_fs_3d_kernel!, backend, Val(2))
        k(f_src, lat, refl, h, N_ax, axis, side, inward, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    spec = bc isa RegularizedInflowBoundary ? bc.profile : bc
    if !use_ka && backend isa CPU && f_src isa Array
        _cell_vec_reg_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_b), lat, spec, cparams, 1, inward, 1, 1, vc)
    else
        k = _vec_reg_1d_kernel!(backend)
        k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, spec, cparams, k_b, inward, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    spec = bc isa RegularizedInflowBoundary ? bc.profile : bc
    if !use_ka && backend isa CPU && f_src isa Array
        args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, spec, cparams, h, k_b, axis, inward)
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(args[12], args[11], args[10] + kt)
            _cell_vec_reg_bc!(args[1], args[2], args[3], args[4], args[5], args[6], I_b, args[7], args[8], args[9], args[12], args[13], kt, 1, vc)
        end
    else
        k = _launch_ka(_vec_reg_2d_kernel!, backend, Val(1))
        k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, spec, cparams, h, N_ax, axis, side, inward, vc; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    spec = bc isa RegularizedInflowBoundary ? bc.profile : bc
    if !use_ka && backend isa CPU && f_src isa Array
        args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, spec, cparams, h, k_b, axis, inward, N1)
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, args[14])
            k2 = fld1(lin, args[14])
            I_b = _make_ci_3d(args[12], args[11], args[10] + k1, args[10] + k2)
            _cell_vec_reg_bc!(args[1], args[2], args[3], args[4], args[5], args[6], I_b, args[7], args[8], args[9], args[12], args[13], k1, k2, vc)
        end
    else
        k = _launch_ka(_vec_reg_3d_kernel!, backend, Val(2))
        k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, spec, cparams, h, N_ax, axis, side, inward, vc; ndrange = (N1, N2))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::SupersonicInflowBoundary{C, FT}, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    if HasMHD && SplitB0
        if !use_ka && backend isa CPU && f_src isa Array
            for g in 1:h
                Ig = CartesianIndex(k0 + g)
                B0_vec = _read_u_vec(B0_arr, Ig, vc)
                _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, B0_vec, cparams))
            end
        else
            k = _vec_split_super_1d_kernel!(backend)
            k(f_src, B0_arr, bc, lat, cparams, k0, vc; ndrange = (h,))
        end
    else
        f_mat = _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, zero(SVector{C, FT}), cparams)
        if !use_ka && backend isa CPU && f_src isa Array
            for g in 1:h
                _write_mag_eq_cell!(f_src, CartesianIndex(k0 + g), f_mat)
            end
        else
            k = _const_mag_1d_kernel!(backend)
            k(f_src, f_mat, k0; ndrange = (h,))
        end
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::SupersonicInflowBoundary{C, FT}, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    if HasMHD && SplitB0
        if !use_ka && backend isa CPU && f_src isa Array
            args = (f_src, B0_arr, bc, lat, cparams, h, k0, axis)
            @_cpu_batch for kt in 1:Nt_tot
                for g in 1:args[6]
                    Ig = _make_ci_2d(args[8], args[7] + g, kt)
                    B0_vec = _read_u_vec(args[2], Ig, vc)
                    _write_mag_eq_cell!(args[1], Ig, _vec_eq_cell(args[4], FT(args[3].rho_in), args[3].u_in, FT(args[3].p_in), args[3].B_in, B0_vec, args[5]))
                end
            end
        else
            k = _launch_ka(_vec_split_super_2d_kernel!, backend, Val(1))
            k(f_src, B0_arr, bc, lat, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
        end
    else
        f_mat = _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, zero(SVector{C, FT}), cparams)
        if !use_ka && backend isa CPU && f_src isa Array
            @_cpu_batch for kt in 1:Nt_tot
                for g in 1:h
                    _write_mag_eq_cell!(f_src, _make_ci_2d(axis, k0 + g, kt), f_mat)
                end
            end
        else
            k = _launch_ka(_const_mag_2d_kernel!, backend, Val(1))
            k(f_src, f_mat, h, N_ax, axis, side; ndrange = (Nt_tot,))
        end
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::SupersonicInflowBoundary{C, FT}, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    if HasMHD && SplitB0
        if !use_ka && backend isa CPU && f_src isa Array
            args = (f_src, B0_arr, bc, lat, cparams, h, k0, axis, N1_tot)
            @_cpu_batch for lin in 1:(N1_tot * N2_tot)
                k1 = mod1(lin, args[9])
                k2 = fld1(lin, args[9])
                for g in 1:args[6]
                    Ig = _make_ci_3d(args[8], args[7] + g, k1, k2)
                    B0_vec = _read_u_vec(args[2], Ig, vc)
                    _write_mag_eq_cell!(args[1], Ig, _vec_eq_cell(args[4], FT(args[3].rho_in), args[3].u_in, FT(args[3].p_in), args[3].B_in, B0_vec, args[5]))
                end
            end
        else
            k = _launch_ka(_vec_split_super_3d_kernel!, backend, Val(2))
            k(f_src, B0_arr, bc, lat, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
        end
    else
        f_mat = _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, zero(SVector{C, FT}), cparams)
        if !use_ka && backend isa CPU && f_src isa Array
            @_cpu_batch for lin in 1:(N1_tot * N2_tot)
                k1 = mod1(lin, N1_tot)
                k2 = fld1(lin, N1_tot)
                for g in 1:h
                    _write_mag_eq_cell!(f_src, _make_ci_3d(axis, k0 + g, k1, k2), f_mat)
                end
            end
        else
            k = _launch_ka(_const_mag_3d_kernel!, backend, Val(2))
            k(f_src, f_mat, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
        end
    end
    return nothing
end

@inline function _extrap_split_vec_cell!(
        f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT}, cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        vc::Val{C},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    rho_b = max(_get_rho(rho_arr, I_b), cparams.rho_floor)
    u_b = _read_u_vec(u_arr, I_b, vc)
    p_b = max(_get_rho(p_arr, I_b), cparams.p_floor)
    B1_b = _read_u_vec(B_arr, I_b, vc)
    B0_b = _read_u_vec(B0_arr, I_b, vc)
    B0_g = _read_u_vec(B0_arr, I_g, vc)
    B1_g = B1_b + B0_b - B0_g
    U_b, F_b = vectorial_state_and_flux(
        rho_b, u_b, p_b, B1_b, B0_b, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
        cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
    )
    U_g, F_g = vectorial_state_and_flux(
        rho_b, u_b, p_b, B1_g, B0_g, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
        cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
    )
    @inbounds for m in 1:(C + 2), q in 1:Q
        eq_b = equilibrium_vectorial(lat, q, m, U_b, F_b)
        eq_g = equilibrium_vectorial(lat, q, m, U_g, F_g)
        _set_mag!(f_src, I_g, q, m, eq_g + (_get_mag(f_src, I_b, q, m) - eq_b))
    end
    return nothing
end

@kernel function _extrap_split_vec_1d_kernel!(
        f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr),
        lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT}, k_b::Int, k0::Int, vc::Val{C},
    ) where {Q, C, FT}
    g = @index(Global, Linear)
    _extrap_split_vec_cell!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k0 + g), CartesianIndex(k_b), lat, cparams, vc)
end

@kernel function _extrap_split_vec_2d_kernel!(
        f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr),
        lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, kt)
    @inbounds for g in 1:h
        _extrap_split_vec_cell!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_2d(axis, k0 + g, kt), I_b, lat, cparams, vc)
    end
end

@kernel function _extrap_split_vec_3d_kernel!(
        f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr),
        lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, k1, k2)
    @inbounds for g in 1:h
        _extrap_split_vec_cell!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_3d(axis, k0 + g, k1, k2), I_b, lat, cparams, vc)
    end
end

function _apply_face_vec_bc!(
        bc::ExtrapolationOutflowBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    Nx = grid.N[1]
    if bc.sponge_width > 0 && bc.sigma_sponge > zero(FT)
        W = min(bc.sponge_width, Nx)
        k_edge = side == 1 ? (h + 1) : (h + Nx)
        step_in = side == 1 ? 1 : -1
        outward_sign = side == 1 ? -1 : 1
        sigma = FT(bc.sigma_sponge)
        if W > 0
            if !use_ka && backend isa CPU && f_src isa Array
                inv_W = one(FT) / FT(W)
                for dist in 0:(W - 1)
                    s = sigma * ((FT(W - dist) * inv_W)^2)
                    _sponge_vec_cell!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_edge + step_in * dist), lat, cparams, 1, outward_sign, s, vc)
                end
            else
                ks = _sponge_vec_1d_kernel!(backend)
                ks(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, k_edge, step_in, outward_sign, W, sigma, vc; ndrange = (W,))
            end
        end
    end
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k0 = side == 1 ? 0 : (h + Nx)
    if HasMHD && SplitB0 && bc.extrapolate_total_B
        if !use_ka && backend isa CPU && f_src isa Array
            I_b = CartesianIndex(k_b)
            for g in 1:h
                _extrap_split_vec_cell!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k0 + g), I_b, lat, cparams, vc)
            end
        else
            k = _extrap_split_vec_1d_kernel!(backend)
            k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, k_b, k0, vc; ndrange = (h,))
        end
    elseif !use_ka && backend isa CPU && f_src isa Array
        I_b = CartesianIndex(k_b)
        for g in 1:h
            _copy_mag_cell!(f_src, CartesianIndex(k0 + g), I_b, Q, C + 2)
        end
    else
        k = _extrap_mag_1d_kernel!(backend)
        k(f_src, Q, C + 2, k_b, k0; ndrange = (h,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::ExtrapolationOutflowBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    if bc.sponge_width > 0 && bc.sigma_sponge > zero(FT)
        W = min(bc.sponge_width, N_ax)
        Nt = grid.N[t_ax]
        k_edge = side == 1 ? (h + 1) : (h + N_ax)
        step_in = side == 1 ? 1 : -1
        outward_sign = side == 1 ? -1 : 1
        sigma = FT(bc.sigma_sponge)
        cfg = (h, axis, outward_sign, k_edge, step_in, W)
        if W > 0
            if !use_ka && backend isa CPU && f_src isa Array
                inv_W = one(FT) / FT(W)
                args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, sigma, cfg)
                @_cpu_batch for kt in 1:Nt
                    h_l, ax_l, out_l, ke_l, st_l, w_l = args[10]
                    for dist in 0:(w_l - 1)
                        s = args[9] * ((FT(w_l - dist) * inv_W)^2)
                        _sponge_vec_cell!(args[1], args[2], args[3], args[4], args[5], args[6], _make_ci_2d(ax_l, ke_l + st_l * dist, h_l + kt), args[7], args[8], ax_l, out_l, s, vc)
                    end
                end
            else
                ks = _launch_ka(_sponge_vec_2d_kernel!, backend, Val(1))
                ks(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, sigma, cfg, vc; ndrange = (Nt,))
            end
        end
    end
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if HasMHD && SplitB0 && bc.extrapolate_total_B
        if !use_ka && backend isa CPU && f_src isa Array
            args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, h, k_b, k0, axis)
            @_cpu_batch for kt in 1:Nt_tot
                I_b = _make_ci_2d(args[12], args[10], kt)
                for g in 1:args[9]
                    _extrap_split_vec_cell!(args[1], args[2], args[3], args[4], args[5], args[6], _make_ci_2d(args[12], args[11] + g, kt), I_b, args[7], args[8], vc)
                end
            end
        else
            k = _launch_ka(_extrap_split_vec_2d_kernel!, backend, Val(1))
            k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
        end
    elseif !use_ka && backend isa CPU && f_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            I_b = _make_ci_2d(axis, k_b, kt)
            for g in 1:h
                _copy_mag_cell!(f_src, _make_ci_2d(axis, k0 + g, kt), I_b, Q, C + 2)
            end
        end
    else
        k = _launch_ka(_extrap_mag_2d_kernel!, backend, Val(1))
        k(f_src, Q, C + 2, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::ExtrapolationOutflowBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    if bc.sponge_width > 0 && bc.sigma_sponge > zero(FT)
        W = min(bc.sponge_width, N_ax)
        N1, N2 = grid.N[t1], grid.N[t2]
        k_edge = side == 1 ? (h + 1) : (h + N_ax)
        step_in = side == 1 ? 1 : -1
        outward_sign = side == 1 ? -1 : 1
        sigma = FT(bc.sigma_sponge)
        cfg = (h, axis, outward_sign, k_edge, step_in, W)
        if W > 0
            if !use_ka && backend isa CPU && f_src isa Array
                inv_W = one(FT) / FT(W)
                args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, sigma, cfg, N1)
                @_cpu_batch for lin in 1:(N1 * N2)
                    k1 = mod1(lin, args[11])
                    k2 = fld1(lin, args[11])
                    h_l, ax_l, out_l, ke_l, st_l, w_l = args[10]
                    for dist in 0:(w_l - 1)
                        s = args[9] * ((FT(w_l - dist) * inv_W)^2)
                        _sponge_vec_cell!(args[1], args[2], args[3], args[4], args[5], args[6], _make_ci_3d(ax_l, ke_l + st_l * dist, h_l + k1, h_l + k2), args[7], args[8], ax_l, out_l, s, vc)
                    end
                end
            else
                ks = _launch_ka(_sponge_vec_3d_kernel!, backend, Val(2))
                ks(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, sigma, cfg, vc; ndrange = (N1, N2))
            end
        end
    end
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if HasMHD && SplitB0 && bc.extrapolate_total_B
        if !use_ka && backend isa CPU && f_src isa Array
            args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, h, k_b, k0, axis, N1_tot)
            @_cpu_batch for lin in 1:(N1_tot * N2_tot)
                k1 = mod1(lin, args[13])
                k2 = fld1(lin, args[13])
                I_b = _make_ci_3d(args[12], args[10], k1, k2)
                for g in 1:args[9]
                    _extrap_split_vec_cell!(args[1], args[2], args[3], args[4], args[5], args[6], _make_ci_3d(args[12], args[11] + g, k1, k2), I_b, args[7], args[8], vc)
                end
            end
        else
            k = _launch_ka(_extrap_split_vec_3d_kernel!, backend, Val(2))
            k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
        end
    elseif !use_ka && backend isa CPU && f_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            I_b = _make_ci_3d(axis, k_b, k1, k2)
            for g in 1:h
                _copy_mag_cell!(f_src, _make_ci_3d(axis, k0 + g, k1, k2), I_b, Q, C + 2)
            end
        end
    else
        k = _launch_ka(_extrap_mag_3d_kernel!, backend, Val(2))
        k(f_src, Q, C + 2, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@inline _apply_vec_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary},
    f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka,
) = _apply_face_vec_bc!(bc, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka)
@inline _apply_vec_wall_only!(::AbstractDomainBC, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka) = nothing

@inline _apply_vec_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        SupersonicInflowBoundary,
        ExtrapolationOutflowBoundary,
    },
    f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka,
) = _apply_face_vec_bc!(bc, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka)
@inline _apply_vec_open_only!(::AbstractDomainBC, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka) = nothing

"""
    apply_vectorial_hydro_bcs!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat,
                               bcs, cparams, vc, backend; use_ka=false)

Apply periodic, wall (no-slip / thermal), free-slip, regularized inflow/outflow,
supersonic inflow, or extrapolation/sponge boundary conditions on the `(N_tot..., Q, C + 2)`
vectorial Jin–Xin / Bouchut population buffer `f_src`.
"""
function apply_vectorial_hydro_bcs!(
        f_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        bcs::DomainBoundaries{1},
        cparams::CompressibleParams{1, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    lat_k = _gpu_lat(backend, lat)
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_mag_sweep!(f_src, grid, Q, C + 2, backend, use_ka)
    else
        _apply_face_vec_bc!(bcs.faces[1], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka)
        _apply_face_vec_bc!(bcs.faces[2], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka)
    end
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

function apply_vectorial_hydro_bcs!(
        f_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        bcs::DomainBoundaries{2},
        cparams::CompressibleParams{2, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    lat_k = _gpu_lat(backend, lat)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_mag_sweep!(f_src, grid, Q, C + 2, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    _apply_vec_open_only!(bcs.faces[1], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[2], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[3], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 1, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[4], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 2, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[1], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[2], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[3], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 1, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[4], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 2, vc, backend, use_ka)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

function apply_vectorial_hydro_bcs!(
        f_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        bcs::DomainBoundaries{3},
        cparams::CompressibleParams{3, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    lat_k = _gpu_lat(backend, lat)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_mag_sweep!(f_src, grid, Q, C + 2, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
    end
    _apply_vec_open_only!(bcs.faces[1], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[2], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[3], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 1, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[4], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 2, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[5], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 3, 1, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[6], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 3, 2, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[1], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[2], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[3], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 1, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[4], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 2, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[5], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 3, 1, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[6], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 3, 2, vc, backend, use_ka)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end
