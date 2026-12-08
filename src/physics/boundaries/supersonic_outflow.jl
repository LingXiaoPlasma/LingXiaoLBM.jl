# ------------------------------------------------------------------------------
# SupersonicInflowBoundary & ExtrapolationOutflowBoundary (multi-halo & corner-safe)
# ------------------------------------------------------------------------------
@inline function _supersonic_hydro_eq(
        lat::VelocitySet{D, Q, FT},
        bc::SupersonicInflowBoundary{C, FT},
        p_val::FT,
        u_tilde::SVector{C, FT},
        inv_mu0::FT,
        ::Val{HasMHD},
        ::Val{IsComp},
        B0_vec::SVector{C, FT} = zero(SVector{C, FT}),
        ::Val{SplitB0} = Val(false),
    ) where {D, Q, C, FT, HasMHD, IsComp, SplitB0}
    pi_dev = compute_stress_deviator(
        bc.rho_in, u_tilde, p_val, bc.B_in, B0_vec, inv_mu0, lat.cs2,
        Val(D), Val(HasMHD), Val(SplitB0),
    )
    return SVector{Q, FT}(
        ntuple(Val(Q)) do q
            base = equilibrium_hydro(lat, q, bc.rho_in, u_tilde, pi_dev, Val(false))
            if IsComp && D > 1
                @inbounds base + lat.w[q] * hermite3_compressible_equilibrium_term(lat, q, bc.rho_in, u_tilde, p_val)
            else
                base
            end
        end,
    )
end

@inline function _supersonic_energy_eq(
        lat::VelocitySet{D, Q, FT},
        bc::SupersonicInflowBoundary{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD},
    ) where {D, Q, C, FT, HasMHD}
    u_tilde = bc.u_in - cparams.U0_ft
    u_sq = sum(abs2, u_tilde)
    b_sq = HasMHD ? sum(abs2, bc.B_in) : zero(FT)
    e_mag = HasMHD ? FT(0.5) * cparams.inv_mu0 * b_sq : zero(FT)
    E_tilde = bc.p_in / (cparams.gamma - one(FT)) + FT(0.5) * bc.rho_in * u_sq + e_mag
    q_E, R_E_dev = compute_energy_flux_and_tensor(
        E_tilde, bc.rho_in, u_tilde, bc.p_in, bc.B_in, cparams.inv_mu0, lat.cs2,
        Val(D), Val(HasMHD),
    )
    return SVector{Q, FT}(ntuple(q -> equilibrium_energy(lat, q, E_tilde, q_E, R_E_dev), Val(Q)))
end

@inline function _write_pop_vec_cell!(arr, I::CartesianIndex{1}, v::SVector{Q}) where {Q}
    @inbounds for q in 1:Q
        arr[I[1], q] = v[q]
    end
    return nothing
end
@inline function _write_pop_vec_cell!(arr, I::CartesianIndex{2}, v::SVector{Q}) where {Q}
    @inbounds for q in 1:Q
        arr[I[1], I[2], q] = v[q]
    end
    return nothing
end
@inline function _write_pop_vec_cell!(arr, I::CartesianIndex{3}, v::SVector{Q}) where {Q}
    @inbounds for q in 1:Q
        arr[I[1], I[2], I[3], q] = v[q]
    end
    return nothing
end

@inline function _copy_pop_cell!(arr, I_dst::CartesianIndex{1}, I_src::CartesianIndex{1}, Q::Int)
    @inbounds for q in 1:Q
        arr[I_dst[1], q] = arr[I_src[1], q]
    end
    return nothing
end
@inline function _copy_pop_cell!(arr, I_dst::CartesianIndex{2}, I_src::CartesianIndex{2}, Q::Int)
    @inbounds for q in 1:Q
        arr[I_dst[1], I_dst[2], q] = arr[I_src[1], I_src[2], q]
    end
    return nothing
end
@inline function _copy_pop_cell!(arr, I_dst::CartesianIndex{3}, I_src::CartesianIndex{3}, Q::Int)
    @inbounds for q in 1:Q
        arr[I_dst[1], I_dst[2], I_dst[3], q] = arr[I_src[1], I_src[2], I_src[3], q]
    end
    return nothing
end

@kernel function _extrap_pop_2d_kernel!(pop_src, Q::Int, h::Int, N_ax::Int, axis::Int, side::Int)
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, kt)
    @inbounds for g in 1:h
        _copy_pop_cell!(pop_src, _make_ci_2d(axis, k0 + g, kt), I_b, Q)
    end
end

@kernel function _extrap_pop_3d_kernel!(pop_src, Q::Int, h::Int, N_ax::Int, axis::Int, side::Int)
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, k1, k2)
    @inbounds for g in 1:h
        _copy_pop_cell!(pop_src, _make_ci_3d(axis, k0 + g, k1, k2), I_b, Q)
    end
end

@kernel function _const_pop_2d_kernel!(pop_src, pop_eq::SVector{Q, FT}, h::Int, N_ax::Int, axis::Int, side::Int) where {Q, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        _write_pop_vec_cell!(pop_src, _make_ci_2d(axis, k0 + g, kt), pop_eq)
    end
end

@kernel function _const_pop_3d_kernel!(pop_src, pop_eq::SVector{Q, FT}, h::Int, N_ax::Int, axis::Int, side::Int) where {Q, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        _write_pop_vec_cell!(pop_src, _make_ci_3d(axis, k0 + g, k1, k2), pop_eq)
    end
end

@kernel function _const_pop_1d_kernel!(pop_src, pop_eq::SVector{Q, FT}, k0::Int) where {Q, FT}
    g = @index(Global, Linear)
    _write_pop_vec_cell!(pop_src, CartesianIndex(k0 + g), pop_eq)
end

function _fill_const_pop_face!(
        pop_src, pop_eq::SVector{Q, FT}, grid::UniformGrid{1, FT}, axis::Int, side::Int, backend, use_ka::Bool
    ) where {Q, FT}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    if !use_ka && backend isa CPU && pop_src isa Array
        for g in 1:h
            _write_pop_vec_cell!(pop_src, CartesianIndex(k0 + g), pop_eq)
        end
    else
        k = _const_pop_1d_kernel!(backend)
        k(pop_src, pop_eq, k0; ndrange = (h,))
    end
    return nothing
end

function _fill_const_pop_face!(
        pop_src, pop_eq::SVector{Q, FT}, grid::UniformGrid{2, FT}, axis::Int, side::Int, backend, use_ka::Bool
    ) where {Q, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            for g in 1:h
                _write_pop_vec_cell!(pop_src, _make_ci_2d(axis, k0 + g, kt), pop_eq)
            end
        end
    else
        k = _launch_ka(_const_pop_2d_kernel!, backend, Val(1))
        k(pop_src, pop_eq, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _fill_const_pop_face!(
        pop_src, pop_eq::SVector{Q, FT}, grid::UniformGrid{3, FT}, axis::Int, side::Int, backend, use_ka::Bool
    ) where {Q, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            for g in 1:h
                _write_pop_vec_cell!(pop_src, _make_ci_3d(axis, k0 + g, k1, k2), pop_eq)
            end
        end
    else
        k = _launch_ka(_const_pop_3d_kernel!, backend, Val(2))
        k(pop_src, pop_eq, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@kernel function _extrap_pop_1d_kernel!(pop_src, Q::Int, k_b::Int, k0::Int)
    g = @index(Global, Linear)
    _copy_pop_cell!(pop_src, CartesianIndex(k0 + g), CartesianIndex(k_b), Q)
end

function _extrap_pop_face!(
        pop_src, grid::UniformGrid{1, FT}, Q::Int, axis::Int, side::Int, backend, use_ka::Bool
    ) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k0 = side == 1 ? 0 : (h + Nx)
    if !use_ka && backend isa CPU && pop_src isa Array
        I_b = CartesianIndex(k_b)
        for g in 1:h
            _copy_pop_cell!(pop_src, CartesianIndex(k0 + g), I_b, Q)
        end
    else
        k = _extrap_pop_1d_kernel!(backend)
        k(pop_src, Q, k_b, k0; ndrange = (h,))
    end
    return nothing
end

function _extrap_pop_face!(
        pop_src, grid::UniformGrid{2, FT}, Q::Int, axis::Int, side::Int, backend, use_ka::Bool
    ) where {FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            I_b = _make_ci_2d(axis, k_b, kt)
            for g in 1:h
                _copy_pop_cell!(pop_src, _make_ci_2d(axis, k0 + g, kt), I_b, Q)
            end
        end
    else
        k = _launch_ka(_extrap_pop_2d_kernel!, backend, Val(1))
        k(pop_src, Q, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _extrap_pop_face!(
        pop_src, grid::UniformGrid{3, FT}, Q::Int, axis::Int, side::Int, backend, use_ka::Bool
    ) where {FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            I_b = _make_ci_3d(axis, k_b, k1, k2)
            for g in 1:h
                _copy_pop_cell!(pop_src, _make_ci_3d(axis, k0 + g, k1, k2), I_b, Q)
            end
        end
    else
        k = _launch_ka(_extrap_pop_3d_kernel!, backend, Val(2))
        k(pop_src, Q, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@inline function _sponge_cell!(
        pop_src,
        rho_arr,
        u_arr,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        axis::Int,
        outward_sign::Int,
        s::FT,
        rho_ref::FT,
        vc::Val{C},
    ) where {D, Q, FT, C}
    rho_target = rho_ref > zero(FT) ? rho_ref : _get_rho(rho_arr, I)
    p_loc = rho_target * lat.cs2
    u_loc = _read_u_vec(u_arr, I, vc)
    u_clamped = SVector{C, FT}(
        ntuple(Val(C)) do a
            if a == axis
                FT(outward_sign) * max(FT(outward_sign) * @inbounds(u_loc[a]), zero(FT))
            else
                @inbounds u_loc[a]
            end
        end,
    )
    z_vec = zero(SVector{C, FT})
    pi_dev = compute_stress_deviator(
        rho_target, u_clamped, p_loc, z_vec, z_vec, one(FT), lat.cs2, Val(D), Val(false), Val(false),
    )
    one_m_s = one(FT) - s
    @inbounds for q in 1:Q
        f_eq_q = equilibrium_hydro(lat, q, rho_target, u_clamped, pi_dev, Val(false))
        f_cur = _get_pop(pop_src, I, q)
        _set_pop!(pop_src, I, q, @_fma(one_m_s, f_cur, s * f_eq_q))
    end
    return nothing
end

@inline function _sponge_comp_cell!(
        pop_src,
        rho_arr,
        u_arr,
        p_arr,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT},
        axis::Int,
        outward_sign::Int,
        s::FT,
        vc::Val{C},
    ) where {D, Q, FT, C}
    rho_loc = max(_get_rho(rho_arr, I), cparams.rho_floor)
    p_loc = max(_get_rho(p_arr, I), cparams.p_floor)
    u_loc = _read_u_vec(u_arr, I, vc)
    u_clamped = SVector{C, FT}(
        ntuple(Val(C)) do a
            if a == axis
                FT(outward_sign) * max(FT(outward_sign) * @inbounds(u_loc[a]), zero(FT))
            else
                @inbounds u_loc[a]
            end
        end,
    ) - cparams.U0_ft
    z_vec = zero(SVector{C, FT})
    pi_dev = compute_stress_deviator(
        rho_loc, u_clamped, p_loc, z_vec, z_vec, one(FT), lat.cs2, Val(D), Val(false), Val(false),
    )
    one_m_s = one(FT) - s
    @inbounds for q in 1:Q
        base = equilibrium_hydro(lat, q, rho_loc, u_clamped, pi_dev, Val(false))
        f_eq_q = D > 1 ?
            (base + lat.w[q] * hermite3_compressible_equilibrium_term(lat, q, rho_loc, u_clamped, p_loc)) :
            base
        f_cur = _get_pop(pop_src, I, q)
        _set_pop!(pop_src, I, q, @_fma(one_m_s, f_cur, s * f_eq_q))
    end
    return nothing
end

@kernel function _sponge_pop_2d_kernel!(
        pop_src,
        @Const(rho_arr),
        @Const(u_arr),
        lat::VelocitySet{2, Q, FT},
        sigma::FT,
        rho_ref::FT,
        cfg::NTuple{6, Int},
        vc::Val{C},
    ) where {Q, FT, C}
    # cfg = (h, axis, outward_sign, k_edge, step_in, W)
    kt = @index(Global, Linear)
    h, axis, outward_sign, k_edge, step_in, W = cfg
    inv_W = one(FT) / FT(W)
    for dist in 0:(W - 1)
        s = sigma * ((FT(W - dist) * inv_W)^2)
        I = _make_ci_2d(axis, k_edge + step_in * dist, h + kt)
        _sponge_cell!(pop_src, rho_arr, u_arr, I, lat, axis, outward_sign, s, rho_ref, vc)
    end
end

@kernel function _sponge_pop_3d_kernel!(
        pop_src,
        @Const(rho_arr),
        @Const(u_arr),
        lat::VelocitySet{3, Q, FT},
        sigma::FT,
        rho_ref::FT,
        cfg::NTuple{6, Int},
        vc::Val{C},
    ) where {Q, FT, C}
    k1, k2 = @index(Global, NTuple)
    h, axis, outward_sign, k_edge, step_in, W = cfg
    inv_W = one(FT) / FT(W)
    for dist in 0:(W - 1)
        s = sigma * ((FT(W - dist) * inv_W)^2)
        I = _make_ci_3d(axis, k_edge + step_in * dist, h + k1, h + k2)
        _sponge_cell!(pop_src, rho_arr, u_arr, I, lat, axis, outward_sign, s, rho_ref, vc)
    end
end

@kernel function _sponge_pop_1d_kernel!(
        pop_src,
        @Const(rho_arr),
        @Const(u_arr),
        lat::VelocitySet{1, Q, FT},
        k_edge::Int,
        step_in::Int,
        outward_sign::Int,
        W::Int,
        sigma::FT,
        rho_ref::FT,
        vc::Val{C},
    ) where {Q, FT, C}
    idx = @index(Global, Linear)
    dist = idx - 1
    inv_W = one(FT) / FT(W)
    s = sigma * ((FT(W - dist) * inv_W)^2)
    _sponge_cell!(pop_src, rho_arr, u_arr, CartesianIndex(k_edge + step_in * dist), lat, 1, outward_sign, s, rho_ref, vc)
end

function _sponge_pop_face!(
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        axis::Int,
        side::Int,
        sponge_width::Int,
        sigma::FT,
        rho_ref::FT,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    W = min(sponge_width, grid.N[1])
    W <= 0 && return nothing
    h = grid.halo
    k_edge = side == 1 ? (h + 1) : (h + grid.N[1])
    step_in = side == 1 ? 1 : -1
    outward_sign = side == 1 ? -1 : 1
    if !use_ka && backend isa CPU && pop_src isa Array
        inv_W = one(FT) / FT(W)
        for dist in 0:(W - 1)
            s = sigma * ((FT(W - dist) * inv_W)^2)
            _sponge_cell!(pop_src, rho_arr, u_arr, CartesianIndex(k_edge + step_in * dist), lat, 1, outward_sign, s, rho_ref, vc)
        end
    else
        k = _sponge_pop_1d_kernel!(backend)
        k(pop_src, rho_arr, u_arr, lat, k_edge, step_in, outward_sign, W, sigma, rho_ref, vc; ndrange = (W,))
    end
    return nothing
end

function _sponge_pop_face!(
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        axis::Int,
        side::Int,
        sponge_width::Int,
        sigma::FT,
        rho_ref::FT,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    W = min(sponge_width, grid.N[axis])
    W <= 0 && return nothing
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_edge = side == 1 ? (h + 1) : (h + N_ax)
    step_in = side == 1 ? 1 : -1
    outward_sign = side == 1 ? -1 : 1
    cfg = (h, axis, outward_sign, k_edge, step_in, W)
    if !use_ka && backend isa CPU && pop_src isa Array
        inv_W = one(FT) / FT(W)
        @_cpu_batch for kt in 1:Nt
            h_l, ax_l, out_l, ke_l, st_l, w_l = cfg
            for dist in 0:(w_l - 1)
                s = sigma * ((FT(w_l - dist) * inv_W)^2)
                I = _make_ci_2d(ax_l, ke_l + st_l * dist, h_l + kt)
                _sponge_cell!(pop_src, rho_arr, u_arr, I, lat, ax_l, out_l, s, rho_ref, vc)
            end
        end
    else
        k = _launch_ka(_sponge_pop_2d_kernel!, backend, Val(1))
        k(pop_src, rho_arr, u_arr, lat, sigma, rho_ref, cfg, vc; ndrange = (Nt,))
    end
    return nothing
end

function _sponge_pop_face!(
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        axis::Int,
        side::Int,
        sponge_width::Int,
        sigma::FT,
        rho_ref::FT,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    W = min(sponge_width, grid.N[axis])
    W <= 0 && return nothing
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_edge = side == 1 ? (h + 1) : (h + N_ax)
    step_in = side == 1 ? 1 : -1
    outward_sign = side == 1 ? -1 : 1
    cfg = (h, axis, outward_sign, k_edge, step_in, W)
    if !use_ka && backend isa CPU && pop_src isa Array
        inv_W = one(FT) / FT(W)
        @_cpu_batch for lin in 1:(N1 * N2)
            h_l, ax_l, out_l, ke_l, st_l, w_l = cfg
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            for dist in 0:(w_l - 1)
                s = sigma * ((FT(w_l - dist) * inv_W)^2)
                I = _make_ci_3d(ax_l, ke_l + st_l * dist, h_l + k1, h_l + k2)
                _sponge_cell!(pop_src, rho_arr, u_arr, I, lat, ax_l, out_l, s, rho_ref, vc)
            end
        end
    else
        k = _launch_ka(_sponge_pop_3d_kernel!, backend, Val(2))
        k(pop_src, rho_arr, u_arr, lat, sigma, rho_ref, cfg, vc; ndrange = (N1, N2))
    end
    return nothing
end

@kernel function _sponge_comp_pop_1d_kernel!(
        pop_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr),
        lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT},
        k_edge::Int, step_in::Int, outward_sign::Int, W::Int, sigma::FT, vc::Val{C},
    ) where {Q, FT, C}
    idx = @index(Global, Linear)
    dist = idx - 1
    inv_W = one(FT) / FT(W)
    s = sigma * ((FT(W - dist) * inv_W)^2)
    _sponge_comp_cell!(pop_src, rho_arr, u_arr, p_arr, CartesianIndex(k_edge + step_in * dist), lat, cparams, 1, outward_sign, s, vc)
end

@kernel function _sponge_comp_pop_2d_kernel!(
        pop_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr),
        lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT},
        sigma::FT, cfg::NTuple{6, Int}, vc::Val{C},
    ) where {Q, FT, C}
    kt = @index(Global, Linear)
    h, axis, outward_sign, k_edge, step_in, W = cfg
    inv_W = one(FT) / FT(W)
    for dist in 0:(W - 1)
        s = sigma * ((FT(W - dist) * inv_W)^2)
        I = _make_ci_2d(axis, k_edge + step_in * dist, h + kt)
        _sponge_comp_cell!(pop_src, rho_arr, u_arr, p_arr, I, lat, cparams, axis, outward_sign, s, vc)
    end
end

@kernel function _sponge_comp_pop_3d_kernel!(
        pop_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr),
        lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT},
        sigma::FT, cfg::NTuple{6, Int}, vc::Val{C},
    ) where {Q, FT, C}
    k1, k2 = @index(Global, NTuple)
    h, axis, outward_sign, k_edge, step_in, W = cfg
    inv_W = one(FT) / FT(W)
    for dist in 0:(W - 1)
        s = sigma * ((FT(W - dist) * inv_W)^2)
        I = _make_ci_3d(axis, k_edge + step_in * dist, h + k1, h + k2)
        _sponge_comp_cell!(pop_src, rho_arr, u_arr, p_arr, I, lat, cparams, axis, outward_sign, s, vc)
    end
end

function _sponge_comp_pop_face!(
        pop_src, rho_arr, u_arr, p_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT},
        axis::Int, side::Int, sponge_width::Int, sigma::FT, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, FT, C}
    W = min(sponge_width, grid.N[1])
    W <= 0 && return nothing
    h = grid.halo
    k_edge = side == 1 ? (h + 1) : (h + grid.N[1])
    step_in = side == 1 ? 1 : -1
    outward_sign = side == 1 ? -1 : 1
    if !use_ka && backend isa CPU && pop_src isa Array
        inv_W = one(FT) / FT(W)
        for dist in 0:(W - 1)
            s = sigma * ((FT(W - dist) * inv_W)^2)
            _sponge_comp_cell!(pop_src, rho_arr, u_arr, p_arr, CartesianIndex(k_edge + step_in * dist), lat, cparams, 1, outward_sign, s, vc)
        end
    else
        k = _sponge_comp_pop_1d_kernel!(backend)
        k(pop_src, rho_arr, u_arr, p_arr, lat, cparams, k_edge, step_in, outward_sign, W, sigma, vc; ndrange = (W,))
    end
    return nothing
end

function _sponge_comp_pop_face!(
        pop_src, rho_arr, u_arr, p_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT},
        axis::Int, side::Int, sponge_width::Int, sigma::FT, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, FT, C}
    W = min(sponge_width, grid.N[axis])
    W <= 0 && return nothing
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_edge = side == 1 ? (h + 1) : (h + N_ax)
    step_in = side == 1 ? 1 : -1
    outward_sign = side == 1 ? -1 : 1
    cfg = (h, axis, outward_sign, k_edge, step_in, W)
    if !use_ka && backend isa CPU && pop_src isa Array
        inv_W = one(FT) / FT(W)
        @_cpu_batch for kt in 1:Nt
            h_l, ax_l, out_l, ke_l, st_l, w_l = cfg
            for dist in 0:(w_l - 1)
                s = sigma * ((FT(w_l - dist) * inv_W)^2)
                I = _make_ci_2d(ax_l, ke_l + st_l * dist, h_l + kt)
                _sponge_comp_cell!(pop_src, rho_arr, u_arr, p_arr, I, lat, cparams, ax_l, out_l, s, vc)
            end
        end
    else
        k = _launch_ka(_sponge_comp_pop_2d_kernel!, backend, Val(1))
        k(pop_src, rho_arr, u_arr, p_arr, lat, cparams, sigma, cfg, vc; ndrange = (Nt,))
    end
    return nothing
end

function _sponge_comp_pop_face!(
        pop_src, rho_arr, u_arr, p_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT},
        axis::Int, side::Int, sponge_width::Int, sigma::FT, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, FT, C}
    W = min(sponge_width, grid.N[axis])
    W <= 0 && return nothing
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_edge = side == 1 ? (h + 1) : (h + N_ax)
    step_in = side == 1 ? 1 : -1
    outward_sign = side == 1 ? -1 : 1
    cfg = (h, axis, outward_sign, k_edge, step_in, W)
    if !use_ka && backend isa CPU && pop_src isa Array
        inv_W = one(FT) / FT(W)
        @_cpu_batch for lin in 1:(N1 * N2)
            h_l, ax_l, out_l, ke_l, st_l, w_l = cfg
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            for dist in 0:(w_l - 1)
                s = sigma * ((FT(w_l - dist) * inv_W)^2)
                I = _make_ci_3d(ax_l, ke_l + st_l * dist, h_l + k1, h_l + k2)
                _sponge_comp_cell!(pop_src, rho_arr, u_arr, p_arr, I, lat, cparams, ax_l, out_l, s, vc)
            end
        end
    else
        k = _launch_ka(_sponge_comp_pop_3d_kernel!, backend, Val(2))
        k(pop_src, rho_arr, u_arr, p_arr, lat, cparams, sigma, cfg, vc; ndrange = (N1, N2))
    end
    return nothing
end

function _apply_face_pop_bc!(
        bc::ExtrapolationOutflowBoundary, pop_src, rho_arr, u_arr,
        grid::UniformGrid{D, FT}, lat::VelocitySet{D, Q, FT}, axis::Int, side::Int,
        vc::Val{C}, backend, use_ka::Bool,
    ) where {D, Q, FT, C}
    if bc.sponge_width > 0 && bc.sigma_sponge > zero(FT)
        _sponge_pop_face!(
            pop_src, rho_arr, u_arr, grid, lat, axis, side, bc.sponge_width, FT(bc.sigma_sponge),
            FT(bc.rho_ref), vc, backend, use_ka,
        )
    end
    _extrap_pop_face!(pop_src, grid, Q, axis, side, backend, use_ka)
    return nothing
end

function _apply_face_pop_bc!(
        bc::SupersonicInflowBoundary{C, FT}, pop_src, rho_arr, u_arr,
        grid::UniformGrid{D, FT}, lat::VelocitySet{D, Q, FT}, axis::Int, side::Int,
        vc::Val{C}, backend, use_ka::Bool,
    ) where {D, Q, FT, C}
    f_eq = _supersonic_hydro_eq(lat, bc, bc.rho_in * lat.cs2, bc.u_in, one(FT), Val(false), Val(false))
    _fill_const_pop_face!(pop_src, f_eq, grid, axis, side, backend, use_ka)
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::ExtrapolationOutflowBoundary, pop_src, rho_arr, u_arr, p_arr,
        grid::UniformGrid{D, FT}, lat::VelocitySet{D, Q, FT}, cparams::CompressibleParams{D, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        B0_arr = nothing,
    ) where {D, Q, FT, C}
    if bc.sponge_width > 0 && bc.sigma_sponge > zero(FT)
        _sponge_comp_pop_face!(
            pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams,
            axis, side, bc.sponge_width, FT(bc.sigma_sponge), vc, backend, use_ka,
        )
    end
    _extrap_pop_face!(pop_src, grid, Q, axis, side, backend, use_ka)
    return nothing
end

@kernel function _supersonic_split_comp_pop_1d_kernel!(
        pop_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT}, k0::Int, vc::Val{C}
    ) where {Q, C, FT}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    B0_vec = _read_u_vec(B0_arr, Ig, vc)
    f_eq = _supersonic_hydro_eq(lat, bc, bc.p_in, bc.u_in - cparams.U0_ft, cparams.inv_mu0, Val(true), Val(true), B0_vec, Val(true))
    _write_pop_vec_cell!(pop_src, Ig, f_eq)
end

@kernel function _supersonic_split_comp_pop_2d_kernel!(
        pop_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    u_t = bc.u_in - cparams.U0_ft
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        f_eq = _supersonic_hydro_eq(lat, bc, bc.p_in, u_t, cparams.inv_mu0, Val(true), Val(true), B0_vec, Val(true))
        _write_pop_vec_cell!(pop_src, Ig, f_eq)
    end
end

@kernel function _supersonic_split_comp_pop_3d_kernel!(
        pop_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    u_t = bc.u_in - cparams.U0_ft
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        f_eq = _supersonic_hydro_eq(lat, bc, bc.p_in, u_t, cparams.inv_mu0, Val(true), Val(true), B0_vec, Val(true))
        _write_pop_vec_cell!(pop_src, Ig, f_eq)
    end
end

function _apply_split_supersonic_comp_pop_face!(
        bc::SupersonicInflowBoundary{C, FT}, pop_src, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    u_t = bc.u_in - cparams.U0_ft
    if !use_ka && backend isa CPU && pop_src isa Array
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            B0_vec = _read_u_vec(B0_arr, Ig, vc)
            f_eq = _supersonic_hydro_eq(lat, bc, bc.p_in, u_t, cparams.inv_mu0, Val(true), Val(true), B0_vec, Val(true))
            _write_pop_vec_cell!(pop_src, Ig, f_eq)
        end
    else
        k = _supersonic_split_comp_pop_1d_kernel!(backend)
        k(pop_src, B0_arr, bc, lat, cparams, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_split_supersonic_comp_pop_face!(
        bc::SupersonicInflowBoundary{C, FT}, pop_src, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    u_t = bc.u_in - cparams.U0_ft
    if !use_ka && backend isa CPU && pop_src isa Array
        args = (pop_src, B0_arr, bc, lat, cparams, h, k0, axis, u_t)
        @_cpu_batch for kt in 1:Nt_tot
            for g in 1:args[6]
                Ig = _make_ci_2d(args[8], args[7] + g, kt)
                B0_vec = _read_u_vec(args[2], Ig, vc)
                f_eq = _supersonic_hydro_eq(args[4], args[3], args[3].p_in, args[9], args[5].inv_mu0, Val(true), Val(true), B0_vec, Val(true))
                _write_pop_vec_cell!(args[1], Ig, f_eq)
            end
        end
    else
        k = _launch_ka(_supersonic_split_comp_pop_2d_kernel!, backend, Val(1))
        k(pop_src, B0_arr, bc, lat, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_split_supersonic_comp_pop_face!(
        bc::SupersonicInflowBoundary{C, FT}, pop_src, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    u_t = bc.u_in - cparams.U0_ft
    if !use_ka && backend isa CPU && pop_src isa Array
        args = (pop_src, B0_arr, bc, lat, cparams, h, k0, axis, N1_tot, u_t)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[9])
            k2 = fld1(lin, args[9])
            for g in 1:args[6]
                Ig = _make_ci_3d(args[8], args[7] + g, k1, k2)
                B0_vec = _read_u_vec(args[2], Ig, vc)
                f_eq = _supersonic_hydro_eq(args[4], args[3], args[3].p_in, args[10], args[5].inv_mu0, Val(true), Val(true), B0_vec, Val(true))
                _write_pop_vec_cell!(args[1], Ig, f_eq)
            end
        end
    else
        k = _launch_ka(_supersonic_split_comp_pop_3d_kernel!, backend, Val(2))
        k(pop_src, B0_arr, bc, lat, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::SupersonicInflowBoundary{C, FT}, pop_src, rho_arr, u_arr, p_arr,
        grid::UniformGrid{D, FT}, lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0}, axis::Int, side::Int,
        vc::Val{C}, backend, use_ka::Bool;
        B0_arr = nothing,
    ) where {D, Q, FT, C, HasMHD, SplitB0}
    if HasMHD && SplitB0 && B0_arr !== nothing
        _apply_split_supersonic_comp_pop_face!(
            bc, pop_src, B0_arr, grid, lat, cparams, axis, side, vc, backend, use_ka,
        )
    else
        f_eq = _supersonic_hydro_eq(
            lat, bc, bc.p_in, bc.u_in - cparams.U0_ft, cparams.inv_mu0, Val(HasMHD), Val(true),
        )
        _fill_const_pop_face!(pop_src, f_eq, grid, axis, side, backend, use_ka)
    end
    return nothing
end

function _apply_face_energy_bc!(
        bc::ExtrapolationOutflowBoundary, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{D, FT}, lat::VelocitySet{D, Q, FT}, cparams::CompressibleParams{D, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {D, Q, C, FT}
    _extrap_pop_face!(h_src, grid, Q, axis, side, backend, use_ka)
    return nothing
end

@inline function _supersonic_energy_cell(
        lat::VelocitySet{D, Q, FT},
        bc::SupersonicInflowBoundary{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        B0_vec::SVector{C, FT},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    u_tilde = bc.u_in - cparams.U0_ft
    u_sq = sum(abs2, u_tilde)
    b_sq = HasMHD ? sum(abs2, bc.B_in) : zero(FT)
    e_mag = HasMHD ? FT(0.5) * cparams.inv_mu0 * b_sq : zero(FT)
    E_tilde = bc.p_in / (cparams.gamma - one(FT)) + FT(0.5) * bc.rho_in * u_sq + e_mag
    q_E, R_E_dev = compute_energy_flux_and_tensor(
        E_tilde, bc.rho_in, u_tilde, bc.p_in, bc.B_in, B0_vec, cparams.inv_mu0, lat.cs2,
        Val(D), Val(HasMHD), Val(SplitB0),
    )
    return SVector{Q, FT}(ntuple(q -> equilibrium_energy(lat, q, E_tilde, q_E, R_E_dev), Val(Q)))
end

@kernel function _supersonic_split_energy_2d_kernel!(
        h_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        _write_pop_vec_cell!(h_src, Ig, _supersonic_energy_cell(lat, bc, cparams, B0_vec))
    end
end

@kernel function _supersonic_split_energy_3d_kernel!(
        h_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        _write_pop_vec_cell!(h_src, Ig, _supersonic_energy_cell(lat, bc, cparams, B0_vec))
    end
end

@kernel function _supersonic_split_energy_1d_kernel!(
        h_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT}, k0::Int, vc::Val{C}
    ) where {Q, C, FT}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    B0_vec = _read_u_vec(B0_arr, Ig, vc)
    _write_pop_vec_cell!(h_src, Ig, _supersonic_energy_cell(lat, bc, cparams, B0_vec))
end

function _apply_split_supersonic_energy_face!(
        bc::SupersonicInflowBoundary{C, FT}, h_src, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    if !use_ka && backend isa CPU && h_src isa Array
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            B0_vec = _read_u_vec(B0_arr, Ig, vc)
            _write_pop_vec_cell!(h_src, Ig, _supersonic_energy_cell(lat, bc, cparams, B0_vec))
        end
    else
        k = _supersonic_split_energy_1d_kernel!(backend)
        k(h_src, B0_arr, bc, lat, cparams, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_split_supersonic_energy_face!(
        bc::SupersonicInflowBoundary{C, FT}, h_src, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && h_src isa Array
        args = (h_src, B0_arr, bc, lat, cparams, h, k0, axis)
        @_cpu_batch for kt in 1:Nt_tot
            for g in 1:args[6]
                Ig = _make_ci_2d(args[8], args[7] + g, kt)
                B0_vec = _read_u_vec(args[2], Ig, vc)
                _write_pop_vec_cell!(args[1], Ig, _supersonic_energy_cell(args[4], args[3], args[5], B0_vec))
            end
        end
    else
        k = _launch_ka(_supersonic_split_energy_2d_kernel!, backend, Val(1))
        k(h_src, B0_arr, bc, lat, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_split_supersonic_energy_face!(
        bc::SupersonicInflowBoundary{C, FT}, h_src, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && h_src isa Array
        args = (h_src, B0_arr, bc, lat, cparams, h, k0, axis, N1_tot)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[9])
            k2 = fld1(lin, args[9])
            for g in 1:args[6]
                Ig = _make_ci_3d(args[8], args[7] + g, k1, k2)
                B0_vec = _read_u_vec(args[2], Ig, vc)
                _write_pop_vec_cell!(args[1], Ig, _supersonic_energy_cell(args[4], args[3], args[5], B0_vec))
            end
        end
    else
        k = _launch_ka(_supersonic_split_energy_3d_kernel!, backend, Val(2))
        k(h_src, B0_arr, bc, lat, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

function _apply_face_energy_bc!(
        bc::SupersonicInflowBoundary{C, FT}, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{D, FT}, lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    if HasMHD && SplitB0
        _apply_split_supersonic_energy_face!(
            bc, h_src, B0_arr, grid, lat, cparams, axis, side, vc, backend, use_ka,
        )
    else
        h_eq = _supersonic_energy_eq(lat, bc, cparams)
        _fill_const_pop_face!(h_src, h_eq, grid, axis, side, backend, use_ka)
    end
    return nothing
end

function _apply_face_phi_bc!(
        bc::ExtrapolationOutflowBoundary, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0,
        grid::UniformGrid{D, FT}, lat_t::VelocitySet{D, Qt, FT}, axis::Int, side::Int,
        a_comp::Int, vc::Val{C}, vmhd, vsplit, backend, use_ka::Bool,
    ) where {D, Qt, FT, C}
    _extrap_pop_face!(phi_src, grid, Qt, axis, side, backend, use_ka)
    return nothing
end

function _apply_face_phi_bc!(
        bc::SupersonicInflowBoundary{C, FT}, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0::FT,
        grid::UniformGrid{D, FT}, lat_t::VelocitySet{D, Qt, FT}, axis::Int, side::Int,
        a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}, backend, use_ka::Bool;
        u_shift::SVector{C, FT} = zero(SVector{C, FT}),
    ) where {D, Qt, FT, C, HasMHD, SplitB0}
    z_vec = zero(SVector{C, FT})
    u_tilde = bc.u_in - u_shift
    @inbounds begin
        flux_a = compute_transverse_flux(
            bc.rho_in, u_tilde[a_comp], u_tilde, bc.B_in[a_comp], bc.B_in, zero(FT), z_vec,
            inv_mu0, Val(D), vmhd, Val(false),
        )
        rho_ua = bc.rho_in * u_tilde[a_comp]
    end
    phi_eq = SVector{Qt, FT}(ntuple(k -> equilibrium_transverse(lat_t, k, rho_ua, flux_a), Val(Qt)))
    _fill_const_pop_face!(phi_src, phi_eq, grid, axis, side, backend, use_ka)
    return nothing
end

@inline function _copy_mag_cell!(arr, I_dst::CartesianIndex{1}, I_src::CartesianIndex{1}, Qm::Int, C_mag::Int)
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[I_dst[1], k, c] = arr[I_src[1], k, c]
    end
    return nothing
end
@inline function _copy_mag_cell!(arr, I_dst::CartesianIndex{2}, I_src::CartesianIndex{2}, Qm::Int, C_mag::Int)
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[I_dst[1], I_dst[2], k, c] = arr[I_src[1], I_src[2], k, c]
    end
    return nothing
end
@inline function _copy_mag_cell!(arr, I_dst::CartesianIndex{3}, I_src::CartesianIndex{3}, Qm::Int, C_mag::Int)
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[I_dst[1], I_dst[2], I_dst[3], k, c] = arr[I_src[1], I_src[2], I_src[3], k, c]
    end
    return nothing
end

@inline function _write_mag_eq_cell!(arr, I::CartesianIndex{1}, g_mat::SMatrix{Qm, C_mag}) where {Qm, C_mag}
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[I[1], k, c] = g_mat[k, c]
    end
    return nothing
end
@inline function _write_mag_eq_cell!(arr, I::CartesianIndex{2}, g_mat::SMatrix{Qm, C_mag}) where {Qm, C_mag}
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[I[1], I[2], k, c] = g_mat[k, c]
    end
    return nothing
end
@inline function _write_mag_eq_cell!(arr, I::CartesianIndex{3}, g_mat::SMatrix{Qm, C_mag}) where {Qm, C_mag}
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[I[1], I[2], I[3], k, c] = g_mat[k, c]
    end
    return nothing
end

@kernel function _extrap_mag_2d_kernel!(g_src, Qm::Int, C_mag::Int, h::Int, N_ax::Int, axis::Int, side::Int)
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, kt)
    @inbounds for g in 1:h
        _copy_mag_cell!(g_src, _make_ci_2d(axis, k0 + g, kt), I_b, Qm, C_mag)
    end
end

@kernel function _extrap_mag_3d_kernel!(g_src, Qm::Int, C_mag::Int, h::Int, N_ax::Int, axis::Int, side::Int)
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, k1, k2)
    @inbounds for g in 1:h
        _copy_mag_cell!(g_src, _make_ci_3d(axis, k0 + g, k1, k2), I_b, Qm, C_mag)
    end
end

@kernel function _const_mag_2d_kernel!(g_src, g_mat::SMatrix{Qm, C_mag, FT}, h::Int, N_ax::Int, axis::Int, side::Int) where {Qm, C_mag, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        _write_mag_eq_cell!(g_src, _make_ci_2d(axis, k0 + g, kt), g_mat)
    end
end

@kernel function _const_mag_3d_kernel!(g_src, g_mat::SMatrix{Qm, C_mag, FT}, h::Int, N_ax::Int, axis::Int, side::Int) where {Qm, C_mag, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        _write_mag_eq_cell!(g_src, _make_ci_3d(axis, k0 + g, k1, k2), g_mat)
    end
end

@kernel function _extrap_mag_1d_kernel!(g_src, Qm::Int, C_mag::Int, k_b::Int, k0::Int)
    g = @index(Global, Linear)
    _copy_mag_cell!(g_src, CartesianIndex(k0 + g), CartesianIndex(k_b), Qm, C_mag)
end

@inline function _copy_split_mag_cell!(
        arr, B0_arr, I_dst::CartesianIndex{D}, I_src::CartesianIndex{D},
        lat_m::VelocitySet{D, Qm, FT}, C_mag::Int, ::Val{C}, ch2::FT,
    ) where {D, Qm, FT, C}
    db0 = SVector{C, FT}(ntuple(@inline(c -> _get_u_comp(B0_arr, I_src, c) - _get_u_comp(B0_arr, I_dst, c)), Val(C)))
    @inbounds for c in 1:C
        db0_c = db0[c]
        for k in 1:Qm
            _set_mag!(arr, I_dst, k, c, _get_mag(arr, I_src, k, c) + lat_m.w[k] * db0_c)
        end
    end
    if C_mag > C
        # Shift GLM psi population g_{k, C+1} by the equilibrium ch2 * B_evol flux difference.
        @inbounds for k in 1:Qm
            flux_db0 = zero(FT)
            for β in 1:D
                flux_db0 += FT(lat_m.c[β, k]) * db0[β]
            end
            shift_psi = lat_m.w[k] * lat_m.inv_cs2 * ch2 * flux_db0
            _set_mag!(arr, I_dst, k, C + 1, _get_mag(arr, I_src, k, C + 1) + shift_psi)
        end
        @inbounds for c in (C + 2):C_mag, k in 1:Qm
            _set_mag!(arr, I_dst, k, c, _get_mag(arr, I_src, k, c))
        end
    end
    return nothing
end

@kernel function _extrap_split_mag_1d_kernel!(g_src, @Const(B0_arr), lat_m::VelocitySet{1, Qm, FT}, C_mag::Int, k_b::Int, k0::Int, vc::Val{C}, ch2::FT) where {Qm, FT, C}
    g = @index(Global, Linear)
    _copy_split_mag_cell!(g_src, B0_arr, CartesianIndex(k0 + g), CartesianIndex(k_b), lat_m, C_mag, vc, ch2)
end

@kernel function _extrap_split_mag_2d_kernel!(g_src, @Const(B0_arr), lat_m::VelocitySet{2, Qm, FT}, C_mag::Int, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}, ch2::FT) where {Qm, FT, C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, kt)
    @inbounds for g in 1:h
        _copy_split_mag_cell!(g_src, B0_arr, _make_ci_2d(axis, k0 + g, kt), I_b, lat_m, C_mag, vc, ch2)
    end
end

@kernel function _extrap_split_mag_3d_kernel!(g_src, @Const(B0_arr), lat_m::VelocitySet{3, Qm, FT}, C_mag::Int, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}, ch2::FT) where {Qm, FT, C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, k1, k2)
    @inbounds for g in 1:h
        _copy_split_mag_cell!(g_src, B0_arr, _make_ci_3d(axis, k0 + g, k1, k2), I_b, lat_m, C_mag, vc, ch2)
    end
end

function _apply_face_mag_bc!(
        bc::ExtrapolationOutflowBoundary, g_src, grid::UniformGrid{1, FT}, lat_m::VelocitySet{1, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 3)
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k0 = side == 1 ? 0 : (h + Nx)
    if bc.extrapolate_total_B && B0_arr !== nothing
        if !use_ka && backend isa CPU && g_src isa Array
            I_b = CartesianIndex(k_b)
            for g in 1:h
                _copy_split_mag_cell!(g_src, B0_arr, CartesianIndex(k0 + g), I_b, lat_m, C_mag, vc, ch2)
            end
        else
            k = _extrap_split_mag_1d_kernel!(backend)
            k(g_src, B0_arr, lat_m, C_mag, k_b, k0, vc, ch2; ndrange = (h,))
        end
    elseif !use_ka && backend isa CPU && g_src isa Array
        I_b = CartesianIndex(k_b)
        for g in 1:h
            _copy_mag_cell!(g_src, CartesianIndex(k0 + g), I_b, Qm, C_mag)
        end
    else
        k = _extrap_mag_1d_kernel!(backend)
        k(g_src, Qm, C_mag, k_b, k0; ndrange = (h,))
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::ExtrapolationOutflowBoundary, g_src, grid::UniformGrid{2, FT}, lat_m::VelocitySet{2, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 4)
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if bc.extrapolate_total_B && B0_arr !== nothing
        if !use_ka && backend isa CPU && g_src isa Array
            args = (g_src, B0_arr, lat_m, C_mag, h, k_b, k0, axis, ch2)
            @_cpu_batch for kt in 1:Nt_tot
                I_b = _make_ci_2d(args[8], args[6], kt)
                for g in 1:args[5]
                    _copy_split_mag_cell!(args[1], args[2], _make_ci_2d(args[8], args[7] + g, kt), I_b, args[3], args[4], vc, args[9])
                end
            end
        else
            k = _launch_ka(_extrap_split_mag_2d_kernel!, backend, Val(1))
            k(g_src, B0_arr, lat_m, C_mag, h, N_ax, axis, side, vc, ch2; ndrange = (Nt_tot,))
        end
    elseif !use_ka && backend isa CPU && g_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            I_b = _make_ci_2d(axis, k_b, kt)
            for g in 1:h
                _copy_mag_cell!(g_src, _make_ci_2d(axis, k0 + g, kt), I_b, Qm, C_mag)
            end
        end
    else
        k = _launch_ka(_extrap_mag_2d_kernel!, backend, Val(1))
        k(g_src, Qm, C_mag, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::ExtrapolationOutflowBoundary, g_src, grid::UniformGrid{3, FT}, lat_m::VelocitySet{3, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 5)
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if bc.extrapolate_total_B && B0_arr !== nothing
        if !use_ka && backend isa CPU && g_src isa Array
            args = (g_src, B0_arr, lat_m, C_mag, h, k_b, k0, axis, N1_tot, ch2)
            @_cpu_batch for lin in 1:(N1_tot * N2_tot)
                k1 = mod1(lin, args[9])
                k2 = fld1(lin, args[9])
                I_b = _make_ci_3d(args[8], args[6], k1, k2)
                for g in 1:args[5]
                    _copy_split_mag_cell!(args[1], args[2], _make_ci_3d(args[8], args[7] + g, k1, k2), I_b, args[3], args[4], vc, args[10])
                end
            end
        else
            k = _launch_ka(_extrap_split_mag_3d_kernel!, backend, Val(2))
            k(g_src, B0_arr, lat_m, C_mag, h, N_ax, axis, side, vc, ch2; ndrange = (N1_tot, N2_tot))
        end
    elseif !use_ka && backend isa CPU && g_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            I_b = _make_ci_3d(axis, k_b, k1, k2)
            for g in 1:h
                _copy_mag_cell!(g_src, _make_ci_3d(axis, k0 + g, k1, k2), I_b, Qm, C_mag)
            end
        end
    else
        k = _launch_ka(_extrap_mag_3d_kernel!, backend, Val(2))
        k(g_src, Qm, C_mag, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@inline function _supersonic_mag_cell(
        lat_m::VelocitySet{D, Qm, FT},
        bc::SupersonicInflowBoundary{C, FT},
        B0_vec::SVector{C, FT},
        ::Val{C_mag},
        ch2::FT,
        u_shift::SVector{C, FT},
    ) where {D, Qm, C, C_mag, FT}
    u_tilde = bc.u_in - u_shift
    B_tot = bc.B_in + B0_vec
    g_vecs = if C_mag > C
        ntuple(
            k -> equilibrium_magnetic_glm(
                lat_m, k, u_tilde, bc.B_in, B_tot, bc.psi_in, ch2, u_shift, Val(C + 1),
            ),
            Val(Qm),
        )
    else
        ntuple(k -> equilibrium_magnetic(lat_m, k, u_tilde, bc.B_in, B_tot), Val(Qm))
    end
    return SMatrix{Qm, C_mag, FT, Qm * C_mag}(
        ntuple(Val(Qm * C_mag)) do idx
            k = mod1(idx, Qm)
            a = fld1(idx, Qm)
            @inbounds g_vecs[k][a]
        end,
    )
end

function _supersonic_mag_matrix(
        lat_m::VelocitySet{D, Qm, FT},
        bc::SupersonicInflowBoundary{C, FT},
        ::Val{C_mag},
        ch2::FT,
        u_shift::SVector{C, FT},
    ) where {D, Qm, C, C_mag, FT}
    return _supersonic_mag_cell(lat_m, bc, zero(SVector{C, FT}), Val(C_mag), ch2, u_shift)
end

@kernel function _supersonic_split_mag_1d_kernel!(
        g_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat_m::VelocitySet{1, Qm, FT}, k0::Int, ch2::FT, u_shift::SVector{C, FT},
        vc::Val{C}, vc_mag::Val{C_mag},
    ) where {Qm, C, C_mag, FT}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    B0_vec = _read_u_vec(B0_arr, Ig, vc)
    _write_mag_eq_cell!(g_src, Ig, _supersonic_mag_cell(lat_m, bc, B0_vec, vc_mag, ch2, u_shift))
end

@kernel function _supersonic_split_mag_2d_kernel!(
        g_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat_m::VelocitySet{2, Qm, FT}, h::Int, N_ax::Int, axis::Int, side::Int,
        ch2::FT, u_shift::SVector{C, FT}, vc::Val{C}, vc_mag::Val{C_mag},
    ) where {Qm, C, C_mag, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        _write_mag_eq_cell!(g_src, Ig, _supersonic_mag_cell(lat_m, bc, B0_vec, vc_mag, ch2, u_shift))
    end
end

@kernel function _supersonic_split_mag_3d_kernel!(
        g_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat_m::VelocitySet{3, Qm, FT}, h::Int, N_ax::Int, axis::Int, side::Int,
        ch2::FT, u_shift::SVector{C, FT}, vc::Val{C}, vc_mag::Val{C_mag},
    ) where {Qm, C, C_mag, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        _write_mag_eq_cell!(g_src, Ig, _supersonic_mag_cell(lat_m, bc, B0_vec, vc_mag, ch2, u_shift))
    end
end

function _apply_split_supersonic_mag_face!(
        bc::SupersonicInflowBoundary{C, FT}, g_src, B0_arr,
        grid::UniformGrid{1, FT}, lat_m::VelocitySet{1, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, vc_mag::Val{C_mag}, backend, use_ka::Bool,
        ch2::FT, u_shift::SVector{C, FT},
    ) where {Qm, C, C_mag, FT}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    if !use_ka && backend isa CPU && g_src isa Array
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            B0_vec = _read_u_vec(B0_arr, Ig, vc)
            _write_mag_eq_cell!(g_src, Ig, _supersonic_mag_cell(lat_m, bc, B0_vec, vc_mag, ch2, u_shift))
        end
    else
        k = _supersonic_split_mag_1d_kernel!(backend)
        k(g_src, B0_arr, bc, lat_m, k0, ch2, u_shift, vc, vc_mag; ndrange = (h,))
    end
    return nothing
end

function _apply_split_supersonic_mag_face!(
        bc::SupersonicInflowBoundary{C, FT}, g_src, B0_arr,
        grid::UniformGrid{2, FT}, lat_m::VelocitySet{2, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, vc_mag::Val{C_mag}, backend, use_ka::Bool,
        ch2::FT, u_shift::SVector{C, FT},
    ) where {Qm, C, C_mag, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        args = (g_src, B0_arr, bc, lat_m, h, k0, axis, ch2, u_shift)
        @_cpu_batch for kt in 1:Nt_tot
            for g in 1:args[5]
                Ig = _make_ci_2d(args[7], args[6] + g, kt)
                B0_vec = _read_u_vec(args[2], Ig, vc)
                _write_mag_eq_cell!(args[1], Ig, _supersonic_mag_cell(args[4], args[3], B0_vec, vc_mag, args[8], args[9]))
            end
        end
    else
        k = _launch_ka(_supersonic_split_mag_2d_kernel!, backend, Val(1))
        k(g_src, B0_arr, bc, lat_m, h, N_ax, axis, side, ch2, u_shift, vc, vc_mag; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_split_supersonic_mag_face!(
        bc::SupersonicInflowBoundary{C, FT}, g_src, B0_arr,
        grid::UniformGrid{3, FT}, lat_m::VelocitySet{3, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, vc_mag::Val{C_mag}, backend, use_ka::Bool,
        ch2::FT, u_shift::SVector{C, FT},
    ) where {Qm, C, C_mag, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        args = (g_src, B0_arr, bc, lat_m, h, k0, axis, N1_tot, ch2, u_shift)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[8])
            k2 = fld1(lin, args[8])
            for g in 1:args[5]
                Ig = _make_ci_3d(args[7], args[6] + g, k1, k2)
                B0_vec = _read_u_vec(args[2], Ig, vc)
                _write_mag_eq_cell!(args[1], Ig, _supersonic_mag_cell(args[4], args[3], B0_vec, vc_mag, args[9], args[10]))
            end
        end
    else
        k = _launch_ka(_supersonic_split_mag_3d_kernel!, backend, Val(2))
        k(g_src, B0_arr, bc, lat_m, h, N_ax, axis, side, ch2, u_shift, vc, vc_mag; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@kernel function _const_mag_1d_kernel!(g_src, g_mat::SMatrix{Qm, C_mag, FT}, k0::Int) where {Qm, C_mag, FT}
    g = @index(Global, Linear)
    _write_mag_eq_cell!(g_src, CartesianIndex(k0 + g), g_mat)
end

function _apply_face_mag_bc!(
        bc::SupersonicInflowBoundary{C, FT}, g_src, grid::UniformGrid{1, FT}, lat_m::VelocitySet{1, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, u_shift::SVector{C, FT} = zero(SVector{C, FT}), B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 3)
    if B0_arr !== nothing && !isempty(B0_arr)
        if C_mag > C
            _apply_split_supersonic_mag_face!(bc, g_src, B0_arr, grid, lat_m, axis, side, vc, Val(C + 1), backend, use_ka, ch2, u_shift)
        else
            _apply_split_supersonic_mag_face!(bc, g_src, B0_arr, grid, lat_m, axis, side, vc, vc, backend, use_ka, ch2, u_shift)
        end
        return nothing
    end
    g_mat = C_mag > C ? _supersonic_mag_matrix(lat_m, bc, Val(C + 1), ch2, u_shift) :
        _supersonic_mag_matrix(lat_m, bc, Val(C), ch2, u_shift)
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    if !use_ka && backend isa CPU && g_src isa Array
        for g in 1:h
            _write_mag_eq_cell!(g_src, CartesianIndex(k0 + g), g_mat)
        end
    else
        k = _const_mag_1d_kernel!(backend)
        k(g_src, g_mat, k0; ndrange = (h,))
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::SupersonicInflowBoundary{C, FT}, g_src, grid::UniformGrid{2, FT}, lat_m::VelocitySet{2, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, u_shift::SVector{C, FT} = zero(SVector{C, FT}), B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 4)
    if B0_arr !== nothing && !isempty(B0_arr)
        if C_mag > C
            _apply_split_supersonic_mag_face!(bc, g_src, B0_arr, grid, lat_m, axis, side, vc, Val(C + 1), backend, use_ka, ch2, u_shift)
        else
            _apply_split_supersonic_mag_face!(bc, g_src, B0_arr, grid, lat_m, axis, side, vc, vc, backend, use_ka, ch2, u_shift)
        end
        return nothing
    end
    g_mat = C_mag > C ? _supersonic_mag_matrix(lat_m, bc, Val(C + 1), ch2, u_shift) :
        _supersonic_mag_matrix(lat_m, bc, Val(C), ch2, u_shift)
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            for g in 1:h
                _write_mag_eq_cell!(g_src, _make_ci_2d(axis, k0 + g, kt), g_mat)
            end
        end
    else
        k = _launch_ka(_const_mag_2d_kernel!, backend, Val(1))
        k(g_src, g_mat, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::SupersonicInflowBoundary{C, FT}, g_src, grid::UniformGrid{3, FT}, lat_m::VelocitySet{3, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, u_shift::SVector{C, FT} = zero(SVector{C, FT}), B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 5)
    if B0_arr !== nothing && !isempty(B0_arr)
        if C_mag > C
            _apply_split_supersonic_mag_face!(bc, g_src, B0_arr, grid, lat_m, axis, side, vc, Val(C + 1), backend, use_ka, ch2, u_shift)
        else
            _apply_split_supersonic_mag_face!(bc, g_src, B0_arr, grid, lat_m, axis, side, vc, vc, backend, use_ka, ch2, u_shift)
        end
        return nothing
    end
    g_mat = C_mag > C ? _supersonic_mag_matrix(lat_m, bc, Val(C + 1), ch2, u_shift) :
        _supersonic_mag_matrix(lat_m, bc, Val(C), ch2, u_shift)
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            for g in 1:h
                _write_mag_eq_cell!(g_src, _make_ci_3d(axis, k0 + g, k1, k2), g_mat)
            end
        end
    else
        k = _launch_ka(_const_mag_3d_kernel!, backend, Val(2))
        k(g_src, g_mat, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@inline function _copy_vec_cell!(arr, I_dst::CartesianIndex{D}, I_src::CartesianIndex{D}, ::Val{C}) where {D, C}
    @inbounds for a in 1:C
        _set_u_comp!(arr, I_dst, a, _get_u_comp(arr, I_src, a))
    end
    return nothing
end
@inline function _write_vec_cell!(arr, I_dst::CartesianIndex{D}, v::SVector{C, FT}) where {D, C, FT}
    @inbounds for a in 1:C
        _set_u_comp!(arr, I_dst, a, v[a])
    end
    return nothing
end

@kernel function _open_vel_2d_kernel!(u, spec, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, kt)
    @inbounds for g in 1:h
        I_g = _make_ci_2d(axis, k0 + g, kt)
        if spec isa SupersonicInflowBoundary
            _write_vec_cell!(u, I_g, spec.u_in)
        else
            _copy_vec_cell!(u, I_g, I_b, vc)
        end
    end
end

@kernel function _open_vel_3d_kernel!(u, spec, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, k1, k2)
    @inbounds for g in 1:h
        I_g = _make_ci_3d(axis, k0 + g, k1, k2)
        if spec isa SupersonicInflowBoundary
            _write_vec_cell!(u, I_g, spec.u_in)
        else
            _copy_vec_cell!(u, I_g, I_b, vc)
        end
    end
end

@kernel function _open_vel_1d_kernel!(u, spec, k_b::Int, k0::Int, vc::Val{C}) where {C}
    g = @index(Global, Linear)
    I_g = CartesianIndex(k0 + g)
    if spec isa SupersonicInflowBoundary
        _write_vec_cell!(u, I_g, spec.u_in)
    else
        _copy_vec_cell!(u, I_g, CartesianIndex(k_b), vc)
    end
end

function _apply_face_vel_bc!(
        bc::Union{SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        u, grid::UniformGrid{1, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k0 = side == 1 ? 0 : (h + Nx)
    if !use_ka && backend isa CPU && u isa Array
        I_b = CartesianIndex(k_b)
        for g in 1:h
            I_g = CartesianIndex(k0 + g)
            if bc isa SupersonicInflowBoundary
                _write_vec_cell!(u, I_g, bc.u_in)
            else
                _copy_vec_cell!(u, I_g, I_b, vc)
            end
        end
    else
        k = _open_vel_1d_kernel!(backend)
        k(u, bc, k_b, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_face_vel_bc!(
        bc::Union{SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        u, grid::UniformGrid{2, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && u isa Array
        @_cpu_batch for kt in 1:Nt_tot
            I_b = _make_ci_2d(axis, k_b, kt)
            for g in 1:h
                I_g = _make_ci_2d(axis, k0 + g, kt)
                if bc isa SupersonicInflowBoundary
                    _write_vec_cell!(u, I_g, bc.u_in)
                else
                    _copy_vec_cell!(u, I_g, I_b, vc)
                end
            end
        end
    else
        k = _launch_ka(_open_vel_2d_kernel!, backend, Val(1))
        k(u, bc, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_vel_bc!(
        bc::Union{SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        u, grid::UniformGrid{3, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && u isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            I_b = _make_ci_3d(axis, k_b, k1, k2)
            for g in 1:h
                I_g = _make_ci_3d(axis, k0 + g, k1, k2)
                if bc isa SupersonicInflowBoundary
                    _write_vec_cell!(u, I_g, bc.u_in)
                else
                    _copy_vec_cell!(u, I_g, I_b, vc)
                end
            end
        end
    else
        k = _launch_ka(_open_vel_3d_kernel!, backend, Val(2))
        k(u, bc, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@inline function _open_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D},
        bc::SupersonicInflowBoundary{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD},
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    T_in = bc.p_in / (bc.rho_in * cparams.R_gas)
    _set_scalar!(rho_arr, I_g, bc.rho_in)
    _set_scalar!(p_arr, I_g, bc.p_in)
    _set_scalar!(T_arr, I_g, T_in)
    _write_vec_cell!(u_arr, I_g, bc.u_in)
    HasMHD && _write_vec_cell!(B_arr, I_g, bc.B_in)
    return nothing
end

@inline function _open_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D},
        ::ExtrapolationOutflowBoundary,
        ::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        vc::Val{C},
    ) where {D, C, FT, HasMHD, SplitB0}
    _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    _set_scalar!(p_arr, I_g, _get_rho(p_arr, I_b))
    _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
    _copy_vec_cell!(u_arr, I_g, I_b, vc)
    if HasMHD
        if SplitB0 && B0_arr !== nothing
            @inbounds for a in 1:C
                _set_u_comp!(B_arr, I_g, a, _get_u_comp(B_arr, I_b, a) + _get_u_comp(B0_arr, I_b, a) - _get_u_comp(B0_arr, I_g, a))
            end
        else
            _copy_vec_cell!(B_arr, I_g, I_b, vc)
        end
    end
    return nothing
end

@kernel function _open_macro_2d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, bc, cparams::CompressibleParams{2, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}
    ) where {C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, kt)
    @inbounds for g in 1:h
        _open_macro_cell!(rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, _make_ci_2d(axis, k0 + g, kt), I_b, bc, cparams, vc)
    end
end

@kernel function _open_macro_3d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, bc, cparams::CompressibleParams{3, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}
    ) where {C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, k1, k2)
    @inbounds for g in 1:h
        _open_macro_cell!(rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, _make_ci_3d(axis, k0 + g, k1, k2), I_b, bc, cparams, vc)
    end
end

@kernel function _open_macro_1d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, bc, cparams::CompressibleParams{1, C, FT},
        k_b::Int, k0::Int, vc::Val{C}
    ) where {C, FT}
    g = @index(Global, Linear)
    _open_macro_cell!(rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, CartesianIndex(k0 + g), CartesianIndex(k_b), bc, cparams, vc)
end

@inline _open_macro_cell!(
    rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr,
    I_g::CartesianIndex{D}, I_b::CartesianIndex{D},
    bc::SupersonicInflowBoundary{C, FT}, cparams::CompressibleParams{D, C, FT, HasMHD}, vc::Val{C},
) where {D, C, FT, HasMHD} = _open_macro_cell!(rho_arr, u_arr, p_arr, T_arr, B_arr, I_g, I_b, bc, cparams, vc)

function _apply_face_comp_macro_bc!(
        bc::Union{SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{1, FT}, cparams::CompressibleParams{1, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        B0_arr = nothing,
    ) where {C, FT}
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k0 = side == 1 ? 0 : (h + Nx)
    if bc isa ExtrapolationOutflowBoundary && bc.extrapolate_total_B && B0_arr !== nothing
        if !use_ka && backend isa CPU && rho_arr isa Array
            I_b = CartesianIndex(k_b)
            for g in 1:h
                _open_macro_cell!(rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, CartesianIndex(k0 + g), I_b, bc, cparams, vc)
            end
        else
            k = _open_macro_1d_kernel!(backend)
            k(rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, bc, cparams, k_b, k0, vc; ndrange = (h,))
        end
    elseif !use_ka && backend isa CPU && rho_arr isa Array
        I_b = CartesianIndex(k_b)
        for g in 1:h
            _open_macro_cell!(rho_arr, u_arr, p_arr, T_arr, B_arr, nothing, CartesianIndex(k0 + g), I_b, bc, cparams, vc)
        end
    else
        k = _open_macro_1d_kernel!(backend)
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, nothing, bc, cparams, k_b, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_face_comp_macro_bc!(
        bc::Union{SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{2, FT}, cparams::CompressibleParams{2, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        B0_arr = nothing,
    ) where {C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if bc isa ExtrapolationOutflowBoundary && bc.extrapolate_total_B && B0_arr !== nothing
        if !use_ka && backend isa CPU && rho_arr isa Array
            args = (rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, bc, cparams, k_b, k0, h, axis)
            @_cpu_batch for kt in 1:Nt_tot
                I_b = _make_ci_2d(args[12], args[9], kt)
                for g in 1:args[11]
                    _open_macro_cell!(args[1], args[2], args[3], args[4], args[5], args[6], _make_ci_2d(args[12], args[10] + g, kt), I_b, args[7], args[8], vc)
                end
            end
        else
            k = _launch_ka(_open_macro_2d_kernel!, backend, Val(1))
            k(rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, bc, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
        end
    elseif !use_ka && backend isa CPU && rho_arr isa Array
        args = (rho_arr, u_arr, p_arr, T_arr, B_arr, nothing, bc, cparams, k_b, k0, h, axis)
        @_cpu_batch for kt in 1:Nt_tot
            I_b = _make_ci_2d(args[12], args[9], kt)
            for g in 1:args[11]
                _open_macro_cell!(args[1], args[2], args[3], args[4], args[5], args[6], _make_ci_2d(args[12], args[10] + g, kt), I_b, args[7], args[8], vc)
            end
        end
    else
        k = _launch_ka(_open_macro_2d_kernel!, backend, Val(1))
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, nothing, bc, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_comp_macro_bc!(
        bc::Union{SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{3, FT}, cparams::CompressibleParams{3, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        B0_arr = nothing,
    ) where {C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if bc isa ExtrapolationOutflowBoundary && bc.extrapolate_total_B && B0_arr !== nothing
        if !use_ka && backend isa CPU && rho_arr isa Array
            args = (rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, bc, cparams, k_b, k0, h, axis, N1_tot)
            @_cpu_batch for lin in 1:(N1_tot * N2_tot)
                k1 = mod1(lin, args[13])
                k2 = fld1(lin, args[13])
                I_b = _make_ci_3d(args[12], args[9], k1, k2)
                for g in 1:args[11]
                    _open_macro_cell!(args[1], args[2], args[3], args[4], args[5], args[6], _make_ci_3d(args[12], args[10] + g, k1, k2), I_b, args[7], args[8], vc)
                end
            end
        else
            k = _launch_ka(_open_macro_3d_kernel!, backend, Val(2))
            k(rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, bc, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
        end
    elseif !use_ka && backend isa CPU && rho_arr isa Array
        args = (rho_arr, u_arr, p_arr, T_arr, B_arr, nothing, bc, cparams, k_b, k0, h, axis, N1_tot)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[13])
            k2 = fld1(lin, args[13])
            I_b = _make_ci_3d(args[12], args[9], k1, k2)
            for g in 1:args[11]
                _open_macro_cell!(args[1], args[2], args[3], args[4], args[5], args[6], _make_ci_3d(args[12], args[10] + g, k1, k2), I_b, args[7], args[8], vc)
            end
        end
    else
        k = _launch_ka(_open_macro_3d_kernel!, backend, Val(2))
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, nothing, bc, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end
