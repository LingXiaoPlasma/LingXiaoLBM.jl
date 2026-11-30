# ------------------------------------------------------------------------------
# Time-varying SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer} kernels & dispatch
# ------------------------------------------------------------------------------
@inline function _tv_hydro_eq_cell(
        lat::VelocitySet{D, Q, FT},
        rho_in::FT,
        u_tilde::SVector{C, FT},
        p_val::FT,
        B_in::SVector{C, FT},
        inv_mu0::FT,
        ::Val{HasMHD},
        ::Val{IsComp},
        B0_vec::SVector{C, FT} = zero(SVector{C, FT}),
        ::Val{SplitB0} = Val(false),
    ) where {D, Q, C, FT, HasMHD, IsComp, SplitB0}
    pi_dev = compute_stress_deviator(
        rho_in, u_tilde, p_val, B_in, B0_vec, inv_mu0, lat.cs2,
        Val(D), Val(HasMHD), Val(SplitB0),
    )
    return SVector{Q, FT}(
        ntuple(Val(Q)) do q
            base = equilibrium_hydro(lat, q, rho_in, u_tilde, pi_dev, Val(false))
            if IsComp && D > 1
                @inbounds base + lat.w[q] * hermite3_compressible_equilibrium_term(lat, q, rho_in, u_tilde, p_val)
            else
                base
            end
        end,
    )
end

@inline function _tv_energy_cell(
        lat::VelocitySet{D, Q, FT},
        rho_in::FT,
        u_in::SVector{C, FT},
        p_in::FT,
        B_in::SVector{C, FT},
        B0_vec::SVector{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    u_tilde = u_in - cparams.U0_ft
    u_sq = sum(abs2, u_tilde)
    b_sq = HasMHD ? sum(abs2, B_in) : zero(FT)
    e_mag = HasMHD ? FT(0.5) * cparams.inv_mu0 * b_sq : zero(FT)
    E_tilde = p_in / (cparams.gamma - one(FT)) + FT(0.5) * rho_in * u_sq + e_mag
    q_E, R_E_dev = compute_energy_flux_and_tensor(
        E_tilde, rho_in, u_tilde, p_in, B_in, B0_vec, cparams.inv_mu0, lat.cs2,
        Val(D), Val(HasMHD), Val(SplitB0),
    )
    return SVector{Q, FT}(ntuple(q -> equilibrium_energy(lat, q, E_tilde, q_E, R_E_dev), Val(Q)))
end

@inline function _tv_mag_cell(
        lat_m::VelocitySet{D, Qm, FT},
        u_in::SVector{C, FT},
        B_in::SVector{C, FT},
        psi_in::FT,
        B0_vec::SVector{C, FT},
        ::Val{C_mag},
        ch2::FT,
        u_shift::SVector{C, FT},
    ) where {D, Qm, C, C_mag, FT}
    u_tilde = u_in - u_shift
    B_tot = B_in + B0_vec
    g_vecs = if C_mag > C
        ntuple(
            k -> equilibrium_magnetic_glm(
                lat_m, k, u_tilde, B_in, B_tot, psi_in, ch2, u_shift, Val(C + 1),
            ),
            Val(Qm),
        )
    else
        ntuple(k -> equilibrium_magnetic(lat_m, k, u_tilde, B_in, B_tot, u_shift), Val(Qm))
    end
    return SMatrix{Qm, C_mag, FT, Qm * C_mag}(
        ntuple(Val(Qm * C_mag)) do idx
            k = mod1(idx, Qm)
            a = fld1(idx, Qm)
            @inbounds g_vecs[k][a]
        end,
    )
end

# --- Vectorial hydro (1D, 2D, 3D) ---
@kernel function _tv_vec_1d_kernel!(
        f_src, @Const(B0_arr), dv::InflowDevView{1, C, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0}, k0::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD, SplitB0}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
    B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
    _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
end

@kernel function _tv_vec_2d_kernel!(
        f_src, @Const(B0_arr), dv::InflowDevView{2, C, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD, SplitB0}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, kt, 1, vc)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
        _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
    end
end

@kernel function _tv_vec_3d_kernel!(
        f_src, @Const(B0_arr), dv::InflowDevView{3, C, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD, SplitB0}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, k1, k2, vc)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
        _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
    end
end

function _apply_face_vec_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && f_src isa Array
        rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
            _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
        end
    else
        k = _tv_vec_1d_kernel!(backend)
        k(f_src, B0_arr, dv, lat, cparams, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && f_src isa Array
        args = (f_src, B0_arr, dv.rho, dv.u, dv.p, dv.B, dv.psi, lat, cparams, h, k0, axis, vc, Val(HasMHD && SplitB0), zero(SVector{C, FT}))
        @_cpu_batch for kt in 1:Nt_tot
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[3], args[4], args[5], args[6], args[7], kt, 1, args[13])
            for g in 1:args[10]
                Ig = _make_ci_2d(args[12], args[11] + g, kt)
                B0_vec = args[14] isa Val{true} ? _read_u_vec(args[2], Ig, args[13]) : args[15]
                _write_mag_eq_cell!(args[1], Ig, _vec_eq_cell(args[8], rho_in, u_in, p_in, B_in, B0_vec, args[9]))
            end
        end
    else
        k = _launch_ka(_tv_vec_2d_kernel!, backend, Val(1))
        k(f_src, B0_arr, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && f_src isa Array
        args = (f_src, B0_arr, dv.rho, dv.u, dv.p, dv.B, dv.psi, lat, cparams, h, k0, axis, N1_tot, vc, Val(HasMHD && SplitB0), zero(SVector{C, FT}))
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[13])
            k2 = fld1(lin, args[13])
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[3], args[4], args[5], args[6], args[7], k1, k2, args[14])
            for g in 1:args[10]
                Ig = _make_ci_3d(args[12], args[11] + g, k1, k2)
                B0_vec = args[15] isa Val{true} ? _read_u_vec(args[2], Ig, args[14]) : args[16]
                _write_mag_eq_cell!(args[1], Ig, _vec_eq_cell(args[8], rho_in, u_in, p_in, B_in, B0_vec, args[9]))
            end
        end
    else
        k = _launch_ka(_tv_vec_3d_kernel!, backend, Val(2))
        k(f_src, B0_arr, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

# --- Magnetic g_src (1D, 2D, 3D, with/without B0_arr & GLM) ---
@inline _tv_read_b0(::Nothing, ::CartesianIndex, ::Val{C}, ::Type{FT}) where {C, FT} = zero(SVector{C, FT})
@inline _tv_read_b0(B0_arr, Ig::CartesianIndex, vc::Val{C}, ::Type{FT}) where {C, FT} =
    isempty(B0_arr) ? zero(SVector{C, FT}) : _read_u_vec(B0_arr, Ig, vc)
@inline _tv_read_b0(::Nothing, ::CartesianIndex, ::Val{C}, z_vec::SVector{C, FT}) where {C, FT} = z_vec
@inline _tv_read_b0(B0_arr, Ig::CartesianIndex, vc::Val{C}, z_vec::SVector{C, FT}) where {C, FT} =
    isempty(B0_arr) ? z_vec : _read_u_vec(B0_arr, Ig, vc)
@inline _tv_phi_eq_vec(lat_t::VelocitySet{D, Qt, FT}, rho_ua, flux_a) where {D, Qt, FT} =
    SVector{Qt, FT}(ntuple(k -> equilibrium_transverse(lat_t, k, rho_ua, flux_a), Val(Qt)))

@kernel function _tv_mag_1d_kernel!(
        g_src, @Const(B0_arr), dv::InflowDevView{1, C, FT}, lat_m::VelocitySet{1, Qm, FT},
        k0::Int, ch2::FT, u_shift::SVector{C, FT}, vc::Val{C}, vc_mag::Val{C_mag},
    ) where {Qm, C, C_mag, FT}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    _, u_in, _, B_in, psi_in = _inflow_at(dv, 1, 1, vc)
    B0_vec = _tv_read_b0(B0_arr, Ig, vc, FT)
    _write_mag_eq_cell!(g_src, Ig, _tv_mag_cell(lat_m, u_in, B_in, psi_in, B0_vec, vc_mag, ch2, u_shift))
end

@kernel function _tv_mag_2d_kernel!(
        g_src, @Const(B0_arr), dv::InflowDevView{2, C, FT}, lat_m::VelocitySet{2, Qm, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, ch2::FT, u_shift::SVector{C, FT},
        vc::Val{C}, vc_mag::Val{C_mag},
    ) where {Qm, C, C_mag, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    _, u_in, _, B_in, psi_in = _inflow_at(dv, kt, 1, vc)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = _tv_read_b0(B0_arr, Ig, vc, FT)
        _write_mag_eq_cell!(g_src, Ig, _tv_mag_cell(lat_m, u_in, B_in, psi_in, B0_vec, vc_mag, ch2, u_shift))
    end
end

@kernel function _tv_mag_3d_kernel!(
        g_src, @Const(B0_arr), dv::InflowDevView{3, C, FT}, lat_m::VelocitySet{3, Qm, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, ch2::FT, u_shift::SVector{C, FT},
        vc::Val{C}, vc_mag::Val{C_mag},
    ) where {Qm, C, C_mag, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    _, u_in, _, B_in, psi_in = _inflow_at(dv, k1, k2, vc)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = _tv_read_b0(B0_arr, Ig, vc, FT)
        _write_mag_eq_cell!(g_src, Ig, _tv_mag_cell(lat_m, u_in, B_in, psi_in, B0_vec, vc_mag, ch2, u_shift))
    end
end

function _apply_tv_mag_face!(
        dv::InflowDevView{1, C, FT}, g_src, B0_arr, grid::UniformGrid{1, FT}, lat_m::VelocitySet{1, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, vc_mag::Val{C_mag}, backend, use_ka::Bool,
        ch2::FT, u_shift::SVector{C, FT},
    ) where {Qm, C, C_mag, FT}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    if !use_ka && backend isa CPU && g_src isa Array
        _, u_in, _, B_in, psi_in = _inflow_at(dv, 1, 1, vc)
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            B0_vec = _tv_read_b0(B0_arr, Ig, vc, FT)
            _write_mag_eq_cell!(g_src, Ig, _tv_mag_cell(lat_m, u_in, B_in, psi_in, B0_vec, vc_mag, ch2, u_shift))
        end
    else
        k = _tv_mag_1d_kernel!(backend)
        k(g_src, B0_arr, dv, lat_m, k0, ch2, u_shift, vc, vc_mag; ndrange = (h,))
    end
    return nothing
end

function _apply_tv_mag_face!(
        dv::InflowDevView{2, C, FT}, g_src, B0_arr, grid::UniformGrid{2, FT}, lat_m::VelocitySet{2, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, vc_mag::Val{C_mag}, backend, use_ka::Bool,
        ch2::FT, u_shift::SVector{C, FT},
    ) where {Qm, C, C_mag, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        args = (g_src, B0_arr, dv.u, dv.B, dv.psi, lat_m, h, k0, axis, ch2, u_shift, vc, vc_mag, zero(SVector{C, FT}))
        @_cpu_batch for kt in 1:Nt_tot
            u_in, B_in, psi_in = _inflow_mag_at(args[3], args[4], args[5], kt, 1, args[12])
            for g in 1:args[7]
                Ig = _make_ci_2d(args[9], args[8] + g, kt)
                B0_vec = _tv_read_b0(args[2], Ig, args[12], args[14])
                _write_mag_eq_cell!(args[1], Ig, _tv_mag_cell(args[6], u_in, B_in, psi_in, B0_vec, args[13], args[10], args[11]))
            end
        end
    else
        k = _launch_ka(_tv_mag_2d_kernel!, backend, Val(1))
        k(g_src, B0_arr, dv, lat_m, h, N_ax, axis, side, ch2, u_shift, vc, vc_mag; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_tv_mag_face!(
        dv::InflowDevView{3, C, FT}, g_src, B0_arr, grid::UniformGrid{3, FT}, lat_m::VelocitySet{3, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, vc_mag::Val{C_mag}, backend, use_ka::Bool,
        ch2::FT, u_shift::SVector{C, FT},
    ) where {Qm, C, C_mag, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        args = (g_src, B0_arr, dv.u, dv.B, dv.psi, lat_m, h, k0, axis, N1_tot, ch2, u_shift, vc, vc_mag, zero(SVector{C, FT}))
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[10])
            k2 = fld1(lin, args[10])
            u_in, B_in, psi_in = _inflow_mag_at(args[3], args[4], args[5], k1, k2, args[13])
            for g in 1:args[7]
                Ig = _make_ci_3d(args[9], args[8] + g, k1, k2)
                B0_vec = _tv_read_b0(args[2], Ig, args[13], args[15])
                _write_mag_eq_cell!(args[1], Ig, _tv_mag_cell(args[6], u_in, B_in, psi_in, B0_vec, args[14], args[11], args[12]))
            end
        end
    else
        k = _launch_ka(_tv_mag_3d_kernel!, backend, Val(2))
        k(g_src, B0_arr, dv, lat_m, h, N_ax, axis, side, ch2, u_shift, vc, vc_mag; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        g_src, grid::UniformGrid{1, FT}, lat_m::VelocitySet{1, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, u_shift::SVector{C, FT} = zero(SVector{C, FT}), B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 3)
    if C_mag > C
        _apply_tv_mag_face!(bc.profile.dev_view, g_src, B0_arr, grid, lat_m, axis, side, vc, Val(C + 1), backend, use_ka, ch2, u_shift)
    else
        _apply_tv_mag_face!(bc.profile.dev_view, g_src, B0_arr, grid, lat_m, axis, side, vc, vc, backend, use_ka, ch2, u_shift)
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        g_src, grid::UniformGrid{2, FT}, lat_m::VelocitySet{2, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, u_shift::SVector{C, FT} = zero(SVector{C, FT}), B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 4)
    if C_mag > C
        _apply_tv_mag_face!(bc.profile.dev_view, g_src, B0_arr, grid, lat_m, axis, side, vc, Val(C + 1), backend, use_ka, ch2, u_shift)
    else
        _apply_tv_mag_face!(bc.profile.dev_view, g_src, B0_arr, grid, lat_m, axis, side, vc, vc, backend, use_ka, ch2, u_shift)
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        g_src, grid::UniformGrid{3, FT}, lat_m::VelocitySet{3, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, u_shift::SVector{C, FT} = zero(SVector{C, FT}), B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 5)
    if C_mag > C
        _apply_tv_mag_face!(bc.profile.dev_view, g_src, B0_arr, grid, lat_m, axis, side, vc, Val(C + 1), backend, use_ka, ch2, u_shift)
    else
        _apply_tv_mag_face!(bc.profile.dev_view, g_src, B0_arr, grid, lat_m, axis, side, vc, vc, backend, use_ka, ch2, u_shift)
    end
    return nothing
end

# --- Macroscopic fields (rho, u, p, T, B, psi) ---
@kernel function _tv_macro_1d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, dv::InflowDevView{1, C, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD}, k0::Int, vc::Val{C},
    ) where {C, FT, HasMHD}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
    _set_scalar!(rho_arr, Ig, rho_in)
    _set_scalar!(p_arr, Ig, p_in)
    _set_scalar!(T_arr, Ig, p_in / (rho_in * cparams.R_gas))
    _write_vec_cell!(u_arr, Ig, u_in)
    HasMHD && _write_vec_cell!(B_arr, Ig, B_in)
end

@kernel function _tv_macro_2d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, dv::InflowDevView{2, C, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {C, FT, HasMHD}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, kt, 1, vc)
    T_in = p_in / (rho_in * cparams.R_gas)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        _set_scalar!(rho_arr, Ig, rho_in)
        _set_scalar!(p_arr, Ig, p_in)
        _set_scalar!(T_arr, Ig, T_in)
        _write_vec_cell!(u_arr, Ig, u_in)
        HasMHD && _write_vec_cell!(B_arr, Ig, B_in)
    end
end

@kernel function _tv_macro_3d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, dv::InflowDevView{3, C, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {C, FT, HasMHD}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, k1, k2, vc)
    T_in = p_in / (rho_in * cparams.R_gas)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        _set_scalar!(rho_arr, Ig, rho_in)
        _set_scalar!(p_arr, Ig, p_in)
        _set_scalar!(T_arr, Ig, T_in)
        _write_vec_cell!(u_arr, Ig, u_in)
        HasMHD && _write_vec_cell!(B_arr, Ig, B_in)
    end
end

function _apply_face_comp_macro_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{1, FT}, cparams::CompressibleParams{1, C, FT, HasMHD},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C, FT, HasMHD}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && rho_arr isa Array
        rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
        T_in = p_in / (rho_in * cparams.R_gas)
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            _set_scalar!(rho_arr, Ig, rho_in)
            _set_scalar!(p_arr, Ig, p_in)
            _set_scalar!(T_arr, Ig, T_in)
            _write_vec_cell!(u_arr, Ig, u_in)
            HasMHD && _write_vec_cell!(B_arr, Ig, B_in)
        end
    else
        k = _tv_macro_1d_kernel!(backend)
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, dv, cparams, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_face_comp_macro_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{2, FT}, cparams::CompressibleParams{2, C, FT, HasMHD},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C, FT, HasMHD}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && rho_arr isa Array
        args = (rho_arr, u_arr, p_arr, T_arr, B_arr, dv.rho, dv.u, dv.p, dv.B, dv.psi, cparams, h, k0, axis, vc, Val(HasMHD))
        @_cpu_batch for kt in 1:Nt_tot
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[6], args[7], args[8], args[9], args[10], kt, 1, args[15])
            T_in = p_in / (rho_in * args[11].R_gas)
            for g in 1:args[12]
                Ig = _make_ci_2d(args[14], args[13] + g, kt)
                _set_scalar!(args[1], Ig, rho_in)
                _set_scalar!(args[3], Ig, p_in)
                _set_scalar!(args[4], Ig, T_in)
                _write_vec_cell!(args[2], Ig, u_in)
                args[16] isa Val{true} && _write_vec_cell!(args[5], Ig, B_in)
            end
        end
    else
        k = _launch_ka(_tv_macro_2d_kernel!, backend, Val(1))
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, dv, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_comp_macro_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{3, FT}, cparams::CompressibleParams{3, C, FT, HasMHD},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C, FT, HasMHD}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && rho_arr isa Array
        args = (rho_arr, u_arr, p_arr, T_arr, B_arr, dv.rho, dv.u, dv.p, dv.B, dv.psi, cparams, h, k0, axis, N1_tot, vc, Val(HasMHD))
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[15])
            k2 = fld1(lin, args[15])
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[6], args[7], args[8], args[9], args[10], k1, k2, args[16])
            T_in = p_in / (rho_in * args[11].R_gas)
            for g in 1:args[12]
                Ig = _make_ci_3d(args[14], args[13] + g, k1, k2)
                _set_scalar!(args[1], Ig, rho_in)
                _set_scalar!(args[3], Ig, p_in)
                _set_scalar!(args[4], Ig, T_in)
                _write_vec_cell!(args[2], Ig, u_in)
                args[17] isa Val{true} && _write_vec_cell!(args[5], Ig, B_in)
            end
        end
    else
        k = _launch_ka(_tv_macro_3d_kernel!, backend, Val(2))
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, dv, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

# --- GLM psi ghost fill ---
@kernel function _tv_psi_1d_kernel!(psi_arr, dv::InflowDevView{1, C, FT}, k0::Int) where {C, FT}
    g = @index(Global, Linear)
    _set_scalar!(psi_arr, CartesianIndex(k0 + g), @inbounds(dv.psi[1]))
end

@kernel function _tv_psi_2d_kernel!(psi_arr, dv::InflowDevView{2, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int) where {C, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    pv = @inbounds dv.psi[kt]
    @inbounds for g in 1:h
        _set_scalar!(psi_arr, _make_ci_2d(axis, k0 + g, kt), pv)
    end
end

@kernel function _tv_psi_3d_kernel!(psi_arr, dv::InflowDevView{3, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int) where {C, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    pv = @inbounds dv.psi[k1, k2]
    @inbounds for g in 1:h
        _set_scalar!(psi_arr, _make_ci_3d(axis, k0 + g, k1, k2), pv)
    end
end

function _apply_face_psi_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        psi_arr, grid::UniformGrid{1, FT}, axis::Int, side::Int, backend, use_ka::Bool,
    ) where {C, FT}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && psi_arr isa Array
        pv = @inbounds dv.psi[1]
        for g in 1:h
            _set_scalar!(psi_arr, CartesianIndex(k0 + g), pv)
        end
    else
        k = _tv_psi_1d_kernel!(backend)
        k(psi_arr, dv, k0; ndrange = (h,))
    end
    return nothing
end

function _apply_face_psi_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        psi_arr, grid::UniformGrid{2, FT}, axis::Int, side::Int, backend, use_ka::Bool,
    ) where {C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && psi_arr isa Array
        args = (psi_arr, dv.psi, h, k0, axis)
        @_cpu_batch for kt in 1:Nt_tot
            pv = @inbounds args[2][kt]
            for g in 1:args[3]
                _set_scalar!(args[1], _make_ci_2d(args[5], args[4] + g, kt), pv)
            end
        end
    else
        k = _launch_ka(_tv_psi_2d_kernel!, backend, Val(1))
        k(psi_arr, dv, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_psi_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        psi_arr, grid::UniformGrid{3, FT}, axis::Int, side::Int, backend, use_ka::Bool,
    ) where {C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && psi_arr isa Array
        args = (psi_arr, dv.psi, h, k0, axis, N1_tot)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[6])
            k2 = fld1(lin, args[6])
            pv = @inbounds args[2][k1, k2]
            for g in 1:args[3]
                _set_scalar!(args[1], _make_ci_3d(args[5], args[4] + g, k1, k2), pv)
            end
        end
    else
        k = _launch_ka(_tv_psi_3d_kernel!, backend, Val(2))
        k(psi_arr, dv, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

# --- Velocity ghost fill ---
@kernel function _tv_vel_1d_kernel!(u, dv::InflowDevView{1, C, FT}, k0::Int, vc::Val{C}) where {C, FT}
    g = @index(Global, Linear)
    _, u_in, _, _, _ = _inflow_at(dv, 1, 1, vc)
    _write_vec_cell!(u, CartesianIndex(k0 + g), u_in)
end

@kernel function _tv_vel_2d_kernel!(u, dv::InflowDevView{2, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    _, u_in, _, _, _ = _inflow_at(dv, kt, 1, vc)
    @inbounds for g in 1:h
        _write_vec_cell!(u, _make_ci_2d(axis, k0 + g, kt), u_in)
    end
end

@kernel function _tv_vel_3d_kernel!(u, dv::InflowDevView{3, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    _, u_in, _, _, _ = _inflow_at(dv, k1, k2, vc)
    @inbounds for g in 1:h
        _write_vec_cell!(u, _make_ci_3d(axis, k0 + g, k1, k2), u_in)
    end
end

function _apply_face_vel_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        u, grid::UniformGrid{1, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && u isa Array
        _, u_in, _, _, _ = _inflow_at(dv, 1, 1, vc)
        for g in 1:h
            _write_vec_cell!(u, CartesianIndex(k0 + g), u_in)
        end
    else
        k = _tv_vel_1d_kernel!(backend)
        k(u, dv, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_face_vel_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        u, grid::UniformGrid{2, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && u isa Array
        args = (u, dv.u, h, k0, axis, vc)
        @_cpu_batch for kt in 1:Nt_tot
            u_in = _inflow_u_at(args[2], kt, 1, args[6])
            for g in 1:args[3]
                _write_vec_cell!(args[1], _make_ci_2d(args[5], args[4] + g, kt), u_in)
            end
        end
    else
        k = _launch_ka(_tv_vel_2d_kernel!, backend, Val(1))
        k(u, dv, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_vel_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        u, grid::UniformGrid{3, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && u isa Array
        args = (u, dv.u, h, k0, axis, N1_tot, vc)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[6])
            k2 = fld1(lin, args[6])
            u_in = _inflow_u_at(args[2], k1, k2, args[7])
            for g in 1:args[3]
                _write_vec_cell!(args[1], _make_ci_3d(args[5], args[4] + g, k1, k2), u_in)
            end
        end
    else
        k = _launch_ka(_tv_vel_3d_kernel!, backend, Val(2))
        k(u, dv, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

# --- Hermite compressible hydro f_src, energy h_src, transverse phi_src ---
@kernel function _tv_comp_pop_1d_kernel!(
        pop_src, dv::InflowDevView{1, C, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD}, k0::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD}
    g = @index(Global, Linear)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
    f_eq = _tv_hydro_eq_cell(lat, rho_in, u_in - cparams.U0_ft, p_in, B_in, cparams.inv_mu0, Val(HasMHD), Val(true))
    _write_pop_vec_cell!(pop_src, CartesianIndex(k0 + g), f_eq)
end

@kernel function _tv_comp_pop_2d_kernel!(
        pop_src, dv::InflowDevView{2, C, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, kt, 1, vc)
    f_eq = _tv_hydro_eq_cell(lat, rho_in, u_in - cparams.U0_ft, p_in, B_in, cparams.inv_mu0, Val(HasMHD), Val(true))
    @inbounds for g in 1:h
        _write_pop_vec_cell!(pop_src, _make_ci_2d(axis, k0 + g, kt), f_eq)
    end
end

@kernel function _tv_comp_pop_3d_kernel!(
        pop_src, dv::InflowDevView{3, C, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, k1, k2, vc)
    f_eq = _tv_hydro_eq_cell(lat, rho_in, u_in - cparams.U0_ft, p_in, B_in, cparams.inv_mu0, Val(HasMHD), Val(true))
    @inbounds for g in 1:h
        _write_pop_vec_cell!(pop_src, _make_ci_3d(axis, k0 + g, k1, k2), f_eq)
    end
end

@kernel function _tv_split_comp_pop_1d_kernel!(
        pop_src, @Const(B0_arr), dv::InflowDevView{1, C, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD}, k0::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
    B0_vec = _tv_read_b0(B0_arr, Ig, vc, FT)
    f_eq = _tv_hydro_eq_cell(lat, rho_in, u_in - cparams.U0_ft, p_in, B_in, cparams.inv_mu0, Val(HasMHD), Val(true), B0_vec, Val(true))
    _write_pop_vec_cell!(pop_src, Ig, f_eq)
end

@kernel function _tv_split_comp_pop_2d_kernel!(
        pop_src, @Const(B0_arr), dv::InflowDevView{2, C, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, kt, 1, vc)
    u_t = u_in - cparams.U0_ft
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = _tv_read_b0(B0_arr, Ig, vc, FT)
        f_eq = _tv_hydro_eq_cell(lat, rho_in, u_t, p_in, B_in, cparams.inv_mu0, Val(HasMHD), Val(true), B0_vec, Val(true))
        _write_pop_vec_cell!(pop_src, Ig, f_eq)
    end
end

@kernel function _tv_split_comp_pop_3d_kernel!(
        pop_src, @Const(B0_arr), dv::InflowDevView{3, C, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, k1, k2, vc)
    u_t = u_in - cparams.U0_ft
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = _tv_read_b0(B0_arr, Ig, vc, FT)
        f_eq = _tv_hydro_eq_cell(lat, rho_in, u_t, p_in, B_in, cparams.inv_mu0, Val(HasMHD), Val(true), B0_vec, Val(true))
        _write_pop_vec_cell!(pop_src, Ig, f_eq)
    end
end

function _apply_face_comp_pop_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        pop_src, rho_arr, u_arr, p_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0}, axis::Int, side::Int,
        vc::Val{C}, backend, use_ka::Bool;
        B0_arr = nothing,
    ) where {Q, FT, C, HasMHD, SplitB0}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if HasMHD && SplitB0 && B0_arr !== nothing && !isempty(B0_arr)
        if !use_ka && backend isa CPU && pop_src isa Array
            rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
            u_t = u_in - cparams.U0_ft
            for g in 1:h
                Ig = CartesianIndex(k0 + g)
                B0_vec = _tv_read_b0(B0_arr, Ig, vc, FT)
                f_eq = _tv_hydro_eq_cell(lat, rho_in, u_t, p_in, B_in, cparams.inv_mu0, Val(HasMHD), Val(true), B0_vec, Val(true))
                _write_pop_vec_cell!(pop_src, Ig, f_eq)
            end
        else
            k = _tv_split_comp_pop_1d_kernel!(backend)
            k(pop_src, B0_arr, dv, lat, cparams, k0, vc; ndrange = (h,))
        end
    else
        if !use_ka && backend isa CPU && pop_src isa Array
            rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
            f_eq = _tv_hydro_eq_cell(lat, rho_in, u_in - cparams.U0_ft, p_in, B_in, cparams.inv_mu0, Val(HasMHD), Val(true))
            for g in 1:h
                _write_pop_vec_cell!(pop_src, CartesianIndex(k0 + g), f_eq)
            end
        else
            k = _tv_comp_pop_1d_kernel!(backend)
            k(pop_src, dv, lat, cparams, k0, vc; ndrange = (h,))
        end
    end
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        pop_src, rho_arr, u_arr, p_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0}, axis::Int, side::Int,
        vc::Val{C}, backend, use_ka::Bool;
        B0_arr = nothing,
    ) where {Q, FT, C, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if HasMHD && SplitB0 && B0_arr !== nothing && !isempty(B0_arr)
        if !use_ka && backend isa CPU && pop_src isa Array
            args = (pop_src, B0_arr, dv.rho, dv.u, dv.p, dv.B, dv.psi, lat, cparams, h, k0, axis, vc, Val(HasMHD), zero(SVector{C, FT}))
            @_cpu_batch for kt in 1:Nt_tot
                rho_in, u_in, p_in, B_in, _ = _inflow_at(args[3], args[4], args[5], args[6], args[7], kt, 1, args[13])
                u_t = u_in - args[9].U0_ft
                for g in 1:args[10]
                    Ig = _make_ci_2d(args[12], args[11] + g, kt)
                    B0_vec = _tv_read_b0(args[2], Ig, args[13], args[15])
                    f_eq = _tv_hydro_eq_cell(args[8], rho_in, u_t, p_in, B_in, args[9].inv_mu0, args[14], Val(true), B0_vec, Val(true))
                    _write_pop_vec_cell!(args[1], Ig, f_eq)
                end
            end
        else
            k = _launch_ka(_tv_split_comp_pop_2d_kernel!, backend, Val(1))
            k(pop_src, B0_arr, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
        end
    else
        if !use_ka && backend isa CPU && pop_src isa Array
            args = (pop_src, dv.rho, dv.u, dv.p, dv.B, dv.psi, lat, cparams, h, k0, axis, vc, Val(HasMHD))
            @_cpu_batch for kt in 1:Nt_tot
                rho_in, u_in, p_in, B_in, _ = _inflow_at(args[2], args[3], args[4], args[5], args[6], kt, 1, args[12])
                f_eq = _tv_hydro_eq_cell(args[7], rho_in, u_in - args[8].U0_ft, p_in, B_in, args[8].inv_mu0, args[13], Val(true))
                for g in 1:args[9]
                    _write_pop_vec_cell!(args[1], _make_ci_2d(args[11], args[10] + g, kt), f_eq)
                end
            end
        else
            k = _launch_ka(_tv_comp_pop_2d_kernel!, backend, Val(1))
            k(pop_src, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
        end
    end
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        pop_src, rho_arr, u_arr, p_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0}, axis::Int, side::Int,
        vc::Val{C}, backend, use_ka::Bool;
        B0_arr = nothing,
    ) where {Q, FT, C, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if HasMHD && SplitB0 && B0_arr !== nothing && !isempty(B0_arr)
        if !use_ka && backend isa CPU && pop_src isa Array
            args = (pop_src, B0_arr, dv.rho, dv.u, dv.p, dv.B, dv.psi, lat, cparams, h, k0, axis, N1_tot, vc, Val(HasMHD), zero(SVector{C, FT}))
            @_cpu_batch for lin in 1:(N1_tot * N2_tot)
                k1 = mod1(lin, args[13])
                k2 = fld1(lin, args[13])
                rho_in, u_in, p_in, B_in, _ = _inflow_at(args[3], args[4], args[5], args[6], args[7], k1, k2, args[14])
                u_t = u_in - args[9].U0_ft
                for g in 1:args[10]
                    Ig = _make_ci_3d(args[12], args[11] + g, k1, k2)
                    B0_vec = _tv_read_b0(args[2], Ig, args[14], args[16])
                    f_eq = _tv_hydro_eq_cell(args[8], rho_in, u_t, p_in, B_in, args[9].inv_mu0, args[15], Val(true), B0_vec, Val(true))
                    _write_pop_vec_cell!(args[1], Ig, f_eq)
                end
            end
        else
            k = _launch_ka(_tv_split_comp_pop_3d_kernel!, backend, Val(2))
            k(pop_src, B0_arr, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
        end
    else
        if !use_ka && backend isa CPU && pop_src isa Array
            args = (pop_src, dv.rho, dv.u, dv.p, dv.B, dv.psi, lat, cparams, h, k0, axis, N1_tot, vc, Val(HasMHD))
            @_cpu_batch for lin in 1:(N1_tot * N2_tot)
                k1 = mod1(lin, args[12])
                k2 = fld1(lin, args[12])
                rho_in, u_in, p_in, B_in, _ = _inflow_at(args[2], args[3], args[4], args[5], args[6], k1, k2, args[13])
                f_eq = _tv_hydro_eq_cell(args[7], rho_in, u_in - args[8].U0_ft, p_in, B_in, args[8].inv_mu0, args[14], Val(true))
                for g in 1:args[9]
                    _write_pop_vec_cell!(args[1], _make_ci_3d(args[11], args[10] + g, k1, k2), f_eq)
                end
            end
        else
            k = _launch_ka(_tv_comp_pop_3d_kernel!, backend, Val(2))
            k(pop_src, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
        end
    end
    return nothing
end

@kernel function _tv_energy_1d_kernel!(
        h_src, @Const(B0_arr), dv::InflowDevView{1, C, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0}, k0::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD, SplitB0}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
    B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
    _write_pop_vec_cell!(h_src, Ig, _tv_energy_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
end

@kernel function _tv_energy_2d_kernel!(
        h_src, @Const(B0_arr), dv::InflowDevView{2, C, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD, SplitB0}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, kt, 1, vc)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
        _write_pop_vec_cell!(h_src, Ig, _tv_energy_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
    end
end

@kernel function _tv_energy_3d_kernel!(
        h_src, @Const(B0_arr), dv::InflowDevView{3, C, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD, SplitB0}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, k1, k2, vc)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
        _write_pop_vec_cell!(h_src, Ig, _tv_energy_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
    end
end

function _apply_face_energy_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && h_src isa Array
        rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
            _write_pop_vec_cell!(h_src, Ig, _tv_energy_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
        end
    else
        k = _tv_energy_1d_kernel!(backend)
        k(h_src, B0_arr, dv, lat, cparams, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_face_energy_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && h_src isa Array
        args = (h_src, B0_arr, dv.rho, dv.u, dv.p, dv.B, dv.psi, lat, cparams, h, k0, axis, vc, Val(HasMHD && SplitB0), zero(SVector{C, FT}))
        @_cpu_batch for kt in 1:Nt_tot
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[3], args[4], args[5], args[6], args[7], kt, 1, args[13])
            for g in 1:args[10]
                Ig = _make_ci_2d(args[12], args[11] + g, kt)
                B0_vec = args[14] isa Val{true} ? _read_u_vec(args[2], Ig, args[13]) : args[15]
                _write_pop_vec_cell!(args[1], Ig, _tv_energy_cell(args[8], rho_in, u_in, p_in, B_in, B0_vec, args[9]))
            end
        end
    else
        k = _launch_ka(_tv_energy_2d_kernel!, backend, Val(1))
        k(h_src, B0_arr, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_energy_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && h_src isa Array
        args = (h_src, B0_arr, dv.rho, dv.u, dv.p, dv.B, dv.psi, lat, cparams, h, k0, axis, N1_tot, vc, Val(HasMHD && SplitB0), zero(SVector{C, FT}))
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[13])
            k2 = fld1(lin, args[13])
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[3], args[4], args[5], args[6], args[7], k1, k2, args[14])
            for g in 1:args[10]
                Ig = _make_ci_3d(args[12], args[11] + g, k1, k2)
                B0_vec = args[15] isa Val{true} ? _read_u_vec(args[2], Ig, args[14]) : args[16]
                _write_pop_vec_cell!(args[1], Ig, _tv_energy_cell(args[8], rho_in, u_in, p_in, B_in, B0_vec, args[9]))
            end
        end
    else
        k = _launch_ka(_tv_energy_3d_kernel!, backend, Val(2))
        k(h_src, B0_arr, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@kernel function _tv_phi_1d_kernel!(
        phi_src, @Const(B0_arr), dv::InflowDevView{1, C, FT}, lat_t::VelocitySet{1, Qt, FT},
        inv_mu0::FT, u_shift::SVector{C, FT}, k0::Int, a_comp::Int, vc::Val{C},
        vmhd::Val{HasMHD}, vsplit::Val{SplitB0},
    ) where {Qt, C, FT, HasMHD, SplitB0}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    rho_in, u_in, _, B_in, _ = _inflow_at(dv, 1, 1, vc)
    u_tilde = u_in - u_shift
    B0_vec = (HasMHD && SplitB0) ? _tv_read_b0(B0_arr, Ig, vc, FT) : zero(SVector{C, FT})
    flux_a = compute_transverse_flux(
        rho_in, @inbounds(u_tilde[a_comp]), u_tilde, @inbounds(B_in[a_comp]), B_in,
        @inbounds(B0_vec[a_comp]), B0_vec, inv_mu0, Val(1), vmhd, vsplit,
    )
    rho_ua = rho_in * @inbounds(u_tilde[a_comp])
    phi_eq = SVector{Qt, FT}(ntuple(k -> equilibrium_transverse(lat_t, k, rho_ua, flux_a), Val(Qt)))
    _write_pop_vec_cell!(phi_src, Ig, phi_eq)
end

@kernel function _tv_phi_2d_kernel!(
        phi_src, @Const(B0_arr), dv::InflowDevView{2, C, FT}, lat_t::VelocitySet{2, Qt, FT},
        inv_mu0::FT, u_shift::SVector{C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, a_comp::Int,
        vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0},
    ) where {Qt, C, FT, HasMHD, SplitB0}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, _, B_in, _ = _inflow_at(dv, kt, 1, vc)
    u_tilde = u_in - u_shift
    rho_ua = rho_in * @inbounds(u_tilde[a_comp])
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = (HasMHD && SplitB0) ? _tv_read_b0(B0_arr, Ig, vc, FT) : zero(SVector{C, FT})
        flux_a = compute_transverse_flux(
            rho_in, u_tilde[a_comp], u_tilde, B_in[a_comp], B_in,
            B0_vec[a_comp], B0_vec, inv_mu0, Val(2), vmhd, vsplit,
        )
        phi_eq = SVector{Qt, FT}(ntuple(k -> equilibrium_transverse(lat_t, k, rho_ua, flux_a), Val(Qt)))
        _write_pop_vec_cell!(phi_src, Ig, phi_eq)
    end
end

function _apply_face_phi_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0::FT,
        grid::UniformGrid{1, FT}, lat_t::VelocitySet{1, Qt, FT}, axis::Int, side::Int,
        a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}, backend, use_ka::Bool;
        u_shift::SVector{C, FT} = zero(SVector{C, FT}),
    ) where {Qt, FT, C, HasMHD, SplitB0}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && phi_src isa Array
        rho_in, u_in, _, B_in, _ = _inflow_at(dv, 1, 1, vc)
        u_tilde = u_in - u_shift
        rho_ua = rho_in * @inbounds(u_tilde[a_comp])
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            B0_vec = (HasMHD && SplitB0) ? _tv_read_b0(B0_arr, Ig, vc, FT) : zero(SVector{C, FT})
            flux_a = compute_transverse_flux(
                rho_in, @inbounds(u_tilde[a_comp]), u_tilde, @inbounds(B_in[a_comp]), B_in,
                @inbounds(B0_vec[a_comp]), B0_vec, inv_mu0, Val(1), vmhd, vsplit,
            )
            phi_eq = SVector{Qt, FT}(ntuple(k -> equilibrium_transverse(lat_t, k, rho_ua, flux_a), Val(Qt)))
            _write_pop_vec_cell!(phi_src, Ig, phi_eq)
        end
    else
        k = _tv_phi_1d_kernel!(backend)
        k(phi_src, B0_arr, dv, lat_t, inv_mu0, u_shift, k0, a_comp, vc, vmhd, vsplit; ndrange = (h,))
    end
    return nothing
end

function _apply_face_phi_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0::FT,
        grid::UniformGrid{2, FT}, lat_t::VelocitySet{2, Qt, FT}, axis::Int, side::Int,
        a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}, backend, use_ka::Bool;
        u_shift::SVector{C, FT} = zero(SVector{C, FT}),
    ) where {Qt, FT, C, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && phi_src isa Array
        args = (phi_src, B0_arr, dv.rho, dv.u, dv.p, dv.B, dv.psi, lat_t, inv_mu0, u_shift, h, k0, axis, a_comp, vc, vmhd, vsplit, Val(HasMHD && SplitB0), zero(SVector{C, FT}))
        @_cpu_batch for kt in 1:Nt_tot
            rho_in, u_in, _, B_in, _ = _inflow_at(args[3], args[4], args[5], args[6], args[7], kt, 1, args[15])
            u_tilde = u_in - args[10]
            rho_ua = rho_in * @inbounds(u_tilde[args[14]])
            for g in 1:args[11]
                Ig = _make_ci_2d(args[13], args[12] + g, kt)
                B0_vec = args[18] isa Val{true} ? _tv_read_b0(args[2], Ig, args[15], args[19]) : args[19]
                flux_a = compute_transverse_flux(
                    rho_in, @inbounds(u_tilde[args[14]]), u_tilde, @inbounds(B_in[args[14]]), B_in,
                    @inbounds(B0_vec[args[14]]), B0_vec, args[9], Val(2), args[16], args[17],
                )
                phi_eq = _tv_phi_eq_vec(args[8], rho_ua, flux_a)
                _write_pop_vec_cell!(args[1], Ig, phi_eq)
            end
        end
    else
        k = _launch_ka(_tv_phi_2d_kernel!, backend, Val(1))
        k(phi_src, B0_arr, dv, lat_t, inv_mu0, u_shift, h, N_ax, axis, side, a_comp, vc, vmhd, vsplit; ndrange = (Nt_tot,))
    end
    return nothing
end
