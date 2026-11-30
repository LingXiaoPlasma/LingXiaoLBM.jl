# ------------------------------------------------------------------------------
# Shifted-stencil pull helpers (supports Galilean shift U0 = 0 or U0 != 0)
# ------------------------------------------------------------------------------
@inline _pull_at_shifted(src, lat::VelocitySet{1}, I::CartesianIndex{1}, i::Int, U0::SVector{1, Int}) =
    @inbounds src[I[1] - lat.c[1, i] - U0[1], i]
@inline _pull_at_shifted(src, lat::VelocitySet{2}, I::CartesianIndex{2}, i::Int, U0::SVector{2, Int}) =
    @inbounds src[I[1] - lat.c[1, i] - U0[1], I[2] - lat.c[2, i] - U0[2], i]
@inline _pull_at_shifted(src, lat::VelocitySet{3}, I::CartesianIndex{3}, i::Int, U0::SVector{3, Int}) =
    @inbounds src[I[1] - lat.c[1, i] - U0[1], I[2] - lat.c[2, i] - U0[2], I[3] - lat.c[3, i] - U0[3], i]

@inline function _pull_pop_shifted(
        src, lat::VelocitySet{D, Q, FT}, I::CartesianIndex{D}, U0::SVector{D, Int}
    ) where {D, Q, FT}
    return SVector{Q, FT}(ntuple(i -> _pull_at_shifted(src, lat, I, i, U0), Val(Q)))
end

@inline _pull_mag_shifted_at(src, lat::VelocitySet{1}, I::CartesianIndex{1}, k::Int, a::Int, U0::SVector{1, Int}) =
    @inbounds src[I[1] - lat.c[1, k] - U0[1], k, a]
@inline _pull_mag_shifted_at(src, lat::VelocitySet{2}, I::CartesianIndex{2}, k::Int, a::Int, U0::SVector{2, Int}) =
    @inbounds src[I[1] - lat.c[1, k] - U0[1], I[2] - lat.c[2, k] - U0[2], k, a]
@inline _pull_mag_shifted_at(src, lat::VelocitySet{3}, I::CartesianIndex{3}, k::Int, a::Int, U0::SVector{3, Int}) =
    @inbounds src[I[1] - lat.c[1, k] - U0[1], I[2] - lat.c[2, k] - U0[2], I[3] - lat.c[3, k] - U0[3], k, a]

@inline function _pull_mag_shifted(
        src, lat_m::VelocitySet{D, Qm, FT}, I::CartesianIndex{D}, ::Val{C_mag}, U0::SVector{D, Int}
    ) where {D, Qm, C_mag, FT}
    return SMatrix{Qm, C_mag, FT, Qm * C_mag}(
        ntuple(Val(Qm * C_mag)) do idx
            k = mod1(idx, Qm)
            a = fld1(idx, Qm)
            _pull_mag_shifted_at(src, lat_m, I, k, a, U0)
        end,
    )
end

@inline function _fd_grad_scalar(arr, I::CartesianIndex{1}, ::Val{1}, ::Type{FT}) where {FT}
    ix = I[1]
    return SVector{1, FT}(FT(0.5) * @inbounds(arr[ix + 1] - arr[ix - 1]))
end

@inline function _fd_grad_scalar(arr, I::CartesianIndex{2}, ::Val{2}, ::Type{FT}) where {FT}
    ix, iy = I[1], I[2]
    return SVector{2, FT}(
        FT(0.5) * @inbounds(arr[ix + 1, iy] - arr[ix - 1, iy]),
        FT(0.5) * @inbounds(arr[ix, iy + 1] - arr[ix, iy - 1]),
    )
end

@inline function _fd_grad_scalar(arr, I::CartesianIndex{3}, ::Val{3}, ::Type{FT}) where {FT}
    ix, iy, iz = I[1], I[2], I[3]
    return SVector{3, FT}(
        FT(0.5) * @inbounds(arr[ix + 1, iy, iz] - arr[ix - 1, iy, iz]),
        FT(0.5) * @inbounds(arr[ix, iy + 1, iz] - arr[ix, iy - 1, iz]),
        FT(0.5) * @inbounds(arr[ix, iy, iz + 1] - arr[ix, iy, iz - 1]),
    )
end

# ------------------------------------------------------------------------------
# Cell-level Pass 1 (Pull + Primitive Recovery)
# ------------------------------------------------------------------------------
@inline function _cell_pull_mag_only!(
        g_dst,
        g_src,
        B_arr,
        psi_arr,
        I::CartesianIndex{D},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM},
        vc::Val{C},
    ) where {D, Qm, C, FT, HasMHD, SplitB0, HasGLM}
    if HasGLM
        d_half = sqrt(cparams.glm_damping)
        g_loc = _pull_mag_shifted(g_src, lat_m, I, Val(C + 1), cparams.U0)
        _write_mag!(g_dst, I, g_loc)
        B_evol, psi = extract_magnetic_glm_moment(g_loc, d_half, vc)
        _write_vec!(B_arr, I, B_evol)
        _write_scalar!(psi_arr, I, psi)
    else
        g_loc = _pull_mag_shifted(g_src, lat_m, I, vc, cparams.U0)
        _write_mag!(g_dst, I, g_loc)
        B_evol = extract_magnetic_moment(g_loc)
        _write_vec!(B_arr, I, B_evol)
    end
    return nothing
end

@inline function _cell_pull_moments_hydro_energy!(
        f_dst,
        f_src,
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        h_dst,
        h_src,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        B0_arr,
        floor_hits,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        forcing::AbstractForcing,
        vc::Val{C},
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Q, Qt, C, FT, HasMHD, SplitB0}
    U0 = cparams.U0
    U0_ft = cparams.U0_ft
    f_loc = _pull_pop_shifted(f_src, lat, I, U0)
    _write_pop!(f_dst, I, f_loc)
    B_prev = HasMHD ? _read_vec(B_arr, I, vc, FT) : zero(SVector{C, FT})
    F_vec = _resolve_force(
        forcing, I, origin, dx, halo, max(sum(f_loc), cparams.rho_floor),
        _read_vec(u_arr, I, vc, FT) - U0_ft, B_prev, t, vc, FT,
    )
    rho, u_in, hit_rho = extract_compressible_hydro_moments(lat, f_loc, F_vec, forcing, cparams.rho_floor)

    phi1_loc = (C - D >= 1 && phi1_src !== nothing) ? _pull_pop_shifted(phi1_src, lat_t, I, U0) :
        zero(SVector{Qt, FT})
    if C - D >= 1 && phi1_dst !== nothing && phi1_src !== nothing
        _write_pop!(phi1_dst, I, phi1_loc)
    end
    @inbounds u_t1 = (C - D >= 1 && phi1_src !== nothing) ?
        extract_transverse_moment(lat_t, phi1_loc, rho, F_vec[D + 1], forcing) : zero(FT)

    phi2_loc = (C - D >= 2 && phi2_src !== nothing) ? _pull_pop_shifted(phi2_src, lat_t, I, U0) :
        zero(SVector{Qt, FT})
    if C - D >= 2 && phi2_dst !== nothing && phi2_src !== nothing
        _write_pop!(phi2_dst, I, phi2_loc)
    end
    @inbounds u_t2 = (C - D >= 2 && phi2_src !== nothing) ?
        extract_transverse_moment(lat_t, phi2_loc, rho, F_vec[D + 2], forcing) : zero(FT)

    u_tilde = SVector{C, FT}(
        ntuple(a -> a <= D ? @inbounds(u_in[a]) : (a == D + 1 ? u_t1 : u_t2), vc),
    )

    h_loc = _pull_pop_shifted(h_src, lat, I, U0)
    _write_pop!(h_dst, I, h_loc)
    E_tot_tilde = extract_energy_moment(h_loc)

    B_evol = HasMHD ? _read_vec(B_arr, I, vc, FT) : zero(SVector{C, FT})
    B0_vec = (HasMHD && SplitB0) ? _read_vec(B0_arr, I, vc, FT) : zero(SVector{C, FT})

    p, T, hit_p = extract_compressible_primitives(
        rho, u_tilde, E_tot_tilde, B_evol,
        cparams.inv_mu0, cparams.gamma, cparams.R_gas, cparams.p_floor, Val(HasMHD),
    )

    if hit_rho || hit_p
        @inbounds Atomix.@atomic floor_hits[1] += 1
    end

    u_lab = u_tilde + U0_ft
    E_lab = if HasMHD && SplitB0
        B_tot = B_evol + B0_vec
        u_sq_lab = zero(FT)
        b_sq_tot = zero(FT)
        @inbounds for a in 1:C
            u_sq_lab = @_fma(u_lab[a], u_lab[a], u_sq_lab)
            b_sq_tot = @_fma(B_tot[a], B_tot[a], b_sq_tot)
        end
        p / (cparams.gamma - one(FT)) + FT(0.5) * rho * u_sq_lab + FT(0.5) * cparams.inv_mu0 * b_sq_tot
    else
        u_dot_U0 = zero(FT)
        U0_sq = zero(FT)
        @inbounds for d in 1:D
            u_dot_U0 = @_fma(u_tilde[d], U0_ft[d], u_dot_U0)
            U0_sq = @_fma(U0_ft[d], U0_ft[d], U0_sq)
        end
        E_tot_tilde + rho * (u_dot_U0 + FT(0.5) * U0_sq)
    end

    _write_scalar!(rho_arr, I, rho)
    _write_scalar!(p_arr, I, p)
    _write_scalar!(T_arr, I, T)
    _write_scalar!(E_arr, I, E_lab)
    _write_vec!(u_arr, I, u_lab)
    return nothing
end

@inline function _cell_pull_moments_all!(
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
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        B0_arr,
        psi_arr,
        floor_hits,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing,
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    if HasMHD && g_dst !== nothing && g_src !== nothing
        _cell_pull_mag_only!(g_dst, g_src, B_arr, psi_arr, I, lat_m, cparams, vc)
    end
    _cell_pull_moments_hydro_energy!(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src,
        rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, floor_hits,
        I, lat, lat_t, cparams, forcing, vc, origin, dx, halo, t,
    )
    return nothing
end

# ------------------------------------------------------------------------------
# Cell-level Pass 2 (Gradients + Transport + Collide)
# ------------------------------------------------------------------------------
@inline _les_eddy_viscosity(::NoTurbulenceModel, ::FT, ::SMatrix{D, C, FT}) where {D, C, FT} = zero(FT)

@inline function _les_eddy_viscosity(
        les::SmagorinskyLES{FT0}, rho::FT, grad_u::SMatrix{D, C, FT},
    ) where {FT0, D, C, FT}
    s2 = zero(FT)
    @inbounds for β in 1:D, α in 1:D
        s_ab = FT(0.5) * (grad_u[α, β] + grad_u[β, α])
        s2 = @_fma(s_ab, s_ab, s2)
    end
    if C > D
        @inbounds for c in (D + 1):C, α in 1:D
            g = grad_u[α, c]
            s2 = @_fma(FT(0.5) * g, g, s2)
        end
    end
    abs_S = sqrt(FT(2) * s2)
    cs = FT(les.Cs)
    return rho * (cs * cs) * abs_S
end

@inline function _effective_transport_hydro_energy(
        rho_arr,
        p_arr,
        B_arr,
        B0_arr,
        I::CartesianIndex{D},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor},
        lat_m::VelocitySet{D, Qm, FT},
        rho::FT,
        p::FT,
        B_pert::SVector{C, FT},
        B_tot::SVector{C, FT},
        grad_u::SMatrix{D, C, FT},
        les::AbstractTurbulenceModel,
    ) where {D, Qm, C, FT, HasMHD, SplitB0, HasGLM, HasSensor}
    tau_min = FT(0.500001)
    tau_max = cparams.tau_max
    mu_les = _les_eddy_viscosity(les, rho, grad_u)
    mu_base = (cparams.constant_transport ? cparams.mu_0_visc : p * (cparams.tau_f - FT(0.5))) + mu_les
    kappa_base = (cparams.constant_transport ?
        (cparams.cp * cparams.mu_0_visc / cparams.prandtl) :
        (cparams.cp * p * (cparams.tau_h - FT(0.5)))) + cparams.cp * mu_les / cparams.prandtl
    zeta_base = cparams.zeta_0_visc
    eta_base = HasMHD ? lat_m.cs2 * (cparams.tau_g - FT(0.5)) : zero(FT)

    if HasSensor
        s_shock, s_disc, zeta_art, mu_art, kappa_art, eta_art = evaluate_shock_sensor(
            rho_arr, p_arr, B_arr, B0_arr, grad_u, rho, p, B_pert, I, cparams, B_tot,
        )
        mu_eff = mu_base + mu_art
        zeta_eff = zeta_base + zeta_art
        kappa_eff = kappa_base + kappa_art
        eta_eff = eta_base + eta_art
        tau_f_eff = clamp(FT(0.5) + (mu_eff + FT(0.75) * zeta_eff) / p, tau_min, tau_max)
        tau_h_eff = clamp(FT(0.5) + kappa_eff / (cparams.cp * p), tau_min, tau_max)
        tau_g_eff = HasMHD ? clamp(FT(0.5) + eta_eff * lat_m.inv_cs2, tau_min, tau_max) : cparams.tau_g
        sigma_f = cparams.sigma_hrr * (one(FT) - s_shock)
        sigma_h = (cparams.c_hyper > zero(FT) ? cparams.sigma_hrr : one(FT)) * (one(FT) - s_shock)
        return s_shock, s_disc, tau_f_eff, tau_h_eff, tau_g_eff, mu_eff, zeta_eff, kappa_eff, eta_eff, sigma_f, sigma_h
    else
        tau_f_eff = clamp(FT(0.5) + (mu_base + FT(0.75) * zeta_base) / p, tau_min, tau_max)
        tau_h_eff = clamp(FT(0.5) + kappa_base / (cparams.cp * p), tau_min, tau_max)
        tau_g_eff = cparams.tau_g
        sigma_h = cparams.c_hyper > zero(FT) ? cparams.sigma_hrr : one(FT)
        return zero(FT), zero(FT), tau_f_eff, tau_h_eff, tau_g_eff, mu_base, zeta_base, kappa_base, eta_base, cparams.sigma_hrr, sigma_h
    end
end

@inline function _cell_E1_val(
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        J::CartesianIndex{D},
        cparams::CompressibleParams{D, C, FT, HasMHD},
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    r = _read_scalar(rho_arr, J)
    p_v = _read_scalar(p_arr, J)
    u_l = _read_vec(u_arr, J, vc, FT) - cparams.U0_ft
    u_sq = zero(FT)
    @inbounds for a in 1:C
        u_sq = @_fma(u_l[a], u_l[a], u_sq)
    end
    e_mag = if HasMHD
        b_v = _read_vec(B_arr, J, vc, FT)
        b_sq = zero(FT)
        @inbounds for a in 1:C
            b_sq = @_fma(b_v[a], b_v[a], b_sq)
        end
        FT(0.5) * cparams.inv_mu0 * b_sq
    else
        zero(FT)
    end
    return p_v / (cparams.gamma - one(FT)) + FT(0.5) * r * u_sq + e_mag
end

@inline function _apply_hyper2_dissipation(
        lat::VelocitySet{D, Q, FT},
        f_star::SVector{Q, FT},
        h_star::SVector{Q, FT},
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        solid_mask,
        I::CartesianIndex{D},
        rho::FT,
        u_tilde::SVector{C, FT},
        p::FT,
        E_tot_tilde::FT,
        B_sensor::SVector{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD},
        vc::Val{C},
    ) where {D, Q, C, FT, HasMHD}
    va_sq = HasMHD ? (cparams.inv_mu0 * sum(abs2, B_sensor) / rho) : zero(FT)
    a_sq = cparams.gamma * p / rho + va_sq
    c4v = ntuple(d -> cparams.c_hyper * max(@inbounds(u_tilde[d]) * @inbounds(u_tilde[d]) - a_sq, zero(FT)), Val(D))
    d2r = ntuple(Val(D)) do d
        Jp = _shift_axis_ci(I, d, 1)
        Jm = _shift_axis_ci(I, d, -1)
        rp = (solid_mask !== nothing && @inbounds(solid_mask[Jp])) ? rho : _read_scalar(rho_arr, Jp)
        rm = (solid_mask !== nothing && @inbounds(solid_mask[Jm])) ? rho : _read_scalar(rho_arr, Jm)
        rp - FT(2) * rho + rm
    end
    d2E = ntuple(Val(D)) do d
        Jp = _shift_axis_ci(I, d, 1)
        Jm = _shift_axis_ci(I, d, -1)
        Ep = (solid_mask !== nothing && @inbounds(solid_mask[Jp])) ? E_tot_tilde :
            _cell_E1_val(rho_arr, u_arr, p_arr, B_arr, Jp, cparams, vc)
        Em = (solid_mask !== nothing && @inbounds(solid_mask[Jm])) ? E_tot_tilde :
            _cell_E1_val(rho_arr, u_arr, p_arr, B_arr, Jm, cparams, vc)
        Ep - FT(2) * E_tot_tilde + Em
    end
    f_out = SVector{Q, FT}(
        ntuple(Val(Q)) do i
            @inbounds begin
                fac = lat.w[i] * FT(0.5) * lat.inv_cs4
                sr = zero(FT)
                for d in 1:D
                    cd = FT(lat.c[d, i])
                    sr = @_fma(c4v[d] * d2r[d], @_fma(cd, cd, -lat.cs2), sr)
                end
                f_star[i] - fac * sr
            end
        end,
    )
    h_out = SVector{Q, FT}(
        ntuple(Val(Q)) do i
            @inbounds begin
                fac = lat.w[i] * FT(0.5) * lat.inv_cs4
                sE = zero(FT)
                for d in 1:D
                    cd = FT(lat.c[d, i])
                    sE = @_fma(c4v[d] * d2E[d], @_fma(cd, cd, -lat.cs2), sE)
                end
                h_star[i] - fac * sE
            end
        end,
    )
    return f_out, h_out
end

@inline function _cell_collide_hydro_energy!(
        f_out,
        f_in,
        h_out,
        h_in,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        B_arr,
        B0_arr,
        sensor_arr,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor},
        ::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing,
        filt_arr = nothing,
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Q, Qm, C, FT, HasMHD, SplitB0, HasGLM, HasSensor}
    f_loc = _read_pop(f_in, I, Val(Q), FT)
    h_loc = _read_pop(h_in, I, Val(Q), FT)
    rho = _read_scalar(rho_arr, I)
    p = _read_scalar(p_arr, I)
    u_lab = _read_vec(u_arr, I, vc, FT)
    u_tilde = u_lab - cparams.U0_ft
    E_tot_tilde = extract_energy_moment(h_loc)

    B_evol = HasMHD ? _read_vec(B_arr, I, vc, FT) : zero(SVector{C, FT})
    B0_vec = (HasMHD && SplitB0) ? _read_vec(B0_arr, I, vc, FT) : zero(SVector{C, FT})
    B_pert = B_evol
    B_tot = (HasMHD && SplitB0) ? (B_evol + B0_vec) : B_evol

    grad_u = _fd_grad_u(u_arr, I, vc, FT)
    grad_T = _fd_grad_scalar(T_arr, I, Val(D), FT)
    grad_B = HasMHD ? _fd_grad_u(B_arr, I, vc, FT) : zero(SMatrix{D, C, FT, D * C})

    s_shock, s_disc, tau_f_eff, tau_h_eff, _tau_g_eff, mu_eff, zeta_eff, kappa_eff, eta_eff, sigma_f, sigma_h =
        _effective_transport_hydro_energy(
        rho_arr, p_arr, B_arr, B0_arr, I, cparams, lat_m, rho, p, B_pert, B_tot, grad_u, les,
    )
    if HasSensor
        _write_scalar!(sensor_arr, I, cparams.c_hyper > zero(FT) ? s_disc : s_shock)
    end
    if filt_arr !== nothing && cparams.c_filter > zero(FT)
        fw = evaluate_filter_weight(
            rho_arr, u_arr, p_arr, B_arr, solid_mask, grad_u, rho, p, B_pert, I, cparams, B_tot,
        )
        _write_scalar!(filt_arr, I, fw)
    end

    F_vec = _resolve_force(forcing, I, origin, dx, halo, rho, u_tilde, B_evol, t, vc, FT)
    Phi_corr = if cparams.cubic_corr
        phi_raw = compute_cubic_defect_tensor(
            rho_arr, u_arr, p_arr, grad_u, p, I, lat.cs2, cparams.gamma, cparams.U0_ft, Val(D),
        )
        phi_gated = HasSensor ? (one(FT) - s_disc) * phi_raw : phi_raw
        phi_lim = cparams.c_hyper > zero(FT) ?
            (FT(0.5) * rho * lat.cs2) :
            (FT(0.05) * p / max(tau_f_eff - FT(0.5), FT(0.1)))
        SMatrix{D, D, FT, D * D}(
            ntuple(idx -> clamp(@inbounds(phi_gated[idx]), -phi_lim, phi_lim), Val(D * D)),
        )
    else
        zero(SMatrix{D, D, FT, D * D})
    end

    f_star = collide_compressible_cell(
        lat, f_loc, rho, u_tilde, p, B_evol, B0_vec, cparams.inv_mu0,
        F_vec, forcing, grad_u, Phi_corr, tau_f_eff, mu_eff, zeta_eff, sigma_f,
        Val(HasMHD), Val(SplitB0),
    )

    h_star = collide_energy(
        lat, h_loc, E_tot_tilde, rho, u_tilde, p, B_evol, B0_vec,
        grad_u, grad_T, grad_B, F_vec, forcing,
        cparams.inv_mu0, cparams.gamma, cparams.cp,
        tau_h_eff, mu_eff, zeta_eff, kappa_eff, eta_eff, sigma_h,
        Val(HasMHD), Val(SplitB0), cparams.hall_di,
    )

    if cparams.c_hyper > zero(FT)
        f_star, h_star = _apply_hyper2_dissipation(
            lat, f_star, h_star, rho_arr, u_arr, p_arr, B_arr, solid_mask,
            I, rho, u_tilde, p, E_tot_tilde, B_pert, cparams, vc,
        )
    end

    _write_pop!(f_out, I, f_star)
    _write_pop!(h_out, I, h_star)
    return nothing
end

@inline function _cell_collide_transverse_mag!(
        phi1_out,
        phi1_in,
        phi2_out,
        phi2_in,
        g_out,
        g_in,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        psi_arr,
        I::CartesianIndex{D},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor},
        forcing::AbstractForcing,
        vc::Val{C},
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Qt, Qm, C, FT, HasMHD, SplitB0, HasGLM, HasSensor}
    rho = _read_scalar(rho_arr, I)
    p = _read_scalar(p_arr, I)
    u_lab = _read_vec(u_arr, I, vc, FT)
    u_tilde = u_lab - cparams.U0_ft
    B_evol = HasMHD ? _read_vec(B_arr, I, vc, FT) : zero(SVector{C, FT})
    B0_vec = (HasMHD && SplitB0) ? _read_vec(B0_arr, I, vc, FT) : zero(SVector{C, FT})
    B_tot = B_evol + B0_vec
    F_vec = _resolve_force(forcing, I, origin, dx, halo, rho, u_tilde, B_evol, t, vc, FT)
    grad_u = (C > D || HasSensor) ? _fd_grad_u(u_arr, I, vc, FT) : zero(SMatrix{D, C, FT, D * C})

    mu_base = cparams.constant_transport ? cparams.mu_0_visc : p * (cparams.tau_f - FT(0.5))
    eta_base = HasMHD ? lat_m.cs2 * (cparams.tau_g - FT(0.5)) : zero(FT)

    sigma_phi, mu_eff, tau_g_eff = if HasSensor
        _s_sh, s_disc, _zeta_a, mu_art, _kap_a, eta_art = evaluate_shock_sensor(
            rho_arr, p_arr, B_arr, B0_arr, grad_u, rho, p, SplitB0 ? B_evol : B_tot, I, cparams,
        )
        t_g = HasMHD ? clamp(FT(0.5) + (eta_base + eta_art) * lat_m.inv_cs2, FT(0.500001), cparams.tau_max) : cparams.tau_g
        (one(FT) - _s_sh, mu_base + mu_art, t_g)
    else
        (one(FT), mu_base, cparams.tau_g)
    end

    if C > D
        grad_rho = _fd_grad_scalar(rho_arr, I, Val(D), FT)

        if C - D >= 1 && phi1_out !== nothing && phi1_in !== nothing
            phi1_loc = _read_pop(phi1_in, I, Val(Qt), FT)
            a1 = D + 1
            grad_ua1 = SVector{D, FT}(ntuple(β -> @inbounds(grad_u[β, a1]), Val(D)))
            @inbounds flux1 = compute_transverse_flux(
                rho, u_tilde[a1], u_tilde, B_evol[a1], B_evol, B0_vec[a1], B0_vec,
                cparams.inv_mu0, Val(D), Val(HasMHD), Val(SplitB0),
            )
            @inbounds phi1_star = collide_compressible_transverse(
                lat_t, phi1_loc, rho, u_tilde[a1], u_tilde, flux1, grad_ua1, grad_rho,
                F_vec[a1], F_vec, forcing, mu_eff, cparams.tau_max, sigma_phi,
            )
            _write_pop!(phi1_out, I, phi1_star)
        end

        if C - D >= 2 && phi2_out !== nothing && phi2_in !== nothing
            phi2_loc = _read_pop(phi2_in, I, Val(Qt), FT)
            a2 = D + 2
            grad_ua2 = SVector{D, FT}(ntuple(β -> @inbounds(grad_u[β, a2]), Val(D)))
            @inbounds flux2 = compute_transverse_flux(
                rho, u_tilde[a2], u_tilde, B_evol[a2], B_evol, B0_vec[a2], B0_vec,
                cparams.inv_mu0, Val(D), Val(HasMHD), Val(SplitB0),
            )
            @inbounds phi2_star = collide_compressible_transverse(
                lat_t, phi2_loc, rho, u_tilde[a2], u_tilde, flux2, grad_ua2, grad_rho,
                F_vec[a2], F_vec, forcing, mu_eff, cparams.tau_max, sigma_phi,
            )
            _write_pop!(phi2_out, I, phi2_star)
        end
    end

    if HasMHD && g_out !== nothing && g_in !== nothing
        u_ind_tilde = if cparams.hall_di > zero(FT)
            grad_B = _fd_grad_u(B_arr, I, vc, FT)
            u_tilde + compute_hall_drift(grad_B, rho, cparams.hall_di, cparams.inv_mu0)
        else
            u_tilde
        end
        if HasGLM
            d_half = sqrt(cparams.glm_damping)
            psi = _read_scalar(psi_arr, I)
            g_loc = _read_mag(g_in, I, Val(Qm), Val(C + 1), FT)
            tau_psi_eff = cparams.tau_psi > zero(FT) ? cparams.tau_psi : tau_g_eff
            g_star = collide_magnetic_glm(
                tau_g_eff, tau_psi_eff, d_half, cparams.glm_ch2,
                lat_m, g_loc, u_ind_tilde, B_evol, B_tot, psi, cparams.U0_ft, vc,
            )
            _write_mag!(g_out, I, g_star)
        else
            g_loc = _read_mag(g_in, I, Val(Qm), vc, FT)
            g_star = collide_magnetic(tau_g_eff, lat_m, g_loc, u_ind_tilde, B_evol, B_tot, cparams.U0_ft)
            _write_mag!(g_out, I, g_star)
        end
    end
    return nothing
end

@inline function _cell_collide_all!(
        f_out,
        f_in,
        phi1_out,
        phi1_in,
        phi2_out,
        phi2_in,
        h_out,
        h_in,
        g_out,
        g_in,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        B_arr,
        B0_arr,
        psi_arr,
        sensor_arr,
        filt_arr,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing,
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    _cell_collide_hydro_energy!(
        f_out, f_in, h_out, h_in, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, sensor_arr,
        I, lat, lat_m, cparams, coll, forcing, les, vc, solid_mask, filt_arr,
        origin, dx, halo, t,
    )
    if HasMHD || C > D
        _cell_collide_transverse_mag!(
            phi1_out, phi1_in, phi2_out, phi2_in, g_out, g_in,
            rho_arr, u_arr, p_arr, B_arr, B0_arr, psi_arr,
            I, lat_t, lat_m, cparams, forcing, vc,
            origin, dx, halo, t,
        )
    end
    return nothing
end
