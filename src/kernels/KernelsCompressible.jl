module KernelsCompressible

using Atomix: Atomix
using KernelAbstractions: @Const, @index, @kernel, synchronize
using StaticArrays: SMatrix, SVector
using ..Collisions:
    AbstractCollisionModel,
    collide_compressible_cell,
    collide_compressible_transverse,
    collide_energy,
    collide_magnetic
using ..CompressibleConfig: CompressibleParams
using ..CubicDefect: _shift_axis_ci, compute_cubic_defect_tensor
using ..Equilibrium: compute_hall_drift, compute_transverse_flux
using ..Forcing: AbstractForcing, eval_body_force
using ..ShockSensor: evaluate_filter_weight, evaluate_shock_sensor
using ..Grids: UniformGrid, interior_range
using ..KernelsHydroCPU:
    _fd_grad_u,
    _read_pop,
    _read_scalar,
    _read_vec,
    _write_pop!,
    _write_scalar!,
    _write_vec!
using ..KernelsMHDCPU:
    _read_mag,
    _write_mag!
using ..LatticeGLM: collide_magnetic_glm, extract_magnetic_glm_moment
using ..Lattices: VelocitySet
using ..Moments:
    extract_compressible_hydro_moments,
    extract_compressible_primitives,
    extract_energy_moment,
    extract_magnetic_moment,
    extract_transverse_moment
using ..TimerUtils: @_cpu_batch, @_fma
using ..TurbulenceLES: AbstractTurbulenceModel

export _pull_pop_shifted,
    _pull_mag_shifted,
    _fd_grad_scalar,
    compressible_pull_moments_cpu!,
    compressible_pull_moments_ka!,
    compressible_collide_cpu!,
    compressible_collide_ka!,
    compressible_stabilize_cpu!,
    compressible_stabilize_ka!,
    compressible_filter_cpu!,
    compressible_filter_ka!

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
    ) where {D, Q, Qt, C, FT, HasMHD, SplitB0}
    U0 = cparams.U0
    U0_ft = cparams.U0_ft
    f_loc = _pull_pop_shifted(f_src, lat, I, U0)
    _write_pop!(f_dst, I, f_loc)
    F_vec = eval_body_force(forcing, vc, FT)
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
        I, lat, lat_t, cparams, forcing, vc,
    )
    return nothing
end

# ------------------------------------------------------------------------------
# Cell-level Pass 2 (Gradients + Transport + Collide)
# ------------------------------------------------------------------------------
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
        B_tot::SVector{C, FT},
        grad_u::SMatrix{D, C, FT},
        ::AbstractTurbulenceModel,
    ) where {D, Qm, C, FT, HasMHD, SplitB0, HasGLM, HasSensor}
    tau_min = FT(0.500001)
    tau_max = cparams.tau_max
    mu_base = cparams.constant_transport ? cparams.mu_0_visc : p * (cparams.tau_f - FT(0.5))
    kappa_base = cparams.constant_transport ?
        (cparams.cp * cparams.mu_0_visc / cparams.prandtl) :
        (cparams.cp * p * (cparams.tau_h - FT(0.5)))
    zeta_base = cparams.zeta_0_visc
    eta_base = HasMHD ? lat_m.cs2 * (cparams.tau_g - FT(0.5)) : zero(FT)

    if HasSensor
        s_shock, s_disc, zeta_art, mu_art, kappa_art, eta_art = evaluate_shock_sensor(
            rho_arr, p_arr, B_arr, B0_arr, grad_u, rho, p, B_tot, I, cparams,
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
    B_sensor = SplitB0 ? B_evol : B_evol + B0_vec

    grad_u = _fd_grad_u(u_arr, I, vc, FT)
    grad_T = _fd_grad_scalar(T_arr, I, Val(D), FT)
    grad_B = HasMHD ? _fd_grad_u(B_arr, I, vc, FT) : zero(SMatrix{D, C, FT, D * C})

    s_shock, s_disc, tau_f_eff, tau_h_eff, _tau_g_eff, mu_eff, zeta_eff, kappa_eff, eta_eff, sigma_f, sigma_h =
        _effective_transport_hydro_energy(
        rho_arr, p_arr, B_arr, B0_arr, I, cparams, lat_m, rho, p, B_sensor, grad_u, les,
    )
    if HasSensor
        _write_scalar!(sensor_arr, I, cparams.c_hyper > zero(FT) ? s_disc : s_shock)
    end
    if filt_arr !== nothing && cparams.c_filter > zero(FT)
        fw = evaluate_filter_weight(
            rho_arr, u_arr, p_arr, B_arr, solid_mask, grad_u, rho, p, B_sensor, I, cparams,
        )
        _write_scalar!(filt_arr, I, fw)
    end

    F_vec = eval_body_force(forcing, vc, FT)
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
            I, rho, u_tilde, p, E_tot_tilde, B_sensor, cparams, vc,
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
    ) where {D, Qt, Qm, C, FT, HasMHD, SplitB0, HasGLM, HasSensor}
    rho = _read_scalar(rho_arr, I)
    p = _read_scalar(p_arr, I)
    u_lab = _read_vec(u_arr, I, vc, FT)
    u_tilde = u_lab - cparams.U0_ft
    B_evol = HasMHD ? _read_vec(B_arr, I, vc, FT) : zero(SVector{C, FT})
    B0_vec = (HasMHD && SplitB0) ? _read_vec(B0_arr, I, vc, FT) : zero(SVector{C, FT})
    B_tot = B_evol + B0_vec
    F_vec = eval_body_force(forcing, vc, FT)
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
    ) where {D, Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    _cell_collide_hydro_energy!(
        f_out, f_in, h_out, h_in, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, sensor_arr,
        I, lat, lat_m, cparams, coll, forcing, les, vc, solid_mask, filt_arr,
    )
    if HasMHD || C > D
        _cell_collide_transverse_mag!(
            phi1_out, phi1_in, phi2_out, phi2_in, g_out, g_in,
            rho_arr, u_arr, p_arr, B_arr, B0_arr, psi_arr,
            I, lat_t, lat_m, cparams, forcing, vc,
        )
    end
    return nothing
end

# ------------------------------------------------------------------------------
# CPU Polyester drivers (bundle args into stack tuples -> <= 6 captured vars -> 0 B!)
# ------------------------------------------------------------------------------
function compressible_pull_moments_cpu!(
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
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        E_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        floor_hits::Vector{Int},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        lat_t::VelocitySet{1, Qt, FT},
        lat_m::VelocitySet{1, Qm, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing,
    ) where {Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    xr = interior_range(grid, 1)
    if HasMHD && g_dst !== nothing && g_src !== nothing
        @_cpu_batch for ix in xr
            I = CartesianIndex(ix)
            if solid_mask === nothing || !@inbounds(solid_mask[I])
                _cell_pull_mag_only!(g_dst, g_src, B_arr, psi_arr, I, lat_m, cparams, vc)
            end
        end
    end
    bufs = (f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, floor_hits, solid_mask)
    cfg = (lat, lat_t, cparams, forcing)
    @_cpu_batch for ix in xr
        I = CartesianIndex(ix)
        if bufs[17] === nothing || !@inbounds(bufs[17][I])
            _cell_pull_moments_hydro_energy!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
                bufs[9], bufs[10], bufs[11], bufs[12], bufs[13], bufs[14], bufs[15], bufs[16],
                I, cfg[1], cfg[2], cfg[3], cfg[4], vc,
            )
        end
    end
    return nothing
end

function compressible_pull_moments_cpu!(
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
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        E_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        floor_hits::Vector{Int},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        lat_t::VelocitySet{2, Qt, FT},
        lat_m::VelocitySet{2, Qm, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing,
    ) where {Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    if HasMHD && g_dst !== nothing && g_src !== nothing
        @_cpu_batch for iy in yr
            for ix in xr
                I = CartesianIndex(ix, iy)
                if solid_mask === nothing || !@inbounds(solid_mask[I])
                    _cell_pull_mag_only!(g_dst, g_src, B_arr, psi_arr, I, lat_m, cparams, vc)
                end
            end
        end
    end
    bufs = (f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, floor_hits, solid_mask)
    cfg = (lat, lat_t, cparams, forcing)
    @_cpu_batch for iy in yr
        for ix in xr
            I = CartesianIndex(ix, iy)
            if bufs[17] === nothing || !@inbounds(bufs[17][I])
                _cell_pull_moments_hydro_energy!(
                    bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
                    bufs[9], bufs[10], bufs[11], bufs[12], bufs[13], bufs[14], bufs[15], bufs[16],
                    I, cfg[1], cfg[2], cfg[3], cfg[4], vc,
                )
            end
        end
    end
    return nothing
end

function compressible_pull_moments_cpu!(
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
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        E_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        floor_hits::Vector{Int},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        lat_t::VelocitySet{3, Qt, FT},
        lat_m::VelocitySet{3, Qm, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing,
    ) where {Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    xr = interior_range(grid, 1)
    Ny = grid.N[2]
    nyz = Ny * grid.N[3]
    h = grid.halo
    if HasMHD && g_dst !== nothing && g_src !== nothing
        @_cpu_batch for lin_yz in 1:nyz
            iy = h + mod1(lin_yz, Ny)
            iz = h + fld1(lin_yz, Ny)
            for ix in xr
                I = CartesianIndex(ix, iy, iz)
                if solid_mask === nothing || !@inbounds(solid_mask[I])
                    _cell_pull_mag_only!(g_dst, g_src, B_arr, psi_arr, I, lat_m, cparams, vc)
                end
            end
        end
    end
    bufs = (f_dst, f_src, h_dst, h_src, rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, floor_hits, solid_mask)
    cfg = (lat, lat_t, cparams, forcing)
    @_cpu_batch for lin_yz in 1:nyz
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            I = CartesianIndex(ix, iy, iz)
            if bufs[13] === nothing || !@inbounds(bufs[13][I])
                _cell_pull_moments_hydro_energy!(
                    bufs[1], bufs[2], nothing, nothing, nothing, nothing, bufs[3], bufs[4],
                    bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], bufs[10], bufs[11], bufs[12],
                    I, cfg[1], cfg[2], cfg[3], cfg[4], vc,
                )
            end
        end
    end
    return nothing
end

function compressible_collide_cpu!(
        f_out::Array{FT},
        f_in::Array{FT},
        phi1_out,
        phi1_in,
        phi2_out,
        phi2_in,
        h_out::Array{FT},
        h_in::Array{FT},
        g_out,
        g_in,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        sensor_arr::Array{FT},
        filt_arr,
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        lat_t::VelocitySet{1, Qt, FT},
        lat_m::VelocitySet{1, Qm, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing,
    ) where {Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    xr = interior_range(grid, 1)
    bufs1 = (f_out, f_in, h_out, h_in, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, sensor_arr, solid_mask, filt_arr)
    cfg1 = (lat, lat_m, cparams, coll, forcing, les)
    @_cpu_batch for ix in xr
        I = CartesianIndex(ix)
        if bufs1[12] === nothing || !@inbounds(bufs1[12][I])
            _cell_collide_hydro_energy!(
                bufs1[1], bufs1[2], bufs1[3], bufs1[4], bufs1[5], bufs1[6], bufs1[7], bufs1[8], bufs1[9], bufs1[10], bufs1[11],
                I, cfg1[1], cfg1[2], cfg1[3], cfg1[4], cfg1[5], cfg1[6], vc, bufs1[12], bufs1[13],
            )
        end
    end
    if HasMHD || C > 1
        bufs2 = (phi1_out, phi1_in, phi2_out, phi2_in, g_out, g_in, rho_arr, u_arr, p_arr, B_arr, B0_arr, psi_arr, solid_mask)
        cfg2 = (lat_t, lat_m, cparams, forcing)
        @_cpu_batch for ix in xr
            I = CartesianIndex(ix)
            if bufs2[13] === nothing || !@inbounds(bufs2[13][I])
                _cell_collide_transverse_mag!(
                    bufs2[1], bufs2[2], bufs2[3], bufs2[4], bufs2[5], bufs2[6],
                    bufs2[7], bufs2[8], bufs2[9], bufs2[10], bufs2[11], bufs2[12],
                    I, cfg2[1], cfg2[2], cfg2[3], cfg2[4], vc,
                )
            end
        end
    end
    return nothing
end

function compressible_collide_cpu!(
        f_out::Array{FT},
        f_in::Array{FT},
        phi1_out,
        phi1_in,
        phi2_out,
        phi2_in,
        h_out::Array{FT},
        h_in::Array{FT},
        g_out,
        g_in,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        sensor_arr::Array{FT},
        filt_arr,
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        lat_t::VelocitySet{2, Qt, FT},
        lat_m::VelocitySet{2, Qm, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing,
    ) where {Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    bufs1 = (f_out, f_in, h_out, h_in, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, sensor_arr, solid_mask, filt_arr)
    cfg1 = (lat, lat_m, cparams, coll, forcing, les)
    @_cpu_batch for iy in yr
        for ix in xr
            I = CartesianIndex(ix, iy)
            if bufs1[12] === nothing || !@inbounds(bufs1[12][I])
                _cell_collide_hydro_energy!(
                    bufs1[1], bufs1[2], bufs1[3], bufs1[4], bufs1[5], bufs1[6], bufs1[7], bufs1[8], bufs1[9], bufs1[10], bufs1[11],
                    I, cfg1[1], cfg1[2], cfg1[3], cfg1[4], cfg1[5], cfg1[6], vc, bufs1[12], bufs1[13],
                )
            end
        end
    end
    if HasMHD || C > 2
        bufs2 = (phi1_out, phi1_in, phi2_out, phi2_in, g_out, g_in, rho_arr, u_arr, p_arr, B_arr, B0_arr, psi_arr, solid_mask)
        cfg2 = (lat_t, lat_m, cparams, forcing)
        @_cpu_batch for iy in yr
            for ix in xr
                I = CartesianIndex(ix, iy)
                if bufs2[13] === nothing || !@inbounds(bufs2[13][I])
                    _cell_collide_transverse_mag!(
                        bufs2[1], bufs2[2], bufs2[3], bufs2[4], bufs2[5], bufs2[6],
                        bufs2[7], bufs2[8], bufs2[9], bufs2[10], bufs2[11], bufs2[12],
                        I, cfg2[1], cfg2[2], cfg2[3], cfg2[4], vc,
                    )
                end
            end
        end
    end
    return nothing
end

function compressible_collide_cpu!(
        f_out::Array{FT},
        f_in::Array{FT},
        phi1_out,
        phi1_in,
        phi2_out,
        phi2_in,
        h_out::Array{FT},
        h_in::Array{FT},
        g_out,
        g_in,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        sensor_arr::Array{FT},
        filt_arr,
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        lat_t::VelocitySet{3, Qt, FT},
        lat_m::VelocitySet{3, Qm, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing,
    ) where {Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    xr = interior_range(grid, 1)
    Ny = grid.N[2]
    nyz = Ny * grid.N[3]
    h = grid.halo
    bufs1 = (f_out, f_in, h_out, h_in, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, sensor_arr, solid_mask, filt_arr)
    cfg1 = (lat, lat_m, cparams, coll, forcing, les)
    @_cpu_batch for lin_yz in 1:nyz
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            I = CartesianIndex(ix, iy, iz)
            if bufs1[12] === nothing || !@inbounds(bufs1[12][I])
                _cell_collide_hydro_energy!(
                    bufs1[1], bufs1[2], bufs1[3], bufs1[4], bufs1[5], bufs1[6], bufs1[7], bufs1[8], bufs1[9], bufs1[10], bufs1[11],
                    I, cfg1[1], cfg1[2], cfg1[3], cfg1[4], cfg1[5], cfg1[6], vc, bufs1[12], bufs1[13],
                )
            end
        end
    end
    if HasMHD
        bufs2 = (g_out, g_in, rho_arr, u_arr, p_arr, B_arr, B0_arr, psi_arr, solid_mask)
        cfg2 = (lat_t, lat_m, cparams, forcing)
        @_cpu_batch for lin_yz in 1:nyz
            iy = h + mod1(lin_yz, Ny)
            iz = h + fld1(lin_yz, Ny)
            for ix in xr
                I = CartesianIndex(ix, iy, iz)
                if bufs2[9] === nothing || !@inbounds(bufs2[9][I])
                    _cell_collide_transverse_mag!(
                        nothing, nothing, nothing, nothing, bufs2[1], bufs2[2],
                        bufs2[3], bufs2[4], bufs2[5], bufs2[6], bufs2[7], bufs2[8],
                        I, cfg2[1], cfg2[2], cfg2[3], cfg2[4], vc,
                    )
                end
            end
        end
    end
    return nothing
end

function compressible_collide_cpu!(
        f_out::Array{FT},
        f_in::Array{FT},
        phi1_dst,
        phi2_dst,
        h_out::Array{FT},
        h_in::Array{FT},
        g_dst,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        sensor_arr::Array{FT},
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing,
    ) where {D, Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    return compressible_collide_cpu!(
        f_out, f_in, phi1_dst, phi1_dst, phi2_dst, phi2_dst, h_out, h_in, g_dst, g_dst,
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, nothing,
        grid, lat, lat_t, lat_m, cparams, coll, forcing, les, vc, solid_mask,
    )
end

function compressible_collide_cpu!(
        f_dst::Array{FT},
        phi1_dst,
        phi2_dst,
        h_dst::Array{FT},
        g_dst,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        sensor_arr::Array{FT},
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing,
    ) where {D, Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    return compressible_collide_cpu!(
        f_dst, f_dst, phi1_dst, phi1_dst, phi2_dst, phi2_dst, h_dst, h_dst, g_dst, g_dst,
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, nothing,
        grid, lat, lat_t, lat_m, cparams, coll, forcing, les, vc, solid_mask,
    )
end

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
    alphas = ntuple(Val(2 * D)) do dir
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
        @_fma(c_shock, s_max, c_base)
    end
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
    alps = ntuple(Val(2 * D)) do dir
        d = (dir + 1) >> 1
        side = isodd(dir) ? -1 : 1
        lo_d, hi_d = @inbounds ir_bounds[d]
        valid_bnd = side == -1 ? (@inbounds(I[d]) > lo_d) : (@inbounds(I[d]) < hi_d)
        valid_bnd || return zero(FT)
        Jn = _shift_axis_ci(I, d, side)
        if solid_mask !== nothing && @inbounds(solid_mask[Jn])
            return zero(FT)
        end
        max(w_c, _read_scalar(filt_arr, Jn))
    end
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

# ------------------------------------------------------------------------------
# KernelAbstractions (KA) GPU/CPU parity drivers
# ------------------------------------------------------------------------------
@inline _offset_ci(I::CartesianIndex{1}, h::Int) = @inbounds CartesianIndex(I[1] + h)
@inline _offset_ci(I::CartesianIndex{2}, h::Int) = @inbounds CartesianIndex(I[1] + h, I[2] + h)
@inline _offset_ci(I::CartesianIndex{3}, h::Int) = @inbounds CartesianIndex(I[1] + h, I[2] + h, I[3] + h)

@kernel function _compressible_pull_moments_kernel!(
        f_dst,
        @Const(f_src),
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        h_dst,
        @Const(h_src),
        g_dst,
        g_src,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        @Const(B0_arr),
        psi_arr,
        floor_hits,
        halo::Int,
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        @Const(solid_mask),
    ) where {D, Q, Qt, Qm, C, FT}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_pull_moments_all!(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, g_dst, g_src,
        rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, psi_arr, floor_hits,
        I, lat, lat_t, lat_m, cparams, forcing, vc, solid_mask,
    )
end

@kernel function _compressible_collide_kernel!(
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
        @Const(rho_arr),
        @Const(u_arr),
        @Const(p_arr),
        @Const(T_arr),
        @Const(B_arr),
        @Const(B0_arr),
        @Const(psi_arr),
        sensor_arr,
        filt_arr,
        halo::Int,
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        @Const(solid_mask),
    ) where {D, Q, Qt, Qm, C, FT}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_collide_all!(
        f_out, f_in, phi1_out, phi1_in, phi2_out, phi2_in, h_out, h_in, g_out, g_in,
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, filt_arr,
        I, lat, lat_t, lat_m, cparams, coll, forcing, les, vc, solid_mask,
    )
end

@kernel function _compressible_stabilize_kernel!(
        f_dst,
        @Const(f_src),
        h_dst,
        @Const(h_src),
        @Const(sensor_arr),
        halo::Int,
        ir_bounds::NTuple{D, Tuple{Int, Int}},
        vq::Val{Q},
        cparams::CompressibleParams{D, C, FT},
        @Const(solid_mask),
    ) where {D, Q, C, FT}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_stabilize!(f_dst, f_src, h_dst, h_src, sensor_arr, I, ir_bounds, vq, cparams, solid_mask)
end

@kernel function _compressible_filter_kernel!(
        f_dst,
        @Const(f_src),
        phi1_dst,
        @Const(phi1_src),
        phi2_dst,
        @Const(phi2_src),
        h_dst,
        @Const(h_src),
        g_dst,
        @Const(g_src),
        @Const(filt_arr),
        halo::Int,
        ir_bounds::NTuple{D, Tuple{Int, Int}},
        vq::Val{Q},
        vqt::Val{Qt},
        vqm::Val{Qm},
        vc::Val{C},
        cparams::CompressibleParams{D, C, FT},
        @Const(solid_mask),
    ) where {D, Q, Qt, Qm, C, FT}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_filter!(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src,
        h_dst, h_src, g_dst, g_src, filt_arr,
        I, ir_bounds, vq, vqt, vqm, vc, cparams, solid_mask,
    )
end

function compressible_pull_moments_ka!(
        backend,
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
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing,
    ) where {D, Q, Qt, Qm, C, FT}
    k = _compressible_pull_moments_kernel!(backend)
    k(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, g_dst, g_src,
        rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, psi_arr, floor_hits,
        grid.halo, lat, lat_t, lat_m, cparams, forcing, vc, solid_mask; ndrange = grid.N,
    )
    synchronize(backend)
    return nothing
end

function compressible_collide_ka!(
        backend,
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
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing,
    ) where {D, Q, Qt, Qm, C, FT}
    k = _compressible_collide_kernel!(backend)
    k(
        f_out, f_in, phi1_out, phi1_in, phi2_out, phi2_in, h_out, h_in, g_out, g_in,
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, filt_arr,
        grid.halo, lat, lat_t, lat_m, cparams, coll, forcing, les, vc, solid_mask; ndrange = grid.N,
    )
    synchronize(backend)
    return nothing
end

function compressible_collide_ka!(
        backend,
        f_out,
        f_in,
        phi1_dst,
        phi2_dst,
        h_out,
        h_in,
        g_dst,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        B_arr,
        B0_arr,
        psi_arr,
        sensor_arr,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing,
    ) where {D, Q, Qt, Qm, C, FT}
    return compressible_collide_ka!(
        backend, f_out, f_in, phi1_dst, phi1_dst, phi2_dst, phi2_dst, h_out, h_in, g_dst, g_dst,
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, nothing,
        grid, lat, lat_t, lat_m, cparams, coll, forcing, les, vc, solid_mask,
    )
end

function compressible_collide_ka!(
        backend,
        f_dst,
        phi1_dst,
        phi2_dst,
        h_dst,
        g_dst,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        B_arr,
        B0_arr,
        psi_arr,
        sensor_arr,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing,
    ) where {D, Q, Qt, Qm, C, FT}
    return compressible_collide_ka!(
        backend, f_dst, f_dst, phi1_dst, phi1_dst, phi2_dst, phi2_dst, h_dst, h_dst, g_dst, g_dst,
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, nothing,
        grid, lat, lat_t, lat_m, cparams, coll, forcing, les, vc, solid_mask,
    )
end

function compressible_stabilize_ka!(
        backend,
        f_dst,
        f_src,
        h_dst,
        h_src,
        sensor_arr,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{D, Tuple{Int, Int}}} = nothing,
    ) where {D, Q, C, FT}
    ir_b = ir_bounds_override === nothing ?
        ntuple(d -> (first(interior_range(grid, d)), last(interior_range(grid, d))), Val(D)) :
        ir_bounds_override
    k = _compressible_stabilize_kernel!(backend)
    k(f_dst, f_src, h_dst, h_src, sensor_arr, grid.halo, ir_b, Val(Q), cparams, solid_mask; ndrange = grid.N)
    synchronize(backend)
    return nothing
end

function compressible_filter_ka!(
        backend,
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
        grid::UniformGrid{D, FT},
        ::VelocitySet{D, Q, FT},
        ::VelocitySet{D, Qt, FT},
        ::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        ::Val{C},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{D, Tuple{Int, Int}}} = nothing,
    ) where {D, Q, Qt, Qm, C, FT}
    ir_b = ir_bounds_override === nothing ?
        ntuple(d -> (first(interior_range(grid, d)), last(interior_range(grid, d))), Val(D)) :
        ir_bounds_override
    k = _compressible_filter_kernel!(backend)
    k(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src,
        h_dst, h_src, g_dst, g_src, filt_arr,
        grid.halo, ir_b, Val(Q), Val(Qt), Val(Qm), Val(C), cparams, solid_mask; ndrange = grid.N,
    )
    synchronize(backend)
    return nothing
end

end # module KernelsCompressible
