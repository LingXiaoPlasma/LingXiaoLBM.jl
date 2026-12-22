module KernelsVectorial

using Atomix: Atomix
using KernelAbstractions: @Const, @index, @kernel
using StaticArrays: SMatrix, SVector
using ..BackendServices: _launch_ka, _sync_cpu_ka!
using ..Collisions: _grad_u_trace, collide_magnetic
using ..CompressibleConfig: CompressibleParams
using ..Equilibrium:
    boris_project,
    compute_hall_drift,
    compute_hall_poynting_flux,
    vectorial_state_and_flux
using ..Forcing:
    AbstractForcing,
    _forcing_array,
    _forcing_proxy,
    _reconstruct_forcing,
    _resolve_force,
    has_forcing
using ..Grids: UniformGrid, interior_range
using ..KernelsCompressible: _fd_grad_scalar, _pull_mag_shifted
using ..KernelsHydroCPU:
    _fd_grad_u,
    _read_scalar,
    _read_vec,
    _write_scalar!,
    _write_vec!
using ..KernelsMHDCPU: _read_mag, _write_mag!
using ..LatticeGLM: collide_magnetic_glm, extract_magnetic_glm_moment
using ..Lattices: VelocitySet, _gpu_lat
using ..Moments: extract_magnetic_moment
using ..ShockSensor: evaluate_shock_sensor
using ..TimerUtils: @_cpu_batch, @_fma, _fast_sqrt

export vectorial_pull_moments_cpu!,
    vectorial_pull_moments_ka!,
    vectorial_collide_cpu!,
    vectorial_collide_ka!,
    vectorial_mag_laplacian_cpu!,
    vectorial_mag_laplacian_ka!,
    vectorial_mag_biharmonic_apply_cpu!,
    vectorial_mag_biharmonic_apply_ka!

@inline function _svec_dot(a::SVector{C, FT}, b::SVector{C, FT}) where {C, FT <: AbstractFloat}
    acc = zero(FT)
    @inbounds for i in 1:C
        acc = @_fma(a[i], b[i], acc)
    end
    return acc
end

# ------------------------------------------------------------------------------
# Pass 1: Shifted Pull + Conservative -> Primitive Recovery
# ------------------------------------------------------------------------------
@inline function _cell_pull_moments_vectorial!(
        f_dst,
        f_src,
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
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing,
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Q, Qm, C, FT <: AbstractFloat, HasMHD, SplitB0, HasGLM}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end

    U0 = cparams.U0
    B_evol = if HasMHD && g_dst !== nothing && g_src !== nothing
        if HasGLM
            d_half = _fast_sqrt(cparams.glm_damping)
            g_loc = _pull_mag_shifted(g_src, lat_m, I, Val(C + 1), U0)
            _write_mag!(g_dst, I, g_loc)
            b_ev, psi_val = extract_magnetic_glm_moment(g_loc, d_half, vc)
            _write_vec!(B_arr, I, b_ev)
            _write_scalar!(psi_arr, I, psi_val)
            b_ev
        else
            g_loc = _pull_mag_shifted(g_src, lat_m, I, vc, U0)
            _write_mag!(g_dst, I, g_loc)
            b_ev = extract_magnetic_moment(g_loc)
            _write_vec!(B_arr, I, b_ev)
            b_ev
        end
    elseif HasMHD
        _read_vec(B_arr, I, vc, FT)
    else
        zero(SVector{C, FT})
    end

    f_loc = _pull_mag_shifted(f_src, lat, I, Val(C + 2), U0)
    _write_mag!(f_dst, I, f_loc)

    rho_raw = zero(FT)
    E_raw = zero(FT)
    @inbounds for i in 1:Q
        rho_raw += f_loc[i, 1]
        E_raw += f_loc[i, C + 2]
    end
    mB_raw = SVector{C, FT}(
        ntuple(
            (
                @inline function (a)

                    s = zero(FT)
                    @inbounds for i in 1:Q
                        s += f_loc[i, 1 + a]
                    end
                    return s

                end
            ), vc
        ),
    )

    hit_rho = rho_raw < cparams.rho_floor
    rho = hit_rho ? cparams.rho_floor : rho_raw

    B0_vec = (HasMHD && SplitB0) ? _read_vec(B0_arr, I, vc, FT) : zero(SVector{C, FT})
    B_tot = (HasMHD && SplitB0) ? (B_evol + B0_vec) : B_evol

    has_frc = has_forcing(forcing)
    F_vec = has_frc ? _resolve_force(forcing, I, origin, dx, halo, rho, _read_vec(u_arr, I, vc, FT), B_tot, t, vc, FT) :
        zero(SVector{C, FT})
    m_tilde = has_frc ? (mB_raw + FT(0.5) * F_vec) : mB_raw
    u_tilde = m_tilde / rho
    has_boris = HasMHD && (cparams.boris_inv_cA2 > zero(FT))
    if has_boris
        u_prev = _read_vec(u_arr, I, vc, FT)
        m_base = rho * u_prev
        m_new = m_base + boris_project(rho, m_tilde - m_base, B_tot, cparams.inv_mu0, cparams.boris_inv_cA2)
        u_lab = m_new / rho
    else
        m_new = m_tilde
        u_lab = u_tilde
    end

    E_tilde_base = has_frc ? @_fma(FT(0.5), _svec_dot(u_tilde, F_vec), E_raw) : E_raw
    kin_e_tilde = FT(0.5) * _svec_dot(u_tilde, m_tilde)
    mag_e_pert = HasMHD ? FT(0.5) * cparams.inv_mu0 * _svec_dot(B_evol, B_evol) : zero(FT)
    p_raw = (cparams.gamma - one(FT)) * (E_tilde_base - kin_e_tilde - mag_e_pert)
    hit_p = p_raw < cparams.p_floor
    p = hit_p ? cparams.p_floor : p_raw
    T = p / (rho * cparams.R_gas)

    if hit_rho || hit_p
        @inbounds Atomix.@atomic floor_hits[1] += 1
    end

    mag_e_tot = HasMHD ? FT(0.5) * cparams.inv_mu0 * _svec_dot(B_tot, B_tot) : zero(FT)
    E_lab = p / (cparams.gamma - one(FT)) + FT(0.5) * rho * _svec_dot(u_lab, u_lab) + mag_e_tot

    _write_scalar!(rho_arr, I, rho)
    _write_vec!(u_arr, I, u_lab)
    _write_scalar!(p_arr, I, p)
    _write_scalar!(T_arr, I, T)
    _write_scalar!(E_arr, I, E_lab)
    return nothing
end

function vectorial_pull_moments_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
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
        lat_m::VelocitySet{1, Qm, FT},
        cparams::CompressibleParams{1, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, Qm, C, FT}
    xr = interior_range(grid, 1)
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, g_dst, g_src, rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, psi_arr, floor_hits, solid_mask, F_arr)
    cfg = (lat, lat_m, cparams, f_proxy, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for ix in xr
        _cell_pull_moments_vectorial!(
            bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
            bufs[9], bufs[10], bufs[11], bufs[12], bufs[13],
            CartesianIndex(ix), cfg[1], cfg[2], cfg[3], _reconstruct_forcing(cfg[4], bufs[15]), vc, bufs[14],
            cfg[5], cfg[6], cfg[7], cfg[8],
        )
    end
    return nothing
end

function vectorial_pull_moments_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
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
        lat_m::VelocitySet{2, Qm, FT},
        cparams::CompressibleParams{2, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, Qm, C, FT}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, g_dst, g_src, rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, psi_arr, floor_hits, solid_mask, F_arr)
    cfg = (lat, lat_m, cparams, f_proxy, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for iy in yr
        f_eff = _reconstruct_forcing(cfg[4], bufs[15])
        for ix in xr
            _cell_pull_moments_vectorial!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
                bufs[9], bufs[10], bufs[11], bufs[12], bufs[13],
                CartesianIndex(ix, iy), cfg[1], cfg[2], cfg[3], f_eff, vc, bufs[14],
                cfg[5], cfg[6], cfg[7], cfg[8],
            )
        end
    end
    return nothing
end

function vectorial_pull_moments_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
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
        lat_m::VelocitySet{3, Qm, FT},
        cparams::CompressibleParams{3, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, Qm, C, FT}
    xr = interior_range(grid, 1)
    Ny = grid.N[2]
    nyz = Ny * grid.N[3]
    h = grid.halo
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, g_dst, g_src, rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, psi_arr, floor_hits, solid_mask, F_arr)
    cfg = (lat, lat_m, cparams, f_proxy, grid.origin, grid.dx, h, t)
    @_cpu_batch for lin_yz in 1:nyz
        f_eff = _reconstruct_forcing(cfg[4], bufs[15])
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            _cell_pull_moments_vectorial!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
                bufs[9], bufs[10], bufs[11], bufs[12], bufs[13],
                CartesianIndex(ix, iy, iz), cfg[1], cfg[2], cfg[3], f_eff, vc, bufs[14],
                cfg[5], cfg[6], cfg[7], cfg[8],
            )
        end
    end
    return nothing
end

@kernel function _vectorial_pull_moments_kernel!(
        f_dst,
        @Const(f_src),
        g_dst,
        @Const(g_src),
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        @Const(B0_arr),
        psi_arr,
        floor_hits,
        h::Int,
        origin::NTuple{D, FT},
        dx::FT,
        t::FT,
        lat::VelocitySet{D, Q, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        @Const(solid_mask),
    ) where {D, Q, Qm, C, FT}
    I_raw = @index(Global, NTuple)
    I = CartesianIndex(ntuple(@inline(d -> @inbounds(I_raw[d]) + h), Val(D)))
    _cell_pull_moments_vectorial!(
        f_dst, f_src, g_dst, g_src, rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, psi_arr,
        floor_hits, I, lat, lat_m, cparams, forcing, vc, solid_mask, origin, dx, h, t,
    )
end

function vectorial_pull_moments_ka!(
        backend,
        f_dst,
        f_src,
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
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {D, Q, Qm, C, FT}
    lat_k = _gpu_lat(backend, lat)
    lat_mk = _gpu_lat(backend, lat_m)
    k = _launch_ka(_vectorial_pull_moments_kernel!, backend, Val(D))
    k(
        f_dst, f_src, g_dst, g_src, rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, psi_arr,
        floor_hits, grid.halo, grid.origin, grid.dx, t, lat_k, lat_mk, cparams, forcing, vc, solid_mask;
        ndrange = grid.N,
    )
    _sync_cpu_ka!(backend)
    return nothing
end

# ------------------------------------------------------------------------------
# Pass 2: Gradients + Shock Sensor + TRT Jin-Xin / Bouchut + GLM Collision
# ------------------------------------------------------------------------------
@inline function _vec_p_jump_axis(p_arr, p_c::FT, I::CartesianIndex{D}, α::Int) where {D, FT}
    Ip = CartesianIndex(ntuple(@inline(d -> d == α ? @inbounds(I[d]) + 1 : @inbounds(I[d])), Val(D)))
    Im = CartesianIndex(ntuple(@inline(d -> d == α ? @inbounds(I[d]) - 1 : @inbounds(I[d])), Val(D)))
    pp = _read_scalar(p_arr, Ip)
    pm = _read_scalar(p_arr, Im)
    denom = abs(pp) + FT(2) * abs(p_c) + abs(pm) + FT(1.0e-12)
    return abs(pp - FT(2) * p_c + pm) / denom
end

@inline function _cell_collide_vectorial!(
        f_dst,
        g_dst,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        B_arr,
        B0_arr,
        psi_arr,
        sensor_arr,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing,
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Q, Qm, C, FT <: AbstractFloat, HasMHD, SplitB0, HasGLM, HasSensor}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end

    rho = _read_scalar(rho_arr, I)
    u = _read_vec(u_arr, I, vc, FT)
    p = _read_scalar(p_arr, I)
    T = _read_scalar(T_arr, I)
    B_evol = HasMHD ? _read_vec(B_arr, I, vc, FT) : zero(SVector{C, FT})
    B0_vec = (HasMHD && SplitB0) ? _read_vec(B0_arr, I, vc, FT) : zero(SVector{C, FT})
    B_tot = (HasMHD && SplitB0) ? (B_evol + B0_vec) : B_evol
    psi_val = (HasMHD && HasGLM) ? _read_scalar(psi_arr, I) : zero(FT)

    mu_base = cparams.constant_transport ? cparams.mu_0_visc : p * (cparams.tau_f - FT(0.5))
    kappa_base = cparams.constant_transport ?
        (cparams.cp * cparams.mu_0_visc / cparams.prandtl) :
        (cparams.cp * p * (cparams.tau_h - FT(0.5)))
    zeta_base = cparams.zeta_0_visc
    eta_base = HasMHD ? lat_m.cs2 * (cparams.tau_g - FT(0.5)) : zero(FT)
    has_base_diff = (mu_base != zero(FT)) || (zeta_base != zero(FT)) ||
        (kappa_base != zero(FT)) || (HasMHD && eta_base != zero(FT))

    grad_u = (HasSensor || has_base_diff) ? _fd_grad_u(u_arr, I, vc, FT) : zero(SMatrix{D, C, FT})
    grad_rho = has_base_diff ? _fd_grad_scalar(rho_arr, I, Val(D), FT) : zero(SVector{D, FT})
    grad_p = has_base_diff ? _fd_grad_scalar(p_arr, I, Val(D), FT) : zero(SVector{D, FT})
    div_u = (HasSensor || has_base_diff) ? _grad_u_trace(grad_u) : zero(FT)

    if HasSensor
        s_shock, s_disc, _, _, _, _ = evaluate_shock_sensor(
            rho_arr, p_arr, B_arr, B0_arr, grad_u, rho, p, B_evol, I, cparams,
        )
        chi_p_loc = maximum(ntuple(@inline(α -> _vec_p_jump_axis(p_arr, p, I, α)), Val(D)))
        inv_span = one(FT) / max(cparams.chi_sat - cparams.chi_th, FT(1.0e-12))
        ramp_p_loc = clamp((chi_p_loc - cparams.chi_th) * inv_span, zero(FT), one(FT))
        s_mon = max(s_shock, s_disc, ramp_p_loc)
        s_p = max(s_shock, ramp_p_loc)
        if !isempty(sensor_arr)
            _write_scalar!(sensor_arr, I, s_mon)
        end
        va_raw = HasMHD ? (cparams.inv_mu0 * _svec_dot(B_tot, B_tot) / rho) : zero(FT)
        va_sq = (HasMHD && cparams.boris_inv_cA2 > zero(FT)) ?
            (va_raw / (one(FT) + va_raw * cparams.boris_inv_cA2)) : va_raw
        c_fast = _fast_sqrt(cparams.gamma * p / rho + va_sq)
        u_rel = u - cparams.U0_ft
        sig_speed = _fast_sqrt(_svec_dot(u_rel, u_rel)) + c_fast
        lift_v = max(zero(FT), one(FT) - cparams.tau_v)
        s_reg = max(s_p, FT(0.25) * s_disc)
        nu_art_mass = (cparams.c_art_bulk > zero(FT)) ?
            max(cparams.c_art_bulk * s_reg * sig_speed, s_reg * lift_v * lat.cs2) : zero(FT)
        mu_art_bk = (cparams.c_art_bulk > zero(FT)) ?
            max(cparams.c_art_bulk * s_p * rho * sig_speed, s_p * lift_v * rho * lat.cs2) : zero(FT)
        mu_art_sh = (cparams.c_art_shear > zero(FT)) ?
            (cparams.c_art_shear * s_reg * rho * sig_speed) : zero(FT)
        mu_art = mu_art_bk + mu_art_sh
        kappa_art_bk = (cparams.c_art_bulk > zero(FT)) ?
            (cparams.c_art_bulk * cparams.cv * s_p * rho * sig_speed) : zero(FT)
        kappa_art_th = (cparams.c_art_kappa > zero(FT)) ?
            max(
                cparams.c_art_kappa * cparams.cp * s_reg * rho * sig_speed,
                s_reg * lift_v * rho * cparams.cv * lat.cs2,
            ) : zero(FT)
        kappa_art = kappa_art_bk + kappa_art_th
        lift_g = HasMHD ? max(zero(FT), one(FT) - cparams.tau_g) : zero(FT)
        eta_art = (HasMHD && cparams.c_art_eta > zero(FT)) ?
            max(cparams.c_art_eta * max(s_p, s_disc) * sig_speed, max(s_p, s_disc) * lift_g * lat_m.cs2) : zero(FT)
    else
        nu_art_mass = zero(FT)
        mu_art = zero(FT)
        kappa_art = zero(FT)
        eta_art = zero(FT)
    end

    tau_max = cparams.tau_max
    tau_mass = clamp(cparams.tau_v + nu_art_mass * lat.inv_cs2, cparams.tau_v, tau_max)

    mu_tot = mu_base + mu_art
    tau_min_mom = (mu_base > zero(FT)) ? FT(0.500001) : cparams.tau_v
    tau_mom = clamp(FT(0.5) + (mu_tot / rho) * lat.inv_cs2, tau_min_mom, tau_max)
    mu_applied = (tau_mom - FT(0.5)) * rho * lat.cs2
    gate_mom = mu_tot > zero(FT) ? clamp(mu_applied / mu_tot, zero(FT), one(FT)) : zero(FT)

    kappa_tot = kappa_base + kappa_art
    tau_min_en = (kappa_base > zero(FT)) ? FT(0.500001) : cparams.tau_v
    tau_en = clamp(FT(0.5) + (kappa_tot / (rho * cparams.cv)) * lat.inv_cs2, tau_min_en, tau_max)
    kappa_applied = (tau_en - FT(0.5)) * rho * cparams.cv * lat.cs2
    gate_en = kappa_tot > zero(FT) ? clamp(kappa_applied / kappa_tot, zero(FT), one(FT)) : zero(FT)

    tau_g_eff = HasMHD ? clamp(FT(0.5) + (eta_base + eta_art) * lat_m.inv_cs2, FT(0.500001), tau_max) : cparams.tau_g
    eta_applied = HasMHD ? (tau_g_eff - FT(0.5)) * lat_m.cs2 : zero(FT)
    has_hall = HasMHD && (cparams.hall_di > zero(FT))
    grad_B = (HasMHD && (eta_applied > zero(FT) || has_hall)) ? _fd_grad_u(B_arr, I, vc, FT) : zero(SMatrix{D, C, FT})
    u_hall = has_hall ? compute_hall_drift(grad_B, rho, cparams.hall_di, cparams.inv_mu0) : zero(SVector{C, FT})
    S_hall = has_hall ? compute_hall_poynting_flux(u_hall, B_evol, B_tot, cparams.inv_mu0, Val(D)) : zero(SVector{D, FT})
    need_xi = has_base_diff || (HasMHD && eta_applied > zero(FT))

    Xi = if !need_xi
        zero(SMatrix{D, C + 2, FT})
    else
        bulk_coeff_phys = (zeta_base - (FT(2) / FT(3)) * mu_base) * div_u
        bulk_coeff_mom = (zeta_base + mu_base * (cparams.gamma * p / (rho * lat.cs2) - FT(2) / FT(3))) * div_u
        alpha_base = kappa_base / (rho * cparams.cv)
        alpha_lat = (tau_en - FT(0.5)) * lat.cs2
        kin_spec = FT(0.5) * _svec_dot(u, u)
        SMatrix{D, C + 2, FT}(
            ntuple(
                (
                    @inline function (idx)

                        return @inbounds begin
                            β = ((idx - 1) % D) + 1
                            m = ((idx - 1) ÷ D) + 1
                            if m == 1
                                zero(FT)
                            elseif m <= C + 1
                                a = m - 1
                                da_ub = a <= D ? grad_u[a, β] : zero(FT)
                                bulk_t = (a == β) ? bulk_coeff_mom : zero(FT)
                                gate_mom * ((mu_base / rho) * u[a] * grad_rho[β] - mu_base * da_ub - bulk_t)
                            else
                                q_work = zero(FT)
                                u_grad_u = zero(FT)
                                for a in 1:C
                                    da_ub = a <= D ? grad_u[a, β] : zero(FT)
                                    tau_ab = mu_base * (grad_u[β, a] + da_ub) + (a == β ? bulk_coeff_phys : zero(FT))
                                    q_work = @_fma(-u[a], tau_ab, q_work)
                                    u_grad_u = @_fma(u[a], grad_u[β, a], u_grad_u)
                                end
                                s_res = zero(FT)
                                mag_grad = zero(FT)
                                if HasMHD && eta_applied > zero(FT)
                                    res_sum = zero(FT)
                                    mg_sum = zero(FT)
                                    for b in 1:C
                                        db_Bb = b <= D ? grad_B[b, β] : zero(FT)
                                        res_sum = @_fma(B_evol[b], db_Bb - grad_B[β, b], res_sum)
                                        mg_sum = @_fma(B_evol[b], grad_B[β, b], mg_sum)
                                    end
                                    s_res = eta_applied * cparams.inv_mu0 * res_sum
                                    mag_grad = cparams.inv_mu0 * mg_sum
                                end
                                e_spec_term = (cparams.cv * T + kin_spec) * grad_rho[β] + rho * u_grad_u -
                                    (cparams.gamma * p / ((cparams.gamma - one(FT)) * rho * lat.cs2)) * grad_p[β]
                                gate_mom * q_work + s_res + gate_en * alpha_base * e_spec_term + alpha_lat * mag_grad
                            end
                        end

                    end
                ), Val(D * (C + 2))
            ),
        )
    end

    U, F = vectorial_state_and_flux(
        rho, u, p, B_evol, B0_vec, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
        cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
    )

    has_frc = has_forcing(forcing)
    F_ext = has_frc ? _resolve_force(forcing, I, origin, dx, halo, rho, u, B_tot, t, vc, FT) :
        zero(SVector{C, FT})
    f_dot_u = has_frc ? _svec_dot(u, F_ext) : zero(FT)
    S_vec = SVector{C + 2, FT}(
        ntuple(
            (
                @inline function (m)

                    return if !has_frc || m == 1
                        zero(FT)
                    elseif m <= C + 1
                        @inbounds F_ext[m - 1]
                    else
                        f_dot_u
                    end

                end
            ), Val(C + 2)
        ),
    )

    f_loc = _read_mag(f_dst, I, Val(Q), Val(C + 2), FT)
    omega_mass = one(FT) / tau_mass
    omega_mom = one(FT) / tau_mom
    omega_en = one(FT) / tau_en
    has_boris_c = HasMHD && (cparams.boris_inv_cA2 > zero(FT))
    dm_boris = if has_boris_c
        SVector{C + 2, FT}(
            ntuple(
                (
                    @inline function (m)

                        return if m >= 2
                            s_f = zero(FT)
                            @inbounds for j in 1:Q
                                s_f += f_loc[j, m]
                            end
                            s_half = has_frc ? FT(0.5) * @inbounds(S_vec[m]) : zero(FT)
                            @inbounds(U[m]) - (s_f + s_half)
                        else
                            zero(FT)
                        end

                    end
                ), Val(C + 2)
            ),
        )
    else
        zero(SVector{C + 2, FT})
    end
    inv_cs2 = lat.inv_cs2

    f_star = SMatrix{Q, C + 2, FT, Q * (C + 2)}(
        ntuple(
            (
                @inline function (idx)

                    return @inbounds begin
                        i = mod1(idx, Q)
                        m = fld1(idx, Q)
                        f_im = @_fma(lat.w[i], dm_boris[m], f_loc[i, m])
                        flux_proj = zero(FT)
                        xi_proj = zero(FT)
                        for β in 1:D
                            c_bi = FT(lat.c[β, i])
                            f_bm = (has_hall && m == C + 2) ? (F[β, m] + S_hall[β]) : F[β, m]
                            flux_proj = @_fma(c_bi, f_bm, flux_proj)
                            xi_proj = @_fma(c_bi, Xi[β, m], xi_proj)
                        end
                        f_eq_im = lat.w[i] * @_fma(inv_cs2, flux_proj, U[m])
                        omega_m = m == 1 ? omega_mass : (m <= C + 1 ? omega_mom : omega_en)
                        xi_im = omega_m * lat.w[i] * inv_cs2 * xi_proj
                        s_im = has_frc ? ((one(FT) - FT(0.5) * omega_m) * lat.w[i] * S_vec[m]) : zero(FT)
                        f_im - omega_m * (f_im - f_eq_im) + xi_im + s_im
                    end

                end
            ), Val(Q * (C + 2))
        ),
    )
    _write_mag!(f_dst, I, f_star)

    if HasMHD && g_dst !== nothing
        u_rel = (has_hall ? (u + u_hall) : u) - cparams.U0_ft
        if HasGLM
            d_half = _fast_sqrt(cparams.glm_damping)
            tau_psi_eff = cparams.tau_psi > zero(FT) ? cparams.tau_psi : tau_g_eff
            g_loc = _read_mag(g_dst, I, Val(Qm), Val(C + 1), FT)
            g_star = collide_magnetic_glm(
                tau_g_eff, tau_psi_eff, d_half, cparams.glm_ch2, lat_m,
                g_loc, u_rel, B_evol, B_tot, psi_val, cparams.U0_ft, vc,
            )
            _write_mag!(g_dst, I, g_star)
        else
            g_loc = _read_mag(g_dst, I, Val(Qm), vc, FT)
            g_star = collide_magnetic(tau_g_eff, lat_m, g_loc, u_rel, B_evol, B_tot, cparams.U0_ft)
            _write_mag!(g_dst, I, g_star)
        end
    end
    return nothing
end

function vectorial_collide_cpu!(
        f_dst::Array{FT},
        g_dst,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        sensor_arr::Array{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        lat_m::VelocitySet{1, Qm, FT},
        cparams::CompressibleParams{1, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, Qm, C, FT}
    xr = interior_range(grid, 1)
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, g_dst, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, solid_mask, F_arr)
    cfg = (lat, lat_m, cparams, f_proxy, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for ix in xr
        _cell_collide_vectorial!(
            bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], bufs[10],
            CartesianIndex(ix), cfg[1], cfg[2], cfg[3], _reconstruct_forcing(cfg[4], bufs[12]), vc, bufs[11],
            cfg[5], cfg[6], cfg[7], cfg[8],
        )
    end
    return nothing
end

function vectorial_collide_cpu!(
        f_dst::Array{FT},
        g_dst,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        sensor_arr::Array{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        lat_m::VelocitySet{2, Qm, FT},
        cparams::CompressibleParams{2, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, Qm, C, FT}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, g_dst, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, solid_mask, F_arr)
    cfg = (lat, lat_m, cparams, f_proxy, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for iy in yr
        f_eff = _reconstruct_forcing(cfg[4], bufs[12])
        for ix in xr
            _cell_collide_vectorial!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], bufs[10],
                CartesianIndex(ix, iy), cfg[1], cfg[2], cfg[3], f_eff, vc, bufs[11],
                cfg[5], cfg[6], cfg[7], cfg[8],
            )
        end
    end
    return nothing
end

function vectorial_collide_cpu!(
        f_dst::Array{FT},
        g_dst,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        sensor_arr::Array{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        lat_m::VelocitySet{3, Qm, FT},
        cparams::CompressibleParams{3, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, Qm, C, FT}
    xr = interior_range(grid, 1)
    Ny = grid.N[2]
    nyz = Ny * grid.N[3]
    h = grid.halo
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, g_dst, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, solid_mask, F_arr)
    cfg = (lat, lat_m, cparams, f_proxy, grid.origin, grid.dx, h, t)
    @_cpu_batch for lin_yz in 1:nyz
        f_eff = _reconstruct_forcing(cfg[4], bufs[12])
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            _cell_collide_vectorial!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], bufs[10],
                CartesianIndex(ix, iy, iz), cfg[1], cfg[2], cfg[3], f_eff, vc, bufs[11],
                cfg[5], cfg[6], cfg[7], cfg[8],
            )
        end
    end
    return nothing
end

@kernel function _vectorial_collide_kernel!(
        f_dst,
        g_dst,
        @Const(rho_arr),
        @Const(u_arr),
        @Const(p_arr),
        @Const(T_arr),
        @Const(B_arr),
        @Const(B0_arr),
        @Const(psi_arr),
        sensor_arr,
        h::Int,
        origin::NTuple{D, FT},
        dx::FT,
        t::FT,
        lat::VelocitySet{D, Q, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        @Const(solid_mask),
    ) where {D, Q, Qm, C, FT}
    I_raw = @index(Global, NTuple)
    I = CartesianIndex(ntuple(@inline(d -> @inbounds(I_raw[d]) + h), Val(D)))
    _cell_collide_vectorial!(
        f_dst, g_dst, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr,
        I, lat, lat_m, cparams, forcing, vc, solid_mask, origin, dx, h, t,
    )
end

function vectorial_collide_ka!(
        backend,
        f_dst,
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
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {D, Q, Qm, C, FT}
    lat_k = _gpu_lat(backend, lat)
    lat_mk = _gpu_lat(backend, lat_m)
    k = _launch_ka(_vectorial_collide_kernel!, backend, Val(D))
    k(
        f_dst, g_dst, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr,
        grid.halo, grid.origin, grid.dx, t, lat_k, lat_mk, cparams, forcing, vc, solid_mask;
        ndrange = grid.N,
    )
    _sync_cpu_ka!(backend)
    return nothing
end

# ------------------------------------------------------------------------------
# Conservative Magnetic Biharmonic Hyper-Damping (c_hyper_B > 0)
# ------------------------------------------------------------------------------
@inline _vec_shift_ci(I::CartesianIndex{D}, d::Int, s::Int) where {D} =
    CartesianIndex(ntuple(@inline(k -> k == d ? @inbounds(I[k]) + s : @inbounds(I[k])), Val(D)))

@inline _get_mag_comp(arr, I::CartesianIndex{1}, q::Int, a::Int) = @inbounds arr[I[1], q, a]
@inline _get_mag_comp(arr, I::CartesianIndex{2}, q::Int, a::Int) = @inbounds arr[I[1], I[2], q, a]
@inline _get_mag_comp(arr, I::CartesianIndex{3}, q::Int, a::Int) = @inbounds arr[I[1], I[2], I[3], q, a]

@inline _set_mag_comp!(arr, I::CartesianIndex{1}, q::Int, a::Int, v) = (@inbounds arr[I[1], q, a] = v; nothing)
@inline _set_mag_comp!(arr, I::CartesianIndex{2}, q::Int, a::Int, v) = (@inbounds arr[I[1], I[2], q, a] = v; nothing)
@inline _set_mag_comp!(arr, I::CartesianIndex{3}, q::Int, a::Int, v) = (@inbounds arr[I[1], I[2], I[3], q, a] = v; nothing)

@inline function _cell_mag_laplacian!(
        g_lap,
        g_in,
        I::CartesianIndex{D},
        ir_bounds::NTuple{D, Tuple{Int, Int}},
        ::Val{Qm},
        ::Val{C},
        solid_mask,
        ::Type{FT},
    ) where {D, Qm, C, FT}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        @inbounds for a in 1:C, q in 1:Qm
            _set_mag_comp!(g_lap, I, q, a, zero(FT))
        end
        return nothing
    end
    @inbounds for a in 1:C, q in 1:Qm
        gc = _get_mag_comp(g_in, I, q, a)
        lap = zero(FT)
        for d in 1:D
            lo_d, hi_d = ir_bounds[d]
            id = I[d]
            if id > lo_d
                Jm = _vec_shift_ci(I, d, -1)
                if solid_mask === nothing || !solid_mask[Jm]
                    lap += _get_mag_comp(g_in, Jm, q, a) - gc
                end
            end
            if id < hi_d
                Jp = _vec_shift_ci(I, d, 1)
                if solid_mask === nothing || !solid_mask[Jp]
                    lap += _get_mag_comp(g_in, Jp, q, a) - gc
                end
            end
        end
        _set_mag_comp!(g_lap, I, q, a, lap)
    end
    return nothing
end

@inline function _cell_mag_biharmonic_apply!(
        g_dst,
        g_lap,
        c_hyper_B::FT,
        I::CartesianIndex{D},
        ir_bounds::NTuple{D, Tuple{Int, Int}},
        ::Val{Qm},
        ::Val{C},
        solid_mask,
    ) where {D, Qm, C, FT}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    @inbounds for a in 1:C, q in 1:Qm
        lc = _get_mag_comp(g_lap, I, q, a)
        lap2 = zero(FT)
        for d in 1:D
            lo_d, hi_d = ir_bounds[d]
            id = I[d]
            if id > lo_d
                Jm = _vec_shift_ci(I, d, -1)
                if solid_mask === nothing || !solid_mask[Jm]
                    lap2 += _get_mag_comp(g_lap, Jm, q, a) - lc
                end
            end
            if id < hi_d
                Jp = _vec_shift_ci(I, d, 1)
                if solid_mask === nothing || !solid_mask[Jp]
                    lap2 += _get_mag_comp(g_lap, Jp, q, a) - lc
                end
            end
        end
        gc = _get_mag_comp(g_dst, I, q, a)
        _set_mag_comp!(g_dst, I, q, a, @_fma(-c_hyper_B, lap2, gc))
    end
    return nothing
end

function vectorial_mag_laplacian_cpu!(
        g_lap::Array{FT},
        g_in::Array{FT},
        grid::UniformGrid{1, FT},
        ::VelocitySet{1, Qm, FT},
        vc::Val{C},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{1, Tuple{Int, Int}}} = nothing,
    ) where {Qm, C, FT}
    xr = interior_range(grid, 1)
    ir_b = ir_bounds_override === nothing ? ((first(xr), last(xr)),) : ir_bounds_override
    bufs = (g_lap, g_in, solid_mask)
    cfg = (ir_b, Val(Qm), vc)
    @_cpu_batch for ix in xr
        _cell_mag_laplacian!(bufs[1], bufs[2], CartesianIndex(ix), cfg[1], cfg[2], cfg[3], bufs[3], FT)
    end
    return nothing
end

function vectorial_mag_laplacian_cpu!(
        g_lap::Array{FT},
        g_in::Array{FT},
        grid::UniformGrid{2, FT},
        ::VelocitySet{2, Qm, FT},
        vc::Val{C},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{2, Tuple{Int, Int}}} = nothing,
    ) where {Qm, C, FT}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    ir_b = ir_bounds_override === nothing ? ((first(xr), last(xr)), (first(yr), last(yr))) : ir_bounds_override
    bufs = (g_lap, g_in, solid_mask)
    cfg = (ir_b, Val(Qm), vc)
    @_cpu_batch for iy in yr
        for ix in xr
            _cell_mag_laplacian!(bufs[1], bufs[2], CartesianIndex(ix, iy), cfg[1], cfg[2], cfg[3], bufs[3], FT)
        end
    end
    return nothing
end

function vectorial_mag_laplacian_cpu!(
        g_lap::Array{FT},
        g_in::Array{FT},
        grid::UniformGrid{3, FT},
        ::VelocitySet{3, Qm, FT},
        vc::Val{C},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{3, Tuple{Int, Int}}} = nothing,
    ) where {Qm, C, FT}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    zr = interior_range(grid, 3)
    ir_b = ir_bounds_override === nothing ?
        ((first(xr), last(xr)), (first(yr), last(yr)), (first(zr), last(zr))) :
        ir_bounds_override
    Ny = grid.N[2]
    nyz = Ny * grid.N[3]
    h = grid.halo
    bufs = (g_lap, g_in, solid_mask)
    cfg = (ir_b, Val(Qm), vc)
    @_cpu_batch for lin_yz in 1:nyz
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            _cell_mag_laplacian!(bufs[1], bufs[2], CartesianIndex(ix, iy, iz), cfg[1], cfg[2], cfg[3], bufs[3], FT)
        end
    end
    return nothing
end

function vectorial_mag_biharmonic_apply_cpu!(
        g_dst::Array{FT},
        g_lap::Array{FT},
        c_hyper_B::FT,
        grid::UniformGrid{1, FT},
        ::VelocitySet{1, Qm, FT},
        vc::Val{C},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{1, Tuple{Int, Int}}} = nothing,
    ) where {Qm, C, FT}
    xr = interior_range(grid, 1)
    ir_b = ir_bounds_override === nothing ? ((first(xr), last(xr)),) : ir_bounds_override
    bufs = (g_dst, g_lap, solid_mask)
    cfg = (c_hyper_B, ir_b, Val(Qm), vc)
    @_cpu_batch for ix in xr
        _cell_mag_biharmonic_apply!(bufs[1], bufs[2], cfg[1], CartesianIndex(ix), cfg[2], cfg[3], cfg[4], bufs[3])
    end
    return nothing
end

function vectorial_mag_biharmonic_apply_cpu!(
        g_dst::Array{FT},
        g_lap::Array{FT},
        c_hyper_B::FT,
        grid::UniformGrid{2, FT},
        ::VelocitySet{2, Qm, FT},
        vc::Val{C},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{2, Tuple{Int, Int}}} = nothing,
    ) where {Qm, C, FT}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    ir_b = ir_bounds_override === nothing ? ((first(xr), last(xr)), (first(yr), last(yr))) : ir_bounds_override
    bufs = (g_dst, g_lap, solid_mask)
    cfg = (c_hyper_B, ir_b, Val(Qm), vc)
    @_cpu_batch for iy in yr
        for ix in xr
            _cell_mag_biharmonic_apply!(bufs[1], bufs[2], cfg[1], CartesianIndex(ix, iy), cfg[2], cfg[3], cfg[4], bufs[3])
        end
    end
    return nothing
end

function vectorial_mag_biharmonic_apply_cpu!(
        g_dst::Array{FT},
        g_lap::Array{FT},
        c_hyper_B::FT,
        grid::UniformGrid{3, FT},
        ::VelocitySet{3, Qm, FT},
        vc::Val{C},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{3, Tuple{Int, Int}}} = nothing,
    ) where {Qm, C, FT}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    zr = interior_range(grid, 3)
    ir_b = ir_bounds_override === nothing ?
        ((first(xr), last(xr)), (first(yr), last(yr)), (first(zr), last(zr))) :
        ir_bounds_override
    Ny = grid.N[2]
    nyz = Ny * grid.N[3]
    h = grid.halo
    bufs = (g_dst, g_lap, solid_mask)
    cfg = (c_hyper_B, ir_b, Val(Qm), vc)
    @_cpu_batch for lin_yz in 1:nyz
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            _cell_mag_biharmonic_apply!(bufs[1], bufs[2], cfg[1], CartesianIndex(ix, iy, iz), cfg[2], cfg[3], cfg[4], bufs[3])
        end
    end
    return nothing
end

@kernel function _vectorial_mag_laplacian_kernel!(
        g_lap,
        @Const(g_in),
        h::Int,
        ir_bounds::NTuple{D, Tuple{Int, Int}},
        vqm::Val{Qm},
        vc::Val{C},
        @Const(solid_mask),
        ::Type{FT},
    ) where {D, Qm, C, FT}
    I_raw = @index(Global, NTuple)
    I = CartesianIndex(ntuple(@inline(d -> @inbounds(I_raw[d]) + h), Val(D)))
    _cell_mag_laplacian!(g_lap, g_in, I, ir_bounds, vqm, vc, solid_mask, FT)
end

function vectorial_mag_laplacian_ka!(
        backend,
        g_lap,
        g_in,
        grid::UniformGrid{D, FT},
        ::VelocitySet{D, Qm, FT},
        vc::Val{C},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{D, Tuple{Int, Int}}} = nothing,
    ) where {D, Qm, C, FT}
    ir_b = ir_bounds_override === nothing ?
        ntuple(d -> (grid.halo + 1, grid.halo + grid.N[d]), Val(D)) :
        ir_bounds_override
    k = _launch_ka(_vectorial_mag_laplacian_kernel!, backend, Val(D))
    k(g_lap, g_in, grid.halo, ir_b, Val(Qm), vc, solid_mask, FT; ndrange = grid.N)
    _sync_cpu_ka!(backend)
    return nothing
end

@kernel function _vectorial_mag_biharmonic_apply_kernel!(
        g_dst,
        @Const(g_lap),
        c_hyper_B::FT,
        h::Int,
        ir_bounds::NTuple{D, Tuple{Int, Int}},
        vqm::Val{Qm},
        vc::Val{C},
        @Const(solid_mask),
    ) where {D, Qm, C, FT}
    I_raw = @index(Global, NTuple)
    I = CartesianIndex(ntuple(@inline(d -> @inbounds(I_raw[d]) + h), Val(D)))
    _cell_mag_biharmonic_apply!(g_dst, g_lap, c_hyper_B, I, ir_bounds, vqm, vc, solid_mask)
end

function vectorial_mag_biharmonic_apply_ka!(
        backend,
        g_dst,
        g_lap,
        c_hyper_B::FT,
        grid::UniformGrid{D, FT},
        ::VelocitySet{D, Qm, FT},
        vc::Val{C},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{D, Tuple{Int, Int}}} = nothing,
    ) where {D, Qm, C, FT}
    ir_b = ir_bounds_override === nothing ?
        ntuple(d -> (grid.halo + 1, grid.halo + grid.N[d]), Val(D)) :
        ir_bounds_override
    k = _launch_ka(_vectorial_mag_biharmonic_apply_kernel!, backend, Val(D))
    k(g_dst, g_lap, c_hyper_B, grid.halo, ir_b, Val(Qm), vc, solid_mask; ndrange = grid.N)
    _sync_cpu_ka!(backend)
    return nothing
end

end # module KernelsVectorial
