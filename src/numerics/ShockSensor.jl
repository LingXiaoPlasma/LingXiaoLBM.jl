module ShockSensor

using StaticArrays: SMatrix, SVector
using ..Collisions: _grad_u_trace
using ..CompressibleConfig: CompressibleParams
using ..CubicDefect: _shift_axis_ci
using ..TimerUtils: _fast_sqrt

export evaluate_shock_sensor, evaluate_filter_weight

@inline _read_s_ci(arr, I::CartesianIndex{1}) = @inbounds arr[I[1]]
@inline _read_s_ci(arr, I::CartesianIndex{2}) = @inbounds arr[I[1], I[2]]
@inline _read_s_ci(arr, I::CartesianIndex{3}) = @inbounds arr[I[1], I[2], I[3]]

@inline _read_vc_ci(arr, I::CartesianIndex{1}, c::Int) = @inbounds arr[I[1], c]
@inline _read_vc_ci(arr, I::CartesianIndex{2}, c::Int) = @inbounds arr[I[1], I[2], c]
@inline _read_vc_ci(arr, I::CartesianIndex{3}, c::Int) = @inbounds arr[I[1], I[2], I[3], c]

@inline function _cell_pstar(
        p_arr, B_arr, B0_arr, I::CartesianIndex{D}, inv_mu0::FT,
        ::Val{C}, ::Val{HasMHD}, ::Val{SplitB0},
    ) where {D, C, FT, HasMHD, SplitB0}
    p_val = _read_s_ci(p_arr, I)
    if !HasMHD
        return p_val
    end
    b_sq = sum(
        ntuple(
            (
                @inline function (a)

                    b = _read_vc_ci(B_arr, I, a)
                    return b * b

                end
            ), Val(C)
        ),
    )
    return p_val + FT(0.5) * inv_mu0 * b_sq
end

@inline function _pstar_jump_axis(
        p_arr, B_arr, B0_arr, pstar_c::FT, I::CartesianIndex{D}, α::Int,
        inv_mu0::FT, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0},
    ) where {D, C, FT, HasMHD, SplitB0}
    p_p = _cell_pstar(p_arr, B_arr, B0_arr, _shift_axis_ci(I, α, 1), inv_mu0, vc, vmhd, vsplit)
    p_m = _cell_pstar(p_arr, B_arr, B0_arr, _shift_axis_ci(I, α, -1), inv_mu0, vc, vmhd, vsplit)
    denom = p_p + FT(2) * pstar_c + p_m + FT(1.0e-12)
    return abs(p_p - FT(2) * pstar_c + p_m) / denom
end

@inline function _density_jump_axis(
        rho_arr, rho_c::FT, I::CartesianIndex{D}, α::Int
    ) where {D, FT}
    r_p = _read_s_ci(rho_arr, _shift_axis_ci(I, α, 1))
    r_m = _read_s_ci(rho_arr, _shift_axis_ci(I, α, -1))
    return abs(r_p - FT(2) * rho_c + r_m) / (r_p + FT(2) * rho_c + r_m + FT(1.0e-12))
end

@inline function _mag_jump_axis(
        B_arr, I::CartesianIndex{D}, α::Int, ::Val{C}, ::Type{FT}
    ) where {D, C, FT}
    Ip = _shift_axis_ci(I, α, 1)
    Im = _shift_axis_ci(I, α, -1)
    d2_sq = zero(FT)
    n0_sq = zero(FT)
    np_sq = zero(FT)
    nm_sq = zero(FT)
    # Check transverse components (c != α): by ∇⋅B = 0, current sheets jump across B_⊥,
    # making χ_B rotationally invariant in B_⊥ without dilution by normal B_α.
    @inbounds for c in 1:C
        if c != α
            b0 = _read_vc_ci(B_arr, I, c)
            bp = _read_vc_ci(B_arr, Ip, c)
            bm = _read_vc_ci(B_arr, Im, c)
            d2 = bp - FT(2) * b0 + bm
            d2_sq += d2 * d2
            n0_sq += b0 * b0
            np_sq += bp * bp
            nm_sq += bm * bm
        end
    end
    return _fast_sqrt(d2_sq) / (_fast_sqrt(np_sq) + FT(2) * _fast_sqrt(n0_sq) + _fast_sqrt(nm_sq) + FT(1.0e-6))
end

@inline _curl_u_sq(::SMatrix{1, C, FT}) where {C, FT} = zero(FT)
@inline function _curl_u_sq(g::SMatrix{2, C, FT}) where {C, FT}
    @inbounds wz = g[1, 2] - g[2, 1]
    if C == 3
        @inbounds wx = g[2, 3]
        @inbounds wy = -g[1, 3]
        return wx * wx + wy * wy + wz * wz
    end
    return wz * wz
end
@inline function _curl_u_sq(g::SMatrix{3, C, FT}) where {C, FT}
    @inbounds begin
        wx = g[2, 3] - g[3, 2]
        wy = g[3, 1] - g[1, 3]
        wz = g[1, 2] - g[2, 1]
    end
    return wx * wx + wy * wy + wz * wz
end

"""
    evaluate_shock_sensor(rho_arr, p_arr, B_arr, B0_arr, grad_u,
                          rho_c, p_c, B_pert_c, I, cparams)
        -> (s_shock, s_disc, zeta_art, mu_art, kappa_art, eta_art)

Evaluate the Jameson second-difference pressure/density/magnetic jump indicator gated by
a compressive Ducros switch, returning discontinuity weights and artificial transport.
Under `SplitB0`, uses perturbation magnetic pressure `p + |B_1|^2 / (2 mu_0)` so static
background field curvature does not falsely trigger the shock sensor.
"""
@inline function evaluate_shock_sensor(
        rho_arr,
        p_arr,
        B_arr,
        B0_arr,
        grad_u::SMatrix{D, C, FT},
        rho_c::FT,
        p_c::FT,
        B_pert_c::SVector{C, FT},
        I::CartesianIndex{D},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        B_tot_c::SVector{C, FT} = B_pert_c,
    ) where {D, C, FT <: AbstractFloat, HasMHD, SplitB0}
    vc = Val(C)
    vmhd = Val(HasMHD)
    vsplit = Val(SplitB0)
    b_sq_c = HasMHD ? sum(abs2, B_pert_c) : zero(FT)
    pstar_c = p_c + FT(0.5) * cparams.inv_mu0 * b_sq_c

    chi_p = maximum(
        ntuple(@inline(α -> _pstar_jump_axis(p_arr, B_arr, B0_arr, pstar_c, I, α, cparams.inv_mu0, vc, vmhd, vsplit)), Val(D)),
    )
    chi_rho = maximum(
        ntuple(@inline(α -> _density_jump_axis(rho_arr, rho_c, I, α)), Val(D)),
    )
    chi_B = if HasMHD
        maximum(ntuple(@inline(α -> _mag_jump_axis(B_arr, I, α, vc, FT)), Val(D)))
    else
        zero(FT)
    end

    inv_span = one(FT) / max(cparams.chi_sat - cparams.chi_th, FT(1.0e-12))
    ramp_p = clamp((chi_p - cparams.chi_th) * inv_span, zero(FT), one(FT))
    ramp_rho = clamp((chi_rho - cparams.chi_th) * inv_span, zero(FT), one(FT))
    ramp_B = clamp((chi_B - cparams.chi_th) * inv_span, zero(FT), one(FT))

    div_u = _grad_u_trace(grad_u)
    curl_sq = _curl_u_sq(grad_u)
    theta_ducros = div_u < zero(FT) ?
        (div_u * div_u) / (div_u * div_u + curl_sq + FT(1.0e-12)) : zero(FT)

    s_shock = ramp_p * theta_ducros
    s_disc = max(s_shock, ramp_rho, ramp_B)

    va_raw = HasMHD ? (cparams.inv_mu0 * sum(abs2, B_tot_c) / rho_c) : zero(FT)
    va_sq = (HasMHD && cparams.boris_inv_cA2 > zero(FT)) ?
        (va_raw / (one(FT) + va_raw * cparams.boris_inv_cA2)) : va_raw
    c_fast = _fast_sqrt(cparams.gamma * p_c / rho_c + va_sq)

    zeta_art = cparams.c_art_bulk * s_shock * rho_c * c_fast
    mu_art = cparams.c_art_shear * max(s_shock, FT(0.25) * s_disc) * rho_c * c_fast
    kappa_art = cparams.c_art_kappa * max(s_shock, FT(0.25) * ramp_p) * rho_c * cparams.cp * c_fast
    eta_art = HasMHD ? (cparams.c_art_eta * max(s_shock, ramp_B) * c_fast) : zero(FT)
    return s_shock, s_disc, zeta_art, mu_art, kappa_art, eta_art
end

@inline function _axis_filter_jumps(
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        solid_mask,
        rho_c::FT,
        p_c::FT,
        B_pert_c::SVector{C, FT},
        c_fast::FT,
        I::CartesianIndex{D},
        d::Int,
        cparams::CompressibleParams{D, C, FT, HasMHD},
    ) where {D, C, FT <: AbstractFloat, HasMHD}
    Ip = _shift_axis_ci(I, d, 1)
    Im = _shift_axis_ci(I, d, -1)
    if solid_mask !== nothing && (@inbounds(solid_mask[Ip]) || @inbounds(solid_mask[Im]))
        return zero(FT), zero(FT)
    end

    r_p = _read_s_ci(rho_arr, Ip)
    r_m = _read_s_ci(rho_arr, Im)
    chi_r = abs(r_p - FT(2) * rho_c + r_m) / (r_p + FT(2) * rho_c + r_m + FT(1.0e-12))

    # Exclude longitudinal B_d so non-solenoidal ∇⋅B waves do not spuriously trigger chi_p.
    bt_sq_p = zero(FT)
    bt_sq_c = zero(FT)
    bt_sq_m = zero(FT)
    d2u_sq = zero(FT)
    d2b_sq = zero(FT)
    nb_p_sq = zero(FT)
    nb_c_sq = zero(FT)
    nb_m_sq = zero(FT)
    @inbounds for c in 1:C
        uc = _read_vc_ci(u_arr, I, c)
        up = _read_vc_ci(u_arr, Ip, c)
        um = _read_vc_ci(u_arr, Im, c)
        du2 = up - FT(2) * uc + um
        d2u_sq += du2 * du2
        if HasMHD
            bp = _read_vc_ci(B_arr, Ip, c)
            bc = B_pert_c[c]
            bm = _read_vc_ci(B_arr, Im, c)
            if c != d
                bt_sq_p += bp * bp
                bt_sq_c += bc * bc
                bt_sq_m += bm * bm
                db2 = bp - FT(2) * bc + bm
                d2b_sq += db2 * db2
                nb_p_sq += bp * bp
                nb_c_sq += bc * bc
                nb_m_sq += bm * bm
            end
        end
    end

    ps_p = _read_s_ci(p_arr, Ip) + FT(0.5) * cparams.inv_mu0 * bt_sq_p
    ps_c = p_c + FT(0.5) * cparams.inv_mu0 * bt_sq_c
    ps_m = _read_s_ci(p_arr, Im) + FT(0.5) * cparams.inv_mu0 * bt_sq_m
    chi_p = abs(ps_p - FT(2) * ps_c + ps_m) / (ps_p + FT(2) * ps_c + ps_m + FT(1.0e-12))

    chi_u = _fast_sqrt(d2u_sq) / (FT(4) * c_fast + FT(1.0e-12))
    chi_b = if HasMHD && C >= 2
        _fast_sqrt(d2b_sq) / (
            _fast_sqrt(nb_p_sq) + FT(2) * _fast_sqrt(nb_c_sq) + _fast_sqrt(nb_m_sq) +
                FT(0.1) * _fast_sqrt(rho_c / cparams.inv_mu0) * c_fast + FT(1.0e-6)
        )
    else
        zero(FT)
    end
    return max(chi_p, chi_u, chi_b), chi_r
end

"""
    evaluate_filter_weight(rho_arr, u_arr, p_arr, B_arr, solid_mask, grad_u,
                           rho_c, p_c, B_pert_c, I, cparams) -> FT

Evaluate the scalar per-cell weight for the conservative 1-hop discontinuity population
filter (`cparams.c_filter`), combining rotation-invariant second-difference indicators for
compression/MHD waves (`p + |B_⊥|²/(2μ₀)`, `u`, `B_⊥`) and contact density jumps (`ρ`),
with compressive Ducros vorticity shielding in `D >= 2`.
"""
@inline function evaluate_filter_weight(
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        solid_mask,
        grad_u::SMatrix{D, C, FT},
        rho_c::FT,
        p_c::FT,
        B_pert_c::SVector{C, FT},
        I::CartesianIndex{D},
        cparams::CompressibleParams{D, C, FT, HasMHD},
        B_tot_c::SVector{C, FT} = B_pert_c,
    ) where {D, C, FT <: AbstractFloat, HasMHD}
    cparams.c_filter <= zero(FT) && return zero(FT)
    va_raw_c = HasMHD ? cparams.inv_mu0 * sum(abs2, B_tot_c) / rho_c : zero(FT)
    va_sq_c = va_raw_c / (one(FT) + va_raw_c * cparams.boris_inv_cA2)
    c_fast = _fast_sqrt(cparams.gamma * p_c / rho_c + va_sq_c)

    chi_wave = zero(FT)
    chi_ent = zero(FT)
    for d in 1:D
        cw, ce = _axis_filter_jumps(
            rho_arr, u_arr, p_arr, B_arr, solid_mask,
            rho_c, p_c, B_pert_c, c_fast, I, d, cparams,
        )
        chi_wave = max(chi_wave, cw)
        chi_ent = max(chi_ent, ce)
    end

    sw = clamp((chi_wave - FT(0.0025)) / FT(0.045 - 0.0025), zero(FT), one(FT))
    se = clamp((chi_ent - FT(0.025)) / FT(0.12 - 0.025), zero(FT), one(FT))
    w = max(sw, FT(0.05 / 0.22) * se)
    if D >= 2
        div_u = _grad_u_trace(grad_u)
        curl_sq = _curl_u_sq(grad_u)
        theta_ducros = div_u < zero(FT) ?
            (div_u * div_u) / (div_u * div_u + curl_sq + FT(1.0e-12)) : zero(FT)
        w *= theta_ducros
    end
    return (cparams.c_filter / FT(D)) * w
end

end # module ShockSensor
