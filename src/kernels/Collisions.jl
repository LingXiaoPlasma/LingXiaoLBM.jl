module Collisions

using StaticArrays: SMatrix, SVector
using ..Lattices: VelocitySet, hermite3
using ..Forcing:
    AbstractForcing,
    AbstractForcingScheme,
    EDMForcing,
    GuoForcing,
    has_forcing,
    guo_raw_term
using ..TurbulenceLES: AbstractTurbulenceModel, NoTurbulenceModel, effective_tau
using ..Equilibrium: compute_stress_deviator, equilibrium_hydro
using ..TimerUtils: @_fma

export AbstractCollisionModel,
    BGKCollision,
    TRTCollision,
    MRTCollision,
    HRRCollision,
    needs_grad_u,
    collision_tau,
    mrt_rates,
    collide_cell

abstract type AbstractCollisionModel{FT <: AbstractFloat} end

"""
    BGKCollision(; tau=0.8, FT=Float64)

Single-relaxation-time Bhatnagar-Gross-Krook collision operator.
"""
struct BGKCollision{FT <: AbstractFloat} <: AbstractCollisionModel{FT}
    tau::FT
    omega::FT
end

function BGKCollision(tau::Real; FT::Type{<:AbstractFloat} = Float64)
    tau > 0.5 || throw(ArgumentError("tau must be > 0.5, got $tau"))
    t = FT(tau)
    return BGKCollision{FT}(t, one(FT) / t)
end
BGKCollision(; tau::Real = 0.8, FT::Type{<:AbstractFloat} = Float64) = BGKCollision(tau; FT = FT)

"""
    TRTCollision(; tau=0.8, magic=3/16, FT=Float64)

Two-relaxation-time collision operator splitting populations into symmetric (`+`) and
antisymmetric (`-`) modes with magic parameter `Λ = (τ⁺ - 1/2)(τ⁻ - 1/2)`.
`magic = 3/16` recovers exact halfway bounce-back wall location in channel Poiseuille flow.
"""
struct TRTCollision{FT <: AbstractFloat} <: AbstractCollisionModel{FT}
    tau::FT
    magic::FT
    omega_plus::FT
    omega_minus::FT
end

function TRTCollision(tau::Real; magic::Real = 3 / 16, FT::Type{<:AbstractFloat} = Float64)
    tau > 0.5 || throw(ArgumentError("tau must be > 0.5, got $tau"))
    magic > 0 || throw(ArgumentError("magic parameter Λ must be > 0, got $magic"))
    t_p = FT(tau)
    lam = FT(magic)
    t_m = lam / (t_p - FT(0.5)) + FT(0.5)
    return TRTCollision{FT}(t_p, lam, one(FT) / t_p, one(FT) / t_m)
end
TRTCollision(; tau::Real = 0.8, magic::Real = 3 / 16, FT::Type{<:AbstractFloat} = Float64) =
    TRTCollision(tau; magic = magic, FT = FT)

"""
    MRTCollision(; tau=0.8, tau_bulk=tau, s_ghost=1.0, FT=Float64)

Multiple-relaxation-time collision operator in weighted Gram-Schmidt moment space, allowing
independent bulk viscosity (`tau_bulk`) and tunable higher-order ghost mode damping (`s_ghost`).
"""
struct MRTCollision{FT <: AbstractFloat} <: AbstractCollisionModel{FT}
    tau::FT
    tau_bulk::FT
    s_ghost::FT
end

function MRTCollision(
        tau::Real; tau_bulk::Real = tau, s_ghost::Real = 1.0, FT::Type{<:AbstractFloat} = Float64
    )
    tau > 0.5 || throw(ArgumentError("tau must be > 0.5, got $tau"))
    tau_bulk > 0.5 || throw(ArgumentError("tau_bulk must be > 0.5, got $tau_bulk"))
    0.0 < s_ghost < 2.0 || throw(ArgumentError("s_ghost must lie in (0, 2), got $s_ghost"))
    return MRTCollision{FT}(FT(tau), FT(tau_bulk), FT(s_ghost))
end
MRTCollision(; tau::Real = 0.8, tau_bulk::Real = tau, s_ghost::Real = 1.0, FT::Type{<:AbstractFloat} = Float64) =
    MRTCollision(tau; tau_bulk = tau_bulk, s_ghost = s_ghost, FT = FT)

"""
    HRRCollision(; tau=0.8, sigma=0.98, FT=Float64)

Hybrid Recursive Regularization collision operator blending projected LBM off-equilibrium
stress with second-order finite-difference strain rate `S_{αβ}` (`σ ∈ [0, 1]`) and
recursive 3rd-order Hermite reconstruction.
"""
struct HRRCollision{FT <: AbstractFloat} <: AbstractCollisionModel{FT}
    tau::FT
    sigma::FT
end

function HRRCollision(tau::Real; sigma::Real = 0.98, FT::Type{<:AbstractFloat} = Float64)
    tau > 0.5 || throw(ArgumentError("tau must be > 0.5, got $tau"))
    0.0 <= sigma <= 1.0 || throw(ArgumentError("HRR sigma must lie in [0, 1], got $sigma"))
    return HRRCollision{FT}(FT(tau), FT(sigma))
end
HRRCollision(; tau::Real = 0.8, sigma::Real = 0.98, FT::Type{<:AbstractFloat} = Float64) =
    HRRCollision(tau; sigma = sigma, FT = FT)

@inline needs_grad_u(::AbstractCollisionModel) = false
@inline needs_grad_u(::HRRCollision) = true

@inline collision_tau(c::AbstractCollisionModel) = c.tau

@inline function mrt_rates(
        coll::MRTCollision{FT}, ::VelocitySet{D, Q, FT}, omega_shear::FT
    ) where {D, Q, FT}
    omega_bulk = one(FT) / coll.tau_bulk
    s_ghost = coll.s_ghost
    n_shear_end = 1 + D + (D * (D + 1)) ÷ 2
    return SVector{Q, FT}(
        ntuple(Val(Q)) do r
            if r <= 1 + D
                zero(FT)
            elseif D == 1 && r == 3
                omega_shear
            elseif D >= 2 && r == D + 2
                omega_bulk
            elseif r <= n_shear_end
                omega_shear
            else
                s_ghost
            end
        end,
    )
end

@inline function _pi_neq_norm(
        lat::VelocitySet{D, Q, FT}, f_loc::SVector{Q, FT}, f_eq::SVector{Q, FT}
    ) where {D, Q, FT}
    s = zero(FT)
    @inbounds for α in 1:D, β in 1:D
        acc = zero(FT)
        for i in 1:Q
            acc = @_fma(FT(lat.c[α, i] * lat.c[β, i]), f_loc[i] - f_eq[i], acc)
        end
        s = @_fma(acc, acc, s)
    end
    return sqrt(s)
end

@inline function _effective_tau(
        les::AbstractTurbulenceModel,
        tau_0::FT,
        rho::FT,
        lat::VelocitySet{D, Q, FT},
        f_loc::SVector{Q, FT},
        f_eq::SVector{Q, FT},
    ) where {D, Q, FT}
    if les isa NoTurbulenceModel
        return tau_0
    end
    return effective_tau(les, tau_0, rho, lat.cs2, _pi_neq_norm(lat, f_loc, f_eq))
end

# ------------------------------------------------------------------------------
# BGK collision
# ------------------------------------------------------------------------------
@inline function collide_cell(
        coll::BGKCollision{FT},
        lat::VelocitySet{D, Q, FT},
        f_loc::SVector{Q, FT},
        rho::FT,
        u::SVector{C, FT},
        p::FT,
        B::SVector{C, FT},
        B0::SVector{C, FT},
        inv_mu0::FT,
        F::SVector{C, FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        grad_u::SMatrix{D, C, FT},
        ::Val{HasMHD},
        ::Val{SplitB0},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    use_edm = has_forcing(forcing) && scheme isa EDMForcing
    u_eq = use_edm ? (u - (FT(0.5) / rho) * F) : u
    pi_dev = compute_stress_deviator(
        rho, u_eq, p, B, B0, inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0)
    )
    f_eq = SVector{Q, FT}(
        ntuple(Val(Q)) do i
            equilibrium_hydro(lat, i, rho, u_eq, pi_dev, Val(false))
        end,
    )

    tau_eff = _effective_tau(les, coll.tau, rho, lat, f_loc, f_eq)
    omega = les isa NoTurbulenceModel ? coll.omega : (one(FT) / tau_eff)

    if !has_forcing(forcing)
        return SVector{Q, FT}(
            ntuple(Val(Q)) do i
                @inbounds @_fma(-omega, f_loc[i] - f_eq[i], f_loc[i])
            end,
        )
    elseif scheme isa GuoForcing
        fac = one(FT) - FT(0.5) * omega
        return SVector{Q, FT}(
            ntuple(Val(Q)) do i
                @inbounds begin
                    s_i = fac * guo_raw_term(lat, i, u, F)
                    @_fma(-omega, f_loc[i] - f_eq[i], f_loc[i] + s_i)
                end
            end,
        )
    else
        u_shift = u + (FT(0.5) / rho) * F
        pi_shift = compute_stress_deviator(
            rho, u_shift, p, B, B0, inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0)
        )
        return SVector{Q, FT}(
            ntuple(Val(Q)) do i
                @inbounds begin
                    f_eq_shift = equilibrium_hydro(lat, i, rho, u_shift, pi_shift, Val(false))
                    s_i = f_eq_shift - f_eq[i]
                    @_fma(-omega, f_loc[i] - f_eq[i], f_loc[i] + s_i)
                end
            end,
        )
    end
end

# ------------------------------------------------------------------------------
# TRT collision
# ------------------------------------------------------------------------------
@inline function collide_cell(
        coll::TRTCollision{FT},
        lat::VelocitySet{D, Q, FT},
        f_loc::SVector{Q, FT},
        rho::FT,
        u::SVector{C, FT},
        p::FT,
        B::SVector{C, FT},
        B0::SVector{C, FT},
        inv_mu0::FT,
        F::SVector{C, FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        grad_u::SMatrix{D, C, FT},
        ::Val{HasMHD},
        ::Val{SplitB0},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    use_edm = has_forcing(forcing) && scheme isa EDMForcing
    u_eq = use_edm ? (u - (FT(0.5) / rho) * F) : u
    pi_dev = compute_stress_deviator(
        rho, u_eq, p, B, B0, inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0)
    )
    f_eq = SVector{Q, FT}(
        ntuple(Val(Q)) do i
            equilibrium_hydro(lat, i, rho, u_eq, pi_dev, Val(false))
        end,
    )

    omega_p, omega_m = if les isa NoTurbulenceModel
        (coll.omega_plus, coll.omega_minus)
    else
        tau_eff = _effective_tau(les, coll.tau, rho, lat, f_loc, f_eq)
        (one(FT) / tau_eff, one(FT) / (coll.magic / (tau_eff - FT(0.5)) + FT(0.5)))
    end

    if !has_forcing(forcing)
        return SVector{Q, FT}(
            ntuple(Val(Q)) do i
                @inbounds begin
                    oi = lat.opp[i]
                    df_p = FT(0.5) * ((f_loc[i] - f_eq[i]) + (f_loc[oi] - f_eq[oi]))
                    df_m = FT(0.5) * ((f_loc[i] - f_eq[i]) - (f_loc[oi] - f_eq[oi]))
                    f_loc[i] - omega_p * df_p - omega_m * df_m
                end
            end,
        )
    elseif scheme isa GuoForcing
        fac_p = one(FT) - FT(0.5) * omega_p
        fac_m = one(FT) - FT(0.5) * omega_m
        g_raw = SVector{Q, FT}(ntuple(i -> guo_raw_term(lat, i, u, F), Val(Q)))
        return SVector{Q, FT}(
            ntuple(Val(Q)) do i
                @inbounds begin
                    oi = lat.opp[i]
                    df_p = FT(0.5) * ((f_loc[i] - f_eq[i]) + (f_loc[oi] - f_eq[oi]))
                    df_m = FT(0.5) * ((f_loc[i] - f_eq[i]) - (f_loc[oi] - f_eq[oi]))
                    s_p = FT(0.5) * (g_raw[i] + g_raw[oi])
                    s_m = FT(0.5) * (g_raw[i] - g_raw[oi])
                    f_loc[i] - omega_p * df_p - omega_m * df_m + fac_p * s_p + fac_m * s_m
                end
            end,
        )
    else
        u_shift = u + (FT(0.5) / rho) * F
        pi_shift = compute_stress_deviator(
            rho, u_shift, p, B, B0, inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0)
        )
        return SVector{Q, FT}(
            ntuple(Val(Q)) do i
                @inbounds begin
                    oi = lat.opp[i]
                    df_p = FT(0.5) * ((f_loc[i] - f_eq[i]) + (f_loc[oi] - f_eq[oi]))
                    df_m = FT(0.5) * ((f_loc[i] - f_eq[i]) - (f_loc[oi] - f_eq[oi]))
                    f_eq_shift = equilibrium_hydro(lat, i, rho, u_shift, pi_shift, Val(false))
                    f_loc[i] - omega_p * df_p - omega_m * df_m + (f_eq_shift - f_eq[i])
                end
            end,
        )
    end
end

# ------------------------------------------------------------------------------
# MRT collision
# ------------------------------------------------------------------------------
@inline function _mrt_transform_relax(
        M::SMatrix{Q, Q, FT}, M_inv::SMatrix{Q, Q, FT}, rates::SVector{Q, FT}, df::SVector{Q, FT}
    ) where {Q, FT}
    m_star = SVector{Q, FT}(
        ntuple(Val(Q)) do r
            acc = zero(FT)
            @inbounds for j in 1:Q
                acc = @_fma(M[r, j], df[j], acc)
            end
            @inbounds -rates[r] * acc
        end,
    )
    return SVector{Q, FT}(
        ntuple(Val(Q)) do i
            delta = zero(FT)
            @inbounds for r in 1:Q
                delta = @_fma(M_inv[i, r], m_star[r], delta)
            end
            delta
        end,
    )
end

@inline function _mrt_transform_guo(
        M::SMatrix{Q, Q, FT},
        M_inv::SMatrix{Q, Q, FT},
        rates::SVector{Q, FT},
        df::SVector{Q, FT},
        g_raw::SVector{Q, FT},
    ) where {Q, FT}
    m_star = SVector{Q, FT}(
        ntuple(Val(Q)) do r
            acc_df = zero(FT)
            acc_f = zero(FT)
            @inbounds for j in 1:Q
                m_rj = M[r, j]
                acc_df = @_fma(m_rj, df[j], acc_df)
                acc_f = @_fma(m_rj, g_raw[j], acc_f)
            end
            @inbounds s_r = rates[r]
            @_fma(-s_r, acc_df, (one(FT) - FT(0.5) * s_r) * acc_f)
        end,
    )
    return SVector{Q, FT}(
        ntuple(Val(Q)) do i
            delta = zero(FT)
            @inbounds for r in 1:Q
                delta = @_fma(M_inv[i, r], m_star[r], delta)
            end
            delta
        end,
    )
end

@inline function collide_cell(
        coll::MRTCollision{FT},
        lat::VelocitySet{D, Q, FT},
        f_loc::SVector{Q, FT},
        rho::FT,
        u::SVector{C, FT},
        p::FT,
        B::SVector{C, FT},
        B0::SVector{C, FT},
        inv_mu0::FT,
        F::SVector{C, FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        grad_u::SMatrix{D, C, FT},
        ::Val{HasMHD},
        ::Val{SplitB0},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    use_edm = has_forcing(forcing) && scheme isa EDMForcing
    u_eq = use_edm ? (u - (FT(0.5) / rho) * F) : u
    pi_dev = compute_stress_deviator(
        rho, u_eq, p, B, B0, inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0)
    )
    f_eq = SVector{Q, FT}(
        ntuple(Val(Q)) do i
            equilibrium_hydro(lat, i, rho, u_eq, pi_dev, Val(false))
        end,
    )
    df = f_loc - f_eq
    tau_eff = _effective_tau(les, coll.tau, rho, lat, f_loc, f_eq)
    rates = mrt_rates(coll, lat, one(FT) / tau_eff)

    if !has_forcing(forcing)
        delta_plain = _mrt_transform_relax(lat.M, lat.M_inv, rates, df)
        return f_loc + delta_plain
    elseif scheme isa GuoForcing
        g_raw = SVector{Q, FT}(ntuple(i -> guo_raw_term(lat, i, u, F), Val(Q)))
        delta_guo = _mrt_transform_guo(lat.M, lat.M_inv, rates, df, g_raw)
        return f_loc + delta_guo
    else
        u_shift = u + (FT(0.5) / rho) * F
        pi_shift = compute_stress_deviator(
            rho, u_shift, p, B, B0, inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0)
        )
        delta_edm = _mrt_transform_relax(lat.M, lat.M_inv, rates, df)
        return SVector{Q, FT}(
            ntuple(Val(Q)) do i
                f_eq_shift = equilibrium_hydro(lat, i, rho, u_shift, pi_shift, Val(false))
                @inbounds f_loc[i] + delta_edm[i] + (f_eq_shift - f_eq[i])
            end,
        )
    end
end

# ------------------------------------------------------------------------------
# HRR collision (Hybrid Recursive Regularization)
# ------------------------------------------------------------------------------
@inline function collide_cell(
        coll::HRRCollision{FT},
        lat::VelocitySet{D, Q, FT},
        f_loc::SVector{Q, FT},
        rho::FT,
        u::SVector{C, FT},
        p::FT,
        B::SVector{C, FT},
        B0::SVector{C, FT},
        inv_mu0::FT,
        F::SVector{C, FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        grad_u::SMatrix{D, C, FT},
        ::Val{HasMHD},
        ::Val{SplitB0},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    cs2 = lat.cs2
    inv_cs2 = lat.inv_cs2
    inv_cs4 = lat.inv_cs4
    inv_cs6 = inv_cs4 * inv_cs2

    pi_dev = compute_stress_deviator(
        rho, u, p, B, B0, inv_mu0, cs2, Val(D), Val(HasMHD), Val(SplitB0)
    )
    f_eq = SVector{Q, FT}(
        ntuple(Val(Q)) do i
            equilibrium_hydro(lat, i, rho, u, pi_dev, Val(D > 1))
        end,
    )

    tau_eff = _effective_tau(les, coll.tau, rho, lat, f_loc, f_eq)
    omega = one(FT) / tau_eff
    σ = coll.sigma
    has_f = has_forcing(forcing)

    # Blend LBM non-equilibrium second moment with -2 ρ τ_eff cs^2 S_{αβ}^{FD}
    a1 = SMatrix{D, D, FT}(
        ntuple(Val(D * D)) do idx
            α = mod1(idx, D)
            β = fld1(idx, D)
            pi_lbm = zero(FT)
            @inbounds for i in 1:Q
                pi_lbm = @_fma(FT(lat.c[α, i] * lat.c[β, i]), f_loc[i] - f_eq[i], pi_lbm)
            end
            if has_f
                pi_lbm += FT(0.5) * (u[α] * F[β] + F[α] * u[β])
            end
            @inbounds S_ab = FT(0.5) * (grad_u[α, β] + grad_u[β, α])
            pi_fd = -FT(2) * rho * tau_eff * cs2 * S_ab
            @_fma(σ, pi_lbm, (one(FT) - σ) * pi_fd)
        end,
    )

    one_minus_omega = one(FT) - omega
    fac_guo = one(FT) - FT(0.5) * omega

    return SVector{Q, FT}(
        ntuple(Val(Q)) do i
            # 2nd-order Hermite off-equilibrium (subtracting 0.5*(uF + Fu) from a1 gives raw f_neq stress)
            h2_sum = zero(FT)
            @inbounds for α in 1:D, β in 1:D
                cα = FT(lat.c[α, i])
                cβ = FT(lat.c[β, i])
                h2 = @_fma(cα, cβ, α == β ? -cs2 : zero(FT))
                a1_raw = has_f ? (a1[α, β] - FT(0.5) * (u[α] * F[β] + F[α] * u[β])) : a1[α, β]
                h2_sum = @_fma(a1_raw, h2, h2_sum)
            end

            h3_sum = zero(FT)
            if D > 1
                @inbounds for α in 1:D, β in 1:D, γ in 1:D
                    if !(α == β && β == γ)
                        a1_rec = u[α] * a1[β, γ] + u[β] * a1[α, γ] + u[γ] * a1[α, β]
                        h3_sum = @_fma(a1_rec, hermite3(lat, i, α, β, γ), h3_sum)
                    end
                end
            end

            @inbounds f_neq_hrr = lat.w[i] * (
                FT(0.5) * inv_cs4 * h2_sum + (h3_sum * inv_cs6) / FT(6)
            )
            s_i = has_f ? (fac_guo * guo_raw_term(lat, i, u, F)) : zero(FT)
            @inbounds @_fma(one_minus_omega, f_neq_hrr, f_eq[i] + s_i)
        end,
    )
end

end # module Collisions
