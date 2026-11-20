module Collisions

using StaticArrays: SMatrix, SVector
using ..Lattices: VelocitySet
using ..Forcing:
    AbstractForcing,
    AbstractForcingScheme,
    EDMForcing,
    GuoForcing,
    has_forcing,
    guo_raw_term
using ..TurbulenceLES: AbstractTurbulenceModel, NoTurbulenceModel, effective_tau
using ..Equilibrium:
    compute_energy_flux_and_tensor,
    compute_hall_drift,
    compute_hall_poynting_flux,
    compute_stress_deviator,
    equilibrium_energy,
    equilibrium_hydro,
    equilibrium_magnetic,
    equilibrium_transverse,
    hermite3_compressible_equilibrium_term,
    hermite3_hrr_term
using ..TimerUtils: @_fma

export AbstractCollisionModel,
    BGKCollision,
    TRTCollision,
    MRTCollision,
    HRRCollision,
    needs_grad_u,
    collision_tau,
    mrt_rates,
    collide_cell,
    collide_compressible_cell,
    collide_transverse,
    collide_compressible_transverse,
    collide_magnetic,
    collide_energy

"""
    AbstractCollisionModel{FT<:AbstractFloat}

Abstract supertype for LBM collision operators (`BGKCollision`, `TRTCollision`,
`MRTCollision`, `HRRCollision`).
"""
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

"""
    needs_grad_u(coll::AbstractCollisionModel) -> Bool

Return `true` when `coll` requires precomputed spatial velocity gradients `∇u` (`HRRCollision`).
"""
@inline needs_grad_u(::AbstractCollisionModel) = false
@inline needs_grad_u(::HRRCollision) = true

"""
    collision_tau(coll::AbstractCollisionModel)

Return the primary hydrodynamic shear relaxation time `τ` of collision operator `coll`.
"""
@inline collision_tau(c::AbstractCollisionModel) = c.tau

"""
    mrt_rates(coll::MRTCollision{FT}, lat::VelocitySet{D, Q, FT}, omega_shear::FT) -> SVector{Q, FT}

Return the per-mode relaxation-rate vector in moment space (zero for conserved moments,
`omega_bulk` for trace/bulk stress, `omega_shear` for shear stress, and `s_ghost` for
higher-order ghost modes).
"""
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
"""
    collide_cell(coll, lat, f_loc, rho, u, p, B, B0, inv_mu0, F, grad_u, forcing, scheme, les) -> SVector{Q, FT}

Evaluate single-cell post-collision hydrodynamic populations `f*` using the collision
operator `coll` (`BGKCollision`, `TRTCollision`, `MRTCollision`, or `HRRCollision`),
optionally incorporating Smagorinsky LES eddy viscosity and body-force terms (`GuoForcing`
or `EDMForcing`).
"""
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
    inv_cs4 = lat.inv_cs4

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

            h3_sum = D > 1 ? hermite3_hrr_term(lat, i, u, a1) : zero(FT)

            @inbounds f_neq_hrr = lat.w[i] * @_fma(FT(0.5) * inv_cs4, h2_sum, h3_sum)
            s_i = has_f ? (fac_guo * guo_raw_term(lat, i, u, F)) : zero(FT)
            @inbounds @_fma(one_minus_omega, f_neq_hrr, f_eq[i] + s_i)
        end,
    )
end

# ------------------------------------------------------------------------------
# Transverse auxiliary momentum ϕ_{a,k} collision (C > D)
# ------------------------------------------------------------------------------
"""
    collide_transverse(coll::AbstractCollisionModel, lat_t, phi_loc, rho_ua, u_a, u, flux_a, F_a, F, forcing) -> SVector{Qt, FT}
    collide_transverse(tau_phi::FT, lat_t, phi_loc, rho_ua, u_a, u, flux_a, F_a, F, forcing) -> SVector{Qt, FT}

Relax transverse auxiliary momentum distribution `ϕ_{a,k}` toward `ϕ_{a,k}^{eq}` with Guo forcing.
When `coll` is `TRTCollision`, relaxes the odd diffusive flux mode at `omega_plus` (`1/tau`)
and the even mode at `omega_minus` (`Λ = coll.magic`) for exact halfway wall placement.
"""
@inline function collide_transverse(
        coll::AbstractCollisionModel{FT},
        lat_t::VelocitySet{D, Qt, FT},
        phi_loc::SVector{Qt, FT},
        rho_ua::FT,
        u_a::FT,
        u::SVector{C, FT},
        flux_a::SVector{D, FT},
        F_a::FT,
        F::SVector{C, FT},
        forcing::AbstractForcing,
    ) where {D, Qt, C, FT <: AbstractFloat}
    omega_phi = one(FT) / FT(collision_tau(coll))
    has_f = has_forcing(forcing)
    fac = one(FT) - FT(0.5) * omega_phi
    inv_cs2 = lat_t.inv_cs2
    return SVector{Qt, FT}(
        ntuple(Val(Qt)) do k
            @inbounds begin
                phi_eq_k = equilibrium_transverse(lat_t, k, rho_ua, flux_a)
                s_k = if has_f
                    c_dot_fu = zero(FT)
                    for β in 1:D
                        c_dot_fu = @_fma(
                            FT(lat_t.c[β, k]),
                            @_fma(F_a, u[β], u_a * F[β]),
                            c_dot_fu,
                        )
                    end
                    fac * lat_t.w[k] * @_fma(inv_cs2, c_dot_fu, F_a)
                else
                    zero(FT)
                end
                @_fma(-omega_phi, phi_loc[k] - phi_eq_k, phi_loc[k] + s_k)
            end
        end,
    )
end

@inline function collide_transverse(
        coll::TRTCollision{FT},
        lat_t::VelocitySet{D, Qt, FT},
        phi_loc::SVector{Qt, FT},
        rho_ua::FT,
        u_a::FT,
        u::SVector{C, FT},
        flux_a::SVector{D, FT},
        F_a::FT,
        F::SVector{C, FT},
        forcing::AbstractForcing,
    ) where {D, Qt, C, FT <: AbstractFloat}
    omega_odd = coll.omega_plus
    omega_even = coll.omega_minus
    has_f = has_forcing(forcing)
    fac_even = one(FT) - FT(0.5) * omega_even
    fac_odd = one(FT) - FT(0.5) * omega_odd
    inv_cs2 = lat_t.inv_cs2
    df = SVector{Qt, FT}(
        ntuple(k -> @inbounds(phi_loc[k]) - equilibrium_transverse(lat_t, k, rho_ua, flux_a), Val(Qt)),
    )
    return SVector{Qt, FT}(
        ntuple(Val(Qt)) do k
            @inbounds begin
                ok = lat_t.opp[k]
                df_p = FT(0.5) * (df[k] + df[ok])
                df_m = FT(0.5) * (df[k] - df[ok])
                s_k = if has_f
                    c_dot_fu = zero(FT)
                    for β in 1:D
                        c_dot_fu = @_fma(
                            FT(lat_t.c[β, k]),
                            @_fma(F_a, u[β], u_a * F[β]),
                            c_dot_fu,
                        )
                    end
                    w_k = lat_t.w[k]
                    @_fma(fac_even * w_k, F_a, fac_odd * w_k * inv_cs2 * c_dot_fu)
                else
                    zero(FT)
                end
                phi_loc[k] - omega_even * df_p - omega_odd * df_m + s_k
            end
        end,
    )
end

@inline function collide_transverse(
        tau_phi::FT,
        lat_t::VelocitySet{D, Qt, FT},
        phi_loc::SVector{Qt, FT},
        rho_ua::FT,
        u_a::FT,
        u::SVector{C, FT},
        flux_a::SVector{D, FT},
        F_a::FT,
        F::SVector{C, FT},
        forcing::AbstractForcing,
    ) where {D, Qt, C, FT <: AbstractFloat}
    return collide_transverse(
        BGKCollision{FT}(tau_phi, one(FT) / tau_phi),
        lat_t, phi_loc, rho_ua, u_a, u, flux_a, F_a, F, forcing,
    )
end

# ------------------------------------------------------------------------------
# Dellar vector magnetic distribution g_k collision
# ------------------------------------------------------------------------------
"""
    collide_magnetic(tau_g, lat_m, g_loc, u, B_evol, B_tot) -> SMatrix{Qm, C, FT}

Perform vector BGK relaxation on Dellar's magnetic distribution `g_k` toward `g_k^{eq}`.
"""
@inline function collide_magnetic(
        tau_g::FT,
        lat_m::VelocitySet{D, Qm, FT},
        g_loc::SMatrix{Qm, C, FT},
        u::SVector{C, FT},
        B_evol::SVector{C, FT},
        B_tot::SVector{C, FT},
        U0_ft::SVector{NU, FT} = zero(SVector{D, FT}),
    ) where {D, Qm, C, NU, FT <: AbstractFloat}
    omega_g = one(FT) / tau_g
    g_eq_vecs = ntuple(k -> equilibrium_magnetic(lat_m, k, u, B_evol, B_tot, U0_ft), Val(Qm))
    return SMatrix{Qm, C, FT, Qm * C}(
        ntuple(Val(Qm * C)) do idx
            k = mod1(idx, Qm)
            a = fld1(idx, Qm)
            @inbounds @_fma(-omega_g, g_loc[k, a] - g_eq_vecs[k][a], g_loc[k, a])
        end,
    )
end

# ------------------------------------------------------------------------------
# Compressible HRR Hydro / MHD & Total-Energy Collisions
# ------------------------------------------------------------------------------
@inline _grad_u_trace(g::SMatrix{1, C, FT}) where {C, FT} = @inbounds g[1, 1]
@inline _grad_u_trace(g::SMatrix{2, C, FT}) where {C, FT} = @inbounds g[1, 1] + g[2, 2]
@inline _grad_u_trace(g::SMatrix{3, C, FT}) where {C, FT} = @inbounds g[1, 1] + g[2, 2] + g[3, 3]

"""
    collide_compressible_cell(lat, f_loc, rho, u_tilde, p, B_evol, B0, inv_mu0,
                              F, forcing, grad_u, Phi_corr, tau_eff, mu_eff, zeta_eff,
                              sigma_eff, vmhd, vsplit) -> SVector{Q, FT}

Compressible HRR collision operator for `f_i` supporting variable pressure `p`, Maxwell
stress, cubic-moment/bulk-trace correction `Phi_corr`, and shock-sensor blending `sigma_eff`.
"""
@inline function collide_compressible_cell(
        lat::VelocitySet{D, Q, FT},
        f_loc::SVector{Q, FT},
        rho::FT,
        u_tilde::SVector{C, FT},
        p::FT,
        B_evol::SVector{C, FT},
        B0::SVector{C, FT},
        inv_mu0::FT,
        F::SVector{C, FT},
        forcing::AbstractForcing,
        grad_u::SMatrix{D, C, FT},
        Phi_corr::SMatrix{D, D, FT},
        tau_eff::FT,
        mu_eff::FT,
        zeta_eff::FT,
        sigma_eff::FT,
        ::Val{HasMHD},
        ::Val{SplitB0},
    ) where {D, Q, C, FT <: AbstractFloat, HasMHD, SplitB0}
    cs2 = lat.cs2
    inv_cs4 = lat.inv_cs4
    pi_dev = compute_stress_deviator(
        rho, u_tilde, p, B_evol, B0, inv_mu0, cs2, Val(D), Val(HasMHD), Val(SplitB0),
    )
    f_eq = SVector{Q, FT}(
        ntuple(Val(Q)) do i
            base = equilibrium_hydro(lat, i, rho, u_tilde, pi_dev, Val(false))
            if D > 1
                @inbounds base + lat.w[i] * hermite3_compressible_equilibrium_term(lat, i, rho, u_tilde, p)
            else
                base
            end
        end,
    )

    omega = one(FT) / tau_eff
    one_minus_omega = one(FT) - omega
    has_f = has_forcing(forcing)
    fac_guo = one(FT) - FT(0.5) * omega

    div_u = _grad_u_trace(grad_u)
    tau_ratio = -tau_eff / max(tau_eff - FT(0.5), FT(1.0e-6))

    a1 = SMatrix{D, D, FT, D * D}(
        ntuple(Val(D * D)) do idx
            α = mod1(idx, D)
            β = fld1(idx, D)
            pi_lbm = zero(FT)
            @inbounds for i in 1:Q
                pi_lbm = @_fma(FT(lat.c[α, i] * lat.c[β, i]), f_loc[i] - f_eq[i], pi_lbm)
            end
            @inbounds if has_f
                pi_lbm += FT(0.5) * (u_tilde[α] * F[β] + F[α] * u_tilde[β])
            end
            @inbounds pi_lbm -= FT(0.5) * Phi_corr[α, β]
            @inbounds S_ab = FT(0.5) * (grad_u[α, β] + grad_u[β, α])
            @inbounds tau_v = FT(2) * mu_eff * S_ab +
                (α == β ? (zeta_eff - FT(2) / FT(3) * mu_eff) * div_u : zero(FT))
            pi_fd = tau_ratio * tau_v
            @_fma(sigma_eff, pi_lbm, (one(FT) - sigma_eff) * pi_fd)
        end,
    )

    return SVector{Q, FT}(
        ntuple(Val(Q)) do i
            h2_sum = zero(FT)
            phi_h2_sum = zero(FT)
            @inbounds for α in 1:D, β in 1:D
                cα = FT(lat.c[α, i])
                cβ = FT(lat.c[β, i])
                h2 = @_fma(cα, cβ, α == β ? -cs2 : zero(FT))
                a1_raw = has_f ? (a1[α, β] - FT(0.5) * (u_tilde[α] * F[β] + F[α] * u_tilde[β])) : a1[α, β]
                h2_sum = @_fma(a1_raw, h2, h2_sum)
                phi_h2_sum = @_fma(Phi_corr[α, β], h2, phi_h2_sum)
            end
            h3_sum = D > 1 ? hermite3_hrr_term(lat, i, u_tilde, a1) : zero(FT)
            @inbounds f_neq_hrr = lat.w[i] * @_fma(FT(0.5) * inv_cs4, h2_sum, h3_sum)
            @inbounds psi_half = -lat.w[i] * (FT(0.25) * inv_cs4) * phi_h2_sum
            s_i = has_f ? (fac_guo * guo_raw_term(lat, i, u_tilde, F)) : zero(FT)
            @inbounds @_fma(one_minus_omega, f_neq_hrr, f_eq[i] + psi_half + s_i)
        end,
    )
end

"""
    collide_compressible_transverse(lat_t, phi_loc, rho, u_a, u_tilde, flux_a,
                                    grad_u_a, grad_rho, F_a, F, forcing,
                                    mu_eff, tau_max, sigma_phi) -> SVector{Qt, FT}

Relax transverse auxiliary distribution `ϕ_{a,k}` (`a > D`) with density-dependent
relaxation time `tau_phi`, `∇ρ` diffusive flux compensation, and HRR shock stabilization.
"""
@inline function collide_compressible_transverse(
        lat_t::VelocitySet{D, Qt, FT},
        phi_loc::SVector{Qt, FT},
        rho::FT,
        u_a::FT,
        u_tilde::SVector{C, FT},
        flux_a::SVector{D, FT},
        grad_u_a::SVector{D, FT},
        grad_rho::SVector{D, FT},
        F_a::FT,
        F::SVector{C, FT},
        forcing::AbstractForcing,
        mu_eff::FT,
        tau_max::FT,
        sigma_phi::FT,
    ) where {D, Qt, C, FT <: AbstractFloat}
    inv_cs2 = lat_t.inv_cs2
    nu_eff = mu_eff / rho
    tau_phi = clamp(FT(0.5) + nu_eff * inv_cs2, FT(0.500001), tau_max)
    omega_phi = one(FT) / tau_phi
    one_minus_omega = one(FT) - omega_phi
    has_f = has_forcing(forcing)
    fac = one(FT) - FT(0.5) * omega_phi
    rho_ua = rho * u_a

    phi_eq = SVector{Qt, FT}(
        ntuple(k -> equilibrium_transverse(lat_t, k, rho_ua, flux_a), Val(Qt)),
    )

    if sigma_phi >= FT(0.999999)
        return SVector{Qt, FT}(
            ntuple(Val(Qt)) do k
                @inbounds begin
                    c_dot_xi = zero(FT)
                    for β in 1:D
                        xi_b = nu_eff * u_a * grad_rho[β]
                        c_dot_xi = @_fma(FT(lat_t.c[β, k]), xi_b, c_dot_xi)
                    end
                    xi_k = omega_phi * lat_t.w[k] * inv_cs2 * c_dot_xi
                    s_k = if has_f
                        c_dot_fu = zero(FT)
                        for β in 1:D
                            c_dot_fu = @_fma(
                                FT(lat_t.c[β, k]),
                                @_fma(F_a, u_tilde[β], u_a * F[β]),
                                c_dot_fu,
                            )
                        end
                        fac * lat_t.w[k] * @_fma(inv_cs2, c_dot_fu, F_a)
                    else
                        zero(FT)
                    end
                    @_fma(-omega_phi, phi_loc[k] - phi_eq[k], phi_loc[k] + xi_k + s_k)
                end
            end,
        )
    else
        q_blend = SVector{D, FT}(
            ntuple(Val(D)) do β
                q_lbm = zero(FT)
                @inbounds for k in 1:Qt
                    q_lbm = @_fma(FT(lat_t.c[β, k]), phi_loc[k] - phi_eq[k], q_lbm)
                end
                @inbounds q_fd = -(tau_phi / max(tau_phi - FT(0.5), FT(1.0e-6))) * (mu_eff * grad_u_a[β])
                @_fma(sigma_phi, q_lbm, (one(FT) - sigma_phi) * q_fd)
            end,
        )
        return SVector{Qt, FT}(
            ntuple(Val(Qt)) do k
                @inbounds begin
                    c_dot_q = zero(FT)
                    c_dot_xi = zero(FT)
                    for β in 1:D
                        cβ = FT(lat_t.c[β, k])
                        c_dot_q = @_fma(cβ, q_blend[β], c_dot_q)
                        c_dot_xi = @_fma(cβ, nu_eff * u_a * grad_rho[β], c_dot_xi)
                    end
                    xi_k = sigma_phi * omega_phi * lat_t.w[k] * inv_cs2 * c_dot_xi
                    s_k = if has_f
                        c_dot_fu = zero(FT)
                        for β in 1:D
                            c_dot_fu = @_fma(
                                FT(lat_t.c[β, k]),
                                @_fma(F_a, u_tilde[β], u_a * F[β]),
                                c_dot_fu,
                            )
                        end
                        fac * lat_t.w[k] * @_fma(inv_cs2, c_dot_fu, F_a)
                    else
                        zero(FT)
                    end
                    @_fma(one_minus_omega, lat_t.w[k] * inv_cs2 * c_dot_q, phi_eq[k] + xi_k + s_k)
                end
            end,
        )
    end
end

"""
    collide_energy(lat, h_loc, E_tot_tilde, rho, u_tilde, p, B_evol, [B0,]
                   grad_u, grad_T, grad_B, F, forcing, inv_mu0, gamma, cp,
                   tau_h_eff, mu_eff, zeta_eff, kappa_eff, eta_eff, sigma_h,
                   ::Val{HasMHD}, [::Val{SplitB0}]) -> SVector{Q, FT}

Collide total-energy distribution `h_i` toward conservative Euler-MHD energy equilibrium
`h_i^{eq}` (or Tanaka perturbation energy `E_1` when `SplitB0 == true`) with off-equilibrium
viscous heating, resistive Poynting flux, and body-force work.
"""
@inline function collide_energy(
        lat::VelocitySet{D, Q, FT},
        h_loc::SVector{Q, FT},
        E_tot_tilde::FT,
        rho::FT,
        u_tilde::SVector{C, FT},
        p::FT,
        B_evol::SVector{C, FT},
        B0::SVector{C, FT},
        grad_u::SMatrix{D, C, FT},
        grad_T::SVector{D, FT},
        grad_B::SMatrix{D, C, FT},
        F::SVector{C, FT},
        forcing::AbstractForcing,
        inv_mu0::FT,
        gamma::FT,
        cp::FT,
        tau_h_eff::FT,
        mu_eff::FT,
        zeta_eff::FT,
        kappa_eff::FT,
        eta_eff::FT,
        sigma_h::FT,
        ::Val{HasMHD},
        ::Val{SplitB0},
        hall_di::FT = zero(FT),
    ) where {D, Q, C, FT <: AbstractFloat, HasMHD, SplitB0}
    cs2 = lat.cs2
    inv_cs2 = lat.inv_cs2
    q_E_base, R_E_dev = compute_energy_flux_and_tensor(
        E_tot_tilde, rho, u_tilde, p, B_evol, B0, inv_mu0, cs2, Val(D), Val(HasMHD), Val(SplitB0),
    )
    q_E = if HasMHD && hall_di > zero(FT)
        u_hall = compute_hall_drift(grad_B, rho, hall_di, inv_mu0)
        B_tot = SplitB0 ? (B_evol + B0) : B_evol
        q_E_base + compute_hall_poynting_flux(u_hall, B_evol, B_tot, inv_mu0, Val(D))
    else
        q_E_base
    end
    h_eq = SVector{Q, FT}(
        ntuple(i -> equilibrium_energy(lat, i, E_tot_tilde, q_E, R_E_dev), Val(Q)),
    )

    omega_h = one(FT) / tau_h_eff
    tau_h_m_half = tau_h_eff - FT(0.5)
    div_u = _grad_u_trace(grad_u)

    delta_q_diss = SVector{D, FT}(
        ntuple(Val(D)) do α
            @inbounds begin
                q_work = zero(FT)
                q_spur_sum = zero(FT)
                for β in 1:D
                    tau_ab = mu_eff * (grad_u[α, β] + grad_u[β, α]) +
                        (α == β ? (zeta_eff - FT(2) / FT(3) * mu_eff) * div_u : zero(FT))
                    q_work = @_fma(-u_tilde[β], tau_ab, q_work)
                    spur_coeff = grad_u[α, β] + grad_u[β, α] +
                        (α == β ? (one(FT) - gamma) * div_u : zero(FT))
                    q_spur_sum = @_fma(u_tilde[β], spur_coeff, q_spur_sum)
                end
                for a in (D + 1):C
                    q_work = @_fma(-u_tilde[a], mu_eff * grad_u[α, a], q_work)
                    q_spur_sum = @_fma(u_tilde[a], grad_u[α, a], q_spur_sum)
                end
                q_spur = -p * tau_h_m_half * q_spur_sum
                q_res = zero(FT)
                if HasMHD
                    res_sum = zero(FT)
                    for b in 1:C
                        db_Ba = b <= D ? grad_B[b, α] : zero(FT)
                        res_sum = @_fma(B_evol[b], db_Ba - grad_B[α, b], res_sum)
                    end
                    q_res = eta_eff * inv_mu0 * res_sum
                end
                (q_work + q_res - q_spur)
            end
        end,
    )

    f_work = if has_forcing(forcing)
        s = zero(FT)
        @inbounds for a in 1:C
            s = @_fma(F[a], u_tilde[a], s)
        end
        s
    else
        zero(FT)
    end

    if sigma_h >= FT(0.999999)
        return SVector{Q, FT}(
            ntuple(Val(Q)) do i
                @inbounds begin
                    c_dot_dq = zero(FT)
                    for α in 1:D
                        c_dot_dq = @_fma(FT(lat.c[α, i]), delta_q_diss[α], c_dot_dq)
                    end
                    ups = omega_h * lat.w[i] * inv_cs2 * c_dot_dq + lat.w[i] * f_work
                    @_fma(-omega_h, h_loc[i] - h_eq[i], h_loc[i] + ups)
                end
            end,
        )
    else
        one_minus_omega_h = one(FT) - omega_h
        tau_h_ratio = tau_h_eff / max(tau_h_m_half, FT(1.0e-6))
        q_reg = SVector{D, FT}(
            ntuple(Val(D)) do α
                @inbounds begin
                    q_lbm = zero(FT)
                    for j in 1:Q
                        q_lbm = @_fma(FT(lat.c[α, j]), h_loc[j] - h_eq[j], q_lbm)
                    end
                    q_spur_sum = zero(FT)
                    for β in 1:D
                        spur_coeff = grad_u[α, β] + grad_u[β, α] +
                            (α == β ? (one(FT) - gamma) * div_u : zero(FT))
                        q_spur_sum = @_fma(u_tilde[β], spur_coeff, q_spur_sum)
                    end
                    for a in (D + 1):C
                        q_spur_sum = @_fma(u_tilde[a], grad_u[α, a], q_spur_sum)
                    end
                    q_spur = -p * tau_h_m_half * q_spur_sum
                    q_fd = -tau_h_ratio * kappa_eff * grad_T[α] + tau_h_ratio * q_spur + delta_q_diss[α]
                    @_fma(sigma_h, q_lbm, (one(FT) - sigma_h) * q_fd)
                end
            end,
        )
        return SVector{Q, FT}(
            ntuple(Val(Q)) do i
                @inbounds begin
                    c_dot_q = zero(FT)
                    c_dot_dq = zero(FT)
                    for α in 1:D
                        cα = FT(lat.c[α, i])
                        c_dot_q = @_fma(cα, q_reg[α], c_dot_q)
                        c_dot_dq = @_fma(cα, delta_q_diss[α], c_dot_dq)
                    end
                    ups = omega_h * lat.w[i] * inv_cs2 * c_dot_dq + lat.w[i] * f_work
                    @_fma(one_minus_omega_h, lat.w[i] * inv_cs2 * c_dot_q, h_eq[i] + ups)
                end
            end,
        )
    end
end

@inline function collide_energy(
        lat::VelocitySet{D, Q, FT},
        h_loc::SVector{Q, FT},
        E_tot_tilde::FT,
        rho::FT,
        u_tilde::SVector{C, FT},
        p::FT,
        B_tot::SVector{C, FT},
        grad_u::SMatrix{D, C, FT},
        grad_T::SVector{D, FT},
        grad_B::SMatrix{D, C, FT},
        F::SVector{C, FT},
        forcing::AbstractForcing,
        inv_mu0::FT,
        gamma::FT,
        cp::FT,
        tau_h_eff::FT,
        mu_eff::FT,
        zeta_eff::FT,
        kappa_eff::FT,
        eta_eff::FT,
        sigma_h::FT,
        vmhd::Val{HasMHD},
    ) where {D, Q, C, FT <: AbstractFloat, HasMHD}
    return collide_energy(
        lat, h_loc, E_tot_tilde, rho, u_tilde, p, B_tot, zero(SVector{C, FT}),
        grad_u, grad_T, grad_B, F, forcing, inv_mu0, gamma, cp,
        tau_h_eff, mu_eff, zeta_eff, kappa_eff, eta_eff, sigma_h,
        vmhd, Val(false),
    )
end

end # module Collisions
