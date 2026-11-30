module Collisions

using StaticArrays: SMatrix, SVector
using ..Lattices: VelocitySet, hermite2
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
using ..TimerUtils: @_fma, _fast_sqrt

export AbstractCollisionModel,
    BGKCollision,
    TRTCollision,
    MRTCollision,
    HRRCollision,
    CumulantCollision,
    EntropicCollision,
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
    CumulantCollision(; tau=0.8, tau_bulk=tau, omega_high=1.0, FT=Float64)

Central-moment cumulant LBM collision operator (Geier et al. 2015) on tensor-product
lattices `D2Q9` and `D3Q27`. Relaxes deviatoric 2nd-order shear cumulants at `1 / tau`,
isotropic trace at `1 / tau_bulk`, and 3rd–6th order nonlinear cumulants at `omega_high`.
"""
struct CumulantCollision{FT <: AbstractFloat} <: AbstractCollisionModel{FT}
    tau::FT
    tau_bulk::FT
    omega_high::FT
end

function CumulantCollision(
        tau::Real; tau_bulk::Real = tau, omega_high::Real = 1.0, FT::Type{<:AbstractFloat} = Float64
    )
    tau > 0.5 || throw(ArgumentError("tau must be > 0.5, got $tau"))
    tau_bulk > 0.5 || throw(ArgumentError("tau_bulk must be > 0.5, got $tau_bulk"))
    0.0 < omega_high <= 2.0 || throw(ArgumentError("omega_high must lie in (0, 2], got $omega_high"))
    return CumulantCollision{FT}(FT(tau), FT(tau_bulk), FT(omega_high))
end
CumulantCollision(; tau::Real = 0.8, tau_bulk::Real = tau, omega_high::Real = 1.0, FT::Type{<:AbstractFloat} = Float64) =
    CumulantCollision(tau; tau_bulk = tau_bulk, omega_high = omega_high, FT = FT)

"""
    EntropicCollision(; tau=0.8, mode=:kbc, alpha_min=0.5, alpha_max=4.0, FT=Float64)

Entropic LBM collision operator supporting closed-form KBC (`mode = :kbc`, GPU-friendly)
and exact discrete Boltzmann H-theorem Newton–Raphson stabilization (`mode = :elbm`), both
recovering physical shear viscosity `ν = c_s² (τ - 1/2)`.
"""
struct EntropicCollision{FT <: AbstractFloat} <: AbstractCollisionModel{FT}
    tau::FT
    beta::FT
    is_kbc::Bool
    alpha_min::FT
    alpha_max::FT
end

Base.propertynames(::EntropicCollision) = (:tau, :beta, :mode, :alpha_min, :alpha_max)

@inline function Base.getproperty(c::EntropicCollision, s::Symbol)
    if s === :mode
        return getfield(c, :is_kbc) ? :kbc : :elbm
    end
    return getfield(c, s)
end

function EntropicCollision(
        tau::Real;
        mode::Symbol = :kbc,
        alpha_min::Real = 0.5,
        alpha_max::Real = 4.0,
        FT::Type{<:AbstractFloat} = Float64,
    )
    tau > 0.5 || throw(ArgumentError("tau must be > 0.5, got $tau"))
    mode in (:kbc, :elbm) || throw(ArgumentError("EntropicCollision mode must be :kbc or :elbm, got :$mode"))
    0.0 < alpha_min < alpha_max || throw(ArgumentError("Expected 0 < alpha_min < alpha_max, got ($alpha_min, $alpha_max)"))
    t = FT(tau)
    return EntropicCollision{FT}(t, FT(0.5) / t, mode === :kbc, FT(alpha_min), FT(alpha_max))
end
EntropicCollision(;
    tau::Real = 0.8,
    mode::Symbol = :kbc,
    alpha_min::Real = 0.5,
    alpha_max::Real = 4.0,
    FT::Type{<:AbstractFloat} = Float64,
) = EntropicCollision(tau; mode = mode, alpha_min = alpha_min, alpha_max = alpha_max, FT = FT)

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
        ntuple(
            (
                @inline function (r)

                    return if r <= 1 + D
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

                end
            ), Val(Q)
        ),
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
    return _fast_sqrt(s)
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
        ntuple(
            (
                @inline function (i)

                    return equilibrium_hydro(lat, i, rho, u_eq, pi_dev, Val(false))

                end
            ), Val(Q)
        ),
    )

    tau_eff = _effective_tau(les, coll.tau, rho, lat, f_loc, f_eq)
    omega = les isa NoTurbulenceModel ? coll.omega : (one(FT) / tau_eff)

    if !has_forcing(forcing)
        return SVector{Q, FT}(
            ntuple(
                (
                    @inline function (i)

                        return @inbounds @_fma(-omega, f_loc[i] - f_eq[i], f_loc[i])

                    end
                ), Val(Q)
            ),
        )
    elseif scheme isa GuoForcing
        fac = one(FT) - FT(0.5) * omega
        return SVector{Q, FT}(
            ntuple(
                (
                    @inline function (i)

                        return @inbounds begin
                            s_i = fac * guo_raw_term(lat, i, u, F)
                            @_fma(-omega, f_loc[i] - f_eq[i], f_loc[i] + s_i)
                        end

                    end
                ), Val(Q)
            ),
        )
    else
        u_shift = u + (FT(0.5) / rho) * F
        pi_shift = compute_stress_deviator(
            rho, u_shift, p, B, B0, inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0)
        )
        return SVector{Q, FT}(
            ntuple(
                (
                    @inline function (i)

                        return @inbounds begin
                            f_eq_shift = equilibrium_hydro(lat, i, rho, u_shift, pi_shift, Val(false))
                            s_i = f_eq_shift - f_eq[i]
                            @_fma(-omega, f_loc[i] - f_eq[i], f_loc[i] + s_i)
                        end

                    end
                ), Val(Q)
            ),
        )
    end
end

# ------------------------------------------------------------------------------
# TRT collision
# ------------------------------------------------------------------------------
@inline _opp_idx(::VelocitySet{1, 3, FT, :D1Q3}, i::Int) where {FT} = @inbounds (1, 3, 2)[i]
@inline _opp_idx(::VelocitySet{2, 5, FT, :D2Q5}, i::Int) where {FT} = @inbounds (1, 4, 5, 2, 3)[i]
@inline _opp_idx(::VelocitySet{2, 9, FT, :D2Q9}, i::Int) where {FT} = @inbounds (1, 4, 5, 2, 3, 8, 9, 6, 7)[i]
@inline _opp_idx(::VelocitySet{3, 7, FT, :D3Q7}, i::Int) where {FT} = @inbounds (1, 3, 2, 5, 4, 7, 6)[i]
@inline _opp_idx(::VelocitySet{3, 15, FT, :D3Q15}, i::Int) where {FT} =
    @inbounds (1, 3, 2, 5, 4, 7, 6, 15, 14, 13, 12, 11, 10, 9, 8)[i]
@inline _opp_idx(::VelocitySet{3, 19, FT, :D3Q19}, i::Int) where {FT} =
    @inbounds (1, 3, 2, 5, 4, 7, 6, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16)[i]
@inline _opp_idx(::VelocitySet{3, 27, FT, :D3Q27}, i::Int) where {FT} =
    @inbounds (1, 3, 2, 5, 4, 7, 6, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 27, 26, 25, 24, 23, 22, 21, 20)[i]
@inline _opp_idx(lat::VelocitySet, i::Int) = @inbounds Int(lat.opp[i])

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
        ntuple(
            (
                @inline function (i)

                    return equilibrium_hydro(lat, i, rho, u_eq, pi_dev, Val(false))

                end
            ), Val(Q)
        ),
    )

    omega_p, omega_m = if les isa NoTurbulenceModel
        (coll.omega_plus, coll.omega_minus)
    else
        tau_eff = _effective_tau(les, coll.tau, rho, lat, f_loc, f_eq)
        (one(FT) / tau_eff, one(FT) / (coll.magic / (tau_eff - FT(0.5)) + FT(0.5)))
    end

    if !has_forcing(forcing)
        return SVector{Q, FT}(
            ntuple(
                (
                    @inline function (i)

                        return @inbounds begin
                            oi = _opp_idx(lat, i)
                            df_p = FT(0.5) * ((f_loc[i] - f_eq[i]) + (f_loc[oi] - f_eq[oi]))
                            df_m = FT(0.5) * ((f_loc[i] - f_eq[i]) - (f_loc[oi] - f_eq[oi]))
                            f_loc[i] - omega_p * df_p - omega_m * df_m
                        end

                    end
                ), Val(Q)
            ),
        )
    elseif scheme isa GuoForcing
        fac_p = one(FT) - FT(0.5) * omega_p
        fac_m = one(FT) - FT(0.5) * omega_m
        g_raw = SVector{Q, FT}(ntuple(@inline(i -> guo_raw_term(lat, i, u, F)), Val(Q)))
        return SVector{Q, FT}(
            ntuple(
                (
                    @inline function (i)

                        return @inbounds begin
                            oi = _opp_idx(lat, i)
                            df_p = FT(0.5) * ((f_loc[i] - f_eq[i]) + (f_loc[oi] - f_eq[oi]))
                            df_m = FT(0.5) * ((f_loc[i] - f_eq[i]) - (f_loc[oi] - f_eq[oi]))
                            s_p = FT(0.5) * (g_raw[i] + g_raw[oi])
                            s_m = FT(0.5) * (g_raw[i] - g_raw[oi])
                            f_loc[i] - omega_p * df_p - omega_m * df_m + fac_p * s_p + fac_m * s_m
                        end

                    end
                ), Val(Q)
            ),
        )
    else
        u_shift = u + (FT(0.5) / rho) * F
        pi_shift = compute_stress_deviator(
            rho, u_shift, p, B, B0, inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0)
        )
        return SVector{Q, FT}(
            ntuple(
                (
                    @inline function (i)

                        return @inbounds begin
                            oi = _opp_idx(lat, i)
                            df_p = FT(0.5) * ((f_loc[i] - f_eq[i]) + (f_loc[oi] - f_eq[oi]))
                            df_m = FT(0.5) * ((f_loc[i] - f_eq[i]) - (f_loc[oi] - f_eq[oi]))
                            f_eq_shift = equilibrium_hydro(lat, i, rho, u_shift, pi_shift, Val(false))
                            f_loc[i] - omega_p * df_p - omega_m * df_m + (f_eq_shift - f_eq[i])
                        end

                    end
                ), Val(Q)
            ),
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
        ntuple(
            (
                @inline function (r)

                    acc = zero(FT)
                    @inbounds for j in 1:Q
                        acc = @_fma(M[r, j], df[j], acc)
                    end
                    return @inbounds -rates[r] * acc

                end
            ), Val(Q)
        ),
    )
    return SVector{Q, FT}(
        ntuple(
            (
                @inline function (i)

                    delta = zero(FT)
                    @inbounds for r in 1:Q
                        delta = @_fma(M_inv[i, r], m_star[r], delta)
                    end
                    return delta

                end
            ), Val(Q)
        ),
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
        ntuple(
            (
                @inline function (r)

                    acc_df = zero(FT)
                    acc_f = zero(FT)
                    @inbounds for j in 1:Q
                        m_rj = M[r, j]
                        acc_df = @_fma(m_rj, df[j], acc_df)
                        acc_f = @_fma(m_rj, g_raw[j], acc_f)
                    end
                    @inbounds s_r = rates[r]
                    return @_fma(-s_r, acc_df, (one(FT) - FT(0.5) * s_r) * acc_f)

                end
            ), Val(Q)
        ),
    )
    return SVector{Q, FT}(
        ntuple(
            (
                @inline function (i)

                    delta = zero(FT)
                    @inbounds for r in 1:Q
                        delta = @_fma(M_inv[i, r], m_star[r], delta)
                    end
                    return delta

                end
            ), Val(Q)
        ),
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
        ntuple(
            (
                @inline function (i)

                    return equilibrium_hydro(lat, i, rho, u_eq, pi_dev, Val(false))

                end
            ), Val(Q)
        ),
    )
    df = f_loc - f_eq
    tau_eff = _effective_tau(les, coll.tau, rho, lat, f_loc, f_eq)
    rates = mrt_rates(coll, lat, one(FT) / tau_eff)

    if !has_forcing(forcing)
        delta_plain = _mrt_transform_relax(lat.M, lat.M_inv, rates, df)
        return f_loc + delta_plain
    elseif scheme isa GuoForcing
        g_raw = SVector{Q, FT}(ntuple(@inline(i -> guo_raw_term(lat, i, u, F)), Val(Q)))
        delta_guo = _mrt_transform_guo(lat.M, lat.M_inv, rates, df, g_raw)
        return f_loc + delta_guo
    else
        u_shift = u + (FT(0.5) / rho) * F
        pi_shift = compute_stress_deviator(
            rho, u_shift, p, B, B0, inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0)
        )
        delta_edm = _mrt_transform_relax(lat.M, lat.M_inv, rates, df)
        return SVector{Q, FT}(
            ntuple(
                (
                    @inline function (i)

                        f_eq_shift = equilibrium_hydro(lat, i, rho, u_shift, pi_shift, Val(false))
                        return @inbounds f_loc[i] + delta_edm[i] + (f_eq_shift - f_eq[i])

                    end
                ), Val(Q)
            ),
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
        ntuple(
            (
                @inline function (i)

                    return equilibrium_hydro(lat, i, rho, u, pi_dev, Val(D > 1))

                end
            ), Val(Q)
        ),
    )

    tau_eff = _effective_tau(les, coll.tau, rho, lat, f_loc, f_eq)
    omega = one(FT) / tau_eff
    σ = coll.sigma
    has_f = has_forcing(forcing)

    # Blend LBM non-equilibrium second moment with -2 ρ τ_eff cs^2 S_{αβ}^{FD}
    a1 = SMatrix{D, D, FT}(
        ntuple(
            (
                @inline function (idx)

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
                    return @_fma(σ, pi_lbm, (one(FT) - σ) * pi_fd)

                end
            ), Val(D * D)
        ),
    )

    one_minus_omega = one(FT) - omega
    fac_guo = one(FT) - FT(0.5) * omega

    return SVector{Q, FT}(
        ntuple(
            (
                @inline function (i)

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
                    return @inbounds @_fma(one_minus_omega, f_neq_hrr, f_eq[i] + s_i)

                end
            ), Val(Q)
        ),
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
        ntuple(
            (
                @inline function (k)

                    return @inbounds begin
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

                end
            ), Val(Qt)
        ),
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
        ntuple(@inline(k -> @inbounds(phi_loc[k]) - equilibrium_transverse(lat_t, k, rho_ua, flux_a)), Val(Qt)),
    )
    return SVector{Qt, FT}(
        ntuple(
            (
                @inline function (k)

                    return @inbounds begin
                        ok = _opp_idx(lat_t, k)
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

                end
            ), Val(Qt)
        ),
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
    g_eq_vecs = ntuple(@inline(k -> equilibrium_magnetic(lat_m, k, u, B_evol, B_tot, U0_ft)), Val(Qm))
    return SMatrix{Qm, C, FT, Qm * C}(
        ntuple(
            (
                @inline function (idx)

                    k = mod1(idx, Qm)
                    a = fld1(idx, Qm)
                    return @inbounds @_fma(-omega_g, g_loc[k, a] - g_eq_vecs[k][a], g_loc[k, a])

                end
            ), Val(Qm * C)
        ),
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
        ntuple(
            (
                @inline function (i)

                    base = equilibrium_hydro(lat, i, rho, u_tilde, pi_dev, Val(false))
                    return if D > 1
                        @inbounds base + lat.w[i] * hermite3_compressible_equilibrium_term(lat, i, rho, u_tilde, p)
                    else
                        base
                    end

                end
            ), Val(Q)
        ),
    )

    omega = one(FT) / tau_eff
    one_minus_omega = one(FT) - omega
    has_f = has_forcing(forcing)
    fac_guo = one(FT) - FT(0.5) * omega

    div_u = _grad_u_trace(grad_u)
    tau_ratio = -tau_eff / max(tau_eff - FT(0.5), FT(1.0e-6))

    a1 = SMatrix{D, D, FT, D * D}(
        ntuple(
            (
                @inline function (idx)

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
                    return @_fma(sigma_eff, pi_lbm, (one(FT) - sigma_eff) * pi_fd)

                end
            ), Val(D * D)
        ),
    )

    return SVector{Q, FT}(
        ntuple(
            (
                @inline function (i)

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
                    return @inbounds @_fma(one_minus_omega, f_neq_hrr, f_eq[i] + psi_half + s_i)

                end
            ), Val(Q)
        ),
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
        ntuple(@inline(k -> equilibrium_transverse(lat_t, k, rho_ua, flux_a)), Val(Qt)),
    )

    if sigma_phi >= FT(0.999999)
        return SVector{Qt, FT}(
            ntuple(
                (
                    @inline function (k)

                        return @inbounds begin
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

                    end
                ), Val(Qt)
            ),
        )
    else
        q_blend = SVector{D, FT}(
            ntuple(
                (
                    @inline function (β)

                        q_lbm = zero(FT)
                        @inbounds for k in 1:Qt
                            q_lbm = @_fma(FT(lat_t.c[β, k]), phi_loc[k] - phi_eq[k], q_lbm)
                        end
                        @inbounds q_fd = -(tau_phi / max(tau_phi - FT(0.5), FT(1.0e-6))) * (mu_eff * grad_u_a[β])
                        return @_fma(sigma_phi, q_lbm, (one(FT) - sigma_phi) * q_fd)

                    end
                ), Val(D)
            ),
        )
        return SVector{Qt, FT}(
            ntuple(
                (
                    @inline function (k)

                        return @inbounds begin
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

                    end
                ), Val(Qt)
            ),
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
        ntuple(@inline(i -> equilibrium_energy(lat, i, E_tot_tilde, q_E, R_E_dev)), Val(Q)),
    )

    omega_h = one(FT) / tau_h_eff
    tau_h_m_half = tau_h_eff - FT(0.5)
    div_u = _grad_u_trace(grad_u)

    delta_q_diss = SVector{D, FT}(
        ntuple(
            (
                @inline function (α)

                    return @inbounds begin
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

                end
            ), Val(D)
        ),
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
            ntuple(
                (
                    @inline function (i)

                        return @inbounds begin
                            c_dot_dq = zero(FT)
                            for α in 1:D
                                c_dot_dq = @_fma(FT(lat.c[α, i]), delta_q_diss[α], c_dot_dq)
                            end
                            ups = omega_h * lat.w[i] * inv_cs2 * c_dot_dq + lat.w[i] * f_work
                            @_fma(-omega_h, h_loc[i] - h_eq[i], h_loc[i] + ups)
                        end

                    end
                ), Val(Q)
            ),
        )
    else
        one_minus_omega_h = one(FT) - omega_h
        tau_h_ratio = tau_h_eff / max(tau_h_m_half, FT(1.0e-6))
        q_reg = SVector{D, FT}(
            ntuple(
                (
                    @inline function (α)

                        return @inbounds begin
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

                    end
                ), Val(D)
            ),
        )
        return SVector{Q, FT}(
            ntuple(
                (
                    @inline function (i)

                        return @inbounds begin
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

                    end
                ), Val(Q)
            ),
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

# ------------------------------------------------------------------------------
# Cumulant collision (Geier et al. 2015, D2Q9 & D3Q27)
# ------------------------------------------------------------------------------

@inline function _cm_fwd_1d(am::FT, a0::FT, ap::FT, v::FT) where {FT}
    m0 = am + a0 + ap
    diff = ap - am
    m1 = diff - v * m0
    m2 = (ap + am) - FT(2) * v * diff + v * v * m0
    return (m0, m1, m2)
end

@inline function _cm_bwd_1d(m0::FT, m1::FT, m2::FT, v::FT) where {FT}
    r0 = m0
    r1 = m1 + v * m0
    r2 = m2 + FT(2) * v * m1 + v * v * m0
    a0 = r0 - r2
    ap = FT(0.5) * (r2 + r1)
    am = FT(0.5) * (r2 - r1)
    return (am, a0, ap)
end

@inline function _cumulant_d2q9_relax(
        f_loc::SVector{9, FT},
        vx::FT,
        vy::FT,
        rho::FT,
        pi_xx::FT,
        pi_yy::FT,
        pi_xy::FT,
        cs2::FT,
        omega_s::FT,
        omega_b::FT,
        omega_h::FT,
    ) where {FT}
    # Forward y along x = (-1, 0, +1); D2Q9 indices:
    # x=-1: (8, 4, 7), x=0: (5, 1, 3), x=+1: (9, 2, 6)
    @inbounds begin
        xm_0, xm_1, xm_2 = _cm_fwd_1d(f_loc[8], f_loc[4], f_loc[7], vy)
        x0_0, x0_1, x0_2 = _cm_fwd_1d(f_loc[5], f_loc[1], f_loc[3], vy)
        xp_0, xp_1, xp_2 = _cm_fwd_1d(f_loc[9], f_loc[2], f_loc[6], vy)
    end
    k00, k10, k20 = _cm_fwd_1d(xm_0, x0_0, xp_0, vx)
    k01, k11, k21 = _cm_fwd_1d(xm_1, x0_1, xp_1, vx)
    k02, k12, k22 = _cm_fwd_1d(xm_2, x0_2, xp_2, vx)

    inv_rho = one(FT) / max(rho, eps(FT))
    c20 = k20
    c02 = k02
    c11 = k11
    c21 = k21
    c12 = k12
    c22 = k22 - (k20 * k02 + FT(2) * k11 * k11) * inv_rho

    # Relax 2nd-order cumulants: trace toward rho * cs2 * 2 + (pi_xx + pi_yy)
    tr_eq = FT(2) * rho * cs2 + (pi_xx + pi_yy)
    df_eq = pi_xx - pi_yy
    tr = c20 + c02
    df = c20 - c02
    tr_s = tr - omega_b * (tr - tr_eq)
    df_s = df - omega_s * (df - df_eq)

    c20_s = FT(0.5) * (tr_s + df_s)
    c02_s = FT(0.5) * (tr_s - df_s)
    c11_s = c11 - omega_s * (c11 - pi_xy)
    c21_s = (one(FT) - omega_h) * c21
    c12_s = (one(FT) - omega_h) * c12
    c22_s = (one(FT) - omega_h) * c22

    # Reconstruct post-collision central moments
    k20_s, k02_s, k11_s = c20_s, c02_s, c11_s
    k21_s, k12_s = c21_s, c12_s
    k22_s = c22_s + (k20_s * k02_s + FT(2) * k11_s * k11_s) * inv_rho

    # Inverse x, then inverse y (keep k00 = rho, k10 = k01 = 0)
    xm_0s, x0_0s, xp_0s = _cm_bwd_1d(k00, zero(FT), k20_s, vx)
    xm_1s, x0_1s, xp_1s = _cm_bwd_1d(zero(FT), k11_s, k21_s, vx)
    xm_2s, x0_2s, xp_2s = _cm_bwd_1d(k02_s, k12_s, k22_s, vx)

    f8, f4, f7 = _cm_bwd_1d(xm_0s, xm_1s, xm_2s, vy)
    f5, f1, f3 = _cm_bwd_1d(x0_0s, x0_1s, x0_2s, vy)
    f9, f2, f6 = _cm_bwd_1d(xp_0s, xp_1s, xp_2s, vy)
    return SVector{9, FT}(f1, f2, f3, f4, f5, f6, f7, f8, f9)
end

# Compile-time constant D3Q27 (ix+2, iy+2, iz+2) -> q index lookup matching Lattices.D3Q27
const _D3Q27_LUT = let
    cols = NTuple{3, Int}[(0, 0, 0)]
    for s in (1, -1)
        push!(cols, (s, 0, 0))
    end
    for s in (1, -1)
        push!(cols, (0, s, 0))
    end
    for s in (1, -1)
        push!(cols, (0, 0, s))
    end
    for sx in (1, -1), sy in (1, -1)
        push!(cols, (sx, sy, 0))
    end
    for sx in (1, -1), sz in (1, -1)
        push!(cols, (sx, 0, sz))
    end
    for sy in (1, -1), sz in (1, -1)
        push!(cols, (0, sy, sz))
    end
    for sx in (1, -1), sy in (1, -1), sz in (1, -1)
        push!(cols, (sx, sy, sz))
    end
    ntuple(3) do ax
        ntuple(3) do ay
            ntuple(3) do az
                findfirst(==((ax - 2, ay - 2, az - 2)), cols)::Int
            end
        end
    end
end

@inline function _cumulant_d3q27_relax(
        f_loc::SVector{27, FT},
        vx::FT, vy::FT, vz::FT,
        rho::FT,
        pi_dev::SMatrix{3, 3, FT},
        cs2::FT,
        omega_s::FT,
        omega_b::FT,
        omega_h::FT,
    ) where {FT}
    # Pass 1: forward z along all (ix, iy) ∈ (1:3, 1:3)
    @inline fz(ix, iy) = @inbounds _cm_fwd_1d(
        f_loc[_D3Q27_LUT[ix][iy][1]],
        f_loc[_D3Q27_LUT[ix][iy][2]],
        f_loc[_D3Q27_LUT[ix][iy][3]],
        vz,
    )
    z_mm = fz(1, 1); z_m0 = fz(1, 2); z_mp = fz(1, 3)
    z_0m = fz(2, 1); z_00 = fz(2, 2); z_0p = fz(2, 3)
    z_pm = fz(3, 1); z_p0 = fz(3, 2); z_pp = fz(3, 3)

    # Pass 2: forward y for each (ix, cz)
    yz_m0 = _cm_fwd_1d(z_mm[1], z_m0[1], z_mp[1], vy)
    yz_00 = _cm_fwd_1d(z_0m[1], z_00[1], z_0p[1], vy)
    yz_p0 = _cm_fwd_1d(z_pm[1], z_p0[1], z_pp[1], vy)

    yz_m1 = _cm_fwd_1d(z_mm[2], z_m0[2], z_mp[2], vy)
    yz_01 = _cm_fwd_1d(z_0m[2], z_00[2], z_0p[2], vy)
    yz_p1 = _cm_fwd_1d(z_pm[2], z_p0[2], z_pp[2], vy)

    yz_m2 = _cm_fwd_1d(z_mm[3], z_m0[3], z_mp[3], vy)
    yz_02 = _cm_fwd_1d(z_0m[3], z_00[3], z_0p[3], vy)
    yz_p2 = _cm_fwd_1d(z_pm[3], z_p0[3], z_pp[3], vy)

    # Pass 3: forward x for each (cy, cz) -> κ[cx, cy, cz]
    k000, k100, k200 = _cm_fwd_1d(yz_m0[1], yz_00[1], yz_p0[1], vx)
    k010, k110, k210 = _cm_fwd_1d(yz_m0[2], yz_00[2], yz_p0[2], vx)
    k020, k120, k220 = _cm_fwd_1d(yz_m0[3], yz_00[3], yz_p0[3], vx)

    k001, k101, k201 = _cm_fwd_1d(yz_m1[1], yz_01[1], yz_p1[1], vx)
    k011, k111, k211 = _cm_fwd_1d(yz_m1[2], yz_01[2], yz_p1[2], vx)
    k021, k121, k221 = _cm_fwd_1d(yz_m1[3], yz_01[3], yz_p1[3], vx)

    k002, k102, k202 = _cm_fwd_1d(yz_m2[1], yz_02[1], yz_p2[1], vx)
    k012, k112, k212 = _cm_fwd_1d(yz_m2[2], yz_02[2], yz_p2[2], vx)
    k022, k122, k222 = _cm_fwd_1d(yz_m2[3], yz_02[3], yz_p2[3], vx)

    # Central moments -> cumulants (scaled by ρ so k_1 == 0)
    inv_rho = one(FT) / max(rho, eps(FT))
    inv_rho2 = inv_rho * inv_rho

    c200, c020, c002 = k200, k020, k002
    c110, c101, c011 = k110, k101, k011
    c210, c120, c201, c102, c021, c012, c111 = k210, k120, k201, k102, k021, k012, k111

    c220 = k220 - (k200 * k020 + FT(2) * k110 * k110) * inv_rho
    c202 = k202 - (k200 * k002 + FT(2) * k101 * k101) * inv_rho
    c022 = k022 - (k020 * k002 + FT(2) * k011 * k011) * inv_rho
    c211 = k211 - (k200 * k011 + FT(2) * k110 * k101) * inv_rho
    c121 = k121 - (k020 * k101 + FT(2) * k110 * k011) * inv_rho
    c112 = k112 - (k002 * k110 + FT(2) * k101 * k011) * inv_rho

    c221 = k221 - (k200 * k021 + k020 * k201 + FT(4) * k110 * k111 + FT(2) * k101 * k120 + FT(2) * k011 * k210) * inv_rho
    c212 = k212 - (k200 * k012 + k002 * k210 + FT(4) * k101 * k111 + FT(2) * k110 * k102 + FT(2) * k011 * k201) * inv_rho
    c122 = k122 - (k020 * k102 + k002 * k120 + FT(4) * k011 * k111 + FT(2) * k110 * k012 + FT(2) * k101 * k021) * inv_rho

    c222 = k222 - (
        c200 * c022 + c020 * c202 + c002 * c220 +
            FT(4) * (c110 * c112 + c101 * c121 + c011 * c211) +
            FT(2) * (c210 * c012 + c201 * c021 + c120 * c102) +
            FT(4) * c111 * c111
    ) * inv_rho - (
        c200 * c020 * c002 +
            FT(2) * (c200 * c011 * c011 + c020 * c101 * c101 + c002 * c110 * c110) +
            FT(8) * c110 * c101 * c011
    ) * inv_rho2

    # Relax 2nd-order cumulants (trace with omega_b, deviatoric & off-diagonal with omega_s)
    @inbounds begin
        ceq_200 = rho * cs2 + pi_dev[1, 1]
        ceq_020 = rho * cs2 + pi_dev[2, 2]
        ceq_002 = rho * cs2 + pi_dev[3, 3]
        ceq_110 = pi_dev[1, 2]
        ceq_101 = pi_dev[1, 3]
        ceq_011 = pi_dev[2, 3]
    end
    tr = c200 + c020 + c002
    tr_eq = ceq_200 + ceq_020 + ceq_002
    dxy = c200 - c020
    dxz = c200 - c002
    dxy_eq = ceq_200 - ceq_020
    dxz_eq = ceq_200 - ceq_002

    tr_s = tr - omega_b * (tr - tr_eq)
    dxy_s = dxy - omega_s * (dxy - dxy_eq)
    dxz_s = dxz - omega_s * (dxz - dxz_eq)
    c200_s = (tr_s + dxy_s + dxz_s) * FT(1 / 3)
    c020_s = c200_s - dxy_s
    c002_s = c200_s - dxz_s
    c110_s = c110 - omega_s * (c110 - ceq_110)
    c101_s = c101 - omega_s * (c101 - ceq_101)
    c011_s = c011 - omega_s * (c011 - ceq_011)

    keep_h = one(FT) - omega_h
    c210_s, c120_s, c201_s, c102_s, c021_s, c012_s, c111_s =
        keep_h * c210, keep_h * c120, keep_h * c201, keep_h * c102, keep_h * c021, keep_h * c012, keep_h * c111
    c220_s, c202_s, c022_s = keep_h * c220, keep_h * c202, keep_h * c022
    c211_s, c121_s, c112_s = keep_h * c211, keep_h * c121, keep_h * c112
    c221_s, c212_s, c122_s = keep_h * c221, keep_h * c212, keep_h * c122
    c222_s = keep_h * c222

    # Reconstruct central moments from post-collision cumulants
    k200_s, k020_s, k002_s = c200_s, c020_s, c002_s
    k110_s, k101_s, k011_s = c110_s, c101_s, c011_s
    k210_s, k120_s, k201_s, k102_s, k021_s, k012_s, k111_s =
        c210_s, c120_s, c201_s, c102_s, c021_s, c012_s, c111_s

    k220_s = c220_s + (k200_s * k020_s + FT(2) * k110_s * k110_s) * inv_rho
    k202_s = c202_s + (k200_s * k002_s + FT(2) * k101_s * k101_s) * inv_rho
    k022_s = c022_s + (k020_s * k002_s + FT(2) * k011_s * k011_s) * inv_rho
    k211_s = c211_s + (k200_s * k011_s + FT(2) * k110_s * k101_s) * inv_rho
    k121_s = c121_s + (k020_s * k101_s + FT(2) * k110_s * k011_s) * inv_rho
    k112_s = c112_s + (k002_s * k110_s + FT(2) * k101_s * k011_s) * inv_rho

    k221_s = c221_s + (k200_s * k021_s + k020_s * k201_s + FT(4) * k110_s * k111_s + FT(2) * k101_s * k120_s + FT(2) * k011_s * k210_s) * inv_rho
    k212_s = c212_s + (k200_s * k012_s + k002_s * k210_s + FT(4) * k101_s * k111_s + FT(2) * k110_s * k102_s + FT(2) * k011_s * k201_s) * inv_rho
    k122_s = c122_s + (k020_s * k102_s + k002_s * k120_s + FT(4) * k011_s * k111_s + FT(2) * k110_s * k012_s + FT(2) * k101_s * k021_s) * inv_rho

    k222_s = c222_s + (
        c200_s * c022_s + c020_s * c202_s + c002_s * c220_s +
            FT(4) * (c110_s * c112_s + c101_s * c121_s + c011_s * c211_s) +
            FT(2) * (c210_s * c012_s + c201_s * c021_s + c120_s * c102_s) +
            FT(4) * c111_s * c111_s
    ) * inv_rho + (
        c200_s * c020_s * c002_s +
            FT(2) * (c200_s * c011_s * c011_s + c020_s * c101_s * c101_s + c002_s * c110_s * c110_s) +
            FT(8) * c110_s * c101_s * c011_s
    ) * inv_rho2

    # Inverse Pass 1: x
    yz_m0s = _cm_bwd_1d(k000, zero(FT), k200_s, vx)
    yz_00s = _cm_bwd_1d(zero(FT), k110_s, k210_s, vx)
    yz_p0s = _cm_bwd_1d(k020_s, k120_s, k220_s, vx)

    yz_m1s = _cm_bwd_1d(zero(FT), k101_s, k201_s, vx)
    yz_01s = _cm_bwd_1d(k011_s, k111_s, k211_s, vx)
    yz_p1s = _cm_bwd_1d(k021_s, k121_s, k221_s, vx)

    yz_m2s = _cm_bwd_1d(k002_s, k102_s, k202_s, vx)
    yz_02s = _cm_bwd_1d(k012_s, k112_s, k212_s, vx)
    yz_p2s = _cm_bwd_1d(k022_s, k122_s, k222_s, vx)

    # Inverse Pass 2: y
    z_m0_out = _cm_bwd_1d(yz_m0s[1], yz_00s[1], yz_p0s[1], vy)
    z_00_out = _cm_bwd_1d(yz_m0s[2], yz_00s[2], yz_p0s[2], vy)
    z_p0_out = _cm_bwd_1d(yz_m0s[3], yz_00s[3], yz_p0s[3], vy)

    z_m1_out = _cm_bwd_1d(yz_m1s[1], yz_01s[1], yz_p1s[1], vy)
    z_01_out = _cm_bwd_1d(yz_m1s[2], yz_01s[2], yz_p1s[2], vy)
    z_p1_out = _cm_bwd_1d(yz_m1s[3], yz_01s[3], yz_p1s[3], vy)

    z_m2_out = _cm_bwd_1d(yz_m2s[1], yz_02s[1], yz_p2s[1], vy)
    z_02_out = _cm_bwd_1d(yz_m2s[2], yz_02s[2], yz_p2s[2], vy)
    z_p2_out = _cm_bwd_1d(yz_m2s[3], yz_02s[3], yz_p2s[3], vy)

    # Inverse Pass 3: z -> canonical 3x3x3 tensor (a[1..3, 1..3, 1..3]), then pack to D3Q27 order
    @inline bz(ix_off) = (
        _cm_bwd_1d(z_m0_out[ix_off], z_m1_out[ix_off], z_m2_out[ix_off], vz),
        _cm_bwd_1d(z_00_out[ix_off], z_01_out[ix_off], z_02_out[ix_off], vz),
        _cm_bwd_1d(z_p0_out[ix_off], z_p1_out[ix_off], z_p2_out[ix_off], vz),
    )
    bxm = bz(1); bx0 = bz(2); bxp = bz(3)
    # Index helper reading from (bxm, bx0, bxp) matching Lattices.D3Q27 columns
    @inline get3(ix, iy, iz) = begin
        bx = ix == -1 ? bxm : (ix == 0 ? bx0 : bxp)
        by = bx[iy + 2]
        by[iz + 2]
    end
    return SVector{27, FT}(
        get3(0, 0, 0),
        get3(1, 0, 0), get3(-1, 0, 0),
        get3(0, 1, 0), get3(0, -1, 0),
        get3(0, 0, 1), get3(0, 0, -1),
        get3(1, 1, 0), get3(1, -1, 0), get3(-1, 1, 0), get3(-1, -1, 0),
        get3(1, 0, 1), get3(1, 0, -1), get3(-1, 0, 1), get3(-1, 0, -1),
        get3(0, 1, 1), get3(0, 1, -1), get3(0, -1, 1), get3(0, -1, -1),
        get3(1, 1, 1), get3(1, 1, -1), get3(1, -1, 1), get3(1, -1, -1),
        get3(-1, 1, 1), get3(-1, 1, -1), get3(-1, -1, 1), get3(-1, -1, -1),
    )
end

@inline function collide_cell(
        coll::CumulantCollision{FT},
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
    (Q == 9 && D == 2) || (Q == 27 && D == 3) ||
        throw(ArgumentError("CumulantCollision supports only D2Q9 and D3Q27, got D=$(D), Q=$(Q)"))

    # Transform centered at pre-force velocity u_eq so 1st central moment == 0
    u_eq = has_forcing(forcing) ? (u - (FT(0.5) / max(rho, eps(FT))) * F) : u
    pi_dev = compute_stress_deviator(
        rho, u_eq, p, B, B0, inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0)
    )
    tau_eff = if les isa NoTurbulenceModel
        coll.tau
    else
        f_eq = SVector{Q, FT}(ntuple(@inline(i -> equilibrium_hydro(lat, i, rho, u_eq, pi_dev, Val(false))), Val(Q)))
        _effective_tau(les, coll.tau, rho, lat, f_loc, f_eq)
    end
    omega_s = one(FT) / tau_eff
    omega_b = one(FT) / coll.tau_bulk

    f_post = if Q == 9
        @inbounds _cumulant_d2q9_relax(
            f_loc, u_eq[1], u_eq[2], rho,
            pi_dev[1, 1], pi_dev[2, 2], pi_dev[1, 2],
            lat.cs2, omega_s, omega_b, coll.omega_high,
        )
    else
        @inbounds _cumulant_d3q27_relax(
            f_loc, u_eq[1], u_eq[2], u_eq[3], rho,
            pi_dev, lat.cs2, omega_s, omega_b, coll.omega_high,
        )
    end

    if !has_forcing(forcing)
        return f_post
    else
        # Exact central-moment momentum shift from u_eq -> u + 0.5 F/rho (EDM consistency)
        u_shift = u + (FT(0.5) / max(rho, eps(FT))) * F
        pi_shift = compute_stress_deviator(
            rho, u_shift, p, B, B0, inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0)
        )
        return SVector{Q, FT}(
            ntuple(
                (
                    @inline function (i)

                        return @inbounds f_post[i] + (
                            equilibrium_hydro(lat, i, rho, u_shift, pi_shift, Val(false)) -
                                equilibrium_hydro(lat, i, rho, u_eq, pi_dev, Val(false))
                        )

                    end
                ), Val(Q)
            ),
        )
    end
end

# ------------------------------------------------------------------------------
# Entropic KBC & H-theorem ELBM collision
# ------------------------------------------------------------------------------

@inline function _elbm_alpha(
        f_loc::SVector{Q, FT},
        f_eq::SVector{Q, FT},
        w::SVector{Q, FT},
        alpha_min::FT,
        alpha_max::FT,
    ) where {Q, FT}
    h0 = zero(FT)
    delta_sq = zero(FT)
    alpha_hi = alpha_max
    @inbounds for i in 1:Q
        fi = f_loc[i]
        wi = w[i]
        (fi > eps(FT) && wi > eps(FT)) || return FT(2)
        di = f_eq[i] - fi
        delta_sq += di * di
        h0 += fi * log(fi / wi)
        if di < -eps(FT)
            alpha_hi = min(alpha_hi, (-fi / di) * FT(0.999999))
        end
    end
    delta_sq > eps(FT) * eps(FT) || return FT(2)
    alpha_hi > one(FT) || return FT(2)

    lo = one(FT)
    hi = alpha_hi
    alpha = clamp(FT(2), lo, hi)
    # Safeguarded Newton-Bisection for H(f + alpha*(f_eq - f)) == H(f)
    for _ in 1:8
        gval = -h0
        gprime = zero(FT)
        @inbounds for i in 1:Q
            fi = f_loc[i]
            wi = w[i]
            di = f_eq[i] - fi
            gi = fi + alpha * di
            gi > eps(FT) || (gval = FT(1.0e30); break)
            lv = log(gi / wi)
            gval += gi * lv
            gprime += di * (lv + one(FT))
        end
        abs(gval) <= FT(1.0e-12) * max(one(FT), abs(h0)) && break
        if gval < zero(FT)
            lo = alpha
        else
            hi = alpha
        end
        cand = abs(gprime) > eps(FT) ? (alpha - gval / gprime) : FT(0.5) * (lo + hi)
        if !(lo < cand < hi)
            cand = FT(0.5) * (lo + hi)
        end
        alpha = cand
    end
    return clamp(alpha, alpha_min, alpha_max)
end

@inline function collide_cell(
        coll::EntropicCollision{FT},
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
        ntuple(
            (
                @inline function (i)

                    return equilibrium_hydro(lat, i, rho, u_eq, pi_dev, Val(false))

                end
            ), Val(Q)
        ),
    )

    tau_eff = _effective_tau(les, coll.tau, rho, lat, f_loc, f_eq)
    beta = FT(0.5) / tau_eff

    f_col = if getfield(coll, :is_kbc)
        # Split non-equilibrium into 2nd-order Hermite stress Δs and higher-order Δh
        df = f_loc - f_eq
        pi1 = ntuple(
            (
                @inline function (α)

                    return ntuple(
                        (
                            @inline function (β)

                                acc = zero(FT)
                                @inbounds for i in 1:Q
                                    acc = @_fma(hermite2(lat, i, α, β), df[i], acc)
                                end
                                return acc

                            end
                        ), Val(D)
                    )

                end
            ), Val(D)
        )
        coeff_h2 = FT(0.5) * lat.inv_cs4
        ds = SVector{Q, FT}(
            ntuple(
                (
                    @inline function (i)

                        acc = zero(FT)
                        @inbounds for α in 1:D, β in 1:D
                            acc = @_fma(pi1[α][β], hermite2(lat, i, α, β), acc)
                        end
                        return @inbounds lat.w[i] * coeff_h2 * acc

                    end
                ), Val(Q)
            ),
        )
        dh = df - ds
        num = zero(FT)
        den = zero(FT)
        @inbounds for i in 1:Q
            inv_feq = one(FT) / max(f_eq[i], FT(1.0e-30))
            dhi = dh[i]
            num = @_fma(ds[i] * dhi, inv_feq, num)
            den = @_fma(dhi * dhi, inv_feq, den)
        end
        inv_b = one(FT) / beta
        gamma_kbc = if den > FT(1.0e-30)
            g_raw = inv_b - (FT(2) - inv_b) * (num / den)
            clamp(g_raw, coll.alpha_min, min(coll.alpha_max, FT(1.99) * inv_b))
        else
            FT(2)
        end
        f_loc - beta * (FT(2) * ds + gamma_kbc * dh)
    else
        alpha = _elbm_alpha(f_loc, f_eq, lat.w, coll.alpha_min, coll.alpha_max)
        f_loc + (alpha * beta) * (f_eq - f_loc)
    end

    if !has_forcing(forcing)
        return f_col
    elseif scheme isa GuoForcing
        fac = one(FT) - beta
        return SVector{Q, FT}(
            ntuple(
                (
                    @inline function (i)

                        return @inbounds f_col[i] + fac * guo_raw_term(lat, i, u, F)

                    end
                ), Val(Q)
            ),
        )
    else
        u_shift = u + (FT(0.5) / rho) * F
        pi_shift = compute_stress_deviator(
            rho, u_shift, p, B, B0, inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0)
        )
        return SVector{Q, FT}(
            ntuple(
                (
                    @inline function (i)

                        return @inbounds f_col[i] + (
                            equilibrium_hydro(lat, i, rho, u_shift, pi_shift, Val(false)) - f_eq[i]
                        )

                    end
                ), Val(Q)
            ),
        )
    end
end

end # module Collisions
