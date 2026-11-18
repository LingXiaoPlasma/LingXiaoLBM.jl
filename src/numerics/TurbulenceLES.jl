module TurbulenceLES

export AbstractTurbulenceModel, NoTurbulenceModel, SmagorinskyLES, effective_tau

"""
    AbstractTurbulenceModel

Abstract supertype for subgrid-scale turbulence closures (`NoTurbulenceModel`,
`SmagorinskyLES`).
"""
abstract type AbstractTurbulenceModel end

"""
    NoTurbulenceModel()

Laminar / DNS closure (no subgrid eddy viscosity added).
"""
struct NoTurbulenceModel <: AbstractTurbulenceModel end

"""
    SmagorinskyLES(Cs = 0.16)

Local Smagorinsky subgrid-scale eddy viscosity computed from the non-equilibrium stress
tensor magnitude `|Π_neq|` without extra neighbor reads.
"""
struct SmagorinskyLES{FT <: AbstractFloat} <: AbstractTurbulenceModel
    Cs::FT
end

SmagorinskyLES(; Cs::Real = 0.16, FT::Type{<:AbstractFloat} = Float64) = SmagorinskyLES{FT}(FT(Cs))

@inline effective_tau(::NoTurbulenceModel, tau_0::FT, ::FT, ::FT, ::FT) where {FT} = tau_0

"""
    effective_tau(les::SmagorinskyLES, tau_0, rho, cs2, pi_neq_norm)

Compute effective relaxation time `tau_eff = 0.5 * (tau_0 + sqrt(tau_0^2 + 18*sqrt(2)*Cs^2 * pi_neq_norm / (rho * cs2)))`
in lattice units (`dx_lat = 1, dt_lat = 1`).
"""
@inline function effective_tau(
        les::SmagorinskyLES{FT0}, tau_0::FT, rho::FT, cs2::FT, pi_neq_norm::FT
    ) where {FT0, FT}
    Cs = FT(les.Cs)
    # 18 * sqrt(2) from C_s^2 Δ^2 |S| conversion using |Π_neq| = 2 ρ cs2 τ |S|
    pref = FT(18) * sqrt(FT(2)) * (Cs * Cs)
    disc = tau_0 * tau_0 + pref * pi_neq_norm / (rho * cs2)
    return FT(0.5) * (tau_0 + sqrt(disc))
end

end # module TurbulenceLES
