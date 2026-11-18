module Forcing

using StaticArrays: SVector
using ..Lattices: VelocitySet
using ..TimerUtils: @_fma

export AbstractForcing,
    NoForcing,
    ConstantBodyForce,
    AbstractForcingScheme,
    GuoForcing,
    EDMForcing,
    has_forcing,
    eval_body_force,
    guo_raw_term

"""
    AbstractForcing

Abstract supertype for external body-force specifications (`NoForcing`, `ConstantBodyForce`).
"""
abstract type AbstractForcing end

"""
    NoForcing()

Zero body force (compiled out at zero runtime cost).
"""
struct NoForcing <: AbstractForcing end

"""
    ConstantBodyForce(F)

Spatially and temporally uniform body force density `F::SVector{C, FT}` in lattice units.
"""
struct ConstantBodyForce{C, FT <: AbstractFloat} <: AbstractForcing
    F::SVector{C, FT}
end

function ConstantBodyForce(F::NTuple{C, Real}; FT::Type{<:AbstractFloat} = Float64) where {C}
    return ConstantBodyForce{C, FT}(SVector{C, FT}(FT.(F)))
end

function ConstantBodyForce(F::AbstractVector{<:Real}; FT::Type{<:AbstractFloat} = Float64)
    C = length(F)
    return ConstantBodyForce{C, FT}(SVector{C, FT}(FT.(F)))
end

"""
    AbstractForcingScheme

Abstract supertype for discrete LBM body-force discretization schemes (`GuoForcing`,
`EDMForcing`).
"""
abstract type AbstractForcingScheme end

"""
    GuoForcing()

Second-order Guo, Zheng & Shi (2002) discrete forcing scheme.
"""
struct GuoForcing <: AbstractForcingScheme end

"""
    EDMForcing()

Kupershtokh Exact Difference Method (EDM) forcing scheme.
"""
struct EDMForcing <: AbstractForcingScheme end

"""
    has_forcing(forcing::AbstractForcing) -> Bool

Return `true` when `forcing` applies a nonzero body force, enabling compile-time
elimination for `NoForcing`.
"""
@inline has_forcing(::NoForcing) = false
@inline has_forcing(::AbstractForcing) = true

"""
    eval_body_force(forcing::AbstractForcing, ::Val{C}, ::Type{FT}) -> SVector{C, FT}

Evaluate the external body-force vector with `C` components in floating-point type `FT`.
"""
@inline eval_body_force(::NoForcing, ::Val{C}, ::Type{FT}) where {C, FT} = zero(SVector{C, FT})
@inline eval_body_force(f::ConstantBodyForce{C, FT}, ::Val{C}, ::Type{FT}) where {C, FT} = f.F
@inline eval_body_force(f::ConstantBodyForce{C, FT0}, ::Val{C}, ::Type{FT}) where {C, FT0, FT} =
    SVector{C, FT}(f.F)

"""
    guo_raw_term(lat::VelocitySet{D, Q, FT}, i::Int, u::SVector{C, FT}, F::SVector{C, FT})

Evaluate the unscaled Guo forcing weight `w_i * (((c_i - u)/cs^2) + ((c_i ⋅ u)/cs^4) * c_i) ⋅ F`.
"""
@inline function guo_raw_term(
        lat::VelocitySet{D, Q, FT}, i::Int, u::SVector{C, FT}, F::SVector{C, FT}
    ) where {D, Q, C, FT}
    inv_cs2 = lat.inv_cs2
    inv_cs4 = lat.inv_cs4
    c_dot_u = zero(FT)
    @inbounds for α in 1:D
        c_dot_u = @_fma(FT(lat.c[α, i]), u[α], c_dot_u)
    end
    term = zero(FT)
    @inbounds for α in 1:D
        cα = FT(lat.c[α, i])
        coeff = (cα - u[α]) * inv_cs2 + (c_dot_u * inv_cs4) * cα
        term = @_fma(coeff, F[α], term)
    end
    @inbounds return lat.w[i] * term
end

end # module Forcing
