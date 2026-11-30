module Forcing

using Adapt: Adapt, @adapt_structure
using StaticArrays: SVector
using ..Lattices: VelocitySet
using ..TimerUtils: @_fma

export AbstractForcing,
    NoForcing,
    ConstantBodyForce,
    AnalyticForcing,
    FieldForcing,
    AbstractForcingScheme,
    GuoForcing,
    EDMForcing,
    has_forcing,
    eval_body_force,
    guo_raw_term,
    AbstractSourceModel,
    NoSource,
    AnalyticSource,
    ExosphereMassLoading,
    has_source,
    eval_source

"""
    AbstractForcing

Abstract supertype for external body-force specifications (`NoForcing`, `ConstantBodyForce`,
`AnalyticForcing`, `FieldForcing`).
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
    AnalyticForcing(fn; scale=1.0)

Spatially and state-dependent body force functor `fn(x::SVector{D,FT}, rho, u, B, t)`
returning a `C`-component tuple or `SVector` multiplied by `scale`.
"""
struct AnalyticForcing{Fn, ScaleT <: AbstractFloat} <: AbstractForcing
    fn::Fn
    scale::ScaleT
end

AnalyticForcing(fn; scale::Real = 1.0, FT::Type{<:AbstractFloat} = Float64) =
    AnalyticForcing{typeof(fn), FT}(fn, FT(scale))
@adapt_structure AnalyticForcing

"""
    FieldForcing(F::AbstractArray; scale=1.0)

Tabulated body-force array `F` of size `(grid.N_tot..., C)` evaluated at padded index `I`.
"""
struct FieldForcing{D, C, FT <: AbstractFloat, Arr <: AbstractArray{FT}} <: AbstractForcing
    F::Arr
    scale::FT
end

function FieldForcing(F::AbstractArray{FT}; scale::Real = one(FT)) where {FT <: AbstractFloat}
    nd = ndims(F)
    nd >= 2 || throw(ArgumentError("FieldForcing expects (N_tot..., C) array, got ndims=$nd"))
    D = nd - 1
    C = size(F, nd)
    return FieldForcing{D, C, FT, typeof(F)}(F, FT(scale))
end
@adapt_structure FieldForcing

struct _FieldForcingProxy{D, C, FT <: AbstractFloat} <: AbstractForcing
    scale::FT
end

@inline _forcing_array(::AbstractForcing) = nothing
@inline _forcing_array(f::FieldForcing) = f.F
@inline _forcing_proxy(f::AbstractForcing) = f
@inline _forcing_proxy(f::FieldForcing{D, C, FT}) where {D, C, FT} = _FieldForcingProxy{D, C, FT}(f.scale)
@inline _reconstruct_forcing(f::AbstractForcing, ::Any) = f
@inline _reconstruct_forcing(
    f::_FieldForcingProxy{D, C, FT}, F_arr::Arr
) where {D, C, FT, Arr <: AbstractArray{FT}} = FieldForcing{D, C, FT, Arr}(F_arr, f.scale)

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
@inline eval_body_force(::AbstractForcing, ::Val{C}, ::Type{FT}) where {C, FT} = zero(SVector{C, FT})
@inline eval_body_force(f::ConstantBodyForce{C, FT}, ::Val{C}, ::Type{FT}) where {C, FT} = f.F
@inline eval_body_force(f::ConstantBodyForce{C, FT0}, ::Val{C}, ::Type{FT}) where {C, FT0, FT} =
    SVector{C, FT}(f.F)

"""
    eval_body_force(forcing::AbstractForcing, I::CartesianIndex{D}, x::SVector{D, FT},
                    rho::FT, u::SVector{C, FT}, B::SVector{C, FT}, t::FT,
                    ::Val{C}, ::Type{FT}) -> SVector{C, FT}

Evaluate a potentially spatially and state-dependent body force at padded grid index `I`
and physical position `x`.
"""
@inline eval_body_force(
    f::Union{NoForcing, ConstantBodyForce}, ::CartesianIndex, ::SVector, rho, u, B, t,
    vc::Val{C}, ::Type{FT},
) where {C, FT} = eval_body_force(f, vc, FT)

@inline function eval_body_force(
        f::AnalyticForcing,
        ::CartesianIndex{D},
        x::SVector{D, FT},
        rho::FT,
        u::SVector{C, FT},
        B::SVector{C, FT},
        t::FT,
        ::Val{C},
        ::Type{FT},
    ) where {D, C, FT}
    raw = f.fn(x, rho, u, B, t)
    s = FT(f.scale)
    return SVector{C, FT}(ntuple(a -> FT(raw[a]) * s, Val(C)))
end

@inline function eval_body_force(
        f::FieldForcing{D, C},
        I::CartesianIndex{D},
        ::SVector{D, FT},
        rho::FT,
        u::SVector{C, FT},
        B::SVector{C, FT},
        t::FT,
        ::Val{C},
        ::Type{FT},
    ) where {D, C, FT}
    s = f.scale
    return SVector{C, FT}(ntuple(a -> @inbounds(FT(f.F[I, a]) * s), Val(C)))
end

@inline function _cell_x(origin::NTuple{D, FT}, dx::FT, halo::Int, I::CartesianIndex{D}) where {D, FT}
    return SVector{D, FT}(ntuple(d -> @inbounds(origin[d]) + (FT(I[d] - halo) - FT(0.5)) * dx, Val(D)))
end

@inline _resolve_force(
    f::Union{NoForcing, ConstantBodyForce},
    ::CartesianIndex{D},
    ::NTuple{D, FT},
    ::FT,
    ::Int,
    ::FT,
    ::SVector{C, FT},
    ::SVector{C, FT},
    ::FT,
    vc::Val{C},
    ::Type{FT},
) where {D, C, FT} = eval_body_force(f, vc, FT)

@inline function _resolve_force(
        f::AbstractForcing,
        I::CartesianIndex{D},
        origin::NTuple{D, FT},
        dx::FT,
        halo::Int,
        rho::FT,
        u::SVector{C, FT},
        B::SVector{C, FT},
        t::FT,
        vc::Val{C},
        ::Type{FT},
    ) where {D, C, FT}
    x = _cell_x(origin, dx, halo, I)
    return eval_body_force(f, I, x, rho, u, B, t, vc, FT)
end

# ------------------------------------------------------------------------------
# Volumetric mass / momentum / energy source models (Exosphere mass-loading)
# ------------------------------------------------------------------------------

"""
    AbstractSourceModel

Abstract supertype for volumetric source terms injecting mass `S_rho`, momentum `S_mom`,
and total energy `S_E` per lattice time step (`NoSource`, `AnalyticSource`, `ExosphereMassLoading`).
"""
abstract type AbstractSourceModel end

"""
    NoSource()

Zero volumetric mass/momentum/energy source (compiled out at zero runtime cost).
"""
struct NoSource <: AbstractSourceModel end

"""
    AnalyticSource(fn; scale=1.0)

Spatially and state-dependent volumetric source functor `fn(x, rho, u, p, B, t)`
returning `(S_rho, S_mom, S_E)` in lattice units per step (scaled by `scale`).
"""
struct AnalyticSource{Fn, ScaleT <: AbstractFloat} <: AbstractSourceModel
    fn::Fn
    scale::ScaleT
end

AnalyticSource(fn; scale::Real = 1.0, FT::Type{<:AbstractFloat} = Float64) =
    AnalyticSource{typeof(fn), FT}(fn, FT(scale))
@adapt_structure AnalyticSource

"""
    ExosphereMassLoading(model, channels; m_ion=1.0, kB=1.0, dt_scale=1.0,
                         rho_scale=1.0, u_scale=1.0, E_scale=1.0, species=1, scale=1.0)

Couple an `Exosphere.AbstractNeutralModel` and `channels` (loaded via `LingXiaoLBMExosphereExt`)
as a volumetric plasma mass-, momentum-, and energy-loading source on `Simulation`.
"""
struct ExosphereMassLoading{M, Ch, FT <: AbstractFloat} <: AbstractSourceModel
    model::M
    channels::Ch
    m_ion::FT
    kB::FT
    dt_scale::FT
    rho_scale::FT
    u_scale::FT
    E_scale::FT
    species::Int
    scale::FT
end

function ExosphereMassLoading(
        model,
        channels;
        m_ion::Real = 1.0,
        kB::Real = 1.0,
        dt_scale::Real = 1.0,
        rho_scale::Real = 1.0,
        u_scale::Real = 1.0,
        E_scale::Real = 1.0,
        species::Integer = 1,
        scale::Real = 1.0,
        FT::Type{<:AbstractFloat} = Float64,
    )
    return ExosphereMassLoading{typeof(model), typeof(channels), FT}(
        model, channels, FT(m_ion), FT(kB), FT(dt_scale),
        FT(rho_scale), FT(u_scale), FT(E_scale), Int(species), FT(scale),
    )
end
@adapt_structure ExosphereMassLoading

"""
    has_source(source::AbstractSourceModel) -> Bool

Return `true` when `source` injects mass, momentum, or energy (`false` for `NoSource`).
"""
@inline has_source(::NoSource) = false
@inline has_source(::AbstractSourceModel) = true

"""
    eval_source(source::AbstractSourceModel, I, x, rho, u, p, B, t, ::Val{C}, ::Type{FT})
        -> Tuple{FT, SVector{C, FT}, FT}

Evaluate volumetric source rates `(S_rho, S_mom, S_E)` in lattice units per step at padded
cell index `I` and physical position `x`.
"""
@inline eval_source(
    ::NoSource, ::CartesianIndex{D}, ::SVector{D, FT}, rho::FT, u::SVector{C, FT},
    p::FT, B::SVector{C, FT}, t::FT, ::Val{C}, ::Type{FT},
) where {D, C, FT} = (zero(FT), zero(SVector{C, FT}), zero(FT))

@inline function eval_source(
        s::AnalyticSource,
        ::CartesianIndex{D},
        x::SVector{D, FT},
        rho::FT,
        u::SVector{C, FT},
        p::FT,
        B::SVector{C, FT},
        t::FT,
        ::Val{C},
        ::Type{FT},
    ) where {D, C, FT}
    sr_raw, sm_raw, se_raw = s.fn(x, rho, u, p, B, t)
    sc = FT(s.scale)
    sm = SVector{C, FT}(ntuple(a -> FT(sm_raw[a]) * sc, Val(C)))
    return (FT(sr_raw) * sc, sm, FT(se_raw) * sc)
end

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
