"""
    AbstractDomainBC

Abstract supertype for domain-face boundary conditions (`PeriodicBoundary`,
`BounceBackBoundary`, `FreeSlipBoundary`, `RegularizedInflowBoundary`,
`RegularizedOutflowBoundary`, `SupersonicInflowBoundary`, `ExtrapolationOutflowBoundary`,
`InsulatingWallBoundary`, `ConductingWallBoundary`, `ThermalWallBoundary`,
`InternalRankBoundary`).
"""
abstract type AbstractDomainBC end

"""
    PeriodicBoundary()

Periodic boundary condition on a matching pair of opposite domain faces.
"""
struct PeriodicBoundary <: AbstractDomainBC end

"""
    InternalRankBoundary()

Marker boundary condition for an internal MPI subdomain interface (or a periodic face
managed by `DistributedDomain.exchange_halos!`), skipping physical face BC writes so
Plimpton-exchanged ghost halos are preserved intact.
"""
struct InternalRankBoundary <: AbstractDomainBC end

"""
    BounceBackBoundary(u_wall = zero)

Halfway bounce-back no-slip wall with prescribed lattice wall velocity `u_wall::SVector{C, FT}`.
"""
struct BounceBackBoundary{C, FT <: AbstractFloat} <: AbstractDomainBC
    u_wall::SVector{C, FT}
end

function BounceBackBoundary(
        u_wall::Real; FT::Type{<:AbstractFloat} = Float64, n_comp::Integer = 1
    )
    nc = Int(n_comp)
    return BounceBackBoundary{nc, FT}(
        SVector{nc, FT}(ntuple(a -> a == 1 ? FT(u_wall) : zero(FT), nc)),
    )
end

function BounceBackBoundary(
        u_wall::NTuple{C, Real}; FT::Type{<:AbstractFloat} = Float64
    ) where {C}
    return BounceBackBoundary{C, FT}(SVector{C, FT}(FT.(u_wall)))
end

function BounceBackBoundary(
        u_wall::SVector{C, T}; FT::Type{<:AbstractFloat} = T
    ) where {C, T <: Real}
    return BounceBackBoundary{C, FT}(SVector{C, FT}(u_wall))
end

function BounceBackBoundary(; dim::Integer = 2, n_comp::Integer = dim, FT::Type{<:AbstractFloat} = Float64)
    C = Int(n_comp)
    return BounceBackBoundary{C, FT}(zero(SVector{C, FT}))
end

"""
    ThermalWallBoundary(mode::Symbol, T_wall=1.0; dim=2, n_comp=dim, u_wall=nothing, FT=Float64)
    ThermalWallBoundary(; thermal=:adiabatic, T_wall=1.0, dim=2, n_comp=dim, u_wall=nothing, FT=Float64)

No-slip halfway bounce-back wall with either `:adiabatic` (`∂_n T = 0`, including moving
wall viscous work) or `:isothermal` (`T = T_wall`, anti-bounce-back on total energy `h_i`).
"""
struct ThermalWallBoundary{C, FT <: AbstractFloat} <: AbstractDomainBC
    u_wall::SVector{C, FT}
    T_wall::FT
    adiabatic::Bool
end

function ThermalWallBoundary(
        mode::Symbol,
        T_wall::Real = 1.0;
        dim::Integer = 2,
        n_comp::Integer = dim,
        u_wall = nothing,
        FT::Type{<:AbstractFloat} = Float64,
    )
    is_adiab = if mode === :adiabatic
        true
    elseif mode === :isothermal
        false
    else
        throw(ArgumentError("ThermalWallBoundary mode must be :adiabatic or :isothermal, got :$mode"))
    end
    C = if u_wall isa NTuple
        length(u_wall)
    elseif u_wall isa SVector
        length(u_wall)
    elseif u_wall isa AbstractVector
        length(u_wall)
    else
        Int(n_comp)
    end
    uw = if u_wall === nothing
        zero(SVector{C, FT})
    elseif u_wall isa Real
        SVector{C, FT}(ntuple(a -> a == 1 ? FT(u_wall) : zero(FT), C))
    else
        SVector{C, FT}(FT.(u_wall))
    end
    return ThermalWallBoundary{C, FT}(uw, FT(T_wall), is_adiab)
end

function ThermalWallBoundary(
        ;
        thermal::Symbol = :adiabatic,
        T_wall::Real = 1.0,
        dim::Integer = 2,
        n_comp::Integer = dim,
        u_wall = nothing,
        FT::Type{<:AbstractFloat} = Float64,
    )
    return ThermalWallBoundary(thermal, T_wall; dim = dim, n_comp = n_comp, u_wall = u_wall, FT = FT)
end

"""
    FreeSlipBoundary()

Specular reflection symmetry / free-slip boundary at the halfway wall plane (`u_n = 0, ∂_n u_t = 0`).
"""
struct FreeSlipBoundary <: AbstractDomainBC end

"""
    RegularizedInflowBoundary(u_in)

Latt & Chopard (2008) regularized velocity inflow boundary condition. `u_in` may be a
constant velocity (`Real`, `Tuple`, `SVector`) or a callable `x -> u(x)` materialized onto
the active backend at `Simulation` construction.
"""
struct RegularizedInflowBoundary{Prof} <: AbstractDomainBC
    profile::Prof
end

@adapt_structure RegularizedInflowBoundary

function RegularizedInflowBoundary(
        u_in::NTuple{C, Real}; FT::Type{<:AbstractFloat} = Float64
    ) where {C}
    return RegularizedInflowBoundary{SVector{C, FT}}(SVector{C, FT}(FT.(u_in)))
end

function RegularizedInflowBoundary(
        u_in::AbstractVector{<:Real}; FT::Type{<:AbstractFloat} = Float64
    )
    C = length(u_in)
    return RegularizedInflowBoundary{SVector{C, FT}}(SVector{C, FT}(FT.(u_in)))
end

function RegularizedInflowBoundary(u_in::Real; FT::Type{<:AbstractFloat} = Float64)
    return RegularizedInflowBoundary{SVector{1, FT}}(SVector{1, FT}(FT(u_in)))
end

function RegularizedInflowBoundary(u_in::SVector{C, FT}) where {C, FT <: AbstractFloat}
    return RegularizedInflowBoundary{SVector{C, FT}}(u_in)
end

function RegularizedInflowBoundary(fn::Function)
    return RegularizedInflowBoundary{typeof(fn)}(fn)
end

"""
    RegularizedOutflowBoundary(; rho_out = 1.0, extrapolate_tangential = true)

Latt & Chopard (2008) regularized constant-density/pressure outflow boundary condition.
"""
struct RegularizedOutflowBoundary{FT <: AbstractFloat} <: AbstractDomainBC
    rho_out::FT
    extrapolate_tangential::Bool
end

function RegularizedOutflowBoundary(;
        rho_out::Real = 1.0, extrapolate_tangential::Bool = true, FT::Type{<:AbstractFloat} = Float64
    )
    return RegularizedOutflowBoundary{FT}(FT(rho_out), extrapolate_tangential)
end

@inline _bc_to_svec(::Nothing, ::Val{C}, ::Type{FT}) where {C, FT} = zero(SVector{C, FT})
@inline _bc_to_svec(v::Real, ::Val{C}, ::Type{FT}) where {C, FT} =
    SVector{C, FT}(ntuple(a -> a == 1 ? FT(v) : zero(FT), Val(C)))
@inline _bc_to_svec(v::NTuple{N, Real}, ::Val{C}, ::Type{FT}) where {N, C, FT} =
    SVector{C, FT}(ntuple(a -> a <= N ? FT(@inbounds(v[a])) : zero(FT), Val(C)))
@inline _bc_to_svec(v::AbstractVector{<:Real}, ::Val{C}, ::Type{FT}) where {C, FT} =
    SVector{C, FT}(ntuple(a -> a <= length(v) ? FT(@inbounds(v[a])) : zero(FT), Val(C)))

struct InflowDevView{D, C, FT <: AbstractFloat, DevS, DevV}
    rho::DevS
    u::DevV
    p::DevS
    B::DevV
    psi::DevS
end

function Adapt.adapt_structure(to, v::InflowDevView{D, C, FT}) where {D, C, FT}
    rho = Adapt.adapt(to, v.rho)
    u = Adapt.adapt(to, v.u)
    p = Adapt.adapt(to, v.p)
    B = Adapt.adapt(to, v.B)
    psi = Adapt.adapt(to, v.psi)
    return InflowDevView{D, C, FT, typeof(rho), typeof(u)}(rho, u, p, B, psi)
end

struct InflowFaceBuffer{D, C, FT <: AbstractFloat, Prof, HostS, HostV, DevS, DevV}
    profile::Prof
    h_rho::HostS
    h_u::HostV
    h_p::HostS
    h_B::HostV
    h_psi::HostS
    dev_view::InflowDevView{D, C, FT, DevS, DevV}
    axis::Int
    side::Int
    x_fixed::FT
end

function Adapt.adapt_structure(to, buf::InflowFaceBuffer{D, C, FT, Prof}) where {D, C, FT, Prof}
    dv = Adapt.adapt(to, buf.dev_view)
    return InflowFaceBuffer{
        D, C, FT, Prof, typeof(buf.h_rho), typeof(buf.h_u), typeof(dv.rho), typeof(dv.u),
    }(
        buf.profile, buf.h_rho, buf.h_u, buf.h_p, buf.h_B, buf.h_psi,
        dv, buf.axis, buf.side, buf.x_fixed,
    )
end

"""
    SupersonicInflowBoundary(rho_in, u_in, p_in; B_in=nothing, psi_in=0.0, dim=2, n_comp=..., FT=Float64)
    SupersonicInflowBoundary(profile::Function; dim=2, n_comp=dim, FT=Float64)

Prescribe exact equilibrium populations `(f_eq, ϕ_eq, h_eq, g_eq)` and macroscopic fields
across all ghost layers on a supersonic inflow face.

When constructed with a callable `profile(x, t)` returning either a `NamedTuple`
`(; rho, u, p[, B, psi])` or a `Tuple` `(rho, u, p[, B[, psi]])`, the inflow state is
evaluated per face cell at simulation time `t` into pre-allocated host/device buffers via
[`update_inflow_bcs!`](@ref) before each step (zero steady-state CPU heap allocations and
scalar-free GPU execution).
"""
struct SupersonicInflowBoundary{C, FT <: AbstractFloat, Prof} <: AbstractDomainBC
    rho_in::FT
    u_in::SVector{C, FT}
    p_in::FT
    B_in::SVector{C, FT}
    psi_in::FT
    profile::Prof
end

function Adapt.adapt_structure(to, bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer}) where {C, FT}
    prof = Adapt.adapt(to, bc.profile)
    return SupersonicInflowBoundary{C, FT, typeof(prof)}(
        bc.rho_in, bc.u_in, bc.p_in, bc.B_in, bc.psi_in, prof,
    )
end

function SupersonicInflowBoundary(
        rho_in::Real,
        u_in,
        p_in::Real;
        B_in = nothing,
        psi_in::Real = 0.0,
        dim::Integer = 2,
        n_comp::Integer = u_in isa Real ? dim : length(u_in),
        FT::Type{<:AbstractFloat} = Float64,
    )
    C = Int(n_comp)
    return SupersonicInflowBoundary{C, FT, Nothing}(
        FT(rho_in),
        _bc_to_svec(u_in, Val(C), FT),
        FT(p_in),
        _bc_to_svec(B_in, Val(C), FT),
        FT(psi_in),
        nothing,
    )
end

function SupersonicInflowBoundary(
        profile::F;
        dim::Integer = 2,
        n_comp::Integer = dim,
        FT::Type{<:AbstractFloat} = Float64,
    ) where {F <: Function}
    C = Int(n_comp)
    z = zero(SVector{C, FT})
    return SupersonicInflowBoundary{C, FT, F}(zero(FT), z, zero(FT), z, zero(FT), profile)
end

@inline function _coerce_inflow_state(raw::NamedTuple, vc::Val{C}, ::Type{FT}) where {C, FT <: AbstractFloat}
    rho = FT(raw.rho)
    p = FT(raw.p)
    rho > zero(FT) || throw(ArgumentError("Time-varying SupersonicInflowBoundary rho must be > 0, got $rho"))
    p > zero(FT) || throw(ArgumentError("Time-varying SupersonicInflowBoundary p must be > 0, got $p"))
    u = _bc_to_svec(raw.u, vc, FT)
    B = hasproperty(raw, :B) ? _bc_to_svec(raw.B, vc, FT) : zero(SVector{C, FT})
    psi = hasproperty(raw, :psi) ? FT(raw.psi) : zero(FT)
    return (rho, u, p, B, psi)
end

@inline function _coerce_inflow_state(raw::Tuple, vc::Val{C}, ::Type{FT}) where {C, FT <: AbstractFloat}
    n = length(raw)
    (3 <= n <= 5) || throw(
        ArgumentError("Time-varying SupersonicInflowBoundary tuple must have 3 to 5 elements (rho, u, p[, B[, psi]]), got $n"),
    )
    rho = FT(raw[1])
    p = FT(raw[3])
    rho > zero(FT) || throw(ArgumentError("Time-varying SupersonicInflowBoundary rho must be > 0, got $rho"))
    p > zero(FT) || throw(ArgumentError("Time-varying SupersonicInflowBoundary p must be > 0, got $p"))
    u = _bc_to_svec(raw[2], vc, FT)
    B = n >= 4 ? _bc_to_svec(raw[4], vc, FT) : zero(SVector{C, FT})
    psi = n >= 5 ? FT(raw[5]) : zero(FT)
    return (rho, u, p, B, psi)
end

@inline function _inflow_at(v::InflowDevView{1, C, FT}, ::Int, ::Int, ::Val{C}) where {C, FT}
    @inbounds begin
        rho = v.rho[1]
        u = SVector{C, FT}(ntuple(a -> v.u[1, a], Val(C)))
        p = v.p[1]
        B = SVector{C, FT}(ntuple(a -> v.B[1, a], Val(C)))
        psi = v.psi[1]
        return (rho, u, p, B, psi)
    end
end

@inline function _inflow_at(v::InflowDevView{2, C, FT}, k1::Int, ::Int, ::Val{C}) where {C, FT}
    @inbounds begin
        rho = v.rho[k1]
        u = SVector{C, FT}(ntuple(a -> v.u[k1, a], Val(C)))
        p = v.p[k1]
        B = SVector{C, FT}(ntuple(a -> v.B[k1, a], Val(C)))
        psi = v.psi[k1]
        return (rho, u, p, B, psi)
    end
end

@inline function _inflow_at(v::InflowDevView{3, C, FT}, k1::Int, k2::Int, ::Val{C}) where {C, FT}
    @inbounds begin
        rho = v.rho[k1, k2]
        u = SVector{C, FT}(ntuple(a -> v.u[k1, k2, a], Val(C)))
        p = v.p[k1, k2]
        B = SVector{C, FT}(ntuple(a -> v.B[k1, k2, a], Val(C)))
        psi = v.psi[k1, k2]
        return (rho, u, p, B, psi)
    end
end

@inline function _inflow_at(
        rho_arr::AbstractArray{FT, 1}, u_arr, p_arr, B_arr, psi_arr,
        k1::Int, ::Int, ::Val{C},
    ) where {C, FT}
    @inbounds return (
        rho_arr[k1],
        SVector{C, FT}(ntuple(a -> u_arr[k1, a], Val(C))),
        p_arr[k1],
        SVector{C, FT}(ntuple(a -> B_arr[k1, a], Val(C))),
        psi_arr[k1],
    )
end

@inline function _inflow_at(
        rho_arr::AbstractArray{FT, 2}, u_arr, p_arr, B_arr, psi_arr,
        k1::Int, k2::Int, ::Val{C},
    ) where {C, FT}
    @inbounds return (
        rho_arr[k1, k2],
        SVector{C, FT}(ntuple(a -> u_arr[k1, k2, a], Val(C))),
        p_arr[k1, k2],
        SVector{C, FT}(ntuple(a -> B_arr[k1, k2, a], Val(C))),
        psi_arr[k1, k2],
    )
end

@inline function _inflow_u_at(u_arr::AbstractArray{FT, 2}, k1::Int, ::Int, ::Val{C}) where {C, FT}
    @inbounds return SVector{C, FT}(ntuple(a -> u_arr[k1, a], Val(C)))
end
@inline function _inflow_u_at(u_arr::AbstractArray{FT, 3}, k1::Int, k2::Int, ::Val{C}) where {C, FT}
    @inbounds return SVector{C, FT}(ntuple(a -> u_arr[k1, k2, a], Val(C)))
end

@inline function _inflow_mag_at(
        u_arr::AbstractArray{FT, 2}, B_arr, psi_arr, k1::Int, ::Int, ::Val{C},
    ) where {C, FT}
    @inbounds return (
        SVector{C, FT}(ntuple(a -> u_arr[k1, a], Val(C))),
        SVector{C, FT}(ntuple(a -> B_arr[k1, a], Val(C))),
        psi_arr[k1],
    )
end
@inline function _inflow_mag_at(
        u_arr::AbstractArray{FT, 3}, B_arr, psi_arr, k1::Int, k2::Int, ::Val{C},
    ) where {C, FT}
    @inbounds return (
        SVector{C, FT}(ntuple(a -> u_arr[k1, k2, a], Val(C))),
        SVector{C, FT}(ntuple(a -> B_arr[k1, k2, a], Val(C))),
        psi_arr[k1, k2],
    )
end

"""
    ExtrapolationOutflowBoundary(; sponge_width=0, sigma_sponge=0.0, rho_ref=1.0,
                                 extrapolate_total_B=false, FT=Float64)

Zero-gradient extrapolation boundary across all ghost layers on open outflow faces.
For isothermal runs with `sponge_width > 0` and `sigma_sponge > 0`, `rho_ref` anchors the
sponge target density (defaults to `1.0`; pass `nothing` to float at local `rho`).
When `extrapolate_total_B=true` and `SplitB0` is active (e.g., shielded dipole setups
where `B_1 = B_imf - B_0` in the far field), extrapolates `B_tot = B_0 + B_1` rather than
`B_1` alone.
"""
struct ExtrapolationOutflowBoundary{FT <: AbstractFloat} <: AbstractDomainBC
    sponge_width::Int
    sigma_sponge::FT
    rho_ref::FT
    extrapolate_total_B::Bool
    function ExtrapolationOutflowBoundary{FT}(w::Int, s::FT, rho_ref::FT, extrapolate_total_B::Bool) where {FT <: AbstractFloat}
        return new{FT}(w, s, rho_ref, extrapolate_total_B)
    end
    function ExtrapolationOutflowBoundary{FT}(w::Int, s::FT, rho_ref::FT) where {FT <: AbstractFloat}
        return new{FT}(w, s, rho_ref, false)
    end
    function ExtrapolationOutflowBoundary{FT}(w::Int, s::FT) where {FT <: AbstractFloat}
        return new{FT}(w, s, one(FT), false)
    end
end

function ExtrapolationOutflowBoundary(;
        sponge_width::Integer = 0,
        sigma_sponge::Real = 0.0,
        rho_ref::Union{Nothing, Real} = 1.0,
        extrapolate_total_B::Bool = false,
        FT::Type{<:AbstractFloat} = Float64,
    )
    rho_ref === nothing || rho_ref > 0 || throw(ArgumentError("rho_ref must be positive or nothing, got $rho_ref"))
    rr = rho_ref === nothing ? zero(FT) : FT(rho_ref)
    return ExtrapolationOutflowBoundary{FT}(Int(sponge_width), FT(sigma_sponge), rr, extrapolate_total_B)
end

"""
    InsulatingWallBoundary(; dim=2, n_comp=dim, u_wall=0.0, B_wall=0.0, FT=Float64)
    InsulatingWallBoundary(B_wall; u_wall=nothing, FT=Float64)

No-slip halfway bounce-back fluid wall with prescribed Dirichlet magnetic field `B_wall`
imposed via anti-bounce-back on Dellar's vector distribution `g_k` (electrically insulating
or external-field boundary).
"""
struct InsulatingWallBoundary{C, FT <: AbstractFloat} <: AbstractDomainBC
    u_wall::SVector{C, FT}
    B_wall::SVector{C, FT}
end

"""
    PrescribedBWallBoundary

Alias for [`InsulatingWallBoundary`](@ref) prescribing Dirichlet wall magnetic field `B_wall`.
"""
const PrescribedBWallBoundary = InsulatingWallBoundary

function InsulatingWallBoundary(
        ;
        dim::Integer = 2,
        n_comp::Integer = dim,
        u_wall = nothing,
        B_wall = nothing,
        FT::Type{<:AbstractFloat} = Float64,
    )
    C = Int(n_comp)
    return InsulatingWallBoundary{C, FT}(
        _bc_to_svec(u_wall, Val(C), FT),
        _bc_to_svec(B_wall, Val(C), FT),
    )
end

function InsulatingWallBoundary(
        B_wall::NTuple{C, Real}; u_wall = nothing, FT::Type{<:AbstractFloat} = Float64
    ) where {C}
    return InsulatingWallBoundary{C, FT}(
        _bc_to_svec(u_wall, Val(C), FT),
        SVector{C, FT}(FT.(B_wall)),
    )
end

function InsulatingWallBoundary(
        B_wall::SVector{C, T}; u_wall = nothing, FT::Type{<:AbstractFloat} = T
    ) where {C, T <: Real}
    return InsulatingWallBoundary{C, FT}(
        _bc_to_svec(u_wall, Val(C), FT),
        SVector{C, FT}(B_wall),
    )
end

function InsulatingWallBoundary(
        B_wall::AbstractVector{<:Real}; u_wall = nothing, FT::Type{<:AbstractFloat} = Float64
    )
    C = length(B_wall)
    return InsulatingWallBoundary{C, FT}(
        _bc_to_svec(u_wall, Val(C), FT),
        SVector{C, FT}(FT.(B_wall)),
    )
end

function InsulatingWallBoundary(
        B_wall::Real; u_wall = nothing, n_comp::Integer = 1, FT::Type{<:AbstractFloat} = Float64
    )
    C = Int(n_comp)
    return InsulatingWallBoundary{C, FT}(
        _bc_to_svec(u_wall, Val(C), FT),
        _bc_to_svec(B_wall, Val(C), FT),
    )
end

"""
    ConductingWallBoundary(; dim=2, n_comp=dim, u_wall=0.0, Bn_wall=0.0, FT=Float64)
    ConductingWallBoundary(u_wall; Bn_wall=0.0, FT=Float64)

No-slip halfway bounce-back fluid wall with perfect magnetic conductor conditions:
Dirichlet `B_n = Bn_wall` (anti-bounce-back) and Neumann `∂_n B_t = 0` (specular reflection).
"""
struct ConductingWallBoundary{C, FT <: AbstractFloat} <: AbstractDomainBC
    u_wall::SVector{C, FT}
    Bn_wall::FT
end

function ConductingWallBoundary(
        ;
        dim::Integer = 2,
        n_comp::Integer = dim,
        u_wall = nothing,
        Bn_wall::Real = 0.0,
        FT::Type{<:AbstractFloat} = Float64,
    )
    C = Int(n_comp)
    return ConductingWallBoundary{C, FT}(_bc_to_svec(u_wall, Val(C), FT), FT(Bn_wall))
end

function ConductingWallBoundary(
        u_wall::NTuple{C, Real}; Bn_wall::Real = 0.0, FT::Type{<:AbstractFloat} = Float64
    ) where {C}
    return ConductingWallBoundary{C, FT}(SVector{C, FT}(FT.(u_wall)), FT(Bn_wall))
end

function ConductingWallBoundary(
        u_wall::SVector{C, T}; Bn_wall::Real = 0.0, FT::Type{<:AbstractFloat} = T
    ) where {C, T <: Real}
    return ConductingWallBoundary{C, FT}(SVector{C, FT}(u_wall), FT(Bn_wall))
end

function ConductingWallBoundary(
        u_wall::AbstractVector{<:Real}; Bn_wall::Real = 0.0, FT::Type{<:AbstractFloat} = Float64
    )
    C = length(u_wall)
    return ConductingWallBoundary{C, FT}(SVector{C, FT}(FT.(u_wall)), FT(Bn_wall))
end

function ConductingWallBoundary(
        u_wall::Real; Bn_wall::Real = 0.0, n_comp::Integer = 1, FT::Type{<:AbstractFloat} = Float64
    )
    C = Int(n_comp)
    return ConductingWallBoundary{C, FT}(_bc_to_svec(u_wall, Val(C), FT), FT(Bn_wall))
end

const WallBounceDomainBC = Union{
    BounceBackBoundary,
    ThermalWallBoundary,
    InsulatingWallBoundary,
    ConductingWallBoundary,
}

"""
    DomainBoundaries{D, BCs<:Tuple}

Boundary condition specifications for all `2D` faces of a `D`-dimensional grid, ordered
`(xmin, xmax, [ymin, ymax, [zmin, zmax]])`.
"""
struct DomainBoundaries{D, BCs <: Tuple}
    faces::BCs
end

function Adapt.adapt_structure(to, bcs::DomainBoundaries{D}) where {D}
    faces = Adapt.adapt(to, bcs.faces)
    return DomainBoundaries{D, typeof(faces)}(faces)
end

function DomainBoundaries{D}(faces::NTuple{N2, AbstractDomainBC}) where {D, N2}
    N2 == 2 * D || throw(ArgumentError("Expected $(2 * D) face BCs for D=$D, got $N2"))
    return DomainBoundaries{D, typeof(faces)}(faces)
end

function DomainBoundaries(dim::Integer; faces = nothing)
    D = Int(dim)
    1 <= D <= 3 || throw(ArgumentError("dim must be 1, 2, or 3, got $D"))
    if faces === nothing
        return DomainBoundaries{D}(ntuple(_ -> PeriodicBoundary(), 2 * D))
    end
    return DomainBoundaries{D}(Tuple(faces))
end

@inline function _check_pair(lo, hi, ax::Int)
    if (lo isa PeriodicBoundary) !== (hi isa PeriodicBoundary)
        throw(ArgumentError("Axis $ax must have PeriodicBoundary on both faces or neither"))
    end
    return nothing
end

@inline function _validate_periodic_pairs(bcs::DomainBoundaries{1})
    _check_pair(bcs.faces[1], bcs.faces[2], 1)
    return nothing
end

@inline function _validate_periodic_pairs(bcs::DomainBoundaries{2})
    _check_pair(bcs.faces[1], bcs.faces[2], 1)
    _check_pair(bcs.faces[3], bcs.faces[4], 2)
    return nothing
end

@inline function _validate_periodic_pairs(bcs::DomainBoundaries{3})
    _check_pair(bcs.faces[1], bcs.faces[2], 1)
    _check_pair(bcs.faces[3], bcs.faces[4], 2)
    _check_pair(bcs.faces[5], bcs.faces[6], 3)
    return nothing
end

@inline function _coerce_wall_svec(
        v::SVector{C0, FT0}, ::Val{C}, ::Type{FT}, label::AbstractString
    ) where {C0, FT0, C, FT}
    if C0 == C
        return SVector{C, FT}(v)
    elseif C0 < C
        return SVector{C, FT}(ntuple(a -> a <= C0 ? FT(@inbounds(v[a])) : zero(FT), Val(C)))
    else
        throw(ArgumentError("$label has $C0 components, expected <= C=$C"))
    end
end

# Materialize callable inflow profiles and coerce wall/outflow scalar types to (C, FT)
function _materialize_face(
        bc::BounceBackBoundary{C0, FT0}, ::UniformGrid{D, FT}, ::Int, ::Int, vc::Val{C}, backend
    ) where {C0, FT0, D, FT, C}
    return BounceBackBoundary{C, FT}(_coerce_wall_svec(bc.u_wall, vc, FT, "BounceBackBoundary"))
end

function _materialize_face(
        bc::ThermalWallBoundary{C0, FT0}, ::UniformGrid{D, FT}, ::Int, ::Int, vc::Val{C}, backend
    ) where {C0, FT0, D, FT, C}
    return ThermalWallBoundary{C, FT}(
        _coerce_wall_svec(bc.u_wall, vc, FT, "ThermalWallBoundary"),
        FT(bc.T_wall),
        bc.adiabatic,
    )
end

function _materialize_face(
        bc::InsulatingWallBoundary{C0, FT0}, ::UniformGrid{D, FT}, ::Int, ::Int, vc::Val{C}, backend
    ) where {C0, FT0, D, FT, C}
    return InsulatingWallBoundary{C, FT}(
        _coerce_wall_svec(bc.u_wall, vc, FT, "InsulatingWallBoundary"),
        _coerce_wall_svec(bc.B_wall, vc, FT, "InsulatingWallBoundary"),
    )
end

function _materialize_face(
        bc::ConductingWallBoundary{C0, FT0}, ::UniformGrid{D, FT}, ::Int, ::Int, vc::Val{C}, backend
    ) where {C0, FT0, D, FT, C}
    return ConductingWallBoundary{C, FT}(
        _coerce_wall_svec(bc.u_wall, vc, FT, "ConductingWallBoundary"),
        FT(bc.Bn_wall),
    )
end

function _materialize_face(
        bc::RegularizedOutflowBoundary{FT0}, ::UniformGrid{D, FT}, ::Int, ::Int, ::Val{C}, backend
    ) where {FT0, D, FT, C}
    return RegularizedOutflowBoundary{FT}(FT(bc.rho_out), bc.extrapolate_tangential)
end

function _materialize_face(
        bc::SupersonicInflowBoundary{C0, FT0, Nothing}, ::UniformGrid{D, FT}, ::Int, ::Int, vc::Val{C}, backend
    ) where {C0, FT0, D, FT, C}
    return SupersonicInflowBoundary{C, FT, Nothing}(
        FT(bc.rho_in),
        _coerce_wall_svec(bc.u_in, vc, FT, "SupersonicInflowBoundary"),
        FT(bc.p_in),
        _coerce_wall_svec(bc.B_in, vc, FT, "SupersonicInflowBoundary"),
        FT(bc.psi_in),
        nothing,
    )
end

function _update_inflow_face!(
        buf::InflowFaceBuffer{1, C, FT}, grid::UniformGrid{1, FT}, t::FT, vc::Val{C}, backend
    ) where {C, FT}
    rho, u, p, B, psi = _coerce_inflow_state(buf.profile(SVector{1, FT}(buf.x_fixed), t), vc, FT)
    @inbounds begin
        buf.h_rho[1] = rho
        buf.h_p[1] = p
        buf.h_psi[1] = psi
        for a in 1:C
            buf.h_u[1, a] = u[a]
            buf.h_B[1, a] = B[a]
        end
    end
    if !(backend isa CPU) || buf.dev_view.rho !== buf.h_rho
        copyto!(buf.dev_view.rho, buf.h_rho)
        copyto!(buf.dev_view.u, buf.h_u)
        copyto!(buf.dev_view.p, buf.h_p)
        copyto!(buf.dev_view.B, buf.h_B)
        copyto!(buf.dev_view.psi, buf.h_psi)
    end
    return nothing
end

function _update_inflow_face!(
        buf::InflowFaceBuffer{2, C, FT}, grid::UniformGrid{2, FT}, t::FT, vc::Val{C}, backend
    ) where {C, FT}
    axis = buf.axis
    t_ax = axis == 1 ? 2 : 1
    h = grid.halo
    Nt_tot = grid.N_tot[t_ax]
    xf = buf.x_fixed
    @inbounds for kt in 1:Nt_tot
        xt = cell_coord(grid, t_ax, kt - h)
        coord = axis == 1 ? SVector{2, FT}(xf, xt) : SVector{2, FT}(xt, xf)
        rho, u, p, B, psi = _coerce_inflow_state(buf.profile(coord, t), vc, FT)
        buf.h_rho[kt] = rho
        buf.h_p[kt] = p
        buf.h_psi[kt] = psi
        for a in 1:C
            buf.h_u[kt, a] = u[a]
            buf.h_B[kt, a] = B[a]
        end
    end
    if !(backend isa CPU) || buf.dev_view.rho !== buf.h_rho
        copyto!(buf.dev_view.rho, buf.h_rho)
        copyto!(buf.dev_view.u, buf.h_u)
        copyto!(buf.dev_view.p, buf.h_p)
        copyto!(buf.dev_view.B, buf.h_B)
        copyto!(buf.dev_view.psi, buf.h_psi)
    end
    return nothing
end

function _update_inflow_face!(
        buf::InflowFaceBuffer{3, C, FT}, grid::UniformGrid{3, FT}, t::FT, vc::Val{C}, backend
    ) where {C, FT}
    axis = buf.axis
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    h = grid.halo
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    xf = buf.x_fixed
    @inbounds for k2 in 1:N2_tot, k1 in 1:N1_tot
        c1 = cell_coord(grid, t1, k1 - h)
        c2 = cell_coord(grid, t2, k2 - h)
        coord = if axis == 1
            SVector{3, FT}(xf, c1, c2)
        elseif axis == 2
            SVector{3, FT}(c1, xf, c2)
        else
            SVector{3, FT}(c1, c2, xf)
        end
        rho, u, p, B, psi = _coerce_inflow_state(buf.profile(coord, t), vc, FT)
        buf.h_rho[k1, k2] = rho
        buf.h_p[k1, k2] = p
        buf.h_psi[k1, k2] = psi
        for a in 1:C
            buf.h_u[k1, k2, a] = u[a]
            buf.h_B[k1, k2, a] = B[a]
        end
    end
    if !(backend isa CPU) || buf.dev_view.rho !== buf.h_rho
        copyto!(buf.dev_view.rho, buf.h_rho)
        copyto!(buf.dev_view.u, buf.h_u)
        copyto!(buf.dev_view.p, buf.h_p)
        copyto!(buf.dev_view.B, buf.h_B)
        copyto!(buf.dev_view.psi, buf.h_psi)
    end
    return nothing
end

function _materialize_face(
        bc::SupersonicInflowBoundary{C0, FT0, <:Function},
        grid::UniformGrid{D, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
    ) where {C0, FT0, D, FT, C}
    x_fixed = side == 1 ? grid.bounds[axis][1] : grid.bounds[axis][2]
    s_dims = if D == 1
        (1,)
    elseif D == 2
        t_ax = axis == 1 ? 2 : 1
        (grid.N_tot[t_ax],)
    else
        t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
        (grid.N_tot[t1], grid.N_tot[t2])
    end
    h_rho = zeros(FT, s_dims...)
    h_u = zeros(FT, s_dims..., C)
    h_p = zeros(FT, s_dims...)
    h_B = zeros(FT, s_dims..., C)
    h_psi = zeros(FT, s_dims...)
    if backend isa CPU
        d_rho, d_u, d_p, d_B, d_psi = h_rho, h_u, h_p, h_B, h_psi
    else
        d_rho = KernelAbstractions.zeros(backend, FT, s_dims...)
        d_u = KernelAbstractions.zeros(backend, FT, s_dims..., C)
        d_p = KernelAbstractions.zeros(backend, FT, s_dims...)
        d_B = KernelAbstractions.zeros(backend, FT, s_dims..., C)
        d_psi = KernelAbstractions.zeros(backend, FT, s_dims...)
    end
    dv = InflowDevView{D, C, FT, typeof(d_rho), typeof(d_u)}(d_rho, d_u, d_p, d_B, d_psi)
    buf = InflowFaceBuffer{D, C, FT, typeof(bc.profile), typeof(h_rho), typeof(h_u), typeof(d_rho), typeof(d_u)}(
        bc.profile, h_rho, h_u, h_p, h_B, h_psi, dv, axis, side, x_fixed,
    )
    _update_inflow_face!(buf, grid, zero(FT), vc, backend)
    z = zero(SVector{C, FT})
    return SupersonicInflowBoundary{C, FT, typeof(buf)}(zero(FT), z, zero(FT), z, zero(FT), buf)
end

@inline _update_face_inflow!(::AbstractDomainBC, grid, t, vc, backend) = nothing
@inline _update_face_inflow!(::SupersonicInflowBoundary{C, FT, Nothing}, grid, t, vc, backend) where {C, FT} = nothing
@inline _update_face_inflow!(
    bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer}, grid, t, vc, backend
) where {C, FT} = _update_inflow_face!(bc.profile, grid, t, vc, backend)

"""
    update_inflow_bcs!(bcs::DomainBoundaries{D}, grid::UniformGrid{D, FT}, t::FT, vc::Val{C}, backend)

Evaluate any time-varying [`SupersonicInflowBoundary`](@ref) profiles at simulation time `t`
into pre-allocated host/device face buffers. Compiles to a zero-overhead no-op when all
domain faces are static.
"""
function update_inflow_bcs!(
        bcs::DomainBoundaries{1}, grid::UniformGrid{1, FT}, t::FT, vc::Val{C}, backend
    ) where {FT, C}
    _update_face_inflow!(bcs.faces[1], grid, t, vc, backend)
    _update_face_inflow!(bcs.faces[2], grid, t, vc, backend)
    return nothing
end

function update_inflow_bcs!(
        bcs::DomainBoundaries{2}, grid::UniformGrid{2, FT}, t::FT, vc::Val{C}, backend
    ) where {FT, C}
    _update_face_inflow!(bcs.faces[1], grid, t, vc, backend)
    _update_face_inflow!(bcs.faces[2], grid, t, vc, backend)
    _update_face_inflow!(bcs.faces[3], grid, t, vc, backend)
    _update_face_inflow!(bcs.faces[4], grid, t, vc, backend)
    return nothing
end

function update_inflow_bcs!(
        bcs::DomainBoundaries{3}, grid::UniformGrid{3, FT}, t::FT, vc::Val{C}, backend
    ) where {FT, C}
    _update_face_inflow!(bcs.faces[1], grid, t, vc, backend)
    _update_face_inflow!(bcs.faces[2], grid, t, vc, backend)
    _update_face_inflow!(bcs.faces[3], grid, t, vc, backend)
    _update_face_inflow!(bcs.faces[4], grid, t, vc, backend)
    _update_face_inflow!(bcs.faces[5], grid, t, vc, backend)
    _update_face_inflow!(bcs.faces[6], grid, t, vc, backend)
    return nothing
end

function _materialize_face(
        bc::ExtrapolationOutflowBoundary{FT0}, ::UniformGrid{D, FT}, ::Int, ::Int, ::Val{C}, backend
    ) where {FT0, D, FT, C}
    return ExtrapolationOutflowBoundary{FT}(bc.sponge_width, FT(bc.sigma_sponge), FT(bc.rho_ref), bc.extrapolate_total_B)
end

function _materialize_face(
        bc::RegularizedInflowBoundary{SVector{C0, FT0}}, ::UniformGrid{D, FT}, ::Int, ::Int, vc::Val{C}, backend
    ) where {C0, FT0, D, FT, C}
    return RegularizedInflowBoundary{SVector{C, FT}}(
        _coerce_wall_svec(bc.profile, vc, FT, "RegularizedInflowBoundary"),
    )
end

function _materialize_face(
        bc::RegularizedInflowBoundary{<:Function}, grid::UniformGrid{1, FT}, axis::Int, side::Int, ::Val{C}, backend
    ) where {FT, C}
    x_wall = side == 1 ? grid.bounds[1][1] : grid.bounds[1][2]
    raw = bc.profile(SVector{1, FT}(x_wall))
    u_vec = raw isa Real ? SVector{C, FT}(ntuple(a -> a == 1 ? FT(raw) : zero(FT), Val(C))) :
        SVector{C, FT}(FT.(raw))
    return RegularizedInflowBoundary{SVector{C, FT}}(u_vec)
end

function _materialize_face(
        bc::RegularizedInflowBoundary{<:Function}, grid::UniformGrid{2, FT}, axis::Int, side::Int, ::Val{C}, backend
    ) where {FT, C}
    t_axis = axis == 1 ? 2 : 1
    N_t = grid.N[t_axis]
    prof_host = zeros(FT, N_t, C)
    x_fixed = side == 1 ? grid.bounds[axis][1] + FT(0.5) * grid.dx : grid.bounds[axis][2] - FT(0.5) * grid.dx
    for kt in 1:N_t
        xt = cell_coord(grid, t_axis, kt)
        coord = axis == 1 ? SVector{2, FT}(x_fixed, xt) : SVector{2, FT}(xt, x_fixed)
        raw = bc.profile(coord)
        u_vec = raw isa Real ? SVector{C, FT}(ntuple(a -> a == 1 ? FT(raw) : zero(FT), Val(C))) :
            SVector{C, FT}(FT.(raw))
        @inbounds for a in 1:C
            prof_host[kt, a] = u_vec[a]
        end
    end
    prof_dev = KernelAbstractions.zeros(backend, FT, N_t, C)
    copyto!(prof_dev, prof_host)
    return RegularizedInflowBoundary{typeof(prof_dev)}(prof_dev)
end

function _materialize_face(
        bc::RegularizedInflowBoundary{<:Function}, grid::UniformGrid{3, FT}, axis::Int, side::Int, ::Val{C}, backend
    ) where {FT, C}
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    prof_host = zeros(FT, N1, N2, C)
    x_fixed = side == 1 ? grid.bounds[axis][1] + FT(0.5) * grid.dx : grid.bounds[axis][2] - FT(0.5) * grid.dx
    for j2 in 1:N2, j1 in 1:N1
        c1, c2 = cell_coord(grid, t1, j1), cell_coord(grid, t2, j2)
        coord = if axis == 1
            SVector{3, FT}(x_fixed, c1, c2)
        elseif axis == 2
            SVector{3, FT}(c1, x_fixed, c2)
        else
            SVector{3, FT}(c1, c2, x_fixed)
        end
        raw = bc.profile(coord)
        u_vec = raw isa Real ? SVector{C, FT}(ntuple(a -> a == 1 ? FT(raw) : zero(FT), Val(C))) :
            SVector{C, FT}(FT.(raw))
        @inbounds for a in 1:C
            prof_host[j1, j2, a] = u_vec[a]
        end
    end
    prof_dev = KernelAbstractions.zeros(backend, FT, N1, N2, C)
    copyto!(prof_dev, prof_host)
    return RegularizedInflowBoundary{typeof(prof_dev)}(prof_dev)
end

_materialize_face(
    bc::Union{PeriodicBoundary, FreeSlipBoundary, InternalRankBoundary},
    ::UniformGrid, ::Int, ::Int, ::Val, ::Any,
) = bc

"""
    materialize_bcs(bcs::DomainBoundaries{D}, grid::UniformGrid{D, FT}, vc::Val{C}, backend)

Validate `bcs` and materialize any callable inflow profiles or wall velocity types onto `backend`.
"""
function materialize_bcs(
        bcs::DomainBoundaries{D}, grid::UniformGrid{D, FT}, vc::Val{C}, backend
    ) where {D, FT, C}
    _validate_periodic_pairs(bcs)
    faces = ntuple(2 * D) do f
        axis = (f + 1) ÷ 2
        side = isodd(f) ? 1 : 2
        _materialize_face(bcs.faces[f], grid, axis, side, vc, backend)
    end
    return DomainBoundaries{D}(faces)
end
