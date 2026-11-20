module Boundaries

using Adapt: Adapt, @adapt_structure
using KernelAbstractions: @Const, @index, @kernel, CPU, KernelAbstractions, synchronize
using StaticArrays: SMatrix, SVector
using ..CompressibleConfig: CompressibleParams
using ..Equilibrium:
    compute_energy_flux_and_tensor,
    compute_stress_deviator,
    compute_transverse_flux,
    equilibrium_energy,
    equilibrium_hydro,
    equilibrium_magnetic,
    equilibrium_transverse,
    equilibrium_vectorial,
    hermite3_compressible_equilibrium_term,
    vectorial_state_and_flux,
    vectorial_total_energy
using ..Grids: UniformGrid, cell_coord
using ..LatticeGLM: equilibrium_magnetic_glm
using ..Lattices: VelocitySet, hermite2
using ..TimerUtils: @_cpu_batch, @_fma

export AbstractDomainBC,
    PeriodicBoundary,
    InternalRankBoundary,
    BounceBackBoundary,
    ThermalWallBoundary,
    FreeSlipBoundary,
    RegularizedInflowBoundary,
    RegularizedOutflowBoundary,
    SupersonicInflowBoundary,
    ExtrapolationOutflowBoundary,
    InsulatingWallBoundary,
    PrescribedBWallBoundary,
    ConductingWallBoundary,
    DomainBoundaries,
    materialize_bcs,
    update_inflow_bcs!,
    apply_population_bcs!,
    apply_compressible_population_bcs!,
    apply_transverse_bcs!,
    apply_magnetic_bcs!,
    apply_energy_bcs!,
    apply_velocity_bcs!,
    apply_magnetic_field_bcs!,
    apply_compressible_macro_bcs!,
    apply_vectorial_hydro_bcs!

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

"""
    ExtrapolationOutflowBoundary(; sponge_width=0, sigma_sponge=0.0, FT=Float64)

Zero-gradient extrapolation boundary across all ghost layers on open outflow faces.
"""
struct ExtrapolationOutflowBoundary{FT <: AbstractFloat} <: AbstractDomainBC
    sponge_width::Int
    sigma_sponge::FT
end

function ExtrapolationOutflowBoundary(;
        sponge_width::Integer = 0, sigma_sponge::Real = 0.0, FT::Type{<:AbstractFloat} = Float64
    )
    return ExtrapolationOutflowBoundary{FT}(Int(sponge_width), FT(sigma_sponge))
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
    return ExtrapolationOutflowBoundary{FT}(bc.sponge_width, FT(bc.sigma_sponge))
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

# ------------------------------------------------------------------------------
# Specular reflection lookup for FreeSlipBoundary
# ------------------------------------------------------------------------------
function _specular_map(lat::VelocitySet{D, Q, FT}, axis::Int) where {D, Q, FT}
    return SVector{Q, Int}(
        ntuple(Val(Q)) do q
            found = 1
            for j in 1:Q
                ok = true
                for d in 1:D
                    expected = d == axis ? -lat.c[d, q] : lat.c[d, q]
                    if lat.c[d, j] != expected
                        ok = false
                        break
                    end
                end
                if ok
                    found = j
                    break
                end
            end
            found
        end,
    )
end

# ------------------------------------------------------------------------------
# Periodic ghost halo fill via Plimpton sequential sweep
# ------------------------------------------------------------------------------
function _periodic_fill_axis1_cpu!(arr::Array{FT}, grid::UniformGrid{1, FT}, Q::Int) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    @inbounds for q in 1:Q, g in 1:h
        arr[g, q] = arr[g + Nx, q]
        arr[h + Nx + g, q] = arr[h + g, q]
    end
    return nothing
end

function _periodic_fill_axis1_cpu!(arr::Array{FT}, grid::UniformGrid{2, FT}, Q::Int) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    Ny_tot = grid.N_tot[2]
    @_cpu_batch for iy in 1:Ny_tot
        @inbounds for q in 1:Q, g in 1:h
            arr[g, iy, q] = arr[g + Nx, iy, q]
            arr[h + Nx + g, iy, q] = arr[h + g, iy, q]
        end
    end
    return nothing
end

function _periodic_fill_axis2_cpu!(arr::Array{FT}, grid::UniformGrid{2, FT}, Q::Int) where {FT}
    h = grid.halo
    Nx_tot = grid.N_tot[1]
    Ny = grid.N[2]
    @_cpu_batch for ix in 1:Nx_tot
        @inbounds for q in 1:Q, g in 1:h
            arr[ix, g, q] = arr[ix, g + Ny, q]
            arr[ix, h + Ny + g, q] = arr[ix, h + g, q]
        end
    end
    return nothing
end

function _periodic_fill_axis1_cpu!(arr::Array{FT}, grid::UniformGrid{3, FT}, Q::Int) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    Ny_tot = grid.N_tot[2]
    Nz_tot = grid.N_tot[3]
    @_cpu_batch for iz in 1:Nz_tot
        @inbounds for q in 1:Q, iy in 1:Ny_tot, g in 1:h
            arr[g, iy, iz, q] = arr[g + Nx, iy, iz, q]
            arr[h + Nx + g, iy, iz, q] = arr[h + g, iy, iz, q]
        end
    end
    return nothing
end

function _periodic_fill_axis2_cpu!(arr::Array{FT}, grid::UniformGrid{3, FT}, Q::Int) where {FT}
    h = grid.halo
    Nx_tot = grid.N_tot[1]
    Ny = grid.N[2]
    Nz_tot = grid.N_tot[3]
    @_cpu_batch for iz in 1:Nz_tot
        @inbounds for q in 1:Q, g in 1:h, ix in 1:Nx_tot
            arr[ix, g, iz, q] = arr[ix, g + Ny, iz, q]
            arr[ix, h + Ny + g, iz, q] = arr[ix, h + g, iz, q]
        end
    end
    return nothing
end

function _periodic_fill_axis3_cpu!(arr::Array{FT}, grid::UniformGrid{3, FT}, Q::Int) where {FT}
    h = grid.halo
    Nx_tot = grid.N_tot[1]
    Ny_tot = grid.N_tot[2]
    Nz = grid.N[3]
    @_cpu_batch for iy in 1:Ny_tot
        @inbounds for q in 1:Q, g in 1:h, ix in 1:Nx_tot
            arr[ix, iy, g, q] = arr[ix, iy, g + Nz, q]
            arr[ix, iy, h + Nz + g, q] = arr[ix, iy, h + g, q]
        end
    end
    return nothing
end

@kernel function _periodic_axis1_1d_kernel!(arr, h::Int, Nx::Int, Q::Int)
    g = @index(Global, Linear)
    @inbounds for q in 1:Q
        arr[g, q] = arr[g + Nx, q]
        arr[h + Nx + g, q] = arr[h + g, q]
    end
end

@kernel function _periodic_axis1_2d_kernel!(arr, h::Int, Nx::Int, Q::Int)
    g, iy = @index(Global, NTuple)
    @inbounds for q in 1:Q
        arr[g, iy, q] = arr[g + Nx, iy, q]
        arr[h + Nx + g, iy, q] = arr[h + g, iy, q]
    end
end

@kernel function _periodic_axis2_2d_kernel!(arr, h::Int, Ny::Int, Q::Int)
    ix, g = @index(Global, NTuple)
    @inbounds for q in 1:Q
        arr[ix, g, q] = arr[ix, g + Ny, q]
        arr[ix, h + Ny + g, q] = arr[ix, h + g, q]
    end
end

@kernel function _periodic_axis1_3d_kernel!(arr, h::Int, Nx::Int, Q::Int)
    g, iy, iz = @index(Global, NTuple)
    @inbounds for q in 1:Q
        arr[g, iy, iz, q] = arr[g + Nx, iy, iz, q]
        arr[h + Nx + g, iy, iz, q] = arr[h + g, iy, iz, q]
    end
end

@kernel function _periodic_axis2_3d_kernel!(arr, h::Int, Ny::Int, Q::Int)
    ix, g, iz = @index(Global, NTuple)
    @inbounds for q in 1:Q
        arr[ix, g, iz, q] = arr[ix, g + Ny, iz, q]
        arr[ix, h + Ny + g, iz, q] = arr[ix, h + g, iz, q]
    end
end

@kernel function _periodic_axis3_3d_kernel!(arr, h::Int, Nz::Int, Q::Int)
    ix, iy, g = @index(Global, NTuple)
    @inbounds for q in 1:Q
        arr[ix, iy, g, q] = arr[ix, iy, g + Nz, q]
        arr[ix, iy, h + Nz + g, q] = arr[ix, iy, h + g, q]
    end
end

function _apply_periodic_sweep!(
        arr::AbstractArray{FT}, grid::UniformGrid{1, FT}, Q::Int, backend, use_ka::Bool
    ) where {FT}
    if !use_ka && backend isa CPU && arr isa Array
        _periodic_fill_axis1_cpu!(arr, grid, Q)
    else
        k1 = _periodic_axis1_1d_kernel!(backend)
        k1(arr, grid.halo, grid.N[1], Q; ndrange = (grid.halo,))
    end
    return nothing
end

function _apply_periodic_sweep!(
        arr::AbstractArray{FT}, grid::UniformGrid{2, FT}, Q::Int, backend, use_ka::Bool;
        per_x::Bool = true, per_y::Bool = true,
    ) where {FT}
    if !use_ka && backend isa CPU && arr isa Array
        per_x && _periodic_fill_axis1_cpu!(arr, grid, Q)
        per_y && _periodic_fill_axis2_cpu!(arr, grid, Q)
    else
        if per_x
            k1 = _periodic_axis1_2d_kernel!(backend)
            k1(arr, grid.halo, grid.N[1], Q; ndrange = (grid.halo, grid.N_tot[2]))
        end
        if per_y
            k2 = _periodic_axis2_2d_kernel!(backend)
            k2(arr, grid.halo, grid.N[2], Q; ndrange = (grid.N_tot[1], grid.halo))
        end
    end
    return nothing
end

function _apply_periodic_sweep!(
        arr::AbstractArray{FT}, grid::UniformGrid{3, FT}, Q::Int, backend, use_ka::Bool;
        per_x::Bool = true, per_y::Bool = true, per_z::Bool = true,
    ) where {FT}
    if !use_ka && backend isa CPU && arr isa Array
        per_x && _periodic_fill_axis1_cpu!(arr, grid, Q)
        per_y && _periodic_fill_axis2_cpu!(arr, grid, Q)
        per_z && _periodic_fill_axis3_cpu!(arr, grid, Q)
    else
        if per_x
            k1 = _periodic_axis1_3d_kernel!(backend)
            k1(arr, grid.halo, grid.N[1], Q; ndrange = (grid.halo, grid.N_tot[2], grid.N_tot[3]))
        end
        if per_y
            k2 = _periodic_axis2_3d_kernel!(backend)
            k2(arr, grid.halo, grid.N[2], Q; ndrange = (grid.N_tot[1], grid.halo, grid.N_tot[3]))
        end
        if per_z
            k3 = _periodic_axis3_3d_kernel!(backend)
            k3(arr, grid.halo, grid.N[3], Q; ndrange = (grid.N_tot[1], grid.N_tot[2], grid.halo))
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Halfway Bounce-Back & Free-Slip cell helpers (unified over D ∈ {1, 2, 3})
# ------------------------------------------------------------------------------
@inline function _make_ci_2d(axis::Int, k_b::Int, kt::Int)
    return axis == 1 ? CartesianIndex(k_b, kt) : CartesianIndex(kt, k_b)
end

@inline function _make_ci_3d(axis::Int, k_b::Int, k1::Int, k2::Int)
    if axis == 1
        return CartesianIndex(k_b, k1, k2)
    elseif axis == 2
        return CartesianIndex(k1, k_b, k2)
    else
        return CartesianIndex(k1, k2, k_b)
    end
end

@inline function _shift_ci(I::CartesianIndex{1}, lat::VelocitySet{1}, q::Int)
    return @inbounds CartesianIndex(I[1] - lat.c[1, q])
end
@inline function _shift_ci(I::CartesianIndex{2}, lat::VelocitySet{2}, q::Int)
    return @inbounds CartesianIndex(I[1] - lat.c[1, q], I[2] - lat.c[2, q])
end
@inline function _shift_ci(I::CartesianIndex{3}, lat::VelocitySet{3}, q::Int)
    return @inbounds CartesianIndex(I[1] - lat.c[1, q], I[2] - lat.c[2, q], I[3] - lat.c[3, q])
end

@inline function _shift_tan_ci(I::CartesianIndex{1}, ::VelocitySet{1}, ::Int, ::Int)
    return I
end
@inline function _shift_tan_ci(I::CartesianIndex{2}, lat::VelocitySet{2}, axis::Int, q::Int)
    @inbounds return axis == 1 ? CartesianIndex(I[1], I[2] - lat.c[2, q]) :
        CartesianIndex(I[1] - lat.c[1, q], I[2])
end
@inline function _shift_tan_ci(I::CartesianIndex{3}, lat::VelocitySet{3}, axis::Int, q::Int)
    @inbounds if axis == 1
        return CartesianIndex(I[1], I[2] - lat.c[2, q], I[3] - lat.c[3, q])
    elseif axis == 2
        return CartesianIndex(I[1] - lat.c[1, q], I[2], I[3] - lat.c[3, q])
    else
        return CartesianIndex(I[1] - lat.c[1, q], I[2] - lat.c[2, q], I[3])
    end
end

@inline _get_pop(arr, I::CartesianIndex{1}, q::Int) = @inbounds arr[I[1], q]
@inline _get_pop(arr, I::CartesianIndex{2}, q::Int) = @inbounds arr[I[1], I[2], q]
@inline _get_pop(arr, I::CartesianIndex{3}, q::Int) = @inbounds arr[I[1], I[2], I[3], q]

@inline _set_pop!(arr, I::CartesianIndex{1}, q::Int, v) = (@inbounds arr[I[1], q] = v; nothing)
@inline _set_pop!(arr, I::CartesianIndex{2}, q::Int, v) = (@inbounds arr[I[1], I[2], q] = v; nothing)
@inline _set_pop!(arr, I::CartesianIndex{3}, q::Int, v) = (@inbounds arr[I[1], I[2], I[3], q] = v; nothing)

@inline _get_rho(arr, I::CartesianIndex{1}) = @inbounds arr[I[1]]
@inline _get_rho(arr, I::CartesianIndex{2}) = @inbounds arr[I[1], I[2]]
@inline _get_rho(arr, I::CartesianIndex{3}) = @inbounds arr[I[1], I[2], I[3]]

@inline function _cell_bounce_back!(
        pop_src,
        rho_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        u_wall::SVector{C, FT},
        axis::Int,
        inward_sign::Int,
    ) where {D, Q, C, FT}
    rho_b = _get_rho(rho_arr, I_b)
    pref = FT(2) * rho_b * lat.inv_cs2
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            I_g = _shift_ci(I_b, lat, q)
            oq = lat.opp[q]
            c_dot_u = zero(FT)
            for d in 1:D
                c_dot_u = @_fma(FT(lat.c[d, q]), u_wall[d], c_dot_u)
            end
            val = _get_pop(pop_src, I_b, oq) + pref * lat.w[q] * c_dot_u
            _set_pop!(pop_src, I_g, q, val)
        end
    end
    return nothing
end

@inline function _cell_free_slip!(
        pop_src,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        axis::Int,
        inward_sign::Int,
    ) where {D, Q, FT}
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            I_g = _shift_ci(I_b, lat, q)
            I_tan = _shift_tan_ci(I_b, lat, axis, q)
            qr = refl[q]
            _set_pop!(pop_src, I_g, q, _get_pop(pop_src, I_tan, qr))
        end
    end
    return nothing
end

@inline function _direct_free_slip_cell!(
        pop_src,
        I_g::CartesianIndex{D},
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        axis::Int,
        inward_sign::Int,
    ) where {D, Q, FT}
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            _set_pop!(pop_src, I_g, q, _get_pop(pop_src, I_b, refl[q]))
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Regularized Inflow / Outflow ghost-slot reconstruction (Latt & Chopard 2008)
# ------------------------------------------------------------------------------
@inline _read_profile_2d(prof, kt::Int, ::Val{C}) where {C} =
    SVector{C, eltype(prof)}(ntuple(a -> @inbounds(prof[kt, a]), Val(C)))
@inline _read_profile_3d(prof, k1::Int, k2::Int, ::Val{C}) where {C} =
    SVector{C, eltype(prof)}(ntuple(a -> @inbounds(prof[k1, k2, a]), Val(C)))

@inline function _inflow_vec(prof::SVector{C, FT}, ::Int, ::Int, ::Val{C}, ::Type{FT}) where {C, FT}
    return prof
end
@inline function _inflow_vec(prof::AbstractArray{FT, 2}, k1::Int, ::Int, vc::Val{C}, ::Type{FT}) where {C, FT}
    return _read_profile_2d(prof, k1, vc)
end
@inline function _inflow_vec(prof::AbstractArray{FT, 3}, k1::Int, k2::Int, vc::Val{C}, ::Type{FT}) where {C, FT}
    return _read_profile_3d(prof, k1, k2, vc)
end

@inline function _adj_interior_ci(I::CartesianIndex{1}, ::Int, s::Int)
    return CartesianIndex(I[1] + s)
end
@inline function _adj_interior_ci(I::CartesianIndex{2}, axis::Int, s::Int)
    return axis == 1 ? CartesianIndex(I[1] + s, I[2]) : CartesianIndex(I[1], I[2] + s)
end
@inline function _adj_interior_ci(I::CartesianIndex{3}, axis::Int, s::Int)
    if axis == 1
        return CartesianIndex(I[1] + s, I[2], I[3])
    elseif axis == 2
        return CartesianIndex(I[1], I[2] + s, I[3])
    else
        return CartesianIndex(I[1], I[2], I[3] + s)
    end
end

@inline function _read_u_vec(u_arr, I::CartesianIndex{1}, ::Val{C}) where {C}
    return SVector{C, eltype(u_arr)}(ntuple(a -> @inbounds(u_arr[I[1], a]), Val(C)))
end
@inline function _read_u_vec(u_arr, I::CartesianIndex{2}, ::Val{C}) where {C}
    return SVector{C, eltype(u_arr)}(ntuple(a -> @inbounds(u_arr[I[1], I[2], a]), Val(C)))
end
@inline function _read_u_vec(u_arr, I::CartesianIndex{3}, ::Val{C}) where {C}
    return SVector{C, eltype(u_arr)}(ntuple(a -> @inbounds(u_arr[I[1], I[2], I[3], a]), Val(C)))
end

@inline function _cell_regularized_bc!(
        pop_src,
        u_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        spec,
        axis::Int,
        inward_sign::Int,
        t1::Int,
        t2::Int,
        vc::Val{C},
    ) where {D, Q, C, FT}
    # Pull known incoming/tangential populations at I_b (where c_{q, axis} * inward_sign <= 0)
    f_known = SVector{Q, FT}(
        ntuple(Val(Q)) do q
            if lat.c[axis, q] * inward_sign <= 0
                _get_pop(pop_src, _shift_ci(I_b, lat, q), q)
            else
                zero(FT)
            end
        end,
    )

    s0 = zero(FT)
    sm = zero(FT)
    @inbounds for q in 1:Q
        m = lat.c[axis, q] * inward_sign
        if m == 0
            s0 += f_known[q]
        elseif m < 0
            sm += f_known[q]
        end
    end

    rho_b, u_b = if spec isa RegularizedOutflowBoundary
        rho_out = spec.rho_out
        u_n_inward = one(FT) - (s0 + FT(2) * sm) / rho_out
        u_n_out = FT(inward_sign) * u_n_inward
        u_adj = spec.extrapolate_tangential ? _read_u_vec(u_arr, _adj_interior_ci(I_b, axis, inward_sign), vc) :
            zero(SVector{C, FT})
        u_vec = SVector{C, FT}(ntuple(a -> a == axis ? u_n_out : @inbounds(u_adj[a]), Val(C)))
        (rho_out, u_vec)
    else
        u_w = _inflow_vec(spec, t1, t2, vc, FT)
        @inbounds u_n_in = FT(inward_sign) * u_w[axis]
        rho_in = (s0 + FT(2) * sm) / (one(FT) - u_n_in)
        (rho_in, u_w)
    end

    z_vec = zero(SVector{C, FT})
    pi_dev = compute_stress_deviator(
        rho_b, u_b, rho_b * lat.cs2, z_vec, z_vec, one(FT), lat.cs2, Val(D), Val(false), Val(false)
    )
    f_eq = SVector{Q, FT}(
        ntuple(q -> equilibrium_hydro(lat, q, rho_b, u_b, pi_dev, Val(false)), Val(Q)),
    )

    # Bounce-back of non-equilibrium for unknown directions -> full off-equilibrium stress Π^{(1)}
    f_neq = SVector{Q, FT}(
        ntuple(Val(Q)) do q
            @inbounds if lat.c[axis, q] * inward_sign <= 0
                f_known[q] - f_eq[q]
            else
                oq = lat.opp[q]
                f_known[oq] - f_eq[oq]
            end
        end,
    )

    pi1 = SMatrix{D, D, FT, D * D}(
        ntuple(Val(D * D)) do idx
            α = mod1(idx, D)
            β = fld1(idx, D)
            acc = zero(FT)
            @inbounds for q in 1:Q
                acc = @_fma(FT(lat.c[α, q] * lat.c[β, q]), f_neq[q], acc)
            end
            acc
        end,
    )

    inv_cs4 = lat.inv_cs4
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            h2_sum = zero(FT)
            for α in 1:D, β in 1:D
                h2_sum = @_fma(pi1[α, β], hermite2(lat, q, α, β), h2_sum)
            end
            f_reg = @_fma(lat.w[q] * FT(0.5) * inv_cs4, h2_sum, f_eq[q])
            I_g = _shift_ci(I_b, lat, q)
            _set_pop!(pop_src, I_g, q, f_reg)
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Dispatch non-periodic population face BCs (CPU Polyester & KA)
# ------------------------------------------------------------------------------
@kernel function _bb_face_2d_kernel!(
        pop_src, @Const(rho_arr), lat::VelocitySet{2, Q, FT}, u_wall::SVector{C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Q, C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_bounce_back!(pop_src, rho_arr, I_b, lat, u_wall, axis, inward_sign)
end

@kernel function _bb_face_3d_kernel!(
        pop_src, @Const(rho_arr), lat::VelocitySet{3, Q, FT}, u_wall::SVector{C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
    _cell_bounce_back!(pop_src, rho_arr, I_b, lat, u_wall, axis, inward_sign)
end

@kernel function _fs_face_2d_kernel!(
        pop_src, lat::VelocitySet{2, Q, FT}, refl::SVector{Q, Int},
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Q, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _direct_free_slip_cell!(pop_src, _make_ci_2d(axis, k_g, kt), _make_ci_2d(axis, k_b, kt), lat, refl, axis, inward_sign)
end

@kernel function _fs_face_3d_kernel!(
        pop_src, lat::VelocitySet{3, Q, FT}, refl::SVector{Q, Int},
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Q, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _direct_free_slip_cell!(pop_src, _make_ci_3d(axis, k_g, k1, k2), _make_ci_3d(axis, k_b, k1, k2), lat, refl, axis, inward_sign)
end

@kernel function _reg_arr_face_2d_kernel!(
        pop_src, @Const(u_arr), lat::VelocitySet{2, Q, FT}, @Const(prof),
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, FT, C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_regularized_bc!(pop_src, u_arr, I_b, lat, prof, axis, inward_sign, kt, 1, vc)
end

@kernel function _reg_arr_face_3d_kernel!(
        pop_src, @Const(u_arr), lat::VelocitySet{3, Q, FT}, @Const(prof),
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, FT, C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
    _cell_regularized_bc!(pop_src, u_arr, I_b, lat, prof, axis, inward_sign, k1, k2, vc)
end

@kernel function _reg_const_face_2d_kernel!(
        pop_src, @Const(u_arr), lat::VelocitySet{2, Q, FT}, spec,
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, FT, C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_regularized_bc!(pop_src, u_arr, I_b, lat, spec, axis, inward_sign, kt, 1, vc)
end

@kernel function _reg_const_face_3d_kernel!(
        pop_src, @Const(u_arr), lat::VelocitySet{3, Q, FT}, spec,
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, FT, C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
    _cell_regularized_bc!(pop_src, u_arr, I_b, lat, spec, axis, inward_sign, k1, k2, vc)
end

function _apply_face_pop_bc!(
        ::PeriodicBoundary, pop_src, rho_arr, u_arr, grid, lat, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {C}
    return nothing
end
@inline function _apply_face_pop_bc!(
        ::InternalRankBoundary, pop_src, rho_arr, u_arr, grid, lat,
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C}
    return nothing
end

@kernel function _bb_face_1d_kernel!(
        pop_src, @Const(rho_arr), lat::VelocitySet{1, Q, FT}, u_wall::SVector{C, FT},
        k_b::Int, inward_sign::Int
    ) where {Q, C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_bounce_back!(pop_src, rho_arr, CartesianIndex(k_b), lat, u_wall, 1, inward_sign)
    end
end

function _apply_face_pop_bc!(
        bc::WallBounceDomainBC,
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    if !use_ka && backend isa CPU && pop_src isa Array
        _cell_bounce_back!(pop_src, rho_arr, CartesianIndex(k_b), lat, bc.u_wall, 1, inward)
    else
        k = _bb_face_1d_kernel!(backend)
        k(pop_src, rho_arr, lat, bc.u_wall, k_b, inward; ndrange = (1,))
    end
    return nothing
end

function _apply_face_pop_bc!(
        bc::WallBounceDomainBC,
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    u_w = bc.u_wall
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(axis, k_b, h + kt)
            _cell_bounce_back!(pop_src, rho_arr, I_b, lat, u_w, axis, inward)
        end
    else
        k = _bb_face_2d_kernel!(backend)
        k(pop_src, rho_arr, lat, u_w, h, N_ax, axis, side, inward; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_pop_bc!(
        bc::WallBounceDomainBC,
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    u_w = bc.u_wall
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
            _cell_bounce_back!(pop_src, rho_arr, I_b, lat, u_w, axis, inward)
        end
    else
        k = _bb_face_3d_kernel!(backend)
        k(pop_src, rho_arr, lat, u_w, h, N_ax, axis, side, inward; ndrange = (N1, N2))
    end
    return nothing
end

@kernel function _fs_face_1d_kernel!(
        pop_src, lat::VelocitySet{1, Q, FT}, refl::SVector{Q, Int}, k_b::Int, inward_sign::Int
    ) where {Q, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_free_slip!(pop_src, CartesianIndex(k_b), lat, refl, 1, inward_sign)
    end
end

function _apply_face_pop_bc!(
        ::FreeSlipBoundary,
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, 1)
    if !use_ka && backend isa CPU && pop_src isa Array
        _cell_free_slip!(pop_src, CartesianIndex(k_b), lat, refl, 1, inward)
    else
        k = _fs_face_1d_kernel!(backend)
        k(pop_src, lat, refl, k_b, inward; ndrange = (1,))
    end
    return nothing
end

function _apply_face_pop_bc!(
        ::FreeSlipBoundary,
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, axis)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            _direct_free_slip_cell!(
                pop_src, _make_ci_2d(axis, k_g, kt), _make_ci_2d(axis, k_b, kt), lat, refl, axis, inward,
            )
        end
    else
        k = _fs_face_2d_kernel!(backend)
        k(pop_src, lat, refl, h, N_ax, axis, side, inward; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_pop_bc!(
        ::FreeSlipBoundary,
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, axis)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            _direct_free_slip_cell!(
                pop_src, _make_ci_3d(axis, k_g, k1, k2), _make_ci_3d(axis, k_b, k1, k2), lat, refl, axis, inward,
            )
        end
    else
        k = _fs_face_3d_kernel!(backend)
        k(pop_src, lat, refl, h, N_ax, axis, side, inward; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@inline _pop_reg_spec(bc::RegularizedInflowBoundary) = bc.profile
@inline _pop_reg_spec(bc::RegularizedOutflowBoundary) = bc

@kernel function _reg_face_1d_kernel!(
        pop_src, @Const(u_arr), lat::VelocitySet{1, Q, FT}, spec, k_b::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, FT, C}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_regularized_bc!(pop_src, u_arr, CartesianIndex(k_b), lat, spec, 1, inward_sign, 1, 1, vc)
    end
end

function _apply_face_pop_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    spec = _pop_reg_spec(bc)
    if !use_ka && backend isa CPU && pop_src isa Array
        _cell_regularized_bc!(pop_src, u_arr, CartesianIndex(k_b), lat, spec, 1, inward, 1, 1, vc)
    else
        k = _reg_face_1d_kernel!(backend)
        k(pop_src, u_arr, lat, spec, k_b, inward, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_pop_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    spec = _pop_reg_spec(bc)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(axis, k_b, h + kt)
            _cell_regularized_bc!(pop_src, u_arr, I_b, lat, spec, axis, inward, kt, 1, vc)
        end
    else
        k = spec isa AbstractArray ? _reg_arr_face_2d_kernel!(backend) : _reg_const_face_2d_kernel!(backend)
        k(pop_src, u_arr, lat, spec, h, N_ax, axis, side, inward, vc; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_pop_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    spec = _pop_reg_spec(bc)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
            _cell_regularized_bc!(pop_src, u_arr, I_b, lat, spec, axis, inward, k1, k2, vc)
        end
    else
        k = spec isa AbstractArray ? _reg_arr_face_3d_kernel!(backend) : _reg_const_face_3d_kernel!(backend)
        k(pop_src, u_arr, lat, spec, h, N_ax, axis, side, inward, vc; ndrange = (N1, N2))
    end
    return nothing
end

@inline _apply_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary}, pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka
) = _apply_face_pop_bc!(bc, pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka)
@inline _apply_wall_only!(::AbstractDomainBC, pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka) = nothing

@inline _apply_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        SupersonicInflowBoundary,
        ExtrapolationOutflowBoundary,
    },
    pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka
) = _apply_face_pop_bc!(bc, pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka)
@inline _apply_open_only!(::AbstractDomainBC, pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka) = nothing

"""
    apply_population_bcs!(pop_src, rho_arr, u_arr, grid, lat, bcs, vc, backend; use_ka=false)

Fill ghost halos of post-collision population array `pop_src` for periodic, wall, and open
domain faces (running periodic sweeps first, then bounce-back/free-slip walls, then
regularized open faces).
"""
function apply_population_bcs!(
        pop_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        bcs::DomainBoundaries{1},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(pop_src, grid, Q, backend, use_ka)
    else
        _apply_face_pop_bc!(bcs.faces[1], pop_src, rho_arr, u_arr, grid, lat, 1, 1, vc, backend, use_ka)
        _apply_face_pop_bc!(bcs.faces[2], pop_src, rho_arr, u_arr, grid, lat, 1, 2, vc, backend, use_ka)
    end
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_population_bcs!(
        pop_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        bcs::DomainBoundaries{2},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(pop_src, grid, Q, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    # Unroll heterogeneous tuple faces literally for 0 B type-stable dispatch
    _apply_wall_only!(bcs.faces[1], pop_src, rho_arr, u_arr, grid, lat, 1, 1, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[2], pop_src, rho_arr, u_arr, grid, lat, 1, 2, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[3], pop_src, rho_arr, u_arr, grid, lat, 2, 1, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[4], pop_src, rho_arr, u_arr, grid, lat, 2, 2, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[1], pop_src, rho_arr, u_arr, grid, lat, 1, 1, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[2], pop_src, rho_arr, u_arr, grid, lat, 1, 2, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[3], pop_src, rho_arr, u_arr, grid, lat, 2, 1, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[4], pop_src, rho_arr, u_arr, grid, lat, 2, 2, vc, backend, use_ka)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_population_bcs!(
        pop_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        bcs::DomainBoundaries{3},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_sweep!(
            pop_src, grid, Q, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z
        )
    end
    _apply_wall_only!(bcs.faces[1], pop_src, rho_arr, u_arr, grid, lat, 1, 1, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[2], pop_src, rho_arr, u_arr, grid, lat, 1, 2, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[3], pop_src, rho_arr, u_arr, grid, lat, 2, 1, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[4], pop_src, rho_arr, u_arr, grid, lat, 2, 2, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[5], pop_src, rho_arr, u_arr, grid, lat, 3, 1, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[6], pop_src, rho_arr, u_arr, grid, lat, 3, 2, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[1], pop_src, rho_arr, u_arr, grid, lat, 1, 1, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[2], pop_src, rho_arr, u_arr, grid, lat, 1, 2, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[3], pop_src, rho_arr, u_arr, grid, lat, 2, 1, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[4], pop_src, rho_arr, u_arr, grid, lat, 2, 2, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[5], pop_src, rho_arr, u_arr, grid, lat, 3, 1, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[6], pop_src, rho_arr, u_arr, grid, lat, 3, 2, vc, backend, use_ka)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Macroscopic velocity ghost fills (for centered FD grad_u in HRR)
# ------------------------------------------------------------------------------
@inline function _set_u_comp!(u, I::CartesianIndex{1}, a::Int, v)
    @inbounds u[I[1], a] = v
    return nothing
end
@inline function _set_u_comp!(u, I::CartesianIndex{2}, a::Int, v)
    @inbounds u[I[1], I[2], a] = v
    return nothing
end
@inline function _set_u_comp!(u, I::CartesianIndex{3}, a::Int, v)
    @inbounds u[I[1], I[2], I[3], a] = v
    return nothing
end

@inline function _get_u_comp(u, I::CartesianIndex{1}, a::Int)
    @inbounds return u[I[1], a]
end
@inline function _get_u_comp(u, I::CartesianIndex{2}, a::Int)
    @inbounds return u[I[1], I[2], a]
end
@inline function _get_u_comp(u, I::CartesianIndex{3}, a::Int)
    @inbounds return u[I[1], I[2], I[3], a]
end

@inline function _set_ghost_u_cell!(
        u, I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        u_wall::SVector{C, FT}, axis::Int, ::Val{C}
    ) where {D, C, FT}
    # Halfway wall: u_wall = (u_b + u_g)/2 => u_g = 2*u_wall - u_b
    @inbounds for a in 1:C
        _set_u_comp!(u, I_g, a, FT(2) * u_wall[a] - _get_u_comp(u, I_b, a))
    end
    return nothing
end

@inline function _set_ghost_u_cell!(
        u, I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        ::FreeSlipBoundary, axis::Int, ::Val{C}
    ) where {D, C}
    # Normal velocity antisymmetric across halfway wall; tangential symmetric
    @inbounds for a in 1:C
        ub = _get_u_comp(u, I_b, a)
        _set_u_comp!(u, I_g, a, a == axis ? -ub : ub)
    end
    return nothing
end

@inline function _set_ghost_u_cell!(
        u, I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        ::Val{:extrapolate}, axis::Int, ::Val{C}
    ) where {D, C}
    # Linear extrapolation from boundary node and first interior node so centered FD matches 1-sided
    FT = eltype(u)
    @inbounds for a in 1:C
        _set_u_comp!(u, I_g, a, FT(2) * _get_u_comp(u, I_b, a) - _get_u_comp(u, I_2, a))
    end
    return nothing
end

@inline _vel_bc_spec(bc::WallBounceDomainBC) = bc.u_wall
@inline _vel_bc_spec(bc::FreeSlipBoundary) = bc
@inline _vel_bc_spec(::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary}) = Val(:extrapolate)

@kernel function _vel_face_2d_kernel!(u, bc, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    _set_ghost_u_cell!(
        u, _make_ci_2d(axis, k_g, h + kt), _make_ci_2d(axis, k_b, h + kt), _make_ci_2d(axis, k_2, h + kt),
        bc, axis, vc,
    )
end

@kernel function _vel_face_3d_kernel!(u, bc, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    _set_ghost_u_cell!(
        u, _make_ci_3d(axis, k_g, h + k1, h + k2), _make_ci_3d(axis, k_b, h + k1, h + k2), _make_ci_3d(axis, k_2, h + k1, h + k2),
        bc, axis, vc,
    )
end

const NonPeriodicDomainBC = Union{
    BounceBackBoundary,
    ThermalWallBoundary,
    FreeSlipBoundary,
    RegularizedInflowBoundary,
    RegularizedOutflowBoundary,
    InsulatingWallBoundary,
    ConductingWallBoundary,
}

function _apply_face_vel_bc!(::PeriodicBoundary, u, grid, axis, side, vc, backend, use_ka)
    return nothing
end
@inline _apply_face_vel_bc!(::InternalRankBoundary, u, grid, axis, side, vc, backend, use_ka) = nothing

@kernel function _vel_face_1d_kernel!(u, vspec, k_g::Int, k_b::Int, k_2::Int, vc::Val{C}) where {C}
    idx = @index(Global, Linear)
    if idx == 1
        _set_ghost_u_cell!(u, CartesianIndex(k_g), CartesianIndex(k_b), CartesianIndex(k_2), vspec, 1, vc)
    end
end

function _apply_face_vel_bc!(
        bc::NonPeriodicDomainBC, u, grid::UniformGrid{1, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {FT, C}
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k_g = side == 1 ? h : (h + Nx + 1)
    k_2 = side == 1 ? min(h + 2, h + Nx) : max(h + Nx - 1, h + 1)
    vspec = _vel_bc_spec(bc)
    if !use_ka && backend isa CPU && u isa Array
        _set_ghost_u_cell!(u, CartesianIndex(k_g), CartesianIndex(k_b), CartesianIndex(k_2), vspec, 1, vc)
    else
        k = _vel_face_1d_kernel!(backend)
        k(u, vspec, k_g, k_b, k_2, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_vel_bc!(
        bc::NonPeriodicDomainBC, u, grid::UniformGrid{2, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    vspec = _vel_bc_spec(bc)
    if !use_ka && backend isa CPU && u isa Array
        @_cpu_batch for kt in 1:Nt
            _set_ghost_u_cell!(
                u, _make_ci_2d(axis, k_g, h + kt), _make_ci_2d(axis, k_b, h + kt), _make_ci_2d(axis, k_2, h + kt),
                vspec, axis, vc,
            )
        end
    else
        k = _vel_face_2d_kernel!(backend)
        k(u, vspec, h, N_ax, axis, side, vc; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_vel_bc!(
        bc::NonPeriodicDomainBC, u, grid::UniformGrid{3, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    vspec = _vel_bc_spec(bc)
    if !use_ka && backend isa CPU && u isa Array
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            _set_ghost_u_cell!(
                u, _make_ci_3d(axis, k_g, h + k1, h + k2), _make_ci_3d(axis, k_b, h + k1, h + k2), _make_ci_3d(axis, k_2, h + k1, h + k2),
                vspec, axis, vc,
            )
        end
    else
        k = _vel_face_3d_kernel!(backend)
        k(u, vspec, h, N_ax, axis, side, vc; ndrange = (N1, N2))
    end
    return nothing
end

"""
    apply_velocity_bcs!(u, grid, bcs, vc, backend; use_ka=false)

Fill ghost halo values of velocity array `u` (`(N_tot..., C)`) for finite-difference stencils.
"""
function apply_velocity_bcs!(
        u::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        bcs::DomainBoundaries{1},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {FT, C}
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(u, grid, C, backend, use_ka)
    else
        _apply_face_vel_bc!(bcs.faces[1], u, grid, 1, 1, vc, backend, use_ka)
        _apply_face_vel_bc!(bcs.faces[2], u, grid, 1, 2, vc, backend, use_ka)
    end
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

@inline _apply_vel_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary}, u, grid, ax, side, vc, backend, use_ka
) = _apply_face_vel_bc!(bc, u, grid, ax, side, vc, backend, use_ka)
@inline _apply_vel_wall_only!(::AbstractDomainBC, u, grid, ax, side, vc, backend, use_ka) = nothing

@inline _apply_vel_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        SupersonicInflowBoundary,
        ExtrapolationOutflowBoundary,
    },
    u, grid, ax, side, vc, backend, use_ka
) = _apply_face_vel_bc!(bc, u, grid, ax, side, vc, backend, use_ka)
@inline _apply_vel_open_only!(::AbstractDomainBC, u, grid, ax, side, vc, backend, use_ka) = nothing

function apply_velocity_bcs!(
        u::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        bcs::DomainBoundaries{2},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {FT, C}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(u, grid, C, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    _apply_vel_wall_only!(bcs.faces[1], u, grid, 1, 1, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[2], u, grid, 1, 2, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[3], u, grid, 2, 1, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[4], u, grid, 2, 2, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[1], u, grid, 1, 1, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[2], u, grid, 1, 2, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[3], u, grid, 2, 1, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[4], u, grid, 2, 2, vc, backend, use_ka)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_velocity_bcs!(
        u::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        bcs::DomainBoundaries{3},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {FT, C}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_sweep!(
            u, grid, C, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z
        )
    end
    _apply_vel_wall_only!(bcs.faces[1], u, grid, 1, 1, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[2], u, grid, 1, 2, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[3], u, grid, 2, 1, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[4], u, grid, 2, 2, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[5], u, grid, 3, 1, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[6], u, grid, 3, 2, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[1], u, grid, 1, 1, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[2], u, grid, 1, 2, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[3], u, grid, 2, 1, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[4], u, grid, 2, 2, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[5], u, grid, 3, 1, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[6], u, grid, 3, 2, vc, backend, use_ka)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

@inline _mag_macro_bc_proxy(bc::PeriodicBoundary, ::Type{FT}, ::Val{C}) where {FT, C} = bc
@inline _mag_macro_bc_proxy(bc::InternalRankBoundary, ::Type{FT}, ::Val{C}) where {FT, C} = bc
@inline _mag_macro_bc_proxy(bc::FreeSlipBoundary, ::Type{FT}, ::Val{C}) where {FT, C} = bc
@inline _mag_macro_bc_proxy(bc::InsulatingWallBoundary{C, FT}, ::Type{FT}, ::Val{C}) where {FT, C} =
    BounceBackBoundary{C, FT}(bc.B_wall)
@inline _mag_macro_bc_proxy(bc::SupersonicInflowBoundary{C, FT, Nothing}, ::Type{FT}, ::Val{C}) where {FT, C} =
    SupersonicInflowBoundary{C, FT, Nothing}(zero(FT), bc.B_in, zero(FT), bc.B_in, zero(FT), nothing)
@inline _mag_macro_bc_proxy(::AbstractDomainBC, ::Type{FT}, ::Val{C}) where {FT, C} =
    ExtrapolationOutflowBoundary{FT}(0, zero(FT))

@inline function _set_cond_mag_cell!(B_arr, I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, Bn_wall::FT, axis::Int, ::Val{C}) where {D, C, FT}
    @inbounds for a in 1:C
        bv = _get_u_comp(B_arr, I_b, a)
        _set_u_comp!(B_arr, I_g, a, a == axis ? (FT(2) * Bn_wall - bv) : bv)
    end
    return nothing
end

@kernel function _cond_mag_face_1d_kernel!(B_arr, Bn_wall::FT, k_g::Int, k_b::Int, vc::Val{C}) where {FT, C}
    idx = @index(Global, Linear)
    if idx == 1
        _set_cond_mag_cell!(B_arr, CartesianIndex(k_g), CartesianIndex(k_b), Bn_wall, 1, vc)
    end
end

@kernel function _cond_mag_face_2d_kernel!(B_arr, Bn_wall::FT, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {FT, C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _set_cond_mag_cell!(B_arr, _make_ci_2d(axis, k_g, h + kt), _make_ci_2d(axis, k_b, h + kt), Bn_wall, axis, vc)
end

@kernel function _cond_mag_face_3d_kernel!(B_arr, Bn_wall::FT, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {FT, C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _set_cond_mag_cell!(B_arr, _make_ci_3d(axis, k_g, h + k1, h + k2), _make_ci_3d(axis, k_b, h + k1, h + k2), Bn_wall, axis, vc)
end

@inline function _apply_face_mag_field_bc!(
        bc::ConductingWallBoundary{C, FT}, B_arr, grid::UniformGrid{1, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    if bc.Bn_wall == zero(FT)
        _apply_face_vel_bc!(FreeSlipBoundary(), B_arr, grid, axis, side, vc, backend, use_ka)
        return nothing
    end
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k_g = side == 1 ? h : (h + Nx + 1)
    if !use_ka && backend isa CPU && B_arr isa Array
        _set_cond_mag_cell!(B_arr, CartesianIndex(k_g), CartesianIndex(k_b), bc.Bn_wall, 1, vc)
    else
        k = _cond_mag_face_1d_kernel!(backend)
        k(B_arr, bc.Bn_wall, k_g, k_b, vc; ndrange = (1,))
    end
    return nothing
end

@inline function _apply_face_mag_field_bc!(
        bc::ConductingWallBoundary{C, FT}, B_arr, grid::UniformGrid{2, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    if bc.Bn_wall == zero(FT)
        _apply_face_vel_bc!(FreeSlipBoundary(), B_arr, grid, axis, side, vc, backend, use_ka)
        return nothing
    end
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    if !use_ka && backend isa CPU && B_arr isa Array
        args = (B_arr, bc.Bn_wall, h, k_g, k_b, axis)
        @_cpu_batch for kt in 1:Nt
            _set_cond_mag_cell!(
                args[1], _make_ci_2d(args[6], args[4], args[3] + kt),
                _make_ci_2d(args[6], args[5], args[3] + kt), args[2], args[6], vc,
            )
        end
    else
        k = _cond_mag_face_2d_kernel!(backend)
        k(B_arr, bc.Bn_wall, h, N_ax, axis, side, vc; ndrange = (Nt,))
    end
    return nothing
end

@inline function _apply_face_mag_field_bc!(
        bc::ConductingWallBoundary{C, FT}, B_arr, grid::UniformGrid{3, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    if bc.Bn_wall == zero(FT)
        _apply_face_vel_bc!(FreeSlipBoundary(), B_arr, grid, axis, side, vc, backend, use_ka)
        return nothing
    end
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    if !use_ka && backend isa CPU && B_arr isa Array
        args = (B_arr, bc.Bn_wall, h, k_g, k_b, axis, N1)
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, args[7])
            k2 = fld1(lin, args[7])
            _set_cond_mag_cell!(
                args[1], _make_ci_3d(args[6], args[4], args[3] + k1, args[3] + k2),
                _make_ci_3d(args[6], args[5], args[3] + k1, args[3] + k2), args[2], args[6], vc,
            )
        end
    else
        k = _cond_mag_face_3d_kernel!(backend)
        k(B_arr, bc.Bn_wall, h, N_ax, axis, side, vc; ndrange = (N1, N2))
    end
    return nothing
end

@inline function _apply_face_mag_field_bc!(
        bc::AbstractDomainBC, B_arr, grid::UniformGrid{D, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {D, FT, C}
    proxy = _mag_macro_bc_proxy(bc, FT, vc)
    _apply_face_vel_bc!(proxy, B_arr, grid, axis, side, vc, backend, use_ka)
    return nothing
end

@inline _apply_mag_field_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary}, B_arr, grid, ax, side, vc, backend, use_ka
) = _apply_face_mag_field_bc!(bc, B_arr, grid, ax, side, vc, backend, use_ka)
@inline _apply_mag_field_wall_only!(::AbstractDomainBC, B_arr, grid, ax, side, vc, backend, use_ka) = nothing

@inline _apply_mag_field_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        SupersonicInflowBoundary,
        ExtrapolationOutflowBoundary,
    },
    B_arr, grid, ax, side, vc, backend, use_ka
) = _apply_face_mag_field_bc!(bc, B_arr, grid, ax, side, vc, backend, use_ka)
@inline _apply_mag_field_open_only!(::AbstractDomainBC, B_arr, grid, ax, side, vc, backend, use_ka) = nothing

"""
    apply_magnetic_field_bcs!(B_arr, grid, bcs, vc, backend; use_ka=false)

Populate ghost-layer magnetic field values `B_arr` on all domain faces for centered
finite-difference current density `J = (∇ × B₁) / μ₀` (Hall MHD) in isothermal runs.
"""
function apply_magnetic_field_bcs!(
        B_arr::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        bcs::DomainBoundaries{1},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {FT, C}
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(B_arr, grid, C, backend, use_ka)
    else
        _apply_face_mag_field_bc!(bcs.faces[1], B_arr, grid, 1, 1, vc, backend, use_ka)
        _apply_face_mag_field_bc!(bcs.faces[2], B_arr, grid, 1, 2, vc, backend, use_ka)
    end
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_magnetic_field_bcs!(
        B_arr::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        bcs::DomainBoundaries{2},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {FT, C}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(B_arr, grid, C, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    _apply_mag_field_wall_only!(bcs.faces[1], B_arr, grid, 1, 1, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[2], B_arr, grid, 1, 2, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[3], B_arr, grid, 2, 1, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[4], B_arr, grid, 2, 2, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[1], B_arr, grid, 1, 1, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[2], B_arr, grid, 1, 2, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[3], B_arr, grid, 2, 1, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[4], B_arr, grid, 2, 2, vc, backend, use_ka)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_magnetic_field_bcs!(
        B_arr::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        bcs::DomainBoundaries{3},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {FT, C}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_sweep!(
            B_arr, grid, C, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z
        )
    end
    _apply_mag_field_wall_only!(bcs.faces[1], B_arr, grid, 1, 1, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[2], B_arr, grid, 1, 2, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[3], B_arr, grid, 2, 1, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[4], B_arr, grid, 2, 2, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[5], B_arr, grid, 3, 1, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[6], B_arr, grid, 3, 2, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[1], B_arr, grid, 1, 1, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[2], B_arr, grid, 1, 2, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[3], B_arr, grid, 2, 1, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[4], B_arr, grid, 2, 2, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[5], B_arr, grid, 3, 1, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[6], B_arr, grid, 3, 2, vc, backend, use_ka)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Transverse auxiliary distribution ϕ_{a,k} boundary conditions (C > D)
# ------------------------------------------------------------------------------
@inline function _cell_phi_abb!(
        phi_src,
        rho_arr,
        I_b::CartesianIndex{D},
        lat_t::VelocitySet{D, Qt, FT},
        u_wall_a::FT,
        axis::Int,
        inward_sign::Int,
    ) where {D, Qt, FT}
    rho_b = _get_rho(rho_arr, I_b)
    pref = FT(2) * rho_b * u_wall_a
    @inbounds for k in 1:Qt
        if lat_t.c[axis, k] * inward_sign > 0
            I_g = _shift_ci(I_b, lat_t, k)
            ok = lat_t.opp[k]
            val = @_fma(pref, lat_t.w[k], -_get_pop(phi_src, I_b, ok))
            _set_pop!(phi_src, I_g, k, val)
        end
    end
    return nothing
end

@inline function _cell_phi_reg_bc!(
        phi_src,
        rho_arr,
        u_arr,
        B_arr,
        B0_arr,
        inv_mu0::FT,
        I_b::CartesianIndex{D},
        lat_t::VelocitySet{D, Qt, FT},
        spec,
        axis::Int,
        inward_sign::Int,
        t1::Int,
        t2::Int,
        a_comp::Int,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
    ) where {D, Qt, C, FT, HasMHD, SplitB0}
    phi_known = SVector{Qt, FT}(
        ntuple(Val(Qt)) do k
            if lat_t.c[axis, k] * inward_sign <= 0
                _get_pop(phi_src, _shift_ci(I_b, lat_t, k), k)
            else
                zero(FT)
            end
        end,
    )

    rho_b, u_b = if spec isa RegularizedOutflowBoundary
        rho_out = spec.rho_out
        u_adj = _read_u_vec(u_arr, _adj_interior_ci(I_b, axis, inward_sign), vc)
        u_vec = spec.extrapolate_tangential ? u_adj : zero(SVector{C, FT})
        (rho_out, u_vec)
    else
        u_w = _inflow_vec(spec, t1, t2, vc, FT)
        (_get_rho(rho_arr, I_b), u_w)
    end

    B_b = HasMHD ? _read_u_vec(B_arr, I_b, vc) : zero(SVector{C, FT})
    B0_b = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, I_b, vc) : zero(SVector{C, FT})
    @inbounds u_ba = u_b[a_comp]
    @inbounds B_ba = B_b[a_comp]
    @inbounds B0_ba = B0_b[a_comp]
    flux_a = compute_transverse_flux(
        rho_b, u_ba, u_b, B_ba, B_b, B0_ba, B0_b, inv_mu0, Val(D), vmhd, vsplit
    )
    rho_ua = rho_b * u_ba
    phi_eq = SVector{Qt, FT}(
        ntuple(k -> equilibrium_transverse(lat_t, k, rho_ua, flux_a), Val(Qt)),
    )

    @inbounds for k in 1:Qt
        if lat_t.c[axis, k] * inward_sign > 0
            ok = lat_t.opp[k]
            phi_reg = phi_eq[k] - (phi_known[ok] - phi_eq[ok])
            _set_pop!(phi_src, _shift_ci(I_b, lat_t, k), k, phi_reg)
        end
    end
    return nothing
end

@kernel function _phi_abb_face_2d_kernel!(
        phi_src, @Const(rho_arr), lat_t::VelocitySet{2, Qt, FT}, u_wall_a::FT,
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Qt, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_phi_abb!(phi_src, rho_arr, I_b, lat_t, u_wall_a, axis, inward_sign)
end

@kernel function _phi_reg_arr_2d_kernel!(
        phi_src, @Const(rho_arr), @Const(u_arr), B_arr, B0_arr, inv_mu0::FT,
        lat_t::VelocitySet{2, Qt, FT}, @Const(prof), h::Int, N_ax::Int, axis::Int, side::Int,
        inward_sign::Int, t2_dummy::Int, a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}
    ) where {Qt, FT, C, HasMHD, SplitB0}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_phi_reg_bc!(
        phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, I_b, lat_t, prof,
        axis, inward_sign, kt, t2_dummy, a_comp, vc, vmhd, vsplit,
    )
end

@kernel function _phi_reg_const_2d_kernel!(
        phi_src, @Const(rho_arr), @Const(u_arr), B_arr, B0_arr, inv_mu0::FT,
        lat_t::VelocitySet{2, Qt, FT}, spec, h::Int, N_ax::Int, axis::Int, side::Int,
        inward_sign::Int, t2_dummy::Int, a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}
    ) where {Qt, FT, C, HasMHD, SplitB0}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_phi_reg_bc!(
        phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, I_b, lat_t, spec,
        axis, inward_sign, kt, t2_dummy, a_comp, vc, vmhd, vsplit,
    )
end

function _apply_face_phi_bc!(
        ::PeriodicBoundary, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t,
        axis::Int, side::Int, a_comp::Int, vc, vmhd, vsplit, backend, use_ka::Bool
    )
    return nothing
end
@inline function _apply_face_phi_bc!(
        ::InternalRankBoundary, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t,
        axis::Int, side::Int, a_comp::Int, vc, vmhd, vsplit, backend, use_ka::Bool
    )
    return nothing
end

@kernel function _phi_abb_face_1d_kernel!(
        phi_src, @Const(rho_arr), lat_t::VelocitySet{1, Qt, FT}, u_wa::FT, k_b::Int, inward_sign::Int
    ) where {Qt, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_phi_abb!(phi_src, rho_arr, CartesianIndex(k_b), lat_t, u_wa, 1, inward_sign)
    end
end

function _apply_face_phi_bc!(
        bc::WallBounceDomainBC, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0,
        grid::UniformGrid{1, FT}, lat_t::VelocitySet{1, Qt, FT},
        axis::Int, side::Int, a_comp::Int, vc::Val{C}, vmhd, vsplit, backend, use_ka::Bool
    ) where {Qt, FT, C}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    @inbounds u_wa = FT(bc.u_wall[a_comp])
    if !use_ka && backend isa CPU && phi_src isa Array
        _cell_phi_abb!(phi_src, rho_arr, CartesianIndex(k_b), lat_t, u_wa, 1, inward)
    else
        k = _phi_abb_face_1d_kernel!(backend)
        k(phi_src, rho_arr, lat_t, u_wa, k_b, inward; ndrange = (1,))
    end
    return nothing
end

function _apply_face_phi_bc!(
        bc::WallBounceDomainBC, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0,
        grid::UniformGrid{2, FT}, lat_t::VelocitySet{2, Qt, FT},
        axis::Int, side::Int, a_comp::Int, vc::Val{C}, vmhd, vsplit, backend, use_ka::Bool
    ) where {Qt, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    @inbounds u_wa = FT(bc.u_wall[a_comp])
    if !use_ka && backend isa CPU && phi_src isa Array
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(axis, k_b, h + kt)
            _cell_phi_abb!(phi_src, rho_arr, I_b, lat_t, u_wa, axis, inward)
        end
    else
        k = _phi_abb_face_2d_kernel!(backend)
        k(phi_src, rho_arr, lat_t, u_wa, h, N_ax, axis, side, inward; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_phi_bc!(
        ::FreeSlipBoundary, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0,
        grid::UniformGrid{1, FT}, lat_t::VelocitySet{1, Qt, FT},
        axis::Int, side::Int, a_comp::Int, vc::Val{C}, vmhd, vsplit, backend, use_ka::Bool
    ) where {Qt, FT, C}
    _apply_face_pop_bc!(FreeSlipBoundary(), phi_src, rho_arr, u_arr, grid, lat_t, axis, side, vc, backend, use_ka)
    return nothing
end

function _apply_face_phi_bc!(
        ::FreeSlipBoundary, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0,
        grid::UniformGrid{2, FT}, lat_t::VelocitySet{2, Qt, FT},
        axis::Int, side::Int, a_comp::Int, vc::Val{C}, vmhd, vsplit, backend, use_ka::Bool
    ) where {Qt, FT, C}
    _apply_face_pop_bc!(FreeSlipBoundary(), phi_src, rho_arr, u_arr, grid, lat_t, axis, side, vc, backend, use_ka)
    return nothing
end

@kernel function _phi_reg_1d_kernel!(
        phi_src, @Const(rho_arr), @Const(u_arr), @Const(B_arr), @Const(B0_arr), inv_mu0::FT,
        lat_t::VelocitySet{1, Qt, FT}, spec, k_b::Int, inward_sign::Int, a_comp::Int,
        vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}
    ) where {Qt, FT, C, HasMHD, SplitB0}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_phi_reg_bc!(
            phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, CartesianIndex(k_b), lat_t, spec,
            1, inward_sign, 1, 1, a_comp, vc, vmhd, vsplit,
        )
    end
end

function _apply_face_phi_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0::FT,
        grid::UniformGrid{1, FT}, lat_t::VelocitySet{1, Qt, FT},
        axis::Int, side::Int, a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}, backend, use_ka::Bool
    ) where {Qt, FT, C, HasMHD, SplitB0}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    spec = _pop_reg_spec(bc)
    if !use_ka && backend isa CPU && phi_src isa Array
        _cell_phi_reg_bc!(
            phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, CartesianIndex(k_b), lat_t, spec,
            1, inward, 1, 1, a_comp, vc, vmhd, vsplit,
        )
    else
        k = _phi_reg_1d_kernel!(backend)
        k(
            phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, lat_t, spec, k_b, inward,
            a_comp, vc, vmhd, vsplit; ndrange = (1,),
        )
    end
    return nothing
end

function _apply_face_phi_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0::FT,
        grid::UniformGrid{2, FT}, lat_t::VelocitySet{2, Qt, FT},
        axis::Int, side::Int, a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}, backend, use_ka::Bool
    ) where {Qt, FT, C, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    spec = _pop_reg_spec(bc)
    if !use_ka && backend isa CPU && phi_src isa Array
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(axis, k_b, h + kt)
            _cell_phi_reg_bc!(
                phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, I_b, lat_t, spec,
                axis, inward, kt, 1, a_comp, vc, vmhd, vsplit,
            )
        end
    else
        k = spec isa AbstractArray ? _phi_reg_arr_2d_kernel!(backend) : _phi_reg_const_2d_kernel!(backend)
        k(
            phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, lat_t, spec,
            h, N_ax, axis, side, inward, 1, a_comp, vc, vmhd, vsplit; ndrange = (Nt,),
        )
    end
    return nothing
end

@inline _apply_phi_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary},
    phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka
) = _apply_face_phi_bc!(bc, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka)
@inline _apply_phi_wall_only!(::AbstractDomainBC, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka) = nothing

@inline _apply_phi_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        ExtrapolationOutflowBoundary,
    },
    phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift
) = _apply_face_phi_bc!(bc, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka)
@inline _apply_phi_open_only!(
    bc::SupersonicInflowBoundary,
    phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift
) = _apply_face_phi_bc!(
    bc, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka;
    u_shift = u_shift,
)
@inline _apply_phi_open_only!(::AbstractDomainBC, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift) = nothing

"""
    apply_transverse_bcs!(phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t,
                          bcs, a_comp, vc, vmhd, vsplit, backend; use_ka=false, u_shift=zero)

Apply ghost halo boundary conditions for transverse auxiliary momentum distribution `ϕ_{a,k}`.
"""
function apply_transverse_bcs!(
        phi_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        inv_mu0::FT,
        grid::UniformGrid{1, FT},
        lat_t::VelocitySet{1, Qt, FT},
        bcs::DomainBoundaries{1},
        a_comp::Int,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
        backend;
        use_ka::Bool = false,
        u_shift::SVector{C, FT} = zero(SVector{C, FT}),
    ) where {Qt, FT, C, HasMHD, SplitB0}
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(phi_src, grid, Qt, backend, use_ka)
    else
        _apply_phi_open_only!(bcs.faces[1], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, 1, 1, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift)
        _apply_phi_open_only!(bcs.faces[2], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, 1, 2, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift)
        _apply_phi_wall_only!(bcs.faces[1], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, 1, 1, a_comp, vc, vmhd, vsplit, backend, use_ka)
        _apply_phi_wall_only!(bcs.faces[2], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, 1, 2, a_comp, vc, vmhd, vsplit, backend, use_ka)
    end
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_transverse_bcs!(
        phi_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        inv_mu0::FT,
        grid::UniformGrid{2, FT},
        lat_t::VelocitySet{2, Qt, FT},
        bcs::DomainBoundaries{2},
        a_comp::Int,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
        backend;
        use_ka::Bool = false,
        u_shift::SVector{C, FT} = zero(SVector{C, FT}),
    ) where {Qt, FT, C, HasMHD, SplitB0}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(phi_src, grid, Qt, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    _apply_phi_wall_only!(bcs.faces[1], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, 1, 1, a_comp, vc, vmhd, vsplit, backend, use_ka)
    _apply_phi_wall_only!(bcs.faces[2], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, 1, 2, a_comp, vc, vmhd, vsplit, backend, use_ka)
    _apply_phi_wall_only!(bcs.faces[3], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, 2, 1, a_comp, vc, vmhd, vsplit, backend, use_ka)
    _apply_phi_wall_only!(bcs.faces[4], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, 2, 2, a_comp, vc, vmhd, vsplit, backend, use_ka)
    _apply_phi_open_only!(bcs.faces[1], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, 1, 1, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift)
    _apply_phi_open_only!(bcs.faces[2], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, 1, 2, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift)
    _apply_phi_open_only!(bcs.faces[3], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, 2, 1, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift)
    _apply_phi_open_only!(bcs.faces[4], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, 2, 2, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Dellar vector magnetic distribution g_k boundary conditions
# ------------------------------------------------------------------------------
@inline _get_mag(g, I::CartesianIndex{1}, k::Int, c::Int) = @inbounds g[I[1], k, c]
@inline _get_mag(g, I::CartesianIndex{2}, k::Int, c::Int) = @inbounds g[I[1], I[2], k, c]
@inline _get_mag(g, I::CartesianIndex{3}, k::Int, c::Int) = @inbounds g[I[1], I[2], I[3], k, c]

@inline _set_mag!(g, I::CartesianIndex{1}, k::Int, c::Int, v) = (@inbounds g[I[1], k, c] = v; nothing)
@inline _set_mag!(g, I::CartesianIndex{2}, k::Int, c::Int, v) = (@inbounds g[I[1], I[2], k, c] = v; nothing)
@inline _set_mag!(g, I::CartesianIndex{3}, k::Int, c::Int, v) = (@inbounds g[I[1], I[2], I[3], k, c] = v; nothing)

function _periodic_fill_mag_axis1_cpu!(arr::Array{FT}, grid::UniformGrid{1, FT}, Qm::Int, C_mag::Int) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    @inbounds for c in 1:C_mag, k in 1:Qm, g in 1:h
        arr[g, k, c] = arr[g + Nx, k, c]
        arr[h + Nx + g, k, c] = arr[h + g, k, c]
    end
    return nothing
end

function _periodic_fill_mag_axis1_cpu!(arr::Array{FT}, grid::UniformGrid{2, FT}, Qm::Int, C_mag::Int) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    Ny_tot = grid.N_tot[2]
    @_cpu_batch for iy in 1:Ny_tot
        @inbounds for c in 1:C_mag, k in 1:Qm, g in 1:h
            arr[g, iy, k, c] = arr[g + Nx, iy, k, c]
            arr[h + Nx + g, iy, k, c] = arr[h + g, iy, k, c]
        end
    end
    return nothing
end

function _periodic_fill_mag_axis2_cpu!(arr::Array{FT}, grid::UniformGrid{2, FT}, Qm::Int, C_mag::Int) where {FT}
    h = grid.halo
    Nx_tot = grid.N_tot[1]
    Ny = grid.N[2]
    @_cpu_batch for ix in 1:Nx_tot
        @inbounds for c in 1:C_mag, k in 1:Qm, g in 1:h
            arr[ix, g, k, c] = arr[ix, g + Ny, k, c]
            arr[ix, h + Ny + g, k, c] = arr[ix, h + g, k, c]
        end
    end
    return nothing
end

function _periodic_fill_mag_axis1_cpu!(arr::Array{FT}, grid::UniformGrid{3, FT}, Qm::Int, C_mag::Int) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    Ny_tot = grid.N_tot[2]
    Nz_tot = grid.N_tot[3]
    @_cpu_batch for iz in 1:Nz_tot
        @inbounds for c in 1:C_mag, k in 1:Qm, iy in 1:Ny_tot, g in 1:h
            arr[g, iy, iz, k, c] = arr[g + Nx, iy, iz, k, c]
            arr[h + Nx + g, iy, iz, k, c] = arr[h + g, iy, iz, k, c]
        end
    end
    return nothing
end

function _periodic_fill_mag_axis2_cpu!(arr::Array{FT}, grid::UniformGrid{3, FT}, Qm::Int, C_mag::Int) where {FT}
    h = grid.halo
    Nx_tot = grid.N_tot[1]
    Ny = grid.N[2]
    Nz_tot = grid.N_tot[3]
    @_cpu_batch for iz in 1:Nz_tot
        @inbounds for c in 1:C_mag, k in 1:Qm, g in 1:h, ix in 1:Nx_tot
            arr[ix, g, iz, k, c] = arr[ix, g + Ny, iz, k, c]
            arr[ix, h + Ny + g, iz, k, c] = arr[ix, h + g, iz, k, c]
        end
    end
    return nothing
end

function _periodic_fill_mag_axis3_cpu!(arr::Array{FT}, grid::UniformGrid{3, FT}, Qm::Int, C_mag::Int) where {FT}
    h = grid.halo
    Nx_tot = grid.N_tot[1]
    Ny_tot = grid.N_tot[2]
    Nz = grid.N[3]
    @_cpu_batch for iy in 1:Ny_tot
        @inbounds for c in 1:C_mag, k in 1:Qm, g in 1:h, ix in 1:Nx_tot
            arr[ix, iy, g, k, c] = arr[ix, iy, g + Nz, k, c]
            arr[ix, iy, h + Nz + g, k, c] = arr[ix, iy, h + g, k, c]
        end
    end
    return nothing
end

@kernel function _periodic_mag_axis1_1d_kernel!(arr, h::Int, Nx::Int, Qm::Int, C_mag::Int)
    g = @index(Global, Linear)
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[g, k, c] = arr[g + Nx, k, c]
        arr[h + Nx + g, k, c] = arr[h + g, k, c]
    end
end

@kernel function _periodic_mag_axis1_2d_kernel!(arr, h::Int, Nx::Int, Qm::Int, C_mag::Int)
    g, iy = @index(Global, NTuple)
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[g, iy, k, c] = arr[g + Nx, iy, k, c]
        arr[h + Nx + g, iy, k, c] = arr[h + g, iy, k, c]
    end
end

@kernel function _periodic_mag_axis2_2d_kernel!(arr, h::Int, Ny::Int, Qm::Int, C_mag::Int)
    ix, g = @index(Global, NTuple)
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[ix, g, k, c] = arr[ix, g + Ny, k, c]
        arr[ix, h + Ny + g, k, c] = arr[ix, h + g, k, c]
    end
end

@kernel function _periodic_mag_axis1_3d_kernel!(arr, h::Int, Nx::Int, Qm::Int, C_mag::Int)
    g, iy, iz = @index(Global, NTuple)
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[g, iy, iz, k, c] = arr[g + Nx, iy, iz, k, c]
        arr[h + Nx + g, iy, iz, k, c] = arr[h + g, iy, iz, k, c]
    end
end

@kernel function _periodic_mag_axis2_3d_kernel!(arr, h::Int, Ny::Int, Qm::Int, C_mag::Int)
    ix, g, iz = @index(Global, NTuple)
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[ix, g, iz, k, c] = arr[ix, g + Ny, iz, k, c]
        arr[ix, h + Ny + g, iz, k, c] = arr[ix, h + g, iz, k, c]
    end
end

@kernel function _periodic_mag_axis3_3d_kernel!(arr, h::Int, Nz::Int, Qm::Int, C_mag::Int)
    ix, iy, g = @index(Global, NTuple)
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[ix, iy, g, k, c] = arr[ix, iy, g + Nz, k, c]
        arr[ix, iy, h + Nz + g, k, c] = arr[ix, iy, h + g, k, c]
    end
end

function _apply_periodic_mag_sweep!(
        arr::AbstractArray{FT}, grid::UniformGrid{1, FT}, Qm::Int, C_mag::Int, backend, use_ka::Bool
    ) where {FT}
    if !use_ka && backend isa CPU && arr isa Array
        _periodic_fill_mag_axis1_cpu!(arr, grid, Qm, C_mag)
    else
        k1 = _periodic_mag_axis1_1d_kernel!(backend)
        k1(arr, grid.halo, grid.N[1], Qm, C_mag; ndrange = (grid.halo,))
    end
    return nothing
end

function _apply_periodic_mag_sweep!(
        arr::AbstractArray{FT}, grid::UniformGrid{2, FT}, Qm::Int, C_mag::Int, backend, use_ka::Bool;
        per_x::Bool = true, per_y::Bool = true,
    ) where {FT}
    if !use_ka && backend isa CPU && arr isa Array
        per_x && _periodic_fill_mag_axis1_cpu!(arr, grid, Qm, C_mag)
        per_y && _periodic_fill_mag_axis2_cpu!(arr, grid, Qm, C_mag)
    else
        if per_x
            k1 = _periodic_mag_axis1_2d_kernel!(backend)
            k1(arr, grid.halo, grid.N[1], Qm, C_mag; ndrange = (grid.halo, grid.N_tot[2]))
        end
        if per_y
            k2 = _periodic_mag_axis2_2d_kernel!(backend)
            k2(arr, grid.halo, grid.N[2], Qm, C_mag; ndrange = (grid.N_tot[1], grid.halo))
        end
    end
    return nothing
end

function _apply_periodic_mag_sweep!(
        arr::AbstractArray{FT}, grid::UniformGrid{3, FT}, Qm::Int, C_mag::Int, backend, use_ka::Bool;
        per_x::Bool = true, per_y::Bool = true, per_z::Bool = true,
    ) where {FT}
    if !use_ka && backend isa CPU && arr isa Array
        per_x && _periodic_fill_mag_axis1_cpu!(arr, grid, Qm, C_mag)
        per_y && _periodic_fill_mag_axis2_cpu!(arr, grid, Qm, C_mag)
        per_z && _periodic_fill_mag_axis3_cpu!(arr, grid, Qm, C_mag)
    else
        if per_x
            k1 = _periodic_mag_axis1_3d_kernel!(backend)
            k1(arr, grid.halo, grid.N[1], Qm, C_mag; ndrange = (grid.halo, grid.N_tot[2], grid.N_tot[3]))
        end
        if per_y
            k2 = _periodic_mag_axis2_3d_kernel!(backend)
            k2(arr, grid.halo, grid.N[2], Qm, C_mag; ndrange = (grid.N_tot[1], grid.halo, grid.N_tot[3]))
        end
        if per_z
            k3 = _periodic_mag_axis3_3d_kernel!(backend)
            k3(arr, grid.halo, grid.N[3], Qm, C_mag; ndrange = (grid.N_tot[1], grid.N_tot[2], grid.halo))
        end
    end
    return nothing
end

@inline _mag_ncomp(g::AbstractArray{<:Any, 3}) = size(g, 3)
@inline _mag_ncomp(g::AbstractArray{<:Any, 4}) = size(g, 4)
@inline _mag_ncomp(g::AbstractArray{<:Any, 5}) = size(g, 5)

@inline function _cell_mag_face_bc!(
        g_src,
        I_b::CartesianIndex{D},
        lat_m::VelocitySet{D, Qm, FT},
        refl::SVector{Qm, Int},
        ::Union{BounceBackBoundary, ThermalWallBoundary},
        axis::Int,
        inward_sign::Int,
        ::Val{C},
    ) where {D, Qm, C, FT}
    C_mag = _mag_ncomp(g_src)
    @inbounds for k in 1:Qm
        if lat_m.c[axis, k] * inward_sign > 0
            I_g = _shift_ci(I_b, lat_m, k)
            ok = lat_m.opp[k]
            for c in 1:C_mag
                _set_mag!(g_src, I_g, k, c, -_get_mag(g_src, I_b, ok, c))
            end
        end
    end
    return nothing
end

@inline function _cell_mag_face_bc!(
        g_src,
        I_b::CartesianIndex{D},
        lat_m::VelocitySet{D, Qm, FT},
        refl::SVector{Qm, Int},
        ::FreeSlipBoundary,
        axis::Int,
        inward_sign::Int,
        ::Val{C},
    ) where {D, Qm, C, FT}
    C_mag = _mag_ncomp(g_src)
    @inbounds for k in 1:Qm
        if lat_m.c[axis, k] * inward_sign > 0
            I_g = _shift_ci(I_b, lat_m, k)
            I_tan = _shift_tan_ci(I_b, lat_m, axis, k)
            ok = lat_m.opp[k]
            rk = refl[k]
            for c in 1:C
                val = c == axis ? -_get_mag(g_src, I_b, ok, c) : _get_mag(g_src, I_tan, rk, c)
                _set_mag!(g_src, I_g, k, c, val)
            end
            if C_mag > C
                _set_mag!(g_src, I_g, k, C + 1, _get_mag(g_src, I_tan, rk, C + 1))
            end
        end
    end
    return nothing
end

@inline function _cell_mag_face_bc!(
        g_src,
        I_b::CartesianIndex{D},
        lat_m::VelocitySet{D, Qm, FT},
        refl::SVector{Qm, Int},
        ::Val{:mag_extrapolate},
        axis::Int,
        inward_sign::Int,
        ::Val{C},
    ) where {D, Qm, C, FT}
    C_mag = _mag_ncomp(g_src)
    @inbounds for k in 1:Qm
        if lat_m.c[axis, k] * inward_sign > 0
            I_g = _shift_ci(I_b, lat_m, k)
            for c in 1:C_mag
                _set_mag!(g_src, I_g, k, c, _get_mag(g_src, I_b, k, c))
            end
        end
    end
    return nothing
end

@inline function _cell_mag_face_bc!(
        g_src,
        I_b::CartesianIndex{D},
        lat_m::VelocitySet{D, Qm, FT},
        refl::SVector{Qm, Int},
        bc::InsulatingWallBoundary,
        axis::Int,
        inward_sign::Int,
        ::Val{C},
    ) where {D, Qm, C, FT}
    C_mag = _mag_ncomp(g_src)
    @inbounds for k in 1:Qm
        if lat_m.c[axis, k] * inward_sign > 0
            I_g = _shift_ci(I_b, lat_m, k)
            ok = lat_m.opp[k]
            two_w = FT(2) * lat_m.w[k]
            for c in 1:C
                _set_mag!(g_src, I_g, k, c, @_fma(two_w, bc.B_wall[c], -_get_mag(g_src, I_b, ok, c)))
            end
            if C_mag > C
                _set_mag!(g_src, I_g, k, C + 1, -_get_mag(g_src, I_b, ok, C + 1))
            end
        end
    end
    return nothing
end

@inline function _cell_mag_face_bc!(
        g_src,
        I_b::CartesianIndex{D},
        lat_m::VelocitySet{D, Qm, FT},
        refl::SVector{Qm, Int},
        bc::ConductingWallBoundary,
        axis::Int,
        inward_sign::Int,
        ::Val{C},
    ) where {D, Qm, C, FT}
    C_mag = _mag_ncomp(g_src)
    @inbounds for k in 1:Qm
        if lat_m.c[axis, k] * inward_sign > 0
            I_g = _shift_ci(I_b, lat_m, k)
            I_tan = _shift_tan_ci(I_b, lat_m, axis, k)
            ok = lat_m.opp[k]
            rk = refl[k]
            pref_n = FT(2) * lat_m.w[k] * bc.Bn_wall
            for c in 1:C
                val = c == axis ? (pref_n - _get_mag(g_src, I_b, ok, c)) : _get_mag(g_src, I_tan, rk, c)
                _set_mag!(g_src, I_g, k, c, val)
            end
            if C_mag > C
                _set_mag!(g_src, I_g, k, C + 1, _get_mag(g_src, I_tan, rk, C + 1))
            end
        end
    end
    return nothing
end

@inline _mag_bc_spec(bc::Union{WallBounceDomainBC, FreeSlipBoundary}) = bc
@inline _mag_bc_spec(::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary}) = Val(:mag_extrapolate)

@inline function _direct_mag_free_slip_cell!(
        g_src,
        I_g::CartesianIndex{D},
        I_b::CartesianIndex{D},
        lat_m::VelocitySet{D, Qm, FT},
        refl::SVector{Qm, Int},
        axis::Int,
        inward_sign::Int,
        ::Val{C},
    ) where {D, Qm, C, FT}
    C_mag = _mag_ncomp(g_src)
    @inbounds for k in 1:Qm
        if lat_m.c[axis, k] * inward_sign > 0
            ok = lat_m.opp[k]
            rk = refl[k]
            for c in 1:C
                val = c == axis ? -_get_mag(g_src, I_b, ok, c) : _get_mag(g_src, I_b, rk, c)
                _set_mag!(g_src, I_g, k, c, val)
            end
            if C_mag > C
                _set_mag!(g_src, I_g, k, C + 1, _get_mag(g_src, I_b, rk, C + 1))
            end
        end
    end
    return nothing
end

@kernel function _mag_fs_face_2d_kernel!(
        g_src, lat_m::VelocitySet{2, Qm, FT}, refl::SVector{Qm, Int},
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Qm, FT, C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _direct_mag_free_slip_cell!(g_src, _make_ci_2d(axis, k_g, kt), _make_ci_2d(axis, k_b, kt), lat_m, refl, axis, inward_sign, vc)
end

@kernel function _mag_fs_face_3d_kernel!(
        g_src, lat_m::VelocitySet{3, Qm, FT}, refl::SVector{Qm, Int},
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Qm, FT, C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _direct_mag_free_slip_cell!(g_src, _make_ci_3d(axis, k_g, k1, k2), _make_ci_3d(axis, k_b, k1, k2), lat_m, refl, axis, inward_sign, vc)
end

@kernel function _mag_face_2d_kernel!(
        g_src, lat_m::VelocitySet{2, Qm, FT}, refl::SVector{Qm, Int}, mspec,
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Qm, FT, C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_mag_face_bc!(g_src, I_b, lat_m, refl, mspec, axis, inward_sign, vc)
end

@kernel function _mag_face_3d_kernel!(
        g_src, lat_m::VelocitySet{3, Qm, FT}, refl::SVector{Qm, Int}, mspec,
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Qm, FT, C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
    _cell_mag_face_bc!(g_src, I_b, lat_m, refl, mspec, axis, inward_sign, vc)
end

function _apply_face_mag_bc!(
        ::PeriodicBoundary, g_src, grid, lat_m, axis::Int, side::Int, vc, backend, use_ka::Bool
    )
    return nothing
end
@inline function _apply_face_mag_bc!(
        ::InternalRankBoundary, g_src, grid, lat_m, axis::Int, side::Int, vc, backend, use_ka::Bool;
        kwargs...,
    )
    return nothing
end

@kernel function _mag_face_1d_kernel!(
        g_src, lat_m::VelocitySet{1, Qm, FT}, refl::SVector{Qm, Int}, mspec, k_b::Int, inward_sign::Int, vc::Val{C}
    ) where {Qm, FT, C}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_mag_face_bc!(g_src, CartesianIndex(k_b), lat_m, refl, mspec, 1, inward_sign, vc)
    end
end

function _apply_face_mag_bc!(
        bc::NonPeriodicDomainBC, g_src, grid::UniformGrid{1, FT}, lat_m::VelocitySet{1, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {Qm, FT, C}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat_m, 1)
    mspec = _mag_bc_spec(bc)
    if !use_ka && backend isa CPU && g_src isa Array
        _cell_mag_face_bc!(g_src, CartesianIndex(k_b), lat_m, refl, mspec, 1, inward, vc)
    else
        k = _mag_face_1d_kernel!(backend)
        k(g_src, lat_m, refl, mspec, k_b, inward, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::NonPeriodicDomainBC, g_src, grid::UniformGrid{2, FT}, lat_m::VelocitySet{2, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {Qm, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat_m, axis)
    if bc isa FreeSlipBoundary
        Nt_tot = grid.N_tot[t_ax]
        k_g = side == 1 ? h : (h + N_ax + 1)
        if !use_ka && backend isa CPU && g_src isa Array
            @_cpu_batch for kt in 1:Nt_tot
                _direct_mag_free_slip_cell!(
                    g_src, _make_ci_2d(axis, k_g, kt), _make_ci_2d(axis, k_b, kt), lat_m, refl, axis, inward, vc,
                )
            end
        else
            k = _mag_fs_face_2d_kernel!(backend)
            k(g_src, lat_m, refl, h, N_ax, axis, side, inward, vc; ndrange = (Nt_tot,))
        end
        return nothing
    end
    Nt = grid.N[t_ax]
    mspec = _mag_bc_spec(bc)
    if !use_ka && backend isa CPU && g_src isa Array
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(axis, k_b, h + kt)
            _cell_mag_face_bc!(g_src, I_b, lat_m, refl, mspec, axis, inward, vc)
        end
    else
        k = _mag_face_2d_kernel!(backend)
        k(g_src, lat_m, refl, mspec, h, N_ax, axis, side, inward, vc; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::NonPeriodicDomainBC, g_src, grid::UniformGrid{3, FT}, lat_m::VelocitySet{3, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {Qm, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat_m, axis)
    if bc isa FreeSlipBoundary
        N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
        k_g = side == 1 ? h : (h + N_ax + 1)
        if !use_ka && backend isa CPU && g_src isa Array
            @_cpu_batch for lin in 1:(N1_tot * N2_tot)
                k1 = mod1(lin, N1_tot)
                k2 = fld1(lin, N1_tot)
                _direct_mag_free_slip_cell!(
                    g_src, _make_ci_3d(axis, k_g, k1, k2), _make_ci_3d(axis, k_b, k1, k2), lat_m, refl, axis, inward, vc,
                )
            end
        else
            k = _mag_fs_face_3d_kernel!(backend)
            k(g_src, lat_m, refl, h, N_ax, axis, side, inward, vc; ndrange = (N1_tot, N2_tot))
        end
        return nothing
    end
    N1, N2 = grid.N[t1], grid.N[t2]
    mspec = _mag_bc_spec(bc)
    if !use_ka && backend isa CPU && g_src isa Array
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
            _cell_mag_face_bc!(g_src, I_b, lat_m, refl, mspec, axis, inward, vc)
        end
    else
        k = _mag_face_3d_kernel!(backend)
        k(g_src, lat_m, refl, mspec, h, N_ax, axis, side, inward, vc; ndrange = (N1, N2))
    end
    return nothing
end

@inline _apply_mag_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary}, g_src, grid, lat_m, ax, side, vc, backend, use_ka
) = _apply_face_mag_bc!(bc, g_src, grid, lat_m, ax, side, vc, backend, use_ka)
@inline _apply_mag_wall_only!(::AbstractDomainBC, g_src, grid, lat_m, ax, side, vc, backend, use_ka) = nothing

@inline _apply_mag_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        ExtrapolationOutflowBoundary,
    },
    g_src, B0_arr, grid, lat_m, ax, side, vc, backend, use_ka, ch2, u_shift
) = _apply_face_mag_bc!(bc, g_src, grid, lat_m, ax, side, vc, backend, use_ka)
@inline _apply_mag_open_only!(
    bc::SupersonicInflowBoundary,
    g_src, B0_arr, grid, lat_m, ax, side, vc, backend, use_ka, ch2, u_shift
) = _apply_face_mag_bc!(
    bc, g_src, grid, lat_m, ax, side, vc, backend, use_ka; ch2 = ch2, u_shift = u_shift, B0_arr = B0_arr,
)
@inline _apply_mag_open_only!(::AbstractDomainBC, g_src, B0_arr, grid, lat_m, ax, side, vc, backend, use_ka, ch2, u_shift) = nothing

"""
    apply_magnetic_bcs!(g_src, grid, lat_m, bcs, vc, backend; use_ka=false, ch2=lat_m.cs2, u_shift=zero, B0_arr=nothing)

Apply ghost halo boundary conditions for Dellar's vector magnetic distribution `g_k`.
When `B0_arr` is supplied with `SupersonicInflowBoundary`, ghost equilibrium uses
`B_tot = B_in + B0`.
"""
function apply_magnetic_bcs!(
        g_src::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        lat_m::VelocitySet{1, Qm, FT},
        bcs::DomainBoundaries{1},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
        ch2::FT = lat_m.cs2,
        u_shift::SVector{C, FT} = zero(SVector{C, FT}),
        B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 3)
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_mag_sweep!(g_src, grid, Qm, C_mag, backend, use_ka)
    else
        if bcs.faces[1] isa SupersonicInflowBoundary
            _apply_face_mag_bc!(
                bcs.faces[1], g_src, grid, lat_m, 1, 1, vc, backend, use_ka;
                ch2 = ch2, u_shift = u_shift, B0_arr = B0_arr,
            )
        else
            _apply_face_mag_bc!(bcs.faces[1], g_src, grid, lat_m, 1, 1, vc, backend, use_ka)
        end
        if bcs.faces[2] isa SupersonicInflowBoundary
            _apply_face_mag_bc!(
                bcs.faces[2], g_src, grid, lat_m, 1, 2, vc, backend, use_ka;
                ch2 = ch2, u_shift = u_shift, B0_arr = B0_arr,
            )
        else
            _apply_face_mag_bc!(bcs.faces[2], g_src, grid, lat_m, 1, 2, vc, backend, use_ka)
        end
    end
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_magnetic_bcs!(
        g_src::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        lat_m::VelocitySet{2, Qm, FT},
        bcs::DomainBoundaries{2},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
        ch2::FT = lat_m.cs2,
        u_shift::SVector{C, FT} = zero(SVector{C, FT}),
        B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 4)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_mag_sweep!(
            g_src, grid, Qm, C_mag, backend, use_ka; per_x = per_x, per_y = per_y
        )
    end
    _apply_mag_wall_only!(bcs.faces[1], g_src, grid, lat_m, 1, 1, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[2], g_src, grid, lat_m, 1, 2, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[3], g_src, grid, lat_m, 2, 1, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[4], g_src, grid, lat_m, 2, 2, vc, backend, use_ka)
    _apply_mag_open_only!(bcs.faces[1], g_src, B0_arr, grid, lat_m, 1, 1, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[2], g_src, B0_arr, grid, lat_m, 1, 2, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[3], g_src, B0_arr, grid, lat_m, 2, 1, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[4], g_src, B0_arr, grid, lat_m, 2, 2, vc, backend, use_ka, ch2, u_shift)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_magnetic_bcs!(
        g_src::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        lat_m::VelocitySet{3, Qm, FT},
        bcs::DomainBoundaries{3},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
        ch2::FT = lat_m.cs2,
        u_shift::SVector{C, FT} = zero(SVector{C, FT}),
        B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 5)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_mag_sweep!(
            g_src, grid, Qm, C_mag, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z
        )
    end
    _apply_mag_wall_only!(bcs.faces[1], g_src, grid, lat_m, 1, 1, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[2], g_src, grid, lat_m, 1, 2, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[3], g_src, grid, lat_m, 2, 1, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[4], g_src, grid, lat_m, 2, 2, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[5], g_src, grid, lat_m, 3, 1, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[6], g_src, grid, lat_m, 3, 2, vc, backend, use_ka)
    _apply_mag_open_only!(bcs.faces[1], g_src, B0_arr, grid, lat_m, 1, 1, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[2], g_src, B0_arr, grid, lat_m, 1, 2, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[3], g_src, B0_arr, grid, lat_m, 2, 1, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[4], g_src, B0_arr, grid, lat_m, 2, 2, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[5], g_src, B0_arr, grid, lat_m, 3, 1, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[6], g_src, B0_arr, grid, lat_m, 3, 2, vc, backend, use_ka, ch2, u_shift)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Scalar periodic sweeps (for compressible rho, p, T ghost halos)
# ------------------------------------------------------------------------------
function _periodic_fill_scalar_axis1_cpu!(arr::Array{FT}, grid::UniformGrid{1, FT}) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    @inbounds for g in 1:h
        arr[g] = arr[g + Nx]
        arr[h + Nx + g] = arr[h + g]
    end
    return nothing
end

function _periodic_fill_scalar_axis1_cpu!(arr::Array{FT}, grid::UniformGrid{2, FT}) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    Ny_tot = grid.N_tot[2]
    @_cpu_batch for iy in 1:Ny_tot
        @inbounds for g in 1:h
            arr[g, iy] = arr[g + Nx, iy]
            arr[h + Nx + g, iy] = arr[h + g, iy]
        end
    end
    return nothing
end

function _periodic_fill_scalar_axis2_cpu!(arr::Array{FT}, grid::UniformGrid{2, FT}) where {FT}
    h = grid.halo
    Nx_tot = grid.N_tot[1]
    Ny = grid.N[2]
    @_cpu_batch for ix in 1:Nx_tot
        @inbounds for g in 1:h
            arr[ix, g] = arr[ix, g + Ny]
            arr[ix, h + Ny + g] = arr[ix, h + g]
        end
    end
    return nothing
end

function _periodic_fill_scalar_axis1_cpu!(arr::Array{FT}, grid::UniformGrid{3, FT}) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    Ny_tot = grid.N_tot[2]
    Nz_tot = grid.N_tot[3]
    @_cpu_batch for iz in 1:Nz_tot
        @inbounds for iy in 1:Ny_tot, g in 1:h
            arr[g, iy, iz] = arr[g + Nx, iy, iz]
            arr[h + Nx + g, iy, iz] = arr[h + g, iy, iz]
        end
    end
    return nothing
end

function _periodic_fill_scalar_axis2_cpu!(arr::Array{FT}, grid::UniformGrid{3, FT}) where {FT}
    h = grid.halo
    Nx_tot = grid.N_tot[1]
    Ny = grid.N[2]
    Nz_tot = grid.N_tot[3]
    @_cpu_batch for iz in 1:Nz_tot
        @inbounds for g in 1:h, ix in 1:Nx_tot
            arr[ix, g, iz] = arr[ix, g + Ny, iz]
            arr[ix, h + Ny + g, iz] = arr[ix, h + g, iz]
        end
    end
    return nothing
end

function _periodic_fill_scalar_axis3_cpu!(arr::Array{FT}, grid::UniformGrid{3, FT}) where {FT}
    h = grid.halo
    Nx_tot = grid.N_tot[1]
    Ny_tot = grid.N_tot[2]
    Nz = grid.N[3]
    @_cpu_batch for iy in 1:Ny_tot
        @inbounds for g in 1:h, ix in 1:Nx_tot
            arr[ix, iy, g] = arr[ix, iy, g + Nz]
            arr[ix, iy, h + Nz + g] = arr[ix, iy, h + g]
        end
    end
    return nothing
end

@kernel function _periodic_scalar_axis1_1d_kernel!(arr, h::Int, Nx::Int)
    g = @index(Global, Linear)
    @inbounds begin
        arr[g] = arr[g + Nx]
        arr[h + Nx + g] = arr[h + g]
    end
end

@kernel function _periodic_scalar_axis1_2d_kernel!(arr, h::Int, Nx::Int)
    g, iy = @index(Global, NTuple)
    @inbounds begin
        arr[g, iy] = arr[g + Nx, iy]
        arr[h + Nx + g, iy] = arr[h + g, iy]
    end
end

@kernel function _periodic_scalar_axis2_2d_kernel!(arr, h::Int, Ny::Int)
    ix, g = @index(Global, NTuple)
    @inbounds begin
        arr[ix, g] = arr[ix, g + Ny]
        arr[ix, h + Ny + g] = arr[ix, h + g]
    end
end

@kernel function _periodic_scalar_axis1_3d_kernel!(arr, h::Int, Nx::Int)
    g, iy, iz = @index(Global, NTuple)
    @inbounds begin
        arr[g, iy, iz] = arr[g + Nx, iy, iz]
        arr[h + Nx + g, iy, iz] = arr[h + g, iy, iz]
    end
end

@kernel function _periodic_scalar_axis2_3d_kernel!(arr, h::Int, Ny::Int)
    ix, g, iz = @index(Global, NTuple)
    @inbounds begin
        arr[ix, g, iz] = arr[ix, g + Ny, iz]
        arr[ix, h + Ny + g, iz] = arr[ix, h + g, iz]
    end
end

@kernel function _periodic_scalar_axis3_3d_kernel!(arr, h::Int, Nz::Int)
    ix, iy, g = @index(Global, NTuple)
    @inbounds begin
        arr[ix, iy, g] = arr[ix, iy, g + Nz]
        arr[ix, iy, h + Nz + g] = arr[ix, iy, h + g]
    end
end

function _apply_periodic_scalar_sweep!(
        arr::AbstractArray{FT}, grid::UniformGrid{1, FT}, backend, use_ka::Bool
    ) where {FT}
    if !use_ka && backend isa CPU && arr isa Array
        _periodic_fill_scalar_axis1_cpu!(arr, grid)
    else
        k1 = _periodic_scalar_axis1_1d_kernel!(backend)
        k1(arr, grid.halo, grid.N[1]; ndrange = (grid.halo,))
    end
    return nothing
end

function _apply_periodic_scalar_sweep!(
        arr::AbstractArray{FT}, grid::UniformGrid{2, FT}, backend, use_ka::Bool;
        per_x::Bool = true, per_y::Bool = true,
    ) where {FT}
    if !use_ka && backend isa CPU && arr isa Array
        per_x && _periodic_fill_scalar_axis1_cpu!(arr, grid)
        per_y && _periodic_fill_scalar_axis2_cpu!(arr, grid)
    else
        if per_x
            k1 = _periodic_scalar_axis1_2d_kernel!(backend)
            k1(arr, grid.halo, grid.N[1]; ndrange = (grid.halo, grid.N_tot[2]))
        end
        if per_y
            k2 = _periodic_scalar_axis2_2d_kernel!(backend)
            k2(arr, grid.halo, grid.N[2]; ndrange = (grid.N_tot[1], grid.halo))
        end
    end
    return nothing
end

function _apply_periodic_scalar_sweep!(
        arr::AbstractArray{FT}, grid::UniformGrid{3, FT}, backend, use_ka::Bool;
        per_x::Bool = true, per_y::Bool = true, per_z::Bool = true,
    ) where {FT}
    if !use_ka && backend isa CPU && arr isa Array
        per_x && _periodic_fill_scalar_axis1_cpu!(arr, grid)
        per_y && _periodic_fill_scalar_axis2_cpu!(arr, grid)
        per_z && _periodic_fill_scalar_axis3_cpu!(arr, grid)
    else
        if per_x
            k1 = _periodic_scalar_axis1_3d_kernel!(backend)
            k1(arr, grid.halo, grid.N[1]; ndrange = (grid.halo, grid.N_tot[2], grid.N_tot[3]))
        end
        if per_y
            k2 = _periodic_scalar_axis2_3d_kernel!(backend)
            k2(arr, grid.halo, grid.N[2]; ndrange = (grid.N_tot[1], grid.halo, grid.N_tot[3]))
        end
        if per_z
            k3 = _periodic_scalar_axis3_3d_kernel!(backend)
            k3(arr, grid.halo, grid.N[3]; ndrange = (grid.N_tot[1], grid.N_tot[2], grid.halo))
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Total-energy h_i boundary conditions & compressible macroscopic ghost fills
# ------------------------------------------------------------------------------
@inline function _wall_energy_flux_adiabatic!(
        h_src,
        u_arr,
        p_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        u_wall::SVector{C, FT},
        cparams::CompressibleParams{D, C, FT},
        axis::Int,
        inward_sign::Int,
        vc::Val{C},
    ) where {D, Q, C, FT}
    u_w_tilde = u_wall - cparams.U0_ft
    w_speed_sq = zero(FT)
    @inbounds for a in 1:C
        w_speed_sq = @_fma(u_w_tilde[a], u_w_tilde[a], w_speed_sq)
    end
    if w_speed_sq == zero(FT)
        @inbounds for q in 1:Q
            if lat.c[axis, q] * inward_sign > 0
                I_g = _shift_ci(I_b, lat, q)
                oq = lat.opp[q]
                _set_pop!(h_src, I_g, q, _get_pop(h_src, I_b, oq))
            end
        end
    else
        I_2 = _adj_interior_ci(I_b, axis, inward_sign)
        u_b = _read_u_vec(u_arr, I_b, vc)
        u_2 = _read_u_vec(u_arr, I_2, vc)
        p_b = max(_get_rho(p_arr, I_b), cparams.p_floor)
        mu_w = cparams.constant_transport ? cparams.mu_0_visc : p_b * (cparams.tau_f - FT(0.5))
        q_E_wall = zero(FT)
        @inbounds for a in 1:C
            du_da = FT(inward_sign) * (FT(3) * u_b[a] - (FT(1) / FT(3)) * u_2[a] - (FT(8) / FT(3)) * u_wall[a])
            tau_na = (a == axis) ? (FT(4) / FT(3)) * mu_w * du_da : mu_w * du_da
            q_E_wall -= u_w_tilde[a] * tau_na
        end
        pref = FT(2) * lat.inv_cs2 * q_E_wall
        @inbounds for q in 1:Q
            if lat.c[axis, q] * inward_sign > 0
                I_g = _shift_ci(I_b, lat, q)
                oq = lat.opp[q]
                val = @_fma(pref * lat.w[q], FT(lat.c[axis, q]), _get_pop(h_src, I_b, oq))
                _set_pop!(h_src, I_g, q, val)
            end
        end
    end
    return nothing
end

@inline function _cell_energy_face_bc!(
        h_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        bc::ThermalWallBoundary{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        axis::Int,
        inward_sign::Int,
        vc::Val{C},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    if bc.adiabatic
        _wall_energy_flux_adiabatic!(
            h_src, u_arr, p_arr, I_b, lat, bc.u_wall, cparams, axis, inward_sign, vc,
        )
    else
        p_w = max(_get_rho(p_arr, I_b), cparams.p_floor)
        rho_w = max(p_w / (cparams.R_gas * bc.T_wall), cparams.rho_floor)
        u_w_tilde = bc.u_wall - cparams.U0_ft
        B_evol_w = HasMHD ? _read_u_vec(B_arr, I_b, vc) : zero(SVector{C, FT})
        B0_w = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, I_b, vc) : zero(SVector{C, FT})
        u_sq = zero(FT)
        b_sq = zero(FT)
        @inbounds for a in 1:C
            u_sq = @_fma(u_w_tilde[a], u_w_tilde[a], u_sq)
            if HasMHD
                b_sq = @_fma(B_evol_w[a], B_evol_w[a], b_sq)
            end
        end
        E_w_tilde = p_w / (cparams.gamma - one(FT)) + FT(0.5) * rho_w * u_sq +
            (HasMHD ? FT(0.5) * cparams.inv_mu0 * b_sq : zero(FT))
        q_Ew, R_Ew = compute_energy_flux_and_tensor(
            E_w_tilde, rho_w, u_w_tilde, p_w, B_evol_w, B0_w, cparams.inv_mu0, lat.cs2,
            Val(D), Val(HasMHD), Val(SplitB0),
        )
        @inbounds for q in 1:Q
            if lat.c[axis, q] * inward_sign > 0
                I_g = _shift_ci(I_b, lat, q)
                oq = lat.opp[q]
                h_eq_q = equilibrium_energy(lat, q, E_w_tilde, q_Ew, R_Ew)
                h_eq_oq = equilibrium_energy(lat, oq, E_w_tilde, q_Ew, R_Ew)
                _set_pop!(h_src, I_g, q, h_eq_q + h_eq_oq - _get_pop(h_src, I_b, oq))
            end
        end
    end
    return nothing
end

@inline function _cell_energy_face_bc!(
        h_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        bc::Union{BounceBackBoundary{C, FT}, InsulatingWallBoundary{C, FT}, ConductingWallBoundary{C, FT}},
        cparams::CompressibleParams{D, C, FT},
        axis::Int,
        inward_sign::Int,
        vc::Val{C},
    ) where {D, Q, C, FT}
    _wall_energy_flux_adiabatic!(
        h_src, u_arr, p_arr, I_b, lat, bc.u_wall, cparams, axis, inward_sign, vc,
    )
    return nothing
end

@inline function _cell_energy_face_bc!(
        h_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        ::FreeSlipBoundary,
        cparams::CompressibleParams{D, C, FT},
        axis::Int,
        inward_sign::Int,
        vc::Val{C},
    ) where {D, Q, C, FT}
    _cell_free_slip!(h_src, I_b, lat, refl, axis, inward_sign)
    return nothing
end

@inline function _cell_energy_face_bc!(
        h_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        ::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        cparams::CompressibleParams{D, C, FT},
        axis::Int,
        inward_sign::Int,
        vc::Val{C},
    ) where {D, Q, C, FT}
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            I_g = _shift_ci(I_b, lat, q)
            _set_pop!(h_src, I_g, q, _get_pop(h_src, I_b, q))
        end
    end
    return nothing
end

@kernel function _energy_face_2d_kernel!(
        h_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), B_arr, B0_arr,
        lat::VelocitySet{2, Q, FT}, refl::SVector{Q, Int}, bc,
        cparams::CompressibleParams{2, C, FT}, h::Int, N_ax::Int,
        axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_energy_face_bc!(
        h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, I_b, lat, refl, bc, cparams,
        axis, inward_sign, vc,
    )
end

@kernel function _energy_face_3d_kernel!(
        h_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), B_arr, B0_arr,
        lat::VelocitySet{3, Q, FT}, refl::SVector{Q, Int}, bc,
        cparams::CompressibleParams{3, C, FT}, h::Int, N_ax::Int,
        axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
    _cell_energy_face_bc!(
        h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, I_b, lat, refl, bc, cparams,
        axis, inward_sign, vc,
    )
end

function _apply_face_energy_bc!(
        ::PeriodicBoundary, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid, lat, cparams, axis::Int, side::Int, vc, backend, use_ka::Bool
    )
    return nothing
end
@inline function _apply_face_energy_bc!(
        ::InternalRankBoundary, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid, lat, cparams, axis::Int, side::Int, vc, backend, use_ka::Bool
    )
    return nothing
end

@kernel function _energy_face_1d_kernel!(
        h_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr),
        lat::VelocitySet{1, Q, FT}, refl::SVector{Q, Int}, bc,
        cparams::CompressibleParams{1, C, FT}, k_b::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_energy_face_bc!(
            h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_b), lat, refl, bc, cparams,
            1, inward_sign, vc,
        )
    end
end

function _apply_face_energy_bc!(
        bc::NonPeriodicDomainBC, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {Q, C, FT}
    if bc isa FreeSlipBoundary
        _apply_face_pop_bc!(bc, h_src, rho_arr, u_arr, grid, lat, axis, side, vc, backend, use_ka)
        return nothing
    end
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, 1)
    if !use_ka && backend isa CPU && h_src isa Array
        _cell_energy_face_bc!(
            h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_b), lat, refl, bc, cparams,
            1, inward, vc,
        )
    else
        k = _energy_face_1d_kernel!(backend)
        k(h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, refl, bc, cparams, k_b, inward, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_energy_bc!(
        bc::NonPeriodicDomainBC, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {Q, C, FT}
    if bc isa FreeSlipBoundary
        _apply_face_pop_bc!(bc, h_src, rho_arr, u_arr, grid, lat, axis, side, vc, backend, use_ka)
        return nothing
    end
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, axis)
    if !use_ka && backend isa CPU && h_src isa Array
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(axis, k_b, h + kt)
            _cell_energy_face_bc!(
                h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, I_b, lat, refl, bc, cparams,
                axis, inward, vc,
            )
        end
    else
        k = _energy_face_2d_kernel!(backend)
        k(
            h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, refl, bc, cparams,
            h, N_ax, axis, side, inward, vc; ndrange = (Nt,),
        )
    end
    return nothing
end

function _apply_face_energy_bc!(
        bc::NonPeriodicDomainBC, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {Q, C, FT}
    if bc isa FreeSlipBoundary
        _apply_face_pop_bc!(bc, h_src, rho_arr, u_arr, grid, lat, axis, side, vc, backend, use_ka)
        return nothing
    end
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, axis)
    if !use_ka && backend isa CPU && h_src isa Array
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
            _cell_energy_face_bc!(
                h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, I_b, lat, refl, bc, cparams,
                axis, inward, vc,
            )
        end
    else
        k = _energy_face_3d_kernel!(backend)
        k(
            h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, refl, bc, cparams,
            h, N_ax, axis, side, inward, vc; ndrange = (N1, N2),
        )
    end
    return nothing
end

@inline _apply_energy_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary},
    h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka
) = _apply_face_energy_bc!(bc, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka)
@inline _apply_energy_wall_only!(::AbstractDomainBC, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka) = nothing

@inline _apply_energy_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        SupersonicInflowBoundary,
        ExtrapolationOutflowBoundary,
    },
    h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka
) = _apply_face_energy_bc!(bc, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka)
@inline _apply_energy_open_only!(::AbstractDomainBC, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka) = nothing

"""
    apply_energy_bcs!(h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, bcs,
                      cparams, vc, backend; use_ka=false)

Apply periodic, isothermal anti-bounce-back, adiabatic bounce-back (with moving wall
viscous work), free-slip, or open-face boundary conditions on total energy `h_src`.
"""
function apply_energy_bcs!(
        h_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        bcs::DomainBoundaries{1},
        cparams::CompressibleParams{1, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, C, FT}
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(h_src, grid, Q, backend, use_ka)
    else
        _apply_face_energy_bc!(bcs.faces[1], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
        _apply_face_energy_bc!(bcs.faces[2], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    end
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_energy_bcs!(
        h_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        bcs::DomainBoundaries{2},
        cparams::CompressibleParams{2, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, C, FT}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(h_src, grid, Q, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    _apply_energy_wall_only!(bcs.faces[1], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[2], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[3], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 1, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[4], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 2, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[1], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[2], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[3], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 1, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[4], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 2, vc, backend, use_ka)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_energy_bcs!(
        h_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        bcs::DomainBoundaries{3},
        cparams::CompressibleParams{3, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, C, FT}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_sweep!(
            h_src, grid, Q, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z
        )
    end
    _apply_energy_wall_only!(bcs.faces[1], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[2], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[3], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 1, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[4], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 2, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[5], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 3, 1, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[6], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 3, 2, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[1], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[2], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[3], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 1, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[4], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 2, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[5], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 3, 1, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[6], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 3, 2, vc, backend, use_ka)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

# Macroscopic ghost cell fills for compressible finite-difference stencils
@inline function _set_scalar!(arr, I::CartesianIndex{1}, v)
    @inbounds arr[I[1]] = v
    return nothing
end
@inline function _set_scalar!(arr, I::CartesianIndex{2}, v)
    @inbounds arr[I[1], I[2]] = v
    return nothing
end
@inline function _set_scalar!(arr, I::CartesianIndex{3}, v)
    @inbounds arr[I[1], I[2], I[3]] = v
    return nothing
end

@inline function _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        bc::ThermalWallBoundary{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD},
        axis::Int,
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    _set_ghost_u_cell!(u_arr, I_g, I_b, I_2, bc.u_wall, axis, vc)
    p_b = _get_rho(p_arr, I_b)
    _set_scalar!(p_arr, I_g, p_b)
    if bc.adiabatic
        _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
        _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    else
        T_b = _get_rho(T_arr, I_b)
        T_g = max(FT(2) * bc.T_wall - T_b, FT(0.1) * bc.T_wall)
        rho_g = max(p_b / (cparams.R_gas * T_g), cparams.rho_floor)
        _set_scalar!(T_arr, I_g, T_g)
        _set_scalar!(rho_arr, I_g, rho_g)
    end
    if HasMHD
        @inbounds for a in 1:C
            _set_u_comp!(B_arr, I_g, a, _get_u_comp(B_arr, I_b, a))
        end
    end
    return nothing
end

@inline function _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        bc::BounceBackBoundary{C, FT},
        ::CompressibleParams{D, C, FT, HasMHD},
        axis::Int,
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    _set_ghost_u_cell!(u_arr, I_g, I_b, I_2, bc.u_wall, axis, vc)
    _set_scalar!(p_arr, I_g, _get_rho(p_arr, I_b))
    _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
    _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    if HasMHD
        @inbounds for a in 1:C
            _set_u_comp!(B_arr, I_g, a, _get_u_comp(B_arr, I_b, a))
        end
    end
    return nothing
end

@inline function _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        bc::InsulatingWallBoundary{C, FT},
        ::CompressibleParams{D, C, FT, HasMHD},
        axis::Int,
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    _set_ghost_u_cell!(u_arr, I_g, I_b, I_2, bc.u_wall, axis, vc)
    _set_scalar!(p_arr, I_g, _get_rho(p_arr, I_b))
    _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
    _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    if HasMHD
        @inbounds for a in 1:C
            _set_u_comp!(B_arr, I_g, a, FT(2) * bc.B_wall[a] - _get_u_comp(B_arr, I_b, a))
        end
    end
    return nothing
end

@inline function _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        bc::ConductingWallBoundary{C, FT},
        ::CompressibleParams{D, C, FT, HasMHD},
        axis::Int,
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    _set_ghost_u_cell!(u_arr, I_g, I_b, I_2, bc.u_wall, axis, vc)
    _set_scalar!(p_arr, I_g, _get_rho(p_arr, I_b))
    _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
    _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    if HasMHD
        @inbounds for a in 1:C
            Bb = _get_u_comp(B_arr, I_b, a)
            _set_u_comp!(B_arr, I_g, a, a == axis ? (FT(2) * bc.Bn_wall - Bb) : Bb)
        end
    end
    return nothing
end

@inline function _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        bc::FreeSlipBoundary,
        ::CompressibleParams{D, C, FT, HasMHD},
        axis::Int,
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    _set_ghost_u_cell!(u_arr, I_g, I_b, I_2, bc, axis, vc)
    _set_scalar!(p_arr, I_g, _get_rho(p_arr, I_b))
    _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
    _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    if HasMHD
        @inbounds for a in 1:C
            Bb = _get_u_comp(B_arr, I_b, a)
            _set_u_comp!(B_arr, I_g, a, a == axis ? -Bb : Bb)
        end
    end
    return nothing
end

@inline function _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        ::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        ::CompressibleParams{D, C, FT, HasMHD},
        axis::Int,
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    _set_ghost_u_cell!(u_arr, I_g, I_b, I_2, Val(:extrapolate), axis, vc)
    _set_scalar!(p_arr, I_g, _get_rho(p_arr, I_b))
    _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
    _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    if HasMHD
        @inbounds for a in 1:C
            _set_u_comp!(B_arr, I_g, a, _get_u_comp(B_arr, I_b, a))
        end
    end
    return nothing
end

@kernel function _comp_macro_2d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams::CompressibleParams{2, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}
    ) where {C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        _make_ci_2d(axis, k_g, h + kt), _make_ci_2d(axis, k_b, h + kt), _make_ci_2d(axis, k_2, h + kt),
        bc, cparams, axis, vc,
    )
end

@kernel function _comp_macro_3d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams::CompressibleParams{3, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}
    ) where {C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        _make_ci_3d(axis, k_g, h + k1, h + k2), _make_ci_3d(axis, k_b, h + k1, h + k2),
        _make_ci_3d(axis, k_2, h + k1, h + k2),
        bc, cparams, axis, vc,
    )
end

function _apply_face_comp_macro_bc!(
        ::PeriodicBoundary, rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid, cparams, axis, side, vc, backend, use_ka
    )
    return nothing
end
@inline function _apply_face_comp_macro_bc!(
        ::InternalRankBoundary, rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid, cparams, axis, side, vc, backend, use_ka
    )
    return nothing
end

@kernel function _comp_macro_1d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams::CompressibleParams{1, C, FT},
        k_g::Int, k_b::Int, k_2::Int, vc::Val{C}
    ) where {C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _set_ghost_macro_cell!(
            rho_arr, u_arr, p_arr, T_arr, B_arr,
            CartesianIndex(k_g), CartesianIndex(k_b), CartesianIndex(k_2),
            bc, cparams, 1, vc,
        )
    end
end

function _apply_face_comp_macro_bc!(
        bc::NonPeriodicDomainBC, rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{1, FT}, cparams::CompressibleParams{1, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {C, FT}
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k_g = side == 1 ? h : (h + Nx + 1)
    k_2 = side == 1 ? min(h + 2, h + Nx) : max(h + Nx - 1, h + 1)
    if !use_ka && backend isa CPU && rho_arr isa Array
        _set_ghost_macro_cell!(
            rho_arr, u_arr, p_arr, T_arr, B_arr,
            CartesianIndex(k_g), CartesianIndex(k_b), CartesianIndex(k_2),
            bc, cparams, 1, vc,
        )
    else
        k = _comp_macro_1d_kernel!(backend)
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams, k_g, k_b, k_2, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_comp_macro_bc!(
        bc::NonPeriodicDomainBC, rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{2, FT}, cparams::CompressibleParams{2, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    if !use_ka && backend isa CPU && rho_arr isa Array
        @_cpu_batch for kt in 1:Nt
            _set_ghost_macro_cell!(
                rho_arr, u_arr, p_arr, T_arr, B_arr,
                _make_ci_2d(axis, k_g, h + kt), _make_ci_2d(axis, k_b, h + kt), _make_ci_2d(axis, k_2, h + kt),
                bc, cparams, axis, vc,
            )
        end
    else
        k = _comp_macro_2d_kernel!(backend)
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams, h, N_ax, axis, side, vc; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_comp_macro_bc!(
        bc::NonPeriodicDomainBC, rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{3, FT}, cparams::CompressibleParams{3, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    if !use_ka && backend isa CPU && rho_arr isa Array
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            _set_ghost_macro_cell!(
                rho_arr, u_arr, p_arr, T_arr, B_arr,
                _make_ci_3d(axis, k_g, h + k1, h + k2), _make_ci_3d(axis, k_b, h + k1, h + k2),
                _make_ci_3d(axis, k_2, h + k1, h + k2),
                bc, cparams, axis, vc,
            )
        end
    else
        k = _comp_macro_3d_kernel!(backend)
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams, h, N_ax, axis, side, vc; ndrange = (N1, N2))
    end
    return nothing
end

@kernel function _psi_face_2d_kernel!(psi_arr, val_or_copy, is_inflow::Bool, h::Int, N_ax::Int, axis::Int, side::Int)
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, kt)
    pv = is_inflow ? val_or_copy : _get_rho(psi_arr, I_b)
    @inbounds for g in 1:h
        _set_scalar!(psi_arr, _make_ci_2d(axis, k0 + g, kt), pv)
    end
end

@kernel function _psi_face_3d_kernel!(psi_arr, val_or_copy, is_inflow::Bool, h::Int, N_ax::Int, axis::Int, side::Int)
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, k1, k2)
    pv = is_inflow ? val_or_copy : _get_rho(psi_arr, I_b)
    @inbounds for g in 1:h
        _set_scalar!(psi_arr, _make_ci_3d(axis, k0 + g, k1, k2), pv)
    end
end

function _apply_face_psi_bc!(::PeriodicBoundary, psi_arr, grid, axis::Int, side::Int, backend, use_ka::Bool)
    return nothing
end
@inline function _apply_face_psi_bc!(::InternalRankBoundary, psi_arr, grid, axis::Int, side::Int, backend, use_ka::Bool)
    return nothing
end

@kernel function _psi_face_1d_kernel!(psi_arr, val_or_copy, is_inflow::Bool, h::Int, k_b::Int, k0::Int)
    idx = @index(Global, Linear)
    if idx == 1
        pv = is_inflow ? val_or_copy : _get_rho(psi_arr, CartesianIndex(k_b))
        @inbounds for g in 1:h
            _set_scalar!(psi_arr, CartesianIndex(k0 + g), pv)
        end
    end
end

function _apply_face_psi_bc!(
        bc::Union{NonPeriodicDomainBC, SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        psi_arr, grid::UniformGrid{1, FT}, axis::Int, side::Int, backend, use_ka::Bool
    ) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k0 = side == 1 ? 0 : (h + Nx)
    is_inflow = bc isa SupersonicInflowBoundary
    cval = is_inflow ? FT(bc.psi_in) : zero(FT)
    if !use_ka && backend isa CPU && psi_arr isa Array
        pv = is_inflow ? cval : _get_rho(psi_arr, CartesianIndex(k_b))
        for g in 1:h
            _set_scalar!(psi_arr, CartesianIndex(k0 + g), pv)
        end
    else
        k = _psi_face_1d_kernel!(backend)
        k(psi_arr, cval, is_inflow, h, k_b, k0; ndrange = (1,))
    end
    return nothing
end

function _apply_face_psi_bc!(
        bc::Union{NonPeriodicDomainBC, SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        psi_arr, grid::UniformGrid{2, FT}, axis::Int, side::Int, backend, use_ka::Bool
    ) where {FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    is_inflow = bc isa SupersonicInflowBoundary
    cval = is_inflow ? FT(bc.psi_in) : zero(FT)
    if !use_ka && backend isa CPU && psi_arr isa Array
        @_cpu_batch for kt in 1:Nt_tot
            I_b = _make_ci_2d(axis, k_b, kt)
            pv = is_inflow ? cval : _get_rho(psi_arr, I_b)
            for g in 1:h
                _set_scalar!(psi_arr, _make_ci_2d(axis, k0 + g, kt), pv)
            end
        end
    else
        k = _psi_face_2d_kernel!(backend)
        k(psi_arr, cval, is_inflow, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_psi_bc!(
        bc::Union{NonPeriodicDomainBC, SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        psi_arr, grid::UniformGrid{3, FT}, axis::Int, side::Int, backend, use_ka::Bool
    ) where {FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    is_inflow = bc isa SupersonicInflowBoundary
    cval = is_inflow ? FT(bc.psi_in) : zero(FT)
    if !use_ka && backend isa CPU && psi_arr isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            I_b = _make_ci_3d(axis, k_b, k1, k2)
            pv = is_inflow ? cval : _get_rho(psi_arr, I_b)
            for g in 1:h
                _set_scalar!(psi_arr, _make_ci_3d(axis, k0 + g, k1, k2), pv)
            end
        end
    else
        k = _psi_face_3d_kernel!(backend)
        k(psi_arr, cval, is_inflow, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

"""
    apply_compressible_macro_bcs!(rho_arr, u_arr, p_arr, T_arr, B_arr, psi_arr, grid, bcs,
                                  cparams, vc, backend; use_ka=false)

Synchronize 1-cell ghost halos of macroscopic arrays `(rho, u, p, T, B, psi)` for Pass-2
compressible centered finite differences (`∇u`, `∇T`, `∇ρ`, `Φ_cubic`, shock sensor).
"""
function apply_compressible_macro_bcs!(
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        T_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        psi_arr::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        bcs::DomainBoundaries{1},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0, HasGLM},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {C, FT, HasMHD, SplitB0, HasGLM}
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_scalar_sweep!(rho_arr, grid, backend, use_ka)
        _apply_periodic_scalar_sweep!(p_arr, grid, backend, use_ka)
        _apply_periodic_scalar_sweep!(T_arr, grid, backend, use_ka)
        _apply_periodic_sweep!(u_arr, grid, C, backend, use_ka)
        HasMHD && _apply_periodic_sweep!(B_arr, grid, C, backend, use_ka)
        HasGLM && _apply_periodic_scalar_sweep!(psi_arr, grid, backend, use_ka)
    else
        _apply_face_comp_macro_bc!(bcs.faces[1], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 1, 1, vc, backend, use_ka)
        _apply_face_comp_macro_bc!(bcs.faces[2], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 1, 2, vc, backend, use_ka)
        if HasGLM
            _apply_face_psi_bc!(bcs.faces[1], psi_arr, grid, 1, 1, backend, use_ka)
            _apply_face_psi_bc!(bcs.faces[2], psi_arr, grid, 1, 2, backend, use_ka)
        end
    end
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

@inline _apply_macro_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary},
    rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, ax, side, vc, backend, use_ka
) = _apply_face_comp_macro_bc!(bc, rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, ax, side, vc, backend, use_ka)
@inline _apply_macro_wall_only!(::AbstractDomainBC, rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, ax, side, vc, backend, use_ka) = nothing

@inline _apply_macro_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        SupersonicInflowBoundary,
        ExtrapolationOutflowBoundary,
    },
    rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, ax, side, vc, backend, use_ka
) = _apply_face_comp_macro_bc!(bc, rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, ax, side, vc, backend, use_ka)
@inline _apply_macro_open_only!(::AbstractDomainBC, rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, ax, side, vc, backend, use_ka) = nothing

function apply_compressible_macro_bcs!(
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        T_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        psi_arr::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        bcs::DomainBoundaries{2},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0, HasGLM},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {C, FT, HasMHD, SplitB0, HasGLM}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_scalar_sweep!(rho_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y)
        _apply_periodic_scalar_sweep!(p_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y)
        _apply_periodic_scalar_sweep!(T_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y)
        _apply_periodic_sweep!(u_arr, grid, C, backend, use_ka; per_x = per_x, per_y = per_y)
        HasMHD && _apply_periodic_sweep!(B_arr, grid, C, backend, use_ka; per_x = per_x, per_y = per_y)
        HasGLM && _apply_periodic_scalar_sweep!(psi_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    _apply_macro_wall_only!(bcs.faces[1], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 1, 1, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[2], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 1, 2, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[3], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 2, 1, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[4], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 2, 2, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[1], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 1, 1, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[2], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 1, 2, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[3], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 2, 1, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[4], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 2, 2, vc, backend, use_ka)
    if HasGLM
        _apply_face_psi_bc!(bcs.faces[1], psi_arr, grid, 1, 1, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[2], psi_arr, grid, 1, 2, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[3], psi_arr, grid, 2, 1, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[4], psi_arr, grid, 2, 2, backend, use_ka)
    end
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_compressible_macro_bcs!(
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        T_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        psi_arr::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        bcs::DomainBoundaries{3},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0, HasGLM},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {C, FT, HasMHD, SplitB0, HasGLM}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_scalar_sweep!(rho_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
        _apply_periodic_scalar_sweep!(p_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
        _apply_periodic_scalar_sweep!(T_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
        _apply_periodic_sweep!(u_arr, grid, C, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
        HasMHD && _apply_periodic_sweep!(B_arr, grid, C, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
        HasGLM && _apply_periodic_scalar_sweep!(psi_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
    end
    _apply_macro_wall_only!(bcs.faces[1], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 1, 1, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[2], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 1, 2, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[3], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 2, 1, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[4], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 2, 2, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[5], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 3, 1, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[6], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 3, 2, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[1], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 1, 1, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[2], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 1, 2, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[3], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 2, 1, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[4], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 2, 2, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[5], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 3, 1, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[6], rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 3, 2, vc, backend, use_ka)
    if HasGLM
        _apply_face_psi_bc!(bcs.faces[1], psi_arr, grid, 1, 1, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[2], psi_arr, grid, 1, 2, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[3], psi_arr, grid, 2, 1, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[4], psi_arr, grid, 2, 2, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[5], psi_arr, grid, 3, 1, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[6], psi_arr, grid, 3, 2, backend, use_ka)
    end
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Compressible f_i wall bounce-back (incorporates non-isothermal p != rho*cs2)
# ------------------------------------------------------------------------------
@inline function _cell_compressible_bounce_back!(
        pop_src,
        rho_arr,
        p_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        bc::WallBounceDomainBC,
        cparams::CompressibleParams{D, C, FT},
        axis::Int,
        inward_sign::Int,
    ) where {D, Q, C, FT}
    p_w = max(_get_rho(p_arr, I_b), cparams.p_floor)
    rho_w = if bc isa ThermalWallBoundary && !bc.adiabatic
        max(p_w / (cparams.R_gas * bc.T_wall), cparams.rho_floor)
    else
        max(_get_rho(rho_arr, I_b), cparams.rho_floor)
    end
    u_w_tilde = bc.u_wall - cparams.U0_ft
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            I_g = _shift_ci(I_b, lat, q)
            oq = lat.opp[q]
            c_dot_u = zero(FT)
            for d in 1:D
                c_dot_u = @_fma(FT(lat.c[d, q]), u_w_tilde[d], c_dot_u)
            end
            h3_q = D > 1 ? hermite3_compressible_equilibrium_term(lat, q, rho_w, u_w_tilde, p_w) : zero(FT)
            val = _get_pop(pop_src, I_b, oq) + FT(2) * lat.w[q] * @_fma(rho_w * lat.inv_cs2, c_dot_u, h3_q)
            _set_pop!(pop_src, I_g, q, val)
        end
    end
    return nothing
end

@kernel function _comp_bb_face_2d_kernel!(
        pop_src, @Const(rho_arr), @Const(p_arr), lat::VelocitySet{2, Q, FT}, bc,
        cparams::CompressibleParams{2, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Q, C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_compressible_bounce_back!(pop_src, rho_arr, p_arr, I_b, lat, bc, cparams, axis, inward_sign)
end

@kernel function _comp_bb_face_3d_kernel!(
        pop_src, @Const(rho_arr), @Const(p_arr), lat::VelocitySet{3, Q, FT}, bc,
        cparams::CompressibleParams{3, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
    _cell_compressible_bounce_back!(pop_src, rho_arr, p_arr, I_b, lat, bc, cparams, axis, inward_sign)
end

@kernel function _comp_bb_face_1d_kernel!(
        pop_src, @Const(rho_arr), @Const(p_arr), lat::VelocitySet{1, Q, FT}, bc,
        cparams::CompressibleParams{1, C, FT}, k_b::Int, inward_sign::Int
    ) where {Q, C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_compressible_bounce_back!(pop_src, rho_arr, p_arr, CartesianIndex(k_b), lat, bc, cparams, 1, inward_sign)
    end
end

@inline function _apply_face_comp_pop_bc!(
        ::InternalRankBoundary, pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams,
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C}
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::WallBounceDomainBC,
        pop_src,
        rho_arr,
        u_arr,
        p_arr,
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    if !use_ka && backend isa CPU && pop_src isa Array
        _cell_compressible_bounce_back!(
            pop_src, rho_arr, p_arr, CartesianIndex(k_b), lat, bc, cparams, 1, inward,
        )
    else
        k = _comp_bb_face_1d_kernel!(backend)
        k(pop_src, rho_arr, p_arr, lat, bc, cparams, k_b, inward; ndrange = (1,))
    end
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::WallBounceDomainBC,
        pop_src,
        rho_arr,
        u_arr,
        p_arr,
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(axis, k_b, h + kt)
            _cell_compressible_bounce_back!(pop_src, rho_arr, p_arr, I_b, lat, bc, cparams, axis, inward)
        end
    else
        k = _comp_bb_face_2d_kernel!(backend)
        k(pop_src, rho_arr, p_arr, lat, bc, cparams, h, N_ax, axis, side, inward; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::WallBounceDomainBC,
        pop_src,
        rho_arr,
        u_arr,
        p_arr,
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
            _cell_compressible_bounce_back!(pop_src, rho_arr, p_arr, I_b, lat, bc, cparams, axis, inward)
        end
    else
        k = _comp_bb_face_3d_kernel!(backend)
        k(pop_src, rho_arr, p_arr, lat, bc, cparams, h, N_ax, axis, side, inward; ndrange = (N1, N2))
    end
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::AbstractDomainBC, pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams,
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C}
    return _apply_face_pop_bc!(bc, pop_src, rho_arr, u_arr, grid, lat, axis, side, vc, backend, use_ka)
end

@inline _apply_comp_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary},
    pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka
) = _apply_face_comp_pop_bc!(bc, pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka)
@inline _apply_comp_wall_only!(::AbstractDomainBC, pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka) = nothing

@inline _apply_comp_open_only!(
    bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
    pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka
) = _apply_face_pop_bc!(bc, pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka)
@inline _apply_comp_open_only!(
    bc::Union{SupersonicInflowBoundary, ExtrapolationOutflowBoundary},
    pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka
) = _apply_face_comp_pop_bc!(bc, pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka)
@inline _apply_comp_open_only!(::AbstractDomainBC, pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka) = nothing

"""
    apply_compressible_population_bcs!(pop_src, rho_arr, u_arr, p_arr, grid, lat, bcs,
                                       cparams, vc, backend; use_ka=false)

Compressible analogue of `apply_population_bcs!` using exact variable-temperature
equilibrium odd differences (`p != rho * cs2`) on moving bounce-back walls.
"""
function apply_compressible_population_bcs!(
        pop_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        bcs::DomainBoundaries{1},
        cparams::CompressibleParams{1, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(pop_src, grid, Q, backend, use_ka)
    else
        _apply_face_comp_pop_bc!(bcs.faces[1], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
        _apply_face_comp_pop_bc!(bcs.faces[2], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    end
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_compressible_population_bcs!(
        pop_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        bcs::DomainBoundaries{2},
        cparams::CompressibleParams{2, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(pop_src, grid, Q, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    _apply_comp_wall_only!(bcs.faces[1], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[2], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[3], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 2, 1, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[4], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 2, 2, vc, backend, use_ka)
    _apply_comp_open_only!(bcs.faces[1], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
    _apply_comp_open_only!(bcs.faces[2], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    _apply_comp_open_only!(bcs.faces[3], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 2, 1, vc, backend, use_ka)
    _apply_comp_open_only!(bcs.faces[4], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 2, 2, vc, backend, use_ka)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_compressible_population_bcs!(
        pop_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        bcs::DomainBoundaries{3},
        cparams::CompressibleParams{3, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_sweep!(
            pop_src, grid, Q, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z
        )
    end
    _apply_comp_wall_only!(bcs.faces[1], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[2], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[3], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 2, 1, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[4], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 2, 2, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[5], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 3, 1, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[6], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 3, 2, vc, backend, use_ka)
    _apply_comp_open_only!(bcs.faces[1], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
    _apply_comp_open_only!(bcs.faces[2], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    _apply_comp_open_only!(bcs.faces[3], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 2, 1, vc, backend, use_ka)
    _apply_comp_open_only!(bcs.faces[4], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 2, 2, vc, backend, use_ka)
    _apply_comp_open_only!(bcs.faces[5], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 3, 1, vc, backend, use_ka)
    _apply_comp_open_only!(bcs.faces[6], pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, 3, 2, vc, backend, use_ka)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# SupersonicInflowBoundary & ExtrapolationOutflowBoundary (multi-halo & corner-safe)
# ------------------------------------------------------------------------------
@inline function _supersonic_hydro_eq(
        lat::VelocitySet{D, Q, FT},
        bc::SupersonicInflowBoundary{C, FT},
        p_val::FT,
        u_tilde::SVector{C, FT},
        inv_mu0::FT,
        ::Val{HasMHD},
        ::Val{IsComp},
    ) where {D, Q, C, FT, HasMHD, IsComp}
    z_vec = zero(SVector{C, FT})
    pi_dev = compute_stress_deviator(
        bc.rho_in, u_tilde, p_val, bc.B_in, z_vec, inv_mu0, lat.cs2,
        Val(D), Val(HasMHD), Val(false),
    )
    return SVector{Q, FT}(
        ntuple(Val(Q)) do q
            base = equilibrium_hydro(lat, q, bc.rho_in, u_tilde, pi_dev, Val(false))
            if IsComp && D > 1
                @inbounds base + lat.w[q] * hermite3_compressible_equilibrium_term(lat, q, bc.rho_in, u_tilde, p_val)
            else
                base
            end
        end,
    )
end

@inline function _supersonic_energy_eq(
        lat::VelocitySet{D, Q, FT},
        bc::SupersonicInflowBoundary{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD},
    ) where {D, Q, C, FT, HasMHD}
    u_tilde = bc.u_in - cparams.U0_ft
    u_sq = sum(abs2, u_tilde)
    b_sq = HasMHD ? sum(abs2, bc.B_in) : zero(FT)
    e_mag = HasMHD ? FT(0.5) * cparams.inv_mu0 * b_sq : zero(FT)
    E_tilde = bc.p_in / (cparams.gamma - one(FT)) + FT(0.5) * bc.rho_in * u_sq + e_mag
    q_E, R_E_dev = compute_energy_flux_and_tensor(
        E_tilde, bc.rho_in, u_tilde, bc.p_in, bc.B_in, cparams.inv_mu0, lat.cs2,
        Val(D), Val(HasMHD),
    )
    return SVector{Q, FT}(ntuple(q -> equilibrium_energy(lat, q, E_tilde, q_E, R_E_dev), Val(Q)))
end

@inline function _write_pop_vec_cell!(arr, I::CartesianIndex{1}, v::SVector{Q}) where {Q}
    @inbounds for q in 1:Q
        arr[I[1], q] = v[q]
    end
    return nothing
end
@inline function _write_pop_vec_cell!(arr, I::CartesianIndex{2}, v::SVector{Q}) where {Q}
    @inbounds for q in 1:Q
        arr[I[1], I[2], q] = v[q]
    end
    return nothing
end
@inline function _write_pop_vec_cell!(arr, I::CartesianIndex{3}, v::SVector{Q}) where {Q}
    @inbounds for q in 1:Q
        arr[I[1], I[2], I[3], q] = v[q]
    end
    return nothing
end

@inline function _copy_pop_cell!(arr, I_dst::CartesianIndex{1}, I_src::CartesianIndex{1}, Q::Int)
    @inbounds for q in 1:Q
        arr[I_dst[1], q] = arr[I_src[1], q]
    end
    return nothing
end
@inline function _copy_pop_cell!(arr, I_dst::CartesianIndex{2}, I_src::CartesianIndex{2}, Q::Int)
    @inbounds for q in 1:Q
        arr[I_dst[1], I_dst[2], q] = arr[I_src[1], I_src[2], q]
    end
    return nothing
end
@inline function _copy_pop_cell!(arr, I_dst::CartesianIndex{3}, I_src::CartesianIndex{3}, Q::Int)
    @inbounds for q in 1:Q
        arr[I_dst[1], I_dst[2], I_dst[3], q] = arr[I_src[1], I_src[2], I_src[3], q]
    end
    return nothing
end

@kernel function _extrap_pop_2d_kernel!(pop_src, Q::Int, h::Int, N_ax::Int, axis::Int, side::Int)
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, kt)
    @inbounds for g in 1:h
        _copy_pop_cell!(pop_src, _make_ci_2d(axis, k0 + g, kt), I_b, Q)
    end
end

@kernel function _extrap_pop_3d_kernel!(pop_src, Q::Int, h::Int, N_ax::Int, axis::Int, side::Int)
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, k1, k2)
    @inbounds for g in 1:h
        _copy_pop_cell!(pop_src, _make_ci_3d(axis, k0 + g, k1, k2), I_b, Q)
    end
end

@kernel function _const_pop_2d_kernel!(pop_src, pop_eq::SVector{Q, FT}, h::Int, N_ax::Int, axis::Int, side::Int) where {Q, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        _write_pop_vec_cell!(pop_src, _make_ci_2d(axis, k0 + g, kt), pop_eq)
    end
end

@kernel function _const_pop_3d_kernel!(pop_src, pop_eq::SVector{Q, FT}, h::Int, N_ax::Int, axis::Int, side::Int) where {Q, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        _write_pop_vec_cell!(pop_src, _make_ci_3d(axis, k0 + g, k1, k2), pop_eq)
    end
end

@kernel function _const_pop_1d_kernel!(pop_src, pop_eq::SVector{Q, FT}, k0::Int) where {Q, FT}
    g = @index(Global, Linear)
    _write_pop_vec_cell!(pop_src, CartesianIndex(k0 + g), pop_eq)
end

function _fill_const_pop_face!(
        pop_src, pop_eq::SVector{Q, FT}, grid::UniformGrid{1, FT}, axis::Int, side::Int, backend, use_ka::Bool
    ) where {Q, FT}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    if !use_ka && backend isa CPU && pop_src isa Array
        for g in 1:h
            _write_pop_vec_cell!(pop_src, CartesianIndex(k0 + g), pop_eq)
        end
    else
        k = _const_pop_1d_kernel!(backend)
        k(pop_src, pop_eq, k0; ndrange = (h,))
    end
    return nothing
end

function _fill_const_pop_face!(
        pop_src, pop_eq::SVector{Q, FT}, grid::UniformGrid{2, FT}, axis::Int, side::Int, backend, use_ka::Bool
    ) where {Q, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            for g in 1:h
                _write_pop_vec_cell!(pop_src, _make_ci_2d(axis, k0 + g, kt), pop_eq)
            end
        end
    else
        k = _const_pop_2d_kernel!(backend)
        k(pop_src, pop_eq, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _fill_const_pop_face!(
        pop_src, pop_eq::SVector{Q, FT}, grid::UniformGrid{3, FT}, axis::Int, side::Int, backend, use_ka::Bool
    ) where {Q, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            for g in 1:h
                _write_pop_vec_cell!(pop_src, _make_ci_3d(axis, k0 + g, k1, k2), pop_eq)
            end
        end
    else
        k = _const_pop_3d_kernel!(backend)
        k(pop_src, pop_eq, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@kernel function _extrap_pop_1d_kernel!(pop_src, Q::Int, k_b::Int, k0::Int)
    g = @index(Global, Linear)
    _copy_pop_cell!(pop_src, CartesianIndex(k0 + g), CartesianIndex(k_b), Q)
end

function _extrap_pop_face!(
        pop_src, grid::UniformGrid{1, FT}, Q::Int, axis::Int, side::Int, backend, use_ka::Bool
    ) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k0 = side == 1 ? 0 : (h + Nx)
    if !use_ka && backend isa CPU && pop_src isa Array
        I_b = CartesianIndex(k_b)
        for g in 1:h
            _copy_pop_cell!(pop_src, CartesianIndex(k0 + g), I_b, Q)
        end
    else
        k = _extrap_pop_1d_kernel!(backend)
        k(pop_src, Q, k_b, k0; ndrange = (h,))
    end
    return nothing
end

function _extrap_pop_face!(
        pop_src, grid::UniformGrid{2, FT}, Q::Int, axis::Int, side::Int, backend, use_ka::Bool
    ) where {FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            I_b = _make_ci_2d(axis, k_b, kt)
            for g in 1:h
                _copy_pop_cell!(pop_src, _make_ci_2d(axis, k0 + g, kt), I_b, Q)
            end
        end
    else
        k = _extrap_pop_2d_kernel!(backend)
        k(pop_src, Q, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _extrap_pop_face!(
        pop_src, grid::UniformGrid{3, FT}, Q::Int, axis::Int, side::Int, backend, use_ka::Bool
    ) where {FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            I_b = _make_ci_3d(axis, k_b, k1, k2)
            for g in 1:h
                _copy_pop_cell!(pop_src, _make_ci_3d(axis, k0 + g, k1, k2), I_b, Q)
            end
        end
    else
        k = _extrap_pop_3d_kernel!(backend)
        k(pop_src, Q, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@inline function _sponge_cell!(
        pop_src,
        u_arr,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        axis::Int,
        outward_sign::Int,
        s::FT,
        vc::Val{C},
    ) where {D, Q, FT, C}
    u_loc = _read_u_vec(u_arr, I, vc)
    u_clamped = SVector{C, FT}(
        ntuple(Val(C)) do a
            if a == axis
                FT(outward_sign) * max(FT(outward_sign) * @inbounds(u_loc[a]), zero(FT))
            else
                @inbounds u_loc[a]
            end
        end,
    )
    z_vec = zero(SVector{C, FT})
    pi_dev = compute_stress_deviator(
        one(FT), u_clamped, lat.cs2, z_vec, z_vec, one(FT), lat.cs2, Val(D), Val(false), Val(false),
    )
    one_m_s = one(FT) - s
    @inbounds for q in 1:Q
        f_eq_q = equilibrium_hydro(lat, q, one(FT), u_clamped, pi_dev, Val(false))
        f_cur = _get_pop(pop_src, I, q)
        _set_pop!(pop_src, I, q, @_fma(one_m_s, f_cur, s * f_eq_q))
    end
    return nothing
end

@kernel function _sponge_pop_2d_kernel!(
        pop_src,
        @Const(u_arr),
        lat::VelocitySet{2, Q, FT},
        sigma::FT,
        cfg::NTuple{6, Int},
        vc::Val{C},
    ) where {Q, FT, C}
    # cfg = (h, axis, outward_sign, k_edge, step_in, W)
    kt = @index(Global, Linear)
    h, axis, outward_sign, k_edge, step_in, W = cfg
    inv_W = one(FT) / FT(W)
    for dist in 0:(W - 1)
        s = sigma * ((FT(W - dist) * inv_W)^2)
        I = _make_ci_2d(axis, k_edge + step_in * dist, h + kt)
        _sponge_cell!(pop_src, u_arr, I, lat, axis, outward_sign, s, vc)
    end
end

@kernel function _sponge_pop_3d_kernel!(
        pop_src,
        @Const(u_arr),
        lat::VelocitySet{3, Q, FT},
        sigma::FT,
        cfg::NTuple{6, Int},
        vc::Val{C},
    ) where {Q, FT, C}
    k1, k2 = @index(Global, NTuple)
    h, axis, outward_sign, k_edge, step_in, W = cfg
    inv_W = one(FT) / FT(W)
    for dist in 0:(W - 1)
        s = sigma * ((FT(W - dist) * inv_W)^2)
        I = _make_ci_3d(axis, k_edge + step_in * dist, h + k1, h + k2)
        _sponge_cell!(pop_src, u_arr, I, lat, axis, outward_sign, s, vc)
    end
end

@kernel function _sponge_pop_1d_kernel!(
        pop_src,
        @Const(u_arr),
        lat::VelocitySet{1, Q, FT},
        k_edge::Int,
        step_in::Int,
        outward_sign::Int,
        W::Int,
        sigma::FT,
        vc::Val{C},
    ) where {Q, FT, C}
    idx = @index(Global, Linear)
    dist = idx - 1
    inv_W = one(FT) / FT(W)
    s = sigma * ((FT(W - dist) * inv_W)^2)
    _sponge_cell!(pop_src, u_arr, CartesianIndex(k_edge + step_in * dist), lat, 1, outward_sign, s, vc)
end

function _sponge_pop_face!(
        pop_src,
        u_arr,
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        axis::Int,
        side::Int,
        sponge_width::Int,
        sigma::FT,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    W = min(sponge_width, grid.N[1])
    W <= 0 && return nothing
    h = grid.halo
    k_edge = side == 1 ? (h + 1) : (h + grid.N[1])
    step_in = side == 1 ? 1 : -1
    outward_sign = side == 1 ? -1 : 1
    if !use_ka && backend isa CPU && pop_src isa Array
        inv_W = one(FT) / FT(W)
        for dist in 0:(W - 1)
            s = sigma * ((FT(W - dist) * inv_W)^2)
            _sponge_cell!(pop_src, u_arr, CartesianIndex(k_edge + step_in * dist), lat, 1, outward_sign, s, vc)
        end
    else
        k = _sponge_pop_1d_kernel!(backend)
        k(pop_src, u_arr, lat, k_edge, step_in, outward_sign, W, sigma, vc; ndrange = (W,))
    end
    return nothing
end

function _sponge_pop_face!(
        pop_src,
        u_arr,
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        axis::Int,
        side::Int,
        sponge_width::Int,
        sigma::FT,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    W = min(sponge_width, grid.N[axis])
    W <= 0 && return nothing
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_edge = side == 1 ? (h + 1) : (h + N_ax)
    step_in = side == 1 ? 1 : -1
    outward_sign = side == 1 ? -1 : 1
    cfg = (h, axis, outward_sign, k_edge, step_in, W)
    if !use_ka && backend isa CPU && pop_src isa Array
        inv_W = one(FT) / FT(W)
        @_cpu_batch for kt in 1:Nt
            h_l, ax_l, out_l, ke_l, st_l, w_l = cfg
            for dist in 0:(w_l - 1)
                s = sigma * ((FT(w_l - dist) * inv_W)^2)
                I = _make_ci_2d(ax_l, ke_l + st_l * dist, h_l + kt)
                _sponge_cell!(pop_src, u_arr, I, lat, ax_l, out_l, s, vc)
            end
        end
    else
        k = _sponge_pop_2d_kernel!(backend)
        k(pop_src, u_arr, lat, sigma, cfg, vc; ndrange = (Nt,))
    end
    return nothing
end

function _sponge_pop_face!(
        pop_src,
        u_arr,
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        axis::Int,
        side::Int,
        sponge_width::Int,
        sigma::FT,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    W = min(sponge_width, grid.N[axis])
    W <= 0 && return nothing
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_edge = side == 1 ? (h + 1) : (h + N_ax)
    step_in = side == 1 ? 1 : -1
    outward_sign = side == 1 ? -1 : 1
    cfg = (h, axis, outward_sign, k_edge, step_in, W)
    if !use_ka && backend isa CPU && pop_src isa Array
        inv_W = one(FT) / FT(W)
        @_cpu_batch for lin in 1:(N1 * N2)
            h_l, ax_l, out_l, ke_l, st_l, w_l = cfg
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            for dist in 0:(w_l - 1)
                s = sigma * ((FT(w_l - dist) * inv_W)^2)
                I = _make_ci_3d(ax_l, ke_l + st_l * dist, h_l + k1, h_l + k2)
                _sponge_cell!(pop_src, u_arr, I, lat, ax_l, out_l, s, vc)
            end
        end
    else
        k = _sponge_pop_3d_kernel!(backend)
        k(pop_src, u_arr, lat, sigma, cfg, vc; ndrange = (N1, N2))
    end
    return nothing
end

function _apply_face_pop_bc!(
        bc::ExtrapolationOutflowBoundary, pop_src, rho_arr, u_arr,
        grid::UniformGrid{D, FT}, lat::VelocitySet{D, Q, FT}, axis::Int, side::Int,
        vc::Val{C}, backend, use_ka::Bool,
    ) where {D, Q, FT, C}
    if bc.sponge_width > 0 && bc.sigma_sponge > zero(FT)
        _sponge_pop_face!(
            pop_src, u_arr, grid, lat, axis, side, bc.sponge_width, FT(bc.sigma_sponge), vc, backend, use_ka,
        )
    end
    _extrap_pop_face!(pop_src, grid, Q, axis, side, backend, use_ka)
    return nothing
end

function _apply_face_pop_bc!(
        bc::SupersonicInflowBoundary{C, FT}, pop_src, rho_arr, u_arr,
        grid::UniformGrid{D, FT}, lat::VelocitySet{D, Q, FT}, axis::Int, side::Int,
        vc::Val{C}, backend, use_ka::Bool,
    ) where {D, Q, FT, C}
    f_eq = _supersonic_hydro_eq(lat, bc, bc.rho_in * lat.cs2, bc.u_in, one(FT), Val(false), Val(false))
    _fill_const_pop_face!(pop_src, f_eq, grid, axis, side, backend, use_ka)
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::ExtrapolationOutflowBoundary, pop_src, rho_arr, u_arr, p_arr,
        grid::UniformGrid{D, FT}, lat::VelocitySet{D, Q, FT}, cparams::CompressibleParams{D, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {D, Q, FT, C}
    _extrap_pop_face!(pop_src, grid, Q, axis, side, backend, use_ka)
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::SupersonicInflowBoundary{C, FT}, pop_src, rho_arr, u_arr, p_arr,
        grid::UniformGrid{D, FT}, lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD}, axis::Int, side::Int,
        vc::Val{C}, backend, use_ka::Bool,
    ) where {D, Q, FT, C, HasMHD}
    f_eq = _supersonic_hydro_eq(
        lat, bc, bc.p_in, bc.u_in - cparams.U0_ft, cparams.inv_mu0, Val(HasMHD), Val(true),
    )
    _fill_const_pop_face!(pop_src, f_eq, grid, axis, side, backend, use_ka)
    return nothing
end

function _apply_face_energy_bc!(
        bc::ExtrapolationOutflowBoundary, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{D, FT}, lat::VelocitySet{D, Q, FT}, cparams::CompressibleParams{D, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {D, Q, C, FT}
    _extrap_pop_face!(h_src, grid, Q, axis, side, backend, use_ka)
    return nothing
end

@inline function _supersonic_energy_cell(
        lat::VelocitySet{D, Q, FT},
        bc::SupersonicInflowBoundary{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        B0_vec::SVector{C, FT},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    u_tilde = bc.u_in - cparams.U0_ft
    u_sq = sum(abs2, u_tilde)
    b_sq = HasMHD ? sum(abs2, bc.B_in) : zero(FT)
    e_mag = HasMHD ? FT(0.5) * cparams.inv_mu0 * b_sq : zero(FT)
    E_tilde = bc.p_in / (cparams.gamma - one(FT)) + FT(0.5) * bc.rho_in * u_sq + e_mag
    q_E, R_E_dev = compute_energy_flux_and_tensor(
        E_tilde, bc.rho_in, u_tilde, bc.p_in, bc.B_in, B0_vec, cparams.inv_mu0, lat.cs2,
        Val(D), Val(HasMHD), Val(SplitB0),
    )
    return SVector{Q, FT}(ntuple(q -> equilibrium_energy(lat, q, E_tilde, q_E, R_E_dev), Val(Q)))
end

@kernel function _supersonic_split_energy_2d_kernel!(
        h_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        _write_pop_vec_cell!(h_src, Ig, _supersonic_energy_cell(lat, bc, cparams, B0_vec))
    end
end

@kernel function _supersonic_split_energy_3d_kernel!(
        h_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        _write_pop_vec_cell!(h_src, Ig, _supersonic_energy_cell(lat, bc, cparams, B0_vec))
    end
end

@kernel function _supersonic_split_energy_1d_kernel!(
        h_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT}, k0::Int, vc::Val{C}
    ) where {Q, C, FT}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    B0_vec = _read_u_vec(B0_arr, Ig, vc)
    _write_pop_vec_cell!(h_src, Ig, _supersonic_energy_cell(lat, bc, cparams, B0_vec))
end

function _apply_split_supersonic_energy_face!(
        bc::SupersonicInflowBoundary{C, FT}, h_src, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    if !use_ka && backend isa CPU && h_src isa Array
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            B0_vec = _read_u_vec(B0_arr, Ig, vc)
            _write_pop_vec_cell!(h_src, Ig, _supersonic_energy_cell(lat, bc, cparams, B0_vec))
        end
    else
        k = _supersonic_split_energy_1d_kernel!(backend)
        k(h_src, B0_arr, bc, lat, cparams, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_split_supersonic_energy_face!(
        bc::SupersonicInflowBoundary{C, FT}, h_src, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && h_src isa Array
        args = (h_src, B0_arr, bc, lat, cparams, h, k0, axis)
        @_cpu_batch for kt in 1:Nt_tot
            for g in 1:args[6]
                Ig = _make_ci_2d(args[8], args[7] + g, kt)
                B0_vec = _read_u_vec(args[2], Ig, vc)
                _write_pop_vec_cell!(args[1], Ig, _supersonic_energy_cell(args[4], args[3], args[5], B0_vec))
            end
        end
    else
        k = _supersonic_split_energy_2d_kernel!(backend)
        k(h_src, B0_arr, bc, lat, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_split_supersonic_energy_face!(
        bc::SupersonicInflowBoundary{C, FT}, h_src, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && h_src isa Array
        args = (h_src, B0_arr, bc, lat, cparams, h, k0, axis, N1_tot)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[9])
            k2 = fld1(lin, args[9])
            for g in 1:args[6]
                Ig = _make_ci_3d(args[8], args[7] + g, k1, k2)
                B0_vec = _read_u_vec(args[2], Ig, vc)
                _write_pop_vec_cell!(args[1], Ig, _supersonic_energy_cell(args[4], args[3], args[5], B0_vec))
            end
        end
    else
        k = _supersonic_split_energy_3d_kernel!(backend)
        k(h_src, B0_arr, bc, lat, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

function _apply_face_energy_bc!(
        bc::SupersonicInflowBoundary{C, FT}, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{D, FT}, lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    if HasMHD && SplitB0
        _apply_split_supersonic_energy_face!(
            bc, h_src, B0_arr, grid, lat, cparams, axis, side, vc, backend, use_ka,
        )
    else
        h_eq = _supersonic_energy_eq(lat, bc, cparams)
        _fill_const_pop_face!(h_src, h_eq, grid, axis, side, backend, use_ka)
    end
    return nothing
end

function _apply_face_phi_bc!(
        bc::ExtrapolationOutflowBoundary, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0,
        grid::UniformGrid{D, FT}, lat_t::VelocitySet{D, Qt, FT}, axis::Int, side::Int,
        a_comp::Int, vc::Val{C}, vmhd, vsplit, backend, use_ka::Bool,
    ) where {D, Qt, FT, C}
    _extrap_pop_face!(phi_src, grid, Qt, axis, side, backend, use_ka)
    return nothing
end

function _apply_face_phi_bc!(
        bc::SupersonicInflowBoundary{C, FT}, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0::FT,
        grid::UniformGrid{D, FT}, lat_t::VelocitySet{D, Qt, FT}, axis::Int, side::Int,
        a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}, backend, use_ka::Bool;
        u_shift::SVector{C, FT} = zero(SVector{C, FT}),
    ) where {D, Qt, FT, C, HasMHD, SplitB0}
    z_vec = zero(SVector{C, FT})
    u_tilde = bc.u_in - u_shift
    @inbounds begin
        flux_a = compute_transverse_flux(
            bc.rho_in, u_tilde[a_comp], u_tilde, bc.B_in[a_comp], bc.B_in, zero(FT), z_vec,
            inv_mu0, Val(D), vmhd, Val(false),
        )
        rho_ua = bc.rho_in * u_tilde[a_comp]
    end
    phi_eq = SVector{Qt, FT}(ntuple(k -> equilibrium_transverse(lat_t, k, rho_ua, flux_a), Val(Qt)))
    _fill_const_pop_face!(phi_src, phi_eq, grid, axis, side, backend, use_ka)
    return nothing
end

@inline function _copy_mag_cell!(arr, I_dst::CartesianIndex{1}, I_src::CartesianIndex{1}, Qm::Int, C_mag::Int)
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[I_dst[1], k, c] = arr[I_src[1], k, c]
    end
    return nothing
end
@inline function _copy_mag_cell!(arr, I_dst::CartesianIndex{2}, I_src::CartesianIndex{2}, Qm::Int, C_mag::Int)
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[I_dst[1], I_dst[2], k, c] = arr[I_src[1], I_src[2], k, c]
    end
    return nothing
end
@inline function _copy_mag_cell!(arr, I_dst::CartesianIndex{3}, I_src::CartesianIndex{3}, Qm::Int, C_mag::Int)
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[I_dst[1], I_dst[2], I_dst[3], k, c] = arr[I_src[1], I_src[2], I_src[3], k, c]
    end
    return nothing
end

@inline function _write_mag_eq_cell!(arr, I::CartesianIndex{1}, g_mat::SMatrix{Qm, C_mag}) where {Qm, C_mag}
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[I[1], k, c] = g_mat[k, c]
    end
    return nothing
end
@inline function _write_mag_eq_cell!(arr, I::CartesianIndex{2}, g_mat::SMatrix{Qm, C_mag}) where {Qm, C_mag}
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[I[1], I[2], k, c] = g_mat[k, c]
    end
    return nothing
end
@inline function _write_mag_eq_cell!(arr, I::CartesianIndex{3}, g_mat::SMatrix{Qm, C_mag}) where {Qm, C_mag}
    @inbounds for c in 1:C_mag, k in 1:Qm
        arr[I[1], I[2], I[3], k, c] = g_mat[k, c]
    end
    return nothing
end

@kernel function _extrap_mag_2d_kernel!(g_src, Qm::Int, C_mag::Int, h::Int, N_ax::Int, axis::Int, side::Int)
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, kt)
    @inbounds for g in 1:h
        _copy_mag_cell!(g_src, _make_ci_2d(axis, k0 + g, kt), I_b, Qm, C_mag)
    end
end

@kernel function _extrap_mag_3d_kernel!(g_src, Qm::Int, C_mag::Int, h::Int, N_ax::Int, axis::Int, side::Int)
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, k1, k2)
    @inbounds for g in 1:h
        _copy_mag_cell!(g_src, _make_ci_3d(axis, k0 + g, k1, k2), I_b, Qm, C_mag)
    end
end

@kernel function _const_mag_2d_kernel!(g_src, g_mat::SMatrix{Qm, C_mag, FT}, h::Int, N_ax::Int, axis::Int, side::Int) where {Qm, C_mag, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        _write_mag_eq_cell!(g_src, _make_ci_2d(axis, k0 + g, kt), g_mat)
    end
end

@kernel function _const_mag_3d_kernel!(g_src, g_mat::SMatrix{Qm, C_mag, FT}, h::Int, N_ax::Int, axis::Int, side::Int) where {Qm, C_mag, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        _write_mag_eq_cell!(g_src, _make_ci_3d(axis, k0 + g, k1, k2), g_mat)
    end
end

@kernel function _extrap_mag_1d_kernel!(g_src, Qm::Int, C_mag::Int, k_b::Int, k0::Int)
    g = @index(Global, Linear)
    _copy_mag_cell!(g_src, CartesianIndex(k0 + g), CartesianIndex(k_b), Qm, C_mag)
end

function _apply_face_mag_bc!(
        ::ExtrapolationOutflowBoundary, g_src, grid::UniformGrid{1, FT}, lat_m::VelocitySet{1, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 3)
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k0 = side == 1 ? 0 : (h + Nx)
    if !use_ka && backend isa CPU && g_src isa Array
        I_b = CartesianIndex(k_b)
        for g in 1:h
            _copy_mag_cell!(g_src, CartesianIndex(k0 + g), I_b, Qm, C_mag)
        end
    else
        k = _extrap_mag_1d_kernel!(backend)
        k(g_src, Qm, C_mag, k_b, k0; ndrange = (h,))
    end
    return nothing
end

function _apply_face_mag_bc!(
        ::ExtrapolationOutflowBoundary, g_src, grid::UniformGrid{2, FT}, lat_m::VelocitySet{2, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 4)
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            I_b = _make_ci_2d(axis, k_b, kt)
            for g in 1:h
                _copy_mag_cell!(g_src, _make_ci_2d(axis, k0 + g, kt), I_b, Qm, C_mag)
            end
        end
    else
        k = _extrap_mag_2d_kernel!(backend)
        k(g_src, Qm, C_mag, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_mag_bc!(
        ::ExtrapolationOutflowBoundary, g_src, grid::UniformGrid{3, FT}, lat_m::VelocitySet{3, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 5)
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            I_b = _make_ci_3d(axis, k_b, k1, k2)
            for g in 1:h
                _copy_mag_cell!(g_src, _make_ci_3d(axis, k0 + g, k1, k2), I_b, Qm, C_mag)
            end
        end
    else
        k = _extrap_mag_3d_kernel!(backend)
        k(g_src, Qm, C_mag, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@inline function _supersonic_mag_cell(
        lat_m::VelocitySet{D, Qm, FT},
        bc::SupersonicInflowBoundary{C, FT},
        B0_vec::SVector{C, FT},
        ::Val{C_mag},
        ch2::FT,
        u_shift::SVector{C, FT},
    ) where {D, Qm, C, C_mag, FT}
    u_tilde = bc.u_in - u_shift
    B_tot = bc.B_in + B0_vec
    g_vecs = if C_mag > C
        ntuple(
            k -> equilibrium_magnetic_glm(
                lat_m, k, u_tilde, bc.B_in, B_tot, bc.psi_in, ch2, u_shift, Val(C + 1),
            ),
            Val(Qm),
        )
    else
        ntuple(k -> equilibrium_magnetic(lat_m, k, u_tilde, bc.B_in, B_tot), Val(Qm))
    end
    return SMatrix{Qm, C_mag, FT, Qm * C_mag}(
        ntuple(Val(Qm * C_mag)) do idx
            k = mod1(idx, Qm)
            a = fld1(idx, Qm)
            @inbounds g_vecs[k][a]
        end,
    )
end

function _supersonic_mag_matrix(
        lat_m::VelocitySet{D, Qm, FT},
        bc::SupersonicInflowBoundary{C, FT},
        ::Val{C_mag},
        ch2::FT,
        u_shift::SVector{C, FT},
    ) where {D, Qm, C, C_mag, FT}
    return _supersonic_mag_cell(lat_m, bc, zero(SVector{C, FT}), Val(C_mag), ch2, u_shift)
end

@kernel function _supersonic_split_mag_1d_kernel!(
        g_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat_m::VelocitySet{1, Qm, FT}, k0::Int, ch2::FT, u_shift::SVector{C, FT},
        vc::Val{C}, vc_mag::Val{C_mag},
    ) where {Qm, C, C_mag, FT}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    B0_vec = _read_u_vec(B0_arr, Ig, vc)
    _write_mag_eq_cell!(g_src, Ig, _supersonic_mag_cell(lat_m, bc, B0_vec, vc_mag, ch2, u_shift))
end

@kernel function _supersonic_split_mag_2d_kernel!(
        g_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat_m::VelocitySet{2, Qm, FT}, h::Int, N_ax::Int, axis::Int, side::Int,
        ch2::FT, u_shift::SVector{C, FT}, vc::Val{C}, vc_mag::Val{C_mag},
    ) where {Qm, C, C_mag, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        _write_mag_eq_cell!(g_src, Ig, _supersonic_mag_cell(lat_m, bc, B0_vec, vc_mag, ch2, u_shift))
    end
end

@kernel function _supersonic_split_mag_3d_kernel!(
        g_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT},
        lat_m::VelocitySet{3, Qm, FT}, h::Int, N_ax::Int, axis::Int, side::Int,
        ch2::FT, u_shift::SVector{C, FT}, vc::Val{C}, vc_mag::Val{C_mag},
    ) where {Qm, C, C_mag, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        _write_mag_eq_cell!(g_src, Ig, _supersonic_mag_cell(lat_m, bc, B0_vec, vc_mag, ch2, u_shift))
    end
end

function _apply_split_supersonic_mag_face!(
        bc::SupersonicInflowBoundary{C, FT}, g_src, B0_arr,
        grid::UniformGrid{1, FT}, lat_m::VelocitySet{1, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, vc_mag::Val{C_mag}, backend, use_ka::Bool,
        ch2::FT, u_shift::SVector{C, FT},
    ) where {Qm, C, C_mag, FT}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    if !use_ka && backend isa CPU && g_src isa Array
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            B0_vec = _read_u_vec(B0_arr, Ig, vc)
            _write_mag_eq_cell!(g_src, Ig, _supersonic_mag_cell(lat_m, bc, B0_vec, vc_mag, ch2, u_shift))
        end
    else
        k = _supersonic_split_mag_1d_kernel!(backend)
        k(g_src, B0_arr, bc, lat_m, k0, ch2, u_shift, vc, vc_mag; ndrange = (h,))
    end
    return nothing
end

function _apply_split_supersonic_mag_face!(
        bc::SupersonicInflowBoundary{C, FT}, g_src, B0_arr,
        grid::UniformGrid{2, FT}, lat_m::VelocitySet{2, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, vc_mag::Val{C_mag}, backend, use_ka::Bool,
        ch2::FT, u_shift::SVector{C, FT},
    ) where {Qm, C, C_mag, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        args = (g_src, B0_arr, bc, lat_m, h, k0, axis, ch2, u_shift)
        @_cpu_batch for kt in 1:Nt_tot
            for g in 1:args[5]
                Ig = _make_ci_2d(args[7], args[6] + g, kt)
                B0_vec = _read_u_vec(args[2], Ig, vc)
                _write_mag_eq_cell!(args[1], Ig, _supersonic_mag_cell(args[4], args[3], B0_vec, vc_mag, args[8], args[9]))
            end
        end
    else
        k = _supersonic_split_mag_2d_kernel!(backend)
        k(g_src, B0_arr, bc, lat_m, h, N_ax, axis, side, ch2, u_shift, vc, vc_mag; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_split_supersonic_mag_face!(
        bc::SupersonicInflowBoundary{C, FT}, g_src, B0_arr,
        grid::UniformGrid{3, FT}, lat_m::VelocitySet{3, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, vc_mag::Val{C_mag}, backend, use_ka::Bool,
        ch2::FT, u_shift::SVector{C, FT},
    ) where {Qm, C, C_mag, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        args = (g_src, B0_arr, bc, lat_m, h, k0, axis, N1_tot, ch2, u_shift)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[8])
            k2 = fld1(lin, args[8])
            for g in 1:args[5]
                Ig = _make_ci_3d(args[7], args[6] + g, k1, k2)
                B0_vec = _read_u_vec(args[2], Ig, vc)
                _write_mag_eq_cell!(args[1], Ig, _supersonic_mag_cell(args[4], args[3], B0_vec, vc_mag, args[9], args[10]))
            end
        end
    else
        k = _supersonic_split_mag_3d_kernel!(backend)
        k(g_src, B0_arr, bc, lat_m, h, N_ax, axis, side, ch2, u_shift, vc, vc_mag; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@kernel function _const_mag_1d_kernel!(g_src, g_mat::SMatrix{Qm, C_mag, FT}, k0::Int) where {Qm, C_mag, FT}
    g = @index(Global, Linear)
    _write_mag_eq_cell!(g_src, CartesianIndex(k0 + g), g_mat)
end

function _apply_face_mag_bc!(
        bc::SupersonicInflowBoundary{C, FT}, g_src, grid::UniformGrid{1, FT}, lat_m::VelocitySet{1, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, u_shift::SVector{C, FT} = zero(SVector{C, FT}), B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 3)
    if B0_arr !== nothing && !isempty(B0_arr)
        if C_mag > C
            _apply_split_supersonic_mag_face!(bc, g_src, B0_arr, grid, lat_m, axis, side, vc, Val(C + 1), backend, use_ka, ch2, u_shift)
        else
            _apply_split_supersonic_mag_face!(bc, g_src, B0_arr, grid, lat_m, axis, side, vc, vc, backend, use_ka, ch2, u_shift)
        end
        return nothing
    end
    g_mat = C_mag > C ? _supersonic_mag_matrix(lat_m, bc, Val(C + 1), ch2, u_shift) :
        _supersonic_mag_matrix(lat_m, bc, Val(C), ch2, u_shift)
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    if !use_ka && backend isa CPU && g_src isa Array
        for g in 1:h
            _write_mag_eq_cell!(g_src, CartesianIndex(k0 + g), g_mat)
        end
    else
        k = _const_mag_1d_kernel!(backend)
        k(g_src, g_mat, k0; ndrange = (h,))
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::SupersonicInflowBoundary{C, FT}, g_src, grid::UniformGrid{2, FT}, lat_m::VelocitySet{2, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, u_shift::SVector{C, FT} = zero(SVector{C, FT}), B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 4)
    if B0_arr !== nothing && !isempty(B0_arr)
        if C_mag > C
            _apply_split_supersonic_mag_face!(bc, g_src, B0_arr, grid, lat_m, axis, side, vc, Val(C + 1), backend, use_ka, ch2, u_shift)
        else
            _apply_split_supersonic_mag_face!(bc, g_src, B0_arr, grid, lat_m, axis, side, vc, vc, backend, use_ka, ch2, u_shift)
        end
        return nothing
    end
    g_mat = C_mag > C ? _supersonic_mag_matrix(lat_m, bc, Val(C + 1), ch2, u_shift) :
        _supersonic_mag_matrix(lat_m, bc, Val(C), ch2, u_shift)
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            for g in 1:h
                _write_mag_eq_cell!(g_src, _make_ci_2d(axis, k0 + g, kt), g_mat)
            end
        end
    else
        k = _const_mag_2d_kernel!(backend)
        k(g_src, g_mat, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::SupersonicInflowBoundary{C, FT}, g_src, grid::UniformGrid{3, FT}, lat_m::VelocitySet{3, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, u_shift::SVector{C, FT} = zero(SVector{C, FT}), B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 5)
    if B0_arr !== nothing && !isempty(B0_arr)
        if C_mag > C
            _apply_split_supersonic_mag_face!(bc, g_src, B0_arr, grid, lat_m, axis, side, vc, Val(C + 1), backend, use_ka, ch2, u_shift)
        else
            _apply_split_supersonic_mag_face!(bc, g_src, B0_arr, grid, lat_m, axis, side, vc, vc, backend, use_ka, ch2, u_shift)
        end
        return nothing
    end
    g_mat = C_mag > C ? _supersonic_mag_matrix(lat_m, bc, Val(C + 1), ch2, u_shift) :
        _supersonic_mag_matrix(lat_m, bc, Val(C), ch2, u_shift)
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            for g in 1:h
                _write_mag_eq_cell!(g_src, _make_ci_3d(axis, k0 + g, k1, k2), g_mat)
            end
        end
    else
        k = _const_mag_3d_kernel!(backend)
        k(g_src, g_mat, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@inline function _copy_vec_cell!(arr, I_dst::CartesianIndex{D}, I_src::CartesianIndex{D}, ::Val{C}) where {D, C}
    @inbounds for a in 1:C
        _set_u_comp!(arr, I_dst, a, _get_u_comp(arr, I_src, a))
    end
    return nothing
end
@inline function _write_vec_cell!(arr, I_dst::CartesianIndex{D}, v::SVector{C, FT}) where {D, C, FT}
    @inbounds for a in 1:C
        _set_u_comp!(arr, I_dst, a, v[a])
    end
    return nothing
end

@kernel function _open_vel_2d_kernel!(u, spec, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, kt)
    @inbounds for g in 1:h
        I_g = _make_ci_2d(axis, k0 + g, kt)
        if spec isa SupersonicInflowBoundary
            _write_vec_cell!(u, I_g, spec.u_in)
        else
            _copy_vec_cell!(u, I_g, I_b, vc)
        end
    end
end

@kernel function _open_vel_3d_kernel!(u, spec, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, k1, k2)
    @inbounds for g in 1:h
        I_g = _make_ci_3d(axis, k0 + g, k1, k2)
        if spec isa SupersonicInflowBoundary
            _write_vec_cell!(u, I_g, spec.u_in)
        else
            _copy_vec_cell!(u, I_g, I_b, vc)
        end
    end
end

@kernel function _open_vel_1d_kernel!(u, spec, k_b::Int, k0::Int, vc::Val{C}) where {C}
    g = @index(Global, Linear)
    I_g = CartesianIndex(k0 + g)
    if spec isa SupersonicInflowBoundary
        _write_vec_cell!(u, I_g, spec.u_in)
    else
        _copy_vec_cell!(u, I_g, CartesianIndex(k_b), vc)
    end
end

function _apply_face_vel_bc!(
        bc::Union{SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        u, grid::UniformGrid{1, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k0 = side == 1 ? 0 : (h + Nx)
    if !use_ka && backend isa CPU && u isa Array
        I_b = CartesianIndex(k_b)
        for g in 1:h
            I_g = CartesianIndex(k0 + g)
            if bc isa SupersonicInflowBoundary
                _write_vec_cell!(u, I_g, bc.u_in)
            else
                _copy_vec_cell!(u, I_g, I_b, vc)
            end
        end
    else
        k = _open_vel_1d_kernel!(backend)
        k(u, bc, k_b, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_face_vel_bc!(
        bc::Union{SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        u, grid::UniformGrid{2, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && u isa Array
        @_cpu_batch for kt in 1:Nt_tot
            I_b = _make_ci_2d(axis, k_b, kt)
            for g in 1:h
                I_g = _make_ci_2d(axis, k0 + g, kt)
                if bc isa SupersonicInflowBoundary
                    _write_vec_cell!(u, I_g, bc.u_in)
                else
                    _copy_vec_cell!(u, I_g, I_b, vc)
                end
            end
        end
    else
        k = _open_vel_2d_kernel!(backend)
        k(u, bc, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_vel_bc!(
        bc::Union{SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        u, grid::UniformGrid{3, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && u isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            I_b = _make_ci_3d(axis, k_b, k1, k2)
            for g in 1:h
                I_g = _make_ci_3d(axis, k0 + g, k1, k2)
                if bc isa SupersonicInflowBoundary
                    _write_vec_cell!(u, I_g, bc.u_in)
                else
                    _copy_vec_cell!(u, I_g, I_b, vc)
                end
            end
        end
    else
        k = _open_vel_3d_kernel!(backend)
        k(u, bc, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@inline function _open_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D},
        bc::SupersonicInflowBoundary{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD},
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    T_in = bc.p_in / (bc.rho_in * cparams.R_gas)
    _set_scalar!(rho_arr, I_g, bc.rho_in)
    _set_scalar!(p_arr, I_g, bc.p_in)
    _set_scalar!(T_arr, I_g, T_in)
    _write_vec_cell!(u_arr, I_g, bc.u_in)
    HasMHD && _write_vec_cell!(B_arr, I_g, bc.B_in)
    return nothing
end

@inline function _open_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D},
        ::ExtrapolationOutflowBoundary,
        ::CompressibleParams{D, C, FT, HasMHD},
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    _set_scalar!(p_arr, I_g, _get_rho(p_arr, I_b))
    _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
    _copy_vec_cell!(u_arr, I_g, I_b, vc)
    HasMHD && _copy_vec_cell!(B_arr, I_g, I_b, vc)
    return nothing
end

@kernel function _open_macro_2d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams::CompressibleParams{2, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}
    ) where {C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, kt)
    @inbounds for g in 1:h
        _open_macro_cell!(rho_arr, u_arr, p_arr, T_arr, B_arr, _make_ci_2d(axis, k0 + g, kt), I_b, bc, cparams, vc)
    end
end

@kernel function _open_macro_3d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams::CompressibleParams{3, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}
    ) where {C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, k1, k2)
    @inbounds for g in 1:h
        _open_macro_cell!(rho_arr, u_arr, p_arr, T_arr, B_arr, _make_ci_3d(axis, k0 + g, k1, k2), I_b, bc, cparams, vc)
    end
end

@kernel function _open_macro_1d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams::CompressibleParams{1, C, FT},
        k_b::Int, k0::Int, vc::Val{C}
    ) where {C, FT}
    g = @index(Global, Linear)
    _open_macro_cell!(rho_arr, u_arr, p_arr, T_arr, B_arr, CartesianIndex(k0 + g), CartesianIndex(k_b), bc, cparams, vc)
end

function _apply_face_comp_macro_bc!(
        bc::Union{SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{1, FT}, cparams::CompressibleParams{1, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C, FT}
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k0 = side == 1 ? 0 : (h + Nx)
    if !use_ka && backend isa CPU && rho_arr isa Array
        I_b = CartesianIndex(k_b)
        for g in 1:h
            _open_macro_cell!(rho_arr, u_arr, p_arr, T_arr, B_arr, CartesianIndex(k0 + g), I_b, bc, cparams, vc)
        end
    else
        k = _open_macro_1d_kernel!(backend)
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams, k_b, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_face_comp_macro_bc!(
        bc::Union{SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{2, FT}, cparams::CompressibleParams{2, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && rho_arr isa Array
        @_cpu_batch for kt in 1:Nt_tot
            I_b = _make_ci_2d(axis, k_b, kt)
            for g in 1:h
                _open_macro_cell!(rho_arr, u_arr, p_arr, T_arr, B_arr, _make_ci_2d(axis, k0 + g, kt), I_b, bc, cparams, vc)
            end
        end
    else
        k = _open_macro_2d_kernel!(backend)
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_comp_macro_bc!(
        bc::Union{SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{3, FT}, cparams::CompressibleParams{3, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && rho_arr isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            I_b = _make_ci_3d(axis, k_b, k1, k2)
            for g in 1:h
                _open_macro_cell!(rho_arr, u_arr, p_arr, T_arr, B_arr, _make_ci_3d(axis, k0 + g, k1, k2), I_b, bc, cparams, vc)
            end
        end
    else
        k = _open_macro_3d_kernel!(backend)
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Vectorial Jin-Xin / Bouchut Distribution Boundary Conditions
# ------------------------------------------------------------------------------
@inline function _vec_eq_cell(
        lat::VelocitySet{D, Q, FT},
        rho::FT,
        u::SVector{C, FT},
        p::FT,
        B_evol::SVector{C, FT},
        B0_vec::SVector{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    U, F = vectorial_state_and_flux(
        rho, u, p, B_evol, B0_vec, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
        cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
    )
    return SMatrix{Q, C + 2, FT, Q * (C + 2)}(
        ntuple(Val(Q * (C + 2))) do idx
            q = mod1(idx, Q)
            m = fld1(idx, Q)
            equilibrium_vectorial(lat, q, m, U, F)
        end,
    )
end

@inline function _cell_vectorial_wall_bc!(
        f_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        bc::WallBounceDomainBC,
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        axis::Int,
        inward_sign::Int,
        vc::Val{C},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    rho_b = max(_get_rho(rho_arr, I_b), cparams.rho_floor)
    p_b = max(_get_rho(p_arr, I_b), cparams.p_floor)
    is_iso = bc isa ThermalWallBoundary && !bc.adiabatic
    rho_w = is_iso ? max(p_b / (cparams.R_gas * bc.T_wall), cparams.rho_floor) : rho_b
    u_w = bc.u_wall
    u_w_tilde = u_w - cparams.U0_ft
    B_evol_b = HasMHD ? _read_u_vec(B_arr, I_b, vc) : zero(SVector{C, FT})
    B0_b = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, I_b, vc) : zero(SVector{C, FT})
    B_tot_b = (HasMHD && SplitB0) ? (B_evol_b + B0_b) : B_evol_b
    m_Bw = rho_w * u_w
    E_w = is_iso ? vectorial_total_energy(
            rho_w, u_w, p_b, B_evol_b, B_tot_b, cparams.gamma, cparams.inv_mu0, zero(FT), Val(HasMHD),
        ) : zero(FT)

    q_E_wall = zero(FT)
    if !is_iso
        w_sq = zero(FT)
        @inbounds for a in 1:C
            w_sq = @_fma(u_w[a], u_w[a], w_sq)
        end
        if w_sq > zero(FT)
            I_2 = _adj_interior_ci(I_b, axis, inward_sign)
            u_b = _read_u_vec(u_arr, I_b, vc)
            u_2 = _read_u_vec(u_arr, I_2, vc)
            mu_w = cparams.constant_transport ? cparams.mu_0_visc : p_b * (cparams.tau_f - FT(0.5))
            @inbounds for a in 1:C
                du_da = FT(inward_sign) * (FT(3) * u_b[a] - (FT(1) / FT(3)) * u_2[a] - (FT(8) / FT(3)) * u_w[a])
                tau_na = (a == axis) ? (FT(4) / FT(3)) * mu_w * du_da : mu_w * du_da
                q_E_wall -= u_w[a] * tau_na
            end
        end
    end

    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            I_g = _shift_ci(I_b, lat, q)
            oq = lat.opp[q]
            c_dot_uw = zero(FT)
            for d in 1:D
                c_dot_uw = @_fma(FT(lat.c[d, q]), u_w_tilde[d], c_dot_uw)
            end
            mass_val = @_fma(FT(2) * lat.w[q] * lat.inv_cs2 * rho_w, c_dot_uw, _get_mag(f_src, I_b, oq, 1))
            _set_mag!(f_src, I_g, q, 1, mass_val)
            two_w = FT(2) * lat.w[q]
            for a in 1:C
                _set_mag!(f_src, I_g, q, 1 + a, @_fma(two_w, m_Bw[a], -_get_mag(f_src, I_b, oq, 1 + a)))
            end
            e_val = if is_iso
                @_fma(two_w, E_w, -_get_mag(f_src, I_b, oq, C + 2))
            else
                @_fma(two_w * lat.inv_cs2 * FT(lat.c[axis, q]), q_E_wall, _get_mag(f_src, I_b, oq, C + 2))
            end
            _set_mag!(f_src, I_g, q, C + 2, e_val)
        end
    end
    return nothing
end

@inline function _direct_vec_free_slip_cell!(
        f_src,
        I_g::CartesianIndex{D},
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        axis::Int,
        inward_sign::Int,
        ::Val{C},
    ) where {D, Q, C, FT}
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            rk = refl[q]
            for m in 1:(C + 2)
                val = (m == 1 + axis) ? -_get_mag(f_src, I_b, rk, m) : _get_mag(f_src, I_b, rk, m)
                _set_mag!(f_src, I_g, q, m, val)
            end
        end
    end
    return nothing
end

@inline function _cell_vec_reg_bc!(
        f_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        spec,
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        axis::Int,
        inward_sign::Int,
        t1::Int,
        t2::Int,
        vc::Val{C},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    rho_b = max(_get_rho(rho_arr, I_b), cparams.rho_floor)
    u_b = _read_u_vec(u_arr, I_b, vc)
    p_b = max(_get_rho(p_arr, I_b), cparams.p_floor)
    B_evol_b = HasMHD ? _read_u_vec(B_arr, I_b, vc) : zero(SVector{C, FT})
    B0_b = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, I_b, vc) : zero(SVector{C, FT})

    rho_t, u_t, p_t = if spec isa RegularizedOutflowBoundary
        rho_out = FT(spec.rho_out)
        p_out = max(rho_out * p_b / rho_b, cparams.p_floor)
        u_out = spec.extrapolate_tangential ? u_b :
            SVector{C, FT}(ntuple(a -> a == axis ? @inbounds(u_b[a]) : zero(FT), vc))
        (rho_out, u_out, p_out)
    else
        u_in = _inflow_vec(spec, t1, t2, vc, FT)
        (rho_b, u_in, p_b)
    end

    U_t, F_t = vectorial_state_and_flux(
        rho_t, u_t, p_t, B_evol_b, B0_b, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
        cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
    )
    U_b, F_b = vectorial_state_and_flux(
        rho_b, u_b, p_b, B_evol_b, B0_b, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
        cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
    )
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            I_g = _shift_ci(I_b, lat, q)
            for m in 1:(C + 2)
                eq_t = equilibrium_vectorial(lat, q, m, U_t, F_t)
                eq_b = equilibrium_vectorial(lat, q, m, U_b, F_b)
                _set_mag!(f_src, I_g, q, m, eq_t + (_get_mag(f_src, I_b, q, m) - eq_b))
            end
        end
    end
    return nothing
end

@inline function _sponge_vec_cell!(
        f_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        axis::Int,
        outward_sign::Int,
        s::FT,
        vc::Val{C},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    rho_loc = max(_get_rho(rho_arr, I), cparams.rho_floor)
    u_loc = _read_u_vec(u_arr, I, vc)
    p_loc = max(_get_rho(p_arr, I), cparams.p_floor)
    B_evol = HasMHD ? _read_u_vec(B_arr, I, vc) : zero(SVector{C, FT})
    B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, I, vc) : zero(SVector{C, FT})
    u_clamped = SVector{C, FT}(
        ntuple(vc) do a
            a == axis ? FT(outward_sign) * max(FT(outward_sign) * @inbounds(u_loc[a]), zero(FT)) : @inbounds(u_loc[a])
        end,
    )
    U, F = vectorial_state_and_flux(
        rho_loc, u_clamped, p_loc, B_evol, B0_vec, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
        cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
    )
    one_m_s = one(FT) - s
    @inbounds for m in 1:(C + 2), q in 1:Q
        f_eq = equilibrium_vectorial(lat, q, m, U, F)
        _set_mag!(f_src, I, q, m, @_fma(one_m_s, _get_mag(f_src, I, q, m), s * f_eq))
    end
    return nothing
end

@kernel function _vec_wall_1d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{1, Q, FT}, bc, cparams::CompressibleParams{1, C, FT}, k_b::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_vectorial_wall_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_b), lat, bc, cparams, 1, inward_sign, vc)
    end
end
@kernel function _vec_wall_2d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{2, Q, FT}, bc, cparams::CompressibleParams{2, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    _cell_vectorial_wall_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_2d(axis, k_b, h + kt), lat, bc, cparams, axis, inward_sign, vc)
end
@kernel function _vec_wall_3d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{3, Q, FT}, bc, cparams::CompressibleParams{3, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    _cell_vectorial_wall_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_3d(axis, k_b, h + k1, h + k2), lat, bc, cparams, axis, inward_sign, vc)
end

@kernel function _vec_fs_1d_kernel!(f_src, lat::VelocitySet{1, Q, FT}, refl::SVector{Q, Int}, k_g::Int, k_b::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _direct_vec_free_slip_cell!(f_src, CartesianIndex(k_g), CartesianIndex(k_b), lat, refl, 1, inward_sign, vc)
    end
end
@kernel function _vec_fs_2d_kernel!(f_src, lat::VelocitySet{2, Q, FT}, refl::SVector{Q, Int}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _direct_vec_free_slip_cell!(f_src, _make_ci_2d(axis, k_g, kt), _make_ci_2d(axis, k_b, kt), lat, refl, axis, inward_sign, vc)
end
@kernel function _vec_fs_3d_kernel!(f_src, lat::VelocitySet{3, Q, FT}, refl::SVector{Q, Int}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _direct_vec_free_slip_cell!(f_src, _make_ci_3d(axis, k_g, k1, k2), _make_ci_3d(axis, k_b, k1, k2), lat, refl, axis, inward_sign, vc)
end

@kernel function _vec_reg_1d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{1, Q, FT}, spec, cparams::CompressibleParams{1, C, FT}, k_b::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_vec_reg_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_b), lat, spec, cparams, 1, inward_sign, 1, 1, vc)
    end
end
@kernel function _vec_reg_2d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{2, Q, FT}, spec, cparams::CompressibleParams{2, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    _cell_vec_reg_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_2d(axis, k_b, h + kt), lat, spec, cparams, axis, inward_sign, kt, 1, vc)
end
@kernel function _vec_reg_3d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{3, Q, FT}, spec, cparams::CompressibleParams{3, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    _cell_vec_reg_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_3d(axis, k_b, h + k1, h + k2), lat, spec, cparams, axis, inward_sign, k1, k2, vc)
end

@kernel function _vec_split_super_1d_kernel!(f_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT}, lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT}, k0::Int, vc::Val{C}) where {Q, C, FT}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    B0_vec = _read_u_vec(B0_arr, Ig, vc)
    _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, B0_vec, cparams))
end
@kernel function _vec_split_super_2d_kernel!(f_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT}, lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {Q, C, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, B0_vec, cparams))
    end
end
@kernel function _vec_split_super_3d_kernel!(f_src, @Const(B0_arr), bc::SupersonicInflowBoundary{C, FT}, lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = _read_u_vec(B0_arr, Ig, vc)
        _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, B0_vec, cparams))
    end
end

@kernel function _sponge_vec_1d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT}, k_edge::Int, step_in::Int, outward_sign::Int, W::Int, sigma::FT, vc::Val{C}) where {Q, C, FT}
    idx = @index(Global, Linear)
    dist = idx - 1
    inv_W = one(FT) / FT(W)
    s = sigma * ((FT(W - dist) * inv_W)^2)
    _sponge_vec_cell!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_edge + step_in * dist), lat, cparams, 1, outward_sign, s, vc)
end
@kernel function _sponge_vec_2d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT}, sigma::FT, cfg::NTuple{6, Int}, vc::Val{C}) where {Q, C, FT}
    kt = @index(Global, Linear)
    h, axis, outward_sign, k_edge, step_in, W = cfg
    inv_W = one(FT) / FT(W)
    for dist in 0:(W - 1)
        s = sigma * ((FT(W - dist) * inv_W)^2)
        _sponge_vec_cell!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_2d(axis, k_edge + step_in * dist, h + kt), lat, cparams, axis, outward_sign, s, vc)
    end
end
@kernel function _sponge_vec_3d_kernel!(f_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr), lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT}, sigma::FT, cfg::NTuple{6, Int}, vc::Val{C}) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    h, axis, outward_sign, k_edge, step_in, W = cfg
    inv_W = one(FT) / FT(W)
    for dist in 0:(W - 1)
        s = sigma * ((FT(W - dist) * inv_W)^2)
        _sponge_vec_cell!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, _make_ci_3d(axis, k_edge + step_in * dist, h + k1, h + k2), lat, cparams, axis, outward_sign, s, vc)
    end
end

@inline _apply_face_vec_bc!(::PeriodicBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, axis::Int, side::Int, vc, backend, use_ka::Bool) = nothing
@inline _apply_face_vec_bc!(::InternalRankBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, axis::Int, side::Int, vc, backend, use_ka::Bool) = nothing

function _apply_face_vec_bc!(
        bc::WallBounceDomainBC, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    if !use_ka && backend isa CPU && f_src isa Array
        _cell_vectorial_wall_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_b), lat, bc, cparams, 1, inward, vc)
    else
        k = _vec_wall_1d_kernel!(backend)
        k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, bc, cparams, k_b, inward, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::WallBounceDomainBC, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    if !use_ka && backend isa CPU && f_src isa Array
        args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, bc, cparams, h, k_b, axis, inward)
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(args[12], args[11], args[10] + kt)
            _cell_vectorial_wall_bc!(args[1], args[2], args[3], args[4], args[5], args[6], I_b, args[7], args[8], args[9], args[12], args[13], vc)
        end
    else
        k = _vec_wall_2d_kernel!(backend)
        k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, bc, cparams, h, N_ax, axis, side, inward, vc; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::WallBounceDomainBC, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    if !use_ka && backend isa CPU && f_src isa Array
        args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, bc, cparams, h, k_b, axis, inward, N1)
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, args[14])
            k2 = fld1(lin, args[14])
            I_b = _make_ci_3d(args[12], args[11], args[10] + k1, args[10] + k2)
            _cell_vectorial_wall_bc!(args[1], args[2], args[3], args[4], args[5], args[6], I_b, args[7], args[8], args[9], args[12], args[13], vc)
        end
    else
        k = _vec_wall_3d_kernel!(backend)
        k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, bc, cparams, h, N_ax, axis, side, inward, vc; ndrange = (N1, N2))
    end
    return nothing
end

function _apply_face_vec_bc!(
        ::FreeSlipBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    k_g = side == 1 ? h : (h + grid.N[1] + 1)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, 1)
    if !use_ka && backend isa CPU && f_src isa Array
        _direct_vec_free_slip_cell!(f_src, CartesianIndex(k_g), CartesianIndex(k_b), lat, refl, 1, inward, vc)
    else
        k = _vec_fs_1d_kernel!(backend)
        k(f_src, lat, refl, k_g, k_b, inward, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        ::FreeSlipBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, axis)
    if !use_ka && backend isa CPU && f_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            _direct_vec_free_slip_cell!(f_src, _make_ci_2d(axis, k_g, kt), _make_ci_2d(axis, k_b, kt), lat, refl, axis, inward, vc)
        end
    else
        k = _vec_fs_2d_kernel!(backend)
        k(f_src, lat, refl, h, N_ax, axis, side, inward, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        ::FreeSlipBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, axis)
    if !use_ka && backend isa CPU && f_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            _direct_vec_free_slip_cell!(f_src, _make_ci_3d(axis, k_g, k1, k2), _make_ci_3d(axis, k_b, k1, k2), lat, refl, axis, inward, vc)
        end
    else
        k = _vec_fs_3d_kernel!(backend)
        k(f_src, lat, refl, h, N_ax, axis, side, inward, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    spec = bc isa RegularizedInflowBoundary ? bc.profile : bc
    if !use_ka && backend isa CPU && f_src isa Array
        _cell_vec_reg_bc!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_b), lat, spec, cparams, 1, inward, 1, 1, vc)
    else
        k = _vec_reg_1d_kernel!(backend)
        k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, spec, cparams, k_b, inward, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    spec = bc isa RegularizedInflowBoundary ? bc.profile : bc
    if !use_ka && backend isa CPU && f_src isa Array
        args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, spec, cparams, h, k_b, axis, inward)
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(args[12], args[11], args[10] + kt)
            _cell_vec_reg_bc!(args[1], args[2], args[3], args[4], args[5], args[6], I_b, args[7], args[8], args[9], args[12], args[13], kt, 1, vc)
        end
    else
        k = _vec_reg_2d_kernel!(backend)
        k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, spec, cparams, h, N_ax, axis, side, inward, vc; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    spec = bc isa RegularizedInflowBoundary ? bc.profile : bc
    if !use_ka && backend isa CPU && f_src isa Array
        args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, spec, cparams, h, k_b, axis, inward, N1)
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, args[14])
            k2 = fld1(lin, args[14])
            I_b = _make_ci_3d(args[12], args[11], args[10] + k1, args[10] + k2)
            _cell_vec_reg_bc!(args[1], args[2], args[3], args[4], args[5], args[6], I_b, args[7], args[8], args[9], args[12], args[13], k1, k2, vc)
        end
    else
        k = _vec_reg_3d_kernel!(backend)
        k(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, spec, cparams, h, N_ax, axis, side, inward, vc; ndrange = (N1, N2))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::SupersonicInflowBoundary{C, FT}, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    if HasMHD && SplitB0
        if !use_ka && backend isa CPU && f_src isa Array
            for g in 1:h
                Ig = CartesianIndex(k0 + g)
                B0_vec = _read_u_vec(B0_arr, Ig, vc)
                _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, B0_vec, cparams))
            end
        else
            k = _vec_split_super_1d_kernel!(backend)
            k(f_src, B0_arr, bc, lat, cparams, k0, vc; ndrange = (h,))
        end
    else
        f_mat = _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, zero(SVector{C, FT}), cparams)
        if !use_ka && backend isa CPU && f_src isa Array
            for g in 1:h
                _write_mag_eq_cell!(f_src, CartesianIndex(k0 + g), f_mat)
            end
        else
            k = _const_mag_1d_kernel!(backend)
            k(f_src, f_mat, k0; ndrange = (h,))
        end
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::SupersonicInflowBoundary{C, FT}, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    if HasMHD && SplitB0
        if !use_ka && backend isa CPU && f_src isa Array
            args = (f_src, B0_arr, bc, lat, cparams, h, k0, axis)
            @_cpu_batch for kt in 1:Nt_tot
                for g in 1:args[6]
                    Ig = _make_ci_2d(args[8], args[7] + g, kt)
                    B0_vec = _read_u_vec(args[2], Ig, vc)
                    _write_mag_eq_cell!(args[1], Ig, _vec_eq_cell(args[4], FT(args[3].rho_in), args[3].u_in, FT(args[3].p_in), args[3].B_in, B0_vec, args[5]))
                end
            end
        else
            k = _vec_split_super_2d_kernel!(backend)
            k(f_src, B0_arr, bc, lat, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
        end
    else
        f_mat = _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, zero(SVector{C, FT}), cparams)
        if !use_ka && backend isa CPU && f_src isa Array
            @_cpu_batch for kt in 1:Nt_tot
                for g in 1:h
                    _write_mag_eq_cell!(f_src, _make_ci_2d(axis, k0 + g, kt), f_mat)
                end
            end
        else
            k = _const_mag_2d_kernel!(backend)
            k(f_src, f_mat, h, N_ax, axis, side; ndrange = (Nt_tot,))
        end
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::SupersonicInflowBoundary{C, FT}, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    if HasMHD && SplitB0
        if !use_ka && backend isa CPU && f_src isa Array
            args = (f_src, B0_arr, bc, lat, cparams, h, k0, axis, N1_tot)
            @_cpu_batch for lin in 1:(N1_tot * N2_tot)
                k1 = mod1(lin, args[9])
                k2 = fld1(lin, args[9])
                for g in 1:args[6]
                    Ig = _make_ci_3d(args[8], args[7] + g, k1, k2)
                    B0_vec = _read_u_vec(args[2], Ig, vc)
                    _write_mag_eq_cell!(args[1], Ig, _vec_eq_cell(args[4], FT(args[3].rho_in), args[3].u_in, FT(args[3].p_in), args[3].B_in, B0_vec, args[5]))
                end
            end
        else
            k = _vec_split_super_3d_kernel!(backend)
            k(f_src, B0_arr, bc, lat, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
        end
    else
        f_mat = _vec_eq_cell(lat, FT(bc.rho_in), bc.u_in, FT(bc.p_in), bc.B_in, zero(SVector{C, FT}), cparams)
        if !use_ka && backend isa CPU && f_src isa Array
            @_cpu_batch for lin in 1:(N1_tot * N2_tot)
                k1 = mod1(lin, N1_tot)
                k2 = fld1(lin, N1_tot)
                for g in 1:h
                    _write_mag_eq_cell!(f_src, _make_ci_3d(axis, k0 + g, k1, k2), f_mat)
                end
            end
        else
            k = _const_mag_3d_kernel!(backend)
            k(f_src, f_mat, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
        end
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::ExtrapolationOutflowBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT}, cparams::CompressibleParams{1, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    Nx = grid.N[1]
    if bc.sponge_width > 0 && bc.sigma_sponge > zero(FT)
        W = min(bc.sponge_width, Nx)
        k_edge = side == 1 ? (h + 1) : (h + Nx)
        step_in = side == 1 ? 1 : -1
        outward_sign = side == 1 ? -1 : 1
        sigma = FT(bc.sigma_sponge)
        if W > 0
            if !use_ka && backend isa CPU && f_src isa Array
                inv_W = one(FT) / FT(W)
                for dist in 0:(W - 1)
                    s = sigma * ((FT(W - dist) * inv_W)^2)
                    _sponge_vec_cell!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_edge + step_in * dist), lat, cparams, 1, outward_sign, s, vc)
                end
            else
                ks = _sponge_vec_1d_kernel!(backend)
                ks(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, k_edge, step_in, outward_sign, W, sigma, vc; ndrange = (W,))
            end
        end
    end
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k0 = side == 1 ? 0 : (h + Nx)
    if !use_ka && backend isa CPU && f_src isa Array
        I_b = CartesianIndex(k_b)
        for g in 1:h
            _copy_mag_cell!(f_src, CartesianIndex(k0 + g), I_b, Q, C + 2)
        end
    else
        k = _extrap_mag_1d_kernel!(backend)
        k(f_src, Q, C + 2, k_b, k0; ndrange = (h,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::ExtrapolationOutflowBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT}, cparams::CompressibleParams{2, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    if bc.sponge_width > 0 && bc.sigma_sponge > zero(FT)
        W = min(bc.sponge_width, N_ax)
        Nt = grid.N[t_ax]
        k_edge = side == 1 ? (h + 1) : (h + N_ax)
        step_in = side == 1 ? 1 : -1
        outward_sign = side == 1 ? -1 : 1
        sigma = FT(bc.sigma_sponge)
        cfg = (h, axis, outward_sign, k_edge, step_in, W)
        if W > 0
            if !use_ka && backend isa CPU && f_src isa Array
                inv_W = one(FT) / FT(W)
                args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, sigma, cfg)
                @_cpu_batch for kt in 1:Nt
                    h_l, ax_l, out_l, ke_l, st_l, w_l = args[10]
                    for dist in 0:(w_l - 1)
                        s = args[9] * ((FT(w_l - dist) * inv_W)^2)
                        _sponge_vec_cell!(args[1], args[2], args[3], args[4], args[5], args[6], _make_ci_2d(ax_l, ke_l + st_l * dist, h_l + kt), args[7], args[8], ax_l, out_l, s, vc)
                    end
                end
            else
                ks = _sponge_vec_2d_kernel!(backend)
                ks(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, sigma, cfg, vc; ndrange = (Nt,))
            end
        end
    end
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && f_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            I_b = _make_ci_2d(axis, k_b, kt)
            for g in 1:h
                _copy_mag_cell!(f_src, _make_ci_2d(axis, k0 + g, kt), I_b, Q, C + 2)
            end
        end
    else
        k = _extrap_mag_2d_kernel!(backend)
        k(f_src, Q, C + 2, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::ExtrapolationOutflowBoundary, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT}, cparams::CompressibleParams{3, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    if bc.sponge_width > 0 && bc.sigma_sponge > zero(FT)
        W = min(bc.sponge_width, N_ax)
        N1, N2 = grid.N[t1], grid.N[t2]
        k_edge = side == 1 ? (h + 1) : (h + N_ax)
        step_in = side == 1 ? 1 : -1
        outward_sign = side == 1 ? -1 : 1
        sigma = FT(bc.sigma_sponge)
        cfg = (h, axis, outward_sign, k_edge, step_in, W)
        if W > 0
            if !use_ka && backend isa CPU && f_src isa Array
                inv_W = one(FT) / FT(W)
                args = (f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, sigma, cfg, N1)
                @_cpu_batch for lin in 1:(N1 * N2)
                    k1 = mod1(lin, args[11])
                    k2 = fld1(lin, args[11])
                    h_l, ax_l, out_l, ke_l, st_l, w_l = args[10]
                    for dist in 0:(w_l - 1)
                        s = args[9] * ((FT(w_l - dist) * inv_W)^2)
                        _sponge_vec_cell!(args[1], args[2], args[3], args[4], args[5], args[6], _make_ci_3d(ax_l, ke_l + st_l * dist, h_l + k1, h_l + k2), args[7], args[8], ax_l, out_l, s, vc)
                    end
                end
            else
                ks = _sponge_vec_3d_kernel!(backend)
                ks(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, cparams, sigma, cfg, vc; ndrange = (N1, N2))
            end
        end
    end
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && f_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            I_b = _make_ci_3d(axis, k_b, k1, k2)
            for g in 1:h
                _copy_mag_cell!(f_src, _make_ci_3d(axis, k0 + g, k1, k2), I_b, Q, C + 2)
            end
        end
    else
        k = _extrap_mag_3d_kernel!(backend)
        k(f_src, Q, C + 2, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@inline _apply_vec_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary},
    f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka,
) = _apply_face_vec_bc!(bc, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka)
@inline _apply_vec_wall_only!(::AbstractDomainBC, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka) = nothing

@inline _apply_vec_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        SupersonicInflowBoundary,
        ExtrapolationOutflowBoundary,
    },
    f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka,
) = _apply_face_vec_bc!(bc, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka)
@inline _apply_vec_open_only!(::AbstractDomainBC, f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka) = nothing

"""
    apply_vectorial_hydro_bcs!(f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat,
                               bcs, cparams, vc, backend; use_ka=false)

Apply periodic, wall (no-slip / thermal), free-slip, regularized inflow/outflow,
supersonic inflow, or extrapolation/sponge boundary conditions on the `(N_tot..., Q, C + 2)`
vectorial Jin–Xin / Bouchut population buffer `f_src`.
"""
function apply_vectorial_hydro_bcs!(
        f_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        bcs::DomainBoundaries{1},
        cparams::CompressibleParams{1, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_mag_sweep!(f_src, grid, Q, C + 2, backend, use_ka)
    else
        _apply_face_vec_bc!(bcs.faces[1], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
        _apply_face_vec_bc!(bcs.faces[2], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    end
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_vectorial_hydro_bcs!(
        f_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        bcs::DomainBoundaries{2},
        cparams::CompressibleParams{2, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_mag_sweep!(f_src, grid, Q, C + 2, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    _apply_vec_open_only!(bcs.faces[1], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[2], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[3], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 1, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[4], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 2, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[1], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[2], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[3], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 1, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[4], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 2, vc, backend, use_ka)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

function apply_vectorial_hydro_bcs!(
        f_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        bcs::DomainBoundaries{3},
        cparams::CompressibleParams{3, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_mag_sweep!(f_src, grid, Q, C + 2, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
    end
    _apply_vec_open_only!(bcs.faces[1], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[2], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[3], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 1, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[4], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 2, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[5], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 3, 1, vc, backend, use_ka)
    _apply_vec_open_only!(bcs.faces[6], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 3, 2, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[1], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 1, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[2], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 1, 2, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[3], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 1, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[4], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 2, 2, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[5], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 3, 1, vc, backend, use_ka)
    _apply_vec_wall_only!(bcs.faces[6], f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, 3, 2, vc, backend, use_ka)
    if use_ka || !(backend isa CPU)
        synchronize(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Time-varying SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer} kernels & dispatch
# ------------------------------------------------------------------------------
@inline function _tv_hydro_eq_cell(
        lat::VelocitySet{D, Q, FT},
        rho_in::FT,
        u_tilde::SVector{C, FT},
        p_val::FT,
        B_in::SVector{C, FT},
        inv_mu0::FT,
        ::Val{HasMHD},
        ::Val{IsComp},
    ) where {D, Q, C, FT, HasMHD, IsComp}
    z_vec = zero(SVector{C, FT})
    pi_dev = compute_stress_deviator(
        rho_in, u_tilde, p_val, B_in, z_vec, inv_mu0, lat.cs2,
        Val(D), Val(HasMHD), Val(false),
    )
    return SVector{Q, FT}(
        ntuple(Val(Q)) do q
            base = equilibrium_hydro(lat, q, rho_in, u_tilde, pi_dev, Val(false))
            if IsComp && D > 1
                @inbounds base + lat.w[q] * hermite3_compressible_equilibrium_term(lat, q, rho_in, u_tilde, p_val)
            else
                base
            end
        end,
    )
end

@inline function _tv_energy_cell(
        lat::VelocitySet{D, Q, FT},
        rho_in::FT,
        u_in::SVector{C, FT},
        p_in::FT,
        B_in::SVector{C, FT},
        B0_vec::SVector{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    u_tilde = u_in - cparams.U0_ft
    u_sq = sum(abs2, u_tilde)
    b_sq = HasMHD ? sum(abs2, B_in) : zero(FT)
    e_mag = HasMHD ? FT(0.5) * cparams.inv_mu0 * b_sq : zero(FT)
    E_tilde = p_in / (cparams.gamma - one(FT)) + FT(0.5) * rho_in * u_sq + e_mag
    q_E, R_E_dev = compute_energy_flux_and_tensor(
        E_tilde, rho_in, u_tilde, p_in, B_in, B0_vec, cparams.inv_mu0, lat.cs2,
        Val(D), Val(HasMHD), Val(SplitB0),
    )
    return SVector{Q, FT}(ntuple(q -> equilibrium_energy(lat, q, E_tilde, q_E, R_E_dev), Val(Q)))
end

@inline function _tv_mag_cell(
        lat_m::VelocitySet{D, Qm, FT},
        u_in::SVector{C, FT},
        B_in::SVector{C, FT},
        psi_in::FT,
        B0_vec::SVector{C, FT},
        ::Val{C_mag},
        ch2::FT,
        u_shift::SVector{C, FT},
    ) where {D, Qm, C, C_mag, FT}
    u_tilde = u_in - u_shift
    B_tot = B_in + B0_vec
    g_vecs = if C_mag > C
        ntuple(
            k -> equilibrium_magnetic_glm(
                lat_m, k, u_tilde, B_in, B_tot, psi_in, ch2, u_shift, Val(C + 1),
            ),
            Val(Qm),
        )
    else
        ntuple(k -> equilibrium_magnetic(lat_m, k, u_tilde, B_in, B_tot, u_shift), Val(Qm))
    end
    return SMatrix{Qm, C_mag, FT, Qm * C_mag}(
        ntuple(Val(Qm * C_mag)) do idx
            k = mod1(idx, Qm)
            a = fld1(idx, Qm)
            @inbounds g_vecs[k][a]
        end,
    )
end

# --- Vectorial hydro (1D, 2D, 3D) ---
@kernel function _tv_vec_1d_kernel!(
        f_src, @Const(B0_arr), dv::InflowDevView{1, C, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0}, k0::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD, SplitB0}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
    B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
    _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
end

@kernel function _tv_vec_2d_kernel!(
        f_src, @Const(B0_arr), dv::InflowDevView{2, C, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD, SplitB0}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, kt, 1, vc)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
        _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
    end
end

@kernel function _tv_vec_3d_kernel!(
        f_src, @Const(B0_arr), dv::InflowDevView{3, C, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD, SplitB0}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, k1, k2, vc)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
        _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
    end
end

function _apply_face_vec_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && f_src isa Array
        rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
            _write_mag_eq_cell!(f_src, Ig, _vec_eq_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
        end
    else
        k = _tv_vec_1d_kernel!(backend)
        k(f_src, B0_arr, dv, lat, cparams, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && f_src isa Array
        args = (f_src, B0_arr, dv, lat, cparams, h, k0, axis)
        @_cpu_batch for kt in 1:Nt_tot
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[3], kt, 1, vc)
            for g in 1:args[6]
                Ig = _make_ci_2d(args[8], args[7] + g, kt)
                B0_vec = (HasMHD && SplitB0) ? _read_u_vec(args[2], Ig, vc) : zero(SVector{C, FT})
                _write_mag_eq_cell!(args[1], Ig, _vec_eq_cell(args[4], rho_in, u_in, p_in, B_in, B0_vec, args[5]))
            end
        end
    else
        k = _tv_vec_2d_kernel!(backend)
        k(f_src, B0_arr, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_vec_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        f_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && f_src isa Array
        args = (f_src, B0_arr, dv, lat, cparams, h, k0, axis, N1_tot)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[9])
            k2 = fld1(lin, args[9])
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[3], k1, k2, vc)
            for g in 1:args[6]
                Ig = _make_ci_3d(args[8], args[7] + g, k1, k2)
                B0_vec = (HasMHD && SplitB0) ? _read_u_vec(args[2], Ig, vc) : zero(SVector{C, FT})
                _write_mag_eq_cell!(args[1], Ig, _vec_eq_cell(args[4], rho_in, u_in, p_in, B_in, B0_vec, args[5]))
            end
        end
    else
        k = _tv_vec_3d_kernel!(backend)
        k(f_src, B0_arr, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

# --- Magnetic g_src (1D, 2D, 3D, with/without B0_arr & GLM) ---
@inline _tv_read_b0(::Nothing, ::CartesianIndex, ::Val{C}, ::Type{FT}) where {C, FT} = zero(SVector{C, FT})
@inline _tv_read_b0(B0_arr, Ig::CartesianIndex, vc::Val{C}, ::Type{FT}) where {C, FT} =
    isempty(B0_arr) ? zero(SVector{C, FT}) : _read_u_vec(B0_arr, Ig, vc)

@kernel function _tv_mag_1d_kernel!(
        g_src, @Const(B0_arr), dv::InflowDevView{1, C, FT}, lat_m::VelocitySet{1, Qm, FT},
        k0::Int, ch2::FT, u_shift::SVector{C, FT}, vc::Val{C}, vc_mag::Val{C_mag},
    ) where {Qm, C, C_mag, FT}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    _, u_in, _, B_in, psi_in = _inflow_at(dv, 1, 1, vc)
    B0_vec = _tv_read_b0(B0_arr, Ig, vc, FT)
    _write_mag_eq_cell!(g_src, Ig, _tv_mag_cell(lat_m, u_in, B_in, psi_in, B0_vec, vc_mag, ch2, u_shift))
end

@kernel function _tv_mag_2d_kernel!(
        g_src, @Const(B0_arr), dv::InflowDevView{2, C, FT}, lat_m::VelocitySet{2, Qm, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, ch2::FT, u_shift::SVector{C, FT},
        vc::Val{C}, vc_mag::Val{C_mag},
    ) where {Qm, C, C_mag, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    _, u_in, _, B_in, psi_in = _inflow_at(dv, kt, 1, vc)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = _tv_read_b0(B0_arr, Ig, vc, FT)
        _write_mag_eq_cell!(g_src, Ig, _tv_mag_cell(lat_m, u_in, B_in, psi_in, B0_vec, vc_mag, ch2, u_shift))
    end
end

@kernel function _tv_mag_3d_kernel!(
        g_src, @Const(B0_arr), dv::InflowDevView{3, C, FT}, lat_m::VelocitySet{3, Qm, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, ch2::FT, u_shift::SVector{C, FT},
        vc::Val{C}, vc_mag::Val{C_mag},
    ) where {Qm, C, C_mag, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    _, u_in, _, B_in, psi_in = _inflow_at(dv, k1, k2, vc)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = _tv_read_b0(B0_arr, Ig, vc, FT)
        _write_mag_eq_cell!(g_src, Ig, _tv_mag_cell(lat_m, u_in, B_in, psi_in, B0_vec, vc_mag, ch2, u_shift))
    end
end

function _apply_tv_mag_face!(
        dv::InflowDevView{1, C, FT}, g_src, B0_arr, grid::UniformGrid{1, FT}, lat_m::VelocitySet{1, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, vc_mag::Val{C_mag}, backend, use_ka::Bool,
        ch2::FT, u_shift::SVector{C, FT},
    ) where {Qm, C, C_mag, FT}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    if !use_ka && backend isa CPU && g_src isa Array
        _, u_in, _, B_in, psi_in = _inflow_at(dv, 1, 1, vc)
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            B0_vec = _tv_read_b0(B0_arr, Ig, vc, FT)
            _write_mag_eq_cell!(g_src, Ig, _tv_mag_cell(lat_m, u_in, B_in, psi_in, B0_vec, vc_mag, ch2, u_shift))
        end
    else
        k = _tv_mag_1d_kernel!(backend)
        k(g_src, B0_arr, dv, lat_m, k0, ch2, u_shift, vc, vc_mag; ndrange = (h,))
    end
    return nothing
end

function _apply_tv_mag_face!(
        dv::InflowDevView{2, C, FT}, g_src, B0_arr, grid::UniformGrid{2, FT}, lat_m::VelocitySet{2, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, vc_mag::Val{C_mag}, backend, use_ka::Bool,
        ch2::FT, u_shift::SVector{C, FT},
    ) where {Qm, C, C_mag, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        args = (g_src, B0_arr, dv, lat_m, h, k0, axis, ch2, u_shift)
        @_cpu_batch for kt in 1:Nt_tot
            _, u_in, _, B_in, psi_in = _inflow_at(args[3], kt, 1, vc)
            for g in 1:args[5]
                Ig = _make_ci_2d(args[7], args[6] + g, kt)
                B0_vec = _tv_read_b0(args[2], Ig, vc, FT)
                _write_mag_eq_cell!(args[1], Ig, _tv_mag_cell(args[4], u_in, B_in, psi_in, B0_vec, vc_mag, args[8], args[9]))
            end
        end
    else
        k = _tv_mag_2d_kernel!(backend)
        k(g_src, B0_arr, dv, lat_m, h, N_ax, axis, side, ch2, u_shift, vc, vc_mag; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_tv_mag_face!(
        dv::InflowDevView{3, C, FT}, g_src, B0_arr, grid::UniformGrid{3, FT}, lat_m::VelocitySet{3, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, vc_mag::Val{C_mag}, backend, use_ka::Bool,
        ch2::FT, u_shift::SVector{C, FT},
    ) where {Qm, C, C_mag, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    if !use_ka && backend isa CPU && g_src isa Array
        args = (g_src, B0_arr, dv, lat_m, h, k0, axis, N1_tot, ch2, u_shift)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[8])
            k2 = fld1(lin, args[8])
            _, u_in, _, B_in, psi_in = _inflow_at(args[3], k1, k2, vc)
            for g in 1:args[5]
                Ig = _make_ci_3d(args[7], args[6] + g, k1, k2)
                B0_vec = _tv_read_b0(args[2], Ig, vc, FT)
                _write_mag_eq_cell!(args[1], Ig, _tv_mag_cell(args[4], u_in, B_in, psi_in, B0_vec, vc_mag, args[9], args[10]))
            end
        end
    else
        k = _tv_mag_3d_kernel!(backend)
        k(g_src, B0_arr, dv, lat_m, h, N_ax, axis, side, ch2, u_shift, vc, vc_mag; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        g_src, grid::UniformGrid{1, FT}, lat_m::VelocitySet{1, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, u_shift::SVector{C, FT} = zero(SVector{C, FT}), B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 3)
    if C_mag > C
        _apply_tv_mag_face!(bc.profile.dev_view, g_src, B0_arr, grid, lat_m, axis, side, vc, Val(C + 1), backend, use_ka, ch2, u_shift)
    else
        _apply_tv_mag_face!(bc.profile.dev_view, g_src, B0_arr, grid, lat_m, axis, side, vc, vc, backend, use_ka, ch2, u_shift)
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        g_src, grid::UniformGrid{2, FT}, lat_m::VelocitySet{2, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, u_shift::SVector{C, FT} = zero(SVector{C, FT}), B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 4)
    if C_mag > C
        _apply_tv_mag_face!(bc.profile.dev_view, g_src, B0_arr, grid, lat_m, axis, side, vc, Val(C + 1), backend, use_ka, ch2, u_shift)
    else
        _apply_tv_mag_face!(bc.profile.dev_view, g_src, B0_arr, grid, lat_m, axis, side, vc, vc, backend, use_ka, ch2, u_shift)
    end
    return nothing
end

function _apply_face_mag_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        g_src, grid::UniformGrid{3, FT}, lat_m::VelocitySet{3, Qm, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        ch2::FT = lat_m.cs2, u_shift::SVector{C, FT} = zero(SVector{C, FT}), B0_arr = nothing,
    ) where {Qm, FT, C}
    C_mag = size(g_src, 5)
    if C_mag > C
        _apply_tv_mag_face!(bc.profile.dev_view, g_src, B0_arr, grid, lat_m, axis, side, vc, Val(C + 1), backend, use_ka, ch2, u_shift)
    else
        _apply_tv_mag_face!(bc.profile.dev_view, g_src, B0_arr, grid, lat_m, axis, side, vc, vc, backend, use_ka, ch2, u_shift)
    end
    return nothing
end

# --- Macroscopic fields (rho, u, p, T, B, psi) ---
@kernel function _tv_macro_1d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, dv::InflowDevView{1, C, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD}, k0::Int, vc::Val{C},
    ) where {C, FT, HasMHD}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
    _set_scalar!(rho_arr, Ig, rho_in)
    _set_scalar!(p_arr, Ig, p_in)
    _set_scalar!(T_arr, Ig, p_in / (rho_in * cparams.R_gas))
    _write_vec_cell!(u_arr, Ig, u_in)
    HasMHD && _write_vec_cell!(B_arr, Ig, B_in)
end

@kernel function _tv_macro_2d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, dv::InflowDevView{2, C, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {C, FT, HasMHD}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, kt, 1, vc)
    T_in = p_in / (rho_in * cparams.R_gas)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        _set_scalar!(rho_arr, Ig, rho_in)
        _set_scalar!(p_arr, Ig, p_in)
        _set_scalar!(T_arr, Ig, T_in)
        _write_vec_cell!(u_arr, Ig, u_in)
        HasMHD && _write_vec_cell!(B_arr, Ig, B_in)
    end
end

@kernel function _tv_macro_3d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, dv::InflowDevView{3, C, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {C, FT, HasMHD}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, k1, k2, vc)
    T_in = p_in / (rho_in * cparams.R_gas)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        _set_scalar!(rho_arr, Ig, rho_in)
        _set_scalar!(p_arr, Ig, p_in)
        _set_scalar!(T_arr, Ig, T_in)
        _write_vec_cell!(u_arr, Ig, u_in)
        HasMHD && _write_vec_cell!(B_arr, Ig, B_in)
    end
end

function _apply_face_comp_macro_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{1, FT}, cparams::CompressibleParams{1, C, FT, HasMHD},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C, FT, HasMHD}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && rho_arr isa Array
        rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
        T_in = p_in / (rho_in * cparams.R_gas)
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            _set_scalar!(rho_arr, Ig, rho_in)
            _set_scalar!(p_arr, Ig, p_in)
            _set_scalar!(T_arr, Ig, T_in)
            _write_vec_cell!(u_arr, Ig, u_in)
            HasMHD && _write_vec_cell!(B_arr, Ig, B_in)
        end
    else
        k = _tv_macro_1d_kernel!(backend)
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, dv, cparams, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_face_comp_macro_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{2, FT}, cparams::CompressibleParams{2, C, FT, HasMHD},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C, FT, HasMHD}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && rho_arr isa Array
        args = (rho_arr, u_arr, p_arr, T_arr, B_arr, dv, cparams, h, k0, axis)
        @_cpu_batch for kt in 1:Nt_tot
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[6], kt, 1, vc)
            T_in = p_in / (rho_in * args[7].R_gas)
            for g in 1:args[8]
                Ig = _make_ci_2d(args[10], args[9] + g, kt)
                _set_scalar!(args[1], Ig, rho_in)
                _set_scalar!(args[3], Ig, p_in)
                _set_scalar!(args[4], Ig, T_in)
                _write_vec_cell!(args[2], Ig, u_in)
                HasMHD && _write_vec_cell!(args[5], Ig, B_in)
            end
        end
    else
        k = _tv_macro_2d_kernel!(backend)
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, dv, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_comp_macro_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{3, FT}, cparams::CompressibleParams{3, C, FT, HasMHD},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C, FT, HasMHD}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && rho_arr isa Array
        args = (rho_arr, u_arr, p_arr, T_arr, B_arr, dv, cparams, h, k0, axis, N1_tot)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[11])
            k2 = fld1(lin, args[11])
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[6], k1, k2, vc)
            T_in = p_in / (rho_in * args[7].R_gas)
            for g in 1:args[8]
                Ig = _make_ci_3d(args[10], args[9] + g, k1, k2)
                _set_scalar!(args[1], Ig, rho_in)
                _set_scalar!(args[3], Ig, p_in)
                _set_scalar!(args[4], Ig, T_in)
                _write_vec_cell!(args[2], Ig, u_in)
                HasMHD && _write_vec_cell!(args[5], Ig, B_in)
            end
        end
    else
        k = _tv_macro_3d_kernel!(backend)
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, dv, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

# --- GLM psi ghost fill ---
@kernel function _tv_psi_1d_kernel!(psi_arr, dv::InflowDevView{1, C, FT}, k0::Int) where {C, FT}
    g = @index(Global, Linear)
    _set_scalar!(psi_arr, CartesianIndex(k0 + g), @inbounds(dv.psi[1]))
end

@kernel function _tv_psi_2d_kernel!(psi_arr, dv::InflowDevView{2, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int) where {C, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    pv = @inbounds dv.psi[kt]
    @inbounds for g in 1:h
        _set_scalar!(psi_arr, _make_ci_2d(axis, k0 + g, kt), pv)
    end
end

@kernel function _tv_psi_3d_kernel!(psi_arr, dv::InflowDevView{3, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int) where {C, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    pv = @inbounds dv.psi[k1, k2]
    @inbounds for g in 1:h
        _set_scalar!(psi_arr, _make_ci_3d(axis, k0 + g, k1, k2), pv)
    end
end

function _apply_face_psi_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        psi_arr, grid::UniformGrid{1, FT}, axis::Int, side::Int, backend, use_ka::Bool,
    ) where {C, FT}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && psi_arr isa Array
        pv = @inbounds dv.psi[1]
        for g in 1:h
            _set_scalar!(psi_arr, CartesianIndex(k0 + g), pv)
        end
    else
        k = _tv_psi_1d_kernel!(backend)
        k(psi_arr, dv, k0; ndrange = (h,))
    end
    return nothing
end

function _apply_face_psi_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        psi_arr, grid::UniformGrid{2, FT}, axis::Int, side::Int, backend, use_ka::Bool,
    ) where {C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && psi_arr isa Array
        args = (psi_arr, dv, h, k0, axis)
        @_cpu_batch for kt in 1:Nt_tot
            pv = @inbounds args[2].psi[kt]
            for g in 1:args[3]
                _set_scalar!(args[1], _make_ci_2d(args[5], args[4] + g, kt), pv)
            end
        end
    else
        k = _tv_psi_2d_kernel!(backend)
        k(psi_arr, dv, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_psi_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        psi_arr, grid::UniformGrid{3, FT}, axis::Int, side::Int, backend, use_ka::Bool,
    ) where {C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && psi_arr isa Array
        args = (psi_arr, dv, h, k0, axis, N1_tot)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[6])
            k2 = fld1(lin, args[6])
            pv = @inbounds args[2].psi[k1, k2]
            for g in 1:args[3]
                _set_scalar!(args[1], _make_ci_3d(args[5], args[4] + g, k1, k2), pv)
            end
        end
    else
        k = _tv_psi_3d_kernel!(backend)
        k(psi_arr, dv, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

# --- Velocity ghost fill ---
@kernel function _tv_vel_1d_kernel!(u, dv::InflowDevView{1, C, FT}, k0::Int, vc::Val{C}) where {C, FT}
    g = @index(Global, Linear)
    _, u_in, _, _, _ = _inflow_at(dv, 1, 1, vc)
    _write_vec_cell!(u, CartesianIndex(k0 + g), u_in)
end

@kernel function _tv_vel_2d_kernel!(u, dv::InflowDevView{2, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C, FT}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    _, u_in, _, _, _ = _inflow_at(dv, kt, 1, vc)
    @inbounds for g in 1:h
        _write_vec_cell!(u, _make_ci_2d(axis, k0 + g, kt), u_in)
    end
end

@kernel function _tv_vel_3d_kernel!(u, dv::InflowDevView{3, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C, FT}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    _, u_in, _, _, _ = _inflow_at(dv, k1, k2, vc)
    @inbounds for g in 1:h
        _write_vec_cell!(u, _make_ci_3d(axis, k0 + g, k1, k2), u_in)
    end
end

function _apply_face_vel_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        u, grid::UniformGrid{1, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && u isa Array
        _, u_in, _, _, _ = _inflow_at(dv, 1, 1, vc)
        for g in 1:h
            _write_vec_cell!(u, CartesianIndex(k0 + g), u_in)
        end
    else
        k = _tv_vel_1d_kernel!(backend)
        k(u, dv, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_face_vel_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        u, grid::UniformGrid{2, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && u isa Array
        args = (u, dv, h, k0, axis)
        @_cpu_batch for kt in 1:Nt_tot
            _, u_in, _, _, _ = _inflow_at(args[2], kt, 1, vc)
            for g in 1:args[3]
                _write_vec_cell!(args[1], _make_ci_2d(args[5], args[4] + g, kt), u_in)
            end
        end
    else
        k = _tv_vel_2d_kernel!(backend)
        k(u, dv, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_vel_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        u, grid::UniformGrid{3, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && u isa Array
        args = (u, dv, h, k0, axis, N1_tot)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[6])
            k2 = fld1(lin, args[6])
            _, u_in, _, _, _ = _inflow_at(args[2], k1, k2, vc)
            for g in 1:args[3]
                _write_vec_cell!(args[1], _make_ci_3d(args[5], args[4] + g, k1, k2), u_in)
            end
        end
    else
        k = _tv_vel_3d_kernel!(backend)
        k(u, dv, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

# --- Hermite compressible hydro f_src, energy h_src, transverse phi_src ---
@kernel function _tv_comp_pop_1d_kernel!(
        pop_src, dv::InflowDevView{1, C, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD}, k0::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD}
    g = @index(Global, Linear)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
    f_eq = _tv_hydro_eq_cell(lat, rho_in, u_in - cparams.U0_ft, p_in, B_in, cparams.inv_mu0, Val(HasMHD), Val(true))
    _write_pop_vec_cell!(pop_src, CartesianIndex(k0 + g), f_eq)
end

@kernel function _tv_comp_pop_2d_kernel!(
        pop_src, dv::InflowDevView{2, C, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, kt, 1, vc)
    f_eq = _tv_hydro_eq_cell(lat, rho_in, u_in - cparams.U0_ft, p_in, B_in, cparams.inv_mu0, Val(HasMHD), Val(true))
    @inbounds for g in 1:h
        _write_pop_vec_cell!(pop_src, _make_ci_2d(axis, k0 + g, kt), f_eq)
    end
end

@kernel function _tv_comp_pop_3d_kernel!(
        pop_src, dv::InflowDevView{3, C, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, k1, k2, vc)
    f_eq = _tv_hydro_eq_cell(lat, rho_in, u_in - cparams.U0_ft, p_in, B_in, cparams.inv_mu0, Val(HasMHD), Val(true))
    @inbounds for g in 1:h
        _write_pop_vec_cell!(pop_src, _make_ci_3d(axis, k0 + g, k1, k2), f_eq)
    end
end

function _apply_face_comp_pop_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        pop_src, rho_arr, u_arr, p_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD}, axis::Int, side::Int,
        vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, FT, C, HasMHD}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && pop_src isa Array
        rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
        f_eq = _tv_hydro_eq_cell(lat, rho_in, u_in - cparams.U0_ft, p_in, B_in, cparams.inv_mu0, Val(HasMHD), Val(true))
        for g in 1:h
            _write_pop_vec_cell!(pop_src, CartesianIndex(k0 + g), f_eq)
        end
    else
        k = _tv_comp_pop_1d_kernel!(backend)
        k(pop_src, dv, lat, cparams, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        pop_src, rho_arr, u_arr, p_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD}, axis::Int, side::Int,
        vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, FT, C, HasMHD}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && pop_src isa Array
        args = (pop_src, dv, lat, cparams, h, k0, axis)
        @_cpu_batch for kt in 1:Nt_tot
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[2], kt, 1, vc)
            f_eq = _tv_hydro_eq_cell(args[3], rho_in, u_in - args[4].U0_ft, p_in, B_in, args[4].inv_mu0, Val(HasMHD), Val(true))
            for g in 1:args[5]
                _write_pop_vec_cell!(args[1], _make_ci_2d(args[7], args[6] + g, kt), f_eq)
            end
        end
    else
        k = _tv_comp_pop_2d_kernel!(backend)
        k(pop_src, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        pop_src, rho_arr, u_arr, p_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD}, axis::Int, side::Int,
        vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, FT, C, HasMHD}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && pop_src isa Array
        args = (pop_src, dv, lat, cparams, h, k0, axis, N1_tot)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[8])
            k2 = fld1(lin, args[8])
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[2], k1, k2, vc)
            f_eq = _tv_hydro_eq_cell(args[3], rho_in, u_in - args[4].U0_ft, p_in, B_in, args[4].inv_mu0, Val(HasMHD), Val(true))
            for g in 1:args[5]
                _write_pop_vec_cell!(args[1], _make_ci_3d(args[7], args[6] + g, k1, k2), f_eq)
            end
        end
    else
        k = _tv_comp_pop_3d_kernel!(backend)
        k(pop_src, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@kernel function _tv_energy_1d_kernel!(
        h_src, @Const(B0_arr), dv::InflowDevView{1, C, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0}, k0::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD, SplitB0}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
    B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
    _write_pop_vec_cell!(h_src, Ig, _tv_energy_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
end

@kernel function _tv_energy_2d_kernel!(
        h_src, @Const(B0_arr), dv::InflowDevView{2, C, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD, SplitB0}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, kt, 1, vc)
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
        _write_pop_vec_cell!(h_src, Ig, _tv_energy_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
    end
end

@kernel function _tv_energy_3d_kernel!(
        h_src, @Const(B0_arr), dv::InflowDevView{3, C, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0}, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C},
    ) where {Q, C, FT, HasMHD, SplitB0}
    k1, k2 = @index(Global, NTuple)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, k1, k2, vc)
    @inbounds for g in 1:h
        Ig = _make_ci_3d(axis, k0 + g, k1, k2)
        B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
        _write_pop_vec_cell!(h_src, Ig, _tv_energy_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
    end
end

function _apply_face_energy_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && h_src isa Array
        rho_in, u_in, p_in, B_in, _ = _inflow_at(dv, 1, 1, vc)
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            B0_vec = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, Ig, vc) : zero(SVector{C, FT})
            _write_pop_vec_cell!(h_src, Ig, _tv_energy_cell(lat, rho_in, u_in, p_in, B_in, B0_vec, cparams))
        end
    else
        k = _tv_energy_1d_kernel!(backend)
        k(h_src, B0_arr, dv, lat, cparams, k0, vc; ndrange = (h,))
    end
    return nothing
end

function _apply_face_energy_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && h_src isa Array
        args = (h_src, B0_arr, dv, lat, cparams, h, k0, axis)
        @_cpu_batch for kt in 1:Nt_tot
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[3], kt, 1, vc)
            for g in 1:args[6]
                Ig = _make_ci_2d(args[8], args[7] + g, kt)
                B0_vec = (HasMHD && SplitB0) ? _read_u_vec(args[2], Ig, vc) : zero(SVector{C, FT})
                _write_pop_vec_cell!(args[1], Ig, _tv_energy_cell(args[4], rho_in, u_in, p_in, B_in, B0_vec, args[5]))
            end
        end
    else
        k = _tv_energy_2d_kernel!(backend)
        k(h_src, B0_arr, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_energy_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{3, C, FT}},
        h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {Q, C, FT, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && h_src isa Array
        args = (h_src, B0_arr, dv, lat, cparams, h, k0, axis, N1_tot)
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, args[9])
            k2 = fld1(lin, args[9])
            rho_in, u_in, p_in, B_in, _ = _inflow_at(args[3], k1, k2, vc)
            for g in 1:args[6]
                Ig = _make_ci_3d(args[8], args[7] + g, k1, k2)
                B0_vec = (HasMHD && SplitB0) ? _read_u_vec(args[2], Ig, vc) : zero(SVector{C, FT})
                _write_pop_vec_cell!(args[1], Ig, _tv_energy_cell(args[4], rho_in, u_in, p_in, B_in, B0_vec, args[5]))
            end
        end
    else
        k = _tv_energy_3d_kernel!(backend)
        k(h_src, B0_arr, dv, lat, cparams, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@kernel function _tv_phi_1d_kernel!(
        phi_src, @Const(B0_arr), dv::InflowDevView{1, C, FT}, lat_t::VelocitySet{1, Qt, FT},
        inv_mu0::FT, u_shift::SVector{C, FT}, k0::Int, a_comp::Int, vc::Val{C},
        vmhd::Val{HasMHD}, vsplit::Val{SplitB0},
    ) where {Qt, C, FT, HasMHD, SplitB0}
    g = @index(Global, Linear)
    Ig = CartesianIndex(k0 + g)
    rho_in, u_in, _, B_in, _ = _inflow_at(dv, 1, 1, vc)
    u_tilde = u_in - u_shift
    B0_vec = (HasMHD && SplitB0) ? _tv_read_b0(B0_arr, Ig, vc, FT) : zero(SVector{C, FT})
    flux_a = compute_transverse_flux(
        rho_in, @inbounds(u_tilde[a_comp]), u_tilde, @inbounds(B_in[a_comp]), B_in,
        @inbounds(B0_vec[a_comp]), B0_vec, inv_mu0, Val(1), vmhd, vsplit,
    )
    rho_ua = rho_in * @inbounds(u_tilde[a_comp])
    phi_eq = SVector{Qt, FT}(ntuple(k -> equilibrium_transverse(lat_t, k, rho_ua, flux_a), Val(Qt)))
    _write_pop_vec_cell!(phi_src, Ig, phi_eq)
end

@kernel function _tv_phi_2d_kernel!(
        phi_src, @Const(B0_arr), dv::InflowDevView{2, C, FT}, lat_t::VelocitySet{2, Qt, FT},
        inv_mu0::FT, u_shift::SVector{C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, a_comp::Int,
        vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0},
    ) where {Qt, C, FT, HasMHD, SplitB0}
    kt = @index(Global, Linear)
    k0 = side == 1 ? 0 : (h + N_ax)
    rho_in, u_in, _, B_in, _ = _inflow_at(dv, kt, 1, vc)
    u_tilde = u_in - u_shift
    rho_ua = rho_in * @inbounds(u_tilde[a_comp])
    @inbounds for g in 1:h
        Ig = _make_ci_2d(axis, k0 + g, kt)
        B0_vec = (HasMHD && SplitB0) ? _tv_read_b0(B0_arr, Ig, vc, FT) : zero(SVector{C, FT})
        flux_a = compute_transverse_flux(
            rho_in, u_tilde[a_comp], u_tilde, B_in[a_comp], B_in,
            B0_vec[a_comp], B0_vec, inv_mu0, Val(2), vmhd, vsplit,
        )
        phi_eq = SVector{Qt, FT}(ntuple(k -> equilibrium_transverse(lat_t, k, rho_ua, flux_a), Val(Qt)))
        _write_pop_vec_cell!(phi_src, Ig, phi_eq)
    end
end

function _apply_face_phi_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{1, C, FT}},
        phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0::FT,
        grid::UniformGrid{1, FT}, lat_t::VelocitySet{1, Qt, FT}, axis::Int, side::Int,
        a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}, backend, use_ka::Bool;
        u_shift::SVector{C, FT} = zero(SVector{C, FT}),
    ) where {Qt, FT, C, HasMHD, SplitB0}
    h = grid.halo
    k0 = side == 1 ? 0 : (h + grid.N[1])
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && phi_src isa Array
        rho_in, u_in, _, B_in, _ = _inflow_at(dv, 1, 1, vc)
        u_tilde = u_in - u_shift
        rho_ua = rho_in * @inbounds(u_tilde[a_comp])
        for g in 1:h
            Ig = CartesianIndex(k0 + g)
            B0_vec = (HasMHD && SplitB0) ? _tv_read_b0(B0_arr, Ig, vc, FT) : zero(SVector{C, FT})
            flux_a = compute_transverse_flux(
                rho_in, @inbounds(u_tilde[a_comp]), u_tilde, @inbounds(B_in[a_comp]), B_in,
                @inbounds(B0_vec[a_comp]), B0_vec, inv_mu0, Val(1), vmhd, vsplit,
            )
            phi_eq = SVector{Qt, FT}(ntuple(k -> equilibrium_transverse(lat_t, k, rho_ua, flux_a), Val(Qt)))
            _write_pop_vec_cell!(phi_src, Ig, phi_eq)
        end
    else
        k = _tv_phi_1d_kernel!(backend)
        k(phi_src, B0_arr, dv, lat_t, inv_mu0, u_shift, k0, a_comp, vc, vmhd, vsplit; ndrange = (h,))
    end
    return nothing
end

function _apply_face_phi_bc!(
        bc::SupersonicInflowBoundary{C, FT, <:InflowFaceBuffer{2, C, FT}},
        phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0::FT,
        grid::UniformGrid{2, FT}, lat_t::VelocitySet{2, Qt, FT}, axis::Int, side::Int,
        a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}, backend, use_ka::Bool;
        u_shift::SVector{C, FT} = zero(SVector{C, FT}),
    ) where {Qt, FT, C, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k0 = side == 1 ? 0 : (h + N_ax)
    dv = bc.profile.dev_view
    if !use_ka && backend isa CPU && phi_src isa Array
        args = (phi_src, B0_arr, dv, lat_t, inv_mu0, u_shift, h, k0, axis, a_comp)
        @_cpu_batch for kt in 1:Nt_tot
            rho_in, u_in, _, B_in, _ = _inflow_at(args[3], kt, 1, vc)
            u_tilde = u_in - args[6]
            rho_ua = rho_in * @inbounds(u_tilde[args[10]])
            for g in 1:args[7]
                Ig = _make_ci_2d(args[9], args[8] + g, kt)
                B0_vec = (HasMHD && SplitB0) ? _tv_read_b0(args[2], Ig, vc, FT) : zero(SVector{C, FT})
                flux_a = compute_transverse_flux(
                    rho_in, @inbounds(u_tilde[args[10]]), u_tilde, @inbounds(B_in[args[10]]), B_in,
                    @inbounds(B0_vec[args[10]]), B0_vec, args[5], Val(2), vmhd, vsplit,
                )
                phi_eq = SVector{Qt, FT}(ntuple(k -> equilibrium_transverse(args[4], k, rho_ua, flux_a), Val(Qt)))
                _write_pop_vec_cell!(args[1], Ig, phi_eq)
            end
        end
    else
        k = _tv_phi_2d_kernel!(backend)
        k(phi_src, B0_arr, dv, lat_t, inv_mu0, u_shift, h, N_ax, axis, side, a_comp, vc, vmhd, vsplit; ndrange = (Nt_tot,))
    end
    return nothing
end

end # module Boundaries
