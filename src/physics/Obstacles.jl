module Obstacles

using LingXiaoBase: LingXiaoBase, BoxShape, CylinderShape, EllipsoidShape, SphereShape,
    surface_normal
import LingXiaoBase: signed_distance
using StaticArrays: SVector

export AbstractObstacle,
    CylinderObstacle,
    SphereObstacle,
    BoxObstacle,
    EllipsoidObstacle,
    MaskObstacle,
    CustomSDFObstacle,
    UnionObstacle,
    CompositeObstacle,
    signed_distance,
    is_solid,
    obstacle_normal,
    obstacle_velocity,
    obstacle_temperature,
    obstacle_magnetic_bc,
    obstacle_hydro_bc

"""
    AbstractObstacle{D, FT<:AbstractFloat}

Abstract supertype for immersed solid geometries in `D` dimensions (`CylinderObstacle`,
`SphereObstacle`, `BoxObstacle`, `EllipsoidObstacle`, `MaskObstacle`,
`CustomSDFObstacle`, `UnionObstacle`).
"""
abstract type AbstractObstacle{D, FT <: AbstractFloat} <: LingXiaoBase.AbstractObstacle end

@inline function _obs_to_svec3(::Nothing, ::Type{FT}) where {FT <: AbstractFloat}
    return zero(SVector{3, FT})
end
@inline function _obs_to_svec3(v::Real, ::Type{FT}) where {FT <: AbstractFloat}
    return SVector{3, FT}(FT(v), zero(FT), zero(FT))
end
@inline function _obs_to_svec3(v::Union{NTuple{N, Real}, SVector{N, <:Real}}, ::Type{FT}) where {N, FT <: AbstractFloat}
    return SVector{3, FT}(ntuple(a -> a <= N ? FT(@inbounds(v[a])) : zero(FT), Val(3)))
end
@inline function _obs_to_svec3(v::AbstractVector{<:Real}, ::Type{FT}) where {FT <: AbstractFloat}
    n = length(v)
    return SVector{3, FT}(ntuple(a -> a <= n ? FT(@inbounds(v[a])) : zero(FT), Val(3)))
end

@inline function _coerce_obs_prop(val, ::Type{FT}) where {FT <: AbstractFloat}
    if val === nothing || val isa Real || val isa NTuple || val isa SVector || val isa AbstractVector
        return _obs_to_svec3(val, FT)
    else
        return val
    end
end

function _validate_surface_bcs(thermal_bc::Symbol, magnetic_bc::Symbol)
    thermal_bc in (:adiabatic, :isothermal) ||
        throw(ArgumentError("thermal_bc must be :adiabatic or :isothermal, got $thermal_bc"))
    magnetic_bc in (:insulating, :prescribed_B, :conducting, :neumann) ||
        throw(ArgumentError("magnetic_bc must be :insulating, :prescribed_B, :conducting, or :neumann, got $magnetic_bc"))
    return nothing
end

function _validate_hydro_bc(hydro_bc::Symbol, rho_wall::Real, p_wall::Union{Nothing, Real})
    hydro_bc in (:no_slip, :magnetosphere_inner, :reservoir) ||
        throw(ArgumentError("hydro_bc must be :no_slip, :magnetosphere_inner, or :reservoir, got $hydro_bc"))
    rho_wall > 0 || throw(ArgumentError("rho_wall must be positive, got $rho_wall"))
    (p_wall === nothing || p_wall > 0) || throw(ArgumentError("p_wall must be positive when provided, got $p_wall"))
    return hydro_bc === :reservoir ? :magnetosphere_inner : hydro_bc
end

@inline _pad_svec(v::SVector{N, FT}, ::Val{C}) where {N, C, FT} =
    SVector{C, FT}(ntuple(a -> a <= N ? @inbounds(v[a]) : zero(FT), Val(C)))

@inline function _coerce_eval_svec(val, x::SVector{D, FT}, ::Val{C}) where {D, C, FT <: AbstractFloat}
    if val isa SVector
        return _pad_svec(val, Val(C))
    else
        raw = val(x)
        if raw isa Real
            return SVector{C, FT}(ntuple(a -> a == 1 ? FT(raw) : zero(FT), Val(C)))
        else
            n = length(raw)
            return SVector{C, FT}(ntuple(a -> a <= n ? FT(@inbounds(raw[a])) : zero(FT), Val(C)))
        end
    end
end

@inline _to_svec_coord(::AbstractObstacle{D, FT}, x::SVector{D, FT}) where {D, FT} = x
@inline _to_svec_coord(::AbstractObstacle{D, FT}, x::Union{NTuple{D, Real}, AbstractVector{<:Real}}) where {D, FT} =
    SVector{D, FT}(ntuple(d -> FT(@inbounds(x[d])), Val(D)))

"""
    signed_distance(obs::AbstractObstacle{D, FT}, x) -> FT

Evaluate the signed distance function `ϕ(x)` of obstacle `obs` (`ϕ <= 0` inside or on the
solid surface, `ϕ > 0` in the fluid domain).
"""
@inline signed_distance(obs::AbstractObstacle{D, FT}, x::Union{NTuple{D, Real}, AbstractVector{<:Real}}) where {D, FT} =
    signed_distance(obs, _to_svec_coord(obs, x))

"""
    obstacle_normal(obs::AbstractObstacle{D, FT}, x) -> SVector{D, FT}

Return the outward unit surface normal vector of obstacle `obs` at coordinate `x`.
"""
@inline obstacle_normal(obs::AbstractObstacle{D, FT}, x::Union{NTuple{D, Real}, AbstractVector{<:Real}}) where {D, FT} =
    obstacle_normal(obs, _to_svec_coord(obs, x))

"""
    obstacle_velocity(obs::AbstractObstacle{D, FT}, x, ::Val{C}) -> SVector{C, FT}

Evaluate the prescribed surface velocity `u_wall(x)` (including rigid rotation `ω × r` when
applicable) at boundary point `x`.
"""
@inline obstacle_velocity(
    obs::AbstractObstacle{D, FT}, x::Union{NTuple{D, Real}, AbstractVector{<:Real}}, vc::Val{C}
) where {D, C, FT} = obstacle_velocity(obs, _to_svec_coord(obs, x), vc)

"""
    obstacle_temperature(obs::AbstractObstacle{D, FT}, x) -> Tuple{Symbol, FT}

Return `(thermal_bc, T_wall)` (`:adiabatic` or `:isothermal`) for obstacle `obs` at point `x`.
"""
@inline obstacle_temperature(obs::AbstractObstacle{D, FT}, x::Union{NTuple{D, Real}, AbstractVector{<:Real}}) where {D, FT} =
    obstacle_temperature(obs, _to_svec_coord(obs, x))

"""
    obstacle_magnetic_bc(obs::AbstractObstacle{D, FT}, x, ::Val{C}) -> Tuple{Symbol, SVector{C, FT}}

Return `(magnetic_bc, B_wall)` (`:insulating`, `:prescribed_B`, `:conducting`, or `:neumann`)
for obstacle `obs` at point `x`.
"""
@inline obstacle_magnetic_bc(
    obs::AbstractObstacle{D, FT}, x::Union{NTuple{D, Real}, AbstractVector{<:Real}}, vc::Val{C}
) where {D, C, FT} = obstacle_magnetic_bc(obs, _to_svec_coord(obs, x), vc)

"""
    obstacle_hydro_bc(obs::AbstractObstacle{D, FT}, x) -> Tuple{Symbol, FT, FT}

Return `(hydro_bc, rho_wall, p_wall)` (`:no_slip` or `:magnetosphere_inner`) for obstacle
`obs` at point `x`. A `p_wall == 0` sentinel indicates `rho_wall * R_gas * T_wall` fallback.
"""
@inline obstacle_hydro_bc(
    obs::AbstractObstacle{D, FT}, x::Union{NTuple{D, Real}, AbstractVector{<:Real}}
) where {D, FT} = obstacle_hydro_bc(obs, _to_svec_coord(obs, x))

@inline function obstacle_hydro_bc(
        ::AbstractObstacle{D, FT}, ::SVector{D, FT}
    ) where {D, FT}
    return (:no_slip, one(FT), zero(FT))
end

"""
    is_solid(obs::AbstractObstacle{D, FT}, x) -> Bool

Return `true` when point `x` lies inside or on the boundary of the solid obstacle (`signed_distance(obs, x) <= 0`).
"""
@inline is_solid(obs::AbstractObstacle{D, FT}, x::SVector{D, FT}) where {D, FT} =
    signed_distance(obs, x) <= zero(FT)
@inline is_solid(obs::AbstractObstacle{D, FT}, x::Union{NTuple{D, Real}, AbstractVector{<:Real}}) where {D, FT} =
    signed_distance(obs, _to_svec_coord(obs, x)) <= zero(FT)

@inline function obstacle_temperature(
        obs::AbstractObstacle{D, FT}, ::SVector{D, FT}
    ) where {D, FT}
    return obs.thermal_bc === :isothermal ? (:isothermal, obs.T_wall) : (:adiabatic, zero(FT))
end

@inline function obstacle_magnetic_bc(
        obs::AbstractObstacle{D, FT}, x::SVector{D, FT}, vc::Val{C}
    ) where {D, C, FT}
    return (obs.magnetic_bc, _coerce_eval_svec(obs.B_wall, x, vc))
end

@inline function obstacle_velocity(
        obs::AbstractObstacle{D, FT}, x::SVector{D, FT}, vc::Val{C}
    ) where {D, C, FT}
    return _coerce_eval_svec(obs.velocity, x, vc)
end

# ------------------------------------------------------------------------------
# CylinderObstacle (2D circular disk or 3D infinite/finite cylinder)
# ------------------------------------------------------------------------------
"""
    CylinderObstacle(center, radius; axis=:z, height=Inf, velocity=0.0, omega=0.0,
                     hydro_bc=:no_slip, rho_wall=1.0, p_wall=nothing,
                     thermal_bc=:adiabatic, T_wall=1.0,
                     magnetic_bc=:insulating, B_wall=0.0, invert=false, FT=Float64)

2D circular disk (`D=2`) or 3D cylinder (`D=3` aligned along `:x`, `:y`, or `:z`).
Setting `invert=true` turns the exterior into solid and the interior into fluid (e.g., outer
annular wall). Rigid angular rotation `omega` adds `ω × (x - center)` to the surface velocity.
Setting `hydro_bc=:magnetosphere_inner` (alias `:reservoir`) enforces an absorbing plasmaspheric
equilibrium reservoir `(rho_wall, u_wall, p_wall)` instead of solid bounce-back.
"""
struct CylinderObstacle{D, FT <: AbstractFloat, VT, BT} <: AbstractObstacle{D, FT}
    shape::CylinderShape{FT}
    axis::Int
    velocity::VT
    omega::FT
    hydro_bc::Symbol
    rho_wall::FT
    p_wall::FT
    thermal_bc::Symbol
    T_wall::FT
    magnetic_bc::Symbol
    B_wall::BT
    invert::Bool
end

@inline function Base.getproperty(obs::CylinderObstacle{D, FT}, s::Symbol) where {D, FT}
    if s === :center
        c = getfield(obs, :shape).center
        return D == 2 ? SVector{2, FT}(c[1], c[2]) : c
    elseif s === :radius
        return getfield(obs, :shape).radius
    elseif s === :height
        return FT(2) * getfield(obs, :shape).half_height
    end
    return getfield(obs, s)
end

Base.propertynames(::CylinderObstacle) = (
    :center, :radius, :axis, :height, :shape, :velocity, :omega, :hydro_bc,
    :rho_wall, :p_wall, :thermal_bc, :T_wall, :magnetic_bc, :B_wall, :invert,
)

function CylinderObstacle(
        center::Union{Tuple{Vararg{Real}}, AbstractVector{<:Real}},
        radius::Real;
        axis::Symbol = :z,
        height::Real = Inf,
        velocity = nothing,
        omega::Real = 0.0,
        hydro_bc::Symbol = :no_slip,
        rho_wall::Real = 1.0,
        p_wall::Union{Nothing, Real} = nothing,
        thermal_bc::Symbol = :adiabatic,
        T_wall::Real = 1.0,
        magnetic_bc::Symbol = :insulating,
        B_wall = nothing,
        invert::Bool = false,
        FT::Type{<:AbstractFloat} = Float64,
    )
    _validate_surface_bcs(thermal_bc, magnetic_bc)
    hbc = _validate_hydro_bc(hydro_bc, rho_wall, p_wall)
    radius > 0 || throw(ArgumentError("Cylinder radius must be positive, got $radius"))
    height > 0 || throw(ArgumentError("Cylinder height must be positive, got $height"))
    D_int = length(center)
    (D_int == 2 || D_int == 3) || throw(ArgumentError("CylinderObstacle requires D=2 or D=3, got D=$D_int"))
    ax_int = if D_int == 2
        3
    elseif axis === :x
        1
    elseif axis === :y
        2
    elseif axis === :z
        3
    else
        throw(ArgumentError("axis must be :x, :y, or :z, got $axis"))
    end
    ax_sym = ax_int == 1 ? :x : (ax_int == 2 ? :y : :z)
    vel_p = _coerce_obs_prop(velocity, FT)
    b_p = _coerce_obs_prop(B_wall, FT)
    c3 = SVector{3, FT}(ntuple(d -> d <= D_int ? FT(center[d]) : zero(FT), Val(3)))
    half_h = D_int == 2 ? FT(Inf) : FT(0.5) * FT(height)
    shape = CylinderShape(c3, FT(radius), half_h; axis = ax_sym)
    p_val = p_wall === nothing ? zero(FT) : FT(p_wall)
    return CylinderObstacle{D_int, FT, typeof(vel_p), typeof(b_p)}(
        shape, ax_int, vel_p, FT(omega),
        hbc, FT(rho_wall), p_val,
        thermal_bc, FT(T_wall), magnetic_bc, b_p, invert,
    )
end

@inline function obstacle_hydro_bc(
        obs::CylinderObstacle{D, FT}, ::SVector{D, FT}
    ) where {D, FT}
    return (obs.hydro_bc, obs.rho_wall, obs.p_wall)
end

@inline function _cyl_radial_axes(ax::Int)
    return ax == 1 ? (2, 3) : (ax == 2 ? (3, 1) : (1, 2))
end

@inline function LingXiaoBase.signed_distance(obs::CylinderObstacle{2, FT}, x::SVector{2, FT}) where {FT}
    d = signed_distance(getfield(obs, :shape), x[1], x[2], zero(FT))
    return obs.invert ? -d : d
end

@inline function LingXiaoBase.signed_distance(obs::CylinderObstacle{3, FT}, x::SVector{3, FT}) where {FT}
    d = signed_distance(getfield(obs, :shape), x[1], x[2], x[3])
    return obs.invert ? -d : d
end

@inline function obstacle_normal(obs::CylinderObstacle{2, FT}, x::SVector{2, FT}) where {FT}
    n3 = surface_normal(getfield(obs, :shape), x[1], x[2], zero(FT))
    n = SVector{2, FT}(n3[1], n3[2])
    return obs.invert ? -n : n
end

@inline function obstacle_normal(obs::CylinderObstacle{3, FT}, x::SVector{3, FT}) where {FT}
    n = surface_normal(getfield(obs, :shape), x[1], x[2], x[3])
    return obs.invert ? -n : n
end

@inline function obstacle_velocity(
        obs::CylinderObstacle{D, FT}, x::SVector{D, FT}, vc::Val{C}
    ) where {D, C, FT}
    u_base = _coerce_eval_svec(obs.velocity, x, vc)
    if obs.omega == zero(FT)
        return u_base
    end
    d1, d2 = _cyl_radial_axes(obs.axis)
    @inbounds begin
        r1 = x[d1] - obs.center[d1]
        r2 = x[d2] - obs.center[d2]
        # Right-handed rotation: ω e_ax × (r1 e_d1 + r2 e_d2) = -ω r2 e_d1 + ω r1 e_d2
        w = obs.omega
        return u_base + SVector{C, FT}(
            ntuple(a -> a == d1 ? (-w * r2) : (a == d2 ? (w * r1) : zero(FT)), vc),
        )
    end
end

# ------------------------------------------------------------------------------
# SphereObstacle (3D sphere)
# ------------------------------------------------------------------------------
"""
    SphereObstacle(center, radius; velocity=0.0, omega=0.0,
                   hydro_bc=:no_slip, rho_wall=1.0, p_wall=nothing,
                   thermal_bc=:adiabatic, T_wall=1.0,
                   magnetic_bc=:insulating, B_wall=0.0, invert=false, FT=Float64)

3D spherical obstacle with optional translational velocity, rigid angular rotation `omega`,
and optional `:magnetosphere_inner` (alias `:reservoir`) absorbing inner-shell boundary mode.
"""
struct SphereObstacle{FT <: AbstractFloat, VT, BT} <: AbstractObstacle{3, FT}
    shape::SphereShape{FT}
    velocity::VT
    omega::SVector{3, FT}
    hydro_bc::Symbol
    rho_wall::FT
    p_wall::FT
    thermal_bc::Symbol
    T_wall::FT
    magnetic_bc::Symbol
    B_wall::BT
    invert::Bool
end

@inline function Base.getproperty(obs::SphereObstacle, s::Symbol)
    s === :center && return getfield(obs, :shape).center
    s === :radius && return getfield(obs, :shape).radius
    return getfield(obs, s)
end

Base.propertynames(::SphereObstacle) = (
    :center, :radius, :shape, :velocity, :omega, :hydro_bc,
    :rho_wall, :p_wall, :thermal_bc, :T_wall, :magnetic_bc, :B_wall, :invert,
)

function SphereObstacle(
        center::Union{NTuple{3, Real}, SVector{3, <:Real}, AbstractVector{<:Real}},
        radius::Real;
        velocity = nothing,
        omega = nothing,
        hydro_bc::Symbol = :no_slip,
        rho_wall::Real = 1.0,
        p_wall::Union{Nothing, Real} = nothing,
        thermal_bc::Symbol = :adiabatic,
        T_wall::Real = 1.0,
        magnetic_bc::Symbol = :insulating,
        B_wall = nothing,
        invert::Bool = false,
        FT::Type{<:AbstractFloat} = Float64,
    )
    length(center) == 3 || throw(ArgumentError("SphereObstacle requires a 3D center"))
    radius > 0 || throw(ArgumentError("Sphere radius must be positive, got $radius"))
    _validate_surface_bcs(thermal_bc, magnetic_bc)
    hbc = _validate_hydro_bc(hydro_bc, rho_wall, p_wall)
    omega_vec = if omega === nothing
        zero(SVector{3, FT})
    elseif omega isa Real
        SVector{3, FT}(zero(FT), zero(FT), FT(omega))
    else
        length(omega) == 3 || throw(ArgumentError("Sphere omega must have 3 components"))
        SVector{3, FT}(FT(omega[1]), FT(omega[2]), FT(omega[3]))
    end
    vel_p = _coerce_obs_prop(velocity, FT)
    b_p = _coerce_obs_prop(B_wall, FT)
    p_val = p_wall === nothing ? zero(FT) : FT(p_wall)
    shape = SphereShape{FT}(SVector{3, FT}(FT(center[1]), FT(center[2]), FT(center[3])), FT(radius))
    return SphereObstacle{FT, typeof(vel_p), typeof(b_p)}(
        shape,
        vel_p,
        omega_vec,
        hbc,
        FT(rho_wall),
        p_val,
        thermal_bc,
        FT(T_wall),
        magnetic_bc,
        b_p,
        invert,
    )
end

@inline function obstacle_hydro_bc(
        obs::SphereObstacle{FT}, ::SVector{3, FT}
    ) where {FT}
    return (obs.hydro_bc, obs.rho_wall, obs.p_wall)
end

@inline function LingXiaoBase.signed_distance(obs::SphereObstacle{FT}, x::SVector{3, FT}) where {FT}
    d = signed_distance(getfield(obs, :shape), x[1], x[2], x[3])
    return obs.invert ? -d : d
end

@inline function obstacle_normal(obs::SphereObstacle{FT}, x::SVector{3, FT}) where {FT}
    n = surface_normal(getfield(obs, :shape), x[1], x[2], x[3])
    return obs.invert ? -n : n
end

@inline function obstacle_velocity(
        obs::SphereObstacle{FT}, x::SVector{3, FT}, vc::Val{C}
    ) where {C, FT}
    u_base = _coerce_eval_svec(obs.velocity, x, vc)
    w = obs.omega
    if w == zero(SVector{3, FT})
        return u_base
    end
    r = x - obs.center
    rot = SVector{3, FT}(
        w[2] * r[3] - w[3] * r[2],
        w[3] * r[1] - w[1] * r[3],
        w[1] * r[2] - w[2] * r[1],
    )
    return u_base + _pad_svec(rot, vc)
end

# ------------------------------------------------------------------------------
# BoxObstacle (axis-aligned 1D interval, 2D rectangle, 3D cuboid)
# ------------------------------------------------------------------------------
"""
    BoxObstacle(center, half_widths; velocity=0.0, thermal_bc=:adiabatic, T_wall=1.0,
                magnetic_bc=:insulating, B_wall=0.0, invert=false, FT=Float64)

Axis-aligned box obstacle in `D ∈ {1, 2, 3}` with exact Euclidean signed distance.
"""
struct BoxObstacle{D, FT <: AbstractFloat, VT, BT} <: AbstractObstacle{D, FT}
    shape::BoxShape{FT}
    velocity::VT
    thermal_bc::Symbol
    T_wall::FT
    magnetic_bc::Symbol
    B_wall::BT
    invert::Bool
end

@inline function Base.getproperty(obs::BoxObstacle{D, FT}, s::Symbol) where {D, FT}
    if s === :center
        c = getfield(obs, :shape).center
        return SVector{D, FT}(ntuple(d -> c[d], Val(D)))
    elseif s === :half_widths
        h = getfield(obs, :shape).half_extents
        return SVector{D, FT}(ntuple(d -> h[d], Val(D)))
    end
    return getfield(obs, s)
end

Base.propertynames(::BoxObstacle) = (
    :center, :half_widths, :shape, :velocity, :thermal_bc, :T_wall,
    :magnetic_bc, :B_wall, :invert,
)

function BoxObstacle(
        center::Union{Tuple{Vararg{Real}}, AbstractVector{<:Real}},
        half_widths::Union{Tuple{Vararg{Real}}, AbstractVector{<:Real}};
        velocity = nothing,
        thermal_bc::Symbol = :adiabatic,
        T_wall::Real = 1.0,
        magnetic_bc::Symbol = :insulating,
        B_wall = nothing,
        invert::Bool = false,
        FT::Type{<:AbstractFloat} = Float64,
    )
    _validate_surface_bcs(thermal_bc, magnetic_bc)
    D_int = length(center)
    1 <= D_int <= 3 || throw(ArgumentError("BoxObstacle requires 1 <= D <= 3, got $D_int"))
    length(half_widths) == D_int || throw(ArgumentError("half_widths dimension mismatch"))
    all(>(0), half_widths) || throw(ArgumentError("half_widths must be strictly positive"))
    vel_p = _coerce_obs_prop(velocity, FT)
    b_p = _coerce_obs_prop(B_wall, FT)
    c3 = SVector{3, FT}(ntuple(d -> d <= D_int ? FT(center[d]) : zero(FT), Val(3)))
    h3 = SVector{3, FT}(ntuple(d -> d <= D_int ? FT(half_widths[d]) : one(FT), Val(3)))
    shape = BoxShape{FT}(c3, h3)
    return BoxObstacle{D_int, FT, typeof(vel_p), typeof(b_p)}(
        shape,
        vel_p,
        thermal_bc,
        FT(T_wall),
        magnetic_bc,
        b_p,
        invert,
    )
end

@inline function LingXiaoBase.signed_distance(obs::BoxObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    x2 = D >= 2 ? x[2] : zero(FT)
    x3 = D >= 3 ? x[3] : zero(FT)
    d = signed_distance(getfield(obs, :shape), x[1], x2, x3, D)
    return obs.invert ? -d : d
end

@inline function obstacle_normal(obs::BoxObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    x2 = D >= 2 ? x[2] : zero(FT)
    x3 = D >= 3 ? x[3] : zero(FT)
    n3 = surface_normal(getfield(obs, :shape), x[1], x2, x3, D)
    n = SVector{D, FT}(ntuple(d -> n3[d], Val(D)))
    return obs.invert ? -n : n
end

# ------------------------------------------------------------------------------
# EllipsoidObstacle (2D ellipse / 3D ellipsoid)
# ------------------------------------------------------------------------------
"""
    EllipsoidObstacle(center, radii; velocity=0.0, thermal_bc=:adiabatic, T_wall=1.0,
                      magnetic_bc=:insulating, B_wall=0.0, invert=false, FT=Float64)

Smooth axis-aligned ellipse (`D=2`) or ellipsoid (`D=3`) with exact zero level set.
"""
struct EllipsoidObstacle{D, FT <: AbstractFloat, VT, BT} <: AbstractObstacle{D, FT}
    shape::EllipsoidShape{FT}
    velocity::VT
    thermal_bc::Symbol
    T_wall::FT
    magnetic_bc::Symbol
    B_wall::BT
    invert::Bool
end

@inline function Base.getproperty(obs::EllipsoidObstacle{D, FT}, s::Symbol) where {D, FT}
    if s === :center
        c = getfield(obs, :shape).center
        return SVector{D, FT}(ntuple(d -> c[d], Val(D)))
    elseif s === :radii
        r = getfield(obs, :shape).radii
        return SVector{D, FT}(ntuple(d -> r[d], Val(D)))
    end
    return getfield(obs, s)
end

Base.propertynames(::EllipsoidObstacle) = (
    :center, :radii, :shape, :velocity, :thermal_bc, :T_wall,
    :magnetic_bc, :B_wall, :invert,
)

function EllipsoidObstacle(
        center::Union{Tuple{Vararg{Real}}, AbstractVector{<:Real}},
        radii::Union{Tuple{Vararg{Real}}, AbstractVector{<:Real}};
        velocity = nothing,
        thermal_bc::Symbol = :adiabatic,
        T_wall::Real = 1.0,
        magnetic_bc::Symbol = :insulating,
        B_wall = nothing,
        invert::Bool = false,
        FT::Type{<:AbstractFloat} = Float64,
    )
    _validate_surface_bcs(thermal_bc, magnetic_bc)
    D_int = length(center)
    (D_int == 2 || D_int == 3) || throw(ArgumentError("EllipsoidObstacle requires D=2 or D=3, got $D_int"))
    length(radii) == D_int || throw(ArgumentError("radii dimension mismatch"))
    all(>(0), radii) || throw(ArgumentError("radii must be strictly positive"))
    vel_p = _coerce_obs_prop(velocity, FT)
    b_p = _coerce_obs_prop(B_wall, FT)
    c3 = SVector{3, FT}(ntuple(d -> d <= D_int ? FT(center[d]) : zero(FT), Val(3)))
    r3 = SVector{3, FT}(ntuple(d -> d <= D_int ? FT(radii[d]) : one(FT), Val(3)))
    shape = EllipsoidShape{FT}(c3, r3)
    return EllipsoidObstacle{D_int, FT, typeof(vel_p), typeof(b_p)}(
        shape,
        vel_p,
        thermal_bc,
        FT(T_wall),
        magnetic_bc,
        b_p,
        invert,
    )
end

@inline function LingXiaoBase.signed_distance(obs::EllipsoidObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    x2 = D >= 2 ? x[2] : zero(FT)
    x3 = D >= 3 ? x[3] : zero(FT)
    d = signed_distance(getfield(obs, :shape), x[1], x2, x3, D)
    return obs.invert ? -d : d
end

@inline function obstacle_normal(obs::EllipsoidObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    x2 = D >= 2 ? x[2] : zero(FT)
    x3 = D >= 3 ? x[3] : zero(FT)
    n3 = surface_normal(getfield(obs, :shape), x[1], x2, x3, D)
    n = SVector{D, FT}(ntuple(d -> n3[d], Val(D)))
    return obs.invert ? -n : n
end

@inline LingXiaoBase.geo_shape(obs::Union{CylinderObstacle, SphereObstacle, BoxObstacle, EllipsoidObstacle}) =
    getfield(obs, :shape)

# ------------------------------------------------------------------------------
# MaskObstacle (arbitrary voxelized Boolean mask -> exact halfway q = 0.5 cuts)
# ------------------------------------------------------------------------------
"""
    MaskObstacle(mask, origin, dx; velocity=0.0, thermal_bc=:adiabatic, T_wall=1.0,
                 magnetic_bc=:insulating, B_wall=0.0, invert=false, FT=Float64)

Voxelized solid mask obstacle (`mask[I] == true` marks solid interior cells). Evaluates
piecewise-constant signed distance `±0.5 * dx` so SDF bisection yields exact halfway cuts.
"""
struct MaskObstacle{D, FT <: AbstractFloat, MArr <: AbstractArray{Bool, D}, VT, BT} <: AbstractObstacle{D, FT}
    mask::MArr
    origin::SVector{D, FT}
    dx::FT
    velocity::VT
    thermal_bc::Symbol
    T_wall::FT
    magnetic_bc::Symbol
    B_wall::BT
    invert::Bool
end

function MaskObstacle(
        mask::AbstractArray{Bool, D},
        origin::Union{NTuple{D, Real}, SVector{D, <:Real}},
        dx::Real;
        velocity = nothing,
        thermal_bc::Symbol = :adiabatic,
        T_wall::Real = 1.0,
        magnetic_bc::Symbol = :insulating,
        B_wall = nothing,
        invert::Bool = false,
        FT::Type{<:AbstractFloat} = Float64,
    ) where {D}
    1 <= D <= 3 || throw(ArgumentError("MaskObstacle requires D in 1:3, got $D"))
    dx > 0 || throw(ArgumentError("dx must be positive, got $dx"))
    _validate_surface_bcs(thermal_bc, magnetic_bc)
    vel_p = _coerce_obs_prop(velocity, FT)
    b_p = _coerce_obs_prop(B_wall, FT)
    return MaskObstacle{D, FT, Array{Bool, D}, typeof(vel_p), typeof(b_p)}(
        Array{Bool, D}(mask),
        SVector{D, FT}(ntuple(d -> FT(origin[d]), D)),
        FT(dx),
        vel_p,
        thermal_bc,
        FT(T_wall),
        magnetic_bc,
        b_p,
        invert,
    )
end

@inline function _mask_lookup(obs::MaskObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    sz = size(obs.mask)
    idx = ntuple(Val(D)) do d
        @inbounds floor(Int, (x[d] - obs.origin[d]) / obs.dx) + 1
    end
    @inbounds for d in 1:D
        if idx[d] < 1 || idx[d] > sz[d]
            return false
        end
    end
    @inbounds return obs.mask[idx...]
end

@inline function signed_distance(obs::MaskObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    solid_vox = _mask_lookup(obs, x)
    d_raw = solid_vox ? -FT(0.5) * obs.dx : FT(0.5) * obs.dx
    return obs.invert ? -d_raw : d_raw
end

function obstacle_normal(obs::MaskObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    eps = obs.dx
    g = SVector{D, FT}(
        ntuple(Val(D)) do d
            e = SVector{D, FT}(ntuple(k -> k == d ? eps : zero(FT), Val(D)))
            (signed_distance(obs, x + e) - signed_distance(obs, x - e)) / (FT(2) * eps)
        end,
    )
    len_sq = sum(abs2, g)
    return len_sq > zero(FT) ? (g / sqrt(len_sq)) :
        SVector{D, FT}(ntuple(d -> d == 1 ? one(FT) : zero(FT), Val(D)))
end

# ------------------------------------------------------------------------------
# CustomSDFObstacle (arbitrary user callable ϕ(x))
# ------------------------------------------------------------------------------
"""
    CustomSDFObstacle(sdf; dim=2, velocity=0.0, thermal_bc=:adiabatic, T_wall=1.0,
                      magnetic_bc=:insulating, B_wall=0.0, invert=false,
                      normal_fn=nothing, fd_eps=1e-6, FT=Float64)

General user-defined geometry via signed-distance function `sdf(x::SVector{D, FT}) -> Real`
(`< 0` inside solid, `> 0` in fluid).
"""
struct CustomSDFObstacle{D, FT <: AbstractFloat, F, NF, VT, BT} <: AbstractObstacle{D, FT}
    sdf::F
    normal_fn::NF
    fd_eps::FT
    velocity::VT
    thermal_bc::Symbol
    T_wall::FT
    magnetic_bc::Symbol
    B_wall::BT
    invert::Bool
end

function CustomSDFObstacle(
        sdf;
        dim::Integer = 2,
        velocity = nothing,
        thermal_bc::Symbol = :adiabatic,
        T_wall::Real = 1.0,
        magnetic_bc::Symbol = :insulating,
        B_wall = nothing,
        invert::Bool = false,
        normal_fn = nothing,
        fd_eps::Real = 1.0e-6,
        FT::Type{<:AbstractFloat} = Float64,
    )
    D_int = Int(dim)
    1 <= D_int <= 3 || throw(ArgumentError("CustomSDFObstacle requires 1 <= dim <= 3, got $D_int"))
    fd_eps > 0 || throw(ArgumentError("fd_eps must be positive, got $fd_eps"))
    _validate_surface_bcs(thermal_bc, magnetic_bc)
    vel_p = _coerce_obs_prop(velocity, FT)
    b_p = _coerce_obs_prop(B_wall, FT)
    return CustomSDFObstacle{D_int, FT, typeof(sdf), typeof(normal_fn), typeof(vel_p), typeof(b_p)}(
        sdf, normal_fn, FT(fd_eps), vel_p, thermal_bc, FT(T_wall), magnetic_bc, b_p, invert,
    )
end

@inline function signed_distance(obs::CustomSDFObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    d = FT(obs.sdf(x))
    return obs.invert ? -d : d
end

function obstacle_normal(obs::CustomSDFObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    if obs.normal_fn !== nothing
        raw = obs.normal_fn(x)
        n = SVector{D, FT}(ntuple(d -> FT(raw[d]), Val(D)))
        len = sqrt(sum(abs2, n))
        unit_n = len > zero(FT) ? (n / len) : SVector{D, FT}(ntuple(d -> d == 1 ? one(FT) : zero(FT), Val(D)))
        return obs.invert ? -unit_n : unit_n
    end
    eps = obs.fd_eps
    g = SVector{D, FT}(
        ntuple(Val(D)) do d
            e = SVector{D, FT}(ntuple(k -> k == d ? eps : zero(FT), Val(D)))
            (signed_distance(obs, x + e) - signed_distance(obs, x - e)) / (FT(2) * eps)
        end,
    )
    len_sq = sum(abs2, g)
    return len_sq > zero(FT) ? (g / sqrt(len_sq)) :
        SVector{D, FT}(ntuple(d -> d == 1 ? one(FT) : zero(FT), Val(D)))
end

# ------------------------------------------------------------------------------
# UnionObstacle / CompositeObstacle
# ------------------------------------------------------------------------------
"""
    UnionObstacle(obstacles)

Boolean union of multiple `AbstractObstacle{D, FT}` bodies (`ϕ(x) = min_m ϕ_m(x)`),
preserving per-obstacle surface BCs and normals.
"""
struct UnionObstacle{D, FT <: AbstractFloat, ObsTup <: Tuple} <: AbstractObstacle{D, FT}
    obstacles::ObsTup
end

"""
    CompositeObstacle

Alias for [`UnionObstacle`](@ref).
"""
const CompositeObstacle = UnionObstacle

function UnionObstacle(obstacles::Tuple{Vararg{AbstractObstacle}})
    isempty(obstacles) && throw(ArgumentError("UnionObstacle requires at least one obstacle"))
    obs1 = obstacles[1]
    D = _obs_dim(obs1)
    FT = _obs_ft(obs1)
    for obs in obstacles
        _obs_dim(obs) == D || throw(ArgumentError("All obstacles in UnionObstacle must share dimension D=$D"))
        _obs_ft(obs) == FT || throw(ArgumentError("All obstacles in UnionObstacle must share float type FT=$FT"))
    end
    return UnionObstacle{D, FT, typeof(obstacles)}(obstacles)
end

UnionObstacle(obs1::AbstractObstacle, rest::AbstractObstacle...) = UnionObstacle((obs1, rest...))
UnionObstacle(obstacles::AbstractVector{<:AbstractObstacle}) = UnionObstacle(Tuple(obstacles))

@inline _obs_dim(::AbstractObstacle{D, FT}) where {D, FT} = D
@inline _obs_ft(::AbstractObstacle{D, FT}) where {D, FT} = FT

function _closest_obstacle_idx(u::UnionObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    best_i = 1
    best_d = FT(Inf)
    for i in eachindex(u.obstacles)
        d = signed_distance(u.obstacles[i], x)
        if d < best_d
            best_d = d
            best_i = i
        end
    end
    return best_i
end

@inline function signed_distance(u::UnionObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    best_d = FT(Inf)
    for obs in u.obstacles
        d = signed_distance(obs, x)
        if d < best_d
            best_d = d
        end
    end
    return best_d
end

@inline function obstacle_normal(u::UnionObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    return obstacle_normal(u.obstacles[_closest_obstacle_idx(u, x)], x)
end

@inline function obstacle_velocity(u::UnionObstacle{D, FT}, x::SVector{D, FT}, vc::Val{C}) where {D, C, FT}
    return obstacle_velocity(u.obstacles[_closest_obstacle_idx(u, x)], x, vc)
end

@inline function obstacle_temperature(u::UnionObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    return obstacle_temperature(u.obstacles[_closest_obstacle_idx(u, x)], x)
end

@inline function obstacle_magnetic_bc(u::UnionObstacle{D, FT}, x::SVector{D, FT}, vc::Val{C}) where {D, C, FT}
    return obstacle_magnetic_bc(u.obstacles[_closest_obstacle_idx(u, x)], x, vc)
end

@inline function obstacle_hydro_bc(u::UnionObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    return obstacle_hydro_bc(u.obstacles[_closest_obstacle_idx(u, x)], x)
end

end # module Obstacles
