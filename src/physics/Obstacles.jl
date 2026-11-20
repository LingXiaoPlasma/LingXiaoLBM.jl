module Obstacles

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
abstract type AbstractObstacle{D, FT <: AbstractFloat} end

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
    center::SVector{D, FT}
    radius::FT
    axis::Int
    height::FT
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
    vel_p = _coerce_obs_prop(velocity, FT)
    b_p = _coerce_obs_prop(B_wall, FT)
    c_vec = SVector{D_int, FT}(ntuple(d -> FT(center[d]), D_int))
    p_val = p_wall === nothing ? zero(FT) : FT(p_wall)
    return CylinderObstacle{D_int, FT, typeof(vel_p), typeof(b_p)}(
        c_vec, FT(radius), ax_int, FT(height), vel_p, FT(omega),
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

@inline function signed_distance(obs::CylinderObstacle{2, FT}, x::SVector{2, FT}) where {FT}
    dx = x[1] - obs.center[1]
    dy = x[2] - obs.center[2]
    d = hypot(dx, dy) - obs.radius
    return obs.invert ? -d : d
end

@inline function signed_distance(obs::CylinderObstacle{3, FT}, x::SVector{3, FT}) where {FT}
    d1, d2 = _cyl_radial_axes(obs.axis)
    @inbounds begin
        r1 = x[d1] - obs.center[d1]
        r2 = x[d2] - obs.center[d2]
        dr = hypot(r1, r2) - obs.radius
        d = if isinf(obs.height)
            dr
        else
            da = abs(x[obs.axis] - obs.center[obs.axis]) - FT(0.5) * obs.height
            hypot(max(dr, zero(FT)), max(da, zero(FT))) + min(max(dr, da), zero(FT))
        end
    end
    return obs.invert ? -d : d
end

@inline function obstacle_normal(obs::CylinderObstacle{2, FT}, x::SVector{2, FT}) where {FT}
    dx = x[1] - obs.center[1]
    dy = x[2] - obs.center[2]
    r = hypot(dx, dy)
    n = r > zero(FT) ? SVector{2, FT}(dx / r, dy / r) : SVector{2, FT}(one(FT), zero(FT))
    return obs.invert ? -n : n
end

@inline function obstacle_normal(obs::CylinderObstacle{3, FT}, x::SVector{3, FT}) where {FT}
    ax = obs.axis
    d1, d2 = _cyl_radial_axes(ax)
    @inbounds begin
        r1 = x[d1] - obs.center[d1]
        r2 = x[d2] - obs.center[d2]
        r = hypot(r1, r2)
        n1 = r > zero(FT) ? (r1 / r) : one(FT)
        n2 = r > zero(FT) ? (r2 / r) : zero(FT)
        ra = x[ax] - obs.center[ax]
        dr = r - obs.radius
        sa = ra >= zero(FT) ? one(FT) : -one(FT)
        n = if isinf(obs.height)
            SVector{3, FT}(ntuple(d -> d == d1 ? n1 : (d == d2 ? n2 : zero(FT)), Val(3)))
        else
            da = abs(ra) - FT(0.5) * obs.height
            if dr > zero(FT) && da > zero(FT)
                len = hypot(dr, da)
                c_rad = dr / len
                c_ax = (da / len) * sa
                SVector{3, FT}(
                    ntuple(d -> d == d1 ? c_rad * n1 : (d == d2 ? c_rad * n2 : c_ax), Val(3)),
                )
            elseif da > dr
                SVector{3, FT}(ntuple(d -> d == ax ? sa : zero(FT), Val(3)))
            else
                SVector{3, FT}(ntuple(d -> d == d1 ? n1 : (d == d2 ? n2 : zero(FT)), Val(3)))
            end
        end
    end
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
    center::SVector{3, FT}
    radius::FT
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
    return SphereObstacle{FT, typeof(vel_p), typeof(b_p)}(
        SVector{3, FT}(FT(center[1]), FT(center[2]), FT(center[3])),
        FT(radius),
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

@inline function signed_distance(obs::SphereObstacle{FT}, x::SVector{3, FT}) where {FT}
    r = x - obs.center
    d = sqrt(r[1] * r[1] + r[2] * r[2] + r[3] * r[3]) - obs.radius
    return obs.invert ? -d : d
end

@inline function obstacle_normal(obs::SphereObstacle{FT}, x::SVector{3, FT}) where {FT}
    r = x - obs.center
    len = sqrt(r[1] * r[1] + r[2] * r[2] + r[3] * r[3])
    n = len > zero(FT) ? (r / len) : SVector{3, FT}(one(FT), zero(FT), zero(FT))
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
    center::SVector{D, FT}
    half_widths::SVector{D, FT}
    velocity::VT
    thermal_bc::Symbol
    T_wall::FT
    magnetic_bc::Symbol
    B_wall::BT
    invert::Bool
end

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
    return BoxObstacle{D_int, FT, typeof(vel_p), typeof(b_p)}(
        SVector{D_int, FT}(ntuple(d -> FT(center[d]), D_int)),
        SVector{D_int, FT}(ntuple(d -> FT(half_widths[d]), D_int)),
        vel_p,
        thermal_bc,
        FT(T_wall),
        magnetic_bc,
        b_p,
        invert,
    )
end

@inline function signed_distance(obs::BoxObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    q = SVector{D, FT}(ntuple(d -> @inbounds(abs(x[d] - obs.center[d]) - obs.half_widths[d]), Val(D)))
    out_sq = zero(FT)
    max_q = -FT(Inf)
    @inbounds for d in 1:D
        qd = q[d]
        if qd > zero(FT)
            out_sq += qd * qd
        end
        if qd > max_q
            max_q = qd
        end
    end
    d_raw = sqrt(out_sq) + min(max_q, zero(FT))
    return obs.invert ? -d_raw : d_raw
end

@inline function obstacle_normal(obs::BoxObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    p = x - obs.center
    q = SVector{D, FT}(ntuple(d -> @inbounds(abs(p[d]) - obs.half_widths[d]), Val(D)))
    out_sq = zero(FT)
    max_q = -FT(Inf)
    max_d = 1
    @inbounds for d in 1:D
        qd = q[d]
        if qd > zero(FT)
            out_sq += qd * qd
        end
        if qd > max_q
            max_q = qd
            max_d = d
        end
    end
    n = if out_sq > zero(FT)
        inv_l = one(FT) / sqrt(out_sq)
        SVector{D, FT}(
            ntuple(
                d -> @inbounds(q[d] > zero(FT) ? copysign(q[d] * inv_l, p[d]) : zero(FT)),
                Val(D),
            ),
        )
    else
        @inbounds s = p[max_d] >= zero(FT) ? one(FT) : -one(FT)
        SVector{D, FT}(ntuple(d -> d == max_d ? s : zero(FT), Val(D)))
    end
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
    center::SVector{D, FT}
    radii::SVector{D, FT}
    velocity::VT
    thermal_bc::Symbol
    T_wall::FT
    magnetic_bc::Symbol
    B_wall::BT
    invert::Bool
end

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
    return EllipsoidObstacle{D_int, FT, typeof(vel_p), typeof(b_p)}(
        SVector{D_int, FT}(ntuple(d -> FT(center[d]), D_int)),
        SVector{D_int, FT}(ntuple(d -> FT(radii[d]), D_int)),
        vel_p,
        thermal_bc,
        FT(T_wall),
        magnetic_bc,
        b_p,
        invert,
    )
end

@inline function signed_distance(obs::EllipsoidObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    k0_sq = zero(FT)
    k1_sq = zero(FT)
    min_r = FT(Inf)
    @inbounds for d in 1:D
        pd = x[d] - obs.center[d]
        rd = obs.radii[d]
        min_r = min(min_r, rd)
        s0 = pd / rd
        s1 = s0 / rd
        k0_sq += s0 * s0
        k1_sq += s1 * s1
    end
    d_raw = if k1_sq == zero(FT)
        -min_r
    else
        k0 = sqrt(k0_sq)
        k1 = sqrt(k1_sq)
        k0 * (k0 - one(FT)) / k1
    end
    return obs.invert ? -d_raw : d_raw
end

@inline function obstacle_normal(obs::EllipsoidObstacle{D, FT}, x::SVector{D, FT}) where {D, FT}
    g = SVector{D, FT}(ntuple(d -> @inbounds((x[d] - obs.center[d]) / (obs.radii[d]^2)), Val(D)))
    len_sq = zero(FT)
    @inbounds for d in 1:D
        len_sq += g[d] * g[d]
    end
    n = len_sq > zero(FT) ? (g / sqrt(len_sq)) :
        SVector{D, FT}(ntuple(d -> d == 1 ? one(FT) : zero(FT), Val(D)))
    return obs.invert ? -n : n
end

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
