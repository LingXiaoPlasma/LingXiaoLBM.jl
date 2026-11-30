module FieldSplitting

using MagnetostaticsCore: AbstractMagneticField, NullField
using StaticArrays: SVector
using ..Grids: UniformGrid

"""
    AbstractBackgroundField

Alias for [`MagnetostaticsCore.AbstractMagneticField`](@ref) for static background magnetic
field splitting ``\\mathbf{B}_0``.
"""
const AbstractBackgroundField = AbstractMagneticField

export AbstractBackgroundField,
    NoBackgroundField,
    UniformBackgroundField,
    LineDipole2D,
    DipoleField,
    has_field_splitting,
    evaluate_B0,
    populate_B0!

"""
    NoBackgroundField()

No static background magnetic field splitting (`B₀ = 0`).
"""
struct NoBackgroundField <: AbstractBackgroundField end

"""
    UniformBackgroundField(B0)

Spatially uniform static background magnetic field `B0::SVector{C, FT}` for perturbation
field splitting `B = B₀ + B₁`.
"""
struct UniformBackgroundField{C, FT <: AbstractFloat} <: AbstractBackgroundField
    B0::SVector{C, FT}
end

function UniformBackgroundField(
        B0::NTuple{C, Real}; FT::Type{<:AbstractFloat} = Float64
    ) where {C}
    return UniformBackgroundField{C, FT}(SVector{C, FT}(FT.(B0)))
end

function UniformBackgroundField(
        B0::SVector{C, T}; FT::Type{<:AbstractFloat} = T
    ) where {C, T <: Real}
    return UniformBackgroundField{C, FT}(SVector{C, FT}(B0))
end

function UniformBackgroundField(
        B0::AbstractVector{<:Real}; FT::Type{<:AbstractFloat} = Float64
    )
    C = length(B0)
    return UniformBackgroundField{C, FT}(SVector{C, FT}(FT.(B0)))
end

function UniformBackgroundField(B0::Real; FT::Type{<:AbstractFloat} = Float64)
    return UniformBackgroundField{1, FT}(SVector{1, FT}(FT(B0)))
end

"""
    LineDipole2D(moment, center = (0.0, 0.0); r_min = 1e-6, FT = Float64)

Analytically curl-free and divergence-free 2D line dipole background field:
`B₀(r) = (2 (m ⋅ r) r - r² m) / r⁴`.
"""
struct LineDipole2D{FT <: AbstractFloat} <: AbstractBackgroundField
    moment::SVector{2, FT}
    center::SVector{2, FT}
    r_min_sq::FT
end

function LineDipole2D(
        moment::Union{NTuple{2, Real}, SVector{2, <:Real}, AbstractVector{<:Real}},
        center::Union{NTuple{2, Real}, SVector{2, <:Real}, AbstractVector{<:Real}} = (0.0, 0.0);
        r_min::Real = 1.0e-6,
        FT::Type{<:AbstractFloat} = Float64,
    )
    r_min > 0 || throw(ArgumentError("r_min must be positive, got $r_min"))
    return LineDipole2D{FT}(
        SVector{2, FT}(FT(moment[1]), FT(moment[2])),
        SVector{2, FT}(FT(center[1]), FT(center[2])),
        FT(r_min) * FT(r_min),
    )
end

"""
    DipoleField(moment, center = (0.0, 0.0, 0.0); r_min = 1e-6, FT = Float64)

Analytically curl-free and divergence-free 3D point dipole background field:
`B₀(r) = (3 (m ⋅ r) r - r² m) / r⁵`.
"""
struct DipoleField{FT <: AbstractFloat} <: AbstractBackgroundField
    moment::SVector{3, FT}
    center::SVector{3, FT}
    r_min_sq::FT
end

function DipoleField(
        moment::Union{NTuple{3, Real}, SVector{3, <:Real}, AbstractVector{<:Real}},
        center::Union{NTuple{3, Real}, SVector{3, <:Real}, AbstractVector{<:Real}} = (0.0, 0.0, 0.0);
        r_min::Real = 1.0e-6,
        FT::Type{<:AbstractFloat} = Float64,
    )
    r_min > 0 || throw(ArgumentError("r_min must be positive, got $r_min"))
    return DipoleField{FT}(
        SVector{3, FT}(FT(moment[1]), FT(moment[2]), FT(moment[3])),
        SVector{3, FT}(FT(center[1]), FT(center[2]), FT(center[3])),
        FT(r_min) * FT(r_min),
    )
end

"""
    has_field_splitting(bg::AbstractBackgroundField) -> Bool

Return `true` when magnetic field splitting (`B = B₀ + B₁`) is active (`!(bg isa NoBackgroundField)`).
"""
@inline has_field_splitting(::NoBackgroundField) = false
@inline has_field_splitting(::NullField) = false
@inline has_field_splitting(::AbstractBackgroundField) = true

"""
    evaluate_B0(bg::AbstractBackgroundField, x::SVector{D, FT}, ::Val{C}) -> SVector{C, FT}

Evaluate the static analytic background magnetic field `B₀(x)` at spatial coordinate `x` as
an `SVector{C, FT}`.
"""
@inline function evaluate_B0(
        ::Union{NoBackgroundField, NullField}, ::SVector{D, FT}, ::Val{C}
    ) where {D, C, FT <: AbstractFloat}
    return zero(SVector{C, FT})
end

@inline function evaluate_B0(
        bg::UniformBackgroundField{C0, FT0}, ::SVector{D, FT}, ::Val{C}
    ) where {C0, FT0, D, C, FT <: AbstractFloat}
    C0 <= C || throw(ArgumentError("UniformBackgroundField has $C0 components > C=$C"))
    return SVector{C, FT}(ntuple(a -> a <= C0 ? FT(@inbounds(bg.B0[a])) : zero(FT), Val(C)))
end

@inline function evaluate_B0(
        bg::LineDipole2D{FT0}, x::SVector{D, FT}, ::Val{C}
    ) where {FT0, D, C, FT <: AbstractFloat}
    D >= 2 || throw(ArgumentError("LineDipole2D requires spatial dimension D >= 2, got D=$D"))
    rx = x[1] - FT(bg.center[1])
    ry = x[2] - FT(bg.center[2])
    r2 = max(rx * rx + ry * ry, FT(bg.r_min_sq))
    mx = FT(bg.moment[1])
    my = FT(bg.moment[2])
    m_dot_r = mx * rx + my * ry
    inv_r4 = one(FT) / (r2 * r2)
    bx = (FT(2) * m_dot_r * rx - r2 * mx) * inv_r4
    by = (FT(2) * m_dot_r * ry - r2 * my) * inv_r4
    return SVector{C, FT}(ntuple(a -> a == 1 ? bx : (a == 2 ? by : zero(FT)), Val(C)))
end

@inline function evaluate_B0(
        bg::DipoleField{FT0}, x::SVector{D, FT}, ::Val{C}
    ) where {FT0, D, C, FT <: AbstractFloat}
    D == 3 || throw(ArgumentError("DipoleField requires spatial dimension D == 3, got D=$D"))
    C == 3 || throw(ArgumentError("DipoleField requires n_comp C == 3, got C=$C"))
    rx = x[1] - FT(bg.center[1])
    ry = x[2] - FT(bg.center[2])
    rz = x[3] - FT(bg.center[3])
    r2 = max(rx * rx + ry * ry + rz * rz, FT(bg.r_min_sq))
    inv_r5 = one(FT) / (r2 * r2 * sqrt(r2))
    mx = FT(bg.moment[1])
    my = FT(bg.moment[2])
    mz = FT(bg.moment[3])
    m_dot_r = mx * rx + my * ry + mz * rz
    bx = (FT(3) * m_dot_r * rx - r2 * mx) * inv_r5
    by = (FT(3) * m_dot_r * ry - r2 * my) * inv_r5
    bz = (FT(3) * m_dot_r * rz - r2 * mz) * inv_r5
    return SVector{C, FT}(bx, by, bz)
end

@inline function evaluate_B0(
        bg::AbstractBackgroundField, x::SVector{D, FT}, ::Val{C}
    ) where {D, C, FT <: AbstractFloat}
    x1 = D >= 1 ? x[1] : zero(FT)
    x2 = D >= 2 ? x[2] : zero(FT)
    x3 = D >= 3 ? x[3] : zero(FT)
    b = bg(x1, x2, x3)
    return SVector{C, FT}(ntuple(a -> a <= 3 ? FT(@inbounds(b[a])) : zero(FT), Val(C)))
end

@inline function (::NoBackgroundField)(x::Real, y::Real = 0.0, z::Real = 0.0)
    FT = promote_type(typeof(float(x)), typeof(float(y)), typeof(float(z)))
    return zero(SVector{3, FT})
end

@inline function (bg::UniformBackgroundField)(x::Real, y::Real = 0.0, z::Real = 0.0)
    FT = promote_type(eltype(bg.B0), typeof(float(x)), typeof(float(y)), typeof(float(z)))
    return evaluate_B0(bg, SVector{3, FT}(FT(x), FT(y), FT(z)), Val(3))
end

@inline function (bg::LineDipole2D)(x::Real, y::Real = 0.0, z::Real = 0.0)
    FT = promote_type(eltype(bg.moment), typeof(float(x)), typeof(float(y)), typeof(float(z)))
    return evaluate_B0(bg, SVector{2, FT}(FT(x), FT(y)), Val(3))
end

@inline function (bg::DipoleField)(x::Real, y::Real = 0.0, z::Real = 0.0)
    FT = promote_type(eltype(bg.moment), typeof(float(x)), typeof(float(y)), typeof(float(z)))
    return evaluate_B0(bg, SVector{3, FT}(FT(x), FT(y), FT(z)), Val(3))
end

@inline function _write_b0_cell!(arr, I::CartesianIndex{1}, v::SVector{C}) where {C}
    @inbounds for a in 1:C
        arr[I[1], a] = v[a]
    end
    return nothing
end
@inline function _write_b0_cell!(arr, I::CartesianIndex{2}, v::SVector{C}) where {C}
    @inbounds for a in 1:C
        arr[I[1], I[2], a] = v[a]
    end
    return nothing
end
@inline function _write_b0_cell!(arr, I::CartesianIndex{3}, v::SVector{C}) where {C}
    @inbounds for a in 1:C
        arr[I[1], I[2], I[3], a] = v[a]
    end
    return nothing
end

"""
    populate_B0!(B0_arr, grid::UniformGrid{D, FT}, bg::AbstractBackgroundField, vc::Val{C})

Populate `B0_arr` across the full grid (including ghost halos) with analytical `evaluate_B0`.
"""
function populate_B0!(
        ::AbstractArray, ::UniformGrid, ::Union{NoBackgroundField, NullField}, ::Val; kwargs...
    )
    return nothing
end

function populate_B0!(
        B0_arr::AbstractArray{FT},
        grid::UniformGrid{D, FT},
        bg::AbstractBackgroundField,
        vc::Val{C};
        global_origin::NTuple{D, FT} = grid.origin,
        index_offset::NTuple{D, Int} = ntuple(_ -> 0, Val(D)),
    ) where {D, C, FT}
    is_host = B0_arr isa Array
    b0_host = is_host ? B0_arr : zeros(FT, size(B0_arr)...)
    h = grid.halo
    for I in CartesianIndices(grid.N_tot)
        x = SVector{D, FT}(
            ntuple(
                d -> global_origin[d] + (FT(index_offset[d] + I[d] - h) - FT(0.5)) * grid.dx,
                Val(D),
            ),
        )
        _write_b0_cell!(b0_host, I, evaluate_B0(bg, x, vc))
    end
    if !is_host
        copyto!(B0_arr, b0_host)
    end
    return B0_arr
end

end # module FieldSplitting
