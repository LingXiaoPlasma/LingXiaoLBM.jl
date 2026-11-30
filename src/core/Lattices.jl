module Lattices

using KernelAbstractions: CPU
using StaticArrays: SMatrix, SVector

export AbstractVelocitySet,
    VelocitySet,
    D1Q3,
    D1Q5,
    D2Q9,
    D3Q19,
    D3Q27,
    D1Q3_mag,
    D2Q5,
    D2Q9_mag,
    D3Q7,
    D3Q15,
    spatial_dim,
    n_velocities,
    halo_width,
    hermite2,
    hermite3

"""
    AbstractVelocitySet{D, Q, FT<:AbstractFloat}

Abstract supertype for compile-time parameterized discrete velocity sets in `D` spatial
dimensions with `Q` lattice velocities.
"""
abstract type AbstractVelocitySet{D, Q, FT <: AbstractFloat} end

"""
    VelocitySet{D, Q, FT, Name, DQ, QQ, CT, MT} <: AbstractVelocitySet{D, Q, FT}

Compile-time parameterized discrete lattice velocity set in `D` spatial dimensions with
`Q` discrete speeds, quadrature weights `w`, opposite-direction index map `opp`, speed of
sound squared `cs2`, and weighted-orthogonal MRT transformation matrices `M` and `M_inv`.
"""
struct VelocitySet{D, Q, FT <: AbstractFloat, Name, DQ, QQ, CT <: Integer, MT} <: AbstractVelocitySet{D, Q, FT}
    c::SMatrix{D, Q, CT, DQ}
    w::SVector{Q, FT}
    opp::SVector{Q, Int}
    cs2::FT
    inv_cs2::FT
    inv_cs4::FT
    halo::Int
    M::MT
    M_inv::MT
end

@inline function _compact_velocity_set(
        lat::VelocitySet{D, Q, FT, Name, DQ, QQ}
    ) where {D, Q, FT, Name, DQ, QQ}
    return VelocitySet{D, Q, FT, Name, DQ, QQ, Int8, Nothing}(
        SMatrix{D, Q, Int8, DQ}(lat.c),
        lat.w,
        lat.opp,
        lat.cs2,
        lat.inv_cs2,
        lat.inv_cs4,
        lat.halo,
        nothing,
        nothing,
    )
end
@inline _compact_velocity_set(
    lat::VelocitySet{D, Q, FT, Name, DQ, QQ, Int8, Nothing}
) where {D, Q, FT, Name, DQ, QQ} = lat

@inline _gpu_lat(::CPU, lat::VelocitySet) = lat
@inline _gpu_lat(::Any, lat::VelocitySet) = _compact_velocity_set(lat)

"""
    spatial_dim(lat::AbstractVelocitySet) -> Int

Return the compile-time spatial dimension `D` of lattice velocity set `lat`.
"""
@inline spatial_dim(::AbstractVelocitySet{D}) where {D} = D

"""
    n_velocities(lat::AbstractVelocitySet) -> Int

Return the number of discrete velocities `Q` in lattice velocity set `lat`.
"""
@inline n_velocities(::AbstractVelocitySet{D, Q}) where {D, Q} = Q

"""
    halo_width(lat::VelocitySet) -> Int

Return the ghost halo width required by stencil `lat` (`1` for standard nearest-neighbor
lattices).
"""
@inline halo_width(lat::VelocitySet) = lat.halo

"""
    hermite2(lat::VelocitySet{D, Q, FT}, i::Int, α::Int, β::Int) -> FT

Evaluate the second-order discrete Hermite polynomial `H_{i,αβ}^{(2)} = c_{iα} c_{iβ} - cs^2 δ_{αβ}`.
"""
@inline function hermite2(lat::VelocitySet{D, Q, FT}, i::Int, α::Int, β::Int) where {D, Q, FT}
    @inbounds return FT(lat.c[α, i] * lat.c[β, i]) - (α == β ? lat.cs2 : zero(FT))
end

"""
    hermite3(lat::VelocitySet{D, Q, FT}, i::Int, α::Int, β::Int, γ::Int) -> FT

Evaluate the third-order discrete Hermite polynomial `H_{i,αβγ}^{(3)}` used for HRR and
compressible equilibrium/off-equilibrium reconstructions.
"""
@inline function hermite3(
        lat::VelocitySet{D, Q, FT}, i::Int, α::Int, β::Int, γ::Int
    ) where {D, Q, FT}
    @inbounds begin
        cα = FT(lat.c[α, i])
        cβ = FT(lat.c[β, i])
        cγ = FT(lat.c[γ, i])
    end
    cs2 = lat.cs2
    δ_βγ = β == γ ? cs2 : zero(FT)
    δ_αγ = α == γ ? cs2 : zero(FT)
    δ_αβ = α == β ? cs2 : zero(FT)
    return cα * cβ * cγ - (cα * δ_βγ + cβ * δ_αγ + cγ * δ_αβ)
end

function _opposite_map(c::AbstractMatrix{Int})
    D, Q = size(c)
    opp = Vector{Int}(undef, Q)
    for i in 1:Q
        found = 0
        for j in 1:Q
            if all(d -> c[d, j] == -c[d, i], 1:D)
                found = j
                break
            end
        end
        found > 0 || error("Velocity set missing opposite vector for index $i")
        opp[i] = found
    end
    return opp
end

function _weighted_gram_schmidt(raw_rows::Vector{Vector{BigFloat}}, w::Vector{BigFloat})
    Q = length(w)
    length(raw_rows) == Q || error("Expected $Q basis rows, got $(length(raw_rows))")
    M = zeros(BigFloat, Q, Q)
    norms = zeros(BigFloat, Q)
    for r in 1:Q
        v = copy(raw_rows[r])
        for p in 1:(r - 1)
            dot_vp = zero(BigFloat)
            @inbounds for i in 1:Q
                dot_vp += w[i] * v[i] * M[p, i]
            end
            coeff = dot_vp / norms[p]
            @inbounds for i in 1:Q
                v[i] -= coeff * M[p, i]
            end
        end
        norm_sq = zero(BigFloat)
        @inbounds for i in 1:Q
            norm_sq += w[i] * v[i] * v[i]
        end
        norm_sq > BigFloat(1.0e-20) || error("Basis row $r became linearly dependent (norm_sq=$norm_sq)")
        @inbounds for i in 1:Q
            M[r, i] = v[i]
        end
        norms[r] = norm_sq
    end

    # Closed-form weighted inverse: M_inv[i, r] = w[i] * M[r, i] / norms[r]
    M_inv = zeros(BigFloat, Q, Q)
    @inbounds for r in 1:Q, i in 1:Q
        M_inv[i, r] = w[i] * M[r, i] / norms[r]
    end
    res = maximum(abs, M * M_inv - one(zeros(BigFloat, Q, Q)))
    res < BigFloat(1.0e-30) || error("MRT orthogonal inverse residual too large: $res")
    return M, M_inv
end

function _raw_mrt_rows_1d(c::Matrix{Int}, w::Vector{BigFloat}, cs2::BigFloat)
    Q = size(c, 2)
    cx = BigFloat.(vec(c[1, :]))
    rows = Vector{Vector{BigFloat}}()
    push!(rows, ones(BigFloat, Q))
    push!(rows, cx)
    push!(rows, cx .^ 2 .- cs2)
    if Q == 5
        push!(rows, cx .^ 3)
        push!(rows, cx .^ 4)
    end
    return _weighted_gram_schmidt(rows, w)
end

function _raw_mrt_rows_2d(c::Matrix{Int}, w::Vector{BigFloat}, cs2::BigFloat)
    Q = size(c, 2)
    cx = BigFloat.(vec(c[1, :]))
    cy = BigFloat.(vec(c[2, :]))
    rows = Vector{Vector{BigFloat}}()
    push!(rows, ones(BigFloat, Q))
    push!(rows, cx)
    push!(rows, cy)
    if Q == 5
        push!(rows, cx .^ 2 .- cs2)
        push!(rows, cy .^ 2 .- cs2)
    elseif Q == 9
        push!(rows, (cx .^ 2 .+ cy .^ 2) .- 2 * cs2)   # trace / bulk mode (index 4)
        push!(rows, cx .^ 2 .- cy .^ 2)                # shear mode 1 (index 5)
        push!(rows, cx .* cy)                          # shear mode 2 (index 6)
        push!(rows, cx .* (cy .^ 2 .- cs2))            # ghost 3rd order
        push!(rows, cy .* (cx .^ 2 .- cs2))            # ghost 3rd order
        push!(rows, (cx .^ 2 .- cs2) .* (cy .^ 2 .- cs2)) # ghost 4th order
    else
        error("Unsupported 2D lattice size Q=$Q")
    end
    return _weighted_gram_schmidt(rows, w)
end

function _raw_mrt_rows_3d(c::Matrix{Int}, w::Vector{BigFloat}, cs2::BigFloat)
    Q = size(c, 2)
    cx = BigFloat.(vec(c[1, :]))
    cy = BigFloat.(vec(c[2, :]))
    cz = BigFloat.(vec(c[3, :]))
    rows = Vector{Vector{BigFloat}}()
    push!(rows, ones(BigFloat, Q))
    push!(rows, cx)
    push!(rows, cy)
    push!(rows, cz)
    if Q == 7
        push!(rows, cx .^ 2 .- cs2)
        push!(rows, cy .^ 2 .- cs2)
        push!(rows, cz .^ 2 .- cs2)
    else
        push!(rows, (cx .^ 2 .+ cy .^ 2 .+ cz .^ 2) .- 3 * cs2) # trace / bulk (index 5)
        push!(rows, cx .^ 2 .- cy .^ 2)                           # shear 1 (index 6)
        push!(rows, cx .^ 2 .+ cy .^ 2 .- 2 .* (cz .^ 2))         # shear 2 (index 7)
        push!(rows, cx .* cy)                                     # shear 3 (index 8)
        push!(rows, cy .* cz)                                     # shear 4 (index 9)
        push!(rows, cz .* cx)                                     # shear 5 (index 10)
        if Q == 15
            push!(rows, cx .* cy .* cz)
            push!(rows, cx .* (cy .^ 2 .+ cz .^ 2))
            push!(rows, cy .* (cx .^ 2 .+ cz .^ 2))
            push!(rows, cz .* (cx .^ 2 .+ cy .^ 2))
            push!(rows, (cx .^ 2) .* (cy .^ 2) .+ (cy .^ 2) .* (cz .^ 2) .+ (cz .^ 2) .* (cx .^ 2))
        elseif Q == 19
            push!(rows, cx .* (cy .^ 2 .+ cz .^ 2))
            push!(rows, cy .* (cx .^ 2 .+ cz .^ 2))
            push!(rows, cz .* (cx .^ 2 .+ cy .^ 2))
            push!(rows, cx .* (cy .^ 2 .- cz .^ 2))
            push!(rows, cy .* (cz .^ 2 .- cx .^ 2))
            push!(rows, cz .* (cx .^ 2 .- cy .^ 2))
            push!(rows, (cx .^ 2) .* (cy .^ 2))
            push!(rows, (cy .^ 2) .* (cz .^ 2))
            push!(rows, (cz .^ 2) .* (cx .^ 2))
        elseif Q == 27
            push!(rows, cx .* (cy .^ 2 .+ cz .^ 2))
            push!(rows, cy .* (cx .^ 2 .+ cz .^ 2))
            push!(rows, cz .* (cx .^ 2 .+ cy .^ 2))
            push!(rows, cx .* (cy .^ 2 .- cz .^ 2))
            push!(rows, cy .* (cz .^ 2 .- cx .^ 2))
            push!(rows, cz .* (cx .^ 2 .- cy .^ 2))
            push!(rows, cx .* cy .* cz)
            push!(rows, (cx .^ 2) .* (cy .^ 2))
            push!(rows, (cy .^ 2) .* (cz .^ 2))
            push!(rows, (cz .^ 2) .* (cx .^ 2))
            push!(rows, (cx .^ 2) .* cy .* cz)
            push!(rows, cx .* (cy .^ 2) .* cz)
            push!(rows, cx .* cy .* (cz .^ 2))
            push!(rows, cx .* (cy .^ 2) .* (cz .^ 2))
            push!(rows, (cx .^ 2) .* cy .* (cz .^ 2))
            push!(rows, (cx .^ 2) .* (cy .^ 2) .* cz)
            push!(rows, (cx .^ 2) .* (cy .^ 2) .* (cz .^ 2))
        else
            error("Unsupported 3D lattice size Q=$Q")
        end
    end
    return _weighted_gram_schmidt(rows, w)
end

function _build_velocity_set(
        ::Type{FT}, name::Symbol, c_mat::Matrix{Int}, w_vec::Vector{<:Real}, cs2_val::Real, halo::Int
    ) where {FT <: AbstractFloat}
    D, Q = size(c_mat)
    opp_vec = _opposite_map(c_mat)
    w_bf = BigFloat.(w_vec)
    cs2_bf = BigFloat(cs2_val)
    M_bf, M_inv_bf = if D == 1
        _raw_mrt_rows_1d(c_mat, w_bf, cs2_bf)
    elseif D == 2
        _raw_mrt_rows_2d(c_mat, w_bf, cs2_bf)
    elseif D == 3
        _raw_mrt_rows_3d(c_mat, w_bf, cs2_bf)
    else
        error("Unsupported dimension D=$D")
    end

    cs2_ft = FT(cs2_val)
    return VelocitySet{D, Q, FT, name, D * Q, Q * Q, Int, SMatrix{Q, Q, FT, Q * Q}}(
        SMatrix{D, Q, Int, D * Q}(c_mat),
        SVector{Q, FT}(FT.(w_vec)),
        SVector{Q, Int}(opp_vec),
        cs2_ft,
        one(FT) / cs2_ft,
        one(FT) / (cs2_ft * cs2_ft),
        halo,
        SMatrix{Q, Q, FT, Q * Q}(FT.(M_bf)),
        SMatrix{Q, Q, FT, Q * Q}(FT.(M_inv_bf)),
    )
end

"""
    D1Q3(FT=Float64)

1D 3-velocity lattice (`c = {0, +1, -1}`, `cs^2 = 1/3`, `halo = 1`).
"""
function D1Q3(::Type{FT} = Float64) where {FT <: AbstractFloat}
    c = [0 1 -1]
    w = [2 // 3, 1 // 6, 1 // 6]
    return _build_velocity_set(FT, :D1Q3, c, w, 1 // 3, 1)
end

"""
    D1Q5(FT=Float64)

1D 5-velocity 4th-order lattice (`c = {0, +1, -1, +2, -2}`, `cs^2 = 1`, `halo = 2`).
"""
function D1Q5(::Type{FT} = Float64) where {FT <: AbstractFloat}
    c = [0 1 -1 2 -2]
    w = [1 // 2, 1 // 6, 1 // 6, 1 // 12, 1 // 12]
    return _build_velocity_set(FT, :D1Q5, c, w, 1, 2)
end

"""
    D2Q9(FT=Float64)

Standard 2D 9-velocity lattice (`cs^2 = 1/3`, `halo = 1`).
"""
function D2Q9(::Type{FT} = Float64) where {FT <: AbstractFloat}
    c = [
        0  1  0 -1  0  1 -1 -1  1
        0  0  1  0 -1  1  1 -1 -1
    ]
    w = [
        4 // 9,
        1 // 9, 1 // 9, 1 // 9, 1 // 9,
        1 // 36, 1 // 36, 1 // 36, 1 // 36,
    ]
    return _build_velocity_set(FT, :D2Q9, c, w, 1 // 3, 1)
end

"""
    D3Q19(FT=Float64)

Standard 3D 19-velocity lattice (`cs^2 = 1/3`, `halo = 1`).
"""
function D3Q19(::Type{FT} = Float64) where {FT <: AbstractFloat}
    cols = Vector{NTuple{3, Int}}()
    ws = Rational{Int}[]
    push!(cols, (0, 0, 0)); push!(ws, 1 // 3)
    for s in (1, -1)
        push!(cols, (s, 0, 0)); push!(ws, 1 // 18)
    end
    for s in (1, -1)
        push!(cols, (0, s, 0)); push!(ws, 1 // 18)
    end
    for s in (1, -1)
        push!(cols, (0, 0, s)); push!(ws, 1 // 18)
    end
    for sx in (1, -1), sy in (1, -1)
        push!(cols, (sx, sy, 0)); push!(ws, 1 // 36)
    end
    for sx in (1, -1), sz in (1, -1)
        push!(cols, (sx, 0, sz)); push!(ws, 1 // 36)
    end
    for sy in (1, -1), sz in (1, -1)
        push!(cols, (0, sy, sz)); push!(ws, 1 // 36)
    end
    c = Matrix{Int}(undef, 3, 19)
    for i in 1:19
        c[1, i], c[2, i], c[3, i] = cols[i]
    end
    return _build_velocity_set(FT, :D3Q19, c, ws, 1 // 3, 1)
end

"""
    D3Q27(FT=Float64)

Full tensor-product 3D 27-velocity lattice (`cs^2 = 1/3`, `halo = 1`, exact 6th-order isotropy).
"""
function D3Q27(::Type{FT} = Float64) where {FT <: AbstractFloat}
    cols = Vector{NTuple{3, Int}}()
    ws = Rational{Int}[]
    push!(cols, (0, 0, 0)); push!(ws, 8 // 27)
    for s in (1, -1)
        push!(cols, (s, 0, 0)); push!(ws, 2 // 27)
    end
    for s in (1, -1)
        push!(cols, (0, s, 0)); push!(ws, 2 // 27)
    end
    for s in (1, -1)
        push!(cols, (0, 0, s)); push!(ws, 2 // 27)
    end
    for sx in (1, -1), sy in (1, -1)
        push!(cols, (sx, sy, 0)); push!(ws, 1 // 54)
    end
    for sx in (1, -1), sz in (1, -1)
        push!(cols, (sx, 0, sz)); push!(ws, 1 // 54)
    end
    for sy in (1, -1), sz in (1, -1)
        push!(cols, (0, sy, sz)); push!(ws, 1 // 54)
    end
    for sx in (1, -1), sy in (1, -1), sz in (1, -1)
        push!(cols, (sx, sy, sz)); push!(ws, 1 // 216)
    end
    c = Matrix{Int}(undef, 3, 27)
    for i in 1:27
        c[1, i], c[2, i], c[3, i] = cols[i]
    end
    return _build_velocity_set(FT, :D3Q27, c, ws, 1 // 3, 1)
end

"""
    D1Q3_mag(FT=Float64; cs2=1/3)

1D 3-velocity magnetic / transverse momentum lattice.
"""
function D1Q3_mag(::Type{FT} = Float64; cs2::Real = 1 // 3) where {FT <: AbstractFloat}
    0 < cs2 <= 1 || throw(ArgumentError("cs2 must lie in (0, 1], got $cs2"))
    cs2_r = cs2 isa Rational ? cs2 : Float64(cs2)
    w_ax = cs2_r / 2
    w0 = 1 - 2 * w_ax
    c = [0 1 -1]
    w = [w0, w_ax, w_ax]
    return _build_velocity_set(FT, :D1Q3_mag, c, w, cs2_r, 1)
end

"""
    D2Q5(FT=Float64; cs2=1/3)

2D 5-velocity axial lattice for Dellar magnetic `g_k` and transverse `phi_a,k` (`cs2 <= 1/2`).
"""
function D2Q5(::Type{FT} = Float64; cs2::Real = 1 // 3) where {FT <: AbstractFloat}
    0 < cs2 <= 1 // 2 || throw(ArgumentError("D2Q5 cs2 must lie in (0, 0.5], got $cs2"))
    cs2_r = cs2 isa Rational ? cs2 : Float64(cs2)
    w_ax = cs2_r / 2
    w0 = 1 - 4 * w_ax
    c = [
        0  1  0 -1  0
        0  0  1  0 -1
    ]
    w = [w0, w_ax, w_ax, w_ax, w_ax]
    return _build_velocity_set(FT, :D2Q5, c, w, cs2_r, 1)
end

"""
    D2Q9_mag(FT=Float64)

2D 9-velocity magnetic lattice matching `D2Q9`.
"""
D2Q9_mag(::Type{FT} = Float64) where {FT <: AbstractFloat} = D2Q9(FT)

"""
    D3Q7(FT=Float64; cs2=1/4)

3D 7-velocity axial lattice for Dellar magnetic `g_k` (`cs2 <= 1/3`, default `1/4`).
"""
function D3Q7(::Type{FT} = Float64; cs2::Real = 1 // 4) where {FT <: AbstractFloat}
    0 < cs2 <= 1 // 3 || throw(ArgumentError("D3Q7 cs2 must lie in (0, 1/3], got $cs2"))
    cs2_r = cs2 isa Rational ? cs2 : Float64(cs2)
    w_ax = cs2_r / 2
    w0 = 1 - 6 * w_ax
    c = [
        0  1 -1  0  0  0  0
        0  0  0  1 -1  0  0
        0  0  0  0  0  1 -1
    ]
    w = [w0, w_ax, w_ax, w_ax, w_ax, w_ax, w_ax]
    return _build_velocity_set(FT, :D3Q7, c, w, cs2_r, 1)
end

"""
    D3Q15(FT=Float64)

3D 15-velocity lattice (`cs^2 = 1/3`, exact 4th-order isotropy).
"""
function D3Q15(::Type{FT} = Float64) where {FT <: AbstractFloat}
    cols = Vector{NTuple{3, Int}}()
    ws = Rational{Int}[]
    push!(cols, (0, 0, 0)); push!(ws, 2 // 9)
    for s in (1, -1)
        push!(cols, (s, 0, 0)); push!(ws, 1 // 9)
    end
    for s in (1, -1)
        push!(cols, (0, s, 0)); push!(ws, 1 // 9)
    end
    for s in (1, -1)
        push!(cols, (0, 0, s)); push!(ws, 1 // 9)
    end
    for sx in (1, -1), sy in (1, -1), sz in (1, -1)
        push!(cols, (sx, sy, sz)); push!(ws, 1 // 72)
    end
    c = Matrix{Int}(undef, 3, 15)
    for i in 1:15
        c[1, i], c[2, i], c[3, i] = cols[i]
    end
    return _build_velocity_set(FT, :D3Q15, c, ws, 1 // 3, 1)
end

end # module Lattices
