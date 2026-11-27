module Grids

using Adapt: Adapt, @adapt_structure
using LingXiaoBase: AbstractPlasmaGrid

export AbstractLBMGrid,
    UniformGrid,
    interior_range,
    interior_ranges,
    cell_coord,
    cell_coords,
    total_size

"""
    AbstractLBMGrid{D, FT<:AbstractFloat} <: AbstractPlasmaGrid{D}

Abstract supertype for `D`-dimensional uniform Cartesian Lattice-Boltzmann computational grids.
"""
abstract type AbstractLBMGrid{D, FT <: AbstractFloat} <: AbstractPlasmaGrid{D} end

"""
    UniformGrid{D, FT<:AbstractFloat} <: AbstractLBMGrid{D, FT}

Uniform Cartesian grid in `D ∈ {1, 2, 3}` spatial dimensions with isotropic spacing `dx`
and ghost halo width `halo`.
"""
struct UniformGrid{D, FT <: AbstractFloat} <: AbstractLBMGrid{D, FT}
    N::NTuple{D, Int}
    halo::Int
    N_tot::NTuple{D, Int}
    origin::NTuple{D, FT}
    bounds::NTuple{D, Tuple{FT, FT}}
    dx::FT
end

@adapt_structure UniformGrid

function UniformGrid(
        N::NTuple{D, Integer};
        halo::Integer = 1,
        origin::Union{Nothing, NTuple{D, Real}} = nothing,
        bounds::Union{Nothing, NTuple{D, Tuple{Real, Real}}} = nothing,
        dx::Union{Nothing, Real} = nothing,
        FT::Type{<:AbstractFloat} = Float64,
    ) where {D}
    1 <= D <= 3 || throw(ArgumentError("Spatial dimension D must be 1, 2, or 3, got $D"))
    halo >= 1 || throw(ArgumentError("halo must be >= 1, got $halo"))
    N_int = ntuple(d -> Int(N[d]), D)
    all(>(0), N_int) || throw(ArgumentError("Grid cell counts must be positive, got $N_int"))
    N_tot = ntuple(d -> N_int[d] + 2 * Int(halo), D)

    if bounds !== nothing
        b_ft = ntuple(d -> (FT(bounds[d][1]), FT(bounds[d][2])), D)
        for d in 1:D
            b_ft[d][2] > b_ft[d][1] || throw(ArgumentError("Invalid bounds $b_ft"))
        end
        dx_d = ntuple(d -> (b_ft[d][2] - b_ft[d][1]) / FT(N_int[d]), D)
        dx_val = dx === nothing ? dx_d[1] : FT(dx)
        for d in 1:D
            isapprox(dx_d[d], dx_val; rtol = 1.0e-6) ||
                throw(ArgumentError("UniformGrid requires isotropic dx across axes; got $dx_d"))
        end
        orig = origin === nothing ? ntuple(d -> b_ft[d][1], D) : ntuple(d -> FT(origin[d]), D)
        return UniformGrid{D, FT}(N_int, Int(halo), N_tot, orig, b_ft, dx_val)
    else
        dx_val = dx === nothing ? one(FT) : FT(dx)
        dx_val > 0 || throw(ArgumentError("dx must be > 0, got $dx_val"))
        orig = origin === nothing ? ntuple(_ -> zero(FT), D) : ntuple(d -> FT(origin[d]), D)
        b_ft = ntuple(d -> (orig[d], orig[d] + FT(N_int[d]) * dx_val), D)
        return UniformGrid{D, FT}(N_int, Int(halo), N_tot, orig, b_ft, dx_val)
    end
end

UniformGrid(Nx::Integer; kwargs...) = UniformGrid((Nx,); kwargs...)
UniformGrid(Nx::Integer, Ny::Integer; kwargs...) = UniformGrid((Nx, Ny); kwargs...)
UniformGrid(Nx::Integer, Ny::Integer, Nz::Integer; kwargs...) = UniformGrid((Nx, Ny, Nz); kwargs...)

"""
    total_size(grid::UniformGrid) -> NTuple{D, Int}

Return the full padded array dimensions `grid.N_tot` including ghost halos on both sides
of every axis (`N[d] + 2 * halo`).
"""
@inline total_size(grid::UniformGrid) = grid.N_tot

"""
    interior_range(grid::UniformGrid, d::Int) -> UnitRange{Int}

Return the index range `(halo + 1):(halo + N[d])` covering interior cells along axis `d`.
"""
@inline interior_range(grid::UniformGrid, d::Int) = (grid.halo + 1):(grid.halo + grid.N[d])

"""
    interior_ranges(grid::UniformGrid{D}) -> NTuple{D, UnitRange{Int}}

Return the tuple of interior index ranges across all `D` spatial axes.
"""
@inline interior_ranges(grid::UniformGrid{D}) where {D} = ntuple(d -> interior_range(grid, d), D)

"""
    cell_coord(grid::UniformGrid, d::Int, k_interior::Int)

Physical coordinate of interior cell center `k_interior ∈ 1:grid.N[d]` along axis `d`.
"""
@inline function cell_coord(grid::UniformGrid{D, FT}, d::Int, k_interior::Int) where {D, FT}
    return grid.origin[d] + (FT(k_interior) - FT(0.5)) * grid.dx
end

"""
    cell_coords(grid::UniformGrid{D}) -> NTuple{D, StepRangeLen}

Physical cell-center coordinate ranges for all interior cells along each axis.
"""
function cell_coords(grid::UniformGrid{D, FT}) where {D, FT}
    return ntuple(
        d -> range(
            grid.origin[d] + FT(0.5) * grid.dx;
            step = grid.dx,
            length = grid.N[d],
        ),
        D,
    )
end

end # module Grids
