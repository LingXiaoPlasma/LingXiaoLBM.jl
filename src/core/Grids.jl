module Grids

using LingXiaoCompute.Grids:
    AbstractUniformGrid,
    UniformGrid,
    cell_coord,
    cell_coords,
    interior_range,
    interior_ranges,
    total_size

"""
    AbstractLBMGrid{D, FT <: AbstractFloat}

Alias for [`LingXiaoCompute.Grids.AbstractUniformGrid`](@ref) serving as the abstract
supertype for `D`-dimensional Cartesian Lattice-Boltzmann computational grids.
"""
const AbstractLBMGrid = AbstractUniformGrid

export AbstractLBMGrid,
    UniformGrid,
    interior_range,
    interior_ranges,
    cell_coord,
    cell_coords,
    total_size

end # module Grids
