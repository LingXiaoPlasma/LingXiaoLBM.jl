module Boundaries

using Adapt: @adapt_structure
using KernelAbstractions: @index, @kernel, CPU
using ..Grids: UniformGrid
using ..Lattices: VelocitySet
using ..TimerUtils: @_cpu_batch

export AbstractDomainBC,
    PeriodicBoundary,
    DomainBoundaries,
    apply_population_bcs!,
    apply_velocity_bcs!

abstract type AbstractDomainBC end

"""
    PeriodicBoundary()

Periodic boundary condition on a domain face pair.
"""
struct PeriodicBoundary <: AbstractDomainBC end

"""
    DomainBoundaries{D, BCs<:Tuple}

Boundary condition specifications for all `2D` faces of a `D`-dimensional grid, ordered
`(xmin, xmax, [ymin, ymax, [zmin, zmax]])`.
"""
struct DomainBoundaries{D, BCs <: Tuple}
    faces::BCs
end

@adapt_structure DomainBoundaries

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

@inline is_periodic_pair(bc_lo::PeriodicBoundary, bc_hi::PeriodicBoundary) = true
@inline is_periodic_pair(::AbstractDomainBC, ::AbstractDomainBC) = false

function _validate_periodic_pairs(bcs::DomainBoundaries{D}) where {D}
    for d in 1:D
        lo = bcs.faces[2d - 1]
        hi = bcs.faces[2d]
        if (lo isa PeriodicBoundary) !== (hi isa PeriodicBoundary)
            throw(ArgumentError("Axis $d must have PeriodicBoundary on both faces or neither"))
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Periodic ghost halo fill via Plimpton sequential sweep (handles 1D/2D/3D corners)
# ------------------------------------------------------------------------------
function _periodic_fill_axis1_cpu!(arr::Array{FT}, grid::UniformGrid{1, FT}, Q::Int) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    @inbounds for q in 1:Q
        for g in 1:h
            arr[g, q] = arr[g + Nx, q]
            arr[h + Nx + g, q] = arr[h + g, q]
        end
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

# KernelAbstractions periodic halo sweep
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

"""
    apply_population_bcs!(pop_src, grid, lat, bcs, backend; use_ka=false)

Fill ghost halos of post-collision population array `pop_src` according to `bcs`.
"""
function apply_population_bcs!(
        pop_src::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        ::VelocitySet{1, Q, FT},
        bcs::DomainBoundaries{1},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT}
    _validate_periodic_pairs(bcs)
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(pop_src, grid, Q, backend, use_ka)
    end
    return nothing
end

function apply_population_bcs!(
        pop_src::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        ::VelocitySet{2, Q, FT},
        bcs::DomainBoundaries{2},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT}
    _validate_periodic_pairs(bcs)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(pop_src, grid, Q, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    return nothing
end

function apply_population_bcs!(
        pop_src::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        ::VelocitySet{3, Q, FT},
        bcs::DomainBoundaries{3},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT}
    _validate_periodic_pairs(bcs)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_sweep!(
            pop_src, grid, Q, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z
        )
    end
    return nothing
end

"""
    apply_velocity_bcs!(u, grid, bcs, backend; use_ka=false)

Fill ghost halo values of velocity array `u` (`(N_tot..., C)`) for finite-difference stencils.
"""
function apply_velocity_bcs!(
        u::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        bcs::DomainBoundaries{1},
        backend;
        use_ka::Bool = false,
    ) where {FT}
    C = size(u, 2)
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(u, grid, C, backend, use_ka)
    end
    return nothing
end

function apply_velocity_bcs!(
        u::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        bcs::DomainBoundaries{2},
        backend;
        use_ka::Bool = false,
    ) where {FT}
    C = size(u, 3)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(u, grid, C, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    return nothing
end

function apply_velocity_bcs!(
        u::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        bcs::DomainBoundaries{3},
        backend;
        use_ka::Bool = false,
    ) where {FT}
    C = size(u, 4)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_sweep!(
            u, grid, C, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z
        )
    end
    return nothing
end

end # module Boundaries
