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
