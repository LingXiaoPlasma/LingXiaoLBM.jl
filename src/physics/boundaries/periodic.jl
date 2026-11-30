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
        _sync_cpu_ka!(backend)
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
            k1 = _launch_ka_wg(_periodic_axis1_2d_kernel!, backend, (1, 256))
            k1(arr, grid.halo, grid.N[1], Q; ndrange = (grid.halo, grid.N_tot[2]))
            per_y && _sync_cpu_ka!(backend)
        end
        if per_y
            k2 = _launch_ka_wg(_periodic_axis2_2d_kernel!, backend, (256, 1))
            k2(arr, grid.halo, grid.N[2], Q; ndrange = (grid.N_tot[1], grid.halo))
        end
        (per_x || per_y) && _sync_cpu_ka!(backend)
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
            k1 = _launch_ka_wg(_periodic_axis1_3d_kernel!, backend, (1, 32, 4))
            k1(arr, grid.halo, grid.N[1], Q; ndrange = (grid.halo, grid.N_tot[2], grid.N_tot[3]))
            (per_y || per_z) && _sync_cpu_ka!(backend)
        end
        if per_y
            k2 = _launch_ka_wg(_periodic_axis2_3d_kernel!, backend, (32, 1, 4))
            k2(arr, grid.halo, grid.N[2], Q; ndrange = (grid.N_tot[1], grid.halo, grid.N_tot[3]))
            per_z && _sync_cpu_ka!(backend)
        end
        if per_z
            k3 = _launch_ka_wg(_periodic_axis3_3d_kernel!, backend, (32, 4, 1))
            k3(arr, grid.halo, grid.N[3], Q; ndrange = (grid.N_tot[1], grid.N_tot[2], grid.halo))
        end
        (per_x || per_y || per_z) && _sync_cpu_ka!(backend)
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
        _sync_cpu_ka!(backend)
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
            k1 = _launch_ka_wg(_periodic_scalar_axis1_2d_kernel!, backend, (1, 256))
            k1(arr, grid.halo, grid.N[1]; ndrange = (grid.halo, grid.N_tot[2]))
            per_y && _sync_cpu_ka!(backend)
        end
        if per_y
            k2 = _launch_ka_wg(_periodic_scalar_axis2_2d_kernel!, backend, (256, 1))
            k2(arr, grid.halo, grid.N[2]; ndrange = (grid.N_tot[1], grid.halo))
        end
        (per_x || per_y) && _sync_cpu_ka!(backend)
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
            k1 = _launch_ka_wg(_periodic_scalar_axis1_3d_kernel!, backend, (1, 32, 4))
            k1(arr, grid.halo, grid.N[1]; ndrange = (grid.halo, grid.N_tot[2], grid.N_tot[3]))
            (per_y || per_z) && _sync_cpu_ka!(backend)
        end
        if per_y
            k2 = _launch_ka_wg(_periodic_scalar_axis2_3d_kernel!, backend, (32, 1, 4))
            k2(arr, grid.halo, grid.N[2]; ndrange = (grid.N_tot[1], grid.halo, grid.N_tot[3]))
            per_z && _sync_cpu_ka!(backend)
        end
        if per_z
            k3 = _launch_ka_wg(_periodic_scalar_axis3_3d_kernel!, backend, (32, 4, 1))
            k3(arr, grid.halo, grid.N[3]; ndrange = (grid.N_tot[1], grid.N_tot[2], grid.halo))
        end
        (per_x || per_y || per_z) && _sync_cpu_ka!(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Batched periodic sweeps for compressible macroscopic fields (GPU / KA)
# ------------------------------------------------------------------------------
@kernel function _periodic_macro_axis1_2d_kernel!(
        rho_arr, p_arr, T_arr, u_arr, B_arr, psi_arr, h::Int, Nx::Int, C::Int
    )
    g, iy = @index(Global, NTuple)
    s_lo = g + Nx
    s_hi = h + g
    d_hi = h + Nx + g
    @inbounds begin
        rho_arr[g, iy] = rho_arr[s_lo, iy]
        rho_arr[d_hi, iy] = rho_arr[s_hi, iy]
        p_arr[g, iy] = p_arr[s_lo, iy]
        p_arr[d_hi, iy] = p_arr[s_hi, iy]
        T_arr[g, iy] = T_arr[s_lo, iy]
        T_arr[d_hi, iy] = T_arr[s_hi, iy]
        for a in 1:C
            u_arr[g, iy, a] = u_arr[s_lo, iy, a]
            u_arr[d_hi, iy, a] = u_arr[s_hi, iy, a]
        end
        if B_arr !== nothing
            for a in 1:C
                B_arr[g, iy, a] = B_arr[s_lo, iy, a]
                B_arr[d_hi, iy, a] = B_arr[s_hi, iy, a]
            end
        end
        if psi_arr !== nothing
            psi_arr[g, iy] = psi_arr[s_lo, iy]
            psi_arr[d_hi, iy] = psi_arr[s_hi, iy]
        end
    end
end

@kernel function _periodic_macro_axis2_2d_kernel!(
        rho_arr, p_arr, T_arr, u_arr, B_arr, psi_arr, h::Int, Ny::Int, C::Int
    )
    ix, g = @index(Global, NTuple)
    s_lo = g + Ny
    s_hi = h + g
    d_hi = h + Ny + g
    @inbounds begin
        rho_arr[ix, g] = rho_arr[ix, s_lo]
        rho_arr[ix, d_hi] = rho_arr[ix, s_hi]
        p_arr[ix, g] = p_arr[ix, s_lo]
        p_arr[ix, d_hi] = p_arr[ix, s_hi]
        T_arr[ix, g] = T_arr[ix, s_lo]
        T_arr[ix, d_hi] = T_arr[ix, s_hi]
        for a in 1:C
            u_arr[ix, g, a] = u_arr[ix, s_lo, a]
            u_arr[ix, d_hi, a] = u_arr[ix, s_hi, a]
        end
        if B_arr !== nothing
            for a in 1:C
                B_arr[ix, g, a] = B_arr[ix, s_lo, a]
                B_arr[ix, d_hi, a] = B_arr[ix, s_hi, a]
            end
        end
        if psi_arr !== nothing
            psi_arr[ix, g] = psi_arr[ix, s_lo]
            psi_arr[ix, d_hi] = psi_arr[ix, s_hi]
        end
    end
end

@kernel function _periodic_macro_axis1_3d_kernel!(
        rho_arr, p_arr, T_arr, u_arr, B_arr, psi_arr, h::Int, Nx::Int, C::Int
    )
    g, iy, iz = @index(Global, NTuple)
    s_lo = g + Nx
    s_hi = h + g
    d_hi = h + Nx + g
    @inbounds begin
        rho_arr[g, iy, iz] = rho_arr[s_lo, iy, iz]
        rho_arr[d_hi, iy, iz] = rho_arr[s_hi, iy, iz]
        p_arr[g, iy, iz] = p_arr[s_lo, iy, iz]
        p_arr[d_hi, iy, iz] = p_arr[s_hi, iy, iz]
        T_arr[g, iy, iz] = T_arr[s_lo, iy, iz]
        T_arr[d_hi, iy, iz] = T_arr[s_hi, iy, iz]
        for a in 1:C
            u_arr[g, iy, iz, a] = u_arr[s_lo, iy, iz, a]
            u_arr[d_hi, iy, iz, a] = u_arr[s_hi, iy, iz, a]
        end
        if B_arr !== nothing
            for a in 1:C
                B_arr[g, iy, iz, a] = B_arr[s_lo, iy, iz, a]
                B_arr[d_hi, iy, iz, a] = B_arr[s_hi, iy, iz, a]
            end
        end
        if psi_arr !== nothing
            psi_arr[g, iy, iz] = psi_arr[s_lo, iy, iz]
            psi_arr[d_hi, iy, iz] = psi_arr[s_hi, iy, iz]
        end
    end
end

@kernel function _periodic_macro_axis2_3d_kernel!(
        rho_arr, p_arr, T_arr, u_arr, B_arr, psi_arr, h::Int, Ny::Int, C::Int
    )
    ix, g, iz = @index(Global, NTuple)
    s_lo = g + Ny
    s_hi = h + g
    d_hi = h + Ny + g
    @inbounds begin
        rho_arr[ix, g, iz] = rho_arr[ix, s_lo, iz]
        rho_arr[ix, d_hi, iz] = rho_arr[ix, s_hi, iz]
        p_arr[ix, g, iz] = p_arr[ix, s_lo, iz]
        p_arr[ix, d_hi, iz] = p_arr[ix, s_hi, iz]
        T_arr[ix, g, iz] = T_arr[ix, s_lo, iz]
        T_arr[ix, d_hi, iz] = T_arr[ix, s_hi, iz]
        for a in 1:C
            u_arr[ix, g, iz, a] = u_arr[ix, s_lo, iz, a]
            u_arr[ix, d_hi, iz, a] = u_arr[ix, s_hi, iz, a]
        end
        if B_arr !== nothing
            for a in 1:C
                B_arr[ix, g, iz, a] = B_arr[ix, s_lo, iz, a]
                B_arr[ix, d_hi, iz, a] = B_arr[ix, s_hi, iz, a]
            end
        end
        if psi_arr !== nothing
            psi_arr[ix, g, iz] = psi_arr[ix, s_lo, iz]
            psi_arr[ix, d_hi, iz] = psi_arr[ix, s_hi, iz]
        end
    end
end

@kernel function _periodic_macro_axis3_3d_kernel!(
        rho_arr, p_arr, T_arr, u_arr, B_arr, psi_arr, h::Int, Nz::Int, C::Int
    )
    ix, iy, g = @index(Global, NTuple)
    s_lo = g + Nz
    s_hi = h + g
    d_hi = h + Nz + g
    @inbounds begin
        rho_arr[ix, iy, g] = rho_arr[ix, iy, s_lo]
        rho_arr[ix, iy, d_hi] = rho_arr[ix, iy, s_hi]
        p_arr[ix, iy, g] = p_arr[ix, iy, s_lo]
        p_arr[ix, iy, d_hi] = p_arr[ix, iy, s_hi]
        T_arr[ix, iy, g] = T_arr[ix, iy, s_lo]
        T_arr[ix, iy, d_hi] = T_arr[ix, iy, s_hi]
        for a in 1:C
            u_arr[ix, iy, g, a] = u_arr[ix, iy, s_lo, a]
            u_arr[ix, iy, d_hi, a] = u_arr[ix, iy, s_hi, a]
        end
        if B_arr !== nothing
            for a in 1:C
                B_arr[ix, iy, g, a] = B_arr[ix, iy, s_lo, a]
                B_arr[ix, iy, d_hi, a] = B_arr[ix, iy, s_hi, a]
            end
        end
        if psi_arr !== nothing
            psi_arr[ix, iy, g] = psi_arr[ix, iy, s_lo]
            psi_arr[ix, iy, d_hi] = psi_arr[ix, iy, s_hi]
        end
    end
end

function _apply_periodic_compressible_macro_sweep!(
        rho_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        T_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        psi_arr::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        ::Val{C},
        ::Val{HasMHD},
        ::Val{HasGLM},
        backend,
        use_ka::Bool;
        per_x::Bool = true,
        per_y::Bool = true,
    ) where {FT, C, HasMHD, HasGLM}
    if !use_ka && backend isa CPU && rho_arr isa Array
        _apply_periodic_scalar_sweep!(rho_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y)
        _apply_periodic_scalar_sweep!(p_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y)
        _apply_periodic_scalar_sweep!(T_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y)
        _apply_periodic_sweep!(u_arr, grid, C, backend, use_ka; per_x = per_x, per_y = per_y)
        HasMHD && _apply_periodic_sweep!(B_arr, grid, C, backend, use_ka; per_x = per_x, per_y = per_y)
        HasGLM && _apply_periodic_scalar_sweep!(psi_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y)
    else
        B_eff = HasMHD ? B_arr : nothing
        psi_eff = HasGLM ? psi_arr : nothing
        if per_x
            k1 = _launch_ka_wg(_periodic_macro_axis1_2d_kernel!, backend, (1, 256))
            k1(rho_arr, p_arr, T_arr, u_arr, B_eff, psi_eff, grid.halo, grid.N[1], C; ndrange = (grid.halo, grid.N_tot[2]))
            per_y && _sync_cpu_ka!(backend)
        end
        if per_y
            k2 = _launch_ka_wg(_periodic_macro_axis2_2d_kernel!, backend, (256, 1))
            k2(rho_arr, p_arr, T_arr, u_arr, B_eff, psi_eff, grid.halo, grid.N[2], C; ndrange = (grid.N_tot[1], grid.halo))
        end
        (per_x || per_y) && _sync_cpu_ka!(backend)
    end
    return nothing
end

function _apply_periodic_compressible_macro_sweep!(
        rho_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        T_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        psi_arr::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        ::Val{C},
        ::Val{HasMHD},
        ::Val{HasGLM},
        backend,
        use_ka::Bool;
        per_x::Bool = true,
        per_y::Bool = true,
        per_z::Bool = true,
    ) where {FT, C, HasMHD, HasGLM}
    if !use_ka && backend isa CPU && rho_arr isa Array
        _apply_periodic_scalar_sweep!(rho_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
        _apply_periodic_scalar_sweep!(p_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
        _apply_periodic_scalar_sweep!(T_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
        _apply_periodic_sweep!(u_arr, grid, C, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
        HasMHD && _apply_periodic_sweep!(B_arr, grid, C, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
        HasGLM && _apply_periodic_scalar_sweep!(psi_arr, grid, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z)
    else
        B_eff = HasMHD ? B_arr : nothing
        psi_eff = HasGLM ? psi_arr : nothing
        if per_x
            k1 = _launch_ka_wg(_periodic_macro_axis1_3d_kernel!, backend, (1, 32, 4))
            k1(rho_arr, p_arr, T_arr, u_arr, B_eff, psi_eff, grid.halo, grid.N[1], C; ndrange = (grid.halo, grid.N_tot[2], grid.N_tot[3]))
            (per_y || per_z) && _sync_cpu_ka!(backend)
        end
        if per_y
            k2 = _launch_ka_wg(_periodic_macro_axis2_3d_kernel!, backend, (32, 1, 4))
            k2(rho_arr, p_arr, T_arr, u_arr, B_eff, psi_eff, grid.halo, grid.N[2], C; ndrange = (grid.N_tot[1], grid.halo, grid.N_tot[3]))
            per_z && _sync_cpu_ka!(backend)
        end
        if per_z
            k3 = _launch_ka_wg(_periodic_macro_axis3_3d_kernel!, backend, (32, 4, 1))
            k3(rho_arr, p_arr, T_arr, u_arr, B_eff, psi_eff, grid.halo, grid.N[3], C; ndrange = (grid.N_tot[1], grid.N_tot[2], grid.halo))
        end
        (per_x || per_y || per_z) && _sync_cpu_ka!(backend)
    end
    return nothing
end
