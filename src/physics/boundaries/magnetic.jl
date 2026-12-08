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
        _sync_cpu_ka!(backend)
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
            k1 = _launch_ka_wg(_periodic_mag_axis1_2d_kernel!, backend, (1, 256))
            k1(arr, grid.halo, grid.N[1], Qm, C_mag; ndrange = (grid.halo, grid.N_tot[2]))
            per_y && _sync_cpu_ka!(backend)
        end
        if per_y
            k2 = _launch_ka_wg(_periodic_mag_axis2_2d_kernel!, backend, (256, 1))
            k2(arr, grid.halo, grid.N[2], Qm, C_mag; ndrange = (grid.N_tot[1], grid.halo))
        end
        (per_x || per_y) && _sync_cpu_ka!(backend)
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
            k1 = _launch_ka_wg(_periodic_mag_axis1_3d_kernel!, backend, (1, 32, 4))
            k1(arr, grid.halo, grid.N[1], Qm, C_mag; ndrange = (grid.halo, grid.N_tot[2], grid.N_tot[3]))
            (per_y || per_z) && _sync_cpu_ka!(backend)
        end
        if per_y
            k2 = _launch_ka_wg(_periodic_mag_axis2_3d_kernel!, backend, (32, 1, 4))
            k2(arr, grid.halo, grid.N[2], Qm, C_mag; ndrange = (grid.N_tot[1], grid.halo, grid.N_tot[3]))
            per_z && _sync_cpu_ka!(backend)
        end
        if per_z
            k3 = _launch_ka_wg(_periodic_mag_axis3_3d_kernel!, backend, (32, 4, 1))
            k3(arr, grid.halo, grid.N[3], Qm, C_mag; ndrange = (grid.N_tot[1], grid.N_tot[2], grid.halo))
        end
        (per_x || per_y || per_z) && _sync_cpu_ka!(backend)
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
            k = _launch_ka(_mag_fs_face_2d_kernel!, backend, Val(1))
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
        k = _launch_ka(_mag_face_2d_kernel!, backend, Val(1))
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
            k = _launch_ka(_mag_fs_face_3d_kernel!, backend, Val(2))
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
        k = _launch_ka(_mag_face_3d_kernel!, backend, Val(2))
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
    },
    g_src, B0_arr, grid, lat_m, ax, side, vc, backend, use_ka, ch2, u_shift
) = _apply_face_mag_bc!(bc, g_src, grid, lat_m, ax, side, vc, backend, use_ka)
@inline _apply_mag_open_only!(
    bc::ExtrapolationOutflowBoundary,
    g_src, B0_arr, grid, lat_m, ax, side, vc, backend, use_ka, ch2, u_shift
) = _apply_face_mag_bc!(bc, g_src, grid, lat_m, ax, side, vc, backend, use_ka; ch2 = ch2, B0_arr = B0_arr)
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
When `B0_arr` is supplied, `SupersonicInflowBoundary` uses `B_tot = B_in + B0` and
`ExtrapolationOutflowBoundary` extrapolates `B_tot = B1 + B0` across the boundary.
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
    lat_mk = _gpu_lat(backend, lat_m)
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_mag_sweep!(g_src, grid, Qm, C_mag, backend, use_ka)
    else
        for (side, f) in ((1, bcs.faces[1]), (2, bcs.faces[2]))
            if f isa SupersonicInflowBoundary
                _apply_face_mag_bc!(
                    f, g_src, grid, lat_mk, 1, side, vc, backend, use_ka;
                    ch2 = ch2, u_shift = u_shift, B0_arr = B0_arr,
                )
            elseif f isa ExtrapolationOutflowBoundary
                _apply_face_mag_bc!(f, g_src, grid, lat_mk, 1, side, vc, backend, use_ka; ch2 = ch2, B0_arr = B0_arr)
            else
                _apply_face_mag_bc!(f, g_src, grid, lat_mk, 1, side, vc, backend, use_ka)
            end
        end
    end
    if use_ka
        _sync_cpu_ka!(backend)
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
    lat_mk = _gpu_lat(backend, lat_m)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_mag_sweep!(
            g_src, grid, Qm, C_mag, backend, use_ka; per_x = per_x, per_y = per_y
        )
    end
    _apply_mag_wall_only!(bcs.faces[1], g_src, grid, lat_mk, 1, 1, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[2], g_src, grid, lat_mk, 1, 2, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[3], g_src, grid, lat_mk, 2, 1, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[4], g_src, grid, lat_mk, 2, 2, vc, backend, use_ka)
    _apply_mag_open_only!(bcs.faces[1], g_src, B0_arr, grid, lat_mk, 1, 1, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[2], g_src, B0_arr, grid, lat_mk, 1, 2, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[3], g_src, B0_arr, grid, lat_mk, 2, 1, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[4], g_src, B0_arr, grid, lat_mk, 2, 2, vc, backend, use_ka, ch2, u_shift)
    if use_ka
        _sync_cpu_ka!(backend)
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
    lat_mk = _gpu_lat(backend, lat_m)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_mag_sweep!(
            g_src, grid, Qm, C_mag, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z
        )
    end
    _apply_mag_wall_only!(bcs.faces[1], g_src, grid, lat_mk, 1, 1, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[2], g_src, grid, lat_mk, 1, 2, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[3], g_src, grid, lat_mk, 2, 1, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[4], g_src, grid, lat_mk, 2, 2, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[5], g_src, grid, lat_mk, 3, 1, vc, backend, use_ka)
    _apply_mag_wall_only!(bcs.faces[6], g_src, grid, lat_mk, 3, 2, vc, backend, use_ka)
    _apply_mag_open_only!(bcs.faces[1], g_src, B0_arr, grid, lat_mk, 1, 1, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[2], g_src, B0_arr, grid, lat_mk, 1, 2, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[3], g_src, B0_arr, grid, lat_mk, 2, 1, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[4], g_src, B0_arr, grid, lat_mk, 2, 2, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[5], g_src, B0_arr, grid, lat_mk, 3, 1, vc, backend, use_ka, ch2, u_shift)
    _apply_mag_open_only!(bcs.faces[6], g_src, B0_arr, grid, lat_mk, 3, 2, vc, backend, use_ka, ch2, u_shift)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end
