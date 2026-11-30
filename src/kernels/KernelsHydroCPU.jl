module KernelsHydroCPU

using StaticArrays: SMatrix, SVector
using ..Collisions: AbstractCollisionModel, collide_cell
using ..Forcing:
    AbstractForcing,
    AbstractForcingScheme,
    _forcing_array,
    _forcing_proxy,
    _reconstruct_forcing,
    _resolve_force
using ..Grids: UniformGrid, interior_range
using ..Lattices: VelocitySet
using ..Moments: extract_hydro_moments
using ..TimerUtils: @_cpu_batch
using ..TurbulenceLES: AbstractTurbulenceModel

export _pull_pop,
    _read_at,
    _read_pop,
    _write_pop!,
    _write_pop_at!,
    _read_scalar,
    _write_scalar!,
    _read_vec,
    _write_vec!,
    _write_vec_at!,
    _read_grad_u,
    _write_grad_u!,
    _fd_grad_u,
    _cell_pull_collide_hydro!,
    _cell_hrr_pull_moments_hydro!,
    _cell_fd_grad_u!,
    _cell_hrr_collide_hydro!,
    step_hydro_cpu!,
    hrr_pull_moments_hydro_cpu!,
    compute_grad_u_cpu!,
    hrr_collide_hydro_cpu!

# ------------------------------------------------------------------------------
# Unified D ∈ {1, 2, 3} SoA cell accessors
# ------------------------------------------------------------------------------
@inline _pull_at(src, lat::VelocitySet{1}, I::CartesianIndex{1}, i::Int) =
    @inbounds src[I[1] - lat.c[1, i], i]
@inline _pull_at(src, lat::VelocitySet{2}, I::CartesianIndex{2}, i::Int) =
    @inbounds src[I[1] - lat.c[1, i], I[2] - lat.c[2, i], i]
@inline _pull_at(src, lat::VelocitySet{3}, I::CartesianIndex{3}, i::Int) =
    @inbounds src[I[1] - lat.c[1, i], I[2] - lat.c[2, i], I[3] - lat.c[3, i], i]

@inline function _pull_pop(src, lat::VelocitySet{D, Q, FT}, I::CartesianIndex{D}) where {D, Q, FT}
    return SVector{Q, FT}(ntuple(@inline(i -> _pull_at(src, lat, I, i)), Val(Q)))
end

@inline _read_at(arr, I::CartesianIndex{1}, i::Int) = @inbounds arr[I[1], i]
@inline _read_at(arr, I::CartesianIndex{2}, i::Int) = @inbounds arr[I[1], I[2], i]
@inline _read_at(arr, I::CartesianIndex{3}, i::Int) = @inbounds arr[I[1], I[2], I[3], i]

@inline function _read_pop(arr, I::CartesianIndex{D}, ::Val{Q}, ::Type{FT}) where {D, Q, FT}
    return SVector{Q, FT}(ntuple(@inline(i -> _read_at(arr, I, i)), Val(Q)))
end

@inline function _write_pop!(dst, I::CartesianIndex{1}, v::SVector{Q}) where {Q}
    @inbounds for i in 1:Q
        dst[I[1], i] = v[i]
    end
    return nothing
end

@inline function _write_pop!(dst, I::CartesianIndex{2}, v::SVector{Q}) where {Q}
    @inbounds for i in 1:Q
        dst[I[1], I[2], i] = v[i]
    end
    return nothing
end

@inline function _write_pop!(dst, I::CartesianIndex{3}, v::SVector{Q}) where {Q}
    @inbounds for i in 1:Q
        dst[I[1], I[2], I[3], i] = v[i]
    end
    return nothing
end

@inline _write_pop_at!(dst, I::CartesianIndex{1}, i::Int, v) = (@inbounds dst[I[1], i] = v; nothing)
@inline _write_pop_at!(dst, I::CartesianIndex{2}, i::Int, v) = (@inbounds dst[I[1], I[2], i] = v; nothing)
@inline _write_pop_at!(dst, I::CartesianIndex{3}, i::Int, v) = (@inbounds dst[I[1], I[2], I[3], i] = v; nothing)

@inline _read_scalar(arr, I::CartesianIndex{1}) = @inbounds arr[I[1]]
@inline _read_scalar(arr, I::CartesianIndex{2}) = @inbounds arr[I[1], I[2]]
@inline _read_scalar(arr, I::CartesianIndex{3}) = @inbounds arr[I[1], I[2], I[3]]

@inline _write_scalar!(arr, I::CartesianIndex{1}, v) = (@inbounds arr[I[1]] = v; nothing)
@inline _write_scalar!(arr, I::CartesianIndex{2}, v) = (@inbounds arr[I[1], I[2]] = v; nothing)
@inline _write_scalar!(arr, I::CartesianIndex{3}, v) = (@inbounds arr[I[1], I[2], I[3]] = v; nothing)

@inline function _read_vec(arr, I::CartesianIndex{1}, ::Val{C}, ::Type{FT}) where {C, FT}
    return SVector{C, FT}(ntuple(@inline(a -> @inbounds(arr[I[1], a])), Val(C)))
end

@inline function _read_vec(arr, I::CartesianIndex{2}, ::Val{C}, ::Type{FT}) where {C, FT}
    return SVector{C, FT}(ntuple(@inline(a -> @inbounds(arr[I[1], I[2], a])), Val(C)))
end

@inline function _read_vec(arr, I::CartesianIndex{3}, ::Val{C}, ::Type{FT}) where {C, FT}
    return SVector{C, FT}(ntuple(@inline(a -> @inbounds(arr[I[1], I[2], I[3], a])), Val(C)))
end

@inline function _write_vec!(arr, I::CartesianIndex{1}, v::SVector{C}) where {C}
    @inbounds for a in 1:C
        arr[I[1], a] = v[a]
    end
    return nothing
end

@inline function _write_vec!(arr, I::CartesianIndex{2}, v::SVector{C}) where {C}
    @inbounds for a in 1:C
        arr[I[1], I[2], a] = v[a]
    end
    return nothing
end

@inline function _write_vec!(arr, I::CartesianIndex{3}, v::SVector{C}) where {C}
    @inbounds for a in 1:C
        arr[I[1], I[2], I[3], a] = v[a]
    end
    return nothing
end

@inline _write_vec_at!(arr, I::CartesianIndex{1}, a::Int, v) = (@inbounds arr[I[1], a] = v; nothing)
@inline _write_vec_at!(arr, I::CartesianIndex{2}, a::Int, v) = (@inbounds arr[I[1], I[2], a] = v; nothing)
@inline _write_vec_at!(arr, I::CartesianIndex{3}, a::Int, v) = (@inbounds arr[I[1], I[2], I[3], a] = v; nothing)

@inline function _write_inplane_vec!(arr, I::CartesianIndex{1}, v::SVector{1})
    @inbounds arr[I[1], 1] = v[1]
    return nothing
end

@inline function _write_inplane_vec!(arr, I::CartesianIndex{2}, v::SVector{2})
    @inbounds begin
        arr[I[1], I[2], 1] = v[1]
        arr[I[1], I[2], 2] = v[2]
    end
    return nothing
end

@inline function _write_inplane_vec!(arr, I::CartesianIndex{3}, v::SVector{3})
    @inbounds begin
        arr[I[1], I[2], I[3], 1] = v[1]
        arr[I[1], I[2], I[3], 2] = v[2]
        arr[I[1], I[2], I[3], 3] = v[3]
    end
    return nothing
end

@inline function _read_grad_u(
        grad_u, I::CartesianIndex{1}, ::Val{1}, ::Val{C}, ::Type{FT}
    ) where {C, FT}
    return SMatrix{1, C, FT, C}(ntuple(@inline(b -> @inbounds(grad_u[I[1], 1, b])), Val(C)))
end

@inline function _read_grad_u(
        grad_u, I::CartesianIndex{2}, ::Val{2}, ::Val{C}, ::Type{FT}
    ) where {C, FT}
    return SMatrix{2, C, FT, 2 * C}(
        ntuple(
            (
                @inline function (idx)

                    α = mod1(idx, 2)
                    β = fld1(idx, 2)
                    return @inbounds grad_u[I[1], I[2], α, β]

                end
            ), Val(2 * C)
        ),
    )
end

@inline function _read_grad_u(
        grad_u, I::CartesianIndex{3}, ::Val{3}, ::Val{C}, ::Type{FT}
    ) where {C, FT}
    return SMatrix{3, C, FT, 3 * C}(
        ntuple(
            (
                @inline function (idx)

                    α = mod1(idx, 3)
                    β = fld1(idx, 3)
                    return @inbounds grad_u[I[1], I[2], I[3], α, β]

                end
            ), Val(3 * C)
        ),
    )
end

@inline function _write_grad_u!(
        grad_u, I::CartesianIndex{1}, g::SMatrix{1, C, FT}
    ) where {C, FT}
    @inbounds for b in 1:C
        grad_u[I[1], 1, b] = g[1, b]
    end
    return nothing
end

@inline function _write_grad_u!(
        grad_u, I::CartesianIndex{2}, g::SMatrix{2, C, FT}
    ) where {C, FT}
    @inbounds for b in 1:C, a in 1:2
        grad_u[I[1], I[2], a, b] = g[a, b]
    end
    return nothing
end

@inline function _write_grad_u!(
        grad_u, I::CartesianIndex{3}, g::SMatrix{3, C, FT}
    ) where {C, FT}
    @inbounds for b in 1:C, a in 1:3
        grad_u[I[1], I[2], I[3], a, b] = g[a, b]
    end
    return nothing
end

@inline function _fd_grad_u(u, I::CartesianIndex{1}, ::Val{C}, ::Type{FT}) where {C, FT}
    ix = I[1]
    return SMatrix{1, C, FT, C}(
        ntuple(@inline(b -> FT(0.5) * @inbounds(u[ix + 1, b] - u[ix - 1, b])), Val(C)),
    )
end

@inline function _fd_grad_u(u, I::CartesianIndex{2}, ::Val{C}, ::Type{FT}) where {C, FT}
    ix, iy = I[1], I[2]
    return SMatrix{2, C, FT, 2 * C}(
        ntuple(
            (
                @inline function (idx)

                    α = mod1(idx, 2)
                    β = fld1(idx, 2)
                    return if α == 1
                        FT(0.5) * @inbounds(u[ix + 1, iy, β] - u[ix - 1, iy, β])
                    else
                        FT(0.5) * @inbounds(u[ix, iy + 1, β] - u[ix, iy - 1, β])
                    end

                end
            ), Val(2 * C)
        ),
    )
end

@inline function _fd_grad_u(u, I::CartesianIndex{3}, ::Val{C}, ::Type{FT}) where {C, FT}
    ix, iy, iz = I[1], I[2], I[3]
    return SMatrix{3, C, FT, 3 * C}(
        ntuple(
            (
                @inline function (idx)

                    α = mod1(idx, 3)
                    β = fld1(idx, 3)
                    return if α == 1
                        FT(0.5) * @inbounds(u[ix + 1, iy, iz, β] - u[ix - 1, iy, iz, β])
                    elseif α == 2
                        FT(0.5) * @inbounds(u[ix, iy + 1, iz, β] - u[ix, iy - 1, iz, β])
                    else
                        FT(0.5) * @inbounds(u[ix, iy, iz + 1, β] - u[ix, iy, iz - 1, β])
                    end

                end
            ), Val(3 * C)
        ),
    )
end

# ------------------------------------------------------------------------------
# Shared per-cell kernels (used by both CPU Polyester and KernelAbstractions)
# ------------------------------------------------------------------------------
@inline function _cell_pull_collide_hydro!(
        f_dst,
        f_src,
        rho_arr,
        u_arr,
        p_arr,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        ::Val{C},
        solid_mask = nothing,
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Q, C, FT}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    f_loc = _pull_pop(f_src, lat, I)
    F_vec = _resolve_force(
        forcing, I, origin, dx, halo, sum(f_loc), _read_vec(u_arr, I, Val(C), FT),
        zero(SVector{C, FT}), t, Val(C), FT,
    )
    rho, u_in = extract_hydro_moments(lat, f_loc, F_vec, forcing)
    p = rho * lat.cs2

    _write_scalar!(rho_arr, I, rho)
    _write_scalar!(p_arr, I, p)
    _write_inplane_vec!(u_arr, I, u_in)

    u_full = SVector{C, FT}(ntuple(@inline(a -> a <= D ? @inbounds(u_in[a]) : zero(FT)), Val(C)))
    z_vec = zero(SVector{C, FT})
    z_grad = zero(SMatrix{D, C, FT})
    f_star = collide_cell(
        coll,
        lat,
        f_loc,
        rho,
        u_full,
        p,
        z_vec,
        z_vec,
        one(FT),
        F_vec,
        forcing,
        scheme,
        les,
        z_grad,
        Val(false),
        Val(false),
    )
    _write_pop!(f_dst, I, f_star)
    return nothing
end

@inline function _cell_hrr_pull_moments_hydro!(
        f_dst,
        f_src,
        rho_arr,
        u_arr,
        p_arr,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        forcing::AbstractForcing,
        ::Val{C},
        solid_mask = nothing,
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Q, C, FT}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    f_loc = _pull_pop(f_src, lat, I)
    _write_pop!(f_dst, I, f_loc)
    F_vec = _resolve_force(
        forcing, I, origin, dx, halo, sum(f_loc), _read_vec(u_arr, I, Val(C), FT),
        zero(SVector{C, FT}), t, Val(C), FT,
    )
    rho, u_in = extract_hydro_moments(lat, f_loc, F_vec, forcing)
    _write_scalar!(rho_arr, I, rho)
    _write_scalar!(p_arr, I, rho * lat.cs2)
    _write_inplane_vec!(u_arr, I, u_in)
    return nothing
end

@inline function _cell_fd_grad_u!(grad_u, u_arr, I::CartesianIndex{D}, vc::Val{C}, solid_mask = nothing) where {D, C}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    FT = eltype(u_arr)
    g = _fd_grad_u(u_arr, I, vc, FT)
    _write_grad_u!(grad_u, I, g)
    return nothing
end

@inline function _cell_hrr_collide_hydro!(
        f_dst,
        rho_arr,
        u_arr,
        p_arr,
        grad_u,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        ::Val{C},
        solid_mask = nothing,
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Q, C, FT}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    f_loc = _read_pop(f_dst, I, Val(Q), FT)
    rho = _read_scalar(rho_arr, I)
    u_full = _read_vec(u_arr, I, Val(C), FT)
    p = _read_scalar(p_arr, I)
    g_u = grad_u === nothing ? _fd_grad_u(u_arr, I, Val(C), FT) : _read_grad_u(grad_u, I, Val(D), Val(C), FT)
    F_vec = _resolve_force(forcing, I, origin, dx, halo, rho, u_full, zero(SVector{C, FT}), t, Val(C), FT)
    z_vec = zero(SVector{C, FT})

    f_star = collide_cell(
        coll,
        lat,
        f_loc,
        rho,
        u_full,
        p,
        z_vec,
        z_vec,
        one(FT),
        F_vec,
        forcing,
        scheme,
        les,
        g_u,
        Val(false),
        Val(false),
    )
    _write_pop!(f_dst, I, f_star)
    return nothing
end

# ------------------------------------------------------------------------------
# Native Polyester CPU drivers (D ∈ {1, 2, 3}, 0 B heap allocation)
# Note: Never reference `Val(C)` directly inside `@_cpu_batch` (pass `vc::Val{C}`).
# ------------------------------------------------------------------------------
function step_hydro_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, FT, C}
    xr = interior_range(grid, 1)
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, rho_arr, u_arr, p_arr, solid_mask, F_arr)
    cfg = (lat, coll, f_proxy, scheme, les, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for ix in xr
        _cell_pull_collide_hydro!(
            bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], CartesianIndex(ix),
            cfg[1], cfg[2], _reconstruct_forcing(cfg[3], bufs[7]), cfg[4], cfg[5], vc,
            bufs[6], cfg[6], cfg[7], cfg[8], cfg[9],
        )
    end
    return nothing
end

function step_hydro_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, FT, C}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, rho_arr, u_arr, p_arr, solid_mask, F_arr)
    cfg = (lat, coll, f_proxy, scheme, les, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for iy in yr
        f_eff = _reconstruct_forcing(cfg[3], bufs[7])
        for ix in xr
            _cell_pull_collide_hydro!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], CartesianIndex(ix, iy),
                cfg[1], cfg[2], f_eff, cfg[4], cfg[5], vc,
                bufs[6], cfg[6], cfg[7], cfg[8], cfg[9],
            )
        end
    end
    return nothing
end

function step_hydro_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, FT, C}
    xr = interior_range(grid, 1)
    Ny = grid.N[2]
    Nz = grid.N[3]
    h = grid.halo
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, rho_arr, u_arr, p_arr, solid_mask, F_arr)
    cfg = (lat, coll, f_proxy, scheme, les, grid.origin, grid.dx, h, t)
    @_cpu_batch for lin_yz in 1:(Ny * Nz)
        f_eff = _reconstruct_forcing(cfg[3], bufs[7])
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            _cell_pull_collide_hydro!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], CartesianIndex(ix, iy, iz),
                cfg[1], cfg[2], f_eff, cfg[4], cfg[5], vc,
                bufs[6], cfg[6], cfg[7], cfg[8], cfg[9],
            )
        end
    end
    return nothing
end

function hrr_pull_moments_hydro_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, FT, C}
    xr = interior_range(grid, 1)
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, rho_arr, u_arr, p_arr, solid_mask, F_arr)
    cfg = (lat, f_proxy, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for ix in xr
        _cell_hrr_pull_moments_hydro!(
            bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], CartesianIndex(ix),
            cfg[1], _reconstruct_forcing(cfg[2], bufs[7]), vc, bufs[6], cfg[3], cfg[4], cfg[5], cfg[6],
        )
    end
    return nothing
end

function hrr_pull_moments_hydro_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, FT, C}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, rho_arr, u_arr, p_arr, solid_mask, F_arr)
    cfg = (lat, f_proxy, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for iy in yr
        f_eff = _reconstruct_forcing(cfg[2], bufs[7])
        for ix in xr
            _cell_hrr_pull_moments_hydro!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], CartesianIndex(ix, iy),
                cfg[1], f_eff, vc, bufs[6], cfg[3], cfg[4], cfg[5], cfg[6],
            )
        end
    end
    return nothing
end

function hrr_pull_moments_hydro_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, FT, C}
    xr = interior_range(grid, 1)
    Ny = grid.N[2]
    Nz = grid.N[3]
    h = grid.halo
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, rho_arr, u_arr, p_arr, solid_mask, F_arr)
    cfg = (lat, f_proxy, grid.origin, grid.dx, h, t)
    @_cpu_batch for lin_yz in 1:(Ny * Nz)
        f_eff = _reconstruct_forcing(cfg[2], bufs[7])
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            _cell_hrr_pull_moments_hydro!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], CartesianIndex(ix, iy, iz),
                cfg[1], f_eff, vc, bufs[6], cfg[3], cfg[4], cfg[5], cfg[6],
            )
        end
    end
    return nothing
end

function compute_grad_u_cpu!(
        grad_u::Array{FT}, u_arr::Array{FT}, grid::UniformGrid{1, FT}, vc::Val{C}, solid_mask = nothing
    ) where {FT, C}
    xr = interior_range(grid, 1)
    @_cpu_batch for ix in xr
        _cell_fd_grad_u!(grad_u, u_arr, CartesianIndex(ix), vc, solid_mask)
    end
    return nothing
end

function compute_grad_u_cpu!(
        grad_u::Array{FT}, u_arr::Array{FT}, grid::UniformGrid{2, FT}, vc::Val{C}, solid_mask = nothing
    ) where {FT, C}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    @_cpu_batch for iy in yr
        for ix in xr
            _cell_fd_grad_u!(grad_u, u_arr, CartesianIndex(ix, iy), vc, solid_mask)
        end
    end
    return nothing
end

function compute_grad_u_cpu!(
        grad_u::Array{FT}, u_arr::Array{FT}, grid::UniformGrid{3, FT}, vc::Val{C}, solid_mask = nothing
    ) where {FT, C}
    xr = interior_range(grid, 1)
    Ny = grid.N[2]
    Nz = grid.N[3]
    h = grid.halo
    @_cpu_batch for lin_yz in 1:(Ny * Nz)
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            _cell_fd_grad_u!(grad_u, u_arr, CartesianIndex(ix, iy, iz), vc, solid_mask)
        end
    end
    return nothing
end

function hrr_collide_hydro_cpu!(
        f_dst::Array{FT},
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        grad_u::Array{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, FT, C}
    xr = interior_range(grid, 1)
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, rho_arr, u_arr, p_arr, grad_u, solid_mask, F_arr)
    cfg = (lat, coll, f_proxy, scheme, les, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for ix in xr
        _cell_hrr_collide_hydro!(
            bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], CartesianIndex(ix),
            cfg[1], cfg[2], _reconstruct_forcing(cfg[3], bufs[7]), cfg[4], cfg[5], vc,
            bufs[6], cfg[6], cfg[7], cfg[8], cfg[9],
        )
    end
    return nothing
end

function hrr_collide_hydro_cpu!(
        f_dst::Array{FT},
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        grad_u::Array{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, FT, C}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, rho_arr, u_arr, p_arr, grad_u, solid_mask, F_arr)
    cfg = (lat, coll, f_proxy, scheme, les, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for iy in yr
        f_eff = _reconstruct_forcing(cfg[3], bufs[7])
        for ix in xr
            _cell_hrr_collide_hydro!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], CartesianIndex(ix, iy),
                cfg[1], cfg[2], f_eff, cfg[4], cfg[5], vc,
                bufs[6], cfg[6], cfg[7], cfg[8], cfg[9],
            )
        end
    end
    return nothing
end

function hrr_collide_hydro_cpu!(
        f_dst::Array{FT},
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        grad_u::Array{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, FT, C}
    xr = interior_range(grid, 1)
    Ny = grid.N[2]
    Nz = grid.N[3]
    h = grid.halo
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, rho_arr, u_arr, p_arr, grad_u, solid_mask, F_arr)
    cfg = (lat, coll, f_proxy, scheme, les, grid.origin, grid.dx, h, t)
    @_cpu_batch for lin_yz in 1:(Ny * Nz)
        f_eff = _reconstruct_forcing(cfg[3], bufs[7])
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            _cell_hrr_collide_hydro!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], CartesianIndex(ix, iy, iz),
                cfg[1], cfg[2], f_eff, cfg[4], cfg[5], vc,
                bufs[6], cfg[6], cfg[7], cfg[8], cfg[9],
            )
        end
    end
    return nothing
end

end # module KernelsHydroCPU
