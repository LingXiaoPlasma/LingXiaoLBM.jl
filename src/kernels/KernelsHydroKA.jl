module KernelsHydroKA

using KernelAbstractions: @Const, @index, @kernel, synchronize
using ..Collisions: AbstractCollisionModel
using ..Forcing: AbstractForcing, AbstractForcingScheme
using ..Grids: UniformGrid
using ..KernelsHydroCPU:
    _cell_fd_grad_u!,
    _cell_hrr_collide_hydro!,
    _cell_hrr_pull_moments_hydro!,
    _cell_pull_collide_hydro!
using ..Lattices: VelocitySet
using ..TurbulenceLES: AbstractTurbulenceModel

export step_hydro_ka!,
    hrr_pull_moments_hydro_ka!,
    compute_grad_u_ka!,
    hrr_collide_hydro_ka!

@inline function _offset_ci(I::CartesianIndex{1}, h::Int)
    return @inbounds CartesianIndex(I[1] + h)
end
@inline function _offset_ci(I::CartesianIndex{2}, h::Int)
    return @inbounds CartesianIndex(I[1] + h, I[2] + h)
end
@inline function _offset_ci(I::CartesianIndex{3}, h::Int)
    return @inbounds CartesianIndex(I[1] + h, I[2] + h, I[3] + h)
end

@kernel function _hydro_pull_collide_kernel!(
        f_dst,
        @Const(f_src),
        rho_arr,
        u_arr,
        p_arr,
        halo::Int,
        origin::NTuple{D, FT},
        dx::FT,
        t::FT,
        lat::VelocitySet{D, Q, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        ::Val{C},
        @Const(solid_mask),
    ) where {D, Q, FT, C}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_pull_collide_hydro!(
        f_dst, f_src, rho_arr, u_arr, p_arr, I, lat, coll, forcing, scheme, les, Val(C), solid_mask,
        origin, dx, halo, t,
    )
end

@kernel function _hrr_pull_moments_kernel!(
        f_dst,
        @Const(f_src),
        rho_arr,
        u_arr,
        p_arr,
        halo::Int,
        origin::NTuple{D, FT},
        dx::FT,
        t::FT,
        lat::VelocitySet{D, Q, FT},
        forcing::AbstractForcing,
        ::Val{C},
        @Const(solid_mask),
    ) where {D, Q, FT, C}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_hrr_pull_moments_hydro!(
        f_dst, f_src, rho_arr, u_arr, p_arr, I, lat, forcing, Val(C), solid_mask,
        origin, dx, halo, t,
    )
end

@kernel function _fd_grad_u_kernel!(
        grad_u, @Const(u_arr), halo::Int, vc::Val{C}, @Const(solid_mask)
    ) where {C}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_fd_grad_u!(grad_u, u_arr, I, vc, solid_mask)
end

@kernel function _hrr_collide_kernel!(
        f_dst,
        @Const(rho_arr),
        @Const(u_arr),
        @Const(p_arr),
        @Const(grad_u),
        halo::Int,
        origin::NTuple{D, FT},
        dx::FT,
        t::FT,
        lat::VelocitySet{D, Q, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        ::Val{C},
        @Const(solid_mask),
    ) where {D, Q, FT, C}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_hrr_collide_hydro!(
        f_dst, rho_arr, u_arr, p_arr, grad_u, I, lat, coll, forcing, scheme, les, Val(C), solid_mask,
        origin, dx, halo, t,
    )
end

function step_hydro_ka!(
        backend,
        f_dst,
        f_src,
        rho_arr,
        u_arr,
        p_arr,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        ::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {D, Q, FT, C}
    k = _hydro_pull_collide_kernel!(backend)
    k(
        f_dst, f_src, rho_arr, u_arr, p_arr, grid.halo, grid.origin, grid.dx, t,
        lat, coll, forcing, scheme, les, Val(C), solid_mask;
        ndrange = grid.N,
    )
    synchronize(backend)
    return nothing
end

function hrr_pull_moments_hydro_ka!(
        backend,
        f_dst,
        f_src,
        rho_arr,
        u_arr,
        p_arr,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        forcing::AbstractForcing,
        ::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {D, Q, FT, C}
    k = _hrr_pull_moments_kernel!(backend)
    k(
        f_dst, f_src, rho_arr, u_arr, p_arr, grid.halo, grid.origin, grid.dx, t,
        lat, forcing, Val(C), solid_mask; ndrange = grid.N,
    )
    synchronize(backend)
    return nothing
end

function compute_grad_u_ka!(
        backend, grad_u, u_arr, grid::UniformGrid{D, FT}, vc::Val{C}, solid_mask = nothing
    ) where {D, FT, C}
    k = _fd_grad_u_kernel!(backend)
    k(grad_u, u_arr, grid.halo, vc, solid_mask; ndrange = grid.N)
    synchronize(backend)
    return nothing
end

function hrr_collide_hydro_ka!(
        backend,
        f_dst,
        rho_arr,
        u_arr,
        p_arr,
        grad_u,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        ::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {D, Q, FT, C}
    k = _hrr_collide_kernel!(backend)
    k(
        f_dst, rho_arr, u_arr, p_arr, grad_u, grid.halo, grid.origin, grid.dx, t,
        lat, coll, forcing, scheme, les, Val(C), solid_mask;
        ndrange = grid.N,
    )
    synchronize(backend)
    return nothing
end

end # module KernelsHydroKA
