module KernelsMHDKA

using KernelAbstractions: @Const, @index, @kernel, synchronize
using ..Collisions: AbstractCollisionModel
using ..Forcing: AbstractForcing, AbstractForcingScheme
using ..Grids: UniformGrid
using ..KernelsMHDCPU:
    _cell_hrr_collide_mhd!,
    _cell_hrr_pull_moments_mhd!,
    _cell_pull_collide_mhd!
using ..Lattices: VelocitySet
using ..TurbulenceLES: AbstractTurbulenceModel

export step_mhd_ka!,
    hrr_pull_moments_mhd_ka!,
    hrr_collide_mhd_ka!

@inline _offset_ci(I::CartesianIndex{1}, h::Int) = @inbounds CartesianIndex(I[1] + h)
@inline _offset_ci(I::CartesianIndex{2}, h::Int) = @inbounds CartesianIndex(I[1] + h, I[2] + h)
@inline _offset_ci(I::CartesianIndex{3}, h::Int) = @inbounds CartesianIndex(I[1] + h, I[2] + h, I[3] + h)

@kernel function _mhd_pull_collide_kernel!(
        f_dst,
        @Const(f_src),
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        g_dst,
        g_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        @Const(B0_arr),
        halo::Int,
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        coll::AbstractCollisionModel{FT},
        tau_g::FT,
        inv_mu0::FT,
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
        @Const(solid_mask),
    ) where {D, Q, Qt, Qm, FT, C, HasMHD, SplitB0}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_pull_collide_mhd!(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
        rho_arr, u_arr, p_arr, B_arr, B0_arr, I,
        lat, lat_t, lat_m, coll, tau_g, inv_mu0, forcing, scheme, les,
        vc, vmhd, vsplit, solid_mask,
    )
end

@kernel function _hrr_pull_moments_mhd_kernel!(
        f_dst,
        @Const(f_src),
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        g_dst,
        g_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        halo::Int,
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        vmhd::Val{HasMHD},
        @Const(solid_mask),
    ) where {D, Q, Qt, Qm, FT, C, HasMHD}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_hrr_pull_moments_mhd!(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
        rho_arr, u_arr, p_arr, B_arr, I,
        lat, lat_t, lat_m, forcing, vc, vmhd, solid_mask,
    )
end

@kernel function _hrr_collide_mhd_kernel!(
        f_dst,
        phi1_dst,
        phi2_dst,
        g_dst,
        @Const(rho_arr),
        @Const(u_arr),
        @Const(p_arr),
        @Const(B_arr),
        @Const(B0_arr),
        @Const(grad_u),
        halo::Int,
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        coll::AbstractCollisionModel{FT},
        tau_g::FT,
        inv_mu0::FT,
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
        @Const(solid_mask),
        hall_di::FT,
    ) where {D, Q, Qt, Qm, FT, C, HasMHD, SplitB0}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_hrr_collide_mhd!(
        f_dst, phi1_dst, phi2_dst, g_dst, rho_arr, u_arr, p_arr, B_arr, B0_arr, grad_u, I,
        lat, lat_t, lat_m, coll, tau_g, inv_mu0, forcing, scheme, les,
        vc, vmhd, vsplit, solid_mask, hall_di,
    )
end

function step_mhd_ka!(
        backend,
        f_dst,
        f_src,
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        g_dst,
        g_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        coll::AbstractCollisionModel{FT},
        tau_g::FT,
        inv_mu0::FT,
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
        solid_mask = nothing,
    ) where {D, Q, Qt, Qm, FT, C, HasMHD, SplitB0}
    k = _mhd_pull_collide_kernel!(backend)
    k(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
        rho_arr, u_arr, p_arr, B_arr, B0_arr, grid.halo,
        lat, lat_t, lat_m, coll, tau_g, inv_mu0, forcing, scheme, les,
        vc, vmhd, vsplit, solid_mask; ndrange = grid.N,
    )
    synchronize(backend)
    return nothing
end

function hrr_pull_moments_mhd_ka!(
        backend,
        f_dst,
        f_src,
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        g_dst,
        g_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        vmhd::Val{HasMHD},
        solid_mask = nothing,
    ) where {D, Q, Qt, Qm, FT, C, HasMHD}
    k = _hrr_pull_moments_mhd_kernel!(backend)
    k(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
        rho_arr, u_arr, p_arr, B_arr, grid.halo,
        lat, lat_t, lat_m, forcing, vc, vmhd, solid_mask; ndrange = grid.N,
    )
    synchronize(backend)
    return nothing
end

function hrr_collide_mhd_ka!(
        backend,
        f_dst,
        phi1_dst,
        phi2_dst,
        g_dst,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        grad_u,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        coll::AbstractCollisionModel{FT},
        tau_g::FT,
        inv_mu0::FT,
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
        solid_mask = nothing,
        hall_di::FT = zero(FT),
    ) where {D, Q, Qt, Qm, FT, C, HasMHD, SplitB0}
    k = _hrr_collide_mhd_kernel!(backend)
    k(
        f_dst, phi1_dst, phi2_dst, g_dst, rho_arr, u_arr, p_arr, B_arr, B0_arr, grad_u,
        grid.halo, lat, lat_t, lat_m, coll, tau_g, inv_mu0, forcing, scheme, les,
        vc, vmhd, vsplit, solid_mask, hall_di; ndrange = grid.N,
    )
    synchronize(backend)
    return nothing
end

end # module KernelsMHDKA
