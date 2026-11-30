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
        origin::NTuple{D, FT},
        dx::FT,
        t::FT,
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
        psi_arr,
        tau_psi::FT,
        glm_ch2::FT,
        d_psi_half::FT,
        vglm::Val{HasGLM},
    ) where {D, Q, Qt, Qm, FT, C, HasMHD, SplitB0, HasGLM}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_pull_collide_mhd!(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
        rho_arr, u_arr, p_arr, B_arr, B0_arr, I,
        lat, lat_t, lat_m, coll, tau_g, inv_mu0, forcing, scheme, les,
        vc, vmhd, vsplit, solid_mask, zero(FT), psi_arr, tau_psi, glm_ch2, d_psi_half, vglm,
        origin, dx, halo, t,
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
        origin::NTuple{D, FT},
        dx::FT,
        t::FT,
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        vmhd::Val{HasMHD},
        @Const(solid_mask),
        psi_arr,
        d_psi_half::FT,
        vglm::Val{HasGLM},
    ) where {D, Q, Qt, Qm, FT, C, HasMHD, HasGLM}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_hrr_pull_moments_mhd!(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
        rho_arr, u_arr, p_arr, B_arr, I,
        lat, lat_t, lat_m, forcing, vc, vmhd, solid_mask, psi_arr, d_psi_half, vglm,
        origin, dx, halo, t,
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
        origin::NTuple{D, FT},
        dx::FT,
        t::FT,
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
        psi_arr,
        tau_psi::FT,
        glm_ch2::FT,
        d_psi_half::FT,
        vglm::Val{HasGLM},
    ) where {D, Q, Qt, Qm, FT, C, HasMHD, SplitB0, HasGLM}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_hrr_collide_mhd!(
        f_dst, phi1_dst, phi2_dst, g_dst, rho_arr, u_arr, p_arr, B_arr, B0_arr, grad_u, I,
        lat, lat_t, lat_m, coll, tau_g, inv_mu0, forcing, scheme, les,
        vc, vmhd, vsplit, solid_mask, hall_di, psi_arr, tau_psi, glm_ch2, d_psi_half, vglm,
        origin, dx, halo, t,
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
        psi_arr = nothing,
        tau_psi::FT = one(FT),
        glm_ch2::FT = lat_m.cs2,
        d_psi_half::FT = one(FT),
        vglm::Val{HasGLM} = Val(false);
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, FT, C, HasMHD, SplitB0, HasGLM}
    k = _mhd_pull_collide_kernel!(backend)
    k(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
        rho_arr, u_arr, p_arr, B_arr, B0_arr, grid.halo, grid.origin, grid.dx, t,
        lat, lat_t, lat_m, coll, tau_g, inv_mu0, forcing, scheme, les,
        vc, vmhd, vsplit, solid_mask, psi_arr, tau_psi, glm_ch2, d_psi_half, vglm;
        ndrange = grid.N,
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
        psi_arr = nothing,
        d_psi_half::FT = one(FT),
        vglm::Val{HasGLM} = Val(false);
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, FT, C, HasMHD, HasGLM}
    k = _hrr_pull_moments_mhd_kernel!(backend)
    k(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
        rho_arr, u_arr, p_arr, B_arr, grid.halo, grid.origin, grid.dx, t,
        lat, lat_t, lat_m, forcing, vc, vmhd, solid_mask, psi_arr, d_psi_half, vglm;
        ndrange = grid.N,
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
        psi_arr = nothing,
        tau_psi::FT = one(FT),
        glm_ch2::FT = lat_m.cs2,
        d_psi_half::FT = one(FT),
        vglm::Val{HasGLM} = Val(false);
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, FT, C, HasMHD, SplitB0, HasGLM}
    k = _hrr_collide_mhd_kernel!(backend)
    k(
        f_dst, phi1_dst, phi2_dst, g_dst, rho_arr, u_arr, p_arr, B_arr, B0_arr, grad_u,
        grid.halo, grid.origin, grid.dx, t, lat, lat_t, lat_m, coll, tau_g, inv_mu0, forcing, scheme, les,
        vc, vmhd, vsplit, solid_mask, hall_di, psi_arr, tau_psi, glm_ch2, d_psi_half, vglm;
        ndrange = grid.N,
    )
    synchronize(backend)
    return nothing
end

end # module KernelsMHDKA
