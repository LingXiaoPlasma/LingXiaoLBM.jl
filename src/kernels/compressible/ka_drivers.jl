# ------------------------------------------------------------------------------
# KernelAbstractions (KA) GPU/CPU parity drivers
# ------------------------------------------------------------------------------
@inline _offset_ci(I::CartesianIndex{1}, h::Int) = @inbounds CartesianIndex(I[1] + h)
@inline _offset_ci(I::CartesianIndex{2}, h::Int) = @inbounds CartesianIndex(I[1] + h, I[2] + h)
@inline _offset_ci(I::CartesianIndex{3}, h::Int) = @inbounds CartesianIndex(I[1] + h, I[2] + h, I[3] + h)

@kernel function _compressible_pull_moments_kernel!(
        f_dst,
        @Const(f_src),
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        h_dst,
        @Const(h_src),
        g_dst,
        g_src,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        @Const(B0_arr),
        psi_arr,
        floor_hits,
        halo::Int,
        origin::NTuple{D, FT},
        dx::FT,
        t::FT,
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        @Const(solid_mask),
    ) where {D, Q, Qt, Qm, C, FT}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_pull_moments_all!(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, g_dst, g_src,
        rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, psi_arr, floor_hits,
        I, lat, lat_t, lat_m, cparams, forcing, vc, solid_mask, origin, dx, halo, t,
    )
end

@kernel function _compressible_collide_kernel!(
        f_out,
        f_in,
        phi1_out,
        phi1_in,
        phi2_out,
        phi2_in,
        h_out,
        h_in,
        g_out,
        g_in,
        @Const(rho_arr),
        @Const(u_arr),
        @Const(p_arr),
        @Const(T_arr),
        @Const(B_arr),
        @Const(B0_arr),
        @Const(psi_arr),
        sensor_arr,
        filt_arr,
        halo::Int,
        origin::NTuple{D, FT},
        dx::FT,
        t::FT,
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        @Const(solid_mask),
    ) where {D, Q, Qt, Qm, C, FT}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_collide_all!(
        f_out, f_in, phi1_out, phi1_in, phi2_out, phi2_in, h_out, h_in, g_out, g_in,
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, filt_arr,
        I, lat, lat_t, lat_m, cparams, coll, forcing, les, vc, solid_mask,
        origin, dx, halo, t,
    )
end

@kernel function _compressible_stabilize_kernel!(
        f_dst,
        @Const(f_src),
        h_dst,
        @Const(h_src),
        @Const(sensor_arr),
        halo::Int,
        ir_bounds::NTuple{D, Tuple{Int, Int}},
        vq::Val{Q},
        cparams::CompressibleParams{D, C, FT},
        @Const(solid_mask),
    ) where {D, Q, C, FT}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_stabilize!(f_dst, f_src, h_dst, h_src, sensor_arr, I, ir_bounds, vq, cparams, solid_mask)
end

@kernel function _compressible_filter_kernel!(
        f_dst,
        @Const(f_src),
        phi1_dst,
        @Const(phi1_src),
        phi2_dst,
        @Const(phi2_src),
        h_dst,
        @Const(h_src),
        g_dst,
        @Const(g_src),
        @Const(filt_arr),
        halo::Int,
        ir_bounds::NTuple{D, Tuple{Int, Int}},
        vq::Val{Q},
        vqt::Val{Qt},
        vqm::Val{Qm},
        vc::Val{C},
        cparams::CompressibleParams{D, C, FT},
        @Const(solid_mask),
    ) where {D, Q, Qt, Qm, C, FT}
    I_int = @index(Global, Cartesian)
    I = _offset_ci(I_int, halo)
    _cell_filter!(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src,
        h_dst, h_src, g_dst, g_src, filt_arr,
        I, ir_bounds, vq, vqt, vqm, vc, cparams, solid_mask,
    )
end

function compressible_pull_moments_ka!(
        backend,
        f_dst,
        f_src,
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        h_dst,
        h_src,
        g_dst,
        g_src,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        B0_arr,
        psi_arr,
        floor_hits,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, C, FT}
    k = _compressible_pull_moments_kernel!(backend)
    k(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, g_dst, g_src,
        rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, psi_arr, floor_hits,
        grid.halo, grid.origin, grid.dx, t, lat, lat_t, lat_m, cparams, forcing, vc, solid_mask;
        ndrange = grid.N,
    )
    synchronize(backend)
    return nothing
end

function compressible_collide_ka!(
        backend,
        f_out,
        f_in,
        phi1_out,
        phi1_in,
        phi2_out,
        phi2_in,
        h_out,
        h_in,
        g_out,
        g_in,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        B_arr,
        B0_arr,
        psi_arr,
        sensor_arr,
        filt_arr,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, C, FT}
    k = _compressible_collide_kernel!(backend)
    k(
        f_out, f_in, phi1_out, phi1_in, phi2_out, phi2_in, h_out, h_in, g_out, g_in,
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, filt_arr,
        grid.halo, grid.origin, grid.dx, t, lat, lat_t, lat_m, cparams, coll, forcing, les, vc, solid_mask;
        ndrange = grid.N,
    )
    synchronize(backend)
    return nothing
end

function compressible_collide_ka!(
        backend,
        f_out,
        f_in,
        phi1_dst,
        phi2_dst,
        h_out,
        h_in,
        g_dst,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        B_arr,
        B0_arr,
        psi_arr,
        sensor_arr,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, C, FT}
    return compressible_collide_ka!(
        backend, f_out, f_in, phi1_dst, phi1_dst, phi2_dst, phi2_dst, h_out, h_in, g_dst, g_dst,
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, nothing,
        grid, lat, lat_t, lat_m, cparams, coll, forcing, les, vc, solid_mask; t = t,
    )
end

function compressible_collide_ka!(
        backend,
        f_dst,
        phi1_dst,
        phi2_dst,
        h_dst,
        g_dst,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        B_arr,
        B0_arr,
        psi_arr,
        sensor_arr,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, C, FT}
    return compressible_collide_ka!(
        backend, f_dst, f_dst, phi1_dst, phi1_dst, phi2_dst, phi2_dst, h_dst, h_dst, g_dst, g_dst,
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, nothing,
        grid, lat, lat_t, lat_m, cparams, coll, forcing, les, vc, solid_mask; t = t,
    )
end

function compressible_stabilize_ka!(
        backend,
        f_dst,
        f_src,
        h_dst,
        h_src,
        sensor_arr,
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{D, Tuple{Int, Int}}} = nothing,
    ) where {D, Q, C, FT}
    ir_b = ir_bounds_override === nothing ?
        ntuple(d -> (first(interior_range(grid, d)), last(interior_range(grid, d))), Val(D)) :
        ir_bounds_override
    k = _compressible_stabilize_kernel!(backend)
    k(f_dst, f_src, h_dst, h_src, sensor_arr, grid.halo, ir_b, Val(Q), cparams, solid_mask; ndrange = grid.N)
    synchronize(backend)
    return nothing
end

function compressible_filter_ka!(
        backend,
        f_dst,
        f_src,
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        h_dst,
        h_src,
        g_dst,
        g_src,
        filt_arr,
        grid::UniformGrid{D, FT},
        ::VelocitySet{D, Q, FT},
        ::VelocitySet{D, Qt, FT},
        ::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT},
        ::Val{C},
        solid_mask = nothing;
        ir_bounds_override::Union{Nothing, NTuple{D, Tuple{Int, Int}}} = nothing,
    ) where {D, Q, Qt, Qm, C, FT}
    ir_b = ir_bounds_override === nothing ?
        ntuple(d -> (first(interior_range(grid, d)), last(interior_range(grid, d))), Val(D)) :
        ir_bounds_override
    k = _compressible_filter_kernel!(backend)
    k(
        f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src,
        h_dst, h_src, g_dst, g_src, filt_arr,
        grid.halo, ir_b, Val(Q), Val(Qt), Val(Qm), Val(C), cparams, solid_mask; ndrange = grid.N,
    )
    synchronize(backend)
    return nothing
end
