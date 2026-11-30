# ------------------------------------------------------------------------------
# CPU Polyester drivers (bundle args into stack tuples -> <= 6 captured vars -> 0 B!)
# ------------------------------------------------------------------------------
function compressible_pull_moments_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        h_dst::Array{FT},
        h_src::Array{FT},
        g_dst,
        g_src,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        E_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        floor_hits::Vector{Int},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        lat_t::VelocitySet{1, Qt, FT},
        lat_m::VelocitySet{1, Qm, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    xr = interior_range(grid, 1)
    if HasMHD && g_dst !== nothing && g_src !== nothing
        @_cpu_batch for ix in xr
            I = CartesianIndex(ix)
            if solid_mask === nothing || !@inbounds(solid_mask[I])
                _cell_pull_mag_only!(g_dst, g_src, B_arr, psi_arr, I, lat_m, cparams, vc)
            end
        end
    end
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, floor_hits, solid_mask, F_arr)
    cfg = (lat, lat_t, cparams, f_proxy, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for ix in xr
        I = CartesianIndex(ix)
        if bufs[17] === nothing || !@inbounds(bufs[17][I])
            _cell_pull_moments_hydro_energy!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
                bufs[9], bufs[10], bufs[11], bufs[12], bufs[13], bufs[14], bufs[15], bufs[16],
                I, cfg[1], cfg[2], cfg[3], _reconstruct_forcing(cfg[4], bufs[18]), vc,
                cfg[5], cfg[6], cfg[7], cfg[8],
            )
        end
    end
    return nothing
end

function compressible_pull_moments_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        h_dst::Array{FT},
        h_src::Array{FT},
        g_dst,
        g_src,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        E_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        floor_hits::Vector{Int},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        lat_t::VelocitySet{2, Qt, FT},
        lat_m::VelocitySet{2, Qm, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    if HasMHD && g_dst !== nothing && g_src !== nothing
        @_cpu_batch for iy in yr
            for ix in xr
                I = CartesianIndex(ix, iy)
                if solid_mask === nothing || !@inbounds(solid_mask[I])
                    _cell_pull_mag_only!(g_dst, g_src, B_arr, psi_arr, I, lat_m, cparams, vc)
                end
            end
        end
    end
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, floor_hits, solid_mask, F_arr)
    cfg = (lat, lat_t, cparams, f_proxy, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for iy in yr
        f_eff = _reconstruct_forcing(cfg[4], bufs[18])
        for ix in xr
            I = CartesianIndex(ix, iy)
            if bufs[17] === nothing || !@inbounds(bufs[17][I])
                _cell_pull_moments_hydro_energy!(
                    bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
                    bufs[9], bufs[10], bufs[11], bufs[12], bufs[13], bufs[14], bufs[15], bufs[16],
                    I, cfg[1], cfg[2], cfg[3], f_eff, vc,
                    cfg[5], cfg[6], cfg[7], cfg[8],
                )
            end
        end
    end
    return nothing
end

function compressible_pull_moments_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        h_dst::Array{FT},
        h_src::Array{FT},
        g_dst,
        g_src,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        E_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        floor_hits::Vector{Int},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        lat_t::VelocitySet{3, Qt, FT},
        lat_m::VelocitySet{3, Qm, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0},
        forcing::AbstractForcing,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    xr = interior_range(grid, 1)
    Ny = grid.N[2]
    nyz = Ny * grid.N[3]
    h = grid.halo
    if HasMHD && g_dst !== nothing && g_src !== nothing
        @_cpu_batch for lin_yz in 1:nyz
            iy = h + mod1(lin_yz, Ny)
            iz = h + fld1(lin_yz, Ny)
            for ix in xr
                I = CartesianIndex(ix, iy, iz)
                if solid_mask === nothing || !@inbounds(solid_mask[I])
                    _cell_pull_mag_only!(g_dst, g_src, B_arr, psi_arr, I, lat_m, cparams, vc)
                end
            end
        end
    end
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, h_dst, h_src, rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, floor_hits, solid_mask, F_arr)
    cfg = (lat, lat_t, cparams, f_proxy, grid.origin, grid.dx, h, t)
    @_cpu_batch for lin_yz in 1:nyz
        f_eff = _reconstruct_forcing(cfg[4], bufs[14])
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            I = CartesianIndex(ix, iy, iz)
            if bufs[13] === nothing || !@inbounds(bufs[13][I])
                _cell_pull_moments_hydro_energy!(
                    bufs[1], bufs[2], nothing, nothing, nothing, nothing, bufs[3], bufs[4],
                    bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], bufs[10], bufs[11], bufs[12],
                    I, cfg[1], cfg[2], cfg[3], f_eff, vc,
                    cfg[5], cfg[6], cfg[7], cfg[8],
                )
            end
        end
    end
    return nothing
end

function compressible_collide_cpu!(
        f_out::Array{FT},
        f_in::Array{FT},
        phi1_out,
        phi1_in,
        phi2_out,
        phi2_in,
        h_out::Array{FT},
        h_in::Array{FT},
        g_out,
        g_in,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        sensor_arr::Array{FT},
        filt_arr,
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        lat_t::VelocitySet{1, Qt, FT},
        lat_m::VelocitySet{1, Qm, FT},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    xr = interior_range(grid, 1)
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs1 = (f_out, f_in, h_out, h_in, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, sensor_arr, solid_mask, filt_arr, F_arr)
    cfg1 = (lat, lat_m, cparams, coll, f_proxy, les, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for ix in xr
        I = CartesianIndex(ix)
        if bufs1[12] === nothing || !@inbounds(bufs1[12][I])
            _cell_collide_hydro_energy!(
                bufs1[1], bufs1[2], bufs1[3], bufs1[4], bufs1[5], bufs1[6], bufs1[7], bufs1[8], bufs1[9], bufs1[10], bufs1[11],
                I, cfg1[1], cfg1[2], cfg1[3], cfg1[4], _reconstruct_forcing(cfg1[5], bufs1[14]), cfg1[6], vc, bufs1[12], bufs1[13],
                cfg1[7], cfg1[8], cfg1[9], cfg1[10],
            )
        end
    end
    if HasMHD || C > 1
        bufs2 = (phi1_out, phi1_in, phi2_out, phi2_in, g_out, g_in, rho_arr, u_arr, p_arr, B_arr, B0_arr, psi_arr, solid_mask, F_arr)
        cfg2 = (lat_t, lat_m, cparams, f_proxy, grid.origin, grid.dx, grid.halo, t)
        @_cpu_batch for ix in xr
            I = CartesianIndex(ix)
            if bufs2[13] === nothing || !@inbounds(bufs2[13][I])
                _cell_collide_transverse_mag!(
                    bufs2[1], bufs2[2], bufs2[3], bufs2[4], bufs2[5], bufs2[6],
                    bufs2[7], bufs2[8], bufs2[9], bufs2[10], bufs2[11], bufs2[12],
                    I, cfg2[1], cfg2[2], cfg2[3], _reconstruct_forcing(cfg2[4], bufs2[14]), vc,
                    cfg2[5], cfg2[6], cfg2[7], cfg2[8],
                )
            end
        end
    end
    return nothing
end

function compressible_collide_cpu!(
        f_out::Array{FT},
        f_in::Array{FT},
        phi1_out,
        phi1_in,
        phi2_out,
        phi2_in,
        h_out::Array{FT},
        h_in::Array{FT},
        g_out,
        g_in,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        sensor_arr::Array{FT},
        filt_arr,
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        lat_t::VelocitySet{2, Qt, FT},
        lat_m::VelocitySet{2, Qm, FT},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs1 = (f_out, f_in, h_out, h_in, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, sensor_arr, solid_mask, filt_arr, F_arr)
    cfg1 = (lat, lat_m, cparams, coll, f_proxy, les, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for iy in yr
        f_eff = _reconstruct_forcing(cfg1[5], bufs1[14])
        for ix in xr
            I = CartesianIndex(ix, iy)
            if bufs1[12] === nothing || !@inbounds(bufs1[12][I])
                _cell_collide_hydro_energy!(
                    bufs1[1], bufs1[2], bufs1[3], bufs1[4], bufs1[5], bufs1[6], bufs1[7], bufs1[8], bufs1[9], bufs1[10], bufs1[11],
                    I, cfg1[1], cfg1[2], cfg1[3], cfg1[4], f_eff, cfg1[6], vc, bufs1[12], bufs1[13],
                    cfg1[7], cfg1[8], cfg1[9], cfg1[10],
                )
            end
        end
    end
    if HasMHD || C > 2
        bufs2 = (phi1_out, phi1_in, phi2_out, phi2_in, g_out, g_in, rho_arr, u_arr, p_arr, B_arr, B0_arr, psi_arr, solid_mask, F_arr)
        cfg2 = (lat_t, lat_m, cparams, f_proxy, grid.origin, grid.dx, grid.halo, t)
        @_cpu_batch for iy in yr
            f_eff = _reconstruct_forcing(cfg2[4], bufs2[14])
            for ix in xr
                I = CartesianIndex(ix, iy)
                if bufs2[13] === nothing || !@inbounds(bufs2[13][I])
                    _cell_collide_transverse_mag!(
                        bufs2[1], bufs2[2], bufs2[3], bufs2[4], bufs2[5], bufs2[6],
                        bufs2[7], bufs2[8], bufs2[9], bufs2[10], bufs2[11], bufs2[12],
                        I, cfg2[1], cfg2[2], cfg2[3], f_eff, vc,
                        cfg2[5], cfg2[6], cfg2[7], cfg2[8],
                    )
                end
            end
        end
    end
    return nothing
end

function compressible_collide_cpu!(
        f_out::Array{FT},
        f_in::Array{FT},
        phi1_out,
        phi1_in,
        phi2_out,
        phi2_in,
        h_out::Array{FT},
        h_in::Array{FT},
        g_out,
        g_in,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        sensor_arr::Array{FT},
        filt_arr,
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        lat_t::VelocitySet{3, Qt, FT},
        lat_m::VelocitySet{3, Qm, FT},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    xr = interior_range(grid, 1)
    Ny = grid.N[2]
    nyz = Ny * grid.N[3]
    h = grid.halo
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs1 = (f_out, f_in, h_out, h_in, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, sensor_arr, solid_mask, filt_arr, F_arr)
    cfg1 = (lat, lat_m, cparams, coll, f_proxy, les, grid.origin, grid.dx, h, t)
    @_cpu_batch for lin_yz in 1:nyz
        f_eff = _reconstruct_forcing(cfg1[5], bufs1[14])
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            I = CartesianIndex(ix, iy, iz)
            if bufs1[12] === nothing || !@inbounds(bufs1[12][I])
                _cell_collide_hydro_energy!(
                    bufs1[1], bufs1[2], bufs1[3], bufs1[4], bufs1[5], bufs1[6], bufs1[7], bufs1[8], bufs1[9], bufs1[10], bufs1[11],
                    I, cfg1[1], cfg1[2], cfg1[3], cfg1[4], f_eff, cfg1[6], vc, bufs1[12], bufs1[13],
                    cfg1[7], cfg1[8], cfg1[9], cfg1[10],
                )
            end
        end
    end
    if HasMHD
        bufs2 = (g_out, g_in, rho_arr, u_arr, p_arr, B_arr, B0_arr, psi_arr, solid_mask, F_arr)
        cfg2 = (lat_t, lat_m, cparams, f_proxy, grid.origin, grid.dx, h, t)
        @_cpu_batch for lin_yz in 1:nyz
            f_eff = _reconstruct_forcing(cfg2[4], bufs2[10])
            iy = h + mod1(lin_yz, Ny)
            iz = h + fld1(lin_yz, Ny)
            for ix in xr
                I = CartesianIndex(ix, iy, iz)
                if bufs2[9] === nothing || !@inbounds(bufs2[9][I])
                    _cell_collide_transverse_mag!(
                        nothing, nothing, nothing, nothing, bufs2[1], bufs2[2],
                        bufs2[3], bufs2[4], bufs2[5], bufs2[6], bufs2[7], bufs2[8],
                        I, cfg2[1], cfg2[2], cfg2[3], f_eff, vc,
                        cfg2[5], cfg2[6], cfg2[7], cfg2[8],
                    )
                end
            end
        end
    end
    return nothing
end

function compressible_collide_cpu!(
        f_out::Array{FT},
        f_in::Array{FT},
        phi1_dst,
        phi2_dst,
        h_out::Array{FT},
        h_in::Array{FT},
        g_dst,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        sensor_arr::Array{FT},
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    return compressible_collide_cpu!(
        f_out, f_in, phi1_dst, phi1_dst, phi2_dst, phi2_dst, h_out, h_in, g_dst, g_dst,
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, nothing,
        grid, lat, lat_t, lat_m, cparams, coll, forcing, les, vc, solid_mask; t = t,
    )
end

function compressible_collide_cpu!(
        f_dst::Array{FT},
        phi1_dst,
        phi2_dst,
        h_dst::Array{FT},
        g_dst,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        T_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        psi_arr::Array{FT},
        sensor_arr::Array{FT},
        grid::UniformGrid{D, FT},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        coll::AbstractCollisionModel{FT},
        forcing::AbstractForcing,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        solid_mask = nothing;
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, C, FT, HasMHD, SplitB0}
    return compressible_collide_cpu!(
        f_dst, f_dst, phi1_dst, phi1_dst, phi2_dst, phi2_dst, h_dst, h_dst, g_dst, g_dst,
        rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, psi_arr, sensor_arr, nothing,
        grid, lat, lat_t, lat_m, cparams, coll, forcing, les, vc, solid_mask; t = t,
    )
end
