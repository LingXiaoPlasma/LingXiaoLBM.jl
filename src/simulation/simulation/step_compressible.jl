@inline function _filter_bounds(dist::Nothing, bcs, grid, ::Val{D}) where {D}
    return ntuple(
        d -> (bcs.faces[2 * d - 1] isa PeriodicBoundary) ?
            (grid.halo, grid.halo + grid.N[d] + 1) :
            (grid.halo + 1, grid.halo + grid.N[d]),
        Val(D),
    )
end

@inline function _filter_bounds(dist::DistributedSimContext, bcs, grid, ::Val{D}) where {D}
    part = dist.partition
    stab = dist.stabilize_bounds
    return ntuple(
        d -> part.periodic[d] ? (grid.halo, grid.halo + grid.N[d] + 1) : stab[d],
        Val(D),
    )
end

function _step_compressible!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    grid = sim.grid
    lat = sim.lattice
    lat_t = sim.transverse_lattice
    lat_m = sim.magnetic_lattice
    cparams = sim.comp_params
    obs = sim.obstacles
    solid_mask = obs === nothing ? nothing : obs.solid_mask
    f_src = active_src(sim.state.f, sim.parity)
    f_dst = active_dst(sim.state.f, sim.parity)
    h_src = active_src(sim.state.h, sim.parity)
    h_dst = active_dst(sim.state.h, sim.parity)
    fields = sim.state.fields
    use_cpu_fast = !sim.use_ka_on_cpu && sim.backend isa CPU && f_src isa Array
    vc = Val(C)
    vmhd = Val(HasMHD)
    vsplit = Val(SplitB0)
    inv_mu0 = sim.inv_mu0

    phi1_dst, phi1_src, phi2_dst, phi2_src = if C - D == 0
        (nothing, nothing, nothing, nothing)
    elseif C - D == 1
        (active_dst(sim.state.phi[1], sim.parity), active_src(sim.state.phi[1], sim.parity), nothing, nothing)
    else
        (
            active_dst(sim.state.phi[1], sim.parity),
            active_src(sim.state.phi[1], sim.parity),
            active_dst(sim.state.phi[2], sim.parity),
            active_src(sim.state.phi[2], sim.parity),
        )
    end
    g_dst = HasMHD ? active_dst(sim.state.g, sim.parity) : nothing
    g_src = HasMHD ? active_src(sim.state.g, sim.parity) : nothing

    @optional_timeit sim.timer "comp_bcs" begin
        update_inflow_bcs!(sim.bcs, grid, sim.t, vc, sim.backend)
        if sim.dist !== nothing
            @optional_timeit sim.timer "mpi_halo" begin
                _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, phi1_src, phi2_src, h_src, g_src)
            end
        end
        apply_compressible_population_bcs!(
            f_src, fields.rho, fields.u, fields.p, grid, lat, sim.bcs, cparams, vc, sim.backend;
            use_ka = sim.use_ka_on_cpu, B0_arr = SplitB0 ? fields.B0 : nothing,
        )
        if C - D >= 1 && phi1_src !== nothing
            apply_transverse_bcs!(
                phi1_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t,
                sim.bcs, D + 1, vc, vmhd, vsplit, sim.backend;
                use_ka = sim.use_ka_on_cpu, u_shift = cparams.U0_ft,
            )
        end
        if C - D >= 2 && phi2_src !== nothing
            apply_transverse_bcs!(
                phi2_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t,
                sim.bcs, D + 2, vc, vmhd, vsplit, sim.backend;
                use_ka = sim.use_ka_on_cpu, u_shift = cparams.U0_ft,
            )
        end
        apply_energy_bcs!(
            h_src, fields.rho, fields.u, fields.p, fields.B, fields.B0,
            grid, lat, sim.bcs, cparams, vc, sim.backend; use_ka = sim.use_ka_on_cpu,
        )
        if HasMHD && g_src !== nothing
            apply_magnetic_bcs!(
                g_src, grid, lat_m, sim.bcs, vc, sim.backend;
                use_ka = sim.use_ka_on_cpu, ch2 = cparams.glm_ch2, u_shift = cparams.U0_ft,
                B0_arr = SplitB0 ? fields.B0 : nothing,
            )
        end
        if obs !== nothing
            apply_obstacle_pop_bcs!(f_src, fields.rho, lat, obs, sim.backend; use_ka = sim.use_ka_on_cpu)
            if C - D >= 1 && phi1_src !== nothing
                apply_obstacle_transverse_bcs!(
                    phi1_src, fields.rho, lat_t, obs, D + 1, sim.backend; use_ka = sim.use_ka_on_cpu,
                )
            end
            if C - D >= 2 && phi2_src !== nothing
                apply_obstacle_transverse_bcs!(
                    phi2_src, fields.rho, lat_t, obs, D + 2, sim.backend; use_ka = sim.use_ka_on_cpu,
                )
            end
            apply_obstacle_energy_bcs!(
                h_src, fields.p, fields.B, fields.B0, lat, cparams, obs, sim.backend;
                use_ka = sim.use_ka_on_cpu,
            )
            if HasMHD && g_src !== nothing
                apply_obstacle_magnetic_bcs!(
                    g_src, lat_m, obs, vc, sim.backend;
                    use_ka = sim.use_ka_on_cpu,
                    B_arr = fields.B,
                    B0_arr = SplitB0 ? fields.B0 : nothing,
                )
            end
        end
    end

    @optional_timeit sim.timer "comp_pull_moments" begin
        if use_cpu_fast
            compressible_pull_moments_cpu!(
                f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, g_dst, g_src,
                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.B0,
                fields.psi, sim.work.floor_hits, grid, lat, lat_t, lat_m, cparams, sim.forcing, vc,
                solid_mask; t = sim.t,
            )
        else
            compressible_pull_moments_ka!(
                sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src,
                g_dst, g_src, fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B,
                fields.B0, fields.psi, sim.work.floor_hits, grid, lat, lat_t, lat_m, cparams,
                sim.forcing, vc, solid_mask; t = sim.t,
            )
        end
    end

    @optional_timeit sim.timer "comp_macro_bcs" begin
        if sim.dist !== nothing
            @optional_timeit sim.timer "mpi_halo" begin
                _sync_macro_halos!(
                    sim.dist, sim.backend, sim.use_ka_on_cpu,
                    fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                    Val(true), vmhd,
                )
            end
        end
        apply_compressible_macro_bcs!(
            fields.rho, fields.u, fields.p, fields.T, fields.B, fields.psi,
            grid, sim.bcs, cparams, vc, sim.backend;
            use_ka = sim.use_ka_on_cpu, B0_arr = SplitB0 ? fields.B0 : nothing,
        )
        if sim.ionosphere !== nothing && (sim.step % sim.ionosphere.couple_every == 0)
            comm_eff = sim.dist === nothing ? nothing : sim.dist.comm
            update_ionosphere!(
                sim.ionosphere, fields.B, sim.field_splitting, obs, grid,
                cparams.inv_mu0, comm_eff, sim.backend; use_ka = sim.use_ka_on_cpu, t = sim.t,
            )
        end
        if obs !== nothing
            apply_obstacle_macro_bcs!(
                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                obs, vc, vmhd, Val(true), sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
    end

    @optional_timeit sim.timer "comp_collide" begin
        stab_bounds = sim.dist === nothing ? nothing : sim.dist.stabilize_bounds
        if cparams.c_hyper > zero(FT)
            if use_cpu_fast
                compressible_collide_cpu!(
                    f_src, f_dst, phi1_dst, phi2_dst, h_src, h_dst, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask; t = sim.t,
                )
                if sim.dist !== nothing
                    @optional_timeit sim.timer "mpi_halo" begin
                        _sync_stabilize_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, h_src, fields.shock_sensor)
                    end
                end
                compressible_stabilize_cpu!(
                    f_dst, f_src, h_dst, h_src, fields.shock_sensor,
                    grid, lat, cparams, solid_mask;
                    ir_bounds_override = stab_bounds,
                )
            else
                compressible_collide_ka!(
                    sim.backend, f_src, f_dst, phi1_dst, phi2_dst, h_src, h_dst, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask; t = sim.t,
                )
                if sim.dist !== nothing
                    @optional_timeit sim.timer "mpi_halo" begin
                        _sync_stabilize_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, h_src, fields.shock_sensor)
                    end
                end
                compressible_stabilize_ka!(
                    sim.backend, f_dst, f_src, h_dst, h_src, fields.shock_sensor,
                    grid, lat, cparams, solid_mask;
                    ir_bounds_override = stab_bounds,
                )
            end
        elseif cparams.c_filter > zero(FT)
            g_coll_out = D == 1 ? g_src : g_dst
            if use_cpu_fast
                compressible_collide_cpu!(
                    f_src, f_dst, phi1_src, phi1_dst, phi2_src, phi2_dst, h_src, h_dst, g_coll_out, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor, sim.work.filt_weight,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask; t = sim.t,
                )
            else
                compressible_collide_ka!(
                    sim.backend, f_src, f_dst, phi1_src, phi1_dst, phi2_src, phi2_dst, h_src, h_dst, g_coll_out, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor, sim.work.filt_weight,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask; t = sim.t,
                )
            end
            if sim.dist !== nothing
                @optional_timeit sim.timer "mpi_halo" begin
                    _sync_filter_halos!(
                        sim.dist, sim.backend, sim.use_ka_on_cpu,
                        f_src, phi1_src, phi2_src, h_src, g_src, sim.work.filt_weight,
                    )
                end
            else
                c_mag_v = Val(_glm_flag(cparams) ? C + 1 : C)
                _wrap_periodic_filter_halos!(
                    grid, sim.bcs, sim.backend, sim.use_ka_on_cpu,
                    f_src, phi1_src, phi2_src, h_src, g_src, sim.work.filt_weight,
                    _nq(lat), _nq(lat_t), _nq(lat_m), c_mag_v,
                )
            end
            filt_bounds = _filter_bounds(sim.dist, sim.bcs, grid, Val(D))
            if use_cpu_fast
                compressible_filter_cpu!(
                    f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, g_dst, g_src,
                    sim.work.filt_weight, grid, lat, lat_t, lat_m, cparams, vc, solid_mask;
                    ir_bounds_override = filt_bounds,
                )
            else
                compressible_filter_ka!(
                    sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, h_dst, h_src, g_dst, g_src,
                    sim.work.filt_weight, grid, lat, lat_t, lat_m, cparams, vc, solid_mask;
                    ir_bounds_override = filt_bounds,
                )
            end
        else
            if use_cpu_fast
                compressible_collide_cpu!(
                    f_dst, f_dst, phi1_dst, phi2_dst, h_dst, h_dst, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask; t = sim.t,
                )
            else
                compressible_collide_ka!(
                    sim.backend, f_dst, f_dst, phi1_dst, phi2_dst, h_dst, h_dst, g_dst,
                    fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                    fields.psi, fields.shock_sensor,
                    grid, lat, lat_t, lat_m, cparams, sim.collision, sim.forcing, sim.les, vc,
                    solid_mask; t = sim.t,
                )
            end
        end
    end
    return nothing
end

function _step_vectorial!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    grid = sim.grid
    lat = sim.lattice
    lat_m = sim.magnetic_lattice
    cparams = sim.comp_params
    obs = sim.obstacles
    solid_mask = obs === nothing ? nothing : obs.solid_mask
    f_src = active_src(sim.state.f, sim.parity)
    f_dst = active_dst(sim.state.f, sim.parity)
    g_dst = HasMHD ? active_dst(sim.state.g, sim.parity) : nothing
    g_src = HasMHD ? active_src(sim.state.g, sim.parity) : nothing
    fields = sim.state.fields
    use_cpu_fast = !sim.use_ka_on_cpu && sim.backend isa CPU && f_src isa Array
    vc = Val(C)
    vmhd = Val(HasMHD)

    @optional_timeit sim.timer "vec_bcs" begin
        update_inflow_bcs!(sim.bcs, grid, sim.t, vc, sim.backend)
        if sim.dist !== nothing
            @optional_timeit sim.timer "mpi_halo" begin
                _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, nothing, nothing, nothing, g_src)
            end
        end
        apply_vectorial_hydro_bcs!(
            f_src, fields.rho, fields.u, fields.p, fields.B, fields.B0,
            grid, lat, sim.bcs, cparams, vc, sim.backend; use_ka = sim.use_ka_on_cpu,
        )
        if HasMHD && g_src !== nothing
            apply_magnetic_bcs!(
                g_src, grid, lat_m, sim.bcs, vc, sim.backend;
                use_ka = sim.use_ka_on_cpu,
                ch2 = cparams.glm_ch2,
                u_shift = cparams.U0_ft,
                B0_arr = SplitB0 ? fields.B0 : nothing,
            )
        end
        if obs !== nothing
            apply_obstacle_vectorial_bcs!(
                f_src, fields.rho, fields.p, fields.B, fields.B0,
                lat, cparams, obs, sim.backend; use_ka = sim.use_ka_on_cpu,
            )
            if HasMHD && g_src !== nothing
                apply_obstacle_magnetic_bcs!(
                    g_src, lat_m, obs, vc, sim.backend;
                    use_ka = sim.use_ka_on_cpu,
                    B_arr = fields.B,
                    B0_arr = SplitB0 ? fields.B0 : nothing,
                )
            end
        end
    end

    @optional_timeit sim.timer "vec_pull_moments" begin
        if use_cpu_fast
            vectorial_pull_moments_cpu!(
                f_dst, f_src, g_dst, g_src,
                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B,
                fields.B0, fields.psi, sim.work.floor_hits, grid, lat, lat_m, cparams, sim.forcing, vc,
                solid_mask; t = sim.t,
            )
        else
            vectorial_pull_moments_ka!(
                sim.backend, f_dst, f_src, g_dst, g_src,
                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B,
                fields.B0, fields.psi, sim.work.floor_hits, grid, lat, lat_m, cparams, sim.forcing, vc,
                solid_mask; t = sim.t,
            )
        end
    end

    @optional_timeit sim.timer "vec_macro_bcs" begin
        if sim.dist !== nothing
            @optional_timeit sim.timer "mpi_halo" begin
                _sync_macro_halos!(
                    sim.dist, sim.backend, sim.use_ka_on_cpu,
                    fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                    Val(true), vmhd,
                )
            end
        end
        apply_compressible_macro_bcs!(
            fields.rho, fields.u, fields.p, fields.T, fields.B, fields.psi,
            grid, sim.bcs, cparams, vc, sim.backend;
            use_ka = sim.use_ka_on_cpu, B0_arr = SplitB0 ? fields.B0 : nothing,
        )
        if sim.ionosphere !== nothing && (sim.step % sim.ionosphere.couple_every == 0)
            comm_eff = sim.dist === nothing ? nothing : sim.dist.comm
            update_ionosphere!(
                sim.ionosphere, fields.B, sim.field_splitting, obs, grid,
                cparams.inv_mu0, comm_eff, sim.backend; use_ka = sim.use_ka_on_cpu, t = sim.t,
            )
        end
        if obs !== nothing
            apply_obstacle_macro_bcs!(
                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                obs, vc, vmhd, Val(true), sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
    end

    @optional_timeit sim.timer "vec_collide" begin
        if use_cpu_fast
            vectorial_collide_cpu!(
                f_dst, g_dst, fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                fields.psi, fields.shock_sensor, grid, lat, lat_m, cparams, sim.forcing, vc,
                solid_mask; t = sim.t,
            )
        else
            vectorial_collide_ka!(
                sim.backend, f_dst, g_dst, fields.rho, fields.u, fields.p, fields.T, fields.B, fields.B0,
                fields.psi, fields.shock_sensor, grid, lat, lat_m, cparams, sim.forcing, vc,
                solid_mask; t = sim.t,
            )
        end
    end
    if HasMHD && g_dst !== nothing && g_src !== nothing && cparams.c_hyper_B > zero(FT)
        @optional_timeit sim.timer "vec_hyper_mag" begin
            c_mag_v = Val(_glm_flag(cparams) ? C + 1 : C)
            qm_v = _nq(lat_m)
            hb_bounds = _filter_bounds(sim.dist, sim.bcs, grid, Val(D))
            _sync_or_wrap_mag_halo!(sim.dist, grid, sim.bcs, sim.backend, sim.use_ka_on_cpu, g_dst, qm_v, c_mag_v, 770)
            if use_cpu_fast
                vectorial_mag_laplacian_cpu!(g_src, g_dst, grid, lat_m, vc, solid_mask; ir_bounds_override = hb_bounds)
            else
                vectorial_mag_laplacian_ka!(sim.backend, g_src, g_dst, grid, lat_m, vc, solid_mask; ir_bounds_override = hb_bounds)
            end
            _sync_or_wrap_mag_halo!(sim.dist, grid, sim.bcs, sim.backend, sim.use_ka_on_cpu, g_src, qm_v, c_mag_v, 775)
            if use_cpu_fast
                vectorial_mag_biharmonic_apply_cpu!(g_dst, g_src, cparams.c_hyper_B, grid, lat_m, vc, solid_mask; ir_bounds_override = hb_bounds)
            else
                vectorial_mag_biharmonic_apply_ka!(sim.backend, g_dst, g_src, cparams.c_hyper_B, grid, lat_m, vc, solid_mask; ir_bounds_override = hb_bounds)
            end
        end
    end
    return nothing
end
