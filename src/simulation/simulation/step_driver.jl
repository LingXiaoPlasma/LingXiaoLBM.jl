function _sync_nested_parent_halos!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    sim.dist === nothing && return nothing
    is_comp = sim.comp_params !== nothing
    is_vec = is_comp && _is_vectorial(sim.comp_params)
    f_src = active_src(sim.state.f, sim.parity)
    phi1_src = (C - D >= 1 && !is_vec && sim.state.phi !== nothing) ? active_src(sim.state.phi[1], sim.parity) : nothing
    phi2_src = (C - D >= 2 && !is_vec && sim.state.phi !== nothing) ? active_src(sim.state.phi[2], sim.parity) : nothing
    h_src = (is_comp && !is_vec && sim.state.h !== nothing) ? active_src(sim.state.h, sim.parity) : nothing
    g_src = HasMHD ? active_src(sim.state.g, sim.parity) : nothing
    fields = sim.state.fields
    @optional_timeit sim.timer "mpi_halo" begin
        _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, phi1_src, phi2_src, h_src, g_src)
        _sync_macro_halos!(
            sim.dist, sim.backend, sim.use_ka_on_cpu,
            fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
            Val(is_comp), Val(HasMHD),
        )
    end
    return nothing
end

"""
    step!(sim::Simulation{D, C, FT, HasMHD, SplitB0})

Advance the simulation by one lattice time step `Δt_lat = 1` (`sim.dt` in physical time).
When `sim` has `2:1` nested refinement levels (`sim.fine !== nothing`), executes recursive
acoustic-scaling Berger–Oliger sub-cycling (2 fine sub-steps per coarse step with
space-time prolongation and conservative fine-to-coarse restriction).
"""
function step!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    if sim.fine === nothing
        return _step_single_level!(sim)
    elseif sim.fine isa NestedInactiveLevel
        _step_single_level!(sim)
        _sync_nested_parent_halos!(sim)
        if sim.comp_params === nothing && !HasMHD && sim.dist !== nothing
            exchange_halos!(
                sim.state.fields.u, sim.dist.exchange, sim.dist.partition, sim.dist.comm, sim.backend;
                use_ka = sim.use_ka_on_cpu, tag_base = 610,
            )
        end
        _sync_nested_parent_halos!(sim)
        return sim
    elseif sim.fine isa NestedPatchGroup
        patches = sim.fine.patches
        @optional_timeit sim.timer "nested_prolong" _foreach_patch(patches) do p
            p isa NestedLevel && prolongate_ghost_halo!(p, sim, zero(FT))
        end
        @optional_timeit sim.timer "nested_reflux" _foreach_patch(patches) do p
            if p isa NestedLevel
                reflux_record_coarse!(sim, p)
                reflux_record_fine!(p)
            end
        end
        _step_single_level!(sim)
        _foreach_patch(patches) do p
            p isa NestedLevel && step!(p.sim)
        end
        _sync_nested_parent_halos!(sim)
        @optional_timeit sim.timer "nested_prolong" _foreach_patch(patches) do p
            p isa NestedLevel && prolongate_ghost_halo!(p, sim, FT(0.5))
        end
        @optional_timeit sim.timer "nested_reflux" _foreach_patch(patches) do p
            p isa NestedLevel && reflux_record_fine!(p)
        end
        _foreach_patch(patches) do p
            p isa NestedLevel && step!(p.sim)
        end
        @optional_timeit sim.timer "nested_restrict" _foreach_patch(patches) do p
            if p isa NestedLevel
                restrict_to_coarse!(sim, p)
            elseif sim.comp_params === nothing && !HasMHD && sim.dist !== nothing
                exchange_halos!(
                    sim.state.fields.u, sim.dist.exchange, sim.dist.partition, sim.dist.comm, sim.backend;
                    use_ka = sim.use_ka_on_cpu, tag_base = 610,
                )
            end
        end
        @optional_timeit sim.timer "nested_reflux" _foreach_patch(patches) do p
            p isa NestedLevel && reflux_apply_coarse!(sim, p)
        end
        _sync_nested_parent_halos!(sim)
        return sim
    end
    if sim.fine.repartition !== nothing
        rep = sim.fine.repartition
        @optional_timeit sim.timer "nested_prolong" begin
            repartition_gather_coarse!(rep, sim)
            prolongate_ghost_halo!(sim.fine, rep.stage, zero(FT))
        end
        @optional_timeit sim.timer "nested_reflux" begin
            reflux_record_coarse!(rep.stage, sim.fine)
            reflux_record_fine!(sim.fine)
        end
        _step_single_level!(sim)
        step!(sim.fine.sim)
        _sync_nested_parent_halos!(sim)
        @optional_timeit sim.timer "nested_prolong" begin
            repartition_gather_coarse!(rep, sim)
            prolongate_ghost_halo!(sim.fine, rep.stage, FT(0.5))
        end
        @optional_timeit sim.timer "nested_reflux" reflux_record_fine!(sim.fine)
        step!(sim.fine.sim)
        @optional_timeit sim.timer "nested_restrict" begin
            restrict_to_coarse!(rep.stage, sim.fine)
            if sim.comp_params === nothing && !HasMHD
                repartition_sync_stage_u!(rep, sim)
                restrict_to_coarse!(rep.stage, sim.fine)
            end
        end
        @optional_timeit sim.timer "nested_reflux" reflux_apply_coarse!(rep.stage, sim.fine)
        @optional_timeit sim.timer "nested_restrict" repartition_scatter_coarse!(
            rep, sim; include_reflux = (sim.fine.reflux !== nothing),
        )
        _sync_nested_parent_halos!(sim)
        return sim
    end
    @optional_timeit sim.timer "nested_prolong" prolongate_ghost_halo!(sim.fine, sim, zero(FT))
    @optional_timeit sim.timer "nested_reflux" begin
        reflux_record_coarse!(sim, sim.fine)
        reflux_record_fine!(sim.fine)
    end
    _step_single_level!(sim)
    step!(sim.fine.sim)
    _sync_nested_parent_halos!(sim)
    @optional_timeit sim.timer "nested_prolong" prolongate_ghost_halo!(sim.fine, sim, FT(0.5))
    @optional_timeit sim.timer "nested_reflux" reflux_record_fine!(sim.fine)
    step!(sim.fine.sim)
    @optional_timeit sim.timer "nested_restrict" restrict_to_coarse!(sim, sim.fine)
    @optional_timeit sim.timer "nested_reflux" reflux_apply_coarse!(sim, sim.fine)
    _sync_nested_parent_halos!(sim)
    return sim
end

function _step_single_level!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    if sim.comp_params !== nothing
        if _is_vectorial(sim.comp_params)
            _step_vectorial!(sim)
        else
            _step_compressible!(sim)
        end
        if !(sim.backend isa CPU)
            synchronize(sim.backend)
        end
        sim.parity = !sim.parity
        sim.step += 1
        sim.t += sim.dt
        return sim
    end

    grid = sim.grid
    lat = sim.lattice
    obs = sim.obstacles
    solid_mask = obs === nothing ? nothing : obs.solid_mask
    f_src = active_src(sim.state.f, sim.parity)
    f_dst = active_dst(sim.state.f, sim.parity)
    fields = sim.state.fields
    use_cpu_fast = !sim.use_ka_on_cpu && sim.backend isa CPU && f_src isa Array
    vc = Val(C)

    @optional_timeit sim.timer "bcs" begin
        if sim.dist !== nothing
            @optional_timeit sim.timer "mpi_halo" begin
                _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, nothing, nothing, nothing, nothing)
            end
        end
        apply_population_bcs!(
            f_src, fields.rho, fields.u, grid, lat, sim.bcs, vc, sim.backend;
            use_ka = sim.use_ka_on_cpu,
        )
        if obs !== nothing
            apply_obstacle_pop_bcs!(
                f_src, fields.rho, lat, obs, sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
    end

    if !HasMHD && C == D
        if sim.collision isa HRRCollision
            @optional_timeit sim.timer "hrr_pull_moments" begin
                if use_cpu_fast
                    hrr_pull_moments_hydro_cpu!(
                        f_dst, f_src, fields.rho, fields.u, fields.p, grid, lat, sim.forcing, vc,
                        solid_mask,
                    )
                else
                    hrr_pull_moments_hydro_ka!(
                        sim.backend, f_dst, f_src, fields.rho, fields.u, fields.p, grid, lat, sim.forcing, vc,
                        solid_mask,
                    )
                end
            end
            @optional_timeit sim.timer "hrr_grad_u" begin
                if sim.dist !== nothing
                    @optional_timeit sim.timer "mpi_halo" begin
                        if obs !== nothing
                            _sync_macro_halos!(
                                sim.dist, sim.backend, sim.use_ka_on_cpu,
                                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                                Val(false), Val(false),
                            )
                        else
                            _sync_vel_only_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, fields.u)
                        end
                    end
                end
                apply_velocity_bcs!(
                    fields.u, grid, sim.bcs, vc, sim.backend; use_ka = sim.use_ka_on_cpu
                )
                if obs !== nothing
                    apply_obstacle_macro_bcs!(
                        fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                        obs, vc, Val(false), Val(false), sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
                if use_cpu_fast
                    compute_grad_u_cpu!(sim.work.grad_u, fields.u, grid, vc, solid_mask)
                else
                    compute_grad_u_ka!(sim.backend, sim.work.grad_u, fields.u, grid, vc, solid_mask)
                end
            end
            @optional_timeit sim.timer "hrr_collide" begin
                if use_cpu_fast
                    hrr_collide_hydro_cpu!(
                        f_dst, fields.rho, fields.u, fields.p, sim.work.grad_u,
                        grid, lat, sim.collision, sim.forcing, sim.forcing_scheme, sim.les, vc,
                        solid_mask,
                    )
                else
                    hrr_collide_hydro_ka!(
                        sim.backend, f_dst, fields.rho, fields.u, fields.p, sim.work.grad_u,
                        grid, lat, sim.collision, sim.forcing, sim.forcing_scheme, sim.les, vc,
                        solid_mask,
                    )
                end
            end
        else
            @optional_timeit sim.timer "pull_collide" begin
                if use_cpu_fast
                    step_hydro_cpu!(
                        f_dst, f_src, fields.rho, fields.u, fields.p,
                        grid, lat, sim.collision, sim.forcing, sim.forcing_scheme, sim.les, vc,
                        solid_mask,
                    )
                else
                    step_hydro_ka!(
                        sim.backend, f_dst, f_src, fields.rho, fields.u, fields.p,
                        grid, lat, sim.collision, sim.forcing, sim.forcing_scheme, sim.les, vc,
                        solid_mask,
                    )
                end
            end
        end
    else
        lat_t = sim.transverse_lattice
        lat_m = sim.magnetic_lattice
        vmhd = Val(HasMHD)
        vsplit = Val(SplitB0)
        inv_mu0 = sim.inv_mu0
        tau_g = sim.tau_g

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

        @optional_timeit sim.timer "mhd_bcs" begin
            if sim.dist !== nothing
                @optional_timeit sim.timer "mpi_halo" begin
                    _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, nothing, phi1_src, phi2_src, nothing, g_src)
                end
            end
            if C - D >= 1 && phi1_src !== nothing
                apply_transverse_bcs!(
                    phi1_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t,
                    sim.bcs, D + 1, vc, vmhd, vsplit, sim.backend; use_ka = sim.use_ka_on_cpu,
                )
            end
            if C - D >= 2 && phi2_src !== nothing
                apply_transverse_bcs!(
                    phi2_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t,
                    sim.bcs, D + 2, vc, vmhd, vsplit, sim.backend; use_ka = sim.use_ka_on_cpu,
                )
            end
            if HasMHD && g_src !== nothing
                apply_magnetic_bcs!(
                    g_src, grid, lat_m, sim.bcs, vc, sim.backend;
                    use_ka = sim.use_ka_on_cpu, ch2 = sim.glm_ch2,
                    B0_arr = SplitB0 ? fields.B0 : nothing,
                )
            end
            if obs !== nothing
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
                if HasMHD && g_src !== nothing
                    apply_obstacle_magnetic_bcs!(
                        g_src, lat_m, obs, vc, sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
            end
        end

        has_hall = HasMHD && sim.hall_di > zero(FT)
        has_glm = HasMHD && !isempty(fields.psi)
        d_psi_half = has_glm ? sqrt(sim.glm_damping) : one(FT)
        if sim.collision isa HRRCollision || has_hall
            @optional_timeit sim.timer "hrr_pull_moments_mhd" begin
                if use_cpu_fast
                    if has_glm
                        hrr_pull_moments_mhd_cpu!(
                            f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B,
                            grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask,
                            fields.psi, d_psi_half, Val(true),
                        )
                    else
                        hrr_pull_moments_mhd_cpu!(
                            f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B,
                            grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask,
                        )
                    end
                else
                    if has_glm
                        hrr_pull_moments_mhd_ka!(
                            sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B,
                            grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask,
                            fields.psi, d_psi_half, Val(true),
                        )
                    else
                        hrr_pull_moments_mhd_ka!(
                            sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B,
                            grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask,
                        )
                    end
                end
            end
            @optional_timeit sim.timer "hrr_grad_u" begin
                if sim.dist !== nothing
                    @optional_timeit sim.timer "mpi_halo" begin
                        if obs !== nothing || has_hall
                            _sync_macro_halos!(
                                sim.dist, sim.backend, sim.use_ka_on_cpu,
                                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                                Val(false), vmhd,
                            )
                        else
                            _sync_vel_only_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, fields.u)
                        end
                    end
                end
                if sim.collision isa HRRCollision
                    apply_velocity_bcs!(
                        fields.u, grid, sim.bcs, vc, sim.backend; use_ka = sim.use_ka_on_cpu
                    )
                end
                if has_hall
                    apply_magnetic_field_bcs!(
                        fields.B, grid, sim.bcs, vc, sim.backend; use_ka = sim.use_ka_on_cpu
                    )
                end
                if obs !== nothing
                    apply_obstacle_macro_bcs!(
                        fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                        obs, vc, vmhd, Val(false), sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
                if sim.collision isa HRRCollision
                    if use_cpu_fast
                        compute_grad_u_cpu!(sim.work.grad_u, fields.u, grid, vc, solid_mask)
                    else
                        compute_grad_u_ka!(sim.backend, sim.work.grad_u, fields.u, grid, vc, solid_mask)
                    end
                end
            end
            @optional_timeit sim.timer "hrr_collide_mhd" begin
                if use_cpu_fast
                    if has_glm
                        hrr_collide_mhd_cpu!(
                            f_dst, phi1_dst, phi2_dst, g_dst,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask, sim.hall_di,
                            fields.psi, sim.tau_psi, sim.glm_ch2, d_psi_half, Val(true),
                        )
                    else
                        hrr_collide_mhd_cpu!(
                            f_dst, phi1_dst, phi2_dst, g_dst,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask, sim.hall_di,
                        )
                    end
                else
                    if has_glm
                        hrr_collide_mhd_ka!(
                            sim.backend, f_dst, phi1_dst, phi2_dst, g_dst,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask, sim.hall_di,
                            fields.psi, sim.tau_psi, sim.glm_ch2, d_psi_half, Val(true),
                        )
                    else
                        hrr_collide_mhd_ka!(
                            sim.backend, f_dst, phi1_dst, phi2_dst, g_dst,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask, sim.hall_di,
                        )
                    end
                end
            end
        else
            @optional_timeit sim.timer "pull_collide_mhd" begin
                if use_cpu_fast
                    if has_glm
                        step_mhd_cpu!(
                            f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask,
                            fields.psi, sim.tau_psi, sim.glm_ch2, d_psi_half, Val(true),
                        )
                    else
                        step_mhd_cpu!(
                            f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask,
                        )
                    end
                else
                    if has_glm
                        step_mhd_ka!(
                            sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask,
                            fields.psi, sim.tau_psi, sim.glm_ch2, d_psi_half, Val(true),
                        )
                    else
                        step_mhd_ka!(
                            sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask,
                        )
                    end
                end
            end
        end
    end

    if !(sim.backend isa CPU)
        synchronize(sim.backend)
    end

    sim.parity = !sim.parity
    sim.step += 1
    sim.t += sim.dt
    return sim
end

"""
    total_magnetic_field(sim::Simulation) -> Array{FT}

Return total magnetic field `B_tot = B₀ + B₁` (or `B` when no splitting is active) as a host `Array`.
"""
function total_magnetic_field(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    HasMHD || throw(ArgumentError("Simulation does not have MHD enabled"))
    return SplitB0 ? (Array(sim.state.fields.B) .+ Array(sim.state.fields.B0)) : copy(Array(sim.state.fields.B))
end

"""
    run_simulation!(sim::Simulation; nsteps=nothing, t_end=nothing, callbacks=())

Run the simulation for `nsteps` lattice steps or until `sim.t >= t_end`.
"""
function run_simulation!(
        sim::Simulation; nsteps::Union{Nothing, Integer} = nothing, t_end::Union{Nothing, Real} = nothing, callbacks = ()
    )
    nsteps !== nothing || t_end !== nothing || throw(ArgumentError("Specify nsteps or t_end"))
    n_target = nsteps === nothing ? typemax(Int) : Int(nsteps)
    t_target = t_end === nothing ? typemax(sim.t) : typeof(sim.t)(t_end)

    count = 0
    while count < n_target && sim.t < t_target
        step!(sim)
        count += 1
        for cb in callbacks
            cb(sim)
        end
    end
    return sim
end

function Base.show(io::IO, sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    n_obs = sim.obstacles === nothing ? 0 : length(sim.obstacles.obstacles)
    comp_flag = sim.comp_params !== nothing
    n_lvl = num_levels(sim)
    has_iono = finest_level(sim).ionosphere !== nothing
    lvl_str = n_lvl > 1 ? ", levels=$n_lvl" : ""
    iono_str = has_iono ? ", iono=true" : ""
    print(
        io,
        "Simulation($(D)D$(C)C, $FT, N=$(sim.grid.N), comp=$comp_flag, mhd=$HasMHD, splitB0=$SplitB0, obs=$n_obs$(lvl_str)$(iono_str), step=$(sim.step), t=$(sim.t))",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    n_obs = sim.obstacles === nothing ? 0 : length(sim.obstacles.obstacles)
    comp_flag = sim.comp_params !== nothing
    n_lvl = num_levels(sim)
    has_iono = finest_level(sim).ionosphere !== nothing
    lvl_str = n_lvl > 1 ? ", levels=$n_lvl" : ""
    iono_str = has_iono ? ", ionosphere=true" : ""
    print(
        io,
        "Simulation{$(D)D$(C)C, $FT}(N=$(sim.grid.N), compressible=$comp_flag, mhd=$HasMHD, split_b0=$SplitB0, obstacles=$n_obs$(lvl_str)$(iono_str), step=$(sim.step), t=$(sim.t))",
    )
    return nothing
end

"""
    reset_timer!(sim::Simulation)
    reset_timer!(to::TimerOutput)

Reset timing counters on `sim.timer` (recursively across active nested levels; no-op if
`sim.timer === nothing`) or on `TimerOutput`.
"""
function TimerOutputs.reset_timer!(sim::Simulation)
    sim.timer === nothing || TimerOutputs.reset_timer!(sim.timer)
    if sim.fine isa NestedLevel
        TimerOutputs.reset_timer!(sim.fine.sim)
    elseif sim.fine isa NestedPatchGroup
        _foreach_patch(sim.fine.patches) do p
            p isa NestedLevel && TimerOutputs.reset_timer!(p.sim)
        end
    end
    return nothing
end

"""
    print_timer([io::IO = stdout, ] sim::Simulation; kwargs...)
    print_timer([io::IO = stdout, ] to::TimerOutput; kwargs...)

Print formatted `TimerOutputs` breakdown for `sim.timer` (or notify when profiling is disabled).
"""
function TimerOutputs.print_timer(io::IO, sim::Simulation; kwargs...)
    if sim.timer === nothing
        println(io, "Simulation timer profiling is disabled (construct Simulation(..., enable_timer=true)).")
        return nothing
    end
    TimerOutputs.print_timer(io, sim.timer; kwargs...)
    return nothing
end
TimerOutputs.print_timer(sim::Simulation; kwargs...) = TimerOutputs.print_timer(stdout, sim; kwargs...)

function Ionosphere.compute_cross_polar_cap_potential(sim::Simulation)
    leaf = finest_level(sim)
    if sim.dist === nothing
        leaf.ionosphere !== nothing || throw(ArgumentError("Simulation has no IonosphereModel attached."))
        return compute_cross_polar_cap_potential(leaf.ionosphere)
    end
    comm = sim.dist.comm
    has_any = global_reduce(leaf.ionosphere !== nothing ? 1 : 0, +, comm) > 0
    has_any || throw(ArgumentError("Simulation has no IonosphereModel attached."))
    loc = leaf.ionosphere !== nothing ? compute_cross_polar_cap_potential(leaf.ionosphere) : (north = 0.0, south = 0.0)
    return (
        north = global_reduce(Float64(loc.north), max, comm),
        south = global_reduce(Float64(loc.south), max, comm),
    )
end
