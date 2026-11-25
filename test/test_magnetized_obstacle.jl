using KernelAbstractions: CPU
using LingXiaoLBM
using Test

function _find_shock_x_2d(sim, rho_thr)
    ir = interior_ranges(sim.grid)
    h = sim.grid.halo
    iy = ir[2][length(ir[2]) ÷ 2]
    for ix in ir[1]
        sim.obstacles.solid_mask[ix, iy] && break
        if sim.state.fields.rho[ix, iy] > rho_thr
            x1 = cell_coord(sim.grid, 1, ix - h)
            if ix > first(ir[1])
                x0 = cell_coord(sim.grid, 1, ix - 1 - h)
                r0 = sim.state.fields.rho[ix - 1, iy]
                r1 = sim.state.fields.rho[ix, iy]
                return x0 + (rho_thr - r0) / max(r1 - r0, 1.0e-12) * (x1 - x0)
            end
            return x1
        end
    end
    return NaN
end

function _run_2d_bow(
        b_surf;
        N = (160, 120),
        bounds = ((-4.0, 4.0), (-3.0, 3.0)),
        nsteps = 1400,
        use_ka = false,
    )
    gamma = 5 / 3
    a_inf = 0.18
    M_inf = 1.55
    u_inf = M_inf * a_inf
    p_inf = a_inf^2 / gamma
    b_imf = 0.015
    R_obs = 0.25
    c_obs = (-0.6, 0.0)
    dx = (bounds[1][2] - bounds[1][1]) / N[1]
    D_lat = 2.0 * R_obs / dx
    mu_lat = u_inf * D_lat / 100.0
    tau_g = 0.5 + 3.0 * (u_inf * D_lat / 100.0)

    dip = LineDipole2D((0.0, -b_surf * R_obs^2), c_obs; r_min = 0.08)
    obs = CylinderObstacle(c_obs, R_obs; thermal_bc = :adiabatic, magnetic_bc = :insulating)
    bcs = DomainBoundaries(
        2;
        faces = (
            SupersonicInflowBoundary(
                1.0, (u_inf, 0.0), p_inf; B_in = (0.0, b_imf), dim = 2, n_comp = 2
            ),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )
    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = N,
        bounds = bounds,
        collision = HRRCollision(; tau = 0.56, sigma = 0.98),
        bcs = bcs,
        mhd = true,
        tau_g = tau_g,
        compressible = true,
        gamma = gamma,
        constant_transport = true,
        mu_visc = mu_lat,
        tau_max = 3.0,
        glm = true,
        glm_alpha = 0.15,
        shock_sensor = true,
        cubic_defect = true,
        field_splitting = dip,
        obstacles = obs,
        use_ka_on_cpu = use_ka,
    )
    init_fields!(
        sim;
        rho = 1.0,
        u = x -> begin
            r2 = (x[1] - c_obs[1])^2 + (x[2] - c_obs[2])^2
            s = clamp(1.0 - R_obs^2 / max(r2, R_obs^2), 0.0, 1.0)
            return (u_inf * s, 0.0)
        end,
        p = p_inf,
        B = (0.0, b_imf),
    )
    run_simulation!(sim; nsteps = nsteps)
    return sim
end

function _find_shock_x_3d(sim, rho_thr)
    ir = interior_ranges(sim.grid)
    h = sim.grid.halo
    iy = ir[2][length(ir[2]) ÷ 2]
    iz = ir[3][length(ir[3]) ÷ 2]
    for ix in ir[1]
        sim.obstacles.solid_mask[ix, iy, iz] && break
        if sim.state.fields.rho[ix, iy, iz] > rho_thr
            x1 = cell_coord(sim.grid, 1, ix - h)
            if ix > first(ir[1])
                x0 = cell_coord(sim.grid, 1, ix - 1 - h)
                r0 = sim.state.fields.rho[ix - 1, iy, iz]
                r1 = sim.state.fields.rho[ix, iy, iz]
                return x0 + (rho_thr - r0) / max(r1 - r0, 1.0e-12) * (x1 - x0)
            end
            return x1
        end
    end
    return NaN
end

function _run_3d_bow(
        b_surf;
        N = (64, 48, 48),
        bounds = ((-2.0, 2.0), (-1.5, 1.5), (-1.5, 1.5)),
        nsteps = 480,
        use_ka = false,
    )
    gamma = 5 / 3
    a_inf = 0.18
    M_inf = 1.55
    u_inf = M_inf * a_inf
    p_inf = a_inf^2 / gamma
    b_imf = 0.015
    R_obs = 0.3
    c_obs = (-0.5, 0.0, 0.0)
    dx = (bounds[1][2] - bounds[1][1]) / N[1]
    D_lat = 2.0 * R_obs / dx
    mu_lat = u_inf * D_lat / 80.0
    tau_g = 0.5 + 4.0 * (u_inf * D_lat / 80.0)

    dip = DipoleField((0.0, 0.0, -b_surf * R_obs^3), c_obs; r_min = 0.08)
    obs = SphereObstacle(c_obs, R_obs; thermal_bc = :adiabatic, magnetic_bc = :insulating)
    bcs = DomainBoundaries(
        3;
        faces = (
            SupersonicInflowBoundary(
                1.0, (u_inf, 0.0, 0.0), p_inf; B_in = (0.0, 0.0, b_imf), dim = 3, n_comp = 3
            ),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )
    sim = Simulation(
        CPU();
        dim = 3,
        n_comp = 3,
        N = N,
        bounds = bounds,
        collision = HRRCollision(; tau = 0.56, sigma = 0.98),
        bcs = bcs,
        mhd = true,
        tau_g = tau_g,
        compressible = true,
        gamma = gamma,
        constant_transport = true,
        mu_visc = mu_lat,
        tau_max = 3.0,
        glm = true,
        glm_alpha = 0.15,
        shock_sensor = true,
        cubic_defect = true,
        field_splitting = dip,
        obstacles = obs,
        use_ka_on_cpu = use_ka,
    )
    init_fields!(
        sim;
        rho = 1.0,
        u = x -> begin
            r3 = hypot(x[1] - c_obs[1], x[2] - c_obs[2], x[3] - c_obs[3])^3
            s = clamp(1.0 - R_obs^3 / max(r3, R_obs^3), 0.0, 1.0)
            return (u_inf * s, 0.0, 0.0)
        end,
        p = p_inf,
        B = (0.0, 0.0, b_imf),
    )
    run_simulation!(sim; nsteps = nsteps)
    return sim
end

@testset "2D & 3D Super-Alfvénic Magnetized Obstacle Bow Shock" begin
    @testset "2D2C Static Compressible Dipole Hydrostatic Balance" begin
        R_obs = 0.22
        b_surf = 0.16
        dip = LineDipole2D((0.0, -b_surf * R_obs^2), (0.0, 0.0); r_min = 0.08)
        obs = CylinderObstacle((0.0, 0.0), R_obs; thermal_bc = :adiabatic, magnetic_bc = :insulating)
        sim = Simulation(
            CPU();
            dim = 2,
            n_comp = 2,
            N = (48, 48),
            bounds = ((-1.0, 1.0), (-1.0, 1.0)),
            collision = HRRCollision(; tau = 0.65, sigma = 0.98),
            mhd = true,
            tau_g = 0.65,
            compressible = true,
            gamma = 5 / 3,
            cubic_defect = true,
            shock_sensor = true,
            glm = true,
            field_splitting = dip,
            obstacles = obs,
        )
        init_fields!(sim; rho = 1.0, u = (0.0, 0.0), T = 0.6, B = (0.0, 0.0))
        run_simulation!(sim; nsteps = 100)

        ir = interior_ranges(sim.grid)
        sm = sim.obstacles.solid_mask
        max_u = 0.0
        max_drho = 0.0
        max_b1 = 0.0
        for I in CartesianIndices(ir)
            sm[I] && continue
            max_u = max(max_u, hypot(sim.state.fields.u[I, 1], sim.state.fields.u[I, 2]))
            max_drho = max(max_drho, abs(sim.state.fields.rho[I] - 1.0))
            max_b1 = max(max_b1, hypot(sim.state.fields.B[I, 1], sim.state.fields.B[I, 2]))
        end
        @test sim.work.floor_hits[1] == 0
        @test max_u < 1.0e-12
        @test max_drho < 1.0e-12
        @test max_b1 < 1.0e-12
        @test maximum(abs, compute_obstacle_force(sim)) < 1.0e-12
        GC.gc(true)
    end

    @testset "2D2C Super-Alfvénic Cylinder Bow Shock & Dipole Standoff" begin
        c_hyper_m, hits_m, xsh_m, F_m, div_m = let sim = _run_2d_bow(0.18)
            vals = (
                sim.comp_params.c_hyper,
                sim.work.floor_hits[1],
                _find_shock_x_2d(sim, 1.25),
                compute_obstacle_force(sim),
                compute_divergence_B(sim),
            )
            vals
        end
        GC.gc(true)

        hits_u, xsh_u, F_u, div_u = let sim = _run_2d_bow(0.0)
            vals = (
                sim.work.floor_hits[1],
                _find_shock_x_2d(sim, 1.25),
                compute_obstacle_force(sim),
                compute_divergence_B(sim),
            )
            vals
        end
        GC.gc(true)

        @test c_hyper_m ≈ 0.25
        @test hits_m == 0 && hits_u == 0
        @test isfinite(xsh_m) && isfinite(xsh_u)
        @test xsh_m < -1.5 && xsh_u < -1.5
        @test xsh_m < xsh_u - 0.03
        @test F_m[1] > 1.15 * F_u[1]
        @test abs(F_m[2]) < 0.02 * F_m[1]
        @test div_m.l2 < 0.05 && div_u.l2 < 0.05

        drho, du, dE, dB = let
            s_cpu = _run_2d_bow(0.18; N = (48, 36), bounds = ((-2.0, 2.0), (-1.5, 1.5)), nsteps = 25, use_ka = false)
            s_ka = _run_2d_bow(0.18; N = (48, 36), bounds = ((-2.0, 2.0), (-1.5, 1.5)), nsteps = 25, use_ka = true)
            ir = interior_ranges(s_cpu.grid)
            (
                maximum(abs, s_cpu.state.fields.rho[ir...] .- s_ka.state.fields.rho[ir...]),
                maximum(abs, s_cpu.state.fields.u[ir..., :] .- s_ka.state.fields.u[ir..., :]),
                maximum(abs, s_cpu.state.fields.E_tot[ir...] .- s_ka.state.fields.E_tot[ir...]),
                maximum(abs, s_cpu.state.fields.B[ir..., :] .- s_ka.state.fields.B[ir..., :]),
            )
        end
        GC.gc(true)
        @test drho < 1.0e-12
        @test du < 1.0e-12
        @test dE < 1.0e-12
        @test dB < 1.0e-12
    end

    @testset "3D3C Super-Alfvénic Sphere Bow Shock & Dipole Standoff" begin
        c_hyper_m, hits_m, xsh_m, F_m, div_m = let sim = _run_3d_bow(0.2)
            vals = (
                sim.comp_params.c_hyper,
                sim.work.floor_hits[1],
                _find_shock_x_3d(sim, 1.25),
                compute_obstacle_force(sim),
                compute_divergence_B(sim),
            )
            vals
        end
        GC.gc(true)

        hits_u, xsh_u, F_u, div_u = let sim = _run_3d_bow(0.0)
            vals = (
                sim.work.floor_hits[1],
                _find_shock_x_3d(sim, 1.25),
                compute_obstacle_force(sim),
                compute_divergence_B(sim),
            )
            vals
        end
        GC.gc(true)

        @test c_hyper_m ≈ 0.25
        @test hits_m == 0 && hits_u == 0
        @test isfinite(xsh_m) && isfinite(xsh_u)
        @test xsh_m < -1.1 && xsh_u < -1.1
        @test xsh_m < xsh_u - 0.06
        @test F_m[1] > 1.2 * F_u[1]
        @test hypot(F_m[2], F_m[3]) < 0.02 * F_m[1]
        @test div_m.l2 < 0.05 && div_u.l2 < 0.05

        drho, du, dE, dB = let
            s_cpu = _run_3d_bow(0.2; N = (24, 18, 18), bounds = ((-2.0, 2.0), (-1.5, 1.5), (-1.5, 1.5)), nsteps = 15, use_ka = false)
            s_ka = _run_3d_bow(0.2; N = (24, 18, 18), bounds = ((-2.0, 2.0), (-1.5, 1.5), (-1.5, 1.5)), nsteps = 15, use_ka = true)
            ir = interior_ranges(s_cpu.grid)
            (
                maximum(abs, s_cpu.state.fields.rho[ir...] .- s_ka.state.fields.rho[ir...]),
                maximum(abs, s_cpu.state.fields.u[ir..., :] .- s_ka.state.fields.u[ir..., :]),
                maximum(abs, s_cpu.state.fields.E_tot[ir...] .- s_ka.state.fields.E_tot[ir...]),
                maximum(abs, s_cpu.state.fields.B[ir..., :] .- s_ka.state.fields.B[ir..., :]),
            )
        end
        GC.gc(true)
        @test drho < 1.0e-12
        @test du < 1.0e-12
        @test dE < 1.0e-12
        @test dB < 1.0e-12
    end
end
