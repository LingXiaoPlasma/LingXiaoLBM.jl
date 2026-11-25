using Test
using KernelAbstractions
using StaticArrays
using LingXiaoLBM

function _tc_exact_vel(r::Real, R1::Real, R2::Real, u1::Real)
    omega1 = u1 / R1
    a = -omega1 * R1^2 / (R2^2 - R1^2)
    b = omega1 * R1^2 * R2^2 / (R2^2 - R1^2)
    return a * r + b / r
end

function _run_tc_convergence(mode::Symbol)
    coll = TRTCollision(; tau = 1.0, magic = 3 / 16)
    R1, R2 = 0.2, 0.44
    u1 = 0.002
    c0 = (0.5, 0.5)
    errs = Float64[]
    for N in (40, 80, 160)
        obs1 = CylinderObstacle(c0, R1; omega = u1 / R1)
        obs2 = CylinderObstacle(c0, R2; omega = 0.0, invert = true)
        sim = Simulation(
            CPU();
            dim = 2,
            N = (N, N),
            bounds = ((0.0, 1.0), (0.0, 1.0)),
            collision = coll,
            obstacles = (obs1, obs2),
            obstacle_mode = mode,
        )
        init_fields!(
            sim;
            rho = 1.0,
            u = x -> begin
                rx, ry = x[1] - c0[1], x[2] - c0[2]
                r = hypot(rx, ry)
                if R1 <= r <= R2 && r > 0.0
                    ut = _tc_exact_vel(r, R1, R2, u1)
                    return (-ut * ry / r, ut * rx / r)
                end
                return (0.0, 0.0)
            end,
        )
        nsteps = N == 40 ? 2000 : (N == 80 ? 5000 : 14000)
        run_simulation!(sim; nsteps = nsteps)

        ir = interior_ranges(sim.grid)
        h = sim.grid.halo
        sm = sim.obstacles.solid_mask
        err_sq = 0.0
        ref_sq = 0.0
        for I in CartesianIndices(ir)
            sm[I] && continue
            x = SVector(cell_coord(sim.grid, 1, I[1] - h), cell_coord(sim.grid, 2, I[2] - h))
            rx, ry = x[1] - c0[1], x[2] - c0[2]
            r = hypot(rx, ry)
            R1 <= r <= R2 || continue
            ut = _tc_exact_vel(r, R1, R2, u1)
            err_sq += (sim.state.fields.u[I, 1] + ut * ry / r)^2 + (sim.state.fields.u[I, 2] - ut * rx / r)^2
            ref_sq += ut^2
        end
        push!(errs, sqrt(err_sq / ref_sq))
    end
    return errs
end

@testset "SDF Obstacles & Bouzidi Curved-Wall Physics" begin
    @testset "Obstacle Geometry Primitives & Bisection Accuracy" begin
        c2 = CylinderObstacle((0.5, 0.5), 0.2; omega = 0.1, thermal_bc = :isothermal, T_wall = 1.2)
        @test signed_distance(c2, SVector(0.5, 0.5)) ≈ -0.2
        @test signed_distance(c2, SVector(0.7, 0.5)) ≈ 0.0 atol = 1.0e-15
        @test is_solid(c2, SVector(0.6, 0.5))
        @test !is_solid(c2, SVector(0.75, 0.5))
        @test obstacle_normal(c2, SVector(0.8, 0.5)) ≈ SVector(1.0, 0.0)
        @test obstacle_velocity(c2, SVector(0.7, 0.5), Val(2)) ≈ SVector(0.0, 0.02)
        @test obstacle_temperature(c2, SVector(0.7, 0.5)) == (:isothermal, 1.2)

        c2_inv = CylinderObstacle((0.5, 0.5), 0.4; invert = true)
        @test signed_distance(c2_inv, SVector(0.5, 0.5)) ≈ 0.4
        @test !is_solid(c2_inv, SVector(0.5, 0.5))
        @test is_solid(c2_inv, SVector(0.95, 0.5))
        @test obstacle_normal(c2_inv, SVector(0.9, 0.5)) ≈ SVector(-1.0, 0.0)

        c3_fin = CylinderObstacle((0.0, 0.0, 0.0), 0.3; axis = :y, height = 0.8, omega = 0.2)
        @test signed_distance(c3_fin, SVector(0.0, 0.0, 0.0)) < 0.0
        @test signed_distance(c3_fin, SVector(0.0, 0.5, 0.0)) ≈ 0.1
        @test obstacle_velocity(c3_fin, SVector(0.0, 0.0, 0.3), Val(3)) ≈ SVector(0.06, 0.0, 0.0)

        sph = SphereObstacle((0.5, 0.5, 0.5), 0.25; omega = (0.0, 0.0, 0.1))
        @test signed_distance(sph, SVector(0.5, 0.5, 0.75)) ≈ 0.0 atol = 1.0e-15
        @test obstacle_normal(sph, SVector(0.5, 0.8, 0.5)) ≈ SVector(0.0, 1.0, 0.0)
        @test obstacle_velocity(sph, SVector(0.75, 0.5, 0.5), Val(3)) ≈ SVector(0.0, 0.025, 0.0)

        bx1 = BoxObstacle((0.5,), (0.15,))
        @test signed_distance(bx1, SVector(0.5)) ≈ -0.15
        @test signed_distance(bx1, SVector(0.7)) ≈ 0.05
        bx3 = BoxObstacle((0.5, 0.5, 0.5), (0.1, 0.2, 0.3))
        @test signed_distance(bx3, SVector(0.7, 0.7, 0.8)) ≈ 0.1

        ell = EllipsoidObstacle((0.5, 0.5), (0.3, 0.15))
        @test signed_distance(ell, SVector(0.8, 0.5)) ≈ 0.0 atol = 1.0e-15
        @test signed_distance(ell, SVector(0.5, 0.65)) ≈ 0.0 atol = 1.0e-15
        @test signed_distance(ell, SVector(0.5, 0.5)) < 0.0

        vox = falses(16, 16)
        vox[7:10, 7:10] .= true
        grid2 = UniformGrid((16, 16); bounds = ((0.0, 1.0), (0.0, 1.0)))
        m_obs = MaskObstacle(vox, grid2.origin, grid2.dx)
        @test is_solid(m_obs, SVector(cell_coord(grid2, 1, 8), cell_coord(grid2, 2, 8)))
        @test !is_solid(m_obs, SVector(cell_coord(grid2, 1, 3), cell_coord(grid2, 2, 3)))

        custom = CustomSDFObstacle(x -> hypot(x[1] - 0.5, x[2] - 0.5) - 0.15; dim = 2)
        @test signed_distance(custom, SVector(0.65, 0.5)) ≈ 0.0 atol = 1.0e-15
        @test isapprox(obstacle_normal(custom, SVector(0.65, 0.5)), SVector(1.0, 0.0); atol = 1.0e-6)

        uni = CompositeObstacle(bx3, sph)
        @test is_solid(uni, SVector(0.5, 0.75, 0.5))

        # Test exact surface bisection & discrete divergence-free surface vector closure
        sim_b = Simulation(
            CPU();
            dim = 2,
            N = (48, 48),
            bounds = ((0.0, 1.0), (0.0, 1.0)),
            obstacles = CylinderObstacle((0.49, 0.51), 0.19),
        )
        links = sim_b.obstacles.links_f
        lat = sim_b.lattice
        dS_sum = zero(SVector{2, Float64})
        max_rad_err = 0.0
        for l in 1:links.n_links
            xw = SVector(links.cut_pos[l, 1], links.cut_pos[l, 2])
            max_rad_err = max(max_rad_err, abs(hypot(xw[1] - 0.49, xw[2] - 0.51) - 0.19))
            i = links.dir_i[l]
            dS_sum += -2.0 * lat.w[i] * lat.inv_cs2 * SVector(Float64(lat.c[1, i]), Float64(lat.c[2, i]))
        end
        @test max_rad_err < 1.0e-12
        @test maximum(abs, dS_sum) < 1.0e-14

        # MaskObstacle builds exact q = 0.5 halfway cut links
        sim_mask = Simulation(CPU(); dim = 2, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)), obstacles = m_obs)
        @test all(q -> isapprox(q, 0.5; atol = 1.0e-9), sim_mask.obstacles.links_f.q)

        # Galilean shift U0 != 0 is rejected when internal obstacles are active
        @test_throws ArgumentError Simulation(
            CPU();
            dim = 2,
            N = (16, 16),
            bounds = ((0.0, 1.0), (0.0, 1.0)),
            compressible = true,
            U0 = (1, 0),
            obstacles = custom,
        )
    end

    @testset "Galilean-Invariant Zero Force & Torque on Uniform MHD Stream" begin
        for obs_pair in (
                (
                    CylinderObstacle((0.48, 0.52), 0.16; velocity = (0.02, -0.01), magnetic_bc = :insulating, B_wall = (0.04, -0.02)),
                    CylinderObstacle((0.48, 0.52), 0.16; velocity = (0.0, 0.0), magnetic_bc = :insulating, B_wall = (0.0, 0.0)),
                ),
                (
                    EllipsoidObstacle((0.5, 0.5), (0.2, 0.12); velocity = (0.02, -0.01), magnetic_bc = :insulating, B_wall = (0.04, -0.02)),
                    EllipsoidObstacle((0.5, 0.5), (0.2, 0.12); velocity = (0.0, 0.0), magnetic_bc = :insulating, B_wall = (0.0, 0.0)),
                ),
            )
            obs_mov, obs_stat = obs_pair
            sim = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (48, 48),
                bounds = ((0.0, 1.0), (0.0, 1.0)),
                collision = BGKCollision(; tau = 0.8),
                mhd = true,
                obstacles = obs_mov,
            )
            sim0 = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (48, 48),
                bounds = ((0.0, 1.0), (0.0, 1.0)),
                collision = BGKCollision(; tau = 0.8),
                mhd = true,
                obstacles = obs_stat,
            )
            init_fields!(sim; rho = 1.0, u = (0.02, -0.01), B = (0.04, -0.02))
            init_fields!(sim0; rho = 1.0, u = (0.0, 0.0), B = (0.0, 0.0))
            @test maximum(abs, compute_obstacle_force(sim)) < 1.0e-14
            tau0 = compute_obstacle_torque(sim0)
            @test abs(compute_obstacle_torque(sim) - tau0) < 1.0e-6
            run_simulation!(sim; nsteps = 30)
            @test maximum(abs, compute_obstacle_force(sim)) < 1.0e-14
            @test abs(compute_obstacle_torque(sim) - tau0) < 1.0e-6
        end
    end

    @testset "Concentric Taylor-Couette Annular Convergence & Torque Balance" begin
        errs_lin = _run_tc_convergence(:bouzidi_linear)
        errs_quad = _run_tc_convergence(:bouzidi_quadratic)
        errs_bb = _run_tc_convergence(:bounce_back)

        ord_lin_overall = log2(errs_lin[1] / errs_lin[3]) / 2
        ord_lin_fine = log2(errs_lin[2] / errs_lin[3])
        ord_quad_overall = log2(errs_quad[1] / errs_quad[3]) / 2
        ord_bb_fine = log2(errs_bb[2] / errs_bb[3])

        @test ord_lin_overall >= 1.8
        @test ord_lin_fine >= 1.9
        @test ord_quad_overall >= 1.85
        @test 0.85 <= ord_bb_fine <= 1.25
        @test errs_lin[3] < 0.05 * errs_bb[3]
        @test errs_quad[3] < 0.1 * errs_bb[3]

        # Steady analytical hydrodynamic torque verification on inner & outer cylinders
        tau_f = 0.8
        R1, R2, u1, c0 = 0.2, 0.44, 0.02, (0.5, 0.5)
        obs1 = CylinderObstacle(c0, R1; omega = u1 / R1)
        obs2 = CylinderObstacle(c0, R2; omega = 0.0, invert = true)
        sim_t = Simulation(
            CPU();
            dim = 2,
            N = (80, 80),
            bounds = ((0.0, 1.0), (0.0, 1.0)),
            collision = TRTCollision(; tau = tau_f, magic = 3 / 16),
            obstacles = (obs1, obs2),
            obstacle_mode = :bouzidi_linear,
        )
        init_fields!(sim_t; rho = 1.0, u = (0.0, 0.0))
        run_simulation!(sim_t; nsteps = 8000)

        t1 = compute_obstacle_torque(sim_t, c0; obstacle_id = 1, scale = :grid)
        t2 = compute_obstacle_torque(sim_t, c0; obstacle_id = 2, scale = :grid)
        nu_lat = sim_t.lattice.cs2 * (tau_f - 0.5)
        t_exact = -4.0 * pi * 1.0 * nu_lat * sim_t.grid.dx * u1 * R1 * R2^2 / (R2^2 - R1^2)
        @test abs(t1 - t_exact) / abs(t_exact) < 0.01
        @test abs(t2 + t_exact) / abs(t_exact) < 0.01
        @test abs(t1 + t2) / abs(t_exact) < 0.01
    end

    @testset "Curved Thermal Cylinder Conduction" begin
        R1, R2 = 0.18, 0.42
        T1, T2 = 1.0, 1.1
        c0 = (0.5, 0.5)
        obs1_th = CylinderObstacle(c0, R1; thermal_bc = :isothermal, T_wall = T1)
        obs2_th = CylinderObstacle(c0, R2; thermal_bc = :isothermal, T_wall = T2, invert = true)
        sim_th = Simulation(
            CPU();
            dim = 2,
            n_comp = 2,
            N = (64, 64),
            bounds = ((0.0, 1.0), (0.0, 1.0)),
            collision = HRRCollision(; tau = 0.8),
            compressible = true,
            prandtl = 0.71,
            obstacles = (obs1_th, obs2_th),
            obstacle_mode = :bouzidi_linear,
        )
        init_fields!(
            sim_th;
            p = 1.0 / 3.0,
            u = (0.0, 0.0),
            T = x -> begin
                r = hypot(x[1] - c0[1], x[2] - c0[2])
                (R1 <= r <= R2) ? T1 + (T2 - T1) * log(r / R1) / log(R2 / R1) : 1.0
            end,
        )
        run_simulation!(sim_th; nsteps = 2500)
        @test sim_th.work.floor_hits[1] == 0

        ir = interior_ranges(sim_th.grid)
        h = sim_th.grid.halo
        sm = sim_th.obstacles.solid_mask
        err_t = 0.0
        ref_t = 0.0
        for I in CartesianIndices(ir)
            sm[I] && continue
            x = SVector(cell_coord(sim_th.grid, 1, I[1] - h), cell_coord(sim_th.grid, 2, I[2] - h))
            r = hypot(x[1] - c0[1], x[2] - c0[2])
            R1 <= r <= R2 || continue
            T_ex = T1 + (T2 - T1) * log(r / R1) / log(R2 / R1)
            err_t += (sim_th.state.fields.T[I] - T_ex)^2
            ref_t += (T_ex - T1)^2
        end
        @test sqrt(err_t / ref_t) < 0.01
    end

    @testset "2D2C Curved MHD Cylinder & 3D3C Sphere CPU vs KA Parity" begin
        for mbc in (:insulating, :prescribed_B, :conducting, :neumann)
            bw = mbc === :prescribed_B ? (0.0, 0.05) : (0.0, 0.0)
            obs_m = CylinderObstacle((0.5, 0.5), 0.18; magnetic_bc = mbc, B_wall = bw)
            sim_m = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (40, 40),
                bounds = ((0.0, 1.0), (0.0, 1.0)),
                mhd = true,
                field_splitting = UniformBackgroundField((0.0, 0.05)),
                tau_g = 0.75,
                obstacles = obs_m,
            )
            init_fields!(sim_m; rho = 1.0, u = (0.0, 0.0), B = (0.0, 0.0))
            run_simulation!(sim_m; nsteps = 80)
            ir = interior_ranges(sim_m.grid)
            sm = sim_m.obstacles.solid_mask
            max_B1 = maximum(abs(sim_m.state.fields.B[I, a]) for I in CartesianIndices(ir), a in 1:2 if !sm[I])
            @test max_B1 < 1.0e-13
        end

        # 3D3C Compressible MHD + GLM + SphereObstacle CPU vs KA parity
        sph = SphereObstacle((0.5, 0.5, 0.5), 0.18; velocity = (0.01, 0.0, 0.0), thermal_bc = :isothermal, T_wall = 1.05, magnetic_bc = :conducting)
        sim_cpu = Simulation(
            CPU();
            dim = 3,
            n_comp = 3,
            N = (16, 16, 16),
            bounds = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
            collision = HRRCollision(; tau = 0.7),
            mhd = true,
            tau_g = 0.7,
            compressible = true,
            glm = true,
            shock_sensor = true,
            obstacles = sph,
            use_ka_on_cpu = false,
        )
        sim_ka = Simulation(
            CPU();
            dim = 3,
            n_comp = 3,
            N = (16, 16, 16),
            bounds = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
            collision = HRRCollision(; tau = 0.7),
            mhd = true,
            tau_g = 0.7,
            compressible = true,
            glm = true,
            shock_sensor = true,
            obstacles = sph,
            use_ka_on_cpu = true,
        )
        init_fields!(sim_cpu; rho = 1.0, u = (0.02, 0.0, 0.0), T = 1.0, B = (0.0, 0.03, 0.0))
        init_fields!(sim_ka; rho = 1.0, u = (0.02, 0.0, 0.0), T = 1.0, B = (0.0, 0.03, 0.0))
        run_simulation!(sim_cpu; nsteps = 12)
        run_simulation!(sim_ka; nsteps = 12)

        @test maximum(abs, sim_cpu.state.fields.rho .- sim_ka.state.fields.rho) < 1.0e-12
        @test maximum(abs, sim_cpu.state.fields.u .- sim_ka.state.fields.u) < 1.0e-12
        @test maximum(abs, sim_cpu.state.fields.T .- sim_ka.state.fields.T) < 1.0e-12
        @test maximum(abs, sim_cpu.state.fields.B .- sim_ka.state.fields.B) < 1.0e-12
        @test maximum(abs, sim_cpu.state.fields.psi .- sim_ka.state.fields.psi) < 1.0e-12
        @test maximum(abs, compute_obstacle_force(sim_cpu) .- compute_obstacle_force(sim_ka)) < 1.0e-12
        GC.gc()
    end
end
