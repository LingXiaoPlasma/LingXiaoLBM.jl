using Test
using KernelAbstractions: CPU
using LingXiaoLBM
using StaticArrays

@testset "Stage 1: Time-Varying Inflow & Magnetosphere Inner Shell BC" begin
    @testset "Option Validation" begin
        @test_throws ArgumentError CylinderObstacle((0.0, 0.0), 0.25; hydro_bc = :invalid)
        @test_throws ArgumentError CylinderObstacle((0.0, 0.0), 0.25; hydro_bc = :magnetosphere_inner, rho_wall = 0.0)
        @test_throws ArgumentError CylinderObstacle((0.0, 0.0), 0.25; hydro_bc = :magnetosphere_inner, p_wall = -0.01)
        @test_throws ArgumentError SphereObstacle((0.0, 0.0, 0.0), 0.25; hydro_bc = :invalid)
        @test_throws ArgumentError SphereObstacle((0.0, 0.0, 0.0), 0.25; hydro_bc = :magnetosphere_inner, rho_wall = -1.0)
        @test_throws ArgumentError SphereObstacle((0.0, 0.0, 0.0), 0.25; hydro_bc = :magnetosphere_inner, p_wall = 0.0)

        cyl_alias = CylinderObstacle((0.0, 0.0), 0.25; hydro_bc = :reservoir, rho_wall = 1.5, p_wall = 0.04)
        h_sym, r_w, p_w = obstacle_hydro_bc(cyl_alias, (0.25, 0.0))
        @test h_sym === :magnetosphere_inner
        @test r_w == 1.5
        @test p_w == 0.04

        # UnionObstacle delegation of obstacle_hydro_bc
        cyl_ns = CylinderObstacle((2.0, 0.0), 0.25; hydro_bc = :no_slip)
        u_obs = UnionObstacle(cyl_alias, cyl_ns)
        @test obstacle_hydro_bc(u_obs, SVector(0.25, 0.0)) == (:magnetosphere_inner, 1.5, 0.04)
        @test obstacle_hydro_bc(u_obs, SVector(2.25, 0.0))[1] === :no_slip

        # Gate invalid combinations cleanly with ArgumentError
        bcs_tv_ok = DomainBoundaries(
            1;
            faces = (
                SupersonicInflowBoundary((x, t) -> (rho = 1.0, u = (0.1,), p = 0.05); dim = 1, n_comp = 1),
                ExtrapolationOutflowBoundary(),
            ),
        )
        @test_throws ArgumentError Simulation(; dim = 1, n_comp = 1, N = 16, bcs = bcs_tv_ok, compressible = false)
        @test_throws ArgumentError Simulation(;
            dim = 2, n_comp = 2, N = (16, 16), bounds = ((-1.0, 1.0), (-1.0, 1.0)),
            obstacles = cyl_alias, compressible = false,
        )
        @test_throws ArgumentError Simulation(;
            dim = 2, n_comp = 2, N = (16, 16), bounds = ((-1.0, 1.0), (-1.0, 1.0)),
            obstacles = cyl_alias, compressible = true, compressible_scheme = :hermite,
        )

        bcs_bad_rho = DomainBoundaries(
            1;
            faces = (
                SupersonicInflowBoundary((x, t) -> (rho = -1.0, u = (0.1,), p = 0.05); dim = 1, n_comp = 1),
                ExtrapolationOutflowBoundary(),
            ),
        )
        @test_throws ArgumentError Simulation(;
            dim = 1, n_comp = 1, N = 16, bcs = bcs_bad_rho, compressible = true, compressible_scheme = :vectorial,
        )

        bcs_bad_p = DomainBoundaries(
            1;
            faces = (
                SupersonicInflowBoundary((x, t) -> (1.0, (0.1,), 0.0); dim = 1, n_comp = 1),
                ExtrapolationOutflowBoundary(),
            ),
        )
        @test_throws ArgumentError Simulation(;
            dim = 1, n_comp = 1, N = 16, bcs = bcs_bad_p, compressible = true, compressible_scheme = :vectorial,
        )
    end

    @testset "1D2C & 2D2C Time-Varying IMF Polarity Flip & Wave Propagation (:vectorial & :hermite)" begin
        # 1D2C vectorial M=4 supersonic MHD tangential discontinuity (smooth IMF B_y rotation + density ramp)
        Nx = 80
        u0 = 0.24
        c_s = 0.06
        gam = 5 / 3
        p0 = c_s^2 / gam
        b0 = 0.03
        inflow_1d = SupersonicInflowBoundary(
            (x, t) -> begin
                s = 0.5 * (1.0 + tanh((t - 70.0) / 20.0))
                rho_t = 1.0 + 0.4 * s
                By_t = b0 * (1.0 - 2.0 * s)
                p_t = p0 + 0.5 * (b0^2 - By_t^2)
                return (rho = rho_t, u = (u0, 0.0), p = p_t, B = (0.0, By_t))
            end;
            dim = 1,
            n_comp = 2,
        )
        bcs_1d = DomainBoundaries(1; faces = (inflow_1d, ExtrapolationOutflowBoundary()))
        sim_1d = Simulation(
            CPU();
            dim = 1,
            n_comp = 2,
            N = Nx,
            bcs = bcs_1d,
            mhd = true,
            tau_g = 0.52,
            mu_visc = 0.0,
            compressible = true,
            compressible_scheme = :vectorial,
            tau_v = 0.52,
            gamma = gam,
            shock_sensor = false,
        )
        init_fields!(sim_1d; rho = 1.0, u = (u0, 0.0), p = p0, B = (0.0, b0))
        h1 = sim_1d.grid.halo
        probe_ix = h1 + 24

        run_simulation!(sim_1d; nsteps = 40)
        @test sim_1d.work.floor_hits[1] == 0
        @test abs(sim_1d.state.fields.B[probe_ix, 2] - b0) < 1.0e-3
        @test abs(sim_1d.state.fields.rho[probe_ix] - 1.0) < 1.0e-3

        run_simulation!(sim_1d; nsteps = 300)
        @test sim_1d.work.floor_hits[1] == 0
        @test abs(sim_1d.state.fields.B[probe_ix, 2] - (-b0)) < 3.0e-3
        @test abs(sim_1d.state.fields.rho[probe_ix] - 1.4) < 0.02

        # 2D2C :hermite spatially + temporally varying inflow CPU vs KA parity
        inflow_2d = SupersonicInflowBoundary(
            (x, t) -> begin
                s = 0.5 * (1.0 + tanh((t - 6.0) / 3.0))
                rho_t = 1.0 + 0.08 * s * (1.0 + 0.1 * sin(2.0 * pi * x[2]))
                By_t = 0.02 * (1.0 - 2.0 * s)
                return (rho_t, (0.25, 0.0), 0.16^2 / gam, (0.0, By_t))
            end;
            dim = 2,
            n_comp = 2,
        )
        bcs_2d = DomainBoundaries(
            2;
            faces = (
                inflow_2d,
                ExtrapolationOutflowBoundary(),
                PeriodicBoundary(),
                PeriodicBoundary(),
            ),
        )
        build_h2(use_ka::Bool) = begin
            s = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (24, 12),
                bounds = ((0.0, 2.0), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.56, sigma = 0.98),
                bcs = bcs_2d,
                mhd = true,
                tau_g = 0.56,
                compressible = true,
                gamma = gam,
                glm = true,
                shock_sensor = false,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(s; rho = 1.0, u = (0.25, 0.0), p = 0.16^2 / gam, B = (0.0, 0.02))
            s
        end
        sh_cpu = build_h2(false)
        sh_ka = build_h2(true)
        run_simulation!(sh_cpu; nsteps = 16)
        run_simulation!(sh_ka; nsteps = 16)
        @test sh_cpu.work.floor_hits[1] == 0
        @test sh_ka.work.floor_hits[1] == 0
        ir2 = interior_ranges(sh_cpu.grid)
        @test maximum(abs, sh_cpu.state.fields.rho[ir2...] .- sh_ka.state.fields.rho[ir2...]) <= 1.0e-13
        @test maximum(abs, sh_cpu.state.fields.B[ir2..., :] .- sh_ka.state.fields.B[ir2..., :]) <= 1.0e-13
        @test sh_cpu.state.fields.B[first(ir2[1]) + 1, first(ir2[2]) + 3, 2] < 0.0

        # 2D3C :vectorial + SplitB0 time-varying inflow exactness across step!
        b0_2d3c = UniformBackgroundField((0.1, 0.0, 0.2))
        inflow_2d3c = SupersonicInflowBoundary(
            (x, t) -> (rho = 1.0, u = (0.05, 0.0, 0.1), p = 0.1, B = (0.02, 0.0, 0.04));
            dim = 2, n_comp = 3,
        )
        bcs_2d3c = DomainBoundaries(
            2;
            faces = (inflow_2d3c, ExtrapolationOutflowBoundary(), PeriodicBoundary(), PeriodicBoundary()),
        )
        sim_2d3c_vec = Simulation(
            CPU();
            dim = 2, n_comp = 3, N = (12, 8), bounds = ((0.0, 1.5), (0.0, 1.0)),
            bcs = bcs_2d3c, mhd = true, tau_g = 0.7, mu_visc = 0.0,
            field_splitting = b0_2d3c, compressible = true, compressible_scheme = :vectorial,
            tau_v = 0.7, gamma = gam, glm = true, shock_sensor = false,
        )
        init_fields!(sim_2d3c_vec; rho = 1.0, u = (0.05, 0.0, 0.1), p = 0.1, B = (0.02, 0.0, 0.04))
        run_simulation!(sim_2d3c_vec; nsteps = 3)
        @test sim_2d3c_vec.work.floor_hits[1] == 0
        ir23 = interior_ranges(sim_2d3c_vec.grid)
        @test maximum(abs, sim_2d3c_vec.state.fields.B[ir23..., 1] .- 0.02) < 1.0e-13
        @test maximum(abs, sim_2d3c_vec.state.fields.B[ir23..., 3] .- 0.04) < 1.0e-13
        @test maximum(abs, sim_2d3c_vec.state.fields.u[ir23..., 3] .- 0.1) < 1.0e-13

        # 2D3C :hermite + SplitB0 time-varying inflow exactness for phi1 ghost halo
        sim_2d3c_h = Simulation(
            CPU();
            dim = 2, n_comp = 3, N = (12, 8), bounds = ((0.0, 1.5), (0.0, 1.0)),
            collision = HRRCollision(; tau = 0.7), bcs = bcs_2d3c, mhd = true, tau_g = 0.7,
            field_splitting = b0_2d3c, compressible = true, compressible_scheme = :hermite,
            gamma = gam, glm = true, shock_sensor = false,
        )
        init_fields!(sim_2d3c_h; rho = 1.0, u = (0.05, 0.0, 0.1), p = 0.1, B = (0.02, 0.0, 0.04))
        h23 = sim_2d3c_h.grid.halo
        @test maximum(abs, sim_2d3c_h.state.phi[1].a[1:h23, :, :] .- sim_2d3c_h.state.phi[1].a[(h23 + 1):(h23 + 1), :, :]) < 1.0e-14
    end

    @testset "2D & 3D Strong-Dipole Hydrostatic Balance with :magnetosphere_inner" begin
        r_cyl = 0.25
        dip2 = LineDipole2D((0.0, 1.5 * r_cyl^2), (0.0, 0.0); r_min = 0.1)
        obs2 = CylinderObstacle(
            (0.0, 0.0), r_cyl;
            hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.05,
            magnetic_bc = :conducting,
        )
        sim2 = Simulation(
            CPU();
            dim = 2,
            n_comp = 2,
            N = (32, 32),
            bounds = ((-1.0, 1.0), (-1.0, 1.0)),
            mhd = true,
            field_splitting = dip2,
            obstacles = obs2,
            tau_g = 0.55,
            mu_visc = 0.0,
            compressible = true,
            compressible_scheme = :vectorial,
            boris_cA = 0.35,
            gamma = 5 / 3,
            glm = true,
            shock_sensor = false,
        )
        init_fields!(sim2; rho = 1.0, u = (0.0, 0.0), p = 0.05, B = (0.0, 0.0))
        run_simulation!(sim2; nsteps = 40)
        @test sim2.work.floor_hits[1] == 0
        ir2 = interior_ranges(sim2.grid)
        @test maximum(abs, sim2.state.fields.u[ir2..., :]) < 1.0e-13

        r_sph = 0.28
        dip3 = DipoleField((0.0, 0.0, 0.5 * 1.5 * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.1)
        obs3 = SphereObstacle(
            (0.0, 0.0, 0.0), r_sph;
            hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.05,
            magnetic_bc = :conducting,
        )
        sim3 = Simulation(
            CPU();
            dim = 3,
            n_comp = 3,
            N = (20, 20, 20),
            bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true,
            field_splitting = dip3,
            obstacles = obs3,
            tau_g = 0.55,
            mu_visc = 0.0,
            compressible = true,
            compressible_scheme = :vectorial,
            boris_cA = 0.25,
            gamma = 5 / 3,
            glm = true,
            shock_sensor = false,
        )
        init_fields!(sim3; rho = 1.0, u = (0.0, 0.0, 0.0), p = 0.05, B = (0.0, 0.0, 0.0))
        run_simulation!(sim3; nsteps = 30)
        @test sim3.work.floor_hits[1] == 0
        ir3 = interior_ranges(sim3.grid)
        @test maximum(abs, sim3.state.fields.u[ir3..., :]) < 1.0e-13
    end

    @testset "Wave Absorption vs Reflection: :magnetosphere_inner vs :no_slip" begin
        run_pulse(hbc::Symbol) = begin
            obs = CylinderObstacle(
                (0.0, 0.0), 0.25;
                hydro_bc = hbc, rho_wall = 1.0, p_wall = 0.05,
                thermal_bc = :adiabatic,
            )
            bcs = DomainBoundaries(
                2;
                faces = (
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                ),
            )
            sim = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (48, 48),
                bounds = ((-1.5, 1.5), (-1.5, 1.5)),
                bcs = bcs,
                obstacles = obs,
                mhd = false,
                mu_visc = 0.002,
                compressible = true,
                compressible_scheme = :vectorial,
                tau_v = 0.505,
                gamma = 1.4,
                shock_sensor = false,
            )
            init_fields!(
                sim;
                rho = x -> begin
                    r = hypot(x[1], x[2])
                    1.0 + 0.08 * exp(-((r - 0.55) / 0.08)^2)
                end,
                u = (0.0, 0.0),
                p = x -> begin
                    r = hypot(x[1], x[2])
                    0.05 * (1.0 + 1.4 * 0.08 * exp(-((r - 0.55) / 0.08)^2))
                end,
            )
            run_simulation!(sim; nsteps = 45)
            @test sim.work.floor_hits[1] == 0
            ir = interior_ranges(sim.grid)
            mask = sim.obstacles.solid_mask[ir...]
            ek = 0.0
            for j in axes(mask, 2), i in axes(mask, 1)
                mask[i, j] && continue
                ix, iy = ir[1][i], ir[2][j]
                r = hypot(cell_coord(sim.grid, 1, i), cell_coord(sim.grid, 2, j))
                if r < 0.75
                    ux = sim.state.fields.u[ix, iy, 1]
                    uy = sim.state.fields.u[ix, iy, 2]
                    ek += 0.5 * sim.state.fields.rho[ix, iy] * (ux * ux + uy * uy)
                end
            end
            ek
        end
        ek_res = run_pulse(:magnetosphere_inner)
        ek_wall = run_pulse(:no_slip)
        @test ek_res < 0.5 * ek_wall
    end

    @testset "2D2C M_inf = 8 Driven IMF Turning + Dynamic Pressure Pulse Past :magnetosphere_inner Dipole" begin
        rho_in0 = 1.0
        u_inf = 0.24
        c_s = 0.03
        gam = 5 / 3
        p_in = rho_in0 * c_s^2 / gam
        b_imf0 = 0.03
        r_cyl = 0.25
        dx = 4.2 / 84
        D_lat = 2.0 * r_cyl / dx
        mu_lat = u_inf * D_lat / 80.0
        tau_g = 0.5 + 3.0 * mu_lat

        inflow_sw = SupersonicInflowBoundary(
            (x, t) -> begin
                s = 0.5 * (1.0 + tanh((t - 120.0) / 15.0))
                rho_t = rho_in0 * (1.0 + 1.0 * s) # 2x dynamic-pressure pulse
                By_t = b_imf0 * (1.0 - 2.0 * s)   # northward -> southward IMF turning
                p_t = p_in * (rho_t / rho_in0) + 0.5 * (b_imf0^2 - By_t^2)
                return (rho = rho_t, u = (u_inf, 0.0), p = p_t, B = (0.0, By_t))
            end;
            dim = 2,
            n_comp = 2,
        )
        bcs = DomainBoundaries(
            2;
            faces = (
                inflow_sw,
                ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1),
                ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1),
                ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1),
            ),
        )
        bg = LineDipole2D((0.0, -0.6 * r_cyl^2), (0.0, 0.0); r_min = 0.1)
        obs = CylinderObstacle(
            (0.0, 0.0), r_cyl;
            hydro_bc = :magnetosphere_inner, rho_wall = 1.2, p_wall = 0.02,
            magnetic_bc = :conducting,
        )
        sim = Simulation(
            CPU();
            dim = 2,
            n_comp = 2,
            N = (84, 60),
            bounds = ((-2.0, 2.2), (-1.5, 1.5)),
            bcs = bcs,
            obstacles = obs,
            mhd = true,
            field_splitting = bg,
            tau_g = tau_g,
            constant_transport = true,
            mu_visc = mu_lat,
            compressible = true,
            compressible_scheme = :vectorial,
            boris_cA = 0.35,
            tau_v = 0.505,
            gamma = gam,
            glm = true,
            shock_sensor = true,
        )
        r_cav = 0.65
        init_fields!(
            sim;
            rho = x -> begin
                r = hypot(x[1], x[2])
                s = clamp((r - r_cyl) / (r_cav - r_cyl), 0.0, 1.0)^2
                return 1.2 * (1.0 - s) + rho_in0 * s
            end,
            u = x -> begin
                r = hypot(x[1], x[2])
                s = clamp((r - r_cyl) / (r_cav - r_cyl), 0.0, 1.0)^2
                return (u_inf * s, 0.0)
            end,
            p = x -> begin
                r = hypot(x[1], x[2])
                s = clamp((r - r_cyl) / (r_cav - r_cyl), 0.0, 1.0)^2
                return 0.02 * (1.0 - s) + p_in * s
            end,
            B = x -> begin
                r = hypot(x[1], x[2])
                s = clamp((r - r_cyl) / (r_cav - r_cyl), 0.0, 1.0)^2
                return (0.0, b_imf0 * s)
            end,
        )

        function _shock_x(s, thresh)
            ir = interior_ranges(s.grid)
            h = s.grid.halo
            jm = first(ir[2]) + div(length(ir[2]), 2)
            for ix in ir[1]
                s.obstacles.solid_mask[ix, jm] && break
                s.state.fields.rho[ix, jm] > thresh && return cell_coord(s.grid, 1, ix - h)
            end
            return Inf
        end

        run_simulation!(sim; nsteps = 150)
        @test sim.work.floor_hits[1] == 0
        x_sh_early = _shock_x(sim, 1.5)
        @test isfinite(x_sh_early) && x_sh_early < -0.5

        run_simulation!(sim; nsteps = 250)
        @test sim.work.floor_hits[1] == 0
        ir = interior_ranges(sim.grid)
        jm = first(ir[2]) + div(length(ir[2]), 2)
        # Upstream solar wind has rotated to southward IMF and doubled density
        @test sim.state.fields.B[first(ir[1]) + 4, jm, 2] < -0.02
        @test sim.state.fields.rho[first(ir[1]) + 4, jm] > 1.85
        # Higher dynamic pressure compresses bow shock inward
        x_sh_late = _shock_x(sim, 2.5)
        @test isfinite(x_sh_late) && x_sh_late > x_sh_early
    end

    @testset "3D3C Driven :magnetosphere_inner CPU vs KA & SimulatedMPIComm Parity" begin
        build_3d(use_ka::Bool; comm = nothing, procs = nothing) = begin
            r_sph = 0.25
            r_cav = 0.55
            inflow_3d = SupersonicInflowBoundary(
                (x, t) -> begin
                    s = 0.5 * (1.0 + tanh((t - 3.0) / 2.0))
                    rho_t = 1.0 + 0.1 * s * (1.0 + 0.05 * cos(pi * x[2]))
                    Bz_t = 0.02 * (1.0 - 2.0 * s)
                    return (rho = rho_t, u = (0.16, 0.0, 0.0), p = 0.002, B = (0.0, 0.0, Bz_t))
                end;
                dim = 3,
                n_comp = 3,
            )
            obs = SphereObstacle(
                (0.0, 0.0, 0.0), r_sph;
                hydro_bc = :magnetosphere_inner, rho_wall = 1.1, p_wall = 0.01,
                magnetic_bc = :conducting,
            )
            bg = DipoleField((0.0, 0.0, -0.3 * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.1)
            bcs = DomainBoundaries(
                3;
                faces = (
                    inflow_3d,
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
                N = (16, 12, 12),
                bounds = ((-1.0, 1.0), (-0.75, 0.75), (-0.75, 0.75)),
                bcs = bcs,
                obstacles = obs,
                mhd = true,
                field_splitting = bg,
                tau_g = 0.54,
                mu_visc = 0.002,
                compressible = true,
                compressible_scheme = :vectorial,
                boris_cA = 0.25,
                gamma = 5 / 3,
                glm = true,
                shock_sensor = true,
                use_ka_on_cpu = use_ka,
                comm = comm,
                procs = procs,
            )
            init_fields!(
                sim;
                rho = 1.0,
                u = x -> begin
                    r = hypot(x[1], x[2], x[3])
                    s = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
                    return (0.16 * s, 0.0, 0.0)
                end,
                p = 0.002,
                B = (0.0, 0.0, 0.02),
            )
            sim
        end

        s_cpu = build_3d(false)
        s_ka = build_3d(true)
        run_simulation!(s_cpu; nsteps = 8)
        run_simulation!(s_ka; nsteps = 8)
        @test s_cpu.work.floor_hits[1] == 0
        @test s_ka.work.floor_hits[1] == 0
        ir = interior_ranges(s_cpu.grid)
        @test maximum(abs, s_cpu.state.fields.rho[ir...] .- s_ka.state.fields.rho[ir...]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.u[ir..., :] .- s_ka.state.fields.u[ir..., :]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.B[ir..., :] .- s_ka.state.fields.B[ir..., :]) <= 1.0e-13
        F_cpu = compute_obstacle_force(s_cpu)
        @test maximum(abs, F_cpu .- compute_obstacle_force(s_ka)) <= 1.0e-13

        for procs in ((2, 1, 1), (2, 2, 1))
            comms = LingXiaoLBM.make_simulated_comms(prod(procs))
            res = LingXiaoLBM.run_simulated_ranks(
                c -> begin
                    s = build_3d(false; comm = c, procs = procs)
                    run_simulation!(s; nsteps = 8)
                    f_loc = compute_obstacle_force(s)
                    return (s, f_loc)
                end,
                comms,
            )
            for (s, f_loc) in res
                part = s.dist.partition
                lir = interior_ranges(s.grid)
                gx = part.global_ranges[1] .+ s_cpu.grid.halo
                gy = part.global_ranges[2] .+ s_cpu.grid.halo
                gz = part.global_ranges[3] .+ s_cpu.grid.halo
                @test maximum(abs, s.state.fields.rho[lir...] .- s_cpu.state.fields.rho[gx, gy, gz]) <= 1.0e-13
                @test maximum(abs, s.state.fields.B[lir..., :] .- s_cpu.state.fields.B[gx, gy, gz, :]) <= 1.0e-13
                @test maximum(abs, f_loc .- F_cpu) <= 1.0e-13
            end
        end
    end
end
