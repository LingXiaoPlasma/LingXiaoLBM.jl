using Test
using KernelAbstractions
using LingXiaoLBM

@testset "Schäfer-Turek 2D Cylinder Wake & Sponge Outflow" begin
    @testset "Sponge Outflow CPU vs KA Parity (2D & 3D)" begin
        bcs2 = DomainBoundaries(
            2;
            faces = (
                RegularizedInflowBoundary((0.04, 0.0)),
                ExtrapolationOutflowBoundary(; sponge_width = 8, sigma_sponge = 0.2),
                BounceBackBoundary((0.0, 0.0)),
                BounceBackBoundary((0.0, 0.0)),
            ),
        )
        obs2 = CylinderObstacle((0.6, 0.5), 0.18)
        sim_cpu = Simulation(
            CPU();
            dim = 2,
            N = (32, 16),
            bounds = ((0.0, 2.0), (0.0, 1.0)),
            collision = TRTCollision(; tau = 0.7),
            bcs = bcs2,
            obstacles = obs2,
        )
        sim_ka = Simulation(
            CPU();
            dim = 2,
            N = (32, 16),
            bounds = ((0.0, 2.0), (0.0, 1.0)),
            collision = TRTCollision(; tau = 0.7),
            bcs = bcs2,
            obstacles = obs2,
            use_ka_on_cpu = true,
        )
        init_fields!(sim_cpu; rho = 1.0, u = (0.04, 0.0))
        init_fields!(sim_ka; rho = 1.0, u = (0.04, 0.0))
        run_simulation!(sim_cpu; nsteps = 25)
        run_simulation!(sim_ka; nsteps = 25)
        ir2 = interior_ranges(sim_cpu.grid)
        @test maximum(abs, sim_cpu.state.fields.rho[ir2...] .- sim_ka.state.fields.rho[ir2...]) < 1.0e-13
        @test maximum(abs, sim_cpu.state.fields.u[ir2..., :] .- sim_ka.state.fields.u[ir2..., :]) < 1.0e-13

        bcs3 = DomainBoundaries(
            3;
            faces = (
                RegularizedInflowBoundary((0.03, 0.0, 0.0)),
                ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.2),
                FreeSlipBoundary(),
                FreeSlipBoundary(),
                FreeSlipBoundary(),
                FreeSlipBoundary(),
            ),
        )
        sim3_cpu = Simulation(CPU(); dim = 3, N = (12, 6, 6), bcs = bcs3)
        sim3_ka = Simulation(CPU(); dim = 3, N = (12, 6, 6), bcs = bcs3, use_ka_on_cpu = true)
        init_fields!(sim3_cpu; rho = 1.0, u = (0.03, 0.0, 0.0))
        init_fields!(sim3_ka; rho = 1.0, u = (0.03, 0.0, 0.0))
        run_simulation!(sim3_cpu; nsteps = 12)
        run_simulation!(sim3_ka; nsteps = 12)
        ir3 = interior_ranges(sim3_cpu.grid)
        @test maximum(abs, sim3_cpu.state.fields.u[ir3..., :] .- sim3_ka.state.fields.u[ir3..., :]) < 1.0e-13
        GC.gc()
    end

    @testset "Schäfer-Turek 2D-1 Steady Cylinder (Re = 20)" begin
        H = 0.41
        L = 2.2
        D_c = 0.1
        R = 0.05
        xc = 0.2
        yc = 0.2
        dx = 0.005
        N = (440, 82)
        D_c_lat = D_c / dx
        U_mean = 0.02
        U_max = 1.5 * U_mean
        nu_lat = U_mean * D_c_lat / 20.0
        tau = 0.5 + 3.0 * nu_lat

        bcs = DomainBoundaries(
            2;
            faces = (
                RegularizedInflowBoundary(x -> (4.0 * U_max * x[2] * (H - x[2]) / (H * H), 0.0)),
                ExtrapolationOutflowBoundary(; sponge_width = 32, sigma_sponge = 0.15),
                BounceBackBoundary((0.0, 0.0)),
                BounceBackBoundary((0.0, 0.0)),
            ),
        )
        obs = CylinderObstacle((xc, yc), R)
        sim = Simulation(
            CPU();
            dim = 2,
            N = N,
            bounds = ((0.0, L), (0.0, H)),
            collision = TRTCollision(; tau = tau, magic = 3 / 16),
            bcs = bcs,
            obstacles = obs,
            obstacle_mode = :bouzidi_linear,
        )

        # Initialize divergence-free potential-modulated Poiseuille + steady pressure gradient
        dp_chan = 12.0 * nu_lat * U_mean * N[1] / (N[2]^2)
        dp_cyl = 0.5 * U_mean^2 * D_c_lat * 5.58 / N[2]
        init_fields!(
            sim;
            rho = x -> 1.0 + 3.0 * dp_chan * (1.0 - x[1] / L) +
                3.0 * dp_cyl * 0.5 * (1.0 - tanh((x[1] - xc) / 0.08)),
            u = x -> begin
                u_p = 4.0 * U_max * x[2] * (H - x[2]) / (H * H)
                rx = x[1] - xc
                ry = x[2] - yc
                r2 = max(rx * rx + ry * ry, R * R)
                fac = (R * R) / r2
                (u_p * (1.0 - fac * (rx * rx - ry * ry) / r2), u_p * (-fac * 2.0 * rx * ry / r2))
            end,
        )

        denom = 0.5 * 1.0 * U_mean^2 * D_c_lat
        run_simulation!(sim; nsteps = 12000)

        cd_samples = Float64[]
        cl_samples = Float64[]
        for _ in 1:40
            run_simulation!(sim; nsteps = 75)
            F = compute_obstacle_force(sim; scale = :lattice)
            push!(cd_samples, F[1] / denom)
            push!(cl_samples, F[2] / denom)
        end
        C_D = sum(cd_samples) / length(cd_samples)
        C_L = sum(cl_samples) / length(cl_samples)
        F_lat = compute_obstacle_force(sim; scale = :lattice)
        F_grid = compute_obstacle_force(sim; scale = :grid)

        @test !any(isnan, sim.state.fields.rho)
        @test isapprox(F_grid[1], F_lat[1] * dx; rtol = 1.0e-13)
        @test 5.5 <= C_D <= 5.65
        @test 0.008 <= C_L <= 0.013
        @test abs(cd_samples[end] - cd_samples[end ÷ 2]) < 0.05
        GC.gc()
    end

    @testset "Unsteady Kármán Vortex Street (Re = 100)" begin
        D_c = 1.0
        R = 0.5
        D_lat = 14.0
        dx = 1.0 / D_lat
        L = 24.0
        H = 38.0
        x_cyl = 10.0
        y_cyl = 0.5 * H
        N = (round(Int, L * D_lat), round(Int, H * D_lat))
        U_0 = 0.08
        nu_lat = U_0 * D_lat / 100.0
        tau = 0.5 + 3.0 * nu_lat

        bcs = DomainBoundaries(
            2;
            faces = (
                RegularizedInflowBoundary((U_0, 0.0)),
                ExtrapolationOutflowBoundary(; sponge_width = 32, sigma_sponge = 0.2),
                FreeSlipBoundary(),
                FreeSlipBoundary(),
            ),
        )
        obs = CylinderObstacle((x_cyl, y_cyl), R)
        sim = Simulation(
            CPU();
            dim = 2,
            N = N,
            bounds = ((0.0, L), (0.0, H)),
            collision = HRRCollision(; tau = tau, sigma = 0.98),
            bcs = bcs,
            obstacles = obs,
            obstacle_mode = :bouzidi_linear,
        )
        init_fields!(
            sim;
            rho = 1.0,
            u = x -> begin
                rx = x[1] - x_cyl
                ry = x[2] - y_cyl
                r2 = max(rx * rx + ry * ry, R * R)
                fac = (R * R) / r2
                ux = U_0 * (1.0 - fac * (rx * rx - ry * ry) / r2)
                uy = U_0 * (-fac * 2.0 * rx * ry / r2) +
                    0.16 * U_0 * exp(-((x[1] - (x_cyl + 1.5))^2 + (x[2] - y_cyl)^2))
                (ux, uy)
            end,
        )

        denom = 0.5 * 1.0 * U_0^2 * D_lat
        T_est = round(Int, D_lat / (0.165 * U_0))
        run_simulation!(sim; nsteps = 10 * T_est)

        cd_samples = Float64[]
        cl_samples = Float64[]
        cl_crossings = Float64[]
        uy_crossings = Float64[]

        h = sim.grid.halo
        ip = h + round(Int, (x_cyl + 2.5) / dx)
        jp = h + round(Int, y_cyl / dx)
        cl_prev = compute_obstacle_force(sim; scale = :lattice)[2] / denom
        uy_prev = sim.state.fields.u[ip, jp, 2]
        armed_cl = cl_prev < -0.1
        armed_uy = uy_prev < -0.05 * U_0
        s_prev = 0
        n_samp = 4 * T_est
        for s in 8:8:n_samp
            run_simulation!(sim; nsteps = 8)
            F = compute_obstacle_force(sim; scale = :lattice)
            cd = F[1] / denom
            cl = F[2] / denom
            uy = sim.state.fields.u[ip, jp, 2]
            push!(cd_samples, cd)
            push!(cl_samples, cl)

            if cl < -0.1
                armed_cl = true
            elseif armed_cl && cl_prev <= 0.0 && cl > 0.0
                push!(cl_crossings, s_prev + 8.0 * (-cl_prev / (cl - cl_prev)))
                armed_cl = false
            end

            if uy < -0.05 * U_0
                armed_uy = true
            elseif armed_uy && uy_prev <= 0.0 && uy > 0.0
                push!(uy_crossings, s_prev + 8.0 * (-uy_prev / (uy - uy_prev)))
                armed_uy = false
            end

            s_prev = s
            cl_prev = cl
            uy_prev = uy
        end

        @test !any(isnan, sim.state.fields.rho)
        @test length(cl_crossings) >= 3
        @test length(uy_crossings) >= 3
        T_cl = (cl_crossings[end] - cl_crossings[1]) / (length(cl_crossings) - 1)
        T_uy = (uy_crossings[end] - uy_crossings[1]) / (length(uy_crossings) - 1)
        St_cl = D_lat / (T_cl * U_0)
        St_uy = D_lat / (T_uy * U_0)
        mean_CD = sum(cd_samples) / length(cd_samples)
        max_CL = maximum(abs, cl_samples)

        @test 0.162 <= St_cl <= 0.168
        @test abs(St_cl - St_uy) < 0.003
        @test max_CL > 0.22
        @test 1.28 <= mean_CD <= 1.5
        GC.gc()
    end
end
