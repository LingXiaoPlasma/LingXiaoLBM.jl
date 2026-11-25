using Test
using KernelAbstractions: CPU
using LingXiaoLBM

_rel_l2(a, b) = sqrt(sum(abs2, a .- b) / sum(abs2, b))

function _run_couette_steady!(sim; max_steps = 25000, check_every = 250, tol = 1.0e-11)
    h = sim.grid.halo
    yr = (h + 1):(h + sim.grid.N[2])
    ix = h + 1
    T_prev = copy(sim.state.fields.T[ix, yr])
    steps_done = 0
    while steps_done < max_steps
        for _ in 1:check_every
            step!(sim)
        end
        steps_done += check_every
        T_cur = sim.state.fields.T[ix, yr]
        diff = maximum(abs, T_cur .- T_prev)
        T_prev .= T_cur
        if diff < tol
            break
        end
    end
    return sim
end

@testset "M7: Compressible Thermal Couette & Energy Equilibrium" begin
    γ = 1.4
    Uw = 0.12
    Ny = 32
    H = Float64(Ny)
    T0 = 1.0
    T1 = 1.05
    coll = HRRCollision(; tau = 1.0, sigma = 0.98)

    @testset "Isothermal walls (T0 != T1 & viscous heating) across Pr ∈ {0.71, 1.0, 2.0}" begin
        for Pr in (0.71, 1.0, 2.0)
            bcs = DomainBoundaries(
                2;
                faces = (
                    PeriodicBoundary(),
                    PeriodicBoundary(),
                    ThermalWallBoundary(:isothermal, T0; u_wall = (0.0, 0.0)),
                    ThermalWallBoundary(:isothermal, T1; u_wall = (Uw, 0.0)),
                ),
            )
            sim = Simulation(
                CPU();
                dim = 2,
                N = (4, Ny),
                dx = 1.0,
                collision = coll,
                bcs = bcs,
                compressible = true,
                gamma = γ,
                prandtl = Pr,
                constant_transport = true,
                cubic_defect = false,
            )
            init_fields!(sim; rho = 1.0, u = (0.0, 0.0), T = T0)
            _run_couette_steady!(sim)

            @test sim.work.floor_hits[1] == 0
            h = sim.grid.halo
            ix = h + 1
            yr = (h + 1):(h + Ny)
            y = [cell_coord(sim.grid, 2, j) for j in 1:Ny]
            cp = sim.comp_params.cp

            u_num = sim.state.fields.u[ix, yr, 1]
            T_num = sim.state.fields.T[ix, yr]
            p_num = sim.state.fields.p[ix, yr]

            u_exact = Uw .* (y ./ H)
            η = y ./ H
            T_exact = T0 .+ (T1 - T0) .* η .+ (Pr * Uw^2 / (2.0 * cp)) .* η .* (1.0 .- η)

            @test _rel_l2(u_num, u_exact) < 1.0e-4
            @test _rel_l2(T_num, T_exact) < 1.0e-4
            @test maximum(abs, p_num .- p_num[1]) / p_num[1] < 1.0e-4
        end
    end

    @testset "Equal wall temperatures (pure Eckert-Prandtl parabola)" begin
        for Pr in (0.71, 1.0, 2.0)
            bcs = DomainBoundaries(
                2;
                faces = (
                    PeriodicBoundary(),
                    PeriodicBoundary(),
                    ThermalWallBoundary(:isothermal, T0; u_wall = (0.0, 0.0)),
                    ThermalWallBoundary(:isothermal, T0; u_wall = (Uw, 0.0)),
                ),
            )
            sim = Simulation(
                CPU();
                dim = 2,
                N = (4, Ny),
                dx = 1.0,
                collision = coll,
                bcs = bcs,
                compressible = true,
                gamma = γ,
                prandtl = Pr,
                constant_transport = true,
                cubic_defect = false,
            )
            init_fields!(sim; rho = 1.0, u = (0.0, 0.0), T = T0)
            _run_couette_steady!(sim)

            @test sim.work.floor_hits[1] == 0
            h = sim.grid.halo
            ix = h + 1
            yr = (h + 1):(h + Ny)
            y = [cell_coord(sim.grid, 2, j) for j in 1:Ny]
            cp = sim.comp_params.cp
            η = y ./ H

            T_num = sim.state.fields.T[ix, yr]
            T_exact = T0 .+ (Pr * Uw^2 / (2.0 * cp)) .* η .* (1.0 .- η)

            @test _rel_l2(T_num, T_exact) < 1.0e-5
            @test _rel_l2(T_num .- T0, T_exact .- T0) < 1.0e-2
        end
    end

    @testset "Adiabatic + Isothermal walls (stationary adiabatic & moving adiabatic)" begin
        # Case A: stationary adiabatic bottom, moving isothermal top
        bcs_a = DomainBoundaries(
            2;
            faces = (
                PeriodicBoundary(),
                PeriodicBoundary(),
                ThermalWallBoundary(:adiabatic; u_wall = (0.0, 0.0)),
                ThermalWallBoundary(:isothermal, T0; u_wall = (Uw, 0.0)),
            ),
        )
        sim_a = Simulation(
            CPU();
            dim = 2,
            N = (4, Ny),
            dx = 1.0,
            collision = coll,
            bcs = bcs_a,
            compressible = true,
            gamma = γ,
            prandtl = 0.71,
            constant_transport = true,
            cubic_defect = false,
        )
        init_fields!(sim_a; rho = 1.0, u = (0.0, 0.0), T = T0)
        _run_couette_steady!(sim_a)

        h = sim_a.grid.halo
        ix = h + 1
        yr = (h + 1):(h + Ny)
        y = [cell_coord(sim_a.grid, 2, j) for j in 1:Ny]
        η = y ./ H
        cp = sim_a.comp_params.cp
        T_num_a = sim_a.state.fields.T[ix, yr]
        T_exact_a = T0 .+ (0.71 * Uw^2 / (2.0 * cp)) .* (1.0 .- η .^ 2)

        @test sim_a.work.floor_hits[1] == 0
        @test _rel_l2(T_num_a, T_exact_a) < 1.0e-4
        @test _rel_l2(T_num_a .- T0, T_exact_a .- T0) < 1.5e-2

        # Case B: stationary isothermal bottom, moving adiabatic top (viscous work flux)
        bcs_b = DomainBoundaries(
            2;
            faces = (
                PeriodicBoundary(),
                PeriodicBoundary(),
                ThermalWallBoundary(:isothermal, T0; u_wall = (0.0, 0.0)),
                ThermalWallBoundary(:adiabatic; u_wall = (Uw, 0.0)),
            ),
        )
        sim_b = Simulation(
            CPU();
            dim = 2,
            N = (4, Ny),
            dx = 1.0,
            collision = coll,
            bcs = bcs_b,
            compressible = true,
            gamma = γ,
            prandtl = 0.71,
            constant_transport = true,
            cubic_defect = false,
        )
        init_fields!(sim_b; rho = 1.0, u = (0.0, 0.0), T = T0)
        _run_couette_steady!(sim_b)

        T_num_b = sim_b.state.fields.T[ix, yr]
        T_exact_b = T0 .+ (0.71 * Uw^2 / cp) .* (η .- 0.5 .* η .^ 2)

        @test sim_b.work.floor_hits[1] == 0
        @test _rel_l2(T_num_b, T_exact_b) < 1.0e-4
        @test _rel_l2(T_num_b .- T0, T_exact_b .- T0) < 2.0e-2
    end

    @testset "CPU Polyester vs KA SPIR-V Parity (2D2C, 2D3C, 3D3C)" begin
        for (dim, nc, N) in ((2, 2, (6, 8)), (2, 3, (6, 8)), (3, 3, (6, 6, 6)))
            faces = if dim == 2
                (
                    PeriodicBoundary(),
                    PeriodicBoundary(),
                    ThermalWallBoundary(:isothermal, 1.0; n_comp = nc),
                    ThermalWallBoundary(:isothermal, 1.05; u_wall = ntuple(a -> a == 1 ? 0.08 : 0.0, nc)),
                )
            else
                (
                    PeriodicBoundary(),
                    PeriodicBoundary(),
                    ThermalWallBoundary(:isothermal, 1.0; n_comp = nc),
                    ThermalWallBoundary(:isothermal, 1.05; u_wall = ntuple(a -> a == 1 ? 0.08 : 0.0, nc)),
                    PeriodicBoundary(),
                    PeriodicBoundary(),
                )
            end
            bcs = DomainBoundaries(dim; faces = faces)
            sim_cpu = Simulation(
                CPU();
                dim = dim,
                n_comp = nc,
                N = N,
                collision = coll,
                bcs = bcs,
                compressible = true,
                gamma = γ,
                prandtl = 0.71,
                use_ka_on_cpu = false,
            )
            sim_ka = Simulation(
                CPU();
                dim = dim,
                n_comp = nc,
                N = N,
                collision = coll,
                bcs = bcs,
                compressible = true,
                gamma = γ,
                prandtl = 0.71,
                use_ka_on_cpu = true,
            )
            init_fields!(sim_cpu; rho = 1.0, u = 0.0, T = 1.0)
            init_fields!(sim_ka; rho = 1.0, u = 0.0, T = 1.0)
            for _ in 1:15
                step!(sim_cpu)
                step!(sim_ka)
            end
            ir = interior_ranges(sim_cpu.grid)
            @test maximum(abs, sim_cpu.state.fields.rho[ir...] .- sim_ka.state.fields.rho[ir...]) < 1.0e-13
            @test maximum(abs, sim_cpu.state.fields.T[ir...] .- sim_ka.state.fields.T[ir...]) < 1.0e-13
            @test maximum(abs, sim_cpu.state.fields.u[ir..., :] .- sim_ka.state.fields.u[ir..., :]) < 1.0e-13
        end
    end
end
