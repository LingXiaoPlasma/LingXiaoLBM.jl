using Test
using KernelAbstractions
using StaticArrays
using LingXiaoLBM

@testset "Isothermal 2D & 3D Couette, Poiseuille, FreeSlip & Open Channel" begin
    @testset "2D & 3D Planar Couette (BGK, TRT, MRT, HRR)" begin
        U_w = 0.01
        Ny = 12
        for (dim, N, bcs) in (
                (
                    2,
                    (4, Ny),
                    DomainBoundaries(
                        2;
                        faces = (
                            PeriodicBoundary(),
                            PeriodicBoundary(),
                            BounceBackBoundary((0.0, 0.0)),
                            BounceBackBoundary((U_w, 0.0)),
                        ),
                    ),
                ),
                (
                    3,
                    (2, Ny, 2),
                    DomainBoundaries(
                        3;
                        faces = (
                            PeriodicBoundary(),
                            PeriodicBoundary(),
                            BounceBackBoundary((0.0, 0.0, 0.0)),
                            BounceBackBoundary((U_w, 0.0, 0.0)),
                            PeriodicBoundary(),
                            PeriodicBoundary(),
                        ),
                    ),
                ),
            )
            for coll in (
                    BGKCollision(; tau = 0.8),
                    TRTCollision(; tau = 0.8, magic = 3 / 16),
                    MRTCollision(; tau = 0.8, s_ghost = 1.0),
                    HRRCollision(; tau = 0.8, sigma = 0.98),
                )
                lats = dim == 3 ? (D3Q19(), D3Q27()) : (D2Q9(),)
                for lat in lats
                    sim = Simulation(CPU(); dim = dim, N = N, lattice = lat, collision = coll, bcs = bcs)
                    init_fields!(sim; rho = 1.0, u = ntuple(_ -> 0.0, dim))
                    run_simulation!(sim; nsteps = 4500)

                    ir = interior_ranges(sim.grid)
                    h = sim.grid.halo
                    ux_mid = dim == 2 ? @view(sim.state.fields.u[h + 1, ir[2], 1]) :
                        @view(sim.state.fields.u[h + 1, ir[2], h + 1, 1])
                    y_centers = [(j - 0.5) for j in 1:Ny]
                    ux_exact = U_w .* (y_centers ./ Ny)
                    rel_l2 = sqrt(sum(abs2, ux_mid .- ux_exact) / sum(abs2, ux_exact))
                    @test rel_l2 < 1.0e-11
                end
            end
        end
    end

    @testset "2D & 3D Poiseuille (TRT Λ=3/16 & Magic BGK)" begin
        Ny = 12
        gx = 2.0e-5
        for (dim, N, bcs, coll) in (
                (
                    2,
                    (4, Ny),
                    DomainBoundaries(
                        2;
                        faces = (
                            PeriodicBoundary(),
                            PeriodicBoundary(),
                            BounceBackBoundary((0.0, 0.0)),
                            BounceBackBoundary((0.0, 0.0)),
                        ),
                    ),
                    TRTCollision(; tau = 0.8, magic = 3 / 16),
                ),
                (
                    2,
                    (4, Ny),
                    DomainBoundaries(
                        2;
                        faces = (
                            PeriodicBoundary(),
                            PeriodicBoundary(),
                            BounceBackBoundary((0.0, 0.0)),
                            BounceBackBoundary((0.0, 0.0)),
                        ),
                    ),
                    BGKCollision(; tau = 0.5 + sqrt(3) / 4),
                ),
                (
                    3,
                    (2, Ny, 2),
                    DomainBoundaries(
                        3;
                        faces = (
                            PeriodicBoundary(),
                            PeriodicBoundary(),
                            BounceBackBoundary((0.0, 0.0, 0.0)),
                            BounceBackBoundary((0.0, 0.0, 0.0)),
                            PeriodicBoundary(),
                            PeriodicBoundary(),
                        ),
                    ),
                    TRTCollision(; tau = 0.8, magic = 3 / 16),
                ),
            )
            forcing = ConstantBodyForce(ntuple(d -> d == 1 ? gx : 0.0, dim))
            sim = Simulation(
                CPU();
                dim = dim,
                N = N,
                collision = coll,
                forcing = forcing,
                forcing_scheme = GuoForcing(),
                bcs = bcs,
            )
            init_fields!(sim; rho = 1.0, u = ntuple(_ -> 0.0, dim))
            run_simulation!(sim; nsteps = 5000)

            nu = sim.lattice.cs2 * (collision_tau(coll) - 0.5)
            ir = interior_ranges(sim.grid)
            h = sim.grid.halo
            ux_mid = dim == 2 ? @view(sim.state.fields.u[h + 1, ir[2], 1]) :
                @view(sim.state.fields.u[h + 1, ir[2], h + 1, 1])
            y_centers = [(j - 0.5) for j in 1:Ny]
            ux_exact = (gx / (2 * nu)) .* y_centers .* (Ny .- y_centers)
            rel_l2 = sqrt(sum(abs2, ux_mid .- ux_exact) / sum(abs2, ux_exact))
            @test rel_l2 < 1.0e-11
        end
    end

    @testset "FreeSlip Half-Channel Symmetry Poiseuille" begin
        Ny_half = 6
        H_full = 2 * Ny_half
        gx = 2.0e-5
        coll = TRTCollision(; tau = 0.8, magic = 3 / 16)
        bcs = DomainBoundaries(
            2;
            faces = (
                PeriodicBoundary(),
                PeriodicBoundary(),
                BounceBackBoundary((0.0, 0.0)),
                FreeSlipBoundary(),
            ),
        )
        sim = Simulation(
            CPU();
            dim = 2,
            N = (4, Ny_half),
            collision = coll,
            forcing = ConstantBodyForce((gx, 0.0)),
            bcs = bcs,
        )
        init_fields!(sim; rho = 1.0, u = (0.0, 0.0))
        run_simulation!(sim; nsteps = 5000)

        nu = sim.lattice.cs2 * (coll.tau - 0.5)
        h = sim.grid.halo
        ir = interior_ranges(sim.grid)
        ux_mid = @view(sim.state.fields.u[h + 1, ir[2], 1])
        y_centers = [(j - 0.5) for j in 1:Ny_half]
        ux_exact = (gx / (2 * nu)) .* y_centers .* (H_full .- y_centers)
        rel_l2 = sqrt(sum(abs2, ux_mid .- ux_exact) / sum(abs2, ux_exact))
        @test rel_l2 < 1.0e-11
    end

    @testset "Regularized Inflow & Outflow Parabolic Channel + KA Parity" begin
        Nx, Ny = 24, 12
        U_max = 0.02
        bcs = DomainBoundaries(
            2;
            faces = (
                RegularizedInflowBoundary(x -> (4 * U_max * x[2] * (1.0 - x[2]), 0.0)),
                RegularizedOutflowBoundary(; rho_out = 1.0),
                BounceBackBoundary((0.0, 0.0)),
                BounceBackBoundary((0.0, 0.0)),
            ),
        )
        coll = TRTCollision(; tau = 0.8, magic = 3 / 16)
        sim_cpu = Simulation(
            CPU();
            dim = 2,
            N = (Nx, Ny),
            bounds = ((0.0, 2.0), (0.0, 1.0)),
            collision = coll,
            bcs = bcs,
        )
        sim_ka = Simulation(
            CPU();
            dim = 2,
            N = (Nx, Ny),
            bounds = ((0.0, 2.0), (0.0, 1.0)),
            collision = coll,
            bcs = bcs,
            use_ka_on_cpu = true,
        )
        init_fields!(sim_cpu; rho = 1.0, u = (0.0, 0.0))
        init_fields!(sim_ka; rho = 1.0, u = (0.0, 0.0))

        run_simulation!(sim_cpu; nsteps = 1500)
        run_simulation!(sim_ka; nsteps = 1500)

        ir = interior_ranges(sim_cpu.grid)
        h = sim_cpu.grid.halo
        @test maximum(abs, @view(sim_cpu.state.fields.u[ir..., :]) .- @view(sim_ka.state.fields.u[ir..., :])) <= 1.0e-13

        # Check mass flux continuity between inlet-adjacent and outlet-adjacent cross sections
        flux_in = sum(@view(sim_cpu.state.fields.rho[h + 2, ir[2]]) .* @view(sim_cpu.state.fields.u[h + 2, ir[2], 1]))
        flux_out = sum(@view(sim_cpu.state.fields.rho[h + Nx - 1, ir[2]]) .* @view(sim_cpu.state.fields.u[h + Nx - 1, ir[2], 1]))
        @test isapprox(flux_in, flux_out; rtol = 5.0e-4)

        # Check mid-channel parabolic profile shape
        ux_mid = @view(sim_cpu.state.fields.u[h + Nx ÷ 2, ir[2], 1])
        ys = collect(cell_coords(sim_cpu.grid)[2])
        ux_parab = 4 * U_max .* ys .* (1.0 .- ys)
        rel_l2 = sqrt(sum(abs2, ux_mid .- ux_parab) / sum(abs2, ux_parab))
        @test rel_l2 < 5.0e-3
    end
end
