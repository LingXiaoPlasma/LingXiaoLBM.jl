using Test
using KernelAbstractions
using LingXiaoLBM

@testset "Background Field Splitting Static Equilibrium (2D LineDipole2D & 3D DipoleField)" begin
    @testset "2D2C & 2D3C LineDipole2D Force-Free Equilibrium" begin
        bg2 = LineDipole2D((0.25, 0.15), (0.0, 0.0))
        bcs2 = DomainBoundaries(
            2;
            faces = ntuple(_ -> BounceBackBoundary((0.0, 0.0)), 4),
        )
        for nc in (2, 3)
            sim_split = Simulation(
                CPU();
                dim = 2,
                n_comp = nc,
                N = (16, 16),
                bounds = ((1.0, 2.0), (1.0, 2.0)),
                collision = HRRCollision(; tau = 0.8),
                bcs = bcs2,
                mhd = true,
                field_splitting = bg2,
                tau_g = 0.8,
            )
            init_fields!(sim_split; rho = 1.0, u = 0.0, B = 0.0)
            run_simulation!(sim_split; nsteps = 60)

            ir = interior_ranges(sim_split.grid)
            u_err = maximum(abs, @view(sim_split.state.fields.u[ir..., :]))
            b_err = maximum(abs, @view(sim_split.state.fields.B[ir..., :]))
            @test u_err < 1.0e-13
            @test b_err < 1.0e-13

            if nc == 2
                # Contrast against unsplit simulation initialized with the exact same total dipole
                sim_unsplit = Simulation(
                    CPU();
                    dim = 2,
                    n_comp = 2,
                    N = (16, 16),
                    bounds = ((1.0, 2.0), (1.0, 2.0)),
                    collision = HRRCollision(; tau = 0.8),
                    bcs = bcs2,
                    mhd = true,
                    field_splitting = NoBackgroundField(),
                    tau_g = 0.8,
                )
                init_fields!(sim_unsplit; rho = 1.0, u = 0.0, B = x -> evaluate_B0(bg2, x, Val(2)))
                run_simulation!(sim_unsplit; nsteps = 60)
                u_err_unsplit = maximum(abs, @view(sim_unsplit.state.fields.u[ir..., :]))
                @test u_err_unsplit > 1.0e8 * max(u_err, 1.0e-16)
            end
        end
    end

    @testset "3D3C DipoleField Force-Free Equilibrium" begin
        bg3 = DipoleField((0.0, 0.0, 0.5), (0.0, 0.0, 0.0))
        bcs3 = DomainBoundaries(
            3;
            faces = ntuple(_ -> BounceBackBoundary((0.0, 0.0, 0.0)), 6),
        )
        sim_split = Simulation(
            CPU();
            dim = 3,
            n_comp = 3,
            N = (10, 10, 10),
            bounds = ((1.0, 2.0), (1.0, 2.0), (1.0, 2.0)),
            collision = TRTCollision(; tau = 0.8),
            bcs = bcs3,
            mhd = true,
            field_splitting = bg3,
            tau_g = 0.8,
        )
        init_fields!(sim_split; rho = 1.0, u = 0.0, B = 0.0)
        run_simulation!(sim_split; nsteps = 60)

        ir = interior_ranges(sim_split.grid)
        @test maximum(abs, @view(sim_split.state.fields.u[ir..., :])) < 1.0e-13
        @test maximum(abs, @view(sim_split.state.fields.B[ir..., :])) < 1.0e-13
    end

    @testset "M1C: SplitB0 Compressible :hermite SupersonicInflow + ShockSensor" begin
        bg = UniformBackgroundField((0.0, 0.15))
        bcs = DomainBoundaries(
            2;
            faces = (
                SupersonicInflowBoundary(1.0, (0.2, 0.0), 0.15; B_in = (0.0, 0.0), dim = 2),
                ExtrapolationOutflowBoundary(),
                PeriodicBoundary(),
                PeriodicBoundary(),
            ),
        )
        sim = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (16, 8), bounds = ((0.0, 1.0), (0.0, 0.5)),
            collision = HRRCollision(; tau = 0.7),
            bcs = bcs,
            compressible = true, compressible_scheme = :hermite,
            mhd = true, field_splitting = bg, tau_g = 0.7,
            shock_sensor = true,
        )
        init_fields!(sim; rho = 1.0, u = (0.2, 0.0), p = 0.15, B = (0.0, 0.0))
        run_simulation!(sim; nsteps = 8)
        ir = interior_ranges(sim.grid)
        @test maximum(abs, @view(sim.state.fields.B[ir..., :])) < 1.0e-12
        @test maximum(abs, @view(sim.state.fields.u[ir..., 2])) < 1.0e-12
    end
end
