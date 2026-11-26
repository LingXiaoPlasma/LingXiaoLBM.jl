using Test
using KernelAbstractions
using LingXiaoLBM

function _measure_step_alloc(sim; n = 4)
    run_step() = step!(sim)
    run_step()
    run_step()
    GC.gc()
    return @allocated for _ in 1:n
        run_step()
    end
end

@testset "Allocation Floor: 0 B CPU steady-state step!" begin
    collisions = [
        BGKCollision(; tau = 0.8),
        TRTCollision(; tau = 0.8),
        MRTCollision(; tau = 0.8, tau_bulk = 1.0),
        HRRCollision(; tau = 0.8, sigma = 0.98),
    ]

    for dim in (1, 2, 3), coll in collisions
        N = ntuple(_ -> dim == 3 ? 6 : 12, dim)
        sim = Simulation(CPU(); dim = dim, N = N, collision = coll)
        init_fields!(sim; rho = 1.0, u = ntuple(d -> d == 1 ? 0.02 : 0.0, dim))
        bytes = _measure_step_alloc(sim)
        @testset "$(dim)D $(typeof(coll).name.name)" begin
            @test bytes == 0
        end
    end

    @testset "2D & 3D Non-Periodic BCs 0 B" begin
        bcs2 = DomainBoundaries(
            2;
            faces = (
                RegularizedInflowBoundary(x -> (0.01 * x[2] * (1.0 - x[2]), 0.0)),
                RegularizedOutflowBoundary(; rho_out = 1.0),
                BounceBackBoundary((0.0, 0.0)),
                FreeSlipBoundary(),
            ),
        )
        for coll in (TRTCollision(; tau = 0.8), HRRCollision(; tau = 0.8))
            sim = Simulation(
                CPU(); dim = 2, N = (8, 8), bounds = ((0.0, 1.0), (0.0, 1.0)), collision = coll, bcs = bcs2
            )
            init_fields!(sim; rho = 1.0, u = (0.0, 0.0))
            @test _measure_step_alloc(sim) == 0
        end

        bcs3 = DomainBoundaries(
            3;
            faces = (
                RegularizedInflowBoundary(x -> (0.01 * x[2] * (1.0 - x[2]), 0.0, 0.0)),
                RegularizedOutflowBoundary(; rho_out = 1.0),
                BounceBackBoundary((0.0, 0.0, 0.0)),
                FreeSlipBoundary(),
                PeriodicBoundary(),
                PeriodicBoundary(),
            ),
        )
        for coll in (TRTCollision(; tau = 0.8), HRRCollision(; tau = 0.8))
            sim = Simulation(
                CPU();
                dim = 3,
                N = (6, 6, 6),
                bounds = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                collision = coll,
                bcs = bcs3,
            )
            init_fields!(sim; rho = 1.0, u = (0.0, 0.0, 0.0))
            @test _measure_step_alloc(sim) == 0
        end
    end

    @testset "Unified D×C MHD & FieldSplitting 0 B" begin
        for (dim, nc, N) in ((1, 3, 12), (2, 2, (8, 8)), (2, 3, (8, 8)), (3, 3, (6, 6, 6)))
            bg = UniformBackgroundField(ntuple(a -> a == 1 ? 0.04 : 0.0, nc))
            for coll in (TRTCollision(; tau = 0.8), HRRCollision(; tau = 0.8))
                sim = Simulation(
                    CPU();
                    dim = dim,
                    n_comp = nc,
                    N = N,
                    collision = coll,
                    mhd = true,
                    field_splitting = bg,
                    tau_g = 0.75,
                )
                init_fields!(
                    sim;
                    rho = 1.0,
                    u = ntuple(a -> a == 1 ? 0.01 : 0.0, nc),
                    B = ntuple(a -> a == 2 ? 0.002 : 0.0, nc),
                )
                @test _measure_step_alloc(sim) == 0
            end
        end

        @testset "Hartmann Magnetic Wall BCs 0 B" begin
            for w in (
                    InsulatingWallBoundary((0.0, 0.0); u_wall = (0.0, 0.0)),
                    ConductingWallBoundary((0.0, 0.0); Bn_wall = 0.0),
                )
                bcs_h = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w, w))
                sim = Simulation(
                    CPU();
                    dim = 2,
                    n_comp = 2,
                    N = (4, 8),
                    collision = HRRCollision(; tau = 0.8),
                    forcing = ConstantBodyForce((1.0e-6, 0.0)),
                    bcs = bcs_h,
                    mhd = true,
                    field_splitting = UniformBackgroundField((0.0, 0.02)),
                    tau_g = 0.8,
                )
                init_fields!(sim; rho = 1.0, u = 0.0, B = 0.0)
                @test _measure_step_alloc(sim) == 0
            end
        end
    end

    @testset "Compressible Hydro & MHD (2D2C, 2D3C, 3D3C) 0 B" begin
        bcs2 = DomainBoundaries(
            2;
            faces = (
                PeriodicBoundary(),
                PeriodicBoundary(),
                ThermalWallBoundary(:isothermal, 1.0; n_comp = 2),
                ThermalWallBoundary(:isothermal, 1.05; u_wall = (0.05, 0.0)),
            ),
        )
        sim2 = Simulation(
            CPU();
            dim = 2,
            N = (6, 8),
            collision = HRRCollision(; tau = 0.9),
            bcs = bcs2,
            compressible = true,
            gamma = 1.4,
            prandtl = 0.71,
        )
        init_fields!(sim2; rho = 1.0, u = 0.0, T = 1.0)
        @test _measure_step_alloc(sim2) == 0

        for (dim, nc, N) in ((2, 3, (6, 6)), (3, 3, (6, 6, 6)))
            sim_cmhd = Simulation(
                CPU();
                dim = dim,
                n_comp = nc,
                N = N,
                collision = HRRCollision(; tau = 0.8),
                compressible = true,
                mhd = true,
                field_splitting = UniformBackgroundField(ntuple(a -> a == 1 ? 0.04 : 0.0, nc)),
                tau_g = 0.75,
            )
            init_fields!(sim_cmhd; rho = 1.0, u = 0.0, T = 1.0, B = 0.0)
            @test _measure_step_alloc(sim_cmhd) == 0
        end

        @testset "Compressible Shock Sensor, Cubic Defect & Open BCs 0 B" begin
            bcs1 = DomainBoundaries(
                1;
                faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary()),
            )
            sim1_sh = Simulation(
                CPU();
                dim = 1,
                N = 16,
                collision = BGKCollision(; tau = 0.55),
                bcs = bcs1,
                compressible = true,
                gamma = 1.4,
                cubic_defect = true,
                shock_sensor = true,
            )
            init_fields!(sim1_sh; rho = 1.0, u = 0.05, T = 1.0)
            @test _measure_step_alloc(sim1_sh) == 0

            bcs2_open = DomainBoundaries(
                2;
                faces = (
                    SupersonicInflowBoundary(1.0, (0.2, 0.0), 1.0 / 3.0; dim = 2),
                    ExtrapolationOutflowBoundary(),
                    FreeSlipBoundary(),
                    FreeSlipBoundary(),
                ),
            )
            sim2_sh = Simulation(
                CPU();
                dim = 2,
                N = (10, 8),
                collision = BGKCollision(; tau = 0.55),
                bcs = bcs2_open,
                compressible = true,
                gamma = 1.4,
                cubic_defect = true,
                shock_sensor = true,
            )
            init_fields!(sim2_sh; rho = 1.0, u = (0.2, 0.0), T = 1.0)
            @test _measure_step_alloc(sim2_sh) == 0

            sim3_sh = Simulation(
                CPU();
                dim = 3,
                n_comp = 3,
                N = (6, 6, 6),
                collision = BGKCollision(; tau = 0.6),
                compressible = true,
                mhd = true,
                gamma = 5 / 3,
                tau_g = 0.65,
                cubic_defect = true,
                shock_sensor = true,
            )
            init_fields!(sim3_sh; rho = 1.0, u = (0.05, 0.0, 0.0), T = 1.0, B = (0.02, 0.05, 0.0))
            @test _measure_step_alloc(sim3_sh) == 0
        end

        @testset "Compressible MHD + Lattice-GLM 0 B" begin
            for (dim, nc, N) in ((2, 2, (8, 8)), (3, 3, (6, 6, 6)))
                sim_glm = Simulation(
                    CPU();
                    dim = dim,
                    n_comp = nc,
                    N = N,
                    collision = HRRCollision(; tau = 0.65),
                    compressible = true,
                    mhd = true,
                    gamma = 5 / 3,
                    tau_g = 0.65,
                    glm = true,
                    cubic_defect = true,
                    shock_sensor = true,
                )
                init_fields!(
                    sim_glm;
                    rho = 1.0,
                    u = ntuple(_ -> 0.02, nc),
                    T = 1.0,
                    B = ntuple(a -> a == 1 ? 0.04 : 0.02, nc),
                    psi = 0.01,
                )
                @test _measure_step_alloc(sim_glm) == 0
            end
        end

        @testset "Compressible Galilean Shift U0=(1,0) 0 B" begin
            bcs_u0 = DomainBoundaries(
                2;
                faces = (
                    SupersonicInflowBoundary(1.0, (0.95, 0.0), 0.1444 / 1.4; dim = 2),
                    ExtrapolationOutflowBoundary(),
                    FreeSlipBoundary(),
                    FreeSlipBoundary(),
                ),
            )
            sim_u0 = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (12, 8),
                bounds = ((0.0, 1.5), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.55),
                bcs = bcs_u0,
                compressible = true,
                gamma = 1.4,
                cubic_defect = true,
                shock_sensor = true,
                U0 = (1, 0),
            )
            init_fields!(sim_u0; rho = 1.0, u = (0.95, 0.0), p = 0.1444 / 1.4)
            @test _measure_step_alloc(sim_u0) == 0
        end

        @testset "Curved Obstacles (Hydro, HRR, MHD & Compressible) 0 B" begin
            cyl2 = CylinderObstacle((0.5, 0.5), 0.18; velocity = (0.01, 0.0), omega = 0.02, thermal_bc = :isothermal, T_wall = 1.05)
            for coll in (TRTCollision(; tau = 0.8), HRRCollision(; tau = 0.8))
                sim_obs2 = Simulation(
                    CPU();
                    dim = 2,
                    N = (24, 24),
                    bounds = ((0.0, 1.0), (0.0, 1.0)),
                    collision = coll,
                    obstacles = cyl2,
                    obstacle_mode = :bouzidi_linear,
                )
                init_fields!(sim_obs2; rho = 1.0, u = (0.02, 0.0))
                @test _measure_step_alloc(sim_obs2) == 0
            end

            sim_obs_mhd = Simulation(
                CPU();
                dim = 2,
                n_comp = 3,
                N = (24, 24),
                bounds = ((0.0, 1.0), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.75),
                mhd = true,
                tau_g = 0.75,
                obstacles = cyl2,
                obstacle_mode = :bouzidi_quadratic,
            )
            init_fields!(sim_obs_mhd; rho = 1.0, u = (0.01, 0.0, 0.0), B = (0.02, 0.01, 0.0))
            @test _measure_step_alloc(sim_obs_mhd) == 0

            sim_obs_comp = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (24, 24),
                bounds = ((0.0, 1.0), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.8),
                compressible = true,
                shock_sensor = true,
                obstacles = cyl2,
            )
            init_fields!(sim_obs_comp; rho = 1.0, u = (0.01, 0.0), T = 1.0)
            @test _measure_step_alloc(sim_obs_comp) == 0

            sph3 = SphereObstacle((0.5, 0.5, 0.5), 0.18; omega = (0.0, 0.0, 0.02))
            sim_obs3 = Simulation(
                CPU();
                dim = 3,
                n_comp = 3,
                N = (14, 14, 14),
                bounds = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.8),
                mhd = true,
                tau_g = 0.8,
                obstacles = sph3,
            )
            init_fields!(sim_obs3; rho = 1.0, u = (0.01, 0.0, 0.0), B = (0.0, 0.02, 0.0))
            @test _measure_step_alloc(sim_obs3) == 0

            bcs_sponge2 = DomainBoundaries(
                2;
                faces = (
                    RegularizedInflowBoundary((0.04, 0.0)),
                    ExtrapolationOutflowBoundary(; sponge_width = 8, sigma_sponge = 0.2),
                    FreeSlipBoundary(),
                    FreeSlipBoundary(),
                ),
            )
            sim_sp2 = Simulation(
                CPU(); dim = 2, N = (24, 16), bounds = ((0.0, 1.5), (0.0, 1.0)),
                bcs = bcs_sponge2, obstacles = cyl2,
            )
            init_fields!(sim_sp2; rho = 1.0, u = (0.04, 0.0))
            @test _measure_step_alloc(sim_sp2) == 0

            bcs_sponge3 = DomainBoundaries(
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
            sim_sp3 = Simulation(CPU(); dim = 3, N = (10, 6, 6), bcs = bcs_sponge3)
            init_fields!(sim_sp3; rho = 1.0, u = (0.03, 0.0, 0.0))
            @test _measure_step_alloc(sim_sp3) == 0
        end

        @testset "Supersonic Magnetized Obstacles (2D2C & 3D3C c_hyper) 0 B" begin
            p_inf = 0.18^2 / (5 / 3)
            dip2 = LineDipole2D((0.0, -0.18 * 0.25^2), (-0.5, 0.0); r_min = 0.08)
            obs2 = CylinderObstacle((-0.5, 0.0), 0.25; thermal_bc = :adiabatic, magnetic_bc = :insulating)
            bcs2_bow = DomainBoundaries(
                2;
                faces = (
                    SupersonicInflowBoundary(
                        1.0, (0.279, 0.0), p_inf; B_in = (0.0, 0.015), dim = 2, n_comp = 2
                    ),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                ),
            )
            sim_bow2 = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (24, 18),
                bounds = ((-2.0, 2.0), (-1.5, 1.5)),
                collision = HRRCollision(; tau = 0.56),
                bcs = bcs2_bow,
                mhd = true,
                tau_g = 0.58,
                compressible = true,
                gamma = 5 / 3,
                glm = true,
                shock_sensor = true,
                cubic_defect = true,
                field_splitting = dip2,
                obstacles = obs2,
            )
            init_fields!(sim_bow2; rho = 1.0, u = (0.279, 0.0), p = p_inf, B = (0.0, 0.015))
            @test sim_bow2.comp_params.c_hyper ≈ 0.25
            @test _measure_step_alloc(sim_bow2) == 0

            dip3 = DipoleField((0.0, 0.0, -0.2 * 0.3^3), (-0.4, 0.0, 0.0); r_min = 0.08)
            obs3 = SphereObstacle((-0.4, 0.0, 0.0), 0.3; thermal_bc = :adiabatic, magnetic_bc = :insulating)
            bcs3_bow = DomainBoundaries(
                3;
                faces = (
                    SupersonicInflowBoundary(
                        1.0, (0.279, 0.0, 0.0), p_inf; B_in = (0.0, 0.0, 0.015), dim = 3, n_comp = 3
                    ),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                ),
            )
            sim_bow3 = Simulation(
                CPU();
                dim = 3,
                n_comp = 3,
                N = (16, 12, 12),
                bounds = ((-2.0, 2.0), (-1.5, 1.5), (-1.5, 1.5)),
                collision = HRRCollision(; tau = 0.56),
                bcs = bcs3_bow,
                mhd = true,
                tau_g = 0.58,
                compressible = true,
                gamma = 5 / 3,
                glm = true,
                shock_sensor = true,
                cubic_defect = true,
                field_splitting = dip3,
                obstacles = obs3,
            )
            init_fields!(sim_bow3; rho = 1.0, u = (0.279, 0.0, 0.0), p = p_inf, B = (0.0, 0.0, 0.015))
            @test sim_bow3.comp_params.c_hyper ≈ 0.25
            @test _measure_step_alloc(sim_bow3) == 0
        end

        @testset "Vectorial High-Mach + Boris + Dipole + Bouzidi 0 B" begin
            sim_v1 = Simulation(
                CPU();
                dim = 1,
                n_comp = 3,
                N = 16,
                bounds = ((0.0, 1.0),),
                mhd = true,
                tau_g = 0.54,
                compressible = true,
                compressible_scheme = :vectorial,
                boris_cA = 0.45,
                gamma = 5 / 3,
                shock_sensor = true,
                field_splitting = UniformBackgroundField((0.8, 0.0, 0.0)),
            )
            init_fields!(sim_v1; rho = 1.0, u = (0.1, 0.02, 0.0), p = 0.02, B = (0.0, 0.05, 0.0))
            @test _measure_step_alloc(sim_v1) == 0

            obs2 = CylinderObstacle((-0.3, 0.0), 0.25; thermal_bc = :adiabatic, magnetic_bc = :insulating)
            bcs2 = DomainBoundaries(
                2;
                faces = (
                    SupersonicInflowBoundary(1.0, (0.2, 0.0), 0.002; B_in = (0.0, 0.02), dim = 2, n_comp = 2),
                    ExtrapolationOutflowBoundary(),
                    ThermalWallBoundary(:isothermal, 1.0; dim = 2, n_comp = 2),
                    ThermalWallBoundary(:isothermal, 1.0; dim = 2, n_comp = 2),
                ),
            )
            sim_v2 = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (16, 12),
                bounds = ((-1.0, 1.0), (-0.75, 0.75)),
                bcs = bcs2,
                mhd = true,
                tau_g = 0.55,
                mu_visc = 0.002,
                compressible = true,
                compressible_scheme = :vectorial,
                boris_cA = 0.35,
                gamma = 5 / 3,
                glm = true,
                shock_sensor = true,
                field_splitting = LineDipole2D((0.0, -0.3 * 0.25^2), (-0.3, 0.0); r_min = 0.08),
                obstacles = obs2,
            )
            init_fields!(sim_v2; rho = 1.0, u = (0.2, 0.0), p = 0.002, B = (0.0, 0.02))
            @test _measure_step_alloc(sim_v2) == 0

            obs3 = SphereObstacle((-0.2, 0.0, 0.0), 0.25; thermal_bc = :adiabatic, magnetic_bc = :insulating)
            bcs3 = DomainBoundaries(
                3;
                faces = (
                    SupersonicInflowBoundary(1.0, (0.18, 0.0, 0.0), 0.002; B_in = (0.0, 0.0, 0.02), dim = 3, n_comp = 3),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                ),
            )
            sim_v3 = Simulation(
                CPU();
                dim = 3,
                n_comp = 3,
                N = (16, 12, 12),
                bounds = ((-1.0, 1.0), (-0.75, 0.75), (-0.75, 0.75)),
                bcs = bcs3,
                mhd = true,
                tau_g = 0.54,
                mu_visc = 0.002,
                compressible = true,
                compressible_scheme = :vectorial,
                boris_cA = 0.25,
                gamma = 5 / 3,
                glm = true,
                shock_sensor = true,
                field_splitting = DipoleField((0.0, 0.0, -0.3 * 0.25^3), (-0.2, 0.0, 0.0); r_min = 0.08),
                obstacles = obs3,
            )
            init_fields!(sim_v3; rho = 1.0, u = (0.18, 0.0, 0.0), p = 0.002, B = (0.0, 0.0, 0.02))
            @test _measure_step_alloc(sim_v3) == 0

            # Stage 1: Time-varying SupersonicInflowBoundary + :magnetosphere_inner reservoir BC (0 B)
            obs2_res = CylinderObstacle(
                (-0.3, 0.0), 0.25;
                hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.002,
                magnetic_bc = :conducting,
            )
            bcs2_tv = DomainBoundaries(
                2;
                faces = (
                    SupersonicInflowBoundary(
                        (x, t) -> (
                            rho = 1.0 + 0.05 * sin(0.2 * t + x[2]),
                            u = (0.2, 0.0),
                            p = 0.002,
                            B = (0.0, 0.02 * cos(0.1 * t)),
                        );
                        dim = 2, n_comp = 2,
                    ),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                ),
            )
            sim_stage1_2d = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (16, 12),
                bounds = ((-1.0, 1.0), (-0.75, 0.75)),
                bcs = bcs2_tv,
                mhd = true,
                tau_g = 0.55,
                mu_visc = 0.002,
                compressible = true,
                compressible_scheme = :vectorial,
                boris_cA = 0.35,
                gamma = 5 / 3,
                glm = true,
                shock_sensor = true,
                field_splitting = LineDipole2D((0.0, -0.3 * 0.25^2), (-0.3, 0.0); r_min = 0.08),
                obstacles = obs2_res,
            )
            init_fields!(sim_stage1_2d; rho = 1.0, u = (0.2, 0.0), p = 0.002, B = (0.0, 0.02))
            @test _measure_step_alloc(sim_stage1_2d) == 0

            # Stage 3a: Hall MHD (isothermal BGK, compressible :hermite, and compressible :vectorial) 0 B
            sim_hall_iso = Simulation(
                CPU();
                dim = 2, n_comp = 3, N = (12, 12), bounds = ((0.0, 12.0), (0.0, 12.0)),
                collision = BGKCollision(; tau = 0.65), mhd = true, tau_g = 0.65,
                hall_di = 1.5, field_splitting = UniformBackgroundField((0.05, 0.0, 0.0)),
            )
            init_fields!(sim_hall_iso; rho = 1.0, u = (0.02, 0.01, 0.0), B = (0.01, 0.02, 0.01))
            @test _measure_step_alloc(sim_hall_iso) == 0

            sim_hall_h = Simulation(
                CPU();
                dim = 2, n_comp = 3, N = (12, 12), bounds = ((0.0, 12.0), (0.0, 12.0)),
                collision = HRRCollision(; tau = 0.65), mhd = true, tau_g = 0.65,
                hall_di = 1.5, compressible = true, compressible_scheme = :hermite,
                gamma = 5 / 3, glm = true, shock_sensor = false,
                field_splitting = UniformBackgroundField((0.05, 0.0, 0.0)),
            )
            init_fields!(sim_hall_h; rho = 1.0, u = (0.02, 0.01, 0.0), p = 0.2, B = (0.01, 0.02, 0.01))
            @test _measure_step_alloc(sim_hall_h) == 0

            sim_hall_v = Simulation(
                CPU();
                dim = 2, n_comp = 3, N = (12, 12), bounds = ((0.0, 12.0), (0.0, 12.0)),
                mhd = true, tau_g = 0.6, mu_visc = 0.002, tau_v = 0.6,
                hall_di = 1.5, compressible = true, compressible_scheme = :vectorial,
                gamma = 5 / 3, glm = true, shock_sensor = false,
                field_splitting = UniformBackgroundField((0.05, 0.0, 0.0)),
            )
            init_fields!(sim_hall_v; rho = 1.0, u = (0.02, 0.01, 0.0), p = 0.2, B = (0.01, 0.02, 0.01))
            @test _measure_step_alloc(sim_hall_v) == 0

            # Stage 3b: 3D3C Ionosphere M-I Coupling (couple_every = 1) 0 B
            obs3_mi = SphereObstacle(
                (0.0, 0.0, 0.0), 0.25;
                hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.004,
                magnetic_bc = :conducting,
            )
            iono_mi = IonosphereConfig(
                ; r_iono = 0.125, r_ib = 0.25, n_theta_hem = 9, n_phi = 32,
                conductance = UniformConductance(5.0, 1.5), couple_every = 1,
            )
            sim_mi3 = Simulation(
                CPU();
                dim = 3, n_comp = 3, N = (16, 12, 12),
                bounds = ((-1.0, 1.0), (-0.75, 0.75), (-0.75, 0.75)),
                bcs = bcs3, mhd = true, tau_g = 0.55, mu_visc = 0.002,
                compressible = true, compressible_scheme = :vectorial,
                boris_cA = 0.25, tau_v = 0.53, gamma = 5 / 3,
                glm = true, shock_sensor = true,
                field_splitting = DipoleField((0.0, 0.0, -0.35 * 0.25^3), (0.0, 0.0, 0.0); r_min = 0.08),
                obstacles = obs3_mi, ionosphere = iono_mi,
            )
            init_fields!(sim_mi3; rho = 1.0, u = (0.16, 0.0, 0.0), p = 0.004, B = (0.0, 0.0, -0.025))
            @test _measure_step_alloc(sim_mi3) == 0

            # Stage 4a: Static 2:1 Nested Refinement (Isothermal 2D & Vectorial 3D3C M-I) 0 B
            sim_nest2 = Simulation(
                CPU();
                dim = 2, n_comp = 2, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)),
                collision = BGKCollision(; tau = 0.7),
                refinement = NestedRefinementConfig(NestedBox((5:12, 5:12))),
            )
            init_fields!(sim_nest2; rho = 1.0, u = (0.02, 0.01))
            @test _measure_step_alloc(sim_nest2) == 0

            sim_nest3 = Simulation(
                CPU();
                dim = 3, n_comp = 3, N = (16, 12, 12),
                bounds = ((-2.0, 2.0), (-1.5, 1.5), (-1.5, 1.5)),
                bcs = bcs3, mhd = true, tau_g = 0.55, mu_visc = 0.002,
                compressible = true, compressible_scheme = :vectorial,
                boris_cA = 0.25, tau_v = 0.53, gamma = 5 / 3,
                glm = true, shock_sensor = true,
                field_splitting = DipoleField((0.0, 0.0, -0.35 * 0.25^3), (0.0, 0.0, 0.0); r_min = 0.08),
                obstacles = obs3_mi, ionosphere = iono_mi,
                refinement = NestedRefinementConfig(NestedBox((5:12, 4:9, 4:9))),
            )
            init_fields!(sim_nest3; rho = 1.0, u = (0.15, 0.0, 0.0), p = 0.004, B = (0.0, 0.0, -0.02))
            @test _measure_step_alloc(sim_nest3) == 0
        end
    end
end
