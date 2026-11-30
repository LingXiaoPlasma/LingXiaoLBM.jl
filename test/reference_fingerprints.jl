using Test
using KernelAbstractions
using LingXiaoLBM

function _collect_fingerprint(sim::Simulation)
    ir = interior_ranges(sim.grid)
    rho = @view sim.state.fields.rho[ir...]
    u = @view sim.state.fields.u[ir..., :]
    rho_sum = sum(rho)
    u_l2 = sqrt(sum(abs2, u))
    b_l2 = isempty(sim.state.fields.B) ? 0.0 : sqrt(sum(abs2, @view(sim.state.fields.B[ir..., :])))
    return (rho_sum, u_l2, b_l2)
end

@testset "Phase 1 Reference Fingerprints (CPU Polyester & KA Parity)" begin
    for use_ka in (false, true)
        @testset "2D2C Poiseuille (use_ka=$use_ka)" begin
            bcs = DomainBoundaries(
                2;
                faces = (
                    PeriodicBoundary(),
                    PeriodicBoundary(),
                    BounceBackBoundary((0.0, 0.0)),
                    BounceBackBoundary((0.0, 0.0)),
                ),
            )
            sim = Simulation(
                CPU();
                dim = 2,
                N = (4, 12),
                collision = TRTCollision(; tau = 0.8, magic = 3 / 16),
                forcing = ConstantBodyForce((2.0e-5, 0.0)),
                bcs = bcs,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(sim)
            run_simulation!(sim; nsteps = 25)
            rs, ul2, bl2 = _collect_fingerprint(sim)
            @test isapprox(rs, 47.999999999999915; rtol = 1.0e-13)
            @test isapprox(ul2, 0.0028647296985212967; rtol = 1.0e-13)
            @test bl2 == 0.0
        end

        @testset "3D3C Taylor-Green HRR (use_ka=$use_ka)" begin
            sim = Simulation(
                CPU();
                dim = 3,
                N = (8, 8, 8),
                bounds = ((0.0, 2 * pi), (0.0, 2 * pi), (0.0, 2 * pi)),
                lattice = D3Q19(),
                collision = HRRCollision(; tau = 0.8, sigma = 0.98),
                use_ka_on_cpu = use_ka,
            )
            init_fields!(
                sim;
                rho = 1.0,
                u = x -> (1.0e-3 * sin(x[1]) * cos(x[2]) * cos(x[3]), -1.0e-3 * cos(x[1]) * sin(x[2]) * cos(x[3]), 0.0),
            )
            run_simulation!(sim; nsteps = 15)
            rs, ul2, _ = _collect_fingerprint(sim)
            @test isapprox(rs, 511.99999999999574; rtol = 1.0e-13)
            @test isapprox(ul2, 0.00059364577048383761; rtol = 1.0e-13)
        end

        @testset "1D3C Alfvén Wave Split (use_ka=$use_ka)" begin
            sim = Simulation(
                CPU();
                dim = 1,
                n_comp = 3,
                N = 32,
                bounds = ((0.0, 1.0),),
                collision = BGKCollision(; tau = 0.56),
                mhd = true,
                field_splitting = UniformBackgroundField((0.05, 0.0, 0.0)),
                tau_g = 0.56,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(
                sim;
                rho = 1.0,
                u = x -> (0.0, -1.0e-4 * cos(2 * pi * x[1]), -1.0e-4 * sin(2 * pi * x[1])),
                B = x -> (0.0, 1.0e-4 * cos(2 * pi * x[1]), 1.0e-4 * sin(2 * pi * x[1])),
            )
            run_simulation!(sim; nsteps = 25)
            rs, ul2, bl2 = _collect_fingerprint(sim)
            @test isapprox(rs, 31.999999999999908; rtol = 1.0e-13)
            @test isapprox(ul2, 0.00055318553338620194; rtol = 1.0e-13)
            @test isapprox(bl2, 0.00055318553338620053; rtol = 1.0e-13)
        end

        @testset "2D2C Hartmann Insulating & Conducting (use_ka=$use_ka)" begin
            cases = (
                (false, (63.999999999999943, 0.00015596906283137096, 7.2528574489855019e-6)),
                (true, (63.999999999999929, 0.0001552142977341602, 1.6990905826057966e-5)),
            )
            for (conducting, expected) in cases
                w = conducting ? ConductingWallBoundary((0.0, 0.0); Bn_wall = 0.0) :
                    InsulatingWallBoundary((0.0, 0.0); u_wall = (0.0, 0.0))
                bcs = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w, w))
                sim = Simulation(
                    CPU();
                    dim = 2,
                    n_comp = 2,
                    N = (4, 16),
                    collision = TRTCollision(; tau = 1.4, magic = 3 / 16),
                    forcing = ConstantBodyForce((1.0e-6, 0.0)),
                    bcs = bcs,
                    mhd = true,
                    field_splitting = UniformBackgroundField((0.0, 0.05)),
                    tau_g = 1.4,
                    use_ka_on_cpu = use_ka,
                )
                init_fields!(sim; rho = 1.0, u = 0.0, B = 0.0)
                run_simulation!(sim; nsteps = 25)
                rs, ul2, bl2 = _collect_fingerprint(sim)
                @test isapprox(rs, expected[1]; rtol = 1.0e-13)
                @test isapprox(ul2, expected[2]; rtol = 1.0e-13)
                @test isapprox(bl2, expected[3]; rtol = 1.0e-13)
            end
        end
    end
end

function _collect_comp_fingerprint(sim::Simulation)
    ir = interior_ranges(sim.grid)
    rs = sum(@view(sim.state.fields.rho[ir...]))
    ul2 = sqrt(sum(abs2, @view(sim.state.fields.u[ir..., :])))
    es = sum(@view(sim.state.fields.E_tot[ir...]))
    bl2 = isempty(sim.state.fields.B) ? 0.0 : sqrt(sum(abs2, @view(sim.state.fields.B[ir..., :])))
    return (rs, ul2, es, bl2)
end

@testset "Phase 2 Reference Fingerprints (CPU Polyester & KA Parity)" begin
    for use_ka in (false, true)
        @testset "2D2C Thermal Couette (use_ka=$use_ka)" begin
            bcs = DomainBoundaries(
                2;
                faces = (
                    PeriodicBoundary(),
                    PeriodicBoundary(),
                    ThermalWallBoundary(:isothermal, 1.0; dim = 2, u_wall = (0.0, 0.0)),
                    ThermalWallBoundary(:isothermal, 1.5; dim = 2, u_wall = (0.05, 0.0)),
                ),
            )
            sim = Simulation(
                CPU();
                dim = 2,
                N = (4, 16),
                bounds = ((0.0, 0.25), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.8),
                bcs = bcs,
                compressible = true,
                gamma = 1.4,
                prandtl = 0.71,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(sim; rho = 1.0, u = (0.0, 0.0), T = 1.0)
            run_simulation!(sim; nsteps = 25)
            rs, ul2, es, bl2 = _collect_comp_fingerprint(sim)
            @test sim.work.floor_hits[1] == 0
            @test isapprox(rs, 63.99999999999995; rtol = 1.0e-13)
            @test isapprox(ul2, 0.18113252874957794; rtol = 1.0e-13)
            @test isapprox(es, 57.39060101391527; rtol = 1.0e-13)
            @test bl2 == 0.0
        end

        @testset "1D1C Sod Shock Tube (use_ka=$use_ka)" begin
            bcs = DomainBoundaries(
                1; faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary())
            )
            sim = Simulation(
                CPU();
                dim = 1,
                N = 48,
                bounds = ((0.0, 1.0),),
                collision = HRRCollision(; tau = 0.52, sigma = 0.98),
                bcs = bcs,
                compressible = true,
                gamma = 1.4,
                cubic_defect = true,
                shock_sensor = true,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(
                sim;
                rho = x -> x[1] < 0.5 ? 1.0 : 0.125,
                u = (0.0,),
                p = x -> (x[1] < 0.5 ? 1.0 : 0.1) / 36.0,
            )
            run_simulation!(sim; nsteps = 20)
            rs, ul2, es, bl2 = _collect_comp_fingerprint(sim)
            @test sim.work.floor_hits[1] == 0
            @test isapprox(rs, 26.999994239392127; rtol = 1.0e-13)
            @test isapprox(ul2, 0.38983566986958534; rtol = 1.0e-13)
            @test isapprox(es, 1.8333333083324026; rtol = 1.0e-13)
            @test bl2 == 0.0
        end

        @testset "1D3C Brio-Wu Shock Tube (use_ka=$use_ka)" begin
            bcs = DomainBoundaries(
                1; faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary())
            )
            sim = Simulation(
                CPU();
                dim = 1,
                n_comp = 3,
                N = 48,
                bounds = ((0.0, 1.0),),
                collision = HRRCollision(; tau = 0.52, sigma = 0.98),
                bcs = bcs,
                mhd = true,
                tau_g = 0.52,
                compressible = true,
                gamma = 2.0,
                cubic_defect = true,
                shock_sensor = true,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(
                sim;
                rho = x -> x[1] < 0.5 ? 1.0 : 0.125,
                u = (0.0, 0.0, 0.0),
                p = x -> (x[1] < 0.5 ? 1.0 : 0.1) / 64.0,
                B = x -> (0.75 / 8.0, (x[1] < 0.5 ? 1.0 : -1.0) / 8.0, 0.0),
            )
            run_simulation!(sim; nsteps = 20)
            rs, ul2, es, bl2 = _collect_comp_fingerprint(sim)
            @test sim.work.floor_hits[1] == 0
            @test isapprox(rs, 26.999992840841262; rtol = 1.0e-13)
            @test isapprox(ul2, 0.43065944011320395; rtol = 1.0e-13)
            @test isapprox(es, 0.998437271498416; rtol = 1.0e-13)
            @test isapprox(bl2, 1.024555648546182; rtol = 1.0e-13)
        end

        @testset "2D2C Compressible Orszag-Tang + GLM (use_ka=$use_ka)" begin
            sim = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (16, 16),
                bounds = ((0.0, 1.0), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.52, sigma = 0.98),
                mhd = true,
                tau_g = 0.52,
                compressible = true,
                gamma = 5 / 3,
                cubic_defect = true,
                shock_sensor = true,
                glm = true,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(
                sim;
                rho = 1.0,
                u = x -> (-0.125 * sin(2 * pi * x[2]), 0.125 * sin(2 * pi * x[1])),
                p = 0.0375,
                B = x -> (
                    -0.075 * sin(2 * pi * x[2]) + 0.01 * sin(2 * pi * x[1]),
                    0.075 * sin(4 * pi * x[1]) + 0.01 * sin(2 * pi * x[2]),
                ),
            )
            run_simulation!(sim; nsteps = 15)
            rs, ul2, es, bl2 = _collect_comp_fingerprint(sim)
            @test sim.work.floor_hits[1] == 0
            @test isapprox(rs, 255.9999999999993; rtol = 1.0e-13)
            @test isapprox(ul2, 1.7088085750169546; rtol = 1.0e-13)
            @test isapprox(es, 17.13279999999995; rtol = 1.0e-13)
            @test isapprox(bl2, 0.9661645128915601; rtol = 1.0e-13)
        end

        @testset "2D2C Galilean Ma=2.5 Oblique Shock Channel (use_ka=$use_ka)" begin
            p1 = 0.38^2 / 1.4
            bcs = DomainBoundaries(
                2;
                faces = (
                    SupersonicInflowBoundary(1.0, (0.95, 0.0), p1; dim = 2),
                    ExtrapolationOutflowBoundary(),
                    FreeSlipBoundary(),
                    SupersonicInflowBoundary(1.36, (0.92, -0.1), 1.55 * p1; dim = 2),
                ),
            )
            sim = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (24, 12),
                bounds = ((0.0, 2.0), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.52, sigma = 0.98),
                bcs = bcs,
                compressible = true,
                gamma = 1.4,
                cubic_defect = true,
                shock_sensor = true,
                U0 = (1, 0),
                use_ka_on_cpu = use_ka,
            )
            init_fields!(sim; rho = 1.0, u = (0.95, 0.0), p = p1)
            run_simulation!(sim; nsteps = 15)
            rs, ul2, es, bl2 = _collect_comp_fingerprint(sim)
            @test sim.work.floor_hits[1] == 0
            @test isapprox(rs, 325.1290800359669; rtol = 1.0e-13)
            @test isapprox(ul2, 16.000287944606512; rtol = 1.0e-13)
            @test isapprox(es, 232.99645408827882; rtol = 1.0e-13)
            @test bl2 == 0.0
        end
    end
end

@testset "Phase 3 Reference Fingerprints (CPU Polyester & KA Parity)" begin
    for use_ka in (false, true)
        @testset "2D2C Taylor-Couette Bouzidi Linear (use_ka=$use_ka)" begin
            sim = Simulation(
                CPU();
                dim = 2,
                N = (32, 32),
                bounds = ((0.0, 1.0), (0.0, 1.0)),
                collision = TRTCollision(; tau = 0.8, magic = 3 / 16),
                obstacles = (
                    CylinderObstacle((0.5, 0.5), 0.2; omega = 0.05),
                    CylinderObstacle((0.5, 0.5), 0.44; omega = 0.0, invert = true),
                ),
                obstacle_mode = :bouzidi_linear,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(sim; rho = 1.0, u = (0.0, 0.0))
            run_simulation!(sim; nsteps = 25)
            rs, ul2, bl2 = _collect_fingerprint(sim)
            @test isapprox(rs, 1024.0027847066972; rtol = 1.0e-12)
            @test isapprox(ul2, 0.14817864951264784; rtol = 1.0e-12)
            @test bl2 == 0.0
            @test isapprox(compute_obstacle_torque(sim; obstacle_id = 1), -0.00015110424586555374; rtol = 1.0e-12)
        end

        @testset "2D2C Cylinder Wake + Sponge Outflow (use_ka=$use_ka)" begin
            bcs = DomainBoundaries(
                2;
                faces = (
                    RegularizedInflowBoundary(x -> (0.16 * x[2] * (1.0 - x[2]), 0.0)),
                    ExtrapolationOutflowBoundary(; sponge_width = 8, sigma_sponge = 0.2),
                    BounceBackBoundary((0.0, 0.0)),
                    BounceBackBoundary((0.0, 0.0)),
                ),
            )
            sim = Simulation(
                CPU();
                dim = 2,
                N = (40, 20),
                bounds = ((0.0, 2.0), (0.0, 1.0)),
                collision = TRTCollision(; tau = 0.65, magic = 3 / 16),
                bcs = bcs,
                obstacles = CylinderObstacle((0.5, 0.48), 0.15),
                use_ka_on_cpu = use_ka,
            )
            init_fields!(sim; rho = 1.0, u = (0.02, 0.0))
            run_simulation!(sim; nsteps = 25)
            rs, ul2, bl2 = _collect_fingerprint(sim)
            F = compute_obstacle_force(sim)
            @test isapprox(rs, 804.8203912761165; rtol = 1.0e-12)
            @test isapprox(ul2, 0.6158351124891838; rtol = 1.0e-12)
            @test bl2 == 0.0
            @test isapprox(F[1], 0.0036493608173791313; rtol = 1.0e-12)
            @test isapprox(F[2], 0.00010260386973417053; rtol = 1.0e-12)
        end

        @testset "2D3C Guide-Field Harris Reconnection + GLM (use_ka=$use_ka)" begin
            Lx = 12.8
            Ly = 6.4
            lam = 0.5
            B0h = 0.13
            T0 = 0.65
            rho_inf = 0.6
            R_gas = 1.0 / 3.0
            psi0 = 0.06 * B0h * lam
            kx = 2.0 * pi / Lx
            ky = pi / Ly
            wy = ConductingWallBoundary((0.0, 0.0, 0.0); Bn_wall = 0.0)
            bcs = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), wy, wy))
            sim = Simulation(
                CPU();
                dim = 2,
                n_comp = 3,
                N = (32, 16),
                bounds = ((-Lx / 2, Lx / 2), (-Ly / 2, Ly / 2)),
                collision = HRRCollision(; tau = 0.56, sigma = 0.95),
                bcs = bcs,
                mhd = true,
                tau_g = 0.53,
                compressible = true,
                gamma = 5 / 3,
                R_gas = R_gas,
                cubic_defect = true,
                shock_sensor = false,
                glm = true,
                use_ka_on_cpu = use_ka,
            )
            rho_fn = x -> rho_inf + (B0h * B0h / (2.0 * R_gas * T0)) * sech(x[2] / lam)^2
            p_fn = x -> rho_fn(x) * R_gas * T0
            B_fn = x -> (
                B0h * tanh(x[2] / lam) - psi0 * ky * cos(kx * x[1]) * sin(ky * x[2]),
                psi0 * kx * sin(kx * x[1]) * cos(ky * x[2]),
                0.05,
            )
            init_fields!(sim; rho = rho_fn, u = (0.0, 0.0, 0.0), p = p_fn, B = B_fn)
            run_simulation!(sim; nsteps = 20)
            rs, ul2, es, bl2 = _collect_comp_fingerprint(sim)
            @test sim.work.floor_hits[1] == 0
            @test isapprox(rs, 310.31930913463714; rtol = 1.0e-12)
            @test isapprox(ul2, 0.011870511802486957; rtol = 1.0e-12)
            @test isapprox(es, 105.14479427088625; rtol = 1.0e-12)
            @test isapprox(bl2, 2.8761237983257026; rtol = 1.0e-12)
        end

        @testset "2D2C Supersonic Magnetized Cylinder (use_ka=$use_ka)" begin
            gamma = 5 / 3
            a_inf = 0.18
            M_inf = 1.55
            u_inf = M_inf * a_inf
            p_inf = a_inf^2 / gamma
            b_imf = 0.015
            R_obs = 0.25
            c_obs = (-0.6, 0.0)
            bounds = ((-2.0, 2.0), (-1.5, 1.5))
            N = (32, 24)
            dx = (bounds[1][2] - bounds[1][1]) / N[1]
            D_lat = 2.0 * R_obs / dx
            mu_lat = u_inf * D_lat / 100.0
            tau_g = 0.5 + 3.0 * (u_inf * D_lat / 100.0)
            dip = LineDipole2D((0.0, -0.18 * R_obs^2), c_obs; r_min = 0.08)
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
            run_simulation!(sim; nsteps = 20)
            rs, ul2, es, bl2 = _collect_comp_fingerprint(sim)
            @test sim.work.floor_hits[1] == 0
            @test isapprox(rs, 772.1473884212036; rtol = 1.0e-12)
            @test isapprox(ul2, 6.8570687825675645; rtol = 1.0e-12)
            @test isapprox(es, 50.41550643860232; rtol = 1.0e-12)
            @test isapprox(bl2, 0.5572884832131924; rtol = 1.0e-12)
        end

        @testset "3D3C Supersonic Magnetized Sphere (use_ka=$use_ka)" begin
            gamma = 5 / 3
            a_inf = 0.18
            u_inf = 1.55 * a_inf
            p_inf = a_inf^2 / gamma
            R_obs3 = 0.3
            c_obs3 = (-0.3, 0.0, 0.0)
            dip3 = DipoleField((0.0, 0.0, -0.2 * R_obs3^3), c_obs3; r_min = 0.08)
            obs3 = SphereObstacle(c_obs3, R_obs3; thermal_bc = :adiabatic, magnetic_bc = :insulating)
            bcs5 = DomainBoundaries(
                3;
                faces = (
                    SupersonicInflowBoundary(
                        1.0, (u_inf, 0.0, 0.0), p_inf; B_in = (0.0, 0.0, 0.015), dim = 3, n_comp = 3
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
                N = (20, 16, 16),
                bounds = ((-1.25, 1.25), (-1.0, 1.0), (-1.0, 1.0)),
                collision = HRRCollision(; tau = 0.56, sigma = 0.98),
                bcs = bcs5,
                mhd = true,
                tau_g = 0.56,
                compressible = true,
                gamma = gamma,
                constant_transport = true,
                mu_visc = 0.015,
                tau_max = 3.0,
                glm = true,
                glm_alpha = 0.15,
                shock_sensor = true,
                cubic_defect = true,
                field_splitting = dip3,
                obstacles = obs3,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(
                sim;
                rho = 1.0,
                u = x -> begin
                    r3 = hypot(x[1] - c_obs3[1], x[2] - c_obs3[2], x[3] - c_obs3[3])^3
                    s = clamp(1.0 - R_obs3^3 / max(r3, R_obs3^3), 0.0, 1.0)
                    return (u_inf * s, 0.0, 0.0)
                end,
                p = p_inf,
                B = (0.0, 0.0, 0.015),
            )
            run_simulation!(sim; nsteps = 12)
            rs, ul2, es, bl2 = _collect_comp_fingerprint(sim)
            @test sim.work.floor_hits[1] == 0
            @test isapprox(rs, 5131.499694051242; rtol = 1.0e-12)
            @test isapprox(ul2, 18.526495678366043; rtol = 1.0e-12)
            @test isapprox(es, 337.72285698919194; rtol = 1.0e-12)
            @test isapprox(bl2, 1.5678137166031183; rtol = 1.0e-12)
            GC.gc(true)
        end
    end
end
