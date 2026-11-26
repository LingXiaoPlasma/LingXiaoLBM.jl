using Test
using KernelAbstractions: CPU
using LingXiaoLBM

@testset "Stage 4a: Static 2:1 Telescopic Nested Mesh Refinement" begin
    @testset "Option & Geometry Validation" begin
        @test_throws ArgumentError NestedBox(())
        @test_throws ArgumentError NestedBox((1:3, 1:8)) # < 4 cells
        @test_throws ArgumentError NestedBox(((1.0, 0.5), (0.0, 1.0))) # hi <= lo
        @test_throws ArgumentError NestedRefinementConfig(NestedBox{2}[])

        # Insufficient margin (< 2 coarse cells from parent boundary)
        @test_throws ArgumentError Simulation(
            ; dim = 2, N = (16, 16), refinement = NestedRefinementConfig(NestedBox((2:12, 5:12))),
        )
        # Dimension mismatch
        @test_throws ArgumentError Simulation(
            ; dim = 2, N = (16, 16), refinement = NestedRefinementConfig(NestedBox((5:12,))),
        )
        # Active MPI ranks intersecting NestedBox must overlap it by >= margin (1-cell overlap throws ArgumentError)
        err_ov = try
            run_simulated_ranks(make_simulated_comms(2)) do c
                Simulation(
                    ;
                    dim = 2, N = (16, 16),
                    refinement = NestedRefinementConfig(NestedBox((3:9, 5:12))),
                    comm = c, procs = (2, 1),
                )
            end
            nothing
        catch e
            e
        end
        @test err_ov isa TaskFailedException && err_ov.task.exception isa ArgumentError
        # Incompatible with nonzero Galilean shift U0
        @test_throws ArgumentError Simulation(
            ;
            dim = 2, N = (16, 16), compressible = true, U0 = (1, 0),
            refinement = NestedRefinementConfig(NestedBox((5:12, 5:12))),
        )

        # Physical-bounds snapping
        sim_b = Simulation(
            ;
            dim = 2, N = (16, 16), bounds = ((0.0, 1.6), (0.0, 1.6)),
            refinement = NestedRefinementConfig(NestedBox(((0.4, 1.2), (0.4, 1.2)))),
        )
        @test num_levels(sim_b) == 2
        @test sim_b.fine.parent_ranges == (5:12, 5:12)
        @test finest_level(sim_b).grid.N == (16, 16)
        @test finest_level(sim_b).grid.dx ≈ 0.05
        @test finest_level(sim_b).dt ≈ 0.5 * sim_b.dt
        @test_throws ArgumentError level_sim(sim_b, -1)
        @test_throws ArgumentError level_sim(sim_b, 2)

        # Obstacle outside finest nested level throws ArgumentError
        @test_throws ArgumentError Simulation(
            ;
            dim = 2, N = (32, 32), bounds = ((0.0, 1.0), (0.0, 1.0)),
            obstacles = CylinderObstacle((0.1, 0.5), 0.12),
            refinement = NestedRefinementConfig(NestedBox((9:24, 9:24))),
        )
    end

    @testset "2D Planar Couette (BGK/TRT/MRT/HRR, tau_c=0.8 & 1.0) & Poiseuille GuoForcing" begin
        # 1. Exact linear shear Couette flow across 2:1 interface (verifies post-collision f* reconstruction!)
        Ny = 20
        u_top = 0.04
        bcs_c = DomainBoundaries(
            2;
            faces = (
                PeriodicBoundary(),
                PeriodicBoundary(),
                BounceBackBoundary((0.0, 0.0)),
                BounceBackBoundary((u_top, 0.0)),
            ),
        )
        for (label, coll) in (
                ("BGK tau=0.8", BGKCollision(; tau = 0.8)),
                ("BGK tau=1.0", BGKCollision(; tau = 1.0)),
                ("TRT tau=0.8", TRTCollision(; tau = 0.8)),
                ("MRT tau=0.8", MRTCollision(; tau = 0.8)),
                ("HRR tau=0.8", HRRCollision(; tau = 0.8)),
            )
            sim_c = Simulation(
                CPU();
                dim = 2, n_comp = 2, N = (16, Ny), bounds = ((0.0, 16.0), (0.0, Float64(Ny))),
                collision = coll, bcs = bcs_c,
                refinement = NestedRefinementConfig(NestedBox((5:12, 5:16))),
            )
            init_fields!(sim_c; rho = 1.0, u = x -> (u_top * x[2] / Ny, 0.0))
            run_simulation!(sim_c; nsteps = 120)
            f_sim = finest_level(sim_c)
            ir_f = interior_ranges(f_sim.grid)
            max_err = 0.0
            for j in 1:f_sim.grid.N[2], i in 1:f_sim.grid.N[1]
                y = cell_coord(f_sim.grid, 2, j)
                u_ex = u_top * y / Ny
                max_err = max(max_err, abs(f_sim.state.fields.u[ir_f[1][i], ir_f[2][j], 1] - u_ex))
            end
            @test max_err / u_top < 2.0e-4
        end

        # 2. 2D Poiseuille channel with ConstantBodyForce + GuoForcing across 2:1 interface
        H = 24.0
        tau_p = 0.8
        nu_p = (1.0 / 3.0) * (tau_p - 0.5)
        u_max_p = 0.03
        Fx = 8.0 * nu_p * u_max_p / (H * H)
        bcs_p = DomainBoundaries(
            2;
            faces = (
                PeriodicBoundary(),
                PeriodicBoundary(),
                BounceBackBoundary((0.0, 0.0)),
                BounceBackBoundary((0.0, 0.0)),
            ),
        )
        sim_p = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (16, 24), bounds = ((0.0, 16.0), (0.0, H)),
            collision = TRTCollision(; tau = tau_p, magic = 3 / 16),
            forcing = ConstantBodyForce((Fx, 0.0)),
            bcs = bcs_p,
            refinement = NestedRefinementConfig(NestedBox((5:12, 6:19))),
        )
        init_fields!(sim_p; rho = 1.0, u = x -> (4.0 * u_max_p * (x[2] / H) * (1.0 - x[2] / H), 0.0))
        run_simulation!(sim_p; nsteps = 200)
        f_p = finest_level(sim_p)
        ir_fp = interior_ranges(f_p.grid)
        max_p_err = 0.0
        max_x_asym = 0.0
        for j in 1:f_p.grid.N[2]
            y = cell_coord(f_p.grid, 2, j)
            u_ex = 4.0 * u_max_p * (y / H) * (1.0 - y / H)
            u_left = f_p.state.fields.u[ir_fp[1][1], ir_fp[2][j], 1]
            u_right = f_p.state.fields.u[ir_fp[1][end], ir_fp[2][j], 1]
            max_x_asym = max(max_x_asym, abs(u_left - u_right))
            for i in 1:f_p.grid.N[1]
                max_p_err = max(max_p_err, abs(f_p.state.fields.u[ir_fp[1][i], ir_fp[2][j], 1] - u_ex))
            end
        end
        @test max_p_err / u_max_p < 0.03
        @test max_x_asym / u_max_p < 1.0e-3

        # 3. Compressible :hermite with shock_sensor = true (c_filter = 0.13) + obstacle force delegation
        sim_h = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (24, 24), bounds = ((0.0, 1.0), (0.0, 1.0)),
            collision = HRRCollision(; tau = 0.65),
            compressible = true, gamma = 1.4, shock_sensor = true,
            obstacles = CylinderObstacle((0.5, 0.5), 0.08),
            refinement = NestedRefinementConfig(NestedBox((7:18, 7:18))),
        )
        init_fields!(sim_h; rho = 1.0, u = (0.05, 0.0), T = 1.0)
        run_simulation!(sim_h; nsteps = 6)
        @test sim_h.work.floor_hits[1] == 0
        @test finest_level(sim_h).work.floor_hits[1] == 0
        @test compute_obstacle_force(sim_h) == compute_obstacle_force(finest_level(sim_h))
        @test compute_obstacle_torque(sim_h) == compute_obstacle_torque(finest_level(sim_h))
        @test maximum(abs, compute_obstacle_force(sim_h)) > 1.0e-6
    end

    @testset "2D Isothermal Taylor-Green Vortex: Viscous Decay, Mass Conservation & CPU/KA Parity" begin
        function run_tgv_nested(use_ka::Bool)
            N = (32, 32)
            L = 2.0 * pi
            tau_c = 0.65
            sim = Simulation(
                CPU();
                dim = 2, n_comp = 2, N = N, bounds = ((0.0, L), (0.0, L)),
                collision = BGKCollision(; tau = tau_c),
                refinement = NestedRefinementConfig(NestedBox((9:24, 9:24))),
                use_ka_on_cpu = use_ka,
            )
            u0 = 0.02
            init_fields!(
                sim;
                rho = x -> 1.0 - (u0^2 / (4.0 * sim.lattice.cs2)) * (cos(2.0 * x[1]) + cos(2.0 * x[2])),
                u = x -> (-u0 * cos(x[1]) * sin(x[2]), u0 * sin(x[1]) * cos(x[2])),
            )
            m0 = compute_total_mass(sim)
            ek0 = compute_kinetic_energy(sim)
            run_simulation!(sim; nsteps = 40)
            m1 = compute_total_mass(sim)
            ek1 = compute_kinetic_energy(sim)
            return sim, m0, m1, ek0, ek1
        end

        s_cpu, m0, m1, ek0, ek1 = run_tgv_nested(false)
        s_ka, _, _, _, _ = run_tgv_nested(true)

        # Exact time lockstep across levels
        @test s_cpu.step == 40
        @test finest_level(s_cpu).step == 80
        @test finest_level(s_cpu).t ≈ s_cpu.t

        # Discrete mass conservation (O(dx^2) non-refluxed coarse-fine interface)
        @test abs(m1 - m0) / abs(m0) < 1.0e-4

        # Analytical viscous kinetic-energy decay: E_k(t) = E_k(0) * exp(-4 * nu_lat * k_lat^2 * t_lat)
        nu_lat = s_cpu.lattice.cs2 * (0.65 - 0.5)
        k_lat = 2.0 * pi / 32.0
        ek_analytic = ek0 * exp(-4.0 * nu_lat * k_lat^2 * 40.0)
        @test abs(ek1 - ek_analytic) / ek_analytic < 0.02

        # Fine interior smoothly matches coarse analytical velocity (no interface blowup)
        f_sim = finest_level(s_cpu)
        ir_f = interior_ranges(f_sim.grid)
        @test maximum(abs, f_sim.state.fields.u[ir_f..., :]) < 0.021
        decay_tgv = exp(-2.0 * nu_lat * k_lat^2 * 40.0)
        ir_c = interior_ranges(s_cpu.grid)
        linf_tgv = maximum(
            abs(s_cpu.state.fields.u[ir_c[1][i], ir_c[2][j], 1] - (-0.02 * cos(cell_coord(s_cpu.grid, 1, i)) * sin(cell_coord(s_cpu.grid, 2, j)) * decay_tgv))
                for i in 1:32, j in 1:32
        ) / 0.02
        @test linf_tgv < 0.02

        # CPU vs KA parity on both levels
        @test maximum(abs, s_cpu.state.fields.rho[ir_c...] .- s_ka.state.fields.rho[ir_c...]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.u[ir_c..., :] .- s_ka.state.fields.u[ir_c..., :]) <= 1.0e-13
        @test maximum(abs, f_sim.state.fields.rho[ir_f...] .- finest_level(s_ka).state.fields.rho[ir_f...]) <= 1.0e-13
        @test maximum(abs, f_sim.state.fields.u[ir_f..., :] .- finest_level(s_ka).state.fields.u[ir_f..., :]) <= 1.0e-13
    end

    @testset "1D3C Vectorial MHD Alfven Wave Transmission Across 2:1 Interface" begin
        function run_1d_alfven(use_ka::Bool)
            sim = Simulation(
                CPU();
                dim = 1, n_comp = 3, N = 64, bounds = ((0.0, 64.0),),
                mhd = true, tau_g = 0.53, mu_visc = 0.0, tau_v = 0.52,
                compressible = true, compressible_scheme = :vectorial,
                gamma = 5.0 / 3.0, glm = true, shock_sensor = false,
                field_splitting = UniformBackgroundField((0.15, 0.0, 0.0)),
                refinement = NestedRefinementConfig(NestedBox((21:44,))),
                use_ka_on_cpu = use_ka,
            )
            # Right-going Alfven wave packet centered at x=12 (coarse), propagating into fine [20, 44]
            amp = 0.02
            init_fields!(
                sim;
                rho = 1.0,
                u = x -> (0.0, -amp * exp(-((x[1] - 12.0) / 4.0)^2), 0.0),
                p = 0.1,
                B = x -> (0.0, amp * exp(-((x[1] - 12.0) / 4.0)^2), 0.0),
            )
            m0 = compute_total_mass(sim)
            run_simulation!(sim; nsteps = 120) # travels 120 * 0.15 = 18 -> centered at x=30 (inside fine patch!)
            m1 = compute_total_mass(sim)
            return sim, m0, m1
        end

        s_cpu, m0, m1 = run_1d_alfven(false)
        s_ka, _, _ = run_1d_alfven(true)
        f_cpu = finest_level(s_cpu)
        f_ka = finest_level(s_ka)

        @test s_cpu.work.floor_hits[1] == 0
        @test f_cpu.work.floor_hits[1] == 0
        @test abs(m1 - m0) / abs(m0) < 1.0e-4

        # Peak of wave packet has cleanly entered the fine patch around x = 30
        ir_f = interior_ranges(f_cpu.grid)
        by_f = f_cpu.state.fields.B[ir_f..., 2]
        @test maximum(by_f) > 0.012
        # Negligible spurious reflection left behind in coarse region x < 16
        ir_c = interior_ranges(s_cpu.grid)
        by_c = s_cpu.state.fields.B[ir_c..., 2]
        @test maximum(abs, by_c[1:12]) < 0.002

        # CPU vs KA parity on both levels
        @test maximum(abs, s_cpu.state.fields.B[ir_c..., :] .- s_ka.state.fields.B[ir_c..., :]) <= 1.0e-13
        @test maximum(abs, f_cpu.state.fields.B[ir_f..., :] .- f_ka.state.fields.B[ir_f..., :]) <= 1.0e-13
    end

    @testset "3-Level (4:1) Telescopic Hierarchy & Exact Time/Step Lockstep" begin
        ref3 = NestedRefinementConfig(
            NestedBox((7:26, 7:26)),   # level 1: 40x40
            NestedBox((11:30, 11:30)), # level 2: 40x40 at dx/4
        )
        s_cpu = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (32, 32), bounds = ((0.0, 32.0), (0.0, 32.0)),
            collision = TRTCollision(; tau = 0.65),
            refinement = ref3,
            use_ka_on_cpu = false,
        )
        s_ka = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (32, 32), bounds = ((0.0, 32.0), (0.0, 32.0)),
            collision = TRTCollision(; tau = 0.65),
            refinement = ref3,
            use_ka_on_cpu = true,
        )
        @test num_levels(s_cpu) == 3
        @test level_sim(s_cpu, 1).grid.dx ≈ 0.5
        @test level_sim(s_cpu, 2).grid.dx ≈ 0.25

        for s in (s_cpu, s_ka)
            init_fields!(
                s;
                rho = x -> 1.0 + 0.02 * exp(-((x[1] - 16.0)^2 + (x[2] - 16.0)^2) / 16.0),
                u = (0.02, 0.01),
            )
            run_simulation!(s; nsteps = 8)
        end

        @test s_cpu.step == 8
        @test level_sim(s_cpu, 1).step == 16
        @test level_sim(s_cpu, 2).step == 32
        @test level_sim(s_cpu, 2).t ≈ s_cpu.t

        for lvl in 0:2
            a = level_sim(s_cpu, lvl)
            b = level_sim(s_ka, lvl)
            ir = interior_ranges(a.grid)
            @test maximum(abs, a.state.fields.rho[ir...] .- b.state.fields.rho[ir...]) <= 1.0e-13
            @test maximum(abs, a.state.fields.u[ir..., :] .- b.state.fields.u[ir..., :]) <= 1.0e-13
        end
    end

    @testset "3D3C Nested Vectorial Magnetosphere-Ionosphere Coupling & JLD2 Checkpointing" begin
        function build_nested_3d_mi(use_ka::Bool)
            r_sph = 0.25
            r_cav = 0.55
            p_inf = 0.004
            dip = DipoleField((0.0, 0.0, -0.35 * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.08)
            obs = SphereObstacle(
                (0.0, 0.0, 0.0), r_sph;
                hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.008, magnetic_bc = :conducting,
            )
            iono = IonosphereConfig(
                ; r_iono = 0.125, r_fac = 0.42, r_ib = r_sph, n_theta_hem = 9, n_phi = 32,
                conductance = UniformConductance(5.0, 2.0),
                couple_every = 2, u_max = 0.08, low_lat_bc = :dirichlet, tol = 1.0e-11,
            )
            bcs = DomainBoundaries(
                3;
                faces = (
                    SupersonicInflowBoundary(1.0, (0.15, 0.0, 0.0), p_inf; dim = 3, B_in = (0.0, 0.0, -0.02)),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                ),
            )
            # Coarse 16x12x12 over [-2, 2] x [-1.5, 1.5] x [-1.5, 1.5] (dx=0.25)
            # Fine 16x12x12 over [-1, 1] x [-0.75, 0.75] x [-0.75, 0.75] (dx=0.125) hosting sphere + ionosphere!
            sim = Simulation(
                CPU();
                dim = 3, n_comp = 3, N = (16, 12, 12),
                bounds = ((-2.0, 2.0), (-1.5, 1.5), (-1.5, 1.5)),
                bcs = bcs, mhd = true, tau_g = 0.55, mu_visc = 0.002,
                compressible = true, compressible_scheme = :vectorial,
                boris_cA = 0.25, tau_v = 0.53, gamma = 5.0 / 3.0,
                glm = true, shock_sensor = true,
                field_splitting = dip, obstacles = obs, ionosphere = iono,
                refinement = NestedRefinementConfig(NestedBox((5:12, 4:9, 4:9))),
                use_ka_on_cpu = use_ka,
            )
            init_fields!(
                sim;
                rho = 1.0,
                u = x -> begin
                    r = hypot(x[1], x[2], x[3])
                    fac = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
                    return (0.15 * fac, 0.0, 0.0)
                end,
                p = p_inf,
                B = (0.0, 0.0, -0.02),
            )
            run_simulation!(sim; nsteps = 6)
            return sim
        end

        s_cpu = build_nested_3d_mi(false)
        s_ka = build_nested_3d_mi(true)
        f_cpu = finest_level(s_cpu)
        f_ka = finest_level(s_ka)

        @test num_levels(s_cpu) == 2
        @test s_cpu.obstacles === nothing
        @test s_cpu.ionosphere === nothing
        @test f_cpu.obstacles !== nothing
        @test f_cpu.ionosphere !== nothing
        @test s_cpu.work.floor_hits[1] == 0
        @test f_cpu.work.floor_hits[1] == 0

        cpcp = cross_polar_cap_potential(s_cpu)
        @test cpcp.north > 1.0e-6
        @test cpcp.south > 1.0e-6

        ir_c = interior_ranges(s_cpu.grid)
        ir_f = interior_ranges(f_cpu.grid)
        @test maximum(abs, s_cpu.state.fields.B[ir_c..., :] .- s_ka.state.fields.B[ir_c..., :]) <= 1.0e-12
        @test maximum(abs, f_cpu.state.fields.B[ir_f..., :] .- f_ka.state.fields.B[ir_f..., :]) <= 1.0e-12
        @test maximum(abs, f_cpu.ionosphere.solver.phi_solved .- f_ka.ionosphere.solver.phi_solved) <= 1.0e-12

        # Lossless JLD2 checkpoint round-trip across nested levels + ionosphere
        mktempdir() do tmpd
            ckpt = joinpath(tmpd, "nested_mi_ckpt.jld2")
            save_checkpoint(s_cpu, ckpt)
            s_re = load_checkpoint(ckpt, CPU())
            @test num_levels(s_re) == 2
            @test cross_polar_cap_potential(s_re) == cpcp
            run_simulation!(s_cpu; nsteps = 2)
            run_simulation!(s_re; nsteps = 2)
            @test maximum(abs, finest_level(s_re).ionosphere.solver.phi_solved .- finest_level(s_cpu).ionosphere.solver.phi_solved) <= 1.0e-14
            @test maximum(abs, finest_level(s_re).state.fields.B[ir_f..., :] .- finest_level(s_cpu).state.fields.B[ir_f..., :]) <= 1.0e-14
        end
    end

    function _nested_max_err(s_rank, s_ref)
        part = s_rank.dist.partition
        g = s_rank.grid
        ref_h = s_ref.grid.halo
        ir = interior_ranges(g)
        ref_idx = ntuple(d -> (first(part.global_ranges[d]) + ref_h):(last(part.global_ranges[d]) + ref_h), length(g.N))
        err = max(
            Float64(maximum(abs, s_rank.state.fields.rho[ir...] .- s_ref.state.fields.rho[ref_idx...])),
            Float64(maximum(abs, s_rank.state.fields.u[ir..., :] .- s_ref.state.fields.u[ref_idx..., :])),
            Float64(maximum(abs, s_rank.state.fields.p[ir...] .- s_ref.state.fields.p[ref_idx...])),
        )
        if !isempty(s_ref.state.fields.B)
            err = max(err, Float64(maximum(abs, s_rank.state.fields.B[ir..., :] .- s_ref.state.fields.B[ref_idx..., :])))
        end
        if s_ref.ionosphere !== nothing
            err = max(err, Float64(maximum(abs, s_rank.ionosphere.solver.phi_solved .- s_ref.ionosphere.solver.phi_solved)))
        end
        if s_ref.fine !== nothing && hasproperty(s_rank.fine, :sim)
            err = max(err, _nested_max_err(s_rank.fine.sim, s_ref.fine.sim))
        end
        return err
    end

    @testset "Stage 4b: Co-Located Multi-Rank MPI Across 2:1 Nested Levels" begin

        # 2D isothermal 2-level TGV across (2, 1) and (2, 2)
        function run_2d_nested_tgv(comm, procs)
            L = 2.0 * pi
            s = Simulation(
                CPU();
                dim = 2, n_comp = 2, N = (24, 24),
                bounds = ((0.0, L), (0.0, L)),
                collision = HRRCollision(; tau = 0.8),
                refinement = NestedRefinementConfig(NestedBox((7:18, 7:18))),
                comm = comm, procs = procs,
            )
            init_fields!(
                s;
                rho = x -> 1.0 - 0.0004 * (cos(2 * x[1]) + cos(2 * x[2])) * 0.75,
                u = x -> (-0.02 * cos(x[1]) * sin(x[2]), 0.02 * sin(x[1]) * cos(x[2])),
            )
            run_simulation!(s; nsteps = 8)
            return s
        end
        ref_2d = run_2d_nested_tgv(nothing, nothing)
        for procs in ((2, 1), (2, 2))
            sims_d = run_simulated_ranks(c -> run_2d_nested_tgv(c, procs), make_simulated_comms(prod(procs)))
            for sr in sims_d
                @test _nested_max_err(sr, ref_2d) <= 1.0e-13
            end
        end

        # 3-level (4:1) 2D isothermal nested hierarchy across (2, 1)
        function run_3lvl_nested(comm, procs)
            L = 2.0 * pi
            s = Simulation(
                CPU();
                dim = 2, n_comp = 2, N = (24, 24),
                bounds = ((0.0, L), (0.0, L)),
                collision = HRRCollision(; tau = 0.8),
                refinement = NestedRefinementConfig(
                    [
                        NestedBox((7:18, 7:18)),
                        NestedBox((7:18, 7:18)),
                    ]
                ),
                comm = comm, procs = procs,
            )
            init_fields!(
                s;
                rho = 1.0,
                u = x -> (-0.015 * cos(x[1]) * sin(x[2]), 0.015 * sin(x[1]) * cos(x[2])),
            )
            run_simulation!(s; nsteps = 4)
            return s
        end
        ref_3l = run_3lvl_nested(nothing, nothing)
        sims_3l = run_simulated_ranks(c -> run_3lvl_nested(c, (2, 1)), make_simulated_comms(2))
        for sr in sims_3l
            @test num_levels(sr) == 3
            @test _nested_max_err(sr, ref_3l) <= 1.0e-13
        end

        # 3D3C nested :vectorial + DipoleField + SphereObstacle + IonosphereConfig straddling rank seams
        function run_3d_nested_mi(comm, procs)
            r_sph = 0.25
            r_cav = 0.55
            p_inf = 0.004
            dip = DipoleField((0.0, 0.0, -0.35 * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.08)
            obs = SphereObstacle(
                (0.0, 0.0, 0.0), r_sph;
                hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.008, magnetic_bc = :conducting,
            )
            iono = IonosphereConfig(
                ; r_iono = 0.125, r_fac = 0.42, r_ib = r_sph, n_theta_hem = 9, n_phi = 32,
                conductance = UniformConductance(5.0, 2.0),
                couple_every = 2, u_max = 0.08, low_lat_bc = :dirichlet, tol = 1.0e-11,
            )
            bcs = DomainBoundaries(
                3;
                faces = (
                    SupersonicInflowBoundary(1.0, (0.15, 0.0, 0.0), p_inf; dim = 3, B_in = (0.0, 0.0, -0.02)),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                ),
            )
            sim = Simulation(
                CPU();
                dim = 3, n_comp = 3, N = (16, 12, 12),
                bounds = ((-2.0, 2.0), (-1.5, 1.5), (-1.5, 1.5)),
                bcs = bcs, mhd = true, tau_g = 0.55, mu_visc = 0.002,
                compressible = true, compressible_scheme = :vectorial,
                boris_cA = 0.25, tau_v = 0.53, gamma = 5.0 / 3.0,
                glm = true, shock_sensor = true,
                field_splitting = dip, obstacles = obs, ionosphere = iono,
                refinement = NestedRefinementConfig(NestedBox((5:12, 4:9, 4:9))),
                comm = comm, procs = procs,
            )
            init_fields!(
                sim;
                rho = 1.0,
                u = x -> begin
                    r = hypot(x[1], x[2], x[3])
                    fac = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
                    return (0.15 * fac, 0.0, 0.0)
                end,
                p = p_inf,
                B = (0.0, 0.0, -0.02),
            )
            run_simulation!(sim; nsteps = 4)
            return sim
        end
        ref_mi = run_3d_nested_mi(nothing, nothing)
        for procs in ((2, 1, 1), (2, 2, 1))
            sims_mi = run_simulated_ranks(c -> run_3d_nested_mi(c, procs), make_simulated_comms(prod(procs)))
            for sr in sims_mi
                @test _nested_max_err(sr, ref_mi) <= 1.0e-12
            end
        end
    end

    @testset "Stage 4c: Conservative Coarse-Fine Flux Refluxing (:vectorial)" begin
        function _total_B_flux(sim)
            ir = interior_ranges(sim.grid)
            B = Array(sim.state.fields.B)[ir..., :]
            dV = Float64(sim.grid.dx)^length(sim.grid.N)
            C = size(B, ndims(B))
            return [sum(selectdim(B, ndims(B), a)) * dV for a in 1:C]
        end

        # 1) 1D3C :vectorial MHD pulse crossing 2:1 interface (reflux=true vs reflux=false)
        function run_1d_mhd_pulse(reflux::Bool; use_ka::Bool = false)
            s = Simulation(
                CPU();
                dim = 1, n_comp = 3, N = (32,), bounds = ((0.0, 1.0),),
                mhd = true, tau_g = 0.6, compressible = true, compressible_scheme = :vectorial,
                tau_v = 0.56, gamma = 5 / 3, shock_sensor = false, glm = false,
                refinement = NestedRefinementConfig(NestedBox((11:22,)); reflux = reflux),
                use_ka_on_cpu = use_ka,
            )
            init_fields!(
                s;
                rho = x -> 1.0 + 0.35 * exp(-((x[1] - 0.32) / 0.08)^2),
                u = x -> (0.12 + 0.05 * exp(-((x[1] - 0.32) / 0.08)^2), 0.04 * sin(2 * pi * x[1]), -0.03 * cos(2 * pi * x[1])),
                p = x -> 0.08 + 0.04 * exp(-((x[1] - 0.32) / 0.08)^2),
                B = x -> (0.06, 0.05 * cos(2 * pi * x[1]), 0.04 * sin(2 * pi * x[1])),
            )
            m0 = compute_total_mass(s)
            p0 = compute_total_momentum(s)
            e0 = compute_total_energy(s)
            b0 = _total_B_flux(s)
            run_simulation!(s; nsteps = 20)
            return (
                sim = s,
                dm = abs(compute_total_mass(s) - m0),
                dp = maximum(abs, compute_total_momentum(s) .- p0),
                de = abs(compute_total_energy(s) - e0),
                db = maximum(abs, _total_B_flux(s) .- b0),
            )
        end

        r_on = run_1d_mhd_pulse(true)
        r_off = run_1d_mhd_pulse(false)
        r_ka = run_1d_mhd_pulse(true; use_ka = true)
        @test r_on.sim.work.floor_hits[1] == 0
        @test r_on.sim.fine.sim.work.floor_hits[1] == 0
        @test r_on.dm <= 1.0e-13
        @test r_on.dp <= 1.0e-13
        @test r_on.de <= 1.0e-13
        @test r_on.db <= 1.0e-13
        @test r_off.dm > 1.0e-6 # non-refluxed drifts measurably when shock/pulse crosses CF interface
        @test r_off.de > 1.0e-7
        ir1 = interior_ranges(r_on.sim.grid)
        @test maximum(abs, r_on.sim.state.fields.rho[ir1...] .- r_ka.sim.state.fields.rho[ir1...]) <= 1.0e-13
        @test maximum(abs, r_on.sim.state.fields.B[ir1..., :] .- r_ka.sim.state.fields.B[ir1..., :]) <= 1.0e-13

        # 2) 2D2C :vectorial blast wave crossing 2:1 interface: 2-level + 3-level + MPI (2, 2) + KA parity
        function run_2d_blast(boxes; comm = nothing, procs = nothing, use_ka::Bool = false, nsteps::Int = 10)
            s = Simulation(
                CPU();
                dim = 2, n_comp = 2, N = (24, 24), bounds = ((0.0, 1.0), (0.0, 1.0)),
                compressible = true, compressible_scheme = :vectorial,
                tau_v = 0.56, gamma = 5 / 3, shock_sensor = false,
                refinement = NestedRefinementConfig(boxes; reflux = true),
                comm = comm, procs = procs, use_ka_on_cpu = use_ka,
            )
            init_fields!(
                s;
                rho = x -> 1.0 + 0.3 * exp(-((x[1] - 0.35)^2 + (x[2] - 0.5)^2) / 0.015),
                u = x -> (0.06, -0.04),
                p = x -> 0.08 + 0.05 * exp(-((x[1] - 0.35)^2 + (x[2] - 0.5)^2) / 0.015),
            )
            m0 = compute_total_mass(s)
            p0 = compute_total_momentum(s)
            e0 = compute_total_energy(s)
            run_simulation!(s; nsteps = nsteps)
            return (
                sim = s,
                dm = abs(compute_total_mass(s) - m0),
                dp = maximum(abs, compute_total_momentum(s) .- p0),
                de = abs(compute_total_energy(s) - e0),
            )
        end

        b2 = run_2d_blast([NestedBox((7:18, 7:18))])
        b2_ka = run_2d_blast([NestedBox((7:18, 7:18))]; use_ka = true)
        @test b2.dm <= 1.0e-13
        @test b2.dp <= 1.0e-13
        @test b2.de <= 1.0e-13
        ir2 = interior_ranges(b2.sim.grid)
        @test maximum(abs, b2.sim.state.fields.rho[ir2...] .- b2_ka.sim.state.fields.rho[ir2...]) <= 1.0e-13

        # 2D MPI (2, 2) reflux parity vs serial
        sims_b2_mpi = run_simulated_ranks(make_simulated_comms(4)) do c
            run_2d_blast([NestedBox((7:18, 7:18))]; comm = c, procs = (2, 2))
        end
        for sr in sims_b2_mpi
            @test sr.dm <= 1.0e-13
            @test sr.de <= 1.0e-13
            @test _nested_max_err(sr.sim, b2.sim) <= 1.0e-13
        end

        # 3-level (4:1) 2D2C :vectorial exact composite conservation across all 3 levels
        b3l = run_2d_blast([NestedBox((7:18, 7:18)), NestedBox((7:18, 7:18))]; nsteps = 6)
        @test num_levels(b3l.sim) == 3
        @test b3l.dm <= 1.0e-13
        @test b3l.dp <= 1.0e-13
        @test b3l.de <= 1.0e-13

        # 3) 3D3C :vectorial MHD pulse crossing 2:1 interface + JLD2 checkpoint parity
        s3 = Simulation(
            CPU();
            dim = 3, n_comp = 3, N = (12, 12, 12), bounds = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
            mhd = true, tau_g = 0.6, compressible = true, compressible_scheme = :vectorial,
            tau_v = 0.56, gamma = 5 / 3, shock_sensor = false, glm = false,
            refinement = NestedRefinementConfig(NestedBox((4:9, 4:9, 4:9)); reflux = true),
        )
        init_fields!(
            s3;
            rho = x -> 1.0 + 0.25 * exp(-((x[1] - 0.35)^2 + (x[2] - 0.5)^2 + (x[3] - 0.5)^2) / 0.03),
            u = (0.06, 0.03, -0.02),
            p = x -> 0.06 + 0.03 * exp(-((x[1] - 0.35)^2 + (x[2] - 0.5)^2 + (x[3] - 0.5)^2) / 0.03),
            B = x -> (0.04, 0.03 * sin(2 * pi * x[1]), 0.03 * cos(2 * pi * x[2])),
        )
        m30 = compute_total_mass(s3)
        p30 = compute_total_momentum(s3)
        e30 = compute_total_energy(s3)
        b30 = _total_B_flux(s3)
        run_simulation!(s3; nsteps = 4)
        @test abs(compute_total_mass(s3) - m30) <= 1.0e-13
        @test maximum(abs, compute_total_momentum(s3) .- p30) <= 1.0e-13
        @test abs(compute_total_energy(s3) - e30) <= 1.0e-13
        @test maximum(abs, _total_B_flux(s3) .- b30) <= 1.0e-13

        mktempdir() do tmpd
            ck = joinpath(tmpd, "reflux3d.jld2")
            save_checkpoint(s3, ck)
            s3_rl = load_checkpoint(ck, CPU())
            @test s3_rl.fine.reflux !== nothing
            run_simulation!(s3; nsteps = 2)
            run_simulation!(s3_rl; nsteps = 2)
            @test maximum(abs, s3.state.fields.rho .- s3_rl.state.fields.rho) == 0.0
            @test maximum(abs, s3.state.fields.B .- s3_rl.state.fields.B) == 0.0
        end

        # 4) Regression checks from adversarial review:
        #    (a) SplitB0 restrict_to_coarse! must include B0 when recovering coarse p/T
        s_b0 = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)),
            mhd = true, field_splitting = UniformBackgroundField((0.0, 2.0)),
            compressible = true, compressible_scheme = :vectorial, tau_v = 0.6, gamma = 5 / 3,
            refinement = NestedRefinementConfig(NestedBox((5:12, 5:12)); reflux = true),
        )
        init_fields!(s_b0; rho = 1.0, u = (0.0, 0.0), p = 0.1, B = (0.0, 0.0))
        @test maximum(abs, s_b0.state.fields.p[interior_ranges(s_b0.grid)...] .- 0.1) <= 1.0e-13

        #    (b) ConstantBodyForce reflux must subtract 0.5*F shift on c_ext (no spurious +0.5*F/rho jump)
        s_frc_on = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)),
            forcing = ConstantBodyForce((0.005, 0.0)),
            compressible = true, compressible_scheme = :vectorial, tau_v = 0.6, gamma = 5 / 3,
            refinement = NestedRefinementConfig(NestedBox((5:12, 5:12)); reflux = true),
        )
        s_frc_off = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)),
            forcing = ConstantBodyForce((0.005, 0.0)),
            compressible = true, compressible_scheme = :vectorial, tau_v = 0.6, gamma = 5 / 3,
            refinement = NestedRefinementConfig(NestedBox((5:12, 5:12)); reflux = false),
        )
        init_fields!(s_frc_on; rho = 1.0, u = (0.0, 0.0), p = 0.2)
        init_fields!(s_frc_off; rho = 1.0, u = (0.0, 0.0), p = 0.2)
        run_simulation!(s_frc_on; nsteps = 5)
        run_simulation!(s_frc_off; nsteps = 5)
        u_x_on = s_frc_on.state.fields.u[interior_ranges(s_frc_on.grid)..., 1]
        u_x_off = s_frc_off.state.fields.u[interior_ranges(s_frc_off.grid)..., 1]
        @test abs(u_x_on[4, 8] - u_x_off[4, 8]) <= 5.0e-4 # no +0.5*F = +0.0025 jump at c_ext

        #    (c) Non-axial custom lattice (D2Q9) with reflux=true throws ArgumentError
        @test_throws ArgumentError Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (16, 16), lattice = D2Q9(),
            compressible = true, compressible_scheme = :vectorial,
            refinement = NestedRefinementConfig(NestedBox((5:12, 5:12)); reflux = true),
        )
    end

    @testset "Stage 4d: Partial-Overlap Sub-Communicator Nested MPI" begin
        # 1) 2D isothermal TGV on 4 ranks (4, 1): Ranks 0 & 3 inactive outer, Ranks 1 & 2 active inner
        function run_partial_2d_iso(comm, procs)
            L = 2.0 * pi
            s = Simulation(
                CPU();
                dim = 2, n_comp = 2, N = (32, 24), bounds = ((0.0, L), (0.0, 0.75 * L)),
                collision = HRRCollision(; tau = 0.8),
                refinement = NestedRefinementConfig(NestedBox((10:23, 6:19))),
                comm = comm, procs = procs,
            )
            init_fields!(
                s;
                rho = x -> 1.0 - 0.0004 * (cos(2 * x[1]) + cos(2 * x[2])) * 0.75,
                u = x -> (-0.02 * cos(x[1]) * sin(x[2]), 0.02 * sin(x[1]) * cos(x[2])),
            )
            run_simulation!(s; nsteps = 6)
            return s
        end
        ref_p2d = run_partial_2d_iso(nothing, nothing)
        sims_p2d = run_simulated_ranks(c -> run_partial_2d_iso(c, (4, 1)), make_simulated_comms(4))
        @test !hasproperty(sims_p2d[1].fine, :sim) # Rank 0 is inactive outer rank
        @test hasproperty(sims_p2d[2].fine, :sim)  # Rank 1 is active inner rank
        @test hasproperty(sims_p2d[3].fine, :sim)  # Rank 2 is active inner rank
        @test !hasproperty(sims_p2d[4].fine, :sim) # Rank 3 is inactive outer rank
        for sr in sims_p2d
            @test num_levels(sr) == 2
            @test _nested_max_err(sr, ref_p2d) <= 1.0e-13
        end

        # 2) Seam-aligned reflux=true throws ArgumentError collectively; reflux=false succeeds with parity
        err_seam = try
            run_simulated_ranks(make_simulated_comms(4)) do c
                Simulation(
                    CPU();
                    dim = 2, n_comp = 2, N = (32, 24),
                    compressible = true, compressible_scheme = :vectorial, tau_v = 0.56,
                    refinement = NestedRefinementConfig(NestedBox((9:24, 6:19)); reflux = true),
                    comm = c, procs = (4, 1),
                )
            end
            nothing
        catch e
            e
        end
        @test err_seam isa TaskFailedException && err_seam.task.exception isa ArgumentError

        function run_partial_2d_vec(box, reflux::Bool, comm, procs; nsteps::Int = 6)
            s = Simulation(
                CPU();
                dim = 2, n_comp = 2, N = (32, 24), bounds = ((0.0, 1.0), (0.0, 0.75)),
                compressible = true, compressible_scheme = :vectorial,
                tau_v = 0.56, gamma = 5 / 3, shock_sensor = false,
                refinement = NestedRefinementConfig(box; reflux = reflux),
                comm = comm, procs = procs,
            )
            init_fields!(
                s;
                rho = x -> 1.0 + 0.25 * exp(-((x[1] - 0.35)^2 + (x[2] - 0.375)^2) / 0.015),
                u = (0.06, -0.03),
                p = x -> 0.08 + 0.04 * exp(-((x[1] - 0.35)^2 + (x[2] - 0.375)^2) / 0.015),
            )
            m0 = compute_total_mass(s)
            e0 = compute_total_energy(s)
            run_simulation!(s; nsteps = nsteps)
            return (sim = s, dm = abs(compute_total_mass(s) - m0), de = abs(compute_total_energy(s) - e0))
        end

        # Seam-aligned with reflux=false
        ref_seam_off = run_partial_2d_vec(NestedBox((9:24, 6:19)), false, nothing, nothing)
        sims_seam_off = run_simulated_ranks(
            c -> run_partial_2d_vec(NestedBox((9:24, 6:19)), false, c, (4, 1)), make_simulated_comms(4),
        )
        for sr in sims_seam_off
            @test _nested_max_err(sr.sim, ref_seam_off.sim) <= 1.0e-13
        end

        # Interior-seam partial-overlap with reflux=true + .pvtr VTK + sharded JLD2 restart
        ref_pvec = run_partial_2d_vec(NestedBox((10:23, 6:19)), true, nothing, nothing)
        mktempdir() do tmpd
            pvtr_base = joinpath(tmpd, "partial_vec")
            ckpt_path = joinpath(tmpd, "partial_vec.jld2")
            ser_files = write_vtk_fields(ref_pvec.sim, joinpath(tmpd, "ser_vec"))
            d0_ser = load_vtk_fields(ser_files[1])
            d1_ser = load_vtk_fields(ser_files[2])

            comms4 = make_simulated_comms(4)
            res_pvec = run_simulated_ranks(comms4) do c
                r = run_partial_2d_vec(NestedBox((10:23, 6:19)), true, c, (4, 1))
                write_vtk_fields(r.sim, pvtr_base)
                save_checkpoint(r.sim, ckpt_path)
                s_rl = load_checkpoint(ckpt_path, CPU(); comm = c)
                @test num_levels(s_rl) == 2
                run_simulation!(r.sim; nsteps = 2)
                run_simulation!(s_rl; nsteps = 2)
                @test maximum(abs, r.sim.state.fields.rho .- s_rl.state.fields.rho) == 0.0
                if hasproperty(r.sim.fine, :sim)
                    @test maximum(abs, r.sim.fine.sim.state.fields.u .- s_rl.fine.sim.state.fields.u) == 0.0
                end
                return r
            end
            for r in res_pvec
                @test r.dm <= 1.0e-13
                @test r.de <= 1.0e-13
            end
            d0_mpi = load_vtk_fields(pvtr_base * ".pvtr")
            d1_mpi = load_vtk_fields(pvtr_base * "_L1.pvtr")
            @test maximum(abs, d0_mpi.rho .- d0_ser.rho) <= 1.0e-13
            @test maximum(abs, d1_mpi.rho .- d1_ser.rho) <= 1.0e-13
        end

        # 3) 3D3C partial-overlap nested M-I on (4, 1, 1): global force/torque/CPCP match on ALL 4 ranks
        function run_partial_3d_mi(comm, procs)
            r_sph = 0.25
            r_cav = 0.55
            p_inf = 0.004
            dip = DipoleField((0.0, 0.0, -0.35 * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.08)
            obs = SphereObstacle(
                (0.0, 0.0, 0.0), r_sph;
                hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.008, magnetic_bc = :conducting,
            )
            iono = IonosphereConfig(
                ; r_iono = 0.125, r_fac = 0.42, r_ib = r_sph, n_theta_hem = 7, n_phi = 24,
                conductance = UniformConductance(5.0, 2.0),
                couple_every = 2, u_max = 0.08, low_lat_bc = :dirichlet, tol = 1.0e-11,
            )
            bcs = DomainBoundaries(
                3;
                faces = (
                    SupersonicInflowBoundary(1.0, (0.15, 0.0, 0.0), p_inf; dim = 3, B_in = (0.0, 0.0, -0.02)),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                ),
            )
            s = Simulation(
                CPU();
                dim = 3, n_comp = 3, N = (32, 12, 12),
                bounds = ((-4.0, 4.0), (-1.5, 1.5), (-1.5, 1.5)),
                bcs = bcs, mhd = true, tau_g = 0.55, mu_visc = 0.002,
                compressible = true, compressible_scheme = :vectorial,
                boris_cA = 0.25, tau_v = 0.53, gamma = 5.0 / 3.0,
                glm = true, shock_sensor = true,
                field_splitting = dip, obstacles = obs, ionosphere = iono,
                refinement = NestedRefinementConfig(NestedBox((12:21, 4:9, 4:9)); reflux = true),
                comm = comm, procs = procs,
            )
            init_fields!(
                s;
                rho = 1.0,
                u = x -> begin
                    r = hypot(x[1], x[2], x[3])
                    fac = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
                    return (0.15 * fac, 0.0, 0.0)
                end,
                p = p_inf,
                B = (0.0, 0.0, -0.02),
            )
            run_simulation!(s; nsteps = 4)
            return (
                sim = s,
                force = compute_obstacle_force(s),
                torque = compute_obstacle_torque(s),
                cpcp = cross_polar_cap_potential(s),
            )
        end

        ref_p3d = run_partial_3d_mi(nothing, nothing)
        res_p3d = run_simulated_ranks(c -> run_partial_3d_mi(c, (4, 1, 1)), make_simulated_comms(4))
        @test !hasproperty(res_p3d[1].sim.fine, :sim)
        @test hasproperty(res_p3d[2].sim.fine, :sim)
        @test hasproperty(res_p3d[3].sim.fine, :sim)
        @test !hasproperty(res_p3d[4].sim.fine, :sim)
        @test [is_level_active(r.sim, 0) for r in res_p3d] == [true, true, true, true]
        @test [is_level_active(r.sim, 1) for r in res_p3d] == [false, true, true, false]
        @test_throws ArgumentError is_level_active(res_p3d[1].sim, -1)
        @test_throws ArgumentError is_level_active(res_p3d[1].sim, 2)
        for r in res_p3d
            @test _nested_max_err(r.sim, ref_p3d.sim) <= 1.0e-12
            @test maximum(abs, r.force .- ref_p3d.force) <= 1.0e-12 * max(1.0, maximum(abs, ref_p3d.force))
            @test maximum(abs, r.torque .- ref_p3d.torque) <= 1.0e-12 * max(1.0, maximum(abs, ref_p3d.torque))
            @test abs(r.cpcp.north - ref_p3d.cpcp.north) <= 1.0e-12
            @test abs(r.cpcp.south - ref_p3d.cpcp.south) <= 1.0e-12
        end
    end

    @testset "Nested Interface Polish, Timers & 3D Halo-Slab CPU/KA Parity" begin
        function build_3d_nested(use_ka::Bool; enable_timer::Bool = false)
            s = Simulation(
                CPU();
                dim = 3, n_comp = 3, N = (12, 12, 12),
                bounds = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                mhd = true, tau_g = 0.6,
                compressible = true, compressible_scheme = :vectorial,
                tau_v = 0.6, gamma = 5.0 / 3.0, glm = true, boris_cA = 0.3,
                refinement = NestedRefinementConfig(NestedBox((4:9, 4:9, 4:9)); reflux = true),
                use_ka_on_cpu = use_ka,
                enable_timer = enable_timer,
            )
            init_fields!(
                s;
                rho = x -> 1.0 + 0.08 * sin(2 * pi * x[1]) * cos(2 * pi * x[2]),
                u = x -> (0.04 * cos(2 * pi * x[2]), -0.03 * sin(2 * pi * x[3]), 0.02 * sin(2 * pi * x[1])),
                p = x -> 0.04 + 0.005 * cos(2 * pi * x[3]),
                B = x -> (0.02 * sin(2 * pi * x[2]), 0.015 * cos(2 * pi * x[3]), -0.01 * sin(2 * pi * x[1])),
            )
            return s
        end

        s_cpu = build_3d_nested(false; enable_timer = true)
        s_ka = build_3d_nested(true; enable_timer = false)
        @test is_level_active(s_cpu, 0)
        @test is_level_active(s_cpu, 1)
        @test occursin("levels=2", sprint(show, s_cpu))
        @test occursin("levels=2", sprint(show, MIME("text/plain"), s_cpu))

        run_simulation!(s_cpu; nsteps = 3)
        run_simulation!(s_ka; nsteps = 3)
        for lvl in 0:1
            sc = level_sim(s_cpu, lvl)
            sk = level_sim(s_ka, lvl)
            ir = interior_ranges(sc.grid)
            @test maximum(abs, sc.state.fields.rho[ir...] .- sk.state.fields.rho[ir...]) <= 1.0e-13
            @test maximum(abs, sc.state.fields.u[ir..., :] .- sk.state.fields.u[ir..., :]) <= 1.0e-13
            @test maximum(abs, sc.state.fields.p[ir...] .- sk.state.fields.p[ir...]) <= 1.0e-13
            @test maximum(abs, sc.state.fields.B[ir..., :] .- sk.state.fields.B[ir..., :]) <= 1.0e-13
        end
        @test haskey(s_cpu.timer.inner_timers, "nested_prolong")
        @test haskey(s_cpu.timer.inner_timers, "nested_restrict")
        @test haskey(s_cpu.timer.inner_timers, "nested_reflux")
        @test !isempty(s_cpu.fine.sim.timer.inner_timers)

        reset_timer!(s_cpu)
        @test isempty(s_cpu.timer.inner_timers)
        @test isempty(s_cpu.fine.sim.timer.inner_timers)

        # 0 B steady-state allocation on 3D nested CPU (without timer)
        s_alloc = build_3d_nested(false; enable_timer = false)
        for _ in 1:2
            step!(s_alloc)
        end
        @test (@allocated step!(s_alloc)) == 0
    end

    @testset "Multi-Patch (Sibling) NestedBox Refinement (CPU/KA, Reflux, 3-Level, MPI & I/O)" begin
        # 1) Validation guards
        # Overlapping / too-close sibling patches (< 2 coarse cells gap)
        @test_throws ArgumentError Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (24, 16),
            refinement = NestedRefinementConfig((NestedBox((4:10, 4:12)), NestedBox((11:18, 4:12)))),
        )
        @test_throws ArgumentError Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (24, 16),
            refinement = NestedRefinementConfig((NestedBox((4:10, 4:12)), NestedBox((12:18, 4:12)))),
        )
        # Child levels beneath a multi-patch sibling tuple are rejected
        @test_throws ArgumentError NestedRefinementConfig(
            (NestedBox((4:10, 4:12)), NestedBox((14:20, 4:12))),
            NestedBox((5:9, 5:11)),
        )

        # 2) 2D2C :vectorial MHD with 2 disjoint sibling patches: exact reflux conservation, CPU/KA parity, 0 B alloc
        ref_sib = NestedRefinementConfig(
            (NestedBox((4:10, 5:12)), NestedBox((15:21, 5:12))); reflux = true,
        )
        rho_fn = x -> 1.0 + 0.12 * sin(2 * pi * x[1]) * cos(2 * pi * x[2])
        u_fn = x -> (0.04 * sin(2 * pi * x[2]), -0.03 * cos(2 * pi * x[1]))
        B_fn = x -> (0.02 * sin(2 * pi * x[2]), 0.02 * cos(2 * pi * x[1]))

        s_cpu = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (24, 16), bounds = ((0.0, 1.5), (0.0, 1.0)),
            mhd = true, tau_g = 0.7, compressible = true, compressible_scheme = :vectorial,
            tau_v = 0.65, gamma = 5 / 3, refinement = ref_sib,
        )
        s_ka = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (24, 16), bounds = ((0.0, 1.5), (0.0, 1.0)),
            mhd = true, tau_g = 0.7, compressible = true, compressible_scheme = :vectorial,
            tau_v = 0.65, gamma = 5 / 3, use_ka_on_cpu = true, refinement = ref_sib,
        )
        @test num_levels(s_cpu) == 2
        @test num_patches(s_cpu, 0) == 1
        @test num_patches(s_cpu, 1) == 2
        @test is_level_active(s_cpu, 1; patch = 1)
        @test is_level_active(s_cpu, 1; patch = 2)

        init_fields!(s_cpu; rho = rho_fn, u = u_fn, p = 0.25, B = B_fn)
        init_fields!(s_ka; rho = rho_fn, u = u_fn, p = 0.25, B = B_fn)

        ir = interior_ranges(s_cpu.grid)
        m0 = sum(s_cpu.state.fields.rho[ir...])
        px0 = sum(s_cpu.state.fields.rho[ir...] .* s_cpu.state.fields.u[ir..., 1])
        py0 = sum(s_cpu.state.fields.rho[ir...] .* s_cpu.state.fields.u[ir..., 2])
        e0 = sum(s_cpu.state.fields.E_tot[ir...])
        bx0 = sum(s_cpu.state.fields.B[ir..., 1])
        by0 = sum(s_cpu.state.fields.B[ir..., 2])

        run_simulation!(s_cpu; nsteps = 8)
        run_simulation!(s_ka; nsteps = 8)

        m1 = sum(s_cpu.state.fields.rho[ir...])
        px1 = sum(s_cpu.state.fields.rho[ir...] .* s_cpu.state.fields.u[ir..., 1])
        py1 = sum(s_cpu.state.fields.rho[ir...] .* s_cpu.state.fields.u[ir..., 2])
        e1 = sum(s_cpu.state.fields.E_tot[ir...])
        bx1 = sum(s_cpu.state.fields.B[ir..., 1])
        by1 = sum(s_cpu.state.fields.B[ir..., 2])
        @test abs(m1 - m0) / m0 <= 1.0e-13
        @test abs(px1 - px0) <= 1.0e-13
        @test abs(py1 - py0) <= 1.0e-13
        @test abs(e1 - e0) / e0 <= 1.0e-13
        @test abs(bx1 - bx0) <= 1.0e-13
        @test abs(by1 - by0) <= 1.0e-13

        @test maximum(abs, s_cpu.state.fields.rho[ir...] .- s_ka.state.fields.rho[ir...]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.B[ir..., :] .- s_ka.state.fields.B[ir..., :]) <= 1.0e-13
        for p_idx in 1:2
            fc = level_sim(s_cpu, 1; patch = p_idx)
            fk = level_sim(s_ka, 1; patch = p_idx)
            irf = interior_ranges(fc.grid)
            @test fc.step == 16
            @test maximum(abs, fc.state.fields.rho[irf...] .- fk.state.fields.rho[irf...]) <= 1.0e-13
            @test maximum(abs, fc.state.fields.B[irf..., :] .- fk.state.fields.B[irf..., :]) <= 1.0e-13
        end

        step!(s_cpu)
        @test (@allocated step!(s_cpu)) == 0

        # 3) 3-level telescopic parent -> 2 sibling finest patches
        ref_3s = NestedRefinementConfig(
            NestedBox((4:21, 4:13)),
            (NestedBox((4:12, 5:14)), NestedBox((20:28, 5:14)));
            reflux = true,
        )
        s3 = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (24, 16), bounds = ((0.0, 1.5), (0.0, 1.0)),
            compressible = true, compressible_scheme = :vectorial, tau_v = 0.65, gamma = 5 / 3,
            refinement = ref_3s,
        )
        @test num_levels(s3) == 3
        @test num_patches(s3, 1) == 1
        @test num_patches(s3, 2) == 2
        init_fields!(s3; rho = rho_fn, u = u_fn, p = 0.25)
        run_simulation!(s3; nsteps = 3)
        @test level_sim(s3, 1).step == 6
        @test level_sim(s3, 2; patch = 1).step == 12
        @test level_sim(s3, 2; patch = 2).step == 12
        @test abs(level_sim(s3, 2; patch = 1).t - s3.t) <= 1.0e-14
        @test abs(level_sim(s3, 2; patch = 2).t - s3.t) <= 1.0e-14

        # 4) Partial-overlap MPI (2, 1): Rank 0 owns Patch 1 only, Rank 1 owns Patch 2 only + JLD2 + VTK
        s_ser = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (24, 16), bounds = ((0.0, 1.5), (0.0, 1.0)),
            mhd = true, tau_g = 0.7, compressible = true, compressible_scheme = :vectorial,
            tau_v = 0.65, gamma = 5 / 3, refinement = ref_sib,
        )
        init_fields!(s_ser; rho = rho_fn, u = u_fn, p = 0.25, B = B_fn)
        run_simulation!(s_ser; nsteps = 6)

        comms2 = make_simulated_comms(2)
        mktempdir() do tmpdir
            ckpt = joinpath(tmpdir, "multipatch_mpi.jld2")
            vtk_base = joinpath(tmpdir, "multipatch_vtk")
            res = run_simulated_ranks(comms2) do c
                sm = Simulation(
                    CPU();
                    dim = 2, n_comp = 2, N = (24, 16), bounds = ((0.0, 1.5), (0.0, 1.0)),
                    mhd = true, tau_g = 0.7, compressible = true, compressible_scheme = :vectorial,
                    tau_v = 0.65, gamma = 5 / 3, comm = c, procs = (2, 1), refinement = ref_sib,
                )
                act1 = is_level_active(sm, 1; patch = 1)
                act2 = is_level_active(sm, 1; patch = 2)
                init_fields!(sm; rho = rho_fn, u = u_fn, p = 0.25, B = B_fn)
                run_simulation!(sm; nsteps = 3)
                save_checkpoint(sm, ckpt)
                sm_rl = load_checkpoint(ckpt, CPU(); comm = c)
                run_simulation!(sm; nsteps = 3)
                run_simulation!(sm_rl; nsteps = 3)
                vtk_files = write_vtk_fields(sm, vtk_base)
                ir_loc = interior_ranges(sm.grid)
                gr = sm.dist.partition.global_ranges
                ir_ser = interior_ranges(s_ser.grid)
                d_ser = maximum(abs, sm.state.fields.rho[ir_loc...] .- s_ser.state.fields.rho[ir_ser[1][gr[1]], ir_ser[2][gr[2]]])
                d_rl = maximum(abs, sm.state.fields.rho[ir_loc...] .- sm_rl.state.fields.rho[ir_loc...])
                (c.rank, act1, act2, d_ser, d_rl, length(vtk_files))
            end
            for (rk, act1, act2, d_ser, d_rl, n_vtk) in res
                @test act1 == (rk == 0)
                @test act2 == (rk == 1)
                @test d_ser <= 1.0e-13
                @test d_rl == 0.0
                @test n_vtk >= 2
            end
        end
    end

    @testset "Repartitioned All-Ranks Fine-Level MPI Load Balancing (repartition=true)" begin
        rho_fn = x -> 1.0 + 0.15 * exp(-((x[1] - 0.5)^2 + (x[2] - 0.375)^2) / 0.02)
        u_fn = x -> (0.04 * sin(2 * pi * x[2] / 0.75), -0.03 * cos(2 * pi * x[1]))
        B_fn = x -> (0.02 * sin(2 * pi * x[2] / 0.75), 0.02 * sin(2 * pi * x[1]))
        box_c = NestedBox((11:22, 6:19))

        # 1) 4-rank (4, 1) with central box (normally leaves ranks 0 & 3 idle):
        #    repartition=true distributes fine box across all 4 ranks with exact serial parity & reflux conservation
        for is_vec in (false, true)
            ref_ser = NestedRefinementConfig(box_c; reflux = is_vec, repartition = false)
            ref_rep = NestedRefinementConfig(box_c; reflux = is_vec, repartition = true)
            kw = is_vec ?
                (mhd = true, tau_g = 0.7, compressible = true, compressible_scheme = :vectorial, tau_v = 0.65, gamma = 5 / 3) :
                (collision = BGKCollision(; tau = 0.7), mhd = false, compressible = false)

            s_ser = Simulation(
                CPU();
                dim = 2, n_comp = 2, N = (32, 24), bounds = ((0.0, 1.0), (0.0, 0.75)),
                refinement = ref_ser, kw...,
            )
            init_fields!(s_ser; rho = rho_fn, u = u_fn, p = 0.25, B = B_fn)
            run_simulation!(s_ser; nsteps = 6)

            comms4 = make_simulated_comms(4)
            mktempdir() do tmpdir
                ckpt = joinpath(tmpdir, "rep_mpi_$(is_vec).jld2")
                res = run_simulated_ranks(comms4) do c
                    sm = Simulation(
                        CPU();
                        dim = 2, n_comp = 2, N = (32, 24), bounds = ((0.0, 1.0), (0.0, 0.75)),
                        comm = c, procs = (4, 1), refinement = ref_rep, kw...,
                    )
                    act = is_level_active(sm, 1)
                    f_cells = prod(level_sim(sm, 1).grid.N)
                    init_fields!(sm; rho = rho_fn, u = u_fn, p = 0.25, B = B_fn)
                    ir_loc = interior_ranges(sm.grid)
                    m0 = global_reduce(sum(sm.state.fields.rho[ir_loc...]), +, c)
                    run_simulation!(sm; nsteps = 3)
                    save_checkpoint(sm, ckpt)
                    sm_rl = load_checkpoint(ckpt, CPU(); comm = c)
                    run_simulation!(sm; nsteps = 3)
                    run_simulation!(sm_rl; nsteps = 3)
                    m1 = global_reduce(sum(sm.state.fields.rho[ir_loc...]), +, c)
                    gr = sm.dist.partition.global_ranges
                    ir_ser = interior_ranges(s_ser.grid)
                    d_ser = maximum(abs, sm.state.fields.rho[ir_loc...] .- s_ser.state.fields.rho[ir_ser[1][gr[1]], ir_ser[2][gr[2]]])
                    d_rl = maximum(abs, sm.state.fields.rho[ir_loc...] .- sm_rl.state.fields.rho[ir_loc...])
                    (act, f_cells, abs(m1 - m0) / m0, d_ser, d_rl)
                end
                for (act, f_cells, dm, d_ser, d_rl) in res
                    @test act == true
                    @test f_cells > 0
                    @test d_ser <= 1.0e-13
                    @test d_rl == 0.0
                    if is_vec
                        @test dm <= 1.0e-13
                    end
                end
            end
        end

        # 2) Regression: SplitB0 + repartition=true + load_checkpoint must preserve B0 on stage_sim
        bg_b0 = UniformBackgroundField((0.0, 0.5))
        ref_b0_ser = NestedRefinementConfig(box_c; reflux = true, repartition = false)
        ref_b0_rep = NestedRefinementConfig(box_c; reflux = true, repartition = true)
        s_b0_ser = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (32, 24), bounds = ((0.0, 1.0), (0.0, 0.75)),
            mhd = true, field_splitting = bg_b0, tau_g = 0.7,
            compressible = true, compressible_scheme = :vectorial, tau_v = 0.65, gamma = 5 / 3,
            refinement = ref_b0_ser,
        )
        init_fields!(s_b0_ser; rho = rho_fn, u = u_fn, p = 0.25, B = B_fn)
        run_simulation!(s_b0_ser; nsteps = 4)
        mktempdir() do tmpdir
            ckpt_b0 = joinpath(tmpdir, "rep_splitb0.jld2")
            res_b0 = run_simulated_ranks(make_simulated_comms(4)) do c
                sm = Simulation(
                    CPU();
                    dim = 2, n_comp = 2, N = (32, 24), bounds = ((0.0, 1.0), (0.0, 0.75)),
                    mhd = true, field_splitting = bg_b0, tau_g = 0.7,
                    compressible = true, compressible_scheme = :vectorial, tau_v = 0.65, gamma = 5 / 3,
                    comm = c, procs = (4, 1), refinement = ref_b0_rep,
                )
                init_fields!(sm; rho = rho_fn, u = u_fn, p = 0.25, B = B_fn)
                run_simulation!(sm; nsteps = 2)
                save_checkpoint(sm, ckpt_b0)
                sm_rl = load_checkpoint(ckpt_b0, CPU(); comm = c)
                run_simulation!(sm; nsteps = 2)
                run_simulation!(sm_rl; nsteps = 2)
                ir_loc = interior_ranges(sm.grid)
                gr = sm.dist.partition.global_ranges
                ir_ser = interior_ranges(s_b0_ser.grid)
                d_ser = maximum(abs, sm.state.fields.p[ir_loc...] .- s_b0_ser.state.fields.p[ir_ser[1][gr[1]], ir_ser[2][gr[2]]])
                d_rl = maximum(abs, sm.state.fields.p[ir_loc...] .- sm_rl.state.fields.p[ir_loc...])
                (d_ser, d_rl)
            end
            for (d_ser, d_rl) in res_b0
                @test d_ser <= 1.0e-13
                @test d_rl == 0.0
            end
        end

        # 3) Regression: 3-level repartition=true with non-divisible Level-1 span (11 cells / 4 ranks)
        ref_3r_ser = NestedRefinementConfig(NestedBox((10:20, 6:19)), NestedBox((5:16, 6:21)); reflux = true, repartition = false)
        ref_3r_rep = NestedRefinementConfig(NestedBox((10:20, 6:19)), NestedBox((5:16, 6:21)); reflux = true, repartition = true)
        s_3r_ser = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (32, 24), bounds = ((0.0, 1.0), (0.0, 0.75)),
            compressible = true, compressible_scheme = :vectorial, tau_v = 0.65, gamma = 5 / 3,
            refinement = ref_3r_ser,
        )
        init_fields!(s_3r_ser; rho = rho_fn, u = u_fn, p = 0.25)
        run_simulation!(s_3r_ser; nsteps = 2)
        res_3r = run_simulated_ranks(make_simulated_comms(4)) do c
            sm = Simulation(
                CPU();
                dim = 2, n_comp = 2, N = (32, 24), bounds = ((0.0, 1.0), (0.0, 0.75)),
                compressible = true, compressible_scheme = :vectorial, tau_v = 0.65, gamma = 5 / 3,
                comm = c, procs = (4, 1), refinement = ref_3r_rep,
            )
            init_fields!(sm; rho = rho_fn, u = u_fn, p = 0.25)
            run_simulation!(sm; nsteps = 2)
            ir_loc = interior_ranges(sm.grid)
            gr = sm.dist.partition.global_ranges
            ir_ser = interior_ranges(s_3r_ser.grid)
            maximum(abs, sm.state.fields.rho[ir_loc...] .- s_3r_ser.state.fields.rho[ir_ser[1][gr[1]], ir_ser[2][gr[2]]])
        end
        @test maximum(res_3r) <= 1.0e-13
    end
end
