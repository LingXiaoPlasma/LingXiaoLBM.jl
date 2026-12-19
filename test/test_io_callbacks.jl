using Test
using JLD2
using KernelAbstractions
using ReadVTK
using StaticArrays
using WriteVTK
using LingXiaoLBM

@testset "Diagnostics, JLD2 Checkpointing, VTK I/O & Callbacks" begin
    @testset "Diagnostics Conservation & Divergence Checks" begin
        sim = Simulation(
            CPU();
            dim = 2,
            n_comp = 3,
            N = (16, 16),
            bounds = ((0.0, 1.0), (0.0, 1.0)),
            collision = HRRCollision(; tau = 0.65),
            mhd = true,
            tau_g = 0.65,
            compressible = true,
            gamma = 5 / 3,
            glm = true,
            shock_sensor = true,
        )
        init_fields!(
            sim;
            rho = x -> 1.0 + 0.1 * sin(2 * pi * x[1]),
            u = x -> (0.05 * cos(2 * pi * x[2]), 0.04 * sin(2 * pi * x[1]), 0.02),
            p = 0.05,
            B = x -> (0.04 * cos(2 * pi * x[2]), 0.04 * cos(2 * pi * x[1]), 0.03),
        )
        m0 = compute_total_mass(sim)
        p0 = compute_total_momentum(sim)
        ek0 = compute_kinetic_energy(sim)
        em0 = compute_magnetic_energy(sim)
        ei0 = compute_internal_energy(sim)
        et0 = compute_total_energy(sim)
        @test isapprox(et0, ek0 + em0 + ei0; rtol = 1.0e-13)
        @test compute_divergence_B(sim).l2 < 1.0e-12

        run_simulation!(sim; nsteps = 10)
        @test isapprox(compute_total_mass(sim), m0; rtol = 1.0e-13)
        @test isapprox(compute_total_momentum(sim), p0; atol = 1.0e-12)
        @test isapprox(compute_total_energy(sim), et0; rtol = 1.0e-13)
        J = compute_current_density_field(sim)
        @test size(J) == (16, 16, 3)
        @test maximum(abs, J[:, :, 3]) > 0.0
    end

    @testset "JLD2 Checkpoint Bitwise Restart Parity (20 Steps)" begin
        bcs = DomainBoundaries(
            2;
            faces = (
                RegularizedInflowBoundary(x -> (0.03 * (1.0 - 0.1 * cos(2 * pi * x[2])), 0.0, 0.0)),
                RegularizedOutflowBoundary(; rho_out = 1.0),
                BounceBackBoundary((0.0, 0.0, 0.0)),
                BounceBackBoundary((0.0, 0.0, 0.0)),
            ),
        )
        obs = CylinderObstacle((0.45, 0.5), 0.14; omega = 0.02, thermal_bc = :isothermal, T_wall = 1.04)
        dipole = LineDipole2D((0.0, -0.008), (0.45, 0.5))

        function make_sim()
            s = Simulation(
                CPU();
                dim = 2,
                n_comp = 3,
                N = (24, 18),
                bounds = ((0.0, 4.0 / 3.0), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.65, sigma = 0.98),
                bcs = bcs,
                obstacles = obs,
                obstacle_mode = :bouzidi_linear,
                mhd = true,
                field_splitting = dipole,
                tau_g = 0.65,
                compressible = true,
                gamma = 5 / 3,
                cubic_defect = true,
                shock_sensor = true,
                glm = true,
                metadata = Dict{String, Any}("case" => "restart_parity"),
            )
            init_fields!(s; rho = 1.0, u = (0.03, 0.0, 0.0), T = 1.0, B = (0.0, 0.015, 0.005))
            return s
        end

        sim_cont = make_sim()
        run_simulation!(sim_cont; nsteps = 10)

        mktempdir() do tmpdir
            ckpt_path = joinpath(tmpdir, "state_10.jld2")
            sim_split = make_sim()
            run_simulation!(sim_split; nsteps = 10)
            saved = save_checkpoint(sim_split, ckpt_path)
            @test isfile(saved)

            sim_reloaded = load_checkpoint(ckpt_path, CPU())
            @test sim_reloaded.step == 10
            @test sim_reloaded.t == sim_cont.t
            @test sim_reloaded.metadata["case"] == "restart_parity"

            run_simulation!(sim_cont; nsteps = 10)
            run_simulation!(sim_reloaded; nsteps = 10)

            @test sim_reloaded.step == 20
            @test maximum(abs, sim_cont.state.fields.rho .- sim_reloaded.state.fields.rho) == 0.0
            @test maximum(abs, sim_cont.state.fields.u .- sim_reloaded.state.fields.u) == 0.0
            @test maximum(abs, sim_cont.state.fields.p .- sim_reloaded.state.fields.p) == 0.0
            @test maximum(abs, sim_cont.state.fields.T .- sim_reloaded.state.fields.T) == 0.0
            @test maximum(abs, sim_cont.state.fields.E_tot .- sim_reloaded.state.fields.E_tot) == 0.0
            @test maximum(abs, sim_cont.state.fields.B .- sim_reloaded.state.fields.B) == 0.0
            @test maximum(abs, sim_cont.state.fields.psi .- sim_reloaded.state.fields.psi) == 0.0
            @test maximum(abs, sim_cont.state.f.a .- sim_reloaded.state.f.a) == 0.0
            @test maximum(abs, sim_cont.state.f.b .- sim_reloaded.state.f.b) == 0.0
            @test maximum(abs, sim_cont.state.h.a .- sim_reloaded.state.h.a) == 0.0
            @test maximum(abs, sim_cont.state.g.a .- sim_reloaded.state.g.a) == 0.0
            @test compute_obstacle_force(sim_cont) == compute_obstacle_force(sim_reloaded)

            # KA reload check
            sim_ka = load_checkpoint(ckpt_path, CPU(); use_ka_on_cpu = true)
            run_simulation!(sim_ka; nsteps = 5)
            @test sim_ka.step == 15
        end
    end

    @testset "WriteVTK & ReadVTK Round-Trip (1D, 2D, 3D)" begin
        mktempdir() do tmpdir
            # 1D1C
            s1 = Simulation(CPU(); dim = 1, N = 16, bounds = ((0.0, 2.0),), collision = BGKCollision(; tau = 0.8))
            init_fields!(s1; rho = x -> 1.0 + 0.05 * cos(pi * x[1]), u = x -> (0.04 * sin(pi * x[1]),))
            run_simulation!(s1; nsteps = 5)
            f1 = joinpath(tmpdir, "field_1d")
            write_vtk_fields(s1, f1)
            d1 = load_vtk_fields(f1)
            ir1 = interior_ranges(s1.grid)
            @test haskey(d1, :rho) && haskey(d1, "u")
            @test maximum(abs, d1.rho .- s1.state.fields.rho[ir1...]) <= 1.0e-14
            @test maximum(abs, d1.u_x .- s1.state.fields.u[ir1..., 1]) <= 1.0e-14
            @test maximum(abs, d1.x .- collect(cell_coords(s1.grid)[1])) <= 1.0e-14

            # 2D3C Compressible MHD + GLM + Obstacle + LineDipole2D
            obs2 = CylinderObstacle((0.5, 0.5), 0.16)
            dip2 = LineDipole2D((0.0, -0.005), (0.5, 0.5))
            s2 = Simulation(
                CPU();
                dim = 2,
                n_comp = 3,
                N = (18, 18),
                bounds = ((0.0, 1.0), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.65),
                obstacles = obs2,
                mhd = true,
                field_splitting = dip2,
                tau_g = 0.65,
                compressible = true,
                gamma = 5 / 3,
                glm = true,
                shock_sensor = true,
            )
            init_fields!(s2; rho = 1.0, u = (0.03, -0.01, 0.02), T = 1.1, B = (0.02, 0.03, -0.01))
            run_simulation!(s2; nsteps = 6)
            f2 = joinpath(tmpdir, "field_2d.vtr")
            write_vtk_fields(s2, f2)
            d2 = load_vtk_fields(f2)
            ir2 = interior_ranges(s2.grid)
            @test maximum(abs, d2.rho .- s2.state.fields.rho[ir2...]) <= 1.0e-14
            @test maximum(abs, d2["E_tot"] .- s2.state.fields.E_tot[ir2...]) <= 1.0e-14
            @test maximum(abs, d2.u[:, :, 3] .- s2.state.fields.u[ir2..., 3]) <= 1.0e-14
            @test maximum(abs, d2.B[:, :, 1:3] .- s2.state.fields.B[ir2..., :]) <= 1.0e-14
            @test maximum(abs, d2["B_tot"] .- (s2.state.fields.B[ir2..., :] .+ s2.state.fields.B0[ir2..., :])) <= 1.0e-14
            @test maximum(abs, d2["J"] .- compute_current_density_field(s2)) <= 1.0e-14
            @test maximum(abs, d2["psi"] .- s2.state.fields.psi[ir2...]) <= 1.0e-14
            @test maximum(abs, d2["shock_sensor"] .- s2.state.fields.shock_sensor[ir2...]) <= 1.0e-14
            @test maximum(abs, d2["solid_mask"] .- Float64.(s2.obstacles.solid_mask[ir2...])) == 0.0

            # 3D3C
            s3 = Simulation(
                CPU();
                dim = 3,
                n_comp = 3,
                N = (8, 8, 8),
                bounds = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                collision = BGKCollision(; tau = 0.7),
                mhd = true,
                tau_g = 0.7,
            )
            init_fields!(s3; rho = x -> 1.0 + 0.05 * sin(2 * pi * x[3]), u = (0.02, -0.01, 0.03), B = (0.01, 0.02, -0.02))
            run_simulation!(s3; nsteps = 4)
            f3 = joinpath(tmpdir, "field_3d")
            write_vtk_fields(s3, f3)
            d3 = load_vtk_fields(f3)
            ir3 = interior_ranges(s3.grid)
            @test maximum(abs, d3.rho .- s3.state.fields.rho[ir3...]) <= 1.0e-14
            @test maximum(abs, d3.u .- s3.state.fields.u[ir3..., :]) <= 1.0e-14
            @test maximum(abs, d3.B .- s3.state.fields.B[ir3..., :]) <= 1.0e-14
            GC.gc()
        end
    end

    @testset "Callbacks Execution & PVD Output" begin
        mktempdir() do tmpdir
            obs = CylinderObstacle((0.5, 0.5), 0.15)
            sim = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (16, 16),
                bounds = ((0.0, 1.0), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.7),
                mhd = true,
                tau_g = 0.7,
                compressible = true,
                glm = true,
                obstacles = obs,
            )
            init_fields!(sim; rho = 1.0, u = (0.02, 0.0), T = 1.0, B = (0.02, 0.01))

            io_buf = IOBuffer()
            cb_sum = SummaryCallback(5; io = io_buf)
            cb_cons = ConservationCallback(5)
            cb_div = DivergenceBCallback(5)
            cb_force = ObstacleForceCallback(5; scale = :lattice)
            cb_vtk = VTKCallback(5, tmpdir, "test_run")

            run_simulation!(sim; nsteps = 15, callbacks = (cb_sum, cb_cons, cb_div, cb_force, cb_vtk))

            log_str = String(take!(io_buf))
            @test occursin("step=5", log_str) && occursin("step=15", log_str)
            @test length(cb_cons.history) == 3
            @test cb_cons.history[end].step == 15
            @test length(cb_div.history) == 3
            @test length(cb_force.history) == 3
            @test length(cb_vtk.frames) == 3
            @test isfile(joinpath(tmpdir, "test_run.pvd"))
            pvd_txt = read(joinpath(tmpdir, "test_run.pvd"), String)
            @test occursin("test_run_000005.vtr", pvd_txt)
            @test occursin("test_run_000015.vtr", pvd_txt)
            d_last = load_vtk_fields(joinpath(tmpdir, "test_run_000015.vtr"))
            @test haskey(d_last, :rho) && haskey(d_last, :B)

            # Multi-level nested VTK export writes level 0 + _L1.vtr (with solid_mask on finest level)
            sim_n = Simulation(
                CPU();
                dim = 2, n_comp = 2, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)),
                collision = BGKCollision(; tau = 0.7),
                obstacles = CylinderObstacle((0.5, 0.5), 0.1),
                refinement = NestedRefinementConfig(NestedBox((5:12, 5:12))),
            )
            init_fields!(sim_n; rho = 1.0, u = (0.02, 0.0))
            run_simulation!(sim_n; nsteps = 3)
            files_n = write_vtk_fields(sim_n, joinpath(tmpdir, "nested_out"))
            @test length(files_n) == 2
            @test isfile(files_n[1]) && isfile(files_n[2])
            d_l0 = load_vtk_fields(files_n[1])
            d_l1 = load_vtk_fields(files_n[2])
            @test size(d_l0.rho) == (16, 16)
            @test size(d_l1.rho) == (16, 16)
            @test haskey(d_l1, :solid_mask) && any(>(0.5), d_l1.solid_mask)
        end
    end

    @testset "Multi-Rank Parallel VTK (.pvtr) & Sharded JLD2 Restart" begin
        mktempdir() do tmpdir
            # 1) 2D3C compressible MHD + LineDipole2D + CylinderObstacle parallel .pvtr vs serial .vtr
            function build_2d_mhd_obs(comm, procs)
                obs = CylinderObstacle((0.5, 0.5), 0.14; magnetic_bc = :insulating)
                dip = LineDipole2D((0.0, -0.008), (0.5, 0.5); r_min = 0.05)
                s = Simulation(
                    CPU();
                    dim = 2, n_comp = 3, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)),
                    collision = HRRCollision(; tau = 0.68),
                    obstacles = obs, mhd = true, field_splitting = dip, tau_g = 0.68,
                    compressible = true, gamma = 5 / 3, glm = true, shock_sensor = true,
                    comm = comm, procs = procs,
                )
                init_fields!(
                    s;
                    rho = x -> 1.0 + 0.05 * sin(2 * pi * x[1]),
                    u = x -> (0.03, 0.01 * cos(2 * pi * x[2]), 0.005),
                    T = 1.0,
                    B = (0.01, 0.015, 0.005),
                )
                return s
            end

            s_ser = build_2d_mhd_obs(nothing, nothing)
            run_simulation!(s_ser; nsteps = 6)
            ser_vtr = write_vtk_fields(s_ser, joinpath(tmpdir, "mhd_ser"))[1]
            d_ser = load_vtk_fields(ser_vtr)

            comms4 = make_simulated_comms(4)
            pvtr_base = joinpath(tmpdir, "mhd_mpi")
            sims_mpi = run_simulated_ranks(comms4) do c
                sr = build_2d_mhd_obs(c, (2, 2))
                run_simulation!(sr; nsteps = 6)
                write_vtk_fields(sr, pvtr_base)
                return sr
            end
            @test isfile(pvtr_base * ".pvtr")
            d_mpi = load_vtk_fields(pvtr_base * ".pvtr")
            @test d_mpi.x ≈ d_ser.x
            @test d_mpi.y ≈ d_ser.y
            for key in ("rho", "p", "u", "T", "E_tot", "B", "B0", "B_tot", "J", "psi", "shock_sensor", "solid_mask")
                @test maximum(abs, d_mpi[key] .- d_ser[key]) <= 1.0e-13
            end
            @test maximum(abs, d_mpi.u_x .- d_ser.u_x) <= 1.0e-13
            @test maximum(abs, d_mpi.B_tot_z .- d_ser.B_tot_z) <= 1.0e-13

            # Verify rank 0's per-piece .vtr +1 overlap seam directly (not masked by piece overwrite in _load_pvtr_fields)
            d_p0 = load_vtk_fields(joinpath(pvtr_base, "mhd_mpi_1.vtr"))
            @test size(d_p0.rho) == (9, 9)
            @test maximum(abs, d_p0.rho[9, :] .- d_ser.rho[9, 1:9]) <= 1.0e-13
            @test maximum(abs, d_p0.rho[:, 9] .- d_ser.rho[1:9, 9]) <= 1.0e-13
            @test maximum(abs, d_p0.u[9, :, :] .- d_ser.u[9, 1:9, :]) <= 1.0e-13
            @test maximum(abs, d_p0.B[9, :, :] .- d_ser.B[9, 1:9, :]) <= 1.0e-13
            @test maximum(abs, d_p0.J[9, :, :] .- d_ser.J[9, 1:9, :]) <= 1.0e-13

            # Isothermal MHD + GLM distributed restart regression (GhostExchange.max_comp must include psi slot)
            ckpt_iso_glm = joinpath(tmpdir, "iso_mhd_glm.jld2")
            run_simulated_ranks(make_simulated_comms(2)) do c
                s_ig = Simulation(
                    CPU();
                    dim = 2, n_comp = 2, N = (16, 8), bounds = ((0.0, 1.0), (0.0, 0.5)),
                    collision = BGKCollision(; tau = 0.7), mhd = true, tau_g = 0.7, glm = true,
                    comm = c, procs = (2, 1),
                )
                init_fields!(s_ig; rho = 1.0, u = (0.02, 0.0), B = x -> (0.01, 0.02 * sin(2 * pi * x[1])))
                run_simulation!(s_ig; nsteps = 2)
                save_checkpoint(s_ig, ckpt_iso_glm)
                s_ig_rl = load_checkpoint(ckpt_iso_glm, CPU(); comm = c)
                run_simulation!(s_ig; nsteps = 2)
                run_simulation!(s_ig_rl; nsteps = 2)
                @test maximum(abs, s_ig.state.fields.B .- s_ig_rl.state.fields.B) == 0.0
            end

            # 2) Distributed flat JLD2 checkpoint bitwise restart parity across (2, 2)
            ckpt_flat = joinpath(tmpdir, "flat_mpi_ckpt.jld2")
            run_simulated_ranks(comms4) do c
                save_checkpoint(sims_mpi[c.rank + 1], ckpt_flat; metadata = Dict("tag" => "mpi4"))
            end
            @test isfile(ckpt_flat)
            for r in 0:3
                @test isfile(joinpath(tmpdir, "flat_mpi_ckpt_rank$(lpad(r, 4, '0')).jld2"))
            end

            # Validation errors on mismatched comm / serial-vs-distributed checkpoint
            @test_throws ArgumentError load_checkpoint(ckpt_flat, CPU())
            @test_throws ArgumentError load_checkpoint(ckpt_flat, CPU(); comm = make_simulated_comms(2)[1])
            ser_ckpt = save_checkpoint(s_ser, joinpath(tmpdir, "ser_only.jld2"))
            @test_throws ArgumentError load_checkpoint(ser_ckpt, CPU(); comm = comms4[1])

            sims_re = run_simulated_ranks(comms4) do c
                s_cont = sims_mpi[c.rank + 1]
                s_rl = load_checkpoint(ckpt_flat, CPU(); comm = c)
                @test s_rl.step == 6
                @test s_rl.metadata["tag"] == "mpi4"
                run_simulation!(s_cont; nsteps = 4)
                run_simulation!(s_rl; nsteps = 4)
                @test maximum(abs, s_cont.state.fields.rho .- s_rl.state.fields.rho) == 0.0
                @test maximum(abs, s_cont.state.fields.u .- s_rl.state.fields.u) == 0.0
                @test maximum(abs, s_cont.state.fields.B .- s_rl.state.fields.B) == 0.0
                @test maximum(abs, s_cont.state.f.a .- s_rl.state.f.a) == 0.0
                return s_rl
            end
            @test length(sims_re) == 4

            # 3) Multi-level nested parallel .pvtr + VTKCallback (.pvd) + 3D3C nested M-I sharded restart
            function build_2d_nested(comm, procs)
                s = Simulation(
                    CPU();
                    dim = 2, n_comp = 2, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)),
                    collision = HRRCollision(; tau = 0.75),
                    obstacles = CylinderObstacle((0.5, 0.5), 0.1),
                    refinement = NestedRefinementConfig(NestedBox((5:12, 5:12))),
                    comm = comm, procs = procs,
                )
                init_fields!(s; rho = 1.0, u = x -> (0.02, 0.01 * sin(2 * pi * x[1])))
                return s
            end
            sn_ser = build_2d_nested(nothing, nothing)
            run_simulation!(sn_ser; nsteps = 4)
            ser_n_files = write_vtk_fields(sn_ser, joinpath(tmpdir, "n_ser"))
            d_n0_ser = load_vtk_fields(ser_n_files[1])
            d_n1_ser = load_vtk_fields(ser_n_files[2])

            pvd_dir = joinpath(tmpdir, "mpi_pvd")
            n_mpi_base = joinpath(tmpdir, "n_mpi")
            run_simulated_ranks(comms4) do c
                sr = build_2d_nested(c, (2, 2))
                cb = VTKCallback(2, pvd_dir, "nested")
                run_simulation!(sr; nsteps = 4, callbacks = (cb,))
                write_vtk_fields(sr, n_mpi_base)
            end
            @test isfile(n_mpi_base * ".pvtr")
            @test isfile(n_mpi_base * "_L1.pvtr")
            d_n0_mpi = load_vtk_fields(n_mpi_base * ".pvtr")
            d_n1_mpi = load_vtk_fields(n_mpi_base * "_L1.pvtr")
            @test maximum(abs, d_n0_mpi.rho .- d_n0_ser.rho) <= 1.0e-13
            @test maximum(abs, d_n0_mpi.u .- d_n0_ser.u) <= 1.0e-13
            @test maximum(abs, d_n1_mpi.rho .- d_n1_ser.rho) <= 1.0e-13
            @test maximum(abs, d_n1_mpi.u .- d_n1_ser.u) <= 1.0e-13
            @test maximum(abs, d_n1_mpi.solid_mask .- d_n1_ser.solid_mask) == 0.0
            @test isfile(joinpath(pvd_dir, "nested.pvd"))
            pvd_mpi_txt = read(joinpath(pvd_dir, "nested.pvd"), String)
            @test occursin("nested_000002.pvtr", pvd_mpi_txt)
            @test occursin("nested_000004.pvtr", pvd_mpi_txt)

            # 4) 3D3C nested :vectorial + DipoleField + SphereObstacle + IonosphereConfig sharded restart
            comms2 = make_simulated_comms(2)
            ckpt_nmi = joinpath(tmpdir, "nested_mi_mpi.jld2")
            run_simulated_ranks(comms2) do c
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
                s = Simulation(
                    CPU();
                    dim = 3, n_comp = 3, N = (16, 12, 12),
                    bounds = ((-2.0, 2.0), (-1.5, 1.5), (-1.5, 1.5)),
                    bcs = bcs, mhd = true, tau_g = 0.55, mu_visc = 0.002,
                    compressible = true, compressible_scheme = :vectorial,
                    boris_cA = 0.25, tau_v = 0.53, gamma = 5.0 / 3.0,
                    glm = true, shock_sensor = true,
                    field_splitting = dip, obstacles = obs, ionosphere = iono,
                    refinement = NestedRefinementConfig(NestedBox((5:12, 4:9, 4:9))),
                    comm = c, procs = (2, 1, 1),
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
                run_simulation!(s; nsteps = 2)
                save_checkpoint(s, ckpt_nmi)
                s_rl = load_checkpoint(ckpt_nmi, CPU(); comm = c)
                @test num_levels(s_rl) == 2
                @test s_rl.dist !== nothing && s_rl.fine.sim.dist !== nothing
                run_simulation!(s; nsteps = 2)
                run_simulation!(s_rl; nsteps = 2)
                @test maximum(abs, s.state.fields.B .- s_rl.state.fields.B) == 0.0
                @test maximum(abs, finest_level(s).state.fields.B .- finest_level(s_rl).state.fields.B) == 0.0
                @test maximum(abs, finest_level(s).ionosphere.solver.phi_solved .- finest_level(s_rl).ionosphere.solver.phi_solved) == 0.0
            end
        end
    end
end
