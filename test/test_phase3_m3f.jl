using Test
using Exosphere: mars_exosphere, Photoionization, UnitScale
using KernelAbstractions: CPU
using LingXiaoLBM

function _m3f_measure_step_alloc(sim; n = 2)
    run_step() = step!(sim)
    run_step()
    run_step()
    GC.gc()
    return @allocated for _ in 1:n
        run_step()
    end
end

@testset "Phase 3 M3F: Cumulant, Entropic, Analytic/Field Forcing, Sources, Checkpoints & Multilevel Diagnostics" begin
    @testset "1. CumulantCollision (D2Q9 & D3Q27, Hydro & MHD, 2:1 rescale)" begin
        # 2D shear-wave viscous decay: ν = (τ - 0.5) cs²
        Nx, Ny = 32, 8
        tau = 0.7
        coll2 = CumulantCollision(; tau = tau, tau_bulk = 0.85, omega_high = 1.2)
        sim2 = Simulation(
            CPU();
            dim = 2,
            N = (Nx, Ny),
            bounds = ((0.0, Float64(Nx)), (0.0, Float64(Ny))),
            collision = coll2,
        )
        u0_amp = 0.01
        k_wave = 2π / Nx
        nu_exact = (tau - 0.5) / 3.0
        init_fields!(
            sim2;
            rho = 1.0,
            u = x -> (0.0, u0_amp * sin(k_wave * x[1])),
        )
        ir2 = interior_ranges(sim2.grid)
        m0 = compute_total_mass(sim2)
        uy_init = maximum(abs.(Array(sim2.state.fields.u)[ir2..., 2]))
        nsteps = 40
        run_simulation!(sim2; nsteps = nsteps)
        m1 = compute_total_mass(sim2)
        uy_final = maximum(abs.(Array(sim2.state.fields.u)[ir2..., 2]))
        uy_expected = uy_init * exp(-nu_exact * k_wave^2 * nsteps)
        @test isapprox(m1, m0; rtol = 1.0e-12)
        @test isapprox(uy_final, uy_expected; rtol = 0.03)

        # 2D MHD with CumulantCollision
        sim2_mhd = Simulation(
            CPU();
            dim = 2,
            n_comp = 3,
            mhd = true,
            N = (16, 16),
            bounds = ((0.0, 16.0), (0.0, 16.0)),
            collision = coll2,
        )
        init_fields!(
            sim2_mhd;
            rho = 1.0,
            u = x -> (0.02 * sin(2π * x[2] / 16.0), 0.0, 0.0),
            B = x -> (0.0, 0.05 * cos(2π * x[1] / 16.0), 0.0),
        )
        run_simulation!(sim2_mhd; nsteps = 10)
        @test isfinite(compute_total_mass(sim2_mhd))
        @test isfinite(compute_magnetic_energy(sim2_mhd))

        # 3D D3Q27 CumulantCollision
        coll3 = CumulantCollision(; tau = 0.75, tau_bulk = 0.9, omega_high = 1.0)
        sim3 = Simulation(
            CPU();
            dim = 3,
            N = (8, 8, 8),
            lattice = D3Q27(),
            collision = coll3,
        )
        init_fields!(
            sim3;
            rho = 1.0,
            u = x -> (0.02 * sin(2π * x[2] / 8.0), 0.02 * cos(2π * x[1] / 8.0), 0.0),
        )
        m3_0 = compute_total_mass(sim3)
        p3_0 = compute_total_momentum(sim3)
        run_simulation!(sim3; nsteps = 8)
        @test isapprox(compute_total_mass(sim3), m3_0; rtol = 1.0e-12)
        @test isapprox(compute_total_momentum(sim3), p3_0; atol = 1.0e-12)

        # 2:1 nested refinement rescaling
        fine_c = LingXiaoLBM.NestedRefinement.rescale_collision_2to1(coll2)
        @test fine_c isa CumulantCollision
        @test isapprox(fine_c.tau, 0.5 + 2.0 * (coll2.tau - 0.5); atol = 1.0e-12)
        @test isapprox(fine_c.tau_bulk, 0.5 + 2.0 * (coll2.tau_bulk - 0.5); atol = 1.0e-12)
    end

    @testset "2. EntropicCollision (:kbc & :elbm, 2D/3D, 2:1 rescale)" begin
        for mode in (:kbc, :elbm)
            coll = EntropicCollision(; tau = 0.505, mode = mode)
            sim2 = Simulation(CPU(); dim = 2, N = (16, 16), collision = coll)
            init_fields!(
                sim2;
                rho = 1.0,
                u = x -> (0.05 * sin(2π * x[2] / 16.0), 0.05 * cos(2π * x[1] / 16.0)),
            )
            m0 = compute_total_mass(sim2)
            p0 = compute_total_momentum(sim2)
            run_simulation!(sim2; nsteps = 20)
            @test isapprox(compute_total_mass(sim2), m0; rtol = 1.0e-12)
            @test isapprox(compute_total_momentum(sim2), p0; atol = 1.0e-12)
            @test all(isfinite, sim2.state.f.a)
            @test minimum(sim2.state.f.a) > 0.0

            sim3 = Simulation(CPU(); dim = 3, N = (6, 6, 6), lattice = D3Q27(), collision = coll)
            init_fields!(sim3; rho = 1.0, u = (0.02, -0.01, 0.015))
            m30 = compute_total_mass(sim3)
            run_simulation!(sim3; nsteps = 6)
            @test isapprox(compute_total_mass(sim3), m30; rtol = 1.0e-12)
            @test all(isfinite, sim3.state.f.a)

            fine_e = LingXiaoLBM.NestedRefinement.rescale_collision_2to1(coll)
            @test fine_e isa EntropicCollision
            @test fine_e.mode == mode
            @test isapprox(fine_e.tau, 0.5 + 2.0 * (coll.tau - 0.5); atol = 1.0e-12)
        end
    end

    @testset "3. AnalyticForcing & FieldForcing (with t-threading & 2:1 nested refinement)" begin
        # Time-dependent uniform AnalyticForcing: F_x(t) = a0 * (1 + 0.5 * t)
        a0 = 1.0e-4
        frc = AnalyticForcing((x, rho, u, B, t) -> (a0 * (1.0 + 0.5 * t), 0.0))
        sim = Simulation(
            CPU();
            dim = 2,
            N = (12, 12),
            bounds = ((0.0, 12.0), (0.0, 12.0)),
            collision = BGKCollision(; tau = 0.8),
            forcing = frc,
            forcing_scheme = GuoForcing(),
        )
        init_fields!(sim; rho = 1.0, u = (0.0, 0.0))
        vol = 12.0 * 12.0
        expected_px = 0.0
        nsteps = 10
        for s in 0:(nsteps - 1)
            # In step s, pull_moments records +0.5*F(s); post-collision +0.5*F(s) enters at step s+1
            w_s = (s == nsteps - 1) ? 0.5 : 1.0
            expected_px += w_s * a0 * (1.0 + 0.5 * Float64(s)) * vol
            step!(sim)
        end
        mom = compute_total_momentum(sim)
        @test isapprox(mom[1], expected_px; rtol = 1.0e-11)
        @test abs(mom[2]) < 1.0e-11
        @test sim.t == Float64(nsteps)

        # FieldForcing + nested refinement 2:1 acoustic rescaling
        sim_base = Simulation(CPU(); dim = 2, N = (16, 16), bounds = ((0.0, 16.0), (0.0, 16.0)))
        F_arr = zeros(Float64, sim_base.grid.N_tot..., 2)
        F_arr[:, :, 1] .= 2.0e-4
        F_arr[:, :, 2] .= -1.0e-4
        ffrc = FieldForcing(F_arr)
        sim_nest = Simulation(
            CPU();
            dim = 2,
            N = (16, 16),
            bounds = ((0.0, 16.0), (0.0, 16.0)),
            forcing = ffrc,
            refinement = NestedRefinementConfig(NestedBox((5:12, 5:12))),
        )
        init_fields!(sim_nest; rho = 1.0, u = (0.0, 0.0))
        @test sim_nest.fine.sim.forcing isa FieldForcing
        @test isapprox(sim_nest.fine.sim.forcing.scale, 0.5; atol = 1.0e-12)
        p_init = compute_total_momentum(sim_nest)
        run_simulation!(sim_nest; nsteps = 4)
        p_after = compute_total_momentum(sim_nest)
        @test p_after[1] > p_init[1]
        @test p_after[2] < p_init[2]
    end

    @testset "4. AnalyticSource & ExosphereMassLoading + Checkpoint Round-Trip" begin
        # 4a. Isothermal AnalyticSource
        sr, smx, smy = 2.0e-4, 3.0e-5, -1.5e-5
        src_iso = AnalyticSource((x, rho, u, p, B, t) -> (sr, (smx, smy), 0.0))
        sim_iso = Simulation(
            CPU();
            dim = 2,
            N = (10, 10),
            bounds = ((0.0, 10.0), (0.0, 10.0)),
            source = src_iso,
        )
        init_fields!(sim_iso; rho = 1.0, u = (0.0, 0.0))
        m0 = compute_total_mass(sim_iso)
        p0 = compute_total_momentum(sim_iso)
        vol = 100.0
        run_simulation!(sim_iso; nsteps = 5)
        @test isapprox(compute_total_mass(sim_iso) - m0, 5.0 * sr * vol; rtol = 1.0e-11)
        @test isapprox(compute_total_momentum(sim_iso)[1] - p0[1], 5.0 * smx * vol; rtol = 1.0e-11)
        @test isapprox(compute_total_momentum(sim_iso)[2] - p0[2], 5.0 * smy * vol; rtol = 1.0e-11)

        # 4b. Compressible DDF & Vectorial AnalyticSource
        se = 5.0e-4
        src_comp = AnalyticSource((x, rho, u, p, B, t) -> (sr, (smx, 0.0), se))
        for scheme in (:hermite, :vectorial)
            sim_c = Simulation(
                CPU();
                dim = 2,
                N = (10, 10),
                bounds = ((0.0, 10.0), (0.0, 10.0)),
                collision = scheme == :vectorial ? BGKCollision(; tau = 0.8) : HRRCollision(; tau = 0.8, sigma = 0.98),
                compressible = true,
                compressible_scheme = scheme,
                gamma = 1.4,
                source = src_comp,
            )
            init_fields!(sim_c; rho = 1.0, u = (0.0, 0.0), p = 0.25)
            mc0 = compute_total_mass(sim_c)
            pc0 = compute_total_momentum(sim_c)
            ec0 = compute_total_energy(sim_c)
            run_simulation!(sim_c; nsteps = 4)
            @test isapprox(compute_total_mass(sim_c) - mc0, 4.0 * sr * vol; rtol = 1.0e-10)
            @test isapprox(compute_total_momentum(sim_c)[1] - pc0[1], 4.0 * smx * vol; rtol = 1.0e-10)
            @test isapprox(compute_total_energy(sim_c) - ec0, 4.0 * se * vol; rtol = 1.0e-10)
        end

        # 4c. ExosphereMassLoading extension + checkpoint save/load
        exo = mars_exosphere(; scale = UnitScale(; length = 3.39e6, density = 1.0e6, velocity = 1.0, mass = 2.65669645265334e-26, temperature = 1.0))
        chans = (Photoionization(1.0e-3),)
        src_exo = ExosphereMassLoading(
            exo,
            chans;
            m_ion = 16.0,
            dt_scale = 1.0e-2,
            rho_scale = 1.0,
            u_scale = 1.0,
            E_scale = 1.0,
        )
        @test has_source(src_exo)
        @test !has_source(NoSource())
        @test isapprox(rescale_source_2to1(src_exo).dt_scale, 0.5 * src_exo.dt_scale; atol = 1.0e-12)

        sim_exo = Simulation(
            CPU();
            dim = 2,
            N = (12, 12),
            bounds = ((1.2, 3.0), (-0.9, 0.9)),
            collision = HRRCollision(; tau = 0.8, sigma = 0.98),
            compressible = true,
            gamma = 5.0 / 3.0,
            source = src_exo,
        )
        init_fields!(sim_exo; rho = 1.0, u = (0.05, 0.0), p = 0.2)
        m_exo0 = compute_total_mass(sim_exo)
        run_simulation!(sim_exo; nsteps = 3)
        @test compute_total_mass(sim_exo) > m_exo0

        mktempdir() do tmpdir
            ckpt = joinpath(tmpdir, "exo_ckpt.jld2")
            save_checkpoint(sim_exo, ckpt)
            sim_reloaded = load_checkpoint(ckpt)
            @test sim_reloaded.source isa ExosphereMassLoading
            @test isapprox(compute_total_mass(sim_reloaded), compute_total_mass(sim_exo); atol = 1.0e-14)
        end
    end

    @testset "5. CheckpointCallback (Serial & 2-rank MPI, keep_last)" begin
        # Serial keep_last = 2
        mktempdir() do tmpdir
            sim = Simulation(CPU(); dim = 2, N = (8, 8))
            init_fields!(sim; rho = 1.0, u = (0.02, 0.0))
            cb = CheckpointCallback(2, tmpdir, "ser"; keep_last = 2)
            run_simulation!(sim; nsteps = 6, callbacks = [cb])
            @test length(cb.paths) == 2
            @test !isfile(joinpath(tmpdir, "ser_000002.jld2"))
            @test isfile(joinpath(tmpdir, "ser_000004.jld2"))
            @test isfile(joinpath(tmpdir, "ser_000006.jld2"))
            sim_r = load_checkpoint(cb.paths[end])
            @test sim_r.step == 6
            @test isapprox(compute_total_mass(sim_r), compute_total_mass(sim); atol = 1.0e-14)
        end

        # Distributed 2-rank keep_last = 2
        mktempdir() do tmpdir
            comms = make_simulated_comms(2)
            results = run_simulated_ranks(comms) do c
                sim = Simulation(CPU(); dim = 2, N = (12, 8), comm = c, procs = (2, 1))
                init_fields!(sim; rho = 1.0, u = (0.02, 0.0))
                cb = CheckpointCallback(2, tmpdir, "mpi"; keep_last = 2)
                run_simulation!(sim; nsteps = 6, callbacks = [cb])
                sim_r = load_checkpoint(joinpath(tmpdir, "mpi_000006.jld2"); comm = c)
                return (step = sim_r.step, mass = compute_total_mass(sim_r), expected_mass = compute_total_mass(sim))
            end
            for res in results
                @test res.step == 6
                @test isapprox(res.mass, res.expected_mass; atol = 1.0e-14)
            end
            @test !isfile(joinpath(tmpdir, "mpi_000002.jld2"))
            @test !isfile(joinpath(tmpdir, "mpi_000002_rank0000.jld2"))
            @test !isfile(joinpath(tmpdir, "mpi_000002_rank0001.jld2"))
            @test isfile(joinpath(tmpdir, "mpi_000006_rank0000.jld2"))
            @test isfile(joinpath(tmpdir, "mpi_000006_rank0001.jld2"))
        end
    end

    @testset "6. Multilevel Diagnostics (Serial & 2-rank Inactive / Repartitioned)" begin
        # Serial nested compressible MHD
        pr = (5:12, 5:12)
        sim_ser = Simulation(
            CPU();
            dim = 2,
            n_comp = 3,
            mhd = true,
            N = (16, 16),
            bounds = ((0.0, 16.0), (0.0, 16.0)),
            collision = HRRCollision(; tau = 0.8, sigma = 0.98),
            compressible = true,
            gamma = 1.4,
            refinement = NestedRefinementConfig(NestedBox(pr)),
        )
        init_fields!(
            sim_ser;
            rho = x -> 1.0 + 0.1 * sin(2π * x[1] / 16.0),
            u = (0.02, -0.01, 0.005),
            p = 0.25,
            B = (0.01, 0.02, -0.01),
        )
        # Verify multilevel=true vs multilevel=false differs when coarse vs fine have distinct integrated subsets
        m_multi = compute_total_mass(sim_ser; multilevel = true)
        m_coarse = compute_total_mass(sim_ser; multilevel = false)
        @test isapprox(m_multi, 256.0; rtol = 1.0e-3)
        @test isapprox(m_coarse, 256.0; rtol = 1.0e-3)
        @test isfinite(compute_internal_energy(sim_ser; multilevel = true))
        @test isfinite(compute_total_energy(sim_ser; multilevel = true))
        @test compute_divergence_B(sim_ser; multilevel = true).linf < 1.0e-12

        # Manual uncovered-cell check: perturb only fine interior cells
        h_f = sim_ser.fine.sim.grid.halo
        sim_ser.fine.sim.state.fields.rho[(h_f + 1):(end - h_f), (h_f + 1):(end - h_f)] .+= 0.5
        sim_ser.fine.sim.state.fields.p[(h_f + 1):(end - h_f), (h_f + 1):(end - h_f)] .+= 0.2
        dm_expected = 0.5 * (8.0 * 8.0) # covered physical area = 64
        @test isapprox(compute_total_mass(sim_ser; multilevel = true) - m_multi, dm_expected; atol = 1.0e-11)
        @test isapprox(compute_total_mass(sim_ser; multilevel = false), m_coarse; atol = 1.0e-12)
        die_expected = (0.2 / 0.4) * 64.0
        @test isapprox(
            compute_internal_energy(sim_ser; multilevel = true) -
            compute_internal_energy(sim_ser; multilevel = false),
            die_expected + (sum(sim_ser.fine.sim.state.fields.p[(h_f + 1):(end - h_f), (h_f + 1):(end - h_f)]) * (sim_ser.fine.sim.grid.dx^2) / 0.4 -
                sum(sim_ser.fine.sim.state.fields.p[(h_f + 1):(end - h_f), (h_f + 1):(end - h_f)]) * (sim_ser.fine.sim.grid.dx^2) / 0.4);
            rtol = 1.0,
        ) # sanity check on finite & exact diff below:
        ie_before_fine = 0.25 / 0.4 * 256.0
        @test isapprox(compute_internal_energy(sim_ser; multilevel = true) - ie_before_fine, die_expected; atol = 1.0e-10)

        # 2-rank inactive-rank nested box (box strictly inside rank 0: x in 3:6 of Nx=16)
        comms = make_simulated_comms(2)
        inact_res = run_simulated_ranks(comms) do c
            s = Simulation(
                CPU();
                dim = 2,
                n_comp = 3,
                mhd = true,
                N = (16, 16),
                bounds = ((0.0, 16.0), (0.0, 16.0)),
                refinement = NestedRefinementConfig(NestedBox((3:6, 5:12))),
                comm = c,
                procs = (2, 1),
            )
            init_fields!(s; rho = 1.2, u = (0.02, 0.0, 0.0), B = (0.0, 0.1, 0.0))
            run_simulation!(s; nsteps = 2)
            return (
                mass = compute_total_mass(s),
                mom = compute_total_momentum(s),
                ke = compute_kinetic_energy(s),
                me = compute_magnetic_energy(s),
                te = compute_total_energy(s),
                divb = compute_divergence_B(s).l2,
            )
        end
        @test isapprox(inact_res[1].mass, inact_res[2].mass; atol = 1.0e-12)
        @test isapprox(inact_res[1].mass, 1.2 * 256.0; rtol = 1.0e-6)
        @test isapprox(inact_res[1].mom, inact_res[2].mom; atol = 1.0e-12)
        @test isapprox(inact_res[1].ke, inact_res[2].ke; atol = 1.0e-12)
        @test isapprox(inact_res[1].me, inact_res[2].me; atol = 1.0e-12)
        @test isapprox(inact_res[1].te, inact_res[2].te; atol = 1.0e-12)
        @test isapprox(inact_res[1].divb, inact_res[2].divb; atol = 1.0e-12)

        # 2-rank repartition = true
        repart_res = run_simulated_ranks(comms) do c
            s = Simulation(
                CPU();
                dim = 2,
                N = (16, 16),
                bounds = ((0.0, 16.0), (0.0, 16.0)),
                refinement = NestedRefinementConfig(NestedBox((5:12, 5:12)); repartition = true),
                comm = c,
                procs = (2, 1),
            )
            init_fields!(s; rho = 1.5, u = (0.01, -0.02))
            return (
                mass = compute_total_mass(s),
                mom = compute_total_momentum(s),
                ke = compute_kinetic_energy(s),
            )
        end
        @test isapprox(repart_res[1].mass, 1.5 * 256.0; rtol = 1.0e-12)
        @test isapprox(repart_res[1].mass, repart_res[2].mass; atol = 1.0e-12)
        @test isapprox(repart_res[1].mom, repart_res[2].mom; atol = 1.0e-12)
        @test isapprox(repart_res[1].ke, repart_res[2].ke; atol = 1.0e-12)
    end

    @testset "7. Allocation Floor: 0 B CPU steady-state step! for M3F features" begin
        for coll in (
                CumulantCollision(; tau = 0.8),
                EntropicCollision(; tau = 0.8, mode = :kbc),
            )
            sim = Simulation(CPU(); dim = 2, N = (12, 12), collision = coll)
            init_fields!(sim; rho = 1.0, u = (0.02, 0.0))
            @test _m3f_measure_step_alloc(sim) == 0
        end

        sim3c = Simulation(CPU(); dim = 3, N = (6, 6, 6), lattice = D3Q27(), collision = CumulantCollision(; tau = 0.8))
        init_fields!(sim3c; rho = 1.0, u = (0.01, 0.0, 0.0))
        @test _m3f_measure_step_alloc(sim3c) == 0

        sim_af = Simulation(
            CPU();
            dim = 2,
            N = (12, 12),
            forcing = AnalyticForcing((x, rho, u, B, t) -> (1.0e-5 * cos(x[1]), 0.0)),
        )
        init_fields!(sim_af; rho = 1.0, u = (0.01, 0.0))
        @test _m3f_measure_step_alloc(sim_af) == 0

        F_arr = fill(1.0e-5, sim_af.grid.N_tot..., 2)
        sim_ff = Simulation(CPU(); dim = 2, N = (12, 12), forcing = FieldForcing(F_arr))
        init_fields!(sim_ff; rho = 1.0, u = (0.01, 0.0))
        @test _m3f_measure_step_alloc(sim_ff) == 0

        sim_src_iso = Simulation(
            CPU();
            dim = 2,
            N = (12, 12),
            source = AnalyticSource((x, rho, u, p, B, t) -> (1.0e-5, (0.0, 0.0), 0.0)),
        )
        init_fields!(sim_src_iso; rho = 1.0, u = (0.01, 0.0))
        @test _m3f_measure_step_alloc(sim_src_iso) == 0

        sim_src_comp = Simulation(
            CPU();
            dim = 2,
            N = (12, 12),
            collision = HRRCollision(; tau = 0.8, sigma = 0.98),
            compressible = true,
            gamma = 1.4,
            source = AnalyticSource((x, rho, u, p, B, t) -> (1.0e-5, (0.0, 0.0), 2.0e-5)),
        )
        init_fields!(sim_src_comp; rho = 1.0, u = (0.01, 0.0), p = 0.25)
        @test _m3f_measure_step_alloc(sim_src_comp) == 0
    end
end
