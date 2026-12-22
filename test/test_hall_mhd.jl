using Test
using KernelAbstractions: CPU
using LingXiaoLBM
using StaticArrays

@testset "Stage 3a: Local Hall MHD Drift (Whistler Dispersion & Hall Reconnection)" begin
    @testset "Option Validation" begin
        @test_throws ArgumentError Simulation(; dim = 1, n_comp = 3, N = 16, mhd = true, hall_di = -0.1)
        @test_throws ArgumentError Simulation(; dim = 1, n_comp = 3, N = 16, mhd = false, hall_di = 1.0)
        @test_throws ArgumentError Simulation(; dim = 1, n_comp = 1, N = 16, mhd = true, hall_di = 1.0)
        @test_throws ArgumentError Simulation(; dim = 1, n_comp = 2, N = 16, mhd = true, hall_di = 1.0)
        @test_throws ArgumentError Simulation(; dim = 2, n_comp = 2, N = (12, 12), mhd = true, hall_di = 1.0)
    end

    @testset "1D3C Parallel Whistler & Ion-Cyclotron Dispersion (:iso, :hermite, :vectorial)" begin
        function measure_branch(mode::Symbol, d_i::Float64, s::Float64; Nx = 64, B0 = 0.04, amp = 1.0e-4)
            k = 2.0 * pi / Nx
            vA = B0
            vH = d_i * B0
            omega_exact = -0.5 * s * vH * k^2 + sqrt(vA^2 * k^2 + (0.5 * vH * k^2)^2)
            u_fac = -(k * B0) / omega_exact

            sim = if mode === :iso
                Simulation(
                    CPU();
                    dim = 1, n_comp = 3, N = Nx, bounds = ((0.0, Float64(Nx)),),
                    collision = BGKCollision(; tau = 0.55), mhd = true, tau_g = 0.55,
                    hall_di = d_i, field_splitting = UniformBackgroundField((B0, 0.0, 0.0)),
                )
            elseif mode === :hermite
                Simulation(
                    CPU();
                    dim = 1, n_comp = 3, N = Nx, bounds = ((0.0, Float64(Nx)),),
                    collision = HRRCollision(; tau = 0.55), mhd = true, tau_g = 0.55,
                    hall_di = d_i, compressible = true, compressible_scheme = :hermite, gamma = 5 / 3,
                    shock_sensor = false, field_splitting = UniformBackgroundField((B0, 0.0, 0.0)),
                )
            else
                Simulation(
                    CPU();
                    dim = 1, n_comp = 3, N = Nx, bounds = ((0.0, Float64(Nx)),),
                    mhd = true, tau_g = 0.52, mu_visc = 0.0, tau_v = 0.52,
                    hall_di = d_i, compressible = true, compressible_scheme = :vectorial, gamma = 5 / 3,
                    shock_sensor = false, field_splitting = UniformBackgroundField((B0, 0.0, 0.0)),
                )
            end

            init_fields!(
                sim;
                rho = 1.0,
                u = x -> (0.0, u_fac * amp * cos(k * x[1]), s * u_fac * amp * sin(k * x[1])),
                p = 0.25,
                B = x -> (0.0, amp * cos(k * x[1]), s * amp * sin(k * x[1])),
            )

            h = sim.grid.halo
            xs = [LingXiaoLBM.Grids.cell_coord(sim.grid, 1, ix) for ix in 1:Nx]
            mode_phase() = begin
                re = 0.0
                im_ = 0.0
                for ix in 1:Nx
                    by = sim.state.fields.B[h + ix, 2]
                    bz = sim.state.fields.B[h + ix, 3]
                    c = cos(k * xs[ix])
                    sn = sin(k * xs[ix])
                    re += by * c + s * bz * sn
                    im_ += s * bz * c - by * sn
                end
                atan(-im_, re)
            end

            phi0 = mode_phase()
            nsteps = round(Int, 0.25 * (2.0 * pi / omega_exact))
            run_simulation!(sim; nsteps = nsteps)
            phi1 = mode_phase()
            dphi = mod(phi1 - phi0 + pi, 2pi) - pi
            omega_num = dphi / nsteps
            return omega_num, omega_exact, sim.work.floor_hits[1]
        end

        for mode in (:iso, :hermite, :vectorial)
            w_alf, w_alf_ex, hits_a = measure_branch(mode, 0.0, -1.0)
            w_wh5, w_wh5_ex, hits_w5 = measure_branch(mode, 5.0, -1.0)
            w_wh, w_wh_ex, hits_w = measure_branch(mode, 10.0, -1.0)
            w_ic, w_ic_ex, hits_ic = measure_branch(mode, 10.0, +1.0)

            @test hits_a == 0
            @test hits_w5 == 0
            @test hits_w == 0
            @test hits_ic == 0
            @test abs(w_alf - w_alf_ex) / w_alf_ex < 0.005
            @test abs(w_wh5 - w_wh5_ex) / w_wh5_ex < 0.005
            @test abs(w_wh - w_wh_ex) / w_wh_ex < 0.005
            @test abs(w_ic - w_ic_ex) / w_ic_ex < 0.005
            # Strict Hall frequency splitting: omega_IC < omega_Alfven < omega_Whistler(di=5) < omega_Whistler(di=10)
            @test w_ic < w_alf < w_wh5 < w_wh
        end
    end

    @testset "Compressible Hall Energy Conservation & SplitB0 Parity (:vectorial & :hermite)" begin
        # Spatially modulated Gaussian whistler wavepacket (nonzero div(S_Hall))
        Nx = 64
        k0 = 4.0 * 2.0 * pi / Nx
        B0 = 0.12
        d_i = 2.0
        amp = 0.02
        for scheme in (:vectorial, :hermite)
            run_pkt(use_split::Bool) = begin
                sim = Simulation(
                    CPU();
                    dim = 1, n_comp = 3, N = Nx, bounds = ((0.0, Float64(Nx)),),
                    collision = HRRCollision(; tau = 0.56),
                    mhd = true, tau_g = 0.54, mu_visc = 0.0, tau_v = 0.54,
                    hall_di = d_i, compressible = true, compressible_scheme = scheme,
                    gamma = 5 / 3, shock_sensor = false,
                    field_splitting = use_split ? UniformBackgroundField((B0, 0.0, 0.0)) : NoBackgroundField(),
                )
                init_fields!(
                    sim;
                    rho = 1.0,
                    u = (0.0, 0.0, 0.0),
                    p = 0.2,
                    B = x -> begin
                        env = amp * exp(-((x[1] - 0.5 * Nx) / 6.0)^2)
                        bx = use_split ? 0.0 : B0
                        return (bx, env * cos(k0 * x[1]), -env * sin(k0 * x[1]))
                    end,
                )
                E0 = compute_total_energy(sim)
                run_simulation!(sim; nsteps = 40)
                E1 = compute_total_energy(sim)
                return sim, E0, E1
            end

            s_sp, E0_sp, E1_sp = run_pkt(true)
            s_ns, E0_ns, E1_ns = run_pkt(false)
            @test s_sp.work.floor_hits[1] == 0
            @test s_ns.work.floor_hits[1] == 0
            @test abs(E1_sp - E0_sp) / abs(E0_sp) < 1.0e-12
            @test abs(E1_ns - E0_ns) / abs(E0_ns) < 1.0e-12
            ir = interior_ranges(s_sp.grid)
            @test maximum(abs, s_sp.state.fields.p[ir...] .- s_ns.state.fields.p[ir...]) < 1.0e-13
            @test maximum(abs, s_sp.state.fields.B[ir..., 2] .- s_ns.state.fields.B[ir..., 2]) < 1.0e-13
            @test maximum(abs, s_sp.state.fields.B[ir..., 3] .- s_ns.state.fields.B[ir..., 3]) < 1.0e-13
        end
    end

    @testset "2D y-Axis Whistler & Boris + Hall Compatibility" begin
        Ny = 48
        k = 2.0 * pi / Ny
        B0 = 0.04
        d_i = 4.0
        amp = 1.0e-4
        vH = d_i * B0
        omega_exact = 0.5 * vH * k^2 + sqrt(B0^2 * k^2 + (0.5 * vH * k^2)^2)
        u_fac = -(k * B0) / omega_exact

        sim_y = Simulation(
            CPU();
            dim = 2, n_comp = 3, N = (4, Ny), bounds = ((0.0, 4.0), (0.0, Float64(Ny))),
            mhd = true, tau_g = 0.54, mu_visc = 0.0, tau_v = 0.54,
            hall_di = d_i, boris_cA = 0.4, compressible = true, compressible_scheme = :vectorial,
            gamma = 5 / 3, shock_sensor = false,
            field_splitting = UniformBackgroundField((0.0, B0, 0.0)),
        )
        # Wave along y with B_0 || y: right-hand circular polarization in (z, x) plane
        init_fields!(
            sim_y;
            rho = 1.0,
            u = x -> (-u_fac * amp * sin(k * x[2]), 0.0, u_fac * amp * cos(k * x[2])),
            p = 0.08,
            B = x -> (-amp * sin(k * x[2]), 0.0, amp * cos(k * x[2])),
        )
        h = sim_y.grid.halo
        ys = [LingXiaoLBM.Grids.cell_coord(sim_y.grid, 2, iy) for iy in 1:Ny]
        phase_y() = begin
            re = 0.0
            im_ = 0.0
            for iy in 1:Ny
                bz = sim_y.state.fields.B[h + 2, h + iy, 3]
                bx = sim_y.state.fields.B[h + 2, h + iy, 1]
                c = cos(k * ys[iy])
                sn = sin(k * ys[iy])
                re += bz * c - bx * sn
                im_ += -bx * c - bz * sn
            end
            atan(-im_, re)
        end
        p0 = phase_y()
        ns = round(Int, 0.25 * (2.0 * pi / omega_exact))
        run_simulation!(sim_y; nsteps = ns)
        p1 = phase_y()
        omega_num = (mod(p1 - p0 + pi, 2pi) - pi) / ns
        @test sim_y.work.floor_hits[1] == 0
        @test abs(omega_num - omega_exact) / omega_exact < 0.01
    end

    @testset "Isothermal Hall apply_magnetic_field_bcs! (Non-Periodic & Wall-Open Corners)" begin
        grid = UniformGrid((4, 4); bounds = ((0.0, 4.0), (0.0, 4.0)))
        h = grid.halo
        for use_ka in (false, true)
            # 1. ConductingWall(Bn_wall=0.25) on x_lo, FreeSlip on x_hi, SupersonicInflow on y_lo, Outflow on y_hi
            bcs = DomainBoundaries(
                2;
                faces = (
                    ConductingWallBoundary((0.0, 0.0, 0.0); Bn_wall = 0.25),
                    FreeSlipBoundary(),
                    SupersonicInflowBoundary(1.0, (0.0, 0.0, 0.0), 0.1; B_in = (0.05, 0.1, 0.2), dim = 2, n_comp = 3),
                    ExtrapolationOutflowBoundary(),
                ),
            )
            bcs_m = materialize_bcs(bcs, grid, Val(3), CPU())
            B_arr = zeros(Float64, grid.N_tot..., 3)
            for iy in (h + 1):(h + 4), ix in (h + 1):(h + 4)
                B_arr[ix, iy, 1] = 0.18
                B_arr[ix, iy, 2] = 0.22
                B_arr[ix, iy, 3] = 0.33
            end
            LingXiaoLBM.Boundaries.apply_magnetic_field_bcs!(B_arr, grid, bcs_m, Val(3), CPU(); use_ka = use_ka)
            # ConductingWall(Bn=0.25) at x_lo: Bn_g = 2*0.25 - 0.18 = 0.32, Bt copied
            @test B_arr[h, h + 2, 1] ≈ 0.32
            @test B_arr[h, h + 2, 2] ≈ 0.22
            @test B_arr[h, h + 2, 3] ≈ 0.33
            # FreeSlip at x_hi: Bn_g = -0.18, Bt copied
            @test B_arr[h + 5, h + 2, 1] ≈ -0.18
            @test B_arr[h + 5, h + 2, 2] ≈ 0.22
            @test B_arr[h + 5, h + 2, 3] ≈ 0.33
            # Static SupersonicInflow at y_lo: B_g == B_in
            @test B_arr[h + 2, h, 1] ≈ 0.05
            @test B_arr[h + 2, h, 2] ≈ 0.1
            @test B_arr[h + 2, h, 3] ≈ 0.2

            # 2. Wall-before-open corner: Outflow on x_lo + ConductingWall(Bn=0) on y_lo
            bcs_c = DomainBoundaries(
                2;
                faces = (
                    ExtrapolationOutflowBoundary(),
                    ExtrapolationOutflowBoundary(),
                    ConductingWallBoundary((0.0, 0.0, 0.0); Bn_wall = 0.0),
                    ConductingWallBoundary((0.0, 0.0, 0.0); Bn_wall = 0.0),
                ),
            )
            bcs_cm = materialize_bcs(bcs_c, grid, Val(3), CPU())
            B_c = zeros(Float64, grid.N_tot..., 3)
            for iy in (h + 1):(h + 4), ix in (h + 1):(h + 4)
                B_c[ix, iy, 1] = 0.11
                B_c[ix, iy, 2] = 0.15
                B_c[ix, iy, 3] = 0.3
            end
            LingXiaoLBM.Boundaries.apply_magnetic_field_bcs!(B_c, grid, bcs_cm, Val(3), CPU(); use_ka = use_ka)
            # Corner [h, h] must mirror [h, h+1] (By negated, Bx & Bz copied)
            @test B_c[h, h, 1] ≈ 0.11
            @test B_c[h, h, 2] ≈ -0.15
            @test B_c[h, h, 3] ≈ 0.3
        end
    end

    @testset "2D3C Hall-GEM Harris Sheet Quadrupolar B_z Signature" begin
        function run_harris_hall(d_i::Float64)
            Nx, Ny = 64, 32
            Lx, Ly = Float64(Nx), Float64(Ny)
            B0 = 0.08
            delta = 2.5
            p0 = 0.12
            psi_pert = 0.015 * B0 * Ly / (2.0 * pi)
            sim = Simulation(
                CPU();
                dim = 2, n_comp = 3, N = (Nx, Ny), bounds = ((0.0, Lx), (0.0, Ly)),
                bcs = DomainBoundaries(
                    2;
                    faces = (
                        PeriodicBoundary(),
                        PeriodicBoundary(),
                        ConductingWallBoundary((0.0, 0.0, 0.0); Bn_wall = 0.0),
                        ConductingWallBoundary((0.0, 0.0, 0.0); Bn_wall = 0.0),
                    ),
                ),
                mhd = true, tau_g = 0.55, mu_visc = 0.002, tau_v = 0.55,
                hall_di = d_i, compressible = true, compressible_scheme = :vectorial,
                gamma = 5 / 3, glm = true, shock_sensor = false,
            )
            init_fields!(
                sim;
                rho = x -> begin
                    y = x[2] - 0.5 * Ly
                    1.0 + 0.5 * (B0^2 / p0) * sech(y / delta)^2
                end,
                u = (0.0, 0.0, 0.0),
                p = x -> begin
                    y = x[2] - 0.5 * Ly
                    p0 + 0.5 * B0^2 * sech(y / delta)^2
                end,
                B = x -> begin
                    xc = x[1] - 0.5 * Lx
                    yc = x[2] - 0.5 * Ly
                    bx = B0 * tanh(yc / delta) - psi_pert * (pi / Ly) * cos(2.0 * pi * xc / Lx) * sin(pi * yc / Ly)
                    by = psi_pert * (2.0 * pi / Lx) * sin(2.0 * pi * xc / Lx) * cos(pi * yc / Ly)
                    return (bx, by, 0.0)
                end,
            )
            run_simulation!(sim; nsteps = 120)
            return sim
        end

        sim_res = run_harris_hall(0.0)
        sim_hall = run_harris_hall(3.0)
        @test sim_res.work.floor_hits[1] == 0
        @test sim_hall.work.floor_hits[1] == 0

        ir = interior_ranges(sim_res.grid)
        Bz_res = sim_res.state.fields.B[ir..., 3]
        Bz_hall = sim_hall.state.fields.B[ir..., 3]

        # Without Hall term, B_z remains identically zero
        @test maximum(abs, Bz_res) < 1.0e-13
        # With Hall term, spontaneous quadrupolar B_z develops around X-point (Nx/2, Ny/2)
        @test maximum(abs, Bz_hall) > 3.0e-4

        # Average B_z in the 4 quadrants surrounding the X-point (center of box)
        nx, ny = size(Bz_hall)
        cx, cy = nx ÷ 2, ny ÷ 2
        q_pp = sum(Bz_hall[(cx + 2):(cx + 10), (cy + 2):(cy + 6)])
        q_mp = sum(Bz_hall[(cx - 9):(cx - 1), (cy + 2):(cy + 6)])
        q_pm = sum(Bz_hall[(cx + 2):(cx + 10), (cy - 5):(cy - 1)])
        q_mm = sum(Bz_hall[(cx - 9):(cx - 1), (cy - 5):(cy - 1)])

        @test q_pp * q_mp < 0.0
        @test q_pp * q_pm < 0.0
        @test q_pp * q_mm > 0.0
        @test abs(q_pp + q_mp) / max(abs(q_pp), abs(q_mp)) < 0.05
        @test abs(q_pp + q_pm) / max(abs(q_pp), abs(q_pm)) < 0.05
    end

    @testset "3D3C Hall MHD CPU vs KA & SimulatedMPIComm Parity (:iso & :vectorial)" begin
        function build_3d_hall(mode::Symbol, use_ka::Bool, comm, procs)
            N3 = (12, 12, 12)
            sim = if mode === :iso
                Simulation(
                    CPU();
                    dim = 3, n_comp = 3, N = N3, bounds = ((0.0, 12.0), (0.0, 12.0), (0.0, 12.0)),
                    collision = BGKCollision(; tau = 0.65), mhd = true, tau_g = 0.65,
                    hall_di = 1.5, field_splitting = UniformBackgroundField((0.05, 0.02, -0.03)),
                    comm = comm, procs = procs, use_ka_on_cpu = use_ka,
                )
            else
                Simulation(
                    CPU();
                    dim = 3, n_comp = 3, N = N3, bounds = ((0.0, 12.0), (0.0, 12.0), (0.0, 12.0)),
                    mhd = true, tau_g = 0.6, mu_visc = 0.002, tau_v = 0.6,
                    hall_di = 1.5, compressible = true, compressible_scheme = :vectorial,
                    gamma = 5 / 3, glm = true, shock_sensor = false,
                    field_splitting = UniformBackgroundField((0.05, 0.02, -0.03)),
                    comm = comm, procs = procs, use_ka_on_cpu = use_ka,
                )
            end
            k = 2.0 * pi / 12.0
            init_fields!(
                sim;
                rho = x -> 1.0 + 0.03 * sin(k * x[1]) * cos(k * x[2]),
                u = x -> (0.02 * sin(k * x[2]), 0.02 * cos(k * x[3]), 0.015 * sin(k * x[1])),
                p = 0.25,
                B = x -> (0.02 * sin(k * x[2]), 0.02 * cos(k * x[3]), 0.02 * sin(k * x[1] + k * x[2])),
            )
            run_simulation!(sim; nsteps = 6)
            return sim
        end

        for mode in (:iso, :vectorial)
            s_cpu = build_3d_hall(mode, false, nothing, nothing)
            s_ka = build_3d_hall(mode, true, nothing, nothing)
            ir = interior_ranges(s_cpu.grid)
            @test s_cpu.work.floor_hits[1] == 0
            @test s_ka.work.floor_hits[1] == 0
            @test maximum(abs, s_cpu.state.fields.rho[ir...] .- s_ka.state.fields.rho[ir...]) <= 1.0e-13
            @test maximum(abs, s_cpu.state.fields.u[ir..., :] .- s_ka.state.fields.u[ir..., :]) <= 1.0e-13
            @test maximum(abs, s_cpu.state.fields.B[ir..., :] .- s_ka.state.fields.B[ir..., :]) <= 1.0e-13

            for procs in ((2, 1, 1), (2, 2, 1))
                nr = prod(procs)
                sims = run_simulated_ranks(c -> build_3d_hall(mode, false, c, procs), make_simulated_comms(nr))
                max_err = 0.0
                for s_r in sims
                    p = s_r.dist.partition
                    gr = p.global_ranges
                    lr = interior_ranges(s_r.grid)
                    h_ref = s_cpu.grid.halo
                    gr_ref = ntuple(d -> (first(gr[d]) + h_ref):(last(gr[d]) + h_ref), 3)
                    max_err = max(
                        max_err,
                        maximum(abs, s_r.state.fields.rho[lr...] .- s_cpu.state.fields.rho[gr_ref...]),
                        maximum(abs, s_r.state.fields.u[lr..., :] .- s_cpu.state.fields.u[gr_ref..., :]),
                        maximum(abs, s_r.state.fields.B[lr..., :] .- s_cpu.state.fields.B[gr_ref..., :]),
                    )
                end
                @test max_err <= 1.0e-13
            end
        end
    end

    @testset "Vectorial Magnetic Biharmonic Hyper-Damping (c_hyper_B)" begin
        @test_throws ArgumentError Simulation(; dim = 2, n_comp = 3, N = (8, 8), mhd = true, compressible = true, compressible_scheme = :vectorial, c_hyper_B = -0.01)
        @test_throws ArgumentError Simulation(; dim = 2, n_comp = 3, N = (8, 8), mhd = false, compressible = true, compressible_scheme = :vectorial, c_hyper_B = 0.01)
        @test_throws ArgumentError Simulation(; dim = 2, n_comp = 3, N = (8, 8), mhd = true, compressible = true, compressible_scheme = :hermite, c_hyper_B = 0.01)

        # 2D force-free Hall sheet: exact conservation of integral(B) and total energy, low-tau stability
        Nx, Ny = 64, 32
        Lx, Ly = 20.0, 10.0
        dx = Lx / Nx
        u_scale = 0.02
        p_scale = u_scale^2
        B_scale = u_scale
        w_y = ConductingWallBoundary((0.0, 0.0, 0.0); Bn_wall = 0.0)
        bcs = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w_y, w_y))
        sim = Simulation(
            CPU();
            dim = 2, n_comp = 3, N = (Nx, Ny),
            bounds = ((-0.5 * Lx, 0.5 * Lx), (-0.5 * Ly, 0.5 * Ly)),
            bcs = bcs, mhd = true, tau_g = 0.501, tau_v = 0.5005, mu_visc = 0.0,
            hall_di = 1.0 / dx, compressible = true, compressible_scheme = :vectorial,
            gamma = 5 / 3, glm = true, shock_sensor = false, c_hyper_B = 0.015,
        )
        kx = 2.0 * pi / Lx
        ky = pi / Ly
        init_fields!(
            sim;
            rho = 1.0,
            u = (0.0, 0.0, 0.0),
            p = 0.3 * p_scale,
            B = x -> begin
                bx = tanh(x[2]) - 0.05 * (Ly / Lx) * cos(kx * x[1]) * sin(ky * x[2])
                by = 0.05 * sin(kx * x[1]) * cos(ky * x[2])
                bz = sqrt(1.0 / cosh(x[2])^2 + 0.3^2)
                return (bx * B_scale, by * B_scale, bz * B_scale)
            end,
        )
        ir = interior_ranges(sim.grid)
        B0_sum = [sum(sim.state.fields.B[ir..., a]) for a in 1:3]
        E0 = compute_total_energy(sim)
        run_simulation!(sim; nsteps = 200)
        B1_sum = [sum(sim.state.fields.B[ir..., a]) for a in 1:3]
        E1 = compute_total_energy(sim)
        @test sim.work.floor_hits[1] == 0
        @test all(isfinite, sim.state.fields.B[ir..., :])
        @test all(isfinite, sim.state.fields.rho[ir...])
        @test abs(E1 - E0) / abs(E0) < 1.0e-12
        for a in 1:3
            @test abs(B1_sum[a] - B0_sum[a]) / max(sum(abs, sim.state.fields.B[ir..., a]), 1.0e-12) < 1.0e-12
        end

        # CPU vs KA & SimulatedMPIComm parity (2D with periodic x, conducting walls y)
        function build_2d_hyper_hall(use_ka::Bool, comm, procs)
            s = Simulation(
                CPU();
                dim = 2, n_comp = 3, N = (16, 12),
                bounds = ((0.0, 16.0), (-6.0, 6.0)),
                bcs = bcs, mhd = true, tau_g = 0.502, tau_v = 0.502, mu_visc = 0.0,
                hall_di = 1.5, compressible = true, compressible_scheme = :vectorial,
                gamma = 5 / 3, glm = true, shock_sensor = false, c_hyper_B = 0.012,
                comm = comm, procs = procs, use_ka_on_cpu = use_ka,
            )
            k = 2.0 * pi / 16.0
            init_fields!(
                s;
                rho = x -> 1.0 + 0.02 * sin(k * x[1]),
                u = x -> (0.01 * sin(k * x[1]), 0.0, 0.005 * cos(k * x[1])),
                p = 0.2,
                B = x -> (0.04 * tanh(x[2] / 2.0), 0.01 * sin(k * x[1]) * cos(pi * x[2] / 12.0), 0.04 / cosh(x[2] / 2.0)),
            )
            run_simulation!(s; nsteps = 8)
            return s
        end

        s_cpu = build_2d_hyper_hall(false, nothing, nothing)
        s_ka = build_2d_hyper_hall(true, nothing, nothing)
        ir2 = interior_ranges(s_cpu.grid)
        @test s_cpu.work.floor_hits[1] == 0
        @test s_ka.work.floor_hits[1] == 0
        @test maximum(abs, s_cpu.state.fields.rho[ir2...] .- s_ka.state.fields.rho[ir2...]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.u[ir2..., :] .- s_ka.state.fields.u[ir2..., :]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.B[ir2..., :] .- s_ka.state.fields.B[ir2..., :]) <= 1.0e-13

        for procs in ((2, 1), (2, 2))
            nr = prod(procs)
            sims = run_simulated_ranks(c -> build_2d_hyper_hall(false, c, procs), make_simulated_comms(nr))
            max_err = 0.0
            for s_r in sims
                p = s_r.dist.partition
                gr = p.global_ranges
                lr = interior_ranges(s_r.grid)
                h_ref = s_cpu.grid.halo
                gr_ref = ntuple(d -> (first(gr[d]) + h_ref):(last(gr[d]) + h_ref), 2)
                max_err = max(
                    max_err,
                    maximum(abs, s_r.state.fields.rho[lr...] .- s_cpu.state.fields.rho[gr_ref...]),
                    maximum(abs, s_r.state.fields.u[lr..., :] .- s_cpu.state.fields.u[gr_ref..., :]),
                    maximum(abs, s_r.state.fields.B[lr..., :] .- s_cpu.state.fields.B[gr_ref..., :]),
                )
            end
            @test max_err <= 1.0e-13
        end
    end
end
