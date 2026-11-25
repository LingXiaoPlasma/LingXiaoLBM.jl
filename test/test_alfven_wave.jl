using Test
using KernelAbstractions
using StaticArrays
using LingXiaoLBM

@testset "1D3C Alfvén Wave, Field Splitting & MHD KA Parity" begin
    @testset "1D3C Circularly Polarized Alfvén Wave Speed, Damping & J" begin
        Nx = 64
        B0 = 0.05
        delta = 1.0e-4
        tau_val = 0.56
        lat = D1Q3()
        lat_m = D1Q3_mag()
        nu = lat.cs2 * (tau_val - 0.5)
        eta = lat_m.cs2 * (tau_val - 0.5)
        k_phys = 2 * pi
        k_lat = 2 * pi / Nx
        v_A = B0

        b_ic = x -> (0.0, delta * cos(k_phys * x[1]), delta * sin(k_phys * x[1]))
        u_ic = x -> (0.0, -delta * cos(k_phys * x[1]), -delta * sin(k_phys * x[1]))

        sim = Simulation(
            CPU();
            dim = 1,
            n_comp = 3,
            N = Nx,
            bounds = ((0.0, 1.0),),
            lattice = lat,
            magnetic_lattice = lat_m,
            collision = BGKCollision(; tau = tau_val),
            mhd = true,
            field_splitting = UniformBackgroundField((B0, 0.0, 0.0)),
            tau_g = tau_val,
            mu0 = 1.0,
        )
        init_fields!(sim; rho = 1.0, u = u_ic, B = b_ic)

        ir = interior_ranges(sim.grid)
        h = sim.grid.halo
        xs_lat = [(i - 0.5) for i in 1:Nx]
        mode1_proj = function (s)
            By = @view s.state.fields.B[ir[1], 2]
            Bz = @view s.state.fields.B[ir[1], 3]
            return sum((By[j] + im * Bz[j]) * exp(-im * k_lat * xs_lat[j]) for j in 1:Nx) / Nx
        end

        run_simulation!(sim; nsteps = 160)
        m1 = mode1_proj(sim)

        # Diagnose current density locally from pre-collision non-equilibrium g_loc
        g_src = active_src(sim.state.g, sim.parity)
        apply_magnetic_bcs!(g_src, sim.grid, sim.magnetic_lattice, sim.bcs, Val(3), sim.backend)
        J_diag_y = zeros(Nx)
        J_diag_z = zeros(Nx)
        J_ex_y = zeros(Nx)
        J_ex_z = zeros(Nx)
        for j in 1:Nx
            I = CartesianIndex(h + j)
            g_loc = LingXiaoLBM.KernelsMHDCPU._pull_mag(g_src, lat_m, I, Val(3))
            u_loc = SVector{3, Float64}(
                sim.state.fields.u[I[1], 1], sim.state.fields.u[I[1], 2], sim.state.fields.u[I[1], 3]
            )
            B_loc = SVector{3, Float64}(
                sim.state.fields.B[I[1], 1], sim.state.fields.B[I[1], 2], sim.state.fields.B[I[1], 3]
            )
            B0_loc = SVector{3, Float64}(B0, 0.0, 0.0)
            B_tot = B_loc + B0_loc
            g_eq_vecs = ntuple(k -> equilibrium_magnetic(lat_m, k, u_loc, B_loc, B_tot), Val(3))
            g_eq = SMatrix{3, 3, Float64, 9}(
                ntuple(9) do idx
                    k = mod1(idx, 3)
                    a = fld1(idx, 3)
                    g_eq_vecs[k][a]
                end,
            )
            J_loc = diagnose_current_density(lat_m, g_loc, g_eq, tau_val, 1.0)
            J_diag_y[j] = J_loc[2]
            J_diag_z[j] = J_loc[3]
            J_ex_y[j] = -k_lat * B_loc[2]
            J_ex_z[j] = -k_lat * B_loc[3]
        end
        rel_j = sqrt(sum(abs2, J_diag_y .- J_ex_y) + sum(abs2, J_diag_z .- J_ex_z)) /
            sqrt(sum(abs2, J_ex_y) + sum(abs2, J_ex_z))
        @test rel_j < 0.02

        # Finite-difference compute_current_density_field wraps periodic halos cleanly at ix = 1 & Nx
        J_fd = compute_current_density_field(sim)
        By_int = @view sim.state.fields.B[ir[1], 2]
        Bz_int = @view sim.state.fields.B[ir[1], 3]
        J_fd_ex_y = [-k_phys * By_int[j] for j in 1:Nx]
        J_fd_ex_z = [-k_phys * Bz_int[j] for j in 1:Nx]
        rel_j_fd = sqrt(sum(abs2, @view(J_fd[:, 2]) .- J_fd_ex_y) + sum(abs2, @view(J_fd[:, 3]) .- J_fd_ex_z)) /
            sqrt(sum(abs2, J_fd_ex_y) + sum(abs2, J_fd_ex_z))
        @test rel_j_fd < 0.01
        @test abs(J_fd[1, 3] - J_fd_ex_z[1]) / (k_phys * delta) < 0.01
        @test abs(J_fd[Nx, 3] - J_fd_ex_z[Nx]) / (k_phys * delta) < 0.01

        # Quarter period advance (320 steps -> π/2 phase shift, unambiguous unwrapping)
        run_simulation!(sim; nsteps = 320)
        m2 = mode1_proj(sim)
        dphi = mod2pi(angle(m1 / m2))
        v_A_fit = dphi / (k_lat * 320)
        @test abs(v_A_fit - v_A) / v_A < 0.01

        # Continue to t = 1280 for viscous-resistive damping fit
        run_simulation!(sim; nsteps = 800)
        m3 = mode1_proj(sim)
        gamma_exact = 0.5 * (nu + eta) * k_lat^2
        gamma_fit = -log(abs(m3) / abs(m1)) / (1280 - 160)
        @test abs(gamma_fit - gamma_exact) / gamma_exact < 0.01

        # Unsplit vs UniformBackgroundField split parity to machine precision
        sim_unsplit = Simulation(
            CPU();
            dim = 1,
            n_comp = 3,
            N = Nx,
            bounds = ((0.0, 1.0),),
            lattice = lat,
            magnetic_lattice = lat_m,
            collision = BGKCollision(; tau = tau_val),
            mhd = true,
            field_splitting = NoBackgroundField(),
            tau_g = tau_val,
            mu0 = 1.0,
        )
        init_fields!(
            sim_unsplit;
            rho = 1.0,
            u = u_ic,
            B = x -> (B0, delta * cos(k_phys * x[1]), delta * sin(k_phys * x[1])),
        )
        sim_split = Simulation(
            CPU();
            dim = 1,
            n_comp = 3,
            N = Nx,
            bounds = ((0.0, 1.0),),
            lattice = lat,
            magnetic_lattice = lat_m,
            collision = BGKCollision(; tau = tau_val),
            mhd = true,
            field_splitting = UniformBackgroundField((B0, 0.0, 0.0)),
            tau_g = tau_val,
            mu0 = 1.0,
        )
        init_fields!(sim_split; rho = 1.0, u = u_ic, B = b_ic)
        run_simulation!(sim_unsplit; nsteps = 100)
        run_simulation!(sim_split; nsteps = 100)
        B_tot_unsplit = @view total_magnetic_field(sim_unsplit)[ir[1], :]
        B_tot_split = @view total_magnetic_field(sim_split)[ir[1], :]
        @test maximum(abs, B_tot_unsplit .- B_tot_split) <= 1.0e-13
        @test maximum(abs, @view(sim_unsplit.state.fields.u[ir[1], :]) .- @view(sim_split.state.fields.u[ir[1], :])) <= 1.0e-13
    end

    @testset "Unified D×C MHD Polyester vs KA Parity (1D2C, 1D3C, 2D2C, 2D3C, 3D3C)" begin
        for (dim, nc, N) in ((1, 2, 10), (1, 3, 10), (2, 2, (8, 8)), (2, 3, (8, 8)), (3, 3, (5, 5, 5)))
            bg = UniformBackgroundField(
                ntuple(a -> a == 1 ? 0.03 : (a == 2 ? 0.01 : -0.01), nc),
            )
            u_ic = x -> SVector{nc, Float64}(
                ntuple(a -> 0.01 * sin(2 * pi * x[1]) * (a == 1 ? 1.0 : 0.5), nc),
            )
            b_ic = x -> SVector{nc, Float64}(
                ntuple(a -> 0.005 * cos(2 * pi * x[1]) * (a == nc ? 1.0 : 0.3), nc),
            )
            bounds = ntuple(_ -> (0.0, 1.0), dim)
            for coll in (
                    BGKCollision(; tau = 0.8),
                    TRTCollision(; tau = 0.8, magic = 3 / 16),
                    MRTCollision(; tau = 0.8, tau_bulk = 0.9),
                    HRRCollision(; tau = 0.8, sigma = 0.98),
                )
                sim_cpu = Simulation(
                    CPU();
                    dim = dim,
                    n_comp = nc,
                    N = N,
                    bounds = bounds,
                    collision = coll,
                    mhd = true,
                    field_splitting = bg,
                    tau_g = 0.75,
                )
                sim_ka = Simulation(
                    CPU();
                    dim = dim,
                    n_comp = nc,
                    N = N,
                    bounds = bounds,
                    collision = coll,
                    mhd = true,
                    field_splitting = bg,
                    tau_g = 0.75,
                    use_ka_on_cpu = true,
                )
                init_fields!(sim_cpu; rho = 1.0, u = u_ic, B = b_ic)
                init_fields!(sim_ka; rho = 1.0, u = u_ic, B = b_ic)
                run_simulation!(sim_cpu; nsteps = 8)
                run_simulation!(sim_ka; nsteps = 8)

                ir = interior_ranges(sim_cpu.grid)
                @test maximum(abs, @view(sim_cpu.state.fields.rho[ir...]) .- @view(sim_ka.state.fields.rho[ir...])) <= 1.0e-13
                @test maximum(abs, @view(sim_cpu.state.fields.u[ir..., :]) .- @view(sim_ka.state.fields.u[ir..., :])) <= 1.0e-13
                @test maximum(abs, @view(sim_cpu.state.fields.B[ir..., :]) .- @view(sim_ka.state.fields.B[ir..., :])) <= 1.0e-13
            end
        end
    end
end
