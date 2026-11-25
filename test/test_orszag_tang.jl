using Test
using KernelAbstractions: CPU
using LingXiaoLBM

function _ot_max_jz(B::AbstractArray{FT}, ir, inv_2dx::FT) where {FT}
    max_jz = zero(FT)
    @inbounds for iy in ir[2], ix in ir[1]
        dby_dx = inv_2dx * (B[ix + 1, iy, 2] - B[ix - 1, iy, 2])
        dbx_dy = inv_2dx * (B[ix, iy + 1, 1] - B[ix, iy - 1, 1])
        jz = abs(dby_dx - dbx_dy)
        if jz > max_jz
            max_jz = jz
        end
    end
    return max_jz
end

@testset "M10: Local Lattice-Dedner GLM & 2D2C / 3D3C Compressible Orszag-Tang Vortex" begin
    @testset "2D & 3D Solenoid + Monopole Wave Damping (GLM vs No-GLM)" begin
        for (dim, nc, N, nsteps) in ((2, 2, (64, 64), 180), (3, 3, (24, 24, 24), 100))
            bounds = ntuple(_ -> (0.0, 1.0), dim)
            B_init = if dim == 2
                x -> (-0.05 * sin(2 * pi * x[2]) + 0.02 * sin(2 * pi * x[1]), 0.05 * sin(2 * pi * x[1]) + 0.02 * sin(2 * pi * x[2]))
            else
                x -> (
                    -0.05 * sin(2 * pi * x[2]) + 0.02 * sin(2 * pi * x[1]),
                    0.05 * sin(2 * pi * x[1]) + 0.02 * sin(2 * pi * x[2]),
                    0.02 * sin(2 * pi * x[3]),
                )
            end
            sims = ntuple(2) do idx
                use_glm = idx == 2
                s = Simulation(
                    CPU();
                    dim = dim,
                    n_comp = nc,
                    N = N,
                    bounds = bounds,
                    collision = HRRCollision(; tau = 0.52, sigma = 0.98),
                    mhd = true,
                    tau_g = 0.52,
                    compressible = true,
                    gamma = 5 / 3,
                    glm = use_glm,
                    glm_alpha = 0.05,
                )
                init_fields!(s; rho = 1.0, u = ntuple(_ -> 0.0, nc), p = 0.1, B = B_init)
                s
            end
            sim_noglm, sim_glm = sims
            ir = interior_ranges(sim_glm.grid)
            E_init = sum(@view(sim_glm.state.fields.E_tot[ir...]))
            run_simulation!(sim_noglm; nsteps = nsteps)
            run_simulation!(sim_glm; nsteps = nsteps)

            @test sim_noglm.work.floor_hits[1] == 0
            @test sim_glm.work.floor_hits[1] == 0
            _, _, rel_noglm = divergence_B_l2(sim_noglm.state.fields.B, sim_noglm.grid)
            _, _, rel_glm = divergence_B_l2(sim_glm.state.fields.B, sim_glm.grid)
            @test isfinite(rel_noglm) && isfinite(rel_glm)
            @test rel_glm <= 0.2 * rel_noglm

            E_end = sum(@view(sim_glm.state.fields.E_tot[ir...]))
            @test abs(E_end - E_init) / E_init < 1.0e-11
        end
    end

    @testset "2D2C (256x256) Compressible Orszag-Tang Shock-Current Physics (M0 = 0.6, gamma = 5/3)" begin
        Nx, Ny = 256, 256
        gamma = 5 / 3
        a0 = 0.25
        p0 = a0 * a0 / gamma
        u0 = 0.6 * a0
        B0 = 0.6 * u0
        nsteps = round(Int, 0.5 / (u0 / Nx))

        sim = Simulation(
            CPU();
            dim = 2,
            n_comp = 2,
            N = (Nx, Ny),
            bounds = ((0.0, 1.0), (0.0, 1.0)),
            collision = HRRCollision(; tau = 0.51, sigma = 0.98),
            mhd = true,
            tau_g = 0.51,
            compressible = true,
            gamma = gamma,
            cubic_defect = true,
            shock_sensor = true,
            glm = true,
        )
        init_fields!(
            sim;
            rho = 1.0,
            u = x -> (-u0 * sin(2 * pi * x[2]), u0 * sin(2 * pi * x[1])),
            p = p0,
            B = x -> (-B0 * sin(2 * pi * x[2]), B0 * sin(4 * pi * x[1])),
        )
        ir = interior_ranges(sim.grid)
        inv_2dx = 0.5 / sim.grid.dx
        mass_init = sum(@view(sim.state.fields.rho[ir...]))
        E_init = sum(@view(sim.state.fields.E_tot[ir...]))
        jz_init = _ot_max_jz(sim.state.fields.B, ir, inv_2dx)

        run_simulation!(sim; nsteps = nsteps)

        @test sim.work.floor_hits[1] == 0
        rho_int = @view(sim.state.fields.rho[ir...])
        p_int = @view(sim.state.fields.p[ir...])
        u_int = @view(sim.state.fields.u[ir..., :])
        B_int = @view(sim.state.fields.B[ir..., :])
        psi_int = @view(sim.state.fields.psi[ir...])
        @test all(isfinite, rho_int)
        @test all(isfinite, p_int)
        @test all(isfinite, u_int)
        @test all(isfinite, B_int)
        @test all(isfinite, psi_int)
        @test maximum(rho_int) / minimum(rho_int) > 2.5

        jz_end = _ot_max_jz(sim.state.fields.B, ir, inv_2dx)
        @test jz_end > 2.5 * jz_init

        mass_end = sum(rho_int)
        E_end = sum(@view(sim.state.fields.E_tot[ir...]))
        @test abs(mass_end - mass_init) / mass_init < 1.0e-11
        @test abs(E_end - E_init) / E_init < 1.0e-11

        _, _, rel_div = divergence_B_l2(sim.state.fields.B, sim.grid)
        @test sim.grid.dx * rel_div < 0.025
        sim = nothing
        GC.gc()
    end

    @testset "2D2C (256x256) Orszag-Tang GLM Divergence Cleaning (>= 5x Reduction)" begin
        Nx, Ny = 256, 256
        gamma = 5 / 3
        a0 = 0.25
        p0 = a0 * a0 / gamma
        u0 = 0.5 * a0
        B0 = 0.6 * u0
        nsteps = 320

        local rel_noglm::Float64
        local rel_glm::Float64
        local E_init_val::Float64
        local E_end_noglm::Float64
        local E_end_glm::Float64

        for use_glm in (false, true)
            s = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (Nx, Ny),
                bounds = ((0.0, 1.0), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.52, sigma = 0.98),
                mhd = true,
                tau_g = 0.52,
                compressible = true,
                gamma = gamma,
                cubic_defect = true,
                shock_sensor = true,
                glm = use_glm,
            )
            init_fields!(
                s;
                rho = 1.0,
                u = x -> (-u0 * sin(2 * pi * x[2]), u0 * sin(2 * pi * x[1])),
                p = p0,
                B = x -> (
                    -B0 * sin(2 * pi * x[2]) + 0.12 * B0 * sin(16 * pi * x[1]),
                    B0 * sin(4 * pi * x[1]) + 0.12 * B0 * sin(16 * pi * x[2]),
                ),
            )
            ir = interior_ranges(s.grid)
            E0 = sum(@view(s.state.fields.E_tot[ir...]))
            run_simulation!(s; nsteps = nsteps)

            @test s.work.floor_hits[1] == 0
            E1 = sum(@view(s.state.fields.E_tot[ir...]))
            @test abs(E1 - E0) / E0 < 1.0e-11
            _, _, rel = divergence_B_l2(s.state.fields.B, s.grid)
            E_init_val = E0
            if use_glm
                rel_glm = rel
                E_end_glm = E1
            else
                rel_noglm = rel
                E_end_noglm = E1
            end
            s = nothing
            GC.gc()
        end
        @test abs(E_end_glm - E_end_noglm) / E_init_val < 1.0e-10
        @test rel_glm <= 0.2 * rel_noglm
    end

    @testset "3D3C (64^3) Compressible Orszag-Tang GLM Cleaning & 16^3 KA Parity" begin
        gamma = 5 / 3
        a0 = 0.25
        p0 = a0 * a0 / gamma
        u0 = 0.5 * a0
        B0 = 0.6 * u0
        u_fn = x -> (
            u0 * (-sin(2 * pi * x[2]) + 0.2 * cos(2 * pi * x[3])),
            u0 * (sin(2 * pi * x[1]) + 0.2 * sin(2 * pi * x[3])),
            u0 * (0.2 * (cos(2 * pi * x[1]) + sin(2 * pi * x[2]))),
        )
        B_fn = x -> (
            B0 * (-sin(2 * pi * x[2]) + 0.2 * cos(2 * pi * x[3]) + 0.12 * sin(6 * pi * x[1])),
            B0 * (sin(4 * pi * x[1]) + 0.2 * sin(2 * pi * x[3]) + 0.12 * sin(6 * pi * x[2])),
            B0 * (0.2 * (cos(2 * pi * x[1]) + cos(2 * pi * x[2])) + 0.12 * sin(6 * pi * x[3])),
        )

        local rel_noglm::Float64
        local rel_glm::Float64
        for use_glm in (false, true)
            sim3 = Simulation(
                CPU();
                dim = 3,
                n_comp = 3,
                N = (64, 64, 64),
                bounds = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.52, sigma = 0.98),
                mhd = true,
                tau_g = 0.52,
                compressible = true,
                gamma = gamma,
                cubic_defect = true,
                shock_sensor = true,
                glm = use_glm,
            )
            init_fields!(sim3; rho = 1.0, u = u_fn, p = p0, B = B_fn)
            ir = interior_ranges(sim3.grid)
            mass0 = sum(@view(sim3.state.fields.rho[ir...]))
            E0 = sum(@view(sim3.state.fields.E_tot[ir...]))
            run_simulation!(sim3; nsteps = 140)

            @test sim3.work.floor_hits[1] == 0
            @test all(isfinite, @view(sim3.state.fields.rho[ir...]))
            @test all(isfinite, @view(sim3.state.fields.p[ir...]))
            @test all(isfinite, @view(sim3.state.fields.B[ir..., :]))
            mass1 = sum(@view(sim3.state.fields.rho[ir...]))
            E1 = sum(@view(sim3.state.fields.E_tot[ir...]))
            @test abs(mass1 - mass0) / mass0 < 1.0e-11
            @test abs(E1 - E0) / E0 < 1.0e-11

            _, _, rel = divergence_B_l2(sim3.state.fields.B, sim3.grid)
            if use_glm
                rel_glm = rel
            else
                rel_noglm = rel
            end
            sim3 = nothing
            GC.gc()
        end
        @test rel_glm <= 0.2 * rel_noglm

        sims_p = ntuple(2) do idx
            use_ka = idx == 2
            s = Simulation(
                CPU();
                dim = 3,
                n_comp = 3,
                N = (16, 16, 16),
                bounds = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                collision = HRRCollision(; tau = 0.52, sigma = 0.98),
                mhd = true,
                tau_g = 0.52,
                compressible = true,
                gamma = gamma,
                cubic_defect = true,
                shock_sensor = true,
                glm = true,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(s; rho = 1.0, u = u_fn, p = p0, B = B_fn)
            run_simulation!(s; nsteps = 20)
            s
        end
        s_cpu, s_ka = sims_p
        ir16 = interior_ranges(s_cpu.grid)
        @test maximum(abs, @view(s_cpu.state.fields.rho[ir16...]) .- @view(s_ka.state.fields.rho[ir16...])) < 1.0e-12
        @test maximum(abs, @view(s_cpu.state.fields.p[ir16...]) .- @view(s_ka.state.fields.p[ir16...])) < 1.0e-12
        @test maximum(abs, @view(s_cpu.state.fields.u[ir16..., :]) .- @view(s_ka.state.fields.u[ir16..., :])) < 1.0e-12
        @test maximum(abs, @view(s_cpu.state.fields.B[ir16..., :]) .- @view(s_ka.state.fields.B[ir16..., :])) < 1.0e-12
        @test maximum(abs, @view(s_cpu.state.fields.psi[ir16...]) .- @view(s_ka.state.fields.psi[ir16...])) < 1.0e-12
    end

    @testset "Isothermal MHD Dedner GLM Divergence Cleaning, Parity & Config Guards" begin
        # Guard: EDMForcing is isothermal-only (both :hermite and :vectorial reject it)
        @test_throws ArgumentError Simulation(
            CPU(); dim = 1, N = (16,), compressible = true, forcing_scheme = EDMForcing(),
        )

        # Non-uniform 2D2C isothermal MHD with an explicit ∇⋅B ≠ 0 perturbation
        u_iso = x -> (0.04 * sin(2 * pi * x[2]), -0.04 * sin(2 * pi * x[1]))
        B_div = x -> (
            0.03 * sin(2 * pi * x[1]) + 0.02 * sin(2 * pi * x[2]),
            0.03 * sin(2 * pi * x[2]) + 0.02 * sin(4 * pi * x[1]),
        )

        for coll in (BGKCollision(; tau = 0.6), HRRCollision(; tau = 0.6, sigma = 0.95))
            rel_noglm = NaN
            rel_glm = NaN
            for use_glm in (false, true)
                s = Simulation(
                    CPU();
                    dim = 2, n_comp = 2, N = (32, 32), bounds = ((0.0, 1.0), (0.0, 1.0)),
                    collision = coll, mhd = true, tau_g = 0.6, glm = use_glm,
                )
                init_fields!(s; rho = 1.0, u = u_iso, B = B_div)
                run_simulation!(s; nsteps = 120)
                LingXiaoLBM.Boundaries.apply_magnetic_field_bcs!(s.state.fields.B, s.grid, s.bcs, Val(2), CPU())
                _, _, rel = divergence_B_l2(s.state.fields.B, s.grid)
                if use_glm
                    rel_glm = rel
                    @test maximum(abs, s.state.fields.psi) > 1.0e-5
                    # Steady-state CPU 0 B heap allocation check
                    step!(s)
                    @test (@allocated step!(s)) == 0
                else
                    rel_noglm = rel
                end
            end
            @test rel_glm < 0.25 * rel_noglm

            # Machine-precision CPU (Polyester) vs KA parity on isothermal MHD + GLM
            s_cpu = Simulation(
                CPU();
                dim = 2, n_comp = 2, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)),
                collision = coll, mhd = true, tau_g = 0.6, glm = true, use_ka_on_cpu = false,
            )
            s_ka = Simulation(
                CPU();
                dim = 2, n_comp = 2, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)),
                collision = coll, mhd = true, tau_g = 0.6, glm = true, use_ka_on_cpu = true,
            )
            init_fields!(s_cpu; rho = 1.0, u = u_iso, B = B_div)
            init_fields!(s_ka; rho = 1.0, u = u_iso, B = B_div)
            run_simulation!(s_cpu; nsteps = 15)
            run_simulation!(s_ka; nsteps = 15)
            ir = interior_ranges(s_cpu.grid)
            @test maximum(abs, @view(s_cpu.state.fields.B[ir..., :]) .- @view(s_ka.state.fields.B[ir..., :])) < 1.0e-13
            @test maximum(abs, @view(s_cpu.state.fields.psi[ir...]) .- @view(s_ka.state.fields.psi[ir...])) < 1.0e-13
        end
    end
end
