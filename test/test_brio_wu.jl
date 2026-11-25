using Test
using KernelAbstractions: CPU
using LingXiaoLBM

_bw_mean(v, idx) = sum(view(v, idx)) / length(idx)

@testset "M9: Compressible MHD Coupling & 1D2C / 1D3C Brio-Wu Shock Tube" begin
    @testset "1D2C Brio-Wu MHD Shock Tube (Nx = 800, 5 Wave Structures)" begin
        gamma = 2.0
        Nx = 800
        Su = 8.0
        t_phys = 0.1
        nsteps = round(Int, Nx * Su * t_phys)
        bcs = DomainBoundaries(1; faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary()))
        sim = Simulation(
            CPU();
            dim = 1,
            n_comp = 2,
            N = Nx,
            bounds = ((0.0, 1.0),),
            collision = HRRCollision(; tau = 0.515, sigma = 0.98),
            bcs = bcs,
            mhd = true,
            tau_g = 0.515,
            compressible = true,
            gamma = gamma,
            prandtl = 0.71,
            cubic_defect = true,
            shock_sensor = true,
        )
        init_fields!(
            sim;
            rho = x -> x[1] < 0.5 ? 1.0 : 0.125,
            u = (0.0, 0.0),
            p = x -> (x[1] < 0.5 ? 1.0 : 0.1) / (Su * Su),
            B = x -> (0.75 / Su, (x[1] < 0.5 ? 1.0 : -1.0) / Su),
        )
        run_simulation!(sim; nsteps = nsteps)

        @test sim.work.floor_hits[1] == 0
        ir = interior_ranges(sim.grid)
        x = [cell_coord(sim.grid, 1, ix) for ix in 1:Nx]
        rho = sim.state.fields.rho[ir...]
        ux = sim.state.fields.u[ir..., 1] .* Su
        uy = sim.state.fields.u[ir..., 2] .* Su
        p = sim.state.fields.p[ir...] .* (Su * Su)
        Bx = sim.state.fields.B[ir..., 1] .* Su
        By = sim.state.fields.B[ir..., 2] .* Su
        pstar = p .+ 0.5 .* (Bx .^ 2 .+ By .^ 2)

        @test all(isfinite, rho)
        @test maximum(abs, Bx .- 0.75) < 1.0e-11
        @test sum(abs, diff(rho)) < 1.4
        @test sum(abs, diff(By)) < 2.4

        # Undisturbed far-left and far-right regions
        i_farL = findall(xi -> 0.05 < xi < 0.15, x)
        i_farR = findall(xi -> 0.94 < xi < 0.99, x)
        @test abs(_bw_mean(rho, i_farL) - 1.0) < 1.0e-5
        @test abs(_bw_mean(rho, i_farR) - 0.125) < 5.0e-4

        # 1. Left fast rarefaction fan (0.34 < x < 0.44)
        i_rfL = findall(xi -> 0.34 < xi < 0.44, x)
        @test rho[i_rfL[1]] > rho[i_rfL[end]]
        @test By[i_rfL[1]] > By[i_rfL[end]]
        @test _bw_mean(ux, i_rfL) > 0.15

        # 2. Intermediate slow compound wave peak (0.46 < x < 0.505)
        i_comp = findall(xi -> 0.46 < xi < 0.505, x)
        @test maximum(view(rho, i_comp)) > 0.75
        @test By[i_comp[end]] < -0.45

        # 3 & 4. Left-of-contact (0.515 < x < 0.535) and Right-of-contact (0.595 < x < 0.625) plateaus
        i_lc = findall(xi -> 0.515 < xi < 0.535, x)
        i_rc = findall(xi -> 0.595 < xi < 0.625, x)
        rho_lc, ux_lc, uy_lc, p_lc, By_lc, ps_lc =
            _bw_mean(rho, i_lc), _bw_mean(ux, i_lc), _bw_mean(uy, i_lc),
            _bw_mean(p, i_lc), _bw_mean(By, i_lc), _bw_mean(pstar, i_lc)
        rho_rc, ux_rc, uy_rc, p_rc, By_rc, ps_rc =
            _bw_mean(rho, i_rc), _bw_mean(ux, i_rc), _bw_mean(uy, i_rc),
            _bw_mean(p, i_rc), _bw_mean(By, i_rc), _bw_mean(pstar, i_rc)

        @test 0.65 < rho_lc < 0.73
        @test 0.55 < ux_lc < 0.65
        @test -1.66 < uy_lc < -1.5
        @test 0.47 < p_lc < 0.56
        @test -0.58 < By_lc < -0.49

        @test 0.21 < rho_rc < 0.26
        @test 0.55 < ux_rc < 0.65
        @test -1.66 < uy_rc < -1.5
        @test 0.47 < p_rc < 0.56
        @test -0.58 < By_rc < -0.49

        # Continuity of normal velocity, transverse velocity, transverse B, and total pressure p* across contact
        @test abs(ux_lc - ux_rc) < 0.02
        @test abs(uy_lc - uy_rc) < 0.02
        @test abs(By_lc - By_rc) < 0.02
        @test abs(ps_lc - ps_rc) < 0.02

        # 5. Post right slow shock (0.69 < x < 0.73) & right fast rarefaction tail (0.76 < x < 0.85)
        i_ss = findall(xi -> 0.69 < xi < 0.73, x)
        i_rfR = findall(xi -> 0.76 < xi < 0.85, x)
        @test 0.105 < _bw_mean(rho, i_ss) < 0.13
        @test -0.29 < _bw_mean(ux, i_ss) < -0.2
        @test -0.22 < _bw_mean(uy, i_ss) < -0.12
        @test 0.075 < _bw_mean(p, i_ss) < 0.105
        @test -0.94 < _bw_mean(By, i_ss) < -0.86
        @test rho[i_rfR[end]] > rho[i_rfR[1]]
    end

    @testset "1D2C vs 1D3C & Rotated 35° Polarization Parity (< 1e-12)" begin
        Nx = 200
        Su = 8.0
        nsteps = 120
        bcs = DomainBoundaries(1; faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary()))
        theta = deg2rad(35.0)
        ct, st = cos(theta), sin(theta)

        function run_bw_case(nc::Int, cos_p::Float64, sin_p::Float64)
            s = Simulation(
                CPU();
                dim = 1,
                n_comp = nc,
                N = Nx,
                bounds = ((0.0, 1.0),),
                collision = HRRCollision(; tau = 0.515, sigma = 0.98),
                bcs = bcs,
                mhd = true,
                tau_g = 0.515,
                compressible = true,
                gamma = 2.0,
                prandtl = 0.71,
                cubic_defect = true,
                shock_sensor = true,
            )
            init_fields!(
                s;
                rho = x -> x[1] < 0.5 ? 1.0 : 0.125,
                u = ntuple(_ -> 0.0, nc),
                p = x -> (x[1] < 0.5 ? 1.0 : 0.1) / (Su * Su),
                B = x -> begin
                    sgn = x[1] < 0.5 ? 1.0 : -1.0
                    nc == 2 ? (0.75 / Su, sgn / Su) :
                        (0.75 / Su, sgn * cos_p / Su, sgn * sin_p / Su)
                end,
            )
            run_simulation!(s; nsteps = nsteps)
            return s
        end

        s2 = run_bw_case(2, 1.0, 0.0)
        s3 = run_bw_case(3, 1.0, 0.0)
        s3_rot = run_bw_case(3, ct, st)
        ir = interior_ranges(s2.grid)

        @test s2.work.floor_hits[1] == 0
        @test s3.work.floor_hits[1] == 0
        @test s3_rot.work.floor_hits[1] == 0

        for s_cmp in (s3, s3_rot)
            @test maximum(abs, s_cmp.state.fields.rho[ir...] .- s2.state.fields.rho[ir...]) < 1.0e-12
            @test maximum(abs, s_cmp.state.fields.u[ir..., 1] .- s2.state.fields.u[ir..., 1]) < 1.0e-12
            @test maximum(abs, s_cmp.state.fields.p[ir...] .- s2.state.fields.p[ir...]) < 1.0e-12
            @test maximum(abs, s_cmp.state.fields.E_tot[ir...] .- s2.state.fields.E_tot[ir...]) < 1.0e-12
            uperp_2 = abs.(s2.state.fields.u[ir..., 2])
            uperp_cmp = hypot.(s_cmp.state.fields.u[ir..., 2], s_cmp.state.fields.u[ir..., 3])
            Bperp_2 = abs.(s2.state.fields.B[ir..., 2])
            Bperp_cmp = hypot.(s_cmp.state.fields.B[ir..., 2], s_cmp.state.fields.B[ir..., 3])
            @test maximum(abs, uperp_cmp .- uperp_2) < 1.0e-12
            @test maximum(abs, Bperp_cmp .- Bperp_2) < 1.0e-12
        end
    end

    @testset "CPU Polyester vs KA Parity on 1D3C Brio-Wu (< 1e-12)" begin
        Nx = 160
        Su = 8.0
        bcs = DomainBoundaries(1; faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary()))
        sims = map((false, true)) do use_ka
            s = Simulation(
                CPU();
                dim = 1,
                n_comp = 3,
                N = Nx,
                bounds = ((0.0, 1.0),),
                collision = HRRCollision(; tau = 0.515, sigma = 0.98),
                bcs = bcs,
                mhd = true,
                tau_g = 0.515,
                compressible = true,
                gamma = 2.0,
                cubic_defect = true,
                shock_sensor = true,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(
                s;
                rho = x -> x[1] < 0.5 ? 1.0 : 0.125,
                u = (0.0, 0.0, 0.0),
                p = x -> (x[1] < 0.5 ? 1.0 : 0.1) / (Su * Su),
                B = x -> (0.75 / Su, (x[1] < 0.5 ? 0.8 : -0.8) / Su, (x[1] < 0.5 ? 0.6 : -0.6) / Su),
            )
            run_simulation!(s; nsteps = 80)
            s
        end
        ir = interior_ranges(sims[1].grid)
        @test sims[1].work.floor_hits[1] == 0
        @test sims[2].work.floor_hits[1] == 0
        @test maximum(abs, sims[1].state.fields.rho[ir...] .- sims[2].state.fields.rho[ir...]) < 1.0e-12
        @test maximum(abs, sims[1].state.fields.u[ir..., :] .- sims[2].state.fields.u[ir..., :]) < 1.0e-12
        @test maximum(abs, sims[1].state.fields.p[ir...] .- sims[2].state.fields.p[ir...]) < 1.0e-12
        @test maximum(abs, sims[1].state.fields.E_tot[ir...] .- sims[2].state.fields.E_tot[ir...]) < 1.0e-12
        @test maximum(abs, sims[1].state.fields.B[ir..., :] .- sims[2].state.fields.B[ir..., :]) < 1.0e-12
        @test maximum(abs, sims[1].state.fields.shock_sensor[ir...] .- sims[2].state.fields.shock_sensor[ir...]) < 1.0e-12
    end

    @testset "Discrete Mass, Momentum, Magnetic Flux & Energy Conservation (< 1e-12)" begin
        Nx = 200
        Su = 8.0
        sim = Simulation(
            CPU();
            dim = 1,
            n_comp = 3,
            N = Nx,
            bounds = ((0.0, 1.0),),
            collision = HRRCollision(; tau = 0.515, sigma = 0.98),
            mhd = true,
            tau_g = 0.515,
            compressible = true,
            gamma = 2.0,
            cubic_defect = true,
            shock_sensor = true,
        )
        init_fields!(
            sim;
            rho = x -> (0.25 <= x[1] < 0.75) ? 1.0 : 0.125,
            u = (0.0, 0.0, 0.0),
            p = x -> ((0.25 <= x[1] < 0.75) ? 1.0 : 0.1) / (Su * Su),
            B = x -> begin
                sgn = (0.25 <= x[1] < 0.75) ? 1.0 : -1.0
                (0.75 / Su, 0.8 * sgn / Su, 0.6 * sgn / Su)
            end,
        )
        ir = interior_ranges(sim.grid)
        M0 = sum(@view sim.state.fields.rho[ir...])
        P0 = [sum(@view(sim.state.fields.rho[ir...]) .* @view(sim.state.fields.u[ir..., c])) for c in 1:3]
        B0 = [sum(@view(sim.state.fields.B[ir..., c])) for c in 1:3]
        E0 = sum(@view sim.state.fields.E_tot[ir...])

        run_simulation!(sim; nsteps = 100)

        M1 = sum(@view sim.state.fields.rho[ir...])
        P1 = [sum(@view(sim.state.fields.rho[ir...]) .* @view(sim.state.fields.u[ir..., c])) for c in 1:3]
        B1 = [sum(@view(sim.state.fields.B[ir..., c])) for c in 1:3]
        E1 = sum(@view sim.state.fields.E_tot[ir...])

        @test sim.work.floor_hits[1] == 0
        @test abs(M1 - M0) / abs(M0) < 1.0e-12
        @test maximum(abs.(P1 .- P0)) < 1.0e-12
        @test maximum(abs.(B1 .- B0)) < 1.0e-12
        @test abs(E1 - E0) / abs(E0) < 1.0e-12
    end
end
