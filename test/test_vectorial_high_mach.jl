using Test
using KernelAbstractions: CPU
using LingXiaoLBM
using StaticArrays

function _interior_l2(a::AbstractArray{FT}, b::AbstractArray{FT}, grid::UniformGrid{D}) where {D, FT}
    ir = interior_ranges(grid)
    nd = ndims(a)
    va = nd == D ? view(a, ir...) : view(a, ir..., :)
    vb = nd == D ? view(b, ir...) : view(b, ir..., :)
    num = zero(Float64)
    den = zero(Float64)
    @inbounds for idx in eachindex(va)
        d = Float64(va[idx]) - Float64(vb[idx])
        num += d * d
        den += Float64(vb[idx]) * Float64(vb[idx])
    end
    return sqrt(num / max(den, 1.0e-30))
end

@testset "Vectorial High-Mach & Boris-MHD" begin
    @testset "Option Validation" begin
        @test_throws ArgumentError Simulation(;
            dim = 2, compressible = true, compressible_scheme = :invalid,
        )
        @test_throws ArgumentError Simulation(;
            dim = 2, compressible = false, compressible_scheme = :vectorial,
        )
        @test_throws ArgumentError Simulation(;
            dim = 2, compressible = true, compressible_scheme = :vectorial, tau_v = 0.5,
        )
        @test_throws ArgumentError Simulation(;
            dim = 2, compressible = true, mhd = true, compressible_scheme = :hermite, boris_cA = 0.5,
        )
        @test_throws ArgumentError Simulation(;
            dim = 2, compressible = true, mhd = false, compressible_scheme = :vectorial, boris_cA = 0.5,
        )
        @test_throws ArgumentError Simulation(;
            dim = 2, compressible = true, mhd = true, compressible_scheme = :vectorial, boris_cA = 0.0,
        )
        @test_throws ArgumentError Simulation(;
            dim = 2, compressible = true, compressible_scheme = :vectorial, tau_v = 6.0, tau_max = 5.0,
        )
        @test_throws ArgumentError Simulation(;
            dim = 2, compressible = true, compressible_scheme = :vectorial, les = SmagorinskyLES(),
        )
        @test_throws ArgumentError Simulation(;
            dim = 2, compressible = true, compressible_scheme = :vectorial, forcing_scheme = EDMForcing(),
        )
        @test_throws ArgumentError Simulation(;
            dim = 2,
            compressible = true,
            compressible_scheme = :vectorial,
            U0 = (0, 1),
            bcs = DomainBoundaries(
                2;
                faces = (
                    RegularizedInflowBoundary((0.1, 0.0)),
                    ExtrapolationOutflowBoundary(),
                    BounceBackBoundary(),
                    BounceBackBoundary(),
                ),
            ),
        )
        @test_throws ArgumentError Simulation(;
            dim = 2, compressible = true, compressible_scheme = :vectorial, mhd = true, U0 = (1, 0),
        )
    end

    @testset "2D3C Smooth Oblique MHD Wave & Compressible Convergence (2nd Order)" begin
        # Exact nonlinear 2D3C oblique circularly polarized Alfven wave at 45 degrees
        # (n_hat = (1, 1, 0)/sqrt(2), e1 = (-1, 1, 0)/sqrt(2), e2 = (0, 0, 1))
        rho0 = 1.0
        p0 = 0.03
        u_par = 0.05
        B_par = 0.08
        dB = 0.04
        gamma_val = 5.0 / 3.0
        inv_sqrt2 = 1.0 / sqrt(2.0)
        vA_par = B_par / sqrt(rho0)
        omega_phase = 2.0 * pi * sqrt(2.0) * (u_par + vA_par)

        u_exact(x, t) = begin
            phi = 2.0 * pi * (x[1] + x[2]) - omega_phase * t
            cp, sp = cos(phi), sin(phi)
            (
                u_par * inv_sqrt2 + dB * inv_sqrt2 * cp,
                u_par * inv_sqrt2 - dB * inv_sqrt2 * cp,
                -dB * sp,
            )
        end
        B_exact(x, t) = begin
            phi = 2.0 * pi * (x[1] + x[2]) - omega_phase * t
            cp, sp = cos(phi), sin(phi)
            (
                B_par * inv_sqrt2 - dB * inv_sqrt2 * cp,
                B_par * inv_sqrt2 + dB * inv_sqrt2 * cp,
                dB * sp,
            )
        end

        errs_u = Float64[]
        errs_B = Float64[]
        Ns = (24, 48, 96)
        for Ng in Ns
            nsteps = div(Ng, 4) # t_phys = 0.25
            t_end = 0.25
            sim = Simulation(
                ;
                dim = 2,
                n_comp = 3,
                N = (Ng, Ng),
                bounds = ((0.0, 1.0), (0.0, 1.0)),
                mhd = true,
                tau_g = 0.5005,
                mu_visc = 0.0,
                compressible = true,
                compressible_scheme = :vectorial,
                tau_v = 0.5005,
                gamma = gamma_val,
                shock_sensor = false,
                glm = false,
            )
            init_fields!(sim; rho = rho0, u = x -> u_exact(x, 0.0), p = p0, B = x -> B_exact(x, 0.0))
            run_simulation!(sim; nsteps = nsteps)
            @test sim.work.floor_hits[1] == 0

            ir = interior_ranges(sim.grid)
            h = sim.grid.halo
            u_num = sim.state.fields.u
            B_num = sim.state.fields.B
            sum_du2 = 0.0
            sum_dB2 = 0.0
            sum_u2 = 0.0
            sum_B2 = 0.0
            for iy in ir[2], ix in ir[1]
                x = (cell_coord(sim.grid, 1, ix - h), cell_coord(sim.grid, 2, iy - h))
                ue = u_exact(x, t_end)
                Be = B_exact(x, t_end)
                for a in 1:3
                    du = u_num[ix, iy, a] - ue[a]
                    dBv = B_num[ix, iy, a] - Be[a]
                    sum_du2 += du * du
                    sum_dB2 += dBv * dBv
                    sum_u2 += ue[a] * ue[a]
                    sum_B2 += Be[a] * Be[a]
                end
            end
            push!(errs_u, sqrt(sum_du2 / sum_u2))
            push!(errs_B, sqrt(sum_dB2 / sum_B2))
        end

        slope_u = log(errs_u[1] / errs_u[end]) / log(Ns[end] / Ns[1])
        slope_B = log(errs_B[1] / errs_B[end]) / log(Ns[end] / Ns[1])
        @test errs_u[end] < errs_u[1]
        @test errs_B[end] < errs_B[1]
        @test slope_u >= 1.85
        @test slope_B >= 1.85

        # Also check smooth compressible 2D acoustic-density propagation (mass/energy fluxes)
        run_acoustic(Ng) = begin
            sim = Simulation(
                ;
                dim = 2,
                n_comp = 2,
                N = (Ng, Ng),
                bounds = ((0.0, 1.0), (0.0, 1.0)),
                mhd = false,
                mu_visc = 0.0,
                compressible = true,
                compressible_scheme = :vectorial,
                tau_v = 0.5005,
                gamma = 1.4,
                shock_sensor = false,
            )
            init_fields!(
                sim;
                rho = x -> 1.0 + 0.04 * sin(2.0 * pi * x[1]) * cos(2.0 * pi * x[2]),
                u = x -> (0.08 + 0.02 * cos(2.0 * pi * x[1]), -0.04 + 0.02 * sin(2.0 * pi * x[2])),
                p = x -> 0.04 * (1.0 + 1.4 * 0.04 * sin(2.0 * pi * x[1]) * cos(2.0 * pi * x[2])),
            )
            run_simulation!(sim; nsteps = div(Ng, 6))
            @test sim.work.floor_hits[1] == 0
            sim
        end
        s16 = run_acoustic(16)
        s48 = run_acoustic(48)
        s144 = run_acoustic(144)
        sample3(f, ir_c, h_c, ir_f, h_f, step_r) = [
            f[h_f + step_r * (i - h_c) - div(step_r, 2), h_f + step_r * (j - h_c) - div(step_r, 2)]
                for i in ir_c[1], j in ir_c[2]
        ]
        ir16 = interior_ranges(s16.grid)
        ir48 = interior_ranges(s48.grid)
        ir144 = interior_ranges(s144.grid)
        ref16 = sample3(s144.state.fields.rho, ir16, s16.grid.halo, ir144, s144.grid.halo, 9)
        ref48 = sample3(s144.state.fields.rho, ir48, s48.grid.halo, ir144, s144.grid.halo, 3)
        e16 = sqrt(sum(abs2, s16.state.fields.rho[ir16...] .- ref16) / length(ref16))
        e48 = sqrt(sum(abs2, s48.state.fields.rho[ir48...] .- ref48) / length(ref48))
        slope_ac = log(e16 / e48) / log(3.0)
        @test slope_ac >= 1.85
    end

    @testset "2D2C Compressible Viscous Thermal Couette" begin
        Nx, Ny = 8, 24
        U_w = 0.16
        T_w = 1.0
        R_g = 0.03
        gamma_v = 1.4
        Pr_v = 0.71
        mu_v = 0.05
        p0 = 1.0 * R_g * T_w

        bcs = DomainBoundaries(
            2;
            faces = (
                PeriodicBoundary(),
                PeriodicBoundary(),
                ThermalWallBoundary(:isothermal, T_w; dim = 2, n_comp = 2, u_wall = (0.0, 0.0)),
                ThermalWallBoundary(:isothermal, T_w; dim = 2, n_comp = 2, u_wall = (U_w, 0.0)),
            ),
        )
        sim = Simulation(
            ;
            dim = 2,
            n_comp = 2,
            N = (Nx, Ny),
            bcs = bcs,
            mhd = false,
            compressible = true,
            compressible_scheme = :vectorial,
            gamma = gamma_v,
            prandtl = Pr_v,
            R_gas = R_g,
            mu_visc = mu_v,
            tau_v = 0.502,
            shock_sensor = false,
        )
        # Start with linear shear and uniform temperature so viscous heating creates the Eckert parabola
        init_fields!(
            sim;
            rho = x -> 1.0,
            u = x -> (U_w * ((x[2]) / Ny), 0.0),
            p = p0,
        )
        run_simulation!(sim; nsteps = 4500)
        @test sim.work.floor_hits[1] == 0

        cp_v = gamma_v * R_g / (gamma_v - 1.0)
        Ec = (U_w * U_w) / (cp_v * T_w)
        h = sim.grid.halo
        u_mid = [sim.state.fields.u[h + 4, h + iy, 1] for iy in 1:Ny]
        T_mid = [sim.state.fields.T[h + 4, h + iy] for iy in 1:Ny]
        eta_y = [(iy - 0.5) / Ny for iy in 1:Ny]
        u_ana = [U_w * e for e in eta_y]
        T_ana = [T_w * (1.0 + 0.5 * Pr_v * Ec * e * (1.0 - e)) for e in eta_y]

        err_u = sqrt(sum(abs2, u_mid .- u_ana) / sum(abs2, u_ana))
        dT_num = T_mid .- T_w
        dT_ana = T_ana .- T_w
        err_dT = sqrt(sum(abs2, dT_num .- dT_ana) / sum(abs2, dT_ana))
        @test err_u < 1.0e-2
        @test err_dT < 2.5e-2
    end

    @testset "1D1C Sod Shock Tube & Ma = 6.0 Rankine-Hugoniot Shock" begin
        # 1D Sod Shock Tube (pressure scaled by 1/4 so all characteristic speeds < 0.80)
        Nx_sod = 200
        bcs_sod = DomainBoundaries(
            1;
            faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary()),
        )
        sim_sod = Simulation(
            ;
            dim = 1,
            n_comp = 1,
            N = Nx_sod,
            bounds = ((0.0, 1.0),),
            bcs = bcs_sod,
            mu_visc = 0.0,
            compressible = true,
            compressible_scheme = :vectorial,
            gamma = 1.4,
            tau_v = 0.502,
            shock_sensor = true,
        )
        init_fields!(
            sim_sod;
            rho = x -> x[1] < 0.5 ? 1.0 : 0.125,
            u = 0.0,
            p = x -> x[1] < 0.5 ? 0.25 : 0.025,
        )
        run_simulation!(sim_sod; nsteps = 80)
        @test sim_sod.work.floor_hits[1] == 0

        h_s = sim_sod.grid.halo
        rho_sod = sim_sod.state.fields.rho[(h_s + 1):(h_s + Nx_sod)]
        p_sod = sim_sod.state.fields.p[(h_s + 1):(h_s + Nx_sod)]
        u_sod = sim_sod.state.fields.u[(h_s + 1):(h_s + Nx_sod), 1]
        @test all(isfinite, rho_sod) && all(>(0.0), rho_sod)
        @test all(isfinite, p_sod) && all(>(0.0), p_sod)
        # Star pressure for scaled Sod is 0.25 * 0.30313 = 0.07578, star velocity 0.5 * 0.92745 = 0.4637
        mid_star = (h_s + 115):(h_s + 125)
        p_star_num = sum(sim_sod.state.fields.p[mid_star]) / length(mid_star)
        u_star_num = sum(sim_sod.state.fields.u[mid_star, 1]) / length(mid_star)
        @test abs(p_star_num - 0.07578) / 0.07578 < 0.03
        @test abs(u_star_num - 0.4637) / 0.4637 < 0.03

        # Propagating Ma = 6.0 piston-driven Rankine-Hugoniot shock into cold resting gas
        gam = 1.4
        M_s = 6.0
        rho1 = 1.0
        c_s1 = 0.09
        p1 = rho1 * c_s1 * c_s1 / gam
        comp_ratio = ((gam + 1.0) * M_s * M_s) / ((gam - 1.0) * M_s * M_s + 2.0) # 5.26829
        p_ratio = 1.0 + (2.0 * gam / (gam + 1.0)) * (M_s * M_s - 1.0)           # 41.8333
        rho2 = rho1 * comp_ratio
        p2 = p1 * p_ratio
        u_shock = M_s * c_s1 # 0.54
        u2 = u_shock * (1.0 - 1.0 / comp_ratio) # 0.4375

        Nx_m6 = 200
        bcs_m6 = DomainBoundaries(
            1;
            faces = (
                SupersonicInflowBoundary(rho2, (u2,), p2; dim = 1, n_comp = 1),
                ExtrapolationOutflowBoundary(),
            ),
        )
        sim_m6 = Simulation(
            ;
            dim = 1,
            n_comp = 1,
            N = Nx_m6,
            bcs = bcs_m6,
            mu_visc = 0.0,
            compressible = true,
            compressible_scheme = :vectorial,
            gamma = gam,
            tau_v = 0.502,
            shock_sensor = true,
        )
        init_fields!(
            sim_m6;
            rho = x -> x[1] <= 30.0 ? rho2 : rho1,
            u = x -> (x[1] <= 30.0 ? u2 : 0.0,),
            p = x -> x[1] <= 30.0 ? p2 : p1,
        )
        run_simulation!(sim_m6; nsteps = 160)
        @test sim_m6.work.floor_hits[1] == 0

        hm6 = sim_m6.grid.halo
        post_sl = (hm6 + 40):(hm6 + 90)
        ahead_sl = (hm6 + 150):(hm6 + 190)
        rho_post = sum(sim_m6.state.fields.rho[post_sl]) / length(post_sl)
        p_post = sum(sim_m6.state.fields.p[post_sl]) / length(post_sl)
        u_post = sum(sim_m6.state.fields.u[post_sl, 1]) / length(post_sl)
        rho_ahead = sum(sim_m6.state.fields.rho[ahead_sl]) / length(ahead_sl)
        @test abs(rho_ahead - rho1) < 1.0e-10
        @test abs(rho_post - rho2) / rho2 < 0.02
        @test abs(p_post - p2) / p2 < 0.02
        @test abs(u_post - u2) / u2 < 0.02
    end

    @testset "Super-Lattice Boris Alfven Dispersion (v_A_raw = 1.2 > 1.0)" begin
        rho0 = 1.0
        B0x = 1.2
        cA = 0.45
        mu0_v = 1.0
        p0_alf = 0.02
        vA_raw = B0x / sqrt(mu0_v * rho0)
        vA_boris = (vA_raw * cA) / sqrt(vA_raw * vA_raw + cA * cA)
        amp = 2.0e-3
        b_eig = -(sqrt(mu0_v * rho0) * vA_raw / vA_boris) * amp

        function run_boris_alf(N_alf::Int)
            sim = Simulation(
                ;
                dim = 1,
                n_comp = 3,
                N = N_alf,
                bounds = ((0.0, 1.0),),
                mhd = true,
                field_splitting = UniformBackgroundField((B0x, 0.0, 0.0)),
                mu0 = mu0_v,
                tau_g = 0.5005,
                mu_visc = 0.0,
                compressible = true,
                compressible_scheme = :vectorial,
                boris_cA = cA,
                tau_v = 0.5005,
                gamma = 5.0 / 3.0,
                shock_sensor = false,
            )
            init_fields!(
                sim;
                rho = rho0,
                u = x -> (0.0, amp * cos(2.0 * pi * x[1]), 0.0),
                p = p0_alf,
                B = x -> (0.0, b_eig * cos(2.0 * pi * x[1]), 0.0),
            )
            run_simulation!(sim; nsteps = N_alf) # t_phys = 1.0 since dx = 1/N_alf
            @test sim.work.floor_hits[1] == 0

            h = sim.grid.halo
            ir = (h + 1):(h + N_alf)
            xs = [cell_coord(sim.grid, 1, ix - h) for ix in ir]
            uy_num = sim.state.fields.u[ir, 2]
            c1 = sum(uy_num[j] * cos(2.0 * pi * xs[j]) for j in 1:N_alf) * (2.0 / N_alf)
            s1 = sum(uy_num[j] * sin(2.0 * pi * xs[j]) for j in 1:N_alf) * (2.0 / N_alf)
            phase_measured = mod(atan(s1, c1), 2.0 * pi)
            vA_measured = phase_measured / (2.0 * pi * 1.0)
            uy_exact = [amp * cos(2.0 * pi * (x - vA_boris * 1.0)) for x in xs]
            rel_l2 = sqrt(sum(abs2, uy_num .- uy_exact) / sum(abs2, uy_exact))
            p_drift = maximum(abs, sim.state.fields.p[ir] .- p0_alf) / p0_alf
            return (rel_l2 = rel_l2, vA_measured = vA_measured, p_drift = p_drift)
        end

        res64 = run_boris_alf(64)
        res128 = run_boris_alf(128)
        @test abs(res128.vA_measured - vA_boris) / vA_boris < 0.02
        @test res128.rel_l2 < 0.03
        @test log(res64.rel_l2 / res128.rel_l2) / log(2.0) >= 1.8
        @test res128.p_drift < 5.0e-4
    end

    @testset "2D & 3D Strong-Dipole Hydrostatic Balance (B_surf = 1.5)" begin
        # 2D LineDipole2D + CylinderObstacle at rest
        r_cyl = 0.25
        dip2 = LineDipole2D((0.0, 1.5 * r_cyl * r_cyl), (0.0, 0.0); r_min = 0.1)
        obs2 = CylinderObstacle((0.0, 0.0), r_cyl; magnetic_bc = :insulating, thermal_bc = :adiabatic)
        sim2 = Simulation(
            ;
            dim = 2,
            n_comp = 2,
            N = (32, 32),
            bounds = ((-1.0, 1.0), (-1.0, 1.0)),
            mhd = true,
            field_splitting = dip2,
            obstacles = obs2,
            tau_g = 0.55,
            mu_visc = 0.0,
            compressible = true,
            compressible_scheme = :vectorial,
            boris_cA = 0.35,
            gamma = 5.0 / 3.0,
            glm = true,
            shock_sensor = false,
        )
        init_fields!(sim2; rho = 1.0, u = (0.0, 0.0), p = 0.05, B = (0.0, 0.0))
        run_simulation!(sim2; nsteps = 40)
        @test sim2.work.floor_hits[1] == 0
        ir2 = interior_ranges(sim2.grid)
        @test maximum(abs, sim2.state.fields.u[ir2..., :]) < 1.0e-13
        @test maximum(abs, compute_obstacle_force(sim2)) < 1.0e-12

        # 3D DipoleField + SphereObstacle at rest (polar B_surf = 1.5)
        r_sph = 0.28
        dip3 = DipoleField((0.0, 0.0, 0.5 * 1.5 * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.1)
        obs3 = SphereObstacle((0.0, 0.0, 0.0), r_sph; magnetic_bc = :insulating, thermal_bc = :adiabatic)
        sim3 = Simulation(
            ;
            dim = 3,
            n_comp = 3,
            N = (20, 20, 20),
            bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true,
            field_splitting = dip3,
            obstacles = obs3,
            tau_g = 0.55,
            mu_visc = 0.0,
            compressible = true,
            compressible_scheme = :vectorial,
            boris_cA = 0.25,
            gamma = 5.0 / 3.0,
            glm = true,
            shock_sensor = false,
        )
        init_fields!(sim3; rho = 1.0, u = (0.0, 0.0, 0.0), p = 0.05, B = (0.0, 0.0, 0.0))
        run_simulation!(sim3; nsteps = 30)
        @test sim3.work.floor_hits[1] == 0
        ir3 = interior_ranges(sim3.grid)
        @test maximum(abs, sim3.state.fields.u[ir3..., :]) < 1.0e-13
        @test maximum(abs, compute_obstacle_force(sim3)) < 1.0e-12
    end

    @testset "2D2C M_inf = 8.0, M_A = 8.0 & 3D3C M_inf = 6.0, M_A = 8.0 Magnetized Bow Shocks" begin
        # 2D2C M_inf = 8.0, M_A = 8.0 magnetized dipole vs unmagnetized cylinder
        run_bow_2d(use_dipole::Bool) = begin
            rho_in = 1.0
            u_inf = 0.24
            u_in = (u_inf, 0.0)
            c_s = 0.03
            gam = 5.0 / 3.0
            p_in = rho_in * c_s * c_s / gam
            b_imf = use_dipole ? 0.03 : 0.0
            B_in = (0.0, b_imf)
            r_cyl = 0.25
            dx = 4.2 / 84
            D_lat = 2.0 * r_cyl / dx
            mu_lat = u_inf * D_lat / 80.0
            tau_g = 0.5 + 3.0 * (u_inf * D_lat / 80.0)
            bg = use_dipole ? LineDipole2D((0.0, -0.6 * r_cyl^2), (0.0, 0.0); r_min = 0.1) : NoBackgroundField()
            obs = CylinderObstacle((0.0, 0.0), r_cyl; magnetic_bc = :insulating, thermal_bc = :adiabatic)
            bcs = DomainBoundaries(
                2;
                faces = (
                    SupersonicInflowBoundary(rho_in, u_in, p_in; B_in = B_in, dim = 2, n_comp = 2),
                    ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1),
                    ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1),
                    ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1),
                ),
            )
            sim = Simulation(
                ;
                dim = 2,
                n_comp = 2,
                N = (84, 60),
                bounds = ((-2.0, 2.2), (-1.5, 1.5)),
                bcs = bcs,
                obstacles = obs,
                mhd = true,
                field_splitting = bg,
                tau_g = tau_g,
                constant_transport = true,
                mu_visc = mu_lat,
                compressible = true,
                compressible_scheme = :vectorial,
                boris_cA = 0.35,
                tau_v = 0.505,
                gamma = gam,
                glm = true,
                shock_sensor = true,
            )
            r_cav = use_dipole ? 0.65 : r_cyl
            init_fields!(
                sim;
                rho = rho_in,
                u = x -> begin
                    r = hypot(x[1], x[2])
                    s = use_dipole ?
                        clamp((r - r_cyl) / (r_cav - r_cyl), 0.0, 1.0)^2 :
                        clamp(1.0 - r_cyl^2 / max(r^2, r_cyl^2), 0.0, 1.0)
                    return (u_inf * s, 0.0)
                end,
                p = p_in,
                B = x -> begin
                    r = hypot(x[1], x[2])
                    s = use_dipole ? clamp((r - r_cyl) / (r_cav - r_cyl), 0.0, 1.0)^2 : 0.0
                    return (0.0, b_imf * s)
                end,
            )
            run_simulation!(sim; nsteps = 260)
            sim
        end
        sim2_dip = run_bow_2d(true)
        sim2_unm = run_bow_2d(false)
        @test sim2_dip.work.floor_hits[1] == 0
        @test sim2_unm.work.floor_hits[1] == 0
        ir2 = interior_ranges(sim2_dip.grid)
        fluid2 = [!sim2_dip.obstacles.solid_mask[ix, iy] for ix in ir2[1], iy in ir2[2]]
        rho2_d = sim2_dip.state.fields.rho[ir2...][fluid2]
        p2_d = sim2_dip.state.fields.p[ir2...][fluid2]
        p_in_2d = 1.0 * 0.03^2 / (5.0 / 3.0)
        @test all(isfinite, rho2_d) && all(>(0.0), rho2_d)
        @test all(isfinite, p2_d) && all(>(0.0), p2_d)
        @test maximum(rho2_d) > 3.0
        @test maximum(p2_d) / p_in_2d > 40.0

        # Measure stagnation-line bow-shock front (leftmost fluid x with rho > 1.5)
        function _shock_x_2d(sim)
            ir = interior_ranges(sim.grid)
            h = sim.grid.halo
            j_mid = first(ir[2]) + div(length(ir[2]), 2)
            for ix in ir[1]
                sim.obstacles.solid_mask[ix, j_mid] && break
                sim.state.fields.rho[ix, j_mid] > 1.5 && return cell_coord(sim.grid, 1, ix - h)
            end
            return Inf
        end
        x_sh_dip2 = _shock_x_2d(sim2_dip)
        x_sh_unm2 = _shock_x_2d(sim2_unm)
        @test isfinite(x_sh_dip2) && isfinite(x_sh_unm2)
        @test x_sh_dip2 < x_sh_unm2 - 0.1
        F2_dip = compute_obstacle_force(sim2_dip)
        F2_unm = compute_obstacle_force(sim2_unm)
        @test F2_dip[1] > F2_unm[1]

        # 3D3C M_inf = 6.0, M_A = 8.0 magnetized dipole vs unmagnetized sphere
        run_bow_3d(use_dipole::Bool) = begin
            rho_in = 1.0
            u_inf = 0.18
            u_in = (u_inf, 0.0, 0.0)
            c_s = 0.03
            gam = 5.0 / 3.0
            p_in = rho_in * c_s * c_s / gam
            b_imf = use_dipole ? 0.0225 : 0.0
            B_in = (0.0, 0.0, b_imf)
            r_sph = 0.28
            dx = 3.3 / 44
            D_lat = 2.0 * r_sph / dx
            mu_lat = u_inf * D_lat / 60.0
            tau_g = 0.5 + 4.0 * (u_inf * D_lat / 60.0)
            bg = use_dipole ? DipoleField((0.0, 0.0, -0.65 * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.1) : NoBackgroundField()
            obs = SphereObstacle((0.0, 0.0, 0.0), r_sph; magnetic_bc = :insulating, thermal_bc = :adiabatic)
            bcs = DomainBoundaries(
                3;
                faces = (
                    SupersonicInflowBoundary(rho_in, u_in, p_in; B_in = B_in, dim = 3, n_comp = 3),
                    ExtrapolationOutflowBoundary(; sponge_width = 3, sigma_sponge = 0.1),
                    ExtrapolationOutflowBoundary(; sponge_width = 3, sigma_sponge = 0.1),
                    ExtrapolationOutflowBoundary(; sponge_width = 3, sigma_sponge = 0.1),
                    ExtrapolationOutflowBoundary(; sponge_width = 3, sigma_sponge = 0.1),
                    ExtrapolationOutflowBoundary(; sponge_width = 3, sigma_sponge = 0.1),
                ),
            )
            sim = Simulation(
                ;
                dim = 3,
                n_comp = 3,
                N = (44, 32, 32),
                bounds = ((-1.5, 1.8), (-1.2, 1.2), (-1.2, 1.2)),
                bcs = bcs,
                obstacles = obs,
                mhd = true,
                field_splitting = bg,
                tau_g = tau_g,
                constant_transport = true,
                mu_visc = mu_lat,
                compressible = true,
                compressible_scheme = :vectorial,
                boris_cA = 0.25,
                tau_v = 0.505,
                gamma = gam,
                glm = true,
                shock_sensor = true,
            )
            r_cav = use_dipole ? 0.9 : r_sph
            init_fields!(
                sim;
                rho = rho_in,
                u = x -> begin
                    r = hypot(x[1], x[2], x[3])
                    s = use_dipole ?
                        clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2 :
                        clamp(1.0 - r_sph^3 / max(r^3, r_sph^3), 0.0, 1.0)
                    return (u_inf * s, 0.0, 0.0)
                end,
                p = p_in,
                B = x -> begin
                    r = hypot(x[1], x[2], x[3])
                    s = use_dipole ? clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2 : 0.0
                    return (0.0, 0.0, b_imf * s)
                end,
            )
            run_simulation!(sim; nsteps = 180)
            sim
        end
        sim3_dip = run_bow_3d(true)
        sim3_unm = run_bow_3d(false)
        @test sim3_dip.work.floor_hits[1] == 0
        @test sim3_unm.work.floor_hits[1] == 0
        ir3 = interior_ranges(sim3_dip.grid)
        fluid3 = [!sim3_dip.obstacles.solid_mask[ix, iy, iz] for ix in ir3[1], iy in ir3[2], iz in ir3[3]]
        rho3_d = sim3_dip.state.fields.rho[ir3...][fluid3]
        p3_d = sim3_dip.state.fields.p[ir3...][fluid3]
        p_in_3d = 1.0 * 0.03^2 / (5.0 / 3.0)
        @test all(isfinite, rho3_d) && all(>(0.0), rho3_d)
        @test all(isfinite, p3_d) && all(>(0.0), p3_d)
        @test maximum(rho3_d) > 2.1
        @test maximum(p3_d) / p_in_3d > 25.0

        function _shock_x_3d(sim)
            ir = interior_ranges(sim.grid)
            h = sim.grid.halo
            j_mid = first(ir[2]) + div(length(ir[2]), 2)
            k_mid = first(ir[3]) + div(length(ir[3]), 2)
            for ix in ir[1]
                sim.obstacles.solid_mask[ix, j_mid, k_mid] && break
                sim.state.fields.rho[ix, j_mid, k_mid] > 1.5 && return cell_coord(sim.grid, 1, ix - h)
            end
            return Inf
        end
        x_sh_dip3 = _shock_x_3d(sim3_dip)
        x_sh_unm3 = _shock_x_3d(sim3_unm)
        @test isfinite(x_sh_dip3) && isfinite(x_sh_unm3)
        @test x_sh_dip3 < x_sh_unm3 - 0.1
        F3_dip = compute_obstacle_force(sim3_dip)
        F3_unm = compute_obstacle_force(sim3_unm)
        @test F3_dip[1] > F3_unm[1]
    end

    @testset "CPU vs KA, SimulatedMPIComm & Checkpoint Parity" begin
        build_3d_parity(use_ka::Bool; comm = nothing, procs = nothing) = begin
            r_sph = 0.25
            r_cav = 0.55
            obs = SphereObstacle((0.0, 0.0, 0.0), r_sph; magnetic_bc = :insulating, thermal_bc = :adiabatic)
            bg = DipoleField((0.0, 0.0, -0.3 * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.1)
            bcs = DomainBoundaries(
                3;
                faces = (
                    SupersonicInflowBoundary(1.0, (0.16, 0.0, 0.0), 0.002; B_in = (0.0, 0.0, 0.02), dim = 3, n_comp = 3),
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
                N = (16, 12, 12),
                bounds = ((-1.0, 1.0), (-0.75, 0.75), (-0.75, 0.75)),
                bcs = bcs,
                obstacles = obs,
                mhd = true,
                field_splitting = bg,
                tau_g = 0.54,
                mu_visc = 0.002,
                compressible = true,
                compressible_scheme = :vectorial,
                boris_cA = 0.25,
                gamma = 5.0 / 3.0,
                glm = true,
                shock_sensor = true,
                use_ka_on_cpu = use_ka,
                comm = comm,
                procs = procs,
            )
            init_fields!(
                sim;
                rho = x -> 1.0 + 0.02 * sin(pi * x[1]),
                u = x -> begin
                    r = hypot(x[1], x[2], x[3])
                    s = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
                    return (0.16 * s, 0.01 * s * cos(pi * x[2]), -0.01 * s * sin(pi * x[3]))
                end,
                p = 0.002,
                B = (0.0, 0.0, 0.02),
            )
            sim
        end

        s_cpu = build_3d_parity(false)
        s_ka = build_3d_parity(true)
        run_simulation!(s_cpu; nsteps = 8)
        run_simulation!(s_ka; nsteps = 8)
        @test s_cpu.work.floor_hits[1] == 0
        @test s_ka.work.floor_hits[1] == 0
        ir = interior_ranges(s_cpu.grid)
        @test maximum(abs, s_cpu.state.fields.rho[ir...] .- s_ka.state.fields.rho[ir...]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.u[ir..., :] .- s_ka.state.fields.u[ir..., :]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.p[ir...] .- s_ka.state.fields.p[ir...]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.B[ir..., :] .- s_ka.state.fields.B[ir..., :]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.psi[ir...] .- s_ka.state.fields.psi[ir...]) <= 1.0e-13
        F_cpu = compute_obstacle_force(s_cpu)
        T_cpu = compute_obstacle_torque(s_cpu)
        @test maximum(abs, F_cpu .- compute_obstacle_force(s_ka)) <= 1.0e-13
        @test maximum(abs, T_cpu .- compute_obstacle_torque(s_ka)) <= 1.0e-13

        # SimulatedMPIComm 2-rank and 4-rank parity vs s_cpu
        for procs in ((2, 1, 1), (2, 2, 1))
            comms = LingXiaoLBM.make_simulated_comms(prod(procs))
            res = LingXiaoLBM.run_simulated_ranks(
                c -> begin
                    s = build_3d_parity(false; comm = c, procs = procs)
                    run_simulation!(s; nsteps = 8)
                    f_loc = compute_obstacle_force(s)
                    t_loc = compute_obstacle_torque(s)
                    return (s, f_loc, t_loc)
                end,
                comms,
            )
            for (s, f_loc, t_loc) in res
                part = s.dist.partition
                lir = interior_ranges(s.grid)
                gx = part.global_ranges[1] .+ s_cpu.grid.halo
                gy = part.global_ranges[2] .+ s_cpu.grid.halo
                gz = part.global_ranges[3] .+ s_cpu.grid.halo
                @test maximum(abs, s.state.fields.rho[lir...] .- s_cpu.state.fields.rho[gx, gy, gz]) <= 1.0e-13
                @test maximum(abs, s.state.fields.u[lir..., :] .- s_cpu.state.fields.u[gx, gy, gz, :]) <= 1.0e-13
                @test maximum(abs, s.state.fields.B[lir..., :] .- s_cpu.state.fields.B[gx, gy, gz, :]) <= 1.0e-13
                @test maximum(abs, f_loc .- F_cpu) <= 1.0e-13
                @test maximum(abs, t_loc .- T_cpu) <= 1.0e-13
            end
        end

        # Checkpoint save / load exact restart parity
        s_cont = build_3d_parity(false)
        s_half = build_3d_parity(false)
        run_simulation!(s_cont; nsteps = 10)
        run_simulation!(s_half; nsteps = 5)
        ckpt_path = tempname() * ".jld2"
        save_checkpoint(s_half, ckpt_path)
        try
            s_reloaded = load_checkpoint(ckpt_path)
            @test s_reloaded.state.f isa LingXiaoLBM.Distributions.MagneticPopulationBuffer
            run_simulation!(s_reloaded; nsteps = 5)
            @test maximum(abs, s_reloaded.state.fields.rho[ir...] .- s_cont.state.fields.rho[ir...]) <= 1.0e-15
            @test maximum(abs, s_reloaded.state.fields.u[ir..., :] .- s_cont.state.fields.u[ir..., :]) <= 1.0e-15
            @test maximum(abs, s_reloaded.state.fields.B[ir..., :] .- s_cont.state.fields.B[ir..., :]) <= 1.0e-15
        finally
            isfile(ckpt_path) && rm(ckpt_path; force = true)
        end
    end

    @testset "1D2C Ohmic Heating Conservation & Anisotropic-Free Shear / Acoustic Damping" begin
        # 1D2C Ohmic heating with mu_visc = 0.0 (kappa_base == 0, gate_en == 0 must not zero s_res)
        sim_ohm = Simulation(
            ;
            dim = 1,
            n_comp = 2,
            N = 64,
            mhd = true,
            tau_g = 0.62,
            mu_visc = 0.0,
            compressible = true,
            compressible_scheme = :vectorial,
            tau_v = 0.502,
            gamma = 5.0 / 3.0,
            shock_sensor = false,
            glm = false,
        )
        init_fields!(
            sim_ohm;
            rho = 1.0,
            u = (0.0, 0.0),
            p = 0.05,
            B = x -> (0.0, 0.12 * sin(2.0 * pi * x[1] / 64.0)),
        )
        e_int0 = compute_internal_energy(sim_ohm)
        e_mag0 = compute_magnetic_energy(sim_ohm)
        e_tot0 = compute_total_energy(sim_ohm)
        run_simulation!(sim_ohm; nsteps = 200)
        @test sim_ohm.work.floor_hits[1] == 0
        @test abs(compute_total_energy(sim_ohm) - e_tot0) / e_tot0 < 1.0e-12
        de_int = compute_internal_energy(sim_ohm) - e_int0
        de_mag_loss = e_mag0 - compute_magnetic_energy(sim_ohm)
        @test de_mag_loss > 1.0e-4
        @test abs(de_int - de_mag_loss) / de_mag_loss < 0.03

        # 2D2C small-mu_visc shear wave isotropy when 0.5 + mu_visc/cs2 < tau_v
        run_shear_2d(along_x::Bool) = begin
            Ng = 32
            mu_s = 0.002
            sim_sh = Simulation(
                ;
                dim = 2,
                n_comp = 2,
                N = (Ng, Ng),
                mhd = false,
                mu_visc = mu_s,
                compressible = true,
                compressible_scheme = :vectorial,
                tau_v = 0.53,
                gamma = 1.4,
                shock_sensor = false,
            )
            init_fields!(
                sim_sh;
                rho = 1.0,
                u = x -> along_x ? (0.0, 1.0e-3 * sin(4.0 * pi * x[1] / Ng)) : (1.0e-3 * sin(4.0 * pi * x[2] / Ng), 0.0),
                p = 0.08,
            )
            ir_sh = interior_ranges(sim_sh.grid)
            k_sh = 4.0 * pi / Ng
            _shear_amp() = begin
                if along_x
                    row = [sim_sh.state.fields.u[ix, first(ir_sh[2]), 2] for ix in ir_sh[1]]
                    s_mode = sum(row[j] * sin(k_sh * cell_coord(sim_sh.grid, 1, j)) for j in 1:Ng) * (2.0 / Ng)
                    c_mode = sum(row[j] * cos(k_sh * cell_coord(sim_sh.grid, 1, j)) for j in 1:Ng) * (2.0 / Ng)
                    hypot(s_mode, c_mode)
                else
                    col = [sim_sh.state.fields.u[first(ir_sh[1]), iy, 1] for iy in ir_sh[2]]
                    s_mode = sum(col[j] * sin(k_sh * cell_coord(sim_sh.grid, 2, j)) for j in 1:Ng) * (2.0 / Ng)
                    c_mode = sum(col[j] * cos(k_sh * cell_coord(sim_sh.grid, 2, j)) for j in 1:Ng) * (2.0 / Ng)
                    hypot(s_mode, c_mode)
                end
            end
            run_simulation!(sim_sh; nsteps = 200)
            a_early = _shear_amp()
            run_simulation!(sim_sh; nsteps = 400)
            @test sim_sh.work.floor_hits[1] == 0
            a_late = _shear_amp()
            (a_early, a_late)
        end
        amp_sx0, amp_sx1 = run_shear_2d(true)
        amp_sy0, amp_sy1 = run_shear_2d(false)
        @test abs(amp_sx1 - amp_sy1) / amp_sx1 < 1.0e-10
        nu_measured = -log(amp_sx1 / amp_sx0) / ((4.0 * pi / 32)^2 * 400)
        @test abs(nu_measured - 0.002) / 0.002 < 0.03

        # 1D1C high-sound-speed viscous + bulk + Kirchhoff thermal acoustic damping (compensated d_t p & d_t F_E)
        N_ac = 64
        c_sound = 0.72
        gam_ac = 1.4
        p0_ac = c_sound^2 / gam_ac
        mu_ac = 0.015
        zeta_ac = 0.01
        pr_ac = 0.71
        eps_ac = 1.0e-4
        sim_ac = Simulation(
            ;
            dim = 1,
            n_comp = 1,
            N = N_ac,
            mhd = false,
            mu_visc = mu_ac,
            zeta_visc = zeta_ac,
            prandtl = pr_ac,
            compressible = true,
            compressible_scheme = :vectorial,
            tau_v = 0.502,
            gamma = gam_ac,
            shock_sensor = false,
        )
        k_ac = 2.0 * pi / N_ac
        init_fields!(
            sim_ac;
            rho = x -> 1.0 + eps_ac * cos(k_ac * x[1]),
            u = x -> (0.0,),
            p = x -> p0_ac * (1.0 + gam_ac * eps_ac * cos(k_ac * x[1])),
        )
        h_ac = sim_ac.grid.halo
        ir_ac = (h_ac + 1):(h_ac + N_ac)
        _ac_amp(s) = begin
            dr = s.state.fields.rho[ir_ac] .- 1.0
            du = s.state.fields.u[ir_ac, 1] ./ c_sound
            sqrt(sum(abs2, dr) / N_ac + sum(abs2, du) / N_ac)
        end
        run_simulation!(sim_ac; nsteps = 40)
        A0_ac = _ac_amp(sim_ac)
        run_simulation!(sim_ac; nsteps = 600)
        @test sim_ac.work.floor_hits[1] == 0
        A1_ac = _ac_amp(sim_ac)
        alpha_num = -log(A1_ac / A0_ac) / 600.0
        alpha_ex = 0.5 * ((4.0 / 3.0) * mu_ac + zeta_ac + (gam_ac - 1.0) * mu_ac / pr_ac) * k_ac^2
        @test abs(alpha_num - alpha_ex) / alpha_ex < 0.06
    end

    @testset "Galilean U0 Hydro Advection, Domain BCs & Body Force" begin
        # 2D2C U0 = (1, 0) Ma = 2.5 supersonic hydrodynamic density pulse advection
        Ng_x, Ng_y = 64, 16
        a0_g = 0.36
        p0_g = a0_g^2 / 1.4
        u0_g = (0.9, 0.0) # u_tilde = (-0.10, 0.0), Ma = 2.5
        sim_u0 = Simulation(
            ;
            dim = 2,
            n_comp = 2,
            N = (Ng_x, Ng_y),
            bounds = ((0.0, 1.0), (0.0, 0.25)),
            mhd = false,
            mu_visc = 0.0,
            compressible = true,
            compressible_scheme = :vectorial,
            tau_v = 0.5005,
            gamma = 1.4,
            shock_sensor = false,
            U0 = (1, 0),
        )
        init_fields!(
            sim_u0;
            rho = x -> 1.0 + 0.05 * sin(2.0 * pi * x[1]),
            u = u0_g,
            p = p0_g,
        )
        run_simulation!(sim_u0; nsteps = 64)
        @test sim_u0.work.floor_hits[1] == 0
        ir_u0 = interior_ranges(sim_u0.grid)
        h_u0 = sim_u0.grid.halo
        rho_exact_u0 = [
            1.0 + 0.05 * sin(2.0 * pi * (cell_coord(sim_u0.grid, 1, ix - h_u0) - 0.9))
                for ix in ir_u0[1], _ in ir_u0[2]
        ]
        err_u0 = sqrt(sum(abs2, sim_u0.state.fields.rho[ir_u0...] .- rho_exact_u0) / sum(abs2, rho_exact_u0))
        @test err_u0 < 0.02

        # 2D2C BounceBack + FreeSlip + ConstantBodyForce Poiseuille half-channel
        Nx_p, Ny_p = 8, 12
        mu_p = 0.05
        F_p = 1.0e-5
        bcs_p = DomainBoundaries(
            2;
            faces = (
                PeriodicBoundary(),
                PeriodicBoundary(),
                BounceBackBoundary((0.0, 0.0)),
                FreeSlipBoundary(),
            ),
        )
        sim_pois = Simulation(
            ;
            dim = 2,
            n_comp = 2,
            N = (Nx_p, Ny_p),
            bcs = bcs_p,
            forcing = ConstantBodyForce((F_p, 0.0)),
            mhd = false,
            mu_visc = mu_p,
            compressible = true,
            compressible_scheme = :vectorial,
            tau_v = 0.505,
            gamma = 1.4,
            shock_sensor = false,
        )
        u_ana_p(y) = (F_p / (2.0 * mu_p)) * y * (2.0 * Ny_p - y)
        init_fields!(sim_pois; rho = 1.0, u = x -> (0.8 * u_ana_p(x[2]), 0.0), p = 0.05)
        run_simulation!(sim_pois; nsteps = 5000)
        @test sim_pois.work.floor_hits[1] == 0
        h_p = sim_pois.grid.halo
        u_num_p = [sim_pois.state.fields.u[h_p + 4, h_p + iy, 1] for iy in 1:Ny_p]
        u_ref_p = [u_ana_p(iy - 0.5) for iy in 1:Ny_p]
        @test sqrt(sum(abs2, u_num_p .- u_ref_p) / sum(abs2, u_ref_p)) < 0.02

        # 2D2C ThermalWallBoundary(:adiabatic; u_wall = (0.12, 0.0)) net viscous work heating
        bcs_ad = DomainBoundaries(
            2;
            faces = (
                PeriodicBoundary(),
                PeriodicBoundary(),
                ThermalWallBoundary(:adiabatic, 1.0; dim = 2, n_comp = 2, u_wall = (0.0, 0.0)),
                ThermalWallBoundary(:adiabatic, 1.0; dim = 2, n_comp = 2, u_wall = (0.12, 0.0)),
            ),
        )
        sim_ad = Simulation(
            ;
            dim = 2,
            n_comp = 2,
            N = (8, 16),
            bcs = bcs_ad,
            mhd = false,
            mu_visc = 0.04,
            compressible = true,
            compressible_scheme = :vectorial,
            tau_v = 0.505,
            gamma = 1.4,
            shock_sensor = false,
        )
        init_fields!(sim_ad; rho = 1.0, u = (0.0, 0.0), p = 0.04)
        e0_ad = compute_total_energy(sim_ad)
        run_simulation!(sim_ad; nsteps = 400)
        @test sim_ad.work.floor_hits[1] == 0
        @test compute_total_energy(sim_ad) > e0_ad + 1.0e-3

        # 2D2C RegularizedInflow + RegularizedOutflow + FreeSlip duct (corners updated clean)
        bcs_reg = DomainBoundaries(
            2;
            faces = (
                RegularizedInflowBoundary(x -> (0.08, 0.0)),
                RegularizedOutflowBoundary(; rho_out = 1.0),
                FreeSlipBoundary(),
                FreeSlipBoundary(),
            ),
        )
        sim_reg = Simulation(
            ;
            dim = 2,
            n_comp = 2,
            N = (20, 12),
            bcs = bcs_reg,
            mhd = false,
            mu_visc = 0.01,
            compressible = true,
            compressible_scheme = :vectorial,
            tau_v = 0.505,
            gamma = 1.4,
            shock_sensor = false,
        )
        init_fields!(sim_reg; rho = 1.0, u = (0.08, 0.0), p = 0.05)
        run_simulation!(sim_reg; nsteps = 80)
        @test sim_reg.work.floor_hits[1] == 0
        ir_r = interior_ranges(sim_reg.grid)
        @test all(isfinite, sim_reg.state.fields.rho[ir_r...])
        @test all(isfinite, sim_reg.state.fields.p[ir_r...])
        @test abs(maximum(sim_reg.state.fields.u[ir_r..., 1]) - 0.08) < 1.0e-3
    end
end
