using Test
using IonosphereElectrodynamics: IonosphereElectrodynamics,
    AuroralConductance, CustomConductance, IonosphereConfig, UniformConductance,
    eval_ionosphere_u_exb, ionosphere_field_view, solve_ionosphere!
using KernelAbstractions: CPU
using LinearAlgebra: norm
using LingXiaoLBM
using LingXiaoLBM.Bouzidi: apply_obstacle_magnetic_bcs!
using StaticArrays

@testset "Stage 3b: 2D Spherical Ionospheric Potential Solver & M-I Coupling" begin
    @testset "Option Validation" begin
        @test_throws ArgumentError IonosphereConfig(; n_theta_hem = 4)
        @test_throws ArgumentError IonosphereConfig(; n_phi = 6)
        @test_throws ArgumentError IonosphereConfig(; n_phi = 9)
        @test_throws ArgumentError UniformConductance(0.0)
        @test_throws ArgumentError UniformConductance(-2.0)
        @test_throws ArgumentError IonosphereConfig(; couple_every = 0)
        @test_throws ArgumentError IonosphereConfig(; u_max = 0.0)
        @test_throws ArgumentError IonosphereConfig(; r_iono = -0.1)

        iono = IonosphereConfig(; n_theta_hem = 9, n_phi = 32, conductance = UniformConductance(5.0, 0.0))
        dip3 = DipoleField((0.0, 0.0, -0.3 * 0.25^3), (0.0, 0.0, 0.0); r_min = 0.1)
        sph_res = SphereObstacle((0.0, 0.0, 0.0), 0.25; hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.02)
        sph_ns = SphereObstacle((0.0, 0.0, 0.0), 0.25; hydro_bc = :no_slip)

        # Requires 3D3C vectorial MHD + DipoleField + :magnetosphere_inner SphereObstacle
        @test_throws ArgumentError Simulation(
            ;
            dim = 2, n_comp = 2, N = (12, 12), bounds = ((-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, compressible = true, compressible_scheme = :vectorial, ionosphere = iono,
        )
        @test_throws ArgumentError Simulation(
            ;
            dim = 3, n_comp = 3, N = (12, 12, 12), bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, compressible = true, compressible_scheme = :vectorial,
            obstacles = sph_res, ionosphere = iono, # missing DipoleField
        )
        @test_throws ArgumentError Simulation(
            ;
            dim = 3, n_comp = 3, N = (12, 12, 12), bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, compressible = true, compressible_scheme = :vectorial,
            field_splitting = dip3, obstacles = sph_ns, ionosphere = iono, # no :magnetosphere_inner
        )
        @test_throws ArgumentError AuroralConductance(UniformConductance(5.0); sigma_P_max = -1.0)
        @test_throws ArgumentError AuroralConductance(UniformConductance(5.0); hall_ratio = -1.0)
        @test_throws ArgumentError AuroralConductance(UniformConductance(5.0); fac_scale = 0.0)
        @test_throws ArgumentError IonosphereConfig(; omega_corot = [0.0, 0.0])

        # Invalid dipole / obstacle geometry combinations (zero dipole moment, off-center, rotating, r_fac <= r_min)
        @test_throws ArgumentError Simulation(
            ;
            dim = 3, n_comp = 3, N = (12, 12, 12), bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, compressible = true, compressible_scheme = :vectorial,
            field_splitting = DipoleField((0.0, 0.0, 0.0), (0.0, 0.0, 0.0); r_min = 0.08),
            obstacles = sph_res, ionosphere = iono,
        )
        @test_throws ArgumentError Simulation(
            ;
            dim = 3, n_comp = 3, N = (12, 12, 12), bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, compressible = true, compressible_scheme = :vectorial,
            field_splitting = DipoleField((0.0, 0.0, -0.05), (0.1, 0.0, 0.0); r_min = 0.08),
            obstacles = sph_res, ionosphere = iono,
        )
        @test_throws ArgumentError Simulation(
            ;
            dim = 3, n_comp = 3, N = (12, 12, 12), bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, compressible = true, compressible_scheme = :vectorial,
            field_splitting = dip3,
            obstacles = SphereObstacle((0.0, 0.0, 0.0), 0.25; hydro_bc = :magnetosphere_inner, omega = (0.0, 0.0, 0.01)),
            ionosphere = iono,
        )
        @test_throws ArgumentError Simulation(
            ;
            dim = 3, n_comp = 3, N = (12, 12, 12), bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, compressible = true, compressible_scheme = :vectorial,
            field_splitting = DipoleField((0.0, 0.0, -0.05), (0.0, 0.0, 0.0); r_min = 0.45),
            obstacles = sph_res,
            ionosphere = IonosphereConfig(; r_iono = 0.125, r_fac = 0.4, r_ib = 0.25, n_theta_hem = 7, n_phi = 24),
        )

        sim_no_iono = Simulation(; dim = 1, n_comp = 1, N = 8)
        @test_throws ArgumentError cross_polar_cap_potential(sim_no_iono)
    end

    @testset "2D Spherical Elliptic Solver: 2nd-Order Convergence, Hall Tensor & 0 B Solve" begin
        # 1. Exact MMS on polar-cap Dirichlet domain [0, th_max]:
        #    Phi(th, ph) = sin(th)^2 * sin(pi * th / th_max) * sin(ph)
        R_I = 1.0
        sig_P = 3.5
        lat_bnd = 30.0
        th_max = deg2rad(90.0 - lat_bnd)
        phi_mms(th, ph) = begin
            a = th <= 0.5 * pi ? th : pi - th
            a >= th_max ? 0.0 : sin(a)^2 * sin(pi * a / th_max) * sin(ph)
        end
        function jr_mms(th, ph, sP_fn, sH_fn)
            eps_d = 1.0e-5
            function flux(tq, pq)
                sp = sP_fn(tq, pq)
                sh = (tq <= 0.5 * pi ? 1.0 : -1.0) * sH_fn(tq, pq)
                dp_dth = (phi_mms(tq + eps_d, pq) - phi_mms(tq - eps_d, pq)) / (2 * eps_d)
                dp_dph = (phi_mms(tq, pq + eps_d) - phi_mms(tq, pq - eps_d)) / (2 * eps_d)
                return (sin(tq) * sp * dp_dth + sh * dp_dph, -sh * dp_dth + (sp / sin(tq)) * dp_dph)
            end
            ft_p, _ = flux(th + eps_d, ph)
            ft_m, _ = flux(th - eps_d, ph)
            _, fp_p = flux(th, ph + eps_d)
            _, fp_m = flux(th, ph - eps_d)
            return ((ft_p - ft_m) + (fp_p - fp_m)) / (2 * eps_d * R_I^2 * sin(th))
        end

        errs = Float64[]
        for n_hem in (19, 37, 73)
            nt = 2 * n_hem - 1
            np = 2 * (nt - 1)
            model = IonosphereConfig(
                ;
                r_iono = R_I,
                n_theta_hem = n_hem,
                n_phi = np,
                lat_boundary_deg = lat_bnd,
                conductance = UniformConductance(sig_P, 0.0),
                use_dip_angle = false,
                neutralize_fac = false,
                low_lat_bc = :dirichlet,
                tol = 1.0e-12,
                max_iter = 2000,
            )
            c = build_ionosphere_coupler(model, nothing, nothing, CPU(); r_inner = 2.0)
            sol = c.solver
            exact = [phi_mms(sol.theta[i], sol.phi[j]) for i in 1:nt, j in 1:np]
            for j in 1:np
                for i in (sol.i_min_N):(sol.i_max_N)
                    sol.jr_outward[i, j] = jr_mms(sol.theta[i], sol.phi[j], (_, _) -> sig_P, (_, _) -> 0.0)
                end
                for i in (sol.i_min_S):(sol.i_max_S)
                    sol.jr_outward[i, j] = jr_mms(sol.theta[i], sol.phi[j], (_, _) -> sig_P, (_, _) -> 0.0)
                end
            end
            solve_ionosphere!(sol)
            @test sol.last_resid_north < 1.0e-11
            @test sol.last_resid_south < 1.0e-11
            push!(errs, maximum(abs, sol.phi_solved .- exact))
        end
        slope1 = log2(errs[1] / errs[2])
        slope2 = log2(errs[2] / errs[3])
        @test slope1 > 1.9
        @test slope2 > 1.95
        @test errs[3] < 1.0e-3

        # 2. Hall conductance: uniform Sigma_H cancels inside open polar cap (div(Sigma_H r_hat x grad Phi) == 0),
        #    while non-uniform Sigma_H(theta) rotates Phi in each hemisphere!
        n_hem_h, np_h = 13, 48
        m_zero = IonosphereConfig(; r_iono = R_I, n_theta_hem = n_hem_h, n_phi = np_h, lat_boundary_deg = lat_bnd, conductance = UniformConductance(sig_P, 0.0), use_dip_angle = false, neutralize_fac = false, low_lat_bc = :dirichlet, tol = 1.0e-11)
        m_unif = IonosphereConfig(; r_iono = R_I, n_theta_hem = n_hem_h, n_phi = np_h, lat_boundary_deg = lat_bnd, conductance = UniformConductance(sig_P, 4.0), use_dip_angle = false, neutralize_fac = false, low_lat_bc = :dirichlet, tol = 1.0e-11)
        m_grad = IonosphereConfig(; r_iono = R_I, n_theta_hem = n_hem_h, n_phi = np_h, lat_boundary_deg = lat_bnd, conductance = CustomConductance((th, ph, t) -> (sig_P, 4.0 * cos(th))), use_dip_angle = false, neutralize_fac = false, low_lat_bc = :dirichlet, tol = 1.0e-11)
        c0 = build_ionosphere_coupler(m_zero, nothing, nothing, CPU(); r_inner = 2.0)
        cu = build_ionosphere_coupler(m_unif, nothing, nothing, CPU(); r_inner = 2.0)
        cg = build_ionosphere_coupler(m_grad, nothing, nothing, CPU(); r_inner = 2.0)

        nt_h = c0.solver.n_theta
        Jr = [-(2.0 * sig_P / R_I^2) * sin(c0.solver.theta[i]) * sin(c0.solver.phi[j]) for i in 1:nt_h, j in 1:np_h]
        copyto!(c0.solver.jr_outward, Jr)
        copyto!(cu.solver.jr_outward, Jr)
        copyto!(cg.solver.jr_outward, Jr)
        solve_ionosphere!(c0.solver)
        solve_ionosphere!(cu.solver)
        solve_ionosphere!(cg.solver)
        @test maximum(abs, cu.solver.phi_solved .- c0.solver.phi_solved) < 1.0e-10
        cos_proj_0 = sum(c0.solver.phi_solved[i, j] * sin(c0.solver.theta[i]) * cos(c0.solver.phi[j]) for i in (c0.solver.i_min_N):(c0.solver.i_max_N), j in 1:np_h)
        cos_proj_g = sum(cg.solver.phi_solved[i, j] * sin(cg.solver.theta[i]) * cos(cg.solver.phi[j]) for i in (cg.solver.i_min_N):(cg.solver.i_max_N), j in 1:np_h)
        @test abs(cos_proj_0) < 1.0e-10
        @test abs(cos_proj_g) > 0.1

        # 3. Polar-cap Dirichlet mode, use_dip_angle = true & 0 B Solve
        m_cap = IonosphereConfig(; r_iono = 0.5, r_ib = 1.0, n_theta_hem = 13, n_phi = 48, conductance = UniformConductance(5.0, 0.0), low_lat_bc = :dirichlet, tol = 1.0e-11)
        cc = build_ionosphere_coupler(m_cap, nothing, nothing, CPU(); r_inner = 1.0)
        nt_c = cc.solver.n_theta
        for j in 1:48, i in 1:nt_c
            cc.solver.jr_outward[i, j] = sin(cc.solver.theta[i]) * sin(cc.solver.phi[j])
        end
        solve_ionosphere!(cc.solver)
        @test cc.solver.last_resid_north < 1.0e-10
        cpcp = cross_polar_cap_potential(cc)
        @test cpcp.north > 0.0
        @test abs(cpcp.north - cpcp.south) / cpcp.north < 1.0e-10
        @test all(iszero, cc.solver.phi_solved[(cc.solver.i_max_N + 1):(cc.solver.i_min_S - 1), :])

        m_dip = IonosphereConfig(
            ;
            r_iono = 0.5, r_ib = 1.0, n_theta_hem = 13, n_phi = 48,
            conductance = UniformConductance(5.0, 1.5),
            use_dip_angle = true, low_lat_bc = :dirichlet, tol = 1.0e-11,
        )
        cdip = build_ionosphere_coupler(m_dip, nothing, nothing, CPU(); r_inner = 1.0)
        copyto!(cdip.solver.jr_outward, cc.solver.jr_outward)
        solve_ionosphere!(cdip.solver)
        @test cdip.solver.last_resid_north < 1.0e-10
        @test cross_polar_cap_potential(cdip).north > 0.0

        # 4. Variable (sigma_P(theta, phi), sigma_H(theta, phi)) 2nd-order manufactured convergence
        sig_P_v(th, ph) = 3.0 + 0.5 * cos(th) + 0.4 * sin(th) * cos(ph)
        sig_H_v(th, ph) = 1.5 * cos(th) + 0.3 * sin(th) * sin(ph)
        errs_var = Float64[]
        for n_hem_v in (19, 37, 73)
            nt_v = 2 * n_hem_v - 1
            np_v = 2 * (nt_v - 1)
            mv = IonosphereConfig(
                ;
                r_iono = R_I, n_theta_hem = n_hem_v, n_phi = np_v,
                lat_boundary_deg = lat_bnd,
                conductance = CustomConductance((th, ph, t) -> (sig_P_v(th, ph), sig_H_v(th, ph))),
                use_dip_angle = false, neutralize_fac = false,
                low_lat_bc = :dirichlet, tol = 1.0e-12, max_iter = 5000,
            )
            cv = build_ionosphere_coupler(mv, nothing, nothing, CPU(); r_inner = 2.0)
            sv = cv.solver
            for j in 1:np_v
                for i in (sv.i_min_N):(sv.i_max_N)
                    sv.jr_outward[i, j] = jr_mms(sv.theta[i], sv.phi[j], sig_P_v, sig_H_v)
                end
                for i in (sv.i_min_S):(sv.i_max_S)
                    sv.jr_outward[i, j] = jr_mms(sv.theta[i], sv.phi[j], sig_P_v, sig_H_v)
                end
            end
            solve_ionosphere!(sv)
            @test sv.last_resid_north < 1.0e-10
            exact_v = [phi_mms(sv.theta[i], sv.phi[j]) for i in 1:nt_v, j in 1:np_v]
            push!(errs_var, maximum(abs, sv.phi_solved .- exact_v))
        end
        @test log2(errs_var[1] / errs_var[2]) > 1.9
        @test log2(errs_var[2] / errs_var[3]) > 1.95

        # Warm 0 B allocation check on solve_ionosphere!
        solve_ionosphere!(cc.solver)
        @test (@allocated solve_ionosphere!(cc.solver)) == 0
    end

    @testset "Dipole E × B0 Mapping: Orthogonality, Line Integrals, Polar Axis, Moving Conductor & FAC" begin
        r_i = 0.125
        r_m = 0.25
        m_cap = IonosphereConfig(; r_iono = r_i, n_theta_hem = 25, n_phi = 96, conductance = UniformConductance(5.0, 0.0), use_dip_angle = false, neutralize_fac = false, u_max = 10.0, low_lat_bc = :dirichlet, tol = 1.0e-12)
        c = build_ionosphere_coupler(m_cap, nothing, nothing, CPU(); r_inner = r_m)
        dip = DipoleField((0.0, 0.0, -0.3 * r_m^3), (0.0, 0.0, 0.0); r_min = 0.08)
        sol = c.solver
        for j in 1:(sol.n_phi), i in 1:(sol.n_theta)
            th = sol.theta[i]
            ph = sol.phi[j]
            sol.dphi_dtheta[i, j] = cos(th) * sin(ph)
            sol.dphi_dphi[i, j] = sin(th) * cos(ph)
        end
        sol.pole_grad_N = SVector(0.0, 1.0)
        sol.pole_grad_S = SVector(0.0, 1.0)
        view = ionosphere_field_view(sol)

        # 1. Orthogonality u_conv . B0 == 0
        max_orth_err = 0.0
        max_u = 0.0
        for th in (0.35, 0.75, pi - 0.75, pi - 0.35), ph in (0.0, 0.7, 1.5, 2.8, 4.5)
            pos = SVector(r_m * sin(th) * cos(ph), r_m * sin(th) * sin(ph), r_m * cos(th))
            u_c = eval_ionosphere_u_exb(view, pos, evaluate_B0(dip, pos, Val(3)); u_max = c.u_max)
            B0 = evaluate_B0(dip, pos, Val(3))
            un = sqrt(sum(abs2, u_c))
            bn = sqrt(sum(abs2, B0))
            max_u = max(max_u, un)
            if un > 0.0
                max_orth_err = max(max_orth_err, abs(sum(u_c .* B0)) / (un * bn))
            end
        end
        @test max_u > 1.0e-3
        @test max_orth_err < 1.0e-13

        # 1b. Exact polar-axis convection velocity must be non-zero under cross-polar-cap potential
        pos_pole = SVector(0.0, 0.0, r_m)
        u_pole = eval_ionosphere_u_exb(view, pos_pole, evaluate_B0(dip, pos_pole, Val(3)); u_max = c.u_max)
        @test norm(u_pole) > 1.0e-3
        @test u_pole[1] > 1.0e-3 # Y_1^1 = sin(th)sin(ph) -> Phi>0 at Dawn (+y), E points -y -> E x B0 (N pole, B0=-z) points +x!

        # 2. Equipotential line integrals: -int E_m . dl == Delta Phi_I
        th_arc = 0.6
        th_i_arc = asin(sqrt(r_i / r_m) * sin(th_arc))
        n_int = 200
        ph_a, ph_b = 0.2, 1.4
        dph_int = (ph_b - ph_a) / n_int
        int_ph = 0.0
        for k in 1:n_int
            ph = ph_a + (k - 0.5) * dph_int
            pos = SVector(r_m * sin(th_arc) * cos(ph), r_m * sin(th_arc) * sin(ph), r_m * cos(th_arc))
            B0 = evaluate_B0(dip, pos, Val(3))
            u_c = eval_ionosphere_u_exb(view, pos, B0; u_max = c.u_max)
            E_m = SVector(
                -(u_c[2] * B0[3] - u_c[3] * B0[2]),
                -(u_c[3] * B0[1] - u_c[1] * B0[3]),
                -(u_c[1] * B0[2] - u_c[2] * B0[1]),
            )
            e_ph = SVector(-sin(ph), cos(ph), 0.0)
            int_ph -= sum(E_m .* e_ph) * (r_m * sin(th_arc) * dph_int)
        end
        dphi_exact_ph = sin(th_i_arc) * (sin(ph_b) - sin(ph_a))
        @test abs(int_ph - dphi_exact_ph) / abs(dphi_exact_ph) < 0.02

        ph_arc = pi / 3
        th_a, th_b = 0.35, 0.95
        dth_int = (th_b - th_a) / n_int
        int_th = 0.0
        for k in 1:n_int
            th = th_a + (k - 0.5) * dth_int
            pos = SVector(r_m * sin(th) * cos(ph_arc), r_m * sin(th) * sin(ph_arc), r_m * cos(th))
            B0 = evaluate_B0(dip, pos, Val(3))
            u_c = eval_ionosphere_u_exb(view, pos, B0; u_max = c.u_max)
            E_m = SVector(
                -(u_c[2] * B0[3] - u_c[3] * B0[2]),
                -(u_c[3] * B0[1] - u_c[1] * B0[3]),
                -(u_c[1] * B0[2] - u_c[2] * B0[1]),
            )
            e_th = SVector(cos(th) * cos(ph_arc), cos(th) * sin(ph_arc), -sin(th))
            int_th -= sum(E_m .* e_th) * (r_m * dth_int)
        end
        th_i_a = asin(sqrt(r_i / r_m) * sin(th_a))
        th_i_b = asin(sqrt(r_i / r_m) * sin(th_b))
        dphi_exact_th = (sin(th_i_b) - sin(th_i_a)) * sin(ph_arc)
        @test abs(int_th - dphi_exact_th) / abs(dphi_exact_th) < 0.02

        # 3. Pure vertical FAC sign test & total-B (B0 + B1) extraction check for both m_z < 0 and m_z > 0
        for m_z in (-0.3 * r_m^3, +0.3 * r_m^3)
            dip_s = DipoleField((0.0, 0.0, m_z), (0.0, 0.0, 0.0); r_min = 0.08)
            obs_s = SphereObstacle((0.0, 0.0, 0.0), r_m; hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.004, magnetic_bc = :conducting)
            iono_s = IonosphereConfig(; r_iono = r_i, r_fac = 0.45, r_ib = r_m, n_theta_hem = 9, n_phi = 32, conductance = UniformConductance(5.0, 0.0), use_dip_angle = false, low_lat_bc = :dirichlet)
            sim_s = Simulation(
                CPU();
                dim = 3, n_comp = 3, N = (16, 16, 16),
                bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
                mhd = true, tau_g = 0.56, mu_visc = 0.004, tau_v = 0.56,
                compressible = true, compressible_scheme = :vectorial,
                boris_cA = 0.35, gamma = 5 / 3, glm = true, shock_sensor = false,
                field_splitting = dip_s, obstacles = obs_s, ionosphere = iono_s,
            )
            init_fields!(sim_s; rho = 1.0, u = (0.0, 0.0, 0.0), p = 0.004, B = x -> (-0.01 * exp(-(x[2] / 0.25)^2), 0.0, 0.0))
            update_ionosphere!(
                sim_s.ionosphere, sim_s.state.fields.B, dip_s, sim_s.obstacles,
                sim_s.grid, sim_s.inv_mu0, nothing, CPU(),
            )
            Phi_s = sim_s.ionosphere.solver.phi_solved
            @test Phi_s[3, 9] > 1.0e-5
            @test Phi_s[3, 25] < -1.0e-5
            @test Phi_s[15, 9] < -1.0e-5
            @test Phi_s[15, 25] > 1.0e-5
        end

        # 3b. Total-B FAC extraction sensitivity when |B1| ~ 0.5 |B0|: nonzero difference vs small B1 limit
        dip_tb = DipoleField((0.0, 0.0, -0.1 * r_m^3), (0.0, 0.0, 0.0); r_min = 0.08)
        obs_tb = SphereObstacle((0.0, 0.0, 0.0), r_m; hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.004, magnetic_bc = :conducting)
        iono_tb = IonosphereConfig(; r_iono = r_i, r_fac = 0.45, r_ib = r_m, n_theta_hem = 9, n_phi = 32, conductance = UniformConductance(5.0, 0.0), low_lat_bc = :dirichlet)
        sim_tb1 = Simulation(
            CPU(); dim = 3, n_comp = 3, N = (16, 16, 16), bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, tau_g = 0.56, mu_visc = 0.004, tau_v = 0.56, compressible = true, compressible_scheme = :vectorial,
            boris_cA = 0.35, gamma = 5 / 3, glm = true, shock_sensor = false,
            field_splitting = dip_tb, obstacles = obs_tb, ionosphere = iono_tb,
        )
        # B1 = (0, B1y_const - 0.02 * x * y, 0) has significant B1 magnitude + curl(B1) in x, z
        init_fields!(sim_tb1; rho = 1.0, u = (0.0, 0.0, 0.0), p = 0.004, B = x -> (0.04, -0.02 * exp(-(x[1]^2 + x[2]^2) / 0.16), 0.0))
        update_ionosphere!(sim_tb1.ionosphere, sim_tb1.state.fields.B, dip_tb, sim_tb1.obstacles, sim_tb1.grid, sim_tb1.inv_mu0, nothing, CPU())
        jr_bigB1 = copy(sim_tb1.ionosphere.solver.jr_outward)
        init_fields!(sim_tb1; rho = 1.0, u = (0.0, 0.0, 0.0), p = 0.004, B = x -> (0.0, -0.02 * exp(-(x[1]^2 + x[2]^2) / 0.16), 0.0))
        update_ionosphere!(sim_tb1.ionosphere, sim_tb1.state.fields.B, dip_tb, sim_tb1.obstacles, sim_tb1.grid, sim_tb1.inv_mu0, nothing, CPU())
        jr_noBx = copy(sim_tb1.ionosphere.solver.jr_outward)
        @test maximum(abs, jr_bigB1 .- jr_noBx) > 1.0e-3

        # 3c. Moving-conductor MAG_CONDUCTING BC injects tangential induction flux when wall_u != 0
        obs_mc = SphereObstacle((0.0, 0.0, 0.0), r_m; hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.004, magnetic_bc = :conducting)
        sim_mc = Simulation(
            CPU(); dim = 3, n_comp = 3, N = (12, 12, 12), bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, tau_g = 0.56, mu_visc = 0.004, tau_v = 0.56, compressible = true, compressible_scheme = :vectorial,
            boris_cA = 0.35, gamma = 5 / 3, glm = true, shock_sensor = false,
            field_splitting = dip_tb, obstacles = obs_mc,
        )
        init_fields!(sim_mc; rho = 1.0, u = (0.0, 0.0, 0.0), p = 0.004, B = (0.0, 0.0, -0.02))
        g_zero = copy(sim_mc.state.g.a)
        apply_obstacle_magnetic_bcs!(
            g_zero, sim_mc.magnetic_lattice, sim_mc.obstacles, Val(3), CPU();
            B_arr = sim_mc.state.fields.B, B0_arr = sim_mc.state.fields.B0,
        )
        sim_mc.obstacles.links_m.wall_u[:, 1] .= 0.05
        g_mov = copy(sim_mc.state.g.a)
        apply_obstacle_magnetic_bcs!(
            g_mov, sim_mc.magnetic_lattice, sim_mc.obstacles, Val(3), CPU();
            B_arr = sim_mc.state.fields.B, B0_arr = sim_mc.state.fields.B0,
        )
        @test maximum(abs, g_mov .- g_zero) > 1.0e-4
    end

    @testset "3D3C Driven Magnetosphere-Ionosphere Coupling (CPU vs KA, SimulatedMPIComm & Checkpointing)" begin
        function build_3d_mi(use_ka::Bool, comm, procs)
            r_sph = 0.25
            r_cav = 0.55
            p_inf = 0.004
            dip = DipoleField((0.0, 0.0, -0.35 * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.08)
            obs = SphereObstacle(
                (0.0, 0.0, 0.0), r_sph;
                hydro_bc = :magnetosphere_inner,
                rho_wall = 1.0,
                p_wall = p_inf,
                magnetic_bc = :conducting,
            )
            iono = IonosphereConfig(
                ;
                r_iono = 0.125,
                r_fac = 0.45,
                r_ib = r_sph,
                n_theta_hem = 9,
                n_phi = 32,
                conductance = UniformConductance(5.0, 2.0),
                couple_every = 2,
                u_max = 0.08,
                low_lat_bc = :dirichlet,
                tol = 1.0e-12,
            )
            bcs = DomainBoundaries(
                3;
                faces = (
                    SupersonicInflowBoundary(1.0, (0.16, 0.0, 0.0), p_inf; dim = 3, B_in = (0.0, 0.0, -0.025)),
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
                bounds = ((-1.0, 1.0), (-0.75, 0.75), (-0.75, 0.75)),
                bcs = bcs, mhd = true, tau_g = 0.55, mu_visc = 0.002,
                compressible = true, compressible_scheme = :vectorial,
                boris_cA = 0.25, tau_v = 0.53, gamma = 5 / 3,
                glm = true, shock_sensor = true,
                field_splitting = dip, obstacles = obs, ionosphere = iono,
                comm = comm, procs = procs, use_ka_on_cpu = use_ka,
            )
            init_fields!(
                sim;
                rho = 1.0,
                u = x -> begin
                    r = hypot(x[1], x[2], x[3])
                    fac = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
                    return (0.16 * fac, 0.0, 0.0)
                end,
                p = p_inf,
                B = (0.0, 0.0, -0.025),
            )
            run_simulation!(sim; nsteps = 10)
            return sim
        end

        s_cpu = build_3d_mi(false, nothing, nothing)
        s_ka = build_3d_mi(true, nothing, nothing)

        @test s_cpu.work.floor_hits[1] == 0
        @test s_ka.work.floor_hits[1] == 0
        cpcp = cross_polar_cap_potential(s_cpu)
        @test cpcp.north > 1.0e-6
        @test cpcp.south > 1.0e-6
        @test maximum(abs, s_cpu.obstacles.links_f.wall_u) > 1.0e-6

        ir = interior_ranges(s_cpu.grid)
        @test maximum(abs, s_cpu.state.fields.rho[ir...] .- s_ka.state.fields.rho[ir...]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.u[ir..., :] .- s_ka.state.fields.u[ir..., :]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.B[ir..., :] .- s_ka.state.fields.B[ir..., :]) <= 1.0e-13
        @test maximum(abs, s_cpu.ionosphere.solver.phi_solved .- s_ka.ionosphere.solver.phi_solved) <= 1.0e-13

        for procs in ((2, 1, 1), (2, 2, 1))
            nr = prod(procs)
            sims = run_simulated_ranks(c -> build_3d_mi(false, c, procs), make_simulated_comms(nr))
            max_err = 0.0
            max_phi_err = 0.0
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
                max_phi_err = max(max_phi_err, maximum(abs, s_r.ionosphere.solver.phi_solved .- s_cpu.ionosphere.solver.phi_solved))
            end
            @test max_err <= 1.0e-12
            @test max_phi_err <= 1.0e-12
        end

        # Checkpoint round-trip preserves sim.ionosphere & exact restart parity
        mktempdir() do tmpd
            ckpt = joinpath(tmpd, "mi_ckpt.jld2")
            save_checkpoint(s_cpu, ckpt)
            s_re = load_checkpoint(ckpt, CPU())
            @test s_re.ionosphere !== nothing
            @test maximum(abs, s_re.ionosphere.solver.phi_solved .- s_cpu.ionosphere.solver.phi_solved) == 0.0
            @test cross_polar_cap_potential(s_re) == cross_polar_cap_potential(s_cpu)
            run_simulation!(s_cpu; nsteps = 2)
            run_simulation!(s_re; nsteps = 2)
            @test maximum(abs, s_re.ionosphere.solver.phi_solved .- s_cpu.ionosphere.solver.phi_solved) <= 1.0e-14
            @test maximum(abs, s_re.state.fields.B[ir..., :] .- s_cpu.state.fields.B[ir..., :]) <= 1.0e-14

            # Re-initializing with init_fields! resets stale phi_solved and wall_u to zero
            init_fields!(s_re; rho = 1.0, u = (0.0, 0.0, 0.0), p = 0.004, B = (0.0, 0.0, 0.0))
            @test maximum(abs, s_re.ionosphere.solver.phi_solved) == 0.0
            @test maximum(abs, s_re.obstacles.links_f.wall_u) == 0.0
            @test maximum(abs, s_re.obstacles.solid_bmap.wall_u) == 0.0
        end
    end

    @testset "M-I Physics Extensions: Tilted Dipole, Planetary Corotation & Dynamic Auroral Conductance" begin
        # 1) Tilted dipole (30 deg in x-z plane): exact rotation invariance of mapped E = -u x B0 line integral
        psi = deg2rad(30.0)
        r_m = 0.25
        r_i = 0.125
        m_mag = 0.3 * r_m^3
        m_tilt = (-m_mag * sin(psi), 0.0, -m_mag * cos(psi)) # north magnetic pole tilted +30 deg toward +x
        dip_t = DipoleField(m_tilt, (0.0, 0.0, 0.0); r_min = 0.08)
        m_iono = IonosphereConfig(; r_iono = r_i, r_fac = 0.45, n_theta_hem = 17, n_phi = 64, conductance = UniformConductance(5.0, 0.0), u_max = 100.0, low_lat_bc = :neumann, neutralize_fac = false)
        c_t = build_ionosphere_coupler(m_iono, nothing, nothing, CPU(); r_inner = r_m, dipole_moment = m_tilt)
        sol_t = c_t.solver
        R_smg_to_lab = transpose(sol_t.frame.rot)
        @test maximum(abs, sol_t.frame.rot * R_smg_to_lab .- SMatrix{3, 3, Float64}(1, 0, 0, 0, 1, 0, 0, 0, 1)) <= 1.0e-14
        @test maximum(abs, R_smg_to_lab[:, 3] .- SVector(sin(psi), 0.0, cos(psi))) <= 1.0e-14

        # Set analytical Phi = sin(th_I) * sin(ph) in dipole frame => verify E . B0 == 0 & line integral in lab frame!
        for j in 1:(sol_t.n_phi), i in 1:(sol_t.n_theta)
            th = sol_t.theta[i]
            ph = sol_t.phi[j]
            sol_t.dphi_dtheta[i, j] = cos(th) * sin(ph)
            sol_t.dphi_dphi[i, j] = sin(th) * cos(ph)
        end
        sol_t.pole_grad_N = SVector(0.0, 1.0)
        sol_t.pole_grad_S = SVector(0.0, 1.0)
        view_t = ionosphere_field_view(sol_t)
        th_arc = 0.65
        th_i_arc = asin(sqrt(r_i / r_m) * sin(th_arc))
        ph_a, ph_b = 0.2, 1.8
        n_int = 200
        dph_int = (ph_b - ph_a) / n_int
        int_ph = 0.0
        for k in 1:n_int
            ph = ph_a + (k - 0.5) * dph_int
            pos_dip = SVector(r_m * sin(th_arc) * cos(ph), r_m * sin(th_arc) * sin(ph), r_m * cos(th_arc))
            pos_lab = R_smg_to_lab * pos_dip
            B0 = evaluate_B0(dip_t, pos_lab, Val(3))
            u_c = eval_ionosphere_u_exb(view_t, pos_lab, B0; u_max = c_t.u_max)
            @test abs(sum(u_c .* B0)) <= 1.0e-13 * sqrt(sum(B0 .^ 2))
            E_m = SVector(
                -(u_c[2] * B0[3] - u_c[3] * B0[2]),
                -(u_c[3] * B0[1] - u_c[1] * B0[3]),
                -(u_c[1] * B0[2] - u_c[2] * B0[1]),
            )
            e_ph_lab = R_smg_to_lab * SVector(-sin(ph), cos(ph), 0.0)
            int_ph -= sum(E_m .* e_ph_lab) * (r_m * sin(th_arc) * dph_int)
        end
        dphi_exact = sin(th_i_arc) * (sin(ph_b) - sin(ph_a))
        @test abs(int_ph - dphi_exact) / abs(dphi_exact) < 0.02

        # Equatorial dipole & general 3D tilt frame orthogonality
        for m_vec in ((m_mag, 0.0, 0.0), (0.6 * m_mag, -0.5 * m_mag, 0.6 * m_mag))
            c_orb = build_ionosphere_coupler(m_iono, nothing, nothing, CPU(); r_inner = r_m, dipole_moment = m_vec)
            R_o = transpose(c_orb.solver.frame.rot)
            @test maximum(abs, transpose(R_o) * R_o .- SMatrix{3, 3, Float64}(1, 0, 0, 0, 1, 0, 0, 0, 1)) <= 1.0e-14
            det_R = R_o[1, 1] * (R_o[2, 2] * R_o[3, 3] - R_o[2, 3] * R_o[3, 2]) -
                R_o[1, 2] * (R_o[2, 1] * R_o[3, 3] - R_o[2, 3] * R_o[3, 1]) +
                R_o[1, 3] * (R_o[2, 1] * R_o[3, 2] - R_o[2, 2] * R_o[3, 1])
            @test abs(det_R - 1.0) <= 1.0e-14
        end

        # 3D omega_corot + u_max velocity capping check
        m_cor3 = IonosphereConfig(; r_iono = r_i, r_fac = 0.45, n_theta_hem = 9, n_phi = 32, omega_corot = (0.2, -0.3, 0.5), u_max = 0.05)
        c_cor3 = build_ionosphere_coupler(m_cor3, nothing, nothing, CPU(); r_inner = r_m)
        u_cap = Base.get_extension(LingXiaoLBM, :LingXiaoLBMIonosphereExt)._corotation_velocity(SVector(0.25, 0.0, 0.0), ionosphere_field_view(c_cor3.solver), c_cor3.u_max)
        @test abs(sqrt(sum(u_cap .^ 2)) - 0.05) <= 1.0e-14

        # 2) Planetary corotation on resting J_r = 0 plasma: exact rigid-body Omega x (r - c) on wall_u
        om_z = 0.16
        iono_cor = IonosphereConfig(
            ; r_iono = 0.125, r_fac = 0.45, r_ib = r_m, n_theta_hem = 9, n_phi = 32,
            conductance = UniformConductance(5.0, 0.0), omega_corot = om_z, u_max = 0.15, couple_every = 1,
        )
        dip_z = DipoleField((0.0, 0.0, -0.35 * r_m^3), (0.0, 0.0, 0.0); r_min = 0.08)
        obs_z = SphereObstacle(
            (0.0, 0.0, 0.0), r_m;
            hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.004, magnetic_bc = :conducting,
        )
        sim_cor = Simulation(
            CPU();
            dim = 3, n_comp = 3, N = (12, 12, 12), bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, tau_g = 0.56, mu_visc = 0.003, tau_v = 0.54,
            compressible = true, compressible_scheme = :vectorial, boris_cA = 0.25, gamma = 5 / 3,
            field_splitting = dip_z, obstacles = obs_z, ionosphere = iono_cor,
        )
        init_fields!(sim_cor; rho = 1.0, u = (0.0, 0.0, 0.0), p = 0.004, B = (0.0, 0.0, 0.0))
        links_c = sim_cor.obstacles.links_f
        max_cor_err = 0.0
        for l in 1:(links_c.n_links)
            px, py, pz = links_c.cut_pos[l, 1], links_c.cut_pos[l, 2], links_c.cut_pos[l, 3]
            ux_ex, uy_ex, uz_ex = -om_z * py, om_z * px, 0.0
            max_cor_err = max(
                max_cor_err,
                abs(links_c.wall_u[l, 1] - ux_ex),
                abs(links_c.wall_u[l, 2] - uy_ex),
                abs(links_c.wall_u[l, 3] - uz_ex),
            )
        end
        @test max_cor_err <= 1.0e-14
        @test maximum(abs, links_c.wall_u) > 0.01

        # 3) Dynamic auroral conductance enhancement: upward FAC boosts Sigma_P -> reduces CPCP,
        #    and Hall term flips sign with dipole polarity while vanishing at the exact magnetic equator
        function solve_with_aurora(ap::Float64, ah::Float64; dipole_moment = (0.0, 0.0, -1.0), low_lat_bc::Symbol = :dirichlet)
            m = IonosphereConfig(
                ; r_iono = 0.125, r_fac = 0.45, r_ib = 0.25, n_theta_hem = 13, n_phi = 48,
                conductance = AuroralConductance(
                    UniformConductance(3.0, 0.0);
                    sigma_P_max = ap, hall_ratio = (ap > 0 ? ah / ap : 0.0), fac_scale = 0.5, mode = :saturating,
                ),
                low_lat_bc = low_lat_bc, tol = 1.0e-11,
            )
            c = build_ionosphere_coupler(m, nothing, nothing, CPU(); r_inner = 0.25, dipole_moment = dipole_moment)
            sol = c.solver
            for j in 1:(sol.n_phi), i in 1:(sol.n_theta)
                th = sol.theta[i]
                ph = sol.phi[j]
                is_act = (sol.i_min_N <= i <= sol.i_max_N) || (sol.i_min_S <= i <= sol.i_max_S)
                sol.jr_outward[i, j] = is_act ? (-2.0 * sin(2 * th) * sin(ph)) : 0.0
            end
            solve_ionosphere!(sol)
            return c
        end
        c_base = solve_with_aurora(0.0, 0.0)
        c_aurP = solve_with_aurora(6.0, 0.0)
        c_aurPH_neg = solve_with_aurora(6.0, 4.0; dipole_moment = (0.0, 0.0, -1.0))
        c_aurPH_pos = solve_with_aurora(6.0, 4.0; dipole_moment = (0.0, 0.0, +1.0))
        c_aur_eq = solve_with_aurora(6.0, 4.0; low_lat_bc = :neumann)
        cp_base = cross_polar_cap_potential(c_base)
        cp_aurP = cross_polar_cap_potential(c_aurP)
        @test maximum(c_aurP.solver.sigma_pp) > maximum(c_base.solver.sigma_pp) + 1.0
        @test cp_aurP.north < 0.85 * cp_base.north
        @test cp_aurP.south < 0.85 * cp_base.south
        @test maximum(abs, c_aurPH_neg.solver.phi_solved .- c_aurP.solver.phi_solved) / maximum(abs, c_aurP.solver.phi_solved) > 5.0e-3
        @test maximum(abs, c_aurPH_neg.solver.sigma_tp .+ c_aurPH_pos.solver.sigma_tp) <= 1.0e-14
        dPhi_neg = c_aurPH_neg.solver.phi_solved .- c_aurP.solver.phi_solved
        dPhi_pos = c_aurPH_pos.solver.phi_solved .- c_aurP.solver.phi_solved
        cos_hall = sum(dPhi_neg .* dPhi_pos) / sqrt(sum(dPhi_neg .^ 2) * sum(dPhi_pos .^ 2))
        @test cos_hall < -0.5
        @test maximum(abs, c_aur_eq.solver.sigma_tp[c_aur_eq.solver.n_theta_hem, :]) == 0.0

        # 4) Full 3D3C driven tilted-dipole + corotation + auroral conductance: CPU/KA, MPI, 0 B alloc, JLD2 restart
        function build_ext_mi(use_ka::Bool, comm, procs)
            p_inf = 0.004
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
            iono_e = IonosphereConfig(
                ; r_iono = 0.125, r_fac = 0.45, r_ib = r_m, n_theta_hem = 9, n_phi = 32,
                conductance = AuroralConductance(
                    UniformConductance(4.0, 1.5);
                    sigma_P_max = 4.0, hall_ratio = 0.5, fac_scale = 0.05, mode = :saturating,
                ),
                omega_corot = (0.0, 0.0, 0.05),
                couple_every = 2, u_max = 0.08, low_lat_bc = :dirichlet, tol = 1.0e-11,
            )
            s = Simulation(
                CPU();
                dim = 3, n_comp = 3, N = (16, 12, 12),
                bounds = ((-1.0, 1.0), (-0.75, 0.75), (-0.75, 0.75)),
                bcs = bcs, mhd = true, tau_g = 0.55, mu_visc = 0.002,
                compressible = true, compressible_scheme = :vectorial,
                boris_cA = 0.25, tau_v = 0.53, gamma = 5 / 3,
                glm = true, shock_sensor = true,
                field_splitting = dip_t, obstacles = obs_z, ionosphere = iono_e,
                comm = comm, procs = procs, use_ka_on_cpu = use_ka,
            )
            init_fields!(
                s;
                rho = 1.0,
                u = x -> begin
                    r = hypot(x[1], x[2], x[3])
                    fac = clamp((r - r_m) / (0.55 - r_m), 0.0, 1.0)^2
                    return (0.15 * fac, 0.0, 0.0)
                end,
                p = p_inf,
                B = (0.0, 0.0, -0.02),
            )
            run_simulation!(s; nsteps = 4)
            return s
        end

        se_cpu = build_ext_mi(false, nothing, nothing)
        se_ka = build_ext_mi(true, nothing, nothing)
        @test se_cpu.work.floor_hits[1] == 0
        @test se_ka.work.floor_hits[1] == 0
        ir_e = interior_ranges(se_cpu.grid)
        @test maximum(abs, se_cpu.state.fields.B[ir_e..., :] .- se_ka.state.fields.B[ir_e..., :]) <= 1.0e-12
        @test maximum(abs, se_cpu.ionosphere.solver.phi_solved .- se_ka.ionosphere.solver.phi_solved) <= 1.0e-12

        # 0 B CPU steady-state allocations even with tilted dipole + corotation + dynamic auroral conductance!
        step!(se_cpu) # warmup
        step!(se_cpu)
        alloc_e = @allocated step!(se_cpu)
        @test alloc_e == 0

        # 2-rank SimulatedMPIComm parity
        se_ref = build_ext_mi(false, nothing, nothing)
        sims_e = run_simulated_ranks(c -> build_ext_mi(false, c, (2, 1, 1)), make_simulated_comms(2))
        for sr in sims_e
            @test maximum(abs, sr.ionosphere.solver.phi_solved .- se_ref.ionosphere.solver.phi_solved) <= 1.0e-12
        end

        # JLD2 checkpoint round-trip bitwise parity
        mktempdir() do tmpd
            ck = joinpath(tmpd, "mi_ext_ckpt.jld2")
            save_checkpoint(se_ref, ck)
            se_rl = load_checkpoint(ck, CPU())
            @test se_rl.ionosphere.solver.frame.rot == se_ref.ionosphere.solver.frame.rot
            @test se_rl.ionosphere.solver.config.omega_corot == se_ref.ionosphere.solver.config.omega_corot
            @test se_rl.ionosphere.solver.config.conductance == se_ref.ionosphere.solver.config.conductance
            run_simulation!(se_ref; nsteps = 2)
            run_simulation!(se_rl; nsteps = 2)
            @test maximum(abs, se_ref.ionosphere.solver.phi_solved .- se_rl.ionosphere.solver.phi_solved) == 0.0
            @test maximum(abs, se_ref.state.fields.B .- se_rl.state.fields.B) == 0.0
        end
    end
end
