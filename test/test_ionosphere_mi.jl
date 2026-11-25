using Test
using KernelAbstractions: CPU
using LingXiaoLBM
using StaticArrays

@testset "Stage 3b: 2D Spherical Ionospheric Potential Solver & M-I Coupling" begin
    @testset "Option Validation" begin
        @test_throws ArgumentError IonosphereModel(; n_theta = 6)
        @test_throws ArgumentError IonosphereModel(; n_theta = 15)
        @test_throws ArgumentError IonosphereModel(; n_phi = 6)
        @test_throws ArgumentError IonosphereModel(; sigma_P = 0.0)
        @test_throws ArgumentError IonosphereModel(; sigma_P = -2.0)
        @test_throws ArgumentError IonosphereModel(; couple_every = 0)
        @test_throws ArgumentError IonosphereModel(; u_max = 0.0)
        @test_throws ArgumentError IonosphereModel(; r_iono = -0.1)

        iono = IonosphereModel(; n_theta = 16, n_phi = 32, sigma_P = 5.0)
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
        @test_throws ArgumentError IonosphereModel(; aurora_P = -1.0)
        @test_throws ArgumentError IonosphereModel(; aurora_H = -1.0)
        @test_throws ArgumentError IonosphereModel(; aurora_J0 = 0.0)
        @test_throws ArgumentError IonosphereModel(; omega_corot = [0.0, 0.0])

        # Invalid dipole / obstacle geometry combinations (zero dipole moment)
        @test_throws ArgumentError Simulation(
            ;
            dim = 3, n_comp = 3, N = (12, 12, 12), bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, compressible = true, compressible_scheme = :vectorial,
            field_splitting = DipoleField((0.0, 0.0, 0.0), (0.0, 0.0, 0.0); r_min = 0.08),
            obstacles = sph_res, ionosphere = iono, # tilted dipole
        )
        @test_throws ArgumentError Simulation(
            ;
            dim = 3, n_comp = 3, N = (12, 12, 12), bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, compressible = true, compressible_scheme = :vectorial,
            field_splitting = DipoleField((0.0, 0.0, -0.05), (0.1, 0.0, 0.0); r_min = 0.08),
            obstacles = sph_res, ionosphere = iono, # off-center dipole
        )
        @test_throws ArgumentError Simulation(
            ;
            dim = 3, n_comp = 3, N = (12, 12, 12), bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, compressible = true, compressible_scheme = :vectorial,
            field_splitting = dip3,
            obstacles = SphereObstacle((0.0, 0.0, 0.0), 0.25; hydro_bc = :magnetosphere_inner, omega = (0.0, 0.0, 0.01)),
            ionosphere = iono, # rotating inner sphere
        )
        @test_throws ArgumentError Simulation(
            ;
            dim = 3, n_comp = 3, N = (12, 12, 12), bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            mhd = true, compressible = true, compressible_scheme = :vectorial,
            field_splitting = DipoleField((0.0, 0.0, -0.05), (0.0, 0.0, 0.0); r_min = 0.45),
            obstacles = sph_res,
            ionosphere = IonosphereModel(; r_iono = 0.125, r_sample = 0.4, n_theta = 12, n_phi = 24), # r_sample <= r_min
        )

        sim_no_iono = Simulation(; dim = 1, n_comp = 1, N = 8)
        @test_throws ArgumentError compute_cross_polar_cap_potential(sim_no_iono)
    end

    @testset "2D Spherical Elliptic Solver: Y_1^1 Convergence, Hall Tensor & 0 B Solve" begin
        # 1. Exact spherical harmonic Y_1^1 = sin(θ) sin(φ):
        #    ∇_⊥ ⋅ (Σ_P ∇_⊥ Φ) = -(2 Σ_P / R_I^2) sin(θ) sin(φ)
        R_I = 1.0
        sig_P = 3.5
        errs = Float64[]
        for nt in (16, 32, 64)
            np = 2 * nt
            model = IonosphereModel(
                ;
                r_iono = R_I,
                n_theta = nt,
                n_phi = np,
                sigma_P = sig_P,
                sigma_H = 0.0,
                dirichlet_equator = false,
                tol = 1.0e-12,
                max_iter = 2000,
            )
            c = build_ionosphere_coupler(model, nothing, nothing, CPU(); r_inner = 2.0)
            Jr = Matrix{Float64}(undef, nt, np)
            exact = Matrix{Float64}(undef, nt, np)
            for j in 1:np, i in 1:nt
                th = (i - 0.5) * c.dtheta
                ph = (j - 0.5) * c.dphi
                exact[i, j] = sin(th) * sin(ph)
                Jr[i, j] = -(2.0 * sig_P / (R_I * R_I)) * exact[i, j]
            end
            _, rel_res = solve_ionosphere_potential!(c, Jr)
            @test rel_res < 1.0e-11
            push!(errs, maximum(abs, c.Phi .- exact))
        end
        slope1 = log2(errs[1] / errs[2])
        slope2 = log2(errs[2] / errs[3])
        @test slope1 > 1.9
        @test slope2 > 1.95
        @test errs[3] < 1.0e-3

        # 2. Hall conductance: uniform Σ_H cancels identically (∇×(Σ_H ∇Φ) == 0),
        #    while non-uniform Σ_H(θ) rotates the potential azimuthally!
        nt, np = 24, 48
        m_zero = IonosphereModel(; r_iono = R_I, n_theta = nt, n_phi = np, sigma_P = sig_P, sigma_H = 0.0, dirichlet_equator = false, tol = 1.0e-11)
        m_unif = IonosphereModel(; r_iono = R_I, n_theta = nt, n_phi = np, sigma_P = sig_P, sigma_H = 4.0, dirichlet_equator = false, tol = 1.0e-11)
        m_grad = IonosphereModel(; r_iono = R_I, n_theta = nt, n_phi = np, sigma_P = sig_P, sigma_H = (th, ph) -> 4.0 * cos(th), dirichlet_equator = false, tol = 1.0e-11)
        c0 = build_ionosphere_coupler(m_zero, nothing, nothing, CPU(); r_inner = 2.0)
        cu = build_ionosphere_coupler(m_unif, nothing, nothing, CPU(); r_inner = 2.0)
        cg = build_ionosphere_coupler(m_grad, nothing, nothing, CPU(); r_inner = 2.0)

        Jr = [-(2.0 * sig_P / R_I^2) * sin((i - 0.5) * c0.dtheta) * sin((j - 0.5) * c0.dphi) for i in 1:nt, j in 1:np]
        solve_ionosphere_potential!(c0, Jr)
        solve_ionosphere_potential!(cu, Jr)
        solve_ionosphere_potential!(cg, Jr)
        @test maximum(abs, cu.Phi .- c0.Phi) < 1.0e-10
        cos_proj_0 = sum(c0.Phi[i, j] * sin((i - 0.5) * c0.dtheta) * cos((j - 0.5) * c0.dphi) for i in 1:nt, j in 1:np)
        cos_proj_g = sum(cg.Phi[i, j] * sin((i - 0.5) * cg.dtheta) * cos((j - 0.5) * cg.dphi) for i in 1:nt, j in 1:np)
        @test abs(cos_proj_0) < 1.0e-10
        @test abs(cos_proj_g) > 1.0

        # 3. Polar-cap Dirichlet mode (dirichlet_equator = true), use_dip_factor = true & 0 B solve
        m_cap = IonosphereModel(; r_iono = 0.5, n_theta = 24, n_phi = 48, sigma_P = 5.0, dirichlet_equator = true, tol = 1.0e-11)
        cc = build_ionosphere_coupler(m_cap, nothing, nothing, CPU(); r_inner = 1.0)
        Jr_cap = [sin((i - 0.5) * cc.dtheta) * sin((j - 0.5) * cc.dphi) for i in 1:24, j in 1:48]
        _, rr_cap = solve_ionosphere_potential!(cc, Jr_cap)
        @test rr_cap < 1.0e-10
        cpcp = compute_cross_polar_cap_potential(cc)
        @test cpcp.north > 0.0
        @test abs(cpcp.north - cpcp.south) / cpcp.north < 1.0e-10
        @test all(iszero, cc.Phi[.!cc.active])

        m_dip = IonosphereModel(
            ;
            r_iono = 0.5, n_theta = 24, n_phi = 48, sigma_P = 5.0, sigma_H = 1.5,
            use_dip_factor = true, dirichlet_equator = true, tol = 1.0e-11,
        )
        cdip = build_ionosphere_coupler(m_dip, nothing, nothing, CPU(); r_inner = 1.0)
        _, rr_dip = solve_ionosphere_potential!(cdip, Jr_cap)
        @test rr_dip < 1.0e-10
        @test compute_cross_polar_cap_potential(cdip).north > 0.0

        # 4. Variable (sigma_P(theta, phi), sigma_H(theta, phi)) 2nd-order manufactured convergence
        sig_P_fn(th, ph) = 3.0 + 0.5 * cos(th) + 0.4 * sin(th) * cos(ph)
        sig_H_fn(th, ph) = 1.5 * cos(th) + 0.3 * sin(th) * sin(ph)
        phi_man(th, ph) = sin(th) * sin(ph)
        errs_var = Float64[]
        for nt_v in (16, 32, 64)
            np_v = 2 * nt_v
            mv = IonosphereModel(
                ;
                r_iono = R_I, n_theta = nt_v, n_phi = np_v,
                sigma_P = sig_P_fn, sigma_H = sig_H_fn,
                dirichlet_equator = false, tol = 1.0e-12, max_iter = 5000,
            )
            cv = build_ionosphere_coupler(mv, nothing, nothing, CPU(); r_inner = 2.0)
            Jr_v = Matrix{Float64}(undef, nt_v, np_v)
            for j in 1:np_v, i in 1:nt_v
                th = (i - 0.5) * cv.dtheta
                ph = (j - 0.5) * cv.dphi
                st, ct = sin(th), cos(th)
                sp, cp = sin(ph), cos(ph)
                sP = sig_P_fn(th, ph)
                dsP_dth = -0.5 * st + 0.4 * ct * cp
                dsP_dph = -0.4 * st * sp
                dsH_dth = -1.5 * st + 0.3 * ct * sp
                dsH_dph = 0.3 * st * cp
                dphi_dth = ct * sp
                dphi_dph = st * cp
                lap_phi = -2.0 * st * sp
                term_P = (sP * lap_phi + dsP_dth * dphi_dth + (dsP_dph * dphi_dph) / (st * st)) / (R_I * R_I)
                term_H = (dsH_dth * dphi_dph - dsH_dph * dphi_dth) / (R_I * R_I * st)
                Jr_v[i, j] = term_P + term_H
            end
            _, rr_v = solve_ionosphere_potential!(cv, Jr_v)
            @test rr_v < 1.0e-10
            exact_v = [phi_man((i - 0.5) * cv.dtheta, (j - 0.5) * cv.dphi) for i in 1:nt_v, j in 1:np_v]
            push!(errs_var, maximum(abs, cv.Phi .- exact_v))
        end
        @test log2(errs_var[1] / errs_var[2]) > 1.9
        @test log2(errs_var[2] / errs_var[3]) > 1.95

        # Warm 0 B allocation check on solve_ionosphere_potential!
        solve_ionosphere_potential!(cc, Jr_cap)
        @test (@allocated solve_ionosphere_potential!(cc, Jr_cap)) == 0
    end

    @testset "Dipole E × B0 Mapping: Orthogonality, Equipotential Line Integrals & FAC Sign" begin
        r_i = 0.125
        r_m = 0.25
        m_cap = IonosphereModel(; r_iono = r_i, n_theta = 48, n_phi = 96, sigma_P = 5.0, u_max = 10.0, dirichlet_equator = false, tol = 1.0e-12)
        c = build_ionosphere_coupler(m_cap, nothing, nothing, CPU(); r_inner = r_m)
        dip = DipoleField((0.0, 0.0, -0.3 * r_m^3), (0.0, 0.0, 0.0); r_min = 0.08)
        Jr = [-(2.0 * 5.0 / r_i^2) * sin((i - 0.5) * c.dtheta) * sin((j - 0.5) * c.dphi) for i in 1:48, j in 1:96]
        solve_ionosphere_potential!(c, Jr)

        # 1. Orthogonality u_conv ⋅ B0 == 0
        max_orth_err = 0.0
        max_u = 0.0
        for th in (0.35, 0.75, pi - 0.75, pi - 0.35), ph in (0.0, 0.7, 1.5, 2.8, 4.5)
            pos = SVector(r_m * sin(th) * cos(ph), r_m * sin(th) * sin(ph), r_m * cos(th))
            u_c = LingXiaoLBM.Ionosphere._map_convection_velocity(pos, c, dip)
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

        # 2. Equipotential line integrals: -∫ E_m ⋅ dl == ΔΦ_I (verifies exact (r_I / r)^(3/2) Jacobian)
        th_arc = 0.6
        th_i_arc = asin(sqrt(r_i / r_m) * sin(th_arc))
        n_int = 200
        ph_a, ph_b = 0.2, 1.4
        dph_int = (ph_b - ph_a) / n_int
        int_ph = 0.0
        for k in 1:n_int
            ph = ph_a + (k - 0.5) * dph_int
            pos = SVector(r_m * sin(th_arc) * cos(ph), r_m * sin(th_arc) * sin(ph), r_m * cos(th_arc))
            u_c = LingXiaoLBM.Ionosphere._map_convection_velocity(pos, c, dip)
            B0 = evaluate_B0(dip, pos, Val(3))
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
            u_c = LingXiaoLBM.Ionosphere._map_convection_velocity(pos, c, dip)
            B0 = evaluate_B0(dip, pos, Val(3))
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

        # 3. Pure vertical FAC sign test for both Earth-like (m_z < 0) and positive (m_z > 0) dipoles:
        # B1 = (-0.01 * exp(-(y / 0.25)^2), 0, 0) => J_z = -dBx/dy < 0 for y > 0
        # => downward into North (+y N -> Phi > 0), outward at South (+y S -> Phi < 0)
        for m_z in (-0.3 * r_m^3, +0.3 * r_m^3)
            dip_s = DipoleField((0.0, 0.0, m_z), (0.0, 0.0, 0.0); r_min = 0.08)
            obs_s = SphereObstacle((0.0, 0.0, 0.0), r_m; hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.004, magnetic_bc = :conducting)
            iono_s = IonosphereModel(; r_iono = r_i, r_sample = 0.45, n_theta = 16, n_phi = 32, sigma_P = 5.0, sigma_H = 0.0, dirichlet_equator = true)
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
            @test sim_s.ionosphere.Phi[2, 9] > 1.0e-5
            @test sim_s.ionosphere.Phi[2, 25] < -1.0e-5
            @test sim_s.ionosphere.Phi[15, 9] < -1.0e-5
            @test sim_s.ionosphere.Phi[15, 25] > 1.0e-5
        end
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
            iono = IonosphereModel(
                ;
                r_iono = 0.125,
                r_sample = 0.45,
                n_theta = 16,
                n_phi = 32,
                sigma_P = 5.0,
                sigma_H = (th, ph) -> 2.0 * cos(th),
                couple_every = 2,
                u_max = 0.08,
                dirichlet_equator = true,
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
        cpcp = compute_cross_polar_cap_potential(s_cpu)
        @test cpcp.north > 1.0e-6
        @test cpcp.south > 1.0e-6
        @test maximum(abs, s_cpu.obstacles.links_f.wall_u) > 1.0e-6

        ir = interior_ranges(s_cpu.grid)
        @test maximum(abs, s_cpu.state.fields.rho[ir...] .- s_ka.state.fields.rho[ir...]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.u[ir..., :] .- s_ka.state.fields.u[ir..., :]) <= 1.0e-13
        @test maximum(abs, s_cpu.state.fields.B[ir..., :] .- s_ka.state.fields.B[ir..., :]) <= 1.0e-13
        @test maximum(abs, s_cpu.ionosphere.Phi .- s_ka.ionosphere.Phi) <= 1.0e-13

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
                max_phi_err = max(max_phi_err, maximum(abs, s_r.ionosphere.Phi .- s_cpu.ionosphere.Phi))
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
            @test maximum(abs, s_re.ionosphere.Phi .- s_cpu.ionosphere.Phi) == 0.0
            @test compute_cross_polar_cap_potential(s_re) == compute_cross_polar_cap_potential(s_cpu)
            run_simulation!(s_cpu; nsteps = 2)
            run_simulation!(s_re; nsteps = 2)
            @test maximum(abs, s_re.ionosphere.Phi .- s_cpu.ionosphere.Phi) <= 1.0e-14
            @test maximum(abs, s_re.state.fields.B[ir..., :] .- s_cpu.state.fields.B[ir..., :]) <= 1.0e-14

            # Re-initializing with init_fields! resets stale Phi and wall_u to zero
            init_fields!(s_re; rho = 1.0, u = (0.0, 0.0, 0.0), p = 0.004, B = (0.0, 0.0, 0.0))
            @test maximum(abs, s_re.ionosphere.Phi) == 0.0
            @test maximum(abs, s_re.obstacles.links_f.wall_u) == 0.0
            @test maximum(abs, s_re.obstacles.solid_bmap.wall_u) == 0.0
        end
    end

    @testset "M-I Physics Extensions: Tilted Dipole, Planetary Corotation & Dynamic Auroral Conductance" begin
        # 1) Tilted dipole (30° in x-z plane): exact rotation invariance of mapped E = -u x B0 line integral
        psi = deg2rad(30.0)
        r_m = 0.25
        r_i = 0.125
        m_mag = 0.3 * r_m^3
        m_tilt = (-m_mag * sin(psi), 0.0, -m_mag * cos(psi)) # north magnetic pole tilted +30° toward +x
        dip_t = DipoleField(m_tilt, (0.0, 0.0, 0.0); r_min = 0.08)
        m_iono = IonosphereModel(; r_iono = r_i, r_sample = 0.45, n_theta = 32, n_phi = 64, sigma_P = 5.0, u_max = 100.0, dirichlet_equator = false)
        c_t = build_ionosphere_coupler(m_iono, nothing, nothing, CPU(); r_inner = r_m, dipole_moment = m_tilt)
        # Orthonormal frame check: R_dip' * R_dip == I, R_dip * e3 == -m_hat
        @test maximum(abs, transpose(c_t.R_dip) * c_t.R_dip .- SMatrix{3, 3, Float64}(1, 0, 0, 0, 1, 0, 0, 0, 1)) <= 1.0e-14
        @test maximum(abs, c_t.R_dip[:, 3] .- SVector(sin(psi), 0.0, cos(psi))) <= 1.0e-14

        # Set analytical Phi = sin(th_I) * sin(ph) in dipole frame => verify E ⋅ B0 == 0 & line integral in lab frame!
        for j in 1:(c_t.n_phi), i in 1:(c_t.n_theta)
            th = (i - 0.5) * c_t.dtheta
            ph = (j - 0.5) * c_t.dphi
            c_t.E_theta[i, j] = -(cos(th) * sin(ph)) / r_i
            c_t.E_phi[i, j] = -(cos(ph)) / r_i
        end
        th_arc = 0.65
        th_i_arc = asin(sqrt(r_i / r_m) * sin(th_arc))
        ph_a, ph_b = 0.2, 1.8
        n_int = 200
        dph_int = (ph_b - ph_a) / n_int
        int_ph = 0.0
        for k in 1:n_int
            ph = ph_a + (k - 0.5) * dph_int
            pos_dip = SVector(r_m * sin(th_arc) * cos(ph), r_m * sin(th_arc) * sin(ph), r_m * cos(th_arc))
            pos_lab = c_t.R_dip * pos_dip
            u_c = LingXiaoLBM.Ionosphere._map_convection_velocity(pos_lab, c_t, dip_t)
            B0 = evaluate_B0(dip_t, pos_lab, Val(3))
            @test abs(sum(u_c .* B0)) <= 1.0e-13 * sqrt(sum(B0 .^ 2))
            E_m = SVector(
                -(u_c[2] * B0[3] - u_c[3] * B0[2]),
                -(u_c[3] * B0[1] - u_c[1] * B0[3]),
                -(u_c[1] * B0[2] - u_c[2] * B0[1]),
            )
            e_ph_lab = c_t.R_dip * SVector(-sin(ph), cos(ph), 0.0)
            int_ph -= sum(E_m .* e_ph_lab) * (r_m * sin(th_arc) * dph_int)
        end
        dphi_exact = sin(th_i_arc) * (sin(ph_b) - sin(ph_a))
        @test abs(int_ph - dphi_exact) / abs(dphi_exact) < 0.02

        # Equatorial dipole (|e3[1]| == 1 >= 0.9 branch, dip_sign == +1) & general 3D tilt frame orthogonality
        for m_vec in ((m_mag, 0.0, 0.0), (0.6 * m_mag, -0.5 * m_mag, 0.6 * m_mag))
            c_orb = build_ionosphere_coupler(m_iono, nothing, nothing, CPU(); r_inner = r_m, dipole_moment = m_vec)
            @test maximum(abs, transpose(c_orb.R_dip) * c_orb.R_dip .- SMatrix{3, 3, Float64}(1, 0, 0, 0, 1, 0, 0, 0, 1)) <= 1.0e-14
            det_R = c_orb.R_dip[1, 1] * (c_orb.R_dip[2, 2] * c_orb.R_dip[3, 3] - c_orb.R_dip[2, 3] * c_orb.R_dip[3, 2]) -
                c_orb.R_dip[1, 2] * (c_orb.R_dip[2, 1] * c_orb.R_dip[3, 3] - c_orb.R_dip[2, 3] * c_orb.R_dip[3, 1]) +
                c_orb.R_dip[1, 3] * (c_orb.R_dip[2, 1] * c_orb.R_dip[3, 2] - c_orb.R_dip[2, 2] * c_orb.R_dip[3, 1])
            @test abs(det_R - 1.0) <= 1.0e-14
        end

        # 3D omega_corot + u_max velocity capping check
        m_cor3 = IonosphereModel(; r_iono = r_i, r_sample = 0.45, n_theta = 16, n_phi = 32, omega_corot = (0.2, -0.3, 0.5), u_max = 0.05)
        c_cor3 = build_ionosphere_coupler(m_cor3, nothing, nothing, CPU(); r_inner = r_m)
        u_cap = LingXiaoLBM.Ionosphere._corotation_velocity(SVector(0.25, 0.0, 0.0), c_cor3)
        @test abs(sqrt(sum(u_cap .^ 2)) - 0.05) <= 1.0e-14

        # 2) Planetary corotation on resting J_r = 0 plasma: exact rigid-body Ω × (r - c) on wall_u
        om_z = 0.16
        iono_cor = IonosphereModel(
            ; r_iono = 0.125, r_sample = 0.45, n_theta = 16, n_phi = 32,
            sigma_P = 5.0, omega_corot = om_z, u_max = 0.15, couple_every = 1,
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
        # At t = 0 (reset_ionosphere!), wall_u already matches exact rigid-body corotation Ω × r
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

        # 3) Dynamic auroral conductance enhancement: upward FAC boosts Σ_P -> reduces CPCP (conductance loading),
        #    and aurora_H reverses Hall sign with dipole polarity while vanishing at the exact magnetic equator
        function solve_with_aurora(ap::Float64, ah::Float64; dipole_moment = (0.0, 0.0, -1.0), dirichlet_eq::Bool = true)
            m = IonosphereModel(
                ; r_iono = 0.125, r_sample = 0.45, n_theta = 24, n_phi = 48,
                sigma_P = 3.0, sigma_H = 0.0, aurora_P = ap, aurora_H = ah, aurora_J0 = 0.5,
                dirichlet_equator = dirichlet_eq, tol = 1.0e-11,
            )
            c = build_ionosphere_coupler(m, nothing, nothing, CPU(); r_inner = 0.25, dipole_moment = dipole_moment)
            # Impose dipolar Region-1-like FAC pattern: J_r > 0 (upward) on dusk (sin φ < 0), J_r < 0 on dawn
            for j in 1:(c.n_phi), i in 1:(c.n_theta)
                th = (i - 0.5) * c.dtheta
                ph = (j - 0.5) * c.dphi
                c.h_Jr[i, j] = c.active[i, j] ? (-2.0 * sin(2 * th) * sin(ph)) : 0.0
            end
            LingXiaoLBM.Ionosphere._update_auroral_conductance!(c)
            solve_ionosphere_potential!(c, c.h_Jr)
            return c
        end
        c_base = solve_with_aurora(0.0, 0.0)
        c_aurP = solve_with_aurora(6.0, 0.0)
        c_aurPH_neg = solve_with_aurora(6.0, 4.0; dipole_moment = (0.0, 0.0, -1.0))
        c_aurPH_pos = solve_with_aurora(6.0, 4.0; dipole_moment = (0.0, 0.0, +1.0))
        c_aur_eq = solve_with_aurora(6.0, 4.0; dirichlet_eq = false)
        cp_base = compute_cross_polar_cap_potential(c_base)
        cp_aurP = compute_cross_polar_cap_potential(c_aurP)
        @test maximum(c_aurP.s_pp_ph) > maximum(c_base.s_pp_ph) + 1.0
        @test cp_aurP.north < 0.85 * cp_base.north # enhanced Pedersen conductance reduces CPCP
        @test cp_aurP.south < 0.85 * cp_base.south
        @test maximum(abs, c_aurPH_neg.Phi .- c_aurP.Phi) / maximum(abs, c_aurP.Phi) > 5.0e-3
        # Hall perturbation flips sign between Earth-like (dip_sign=-1) and positive (dip_sign=+1) dipoles
        @test maximum(abs, c_aurPH_neg.s_tp_th .+ c_aurPH_pos.s_tp_th) <= 1.0e-14
        dPhi_neg = c_aurPH_neg.Phi .- c_aurP.Phi
        dPhi_pos = c_aurPH_pos.Phi .- c_aurP.Phi
        cos_hall = sum(dPhi_neg .* dPhi_pos) / sqrt(sum(dPhi_neg .^ 2) * sum(dPhi_pos .^ 2))
        @test cos_hall < -0.5 # opposite-sign Hall potential rotation for dip_sign = -1 vs +1
        # Exact equatorial face (θ = π/2, B_0r = 0) has zero auroral Hall conductance regardless of Float64/Float32
        @test maximum(abs, c_aur_eq.s_tp_th[(c_aur_eq.n_theta ÷ 2) + 1, :]) == 0.0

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
            iono_e = IonosphereModel(
                ; r_iono = 0.125, r_sample = 0.45, n_theta = 16, n_phi = 32,
                sigma_P = 4.0, sigma_H = (th, ph) -> 1.5 * cos(th),
                aurora_P = 4.0, aurora_H = 2.0, aurora_J0 = 0.05,
                omega_corot = (0.0, 0.0, 0.05),
                couple_every = 2, u_max = 0.08, dirichlet_equator = true, tol = 1.0e-11,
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
        @test maximum(abs, se_cpu.ionosphere.Phi .- se_ka.ionosphere.Phi) <= 1.0e-12

        # 0 B CPU steady-state allocations even with tilted dipole + corotation + dynamic auroral conductance!
        step!(se_cpu) # warmup
        step!(se_cpu)
        alloc_e = @allocated step!(se_cpu)
        @test alloc_e == 0

        # 2-rank SimulatedMPIComm parity
        se_ref = build_ext_mi(false, nothing, nothing)
        sims_e = run_simulated_ranks(c -> build_ext_mi(false, c, (2, 1, 1)), make_simulated_comms(2))
        for sr in sims_e
            @test maximum(abs, sr.ionosphere.Phi .- se_ref.ionosphere.Phi) <= 1.0e-12
        end

        # JLD2 checkpoint round-trip bitwise parity
        mktempdir() do tmpd
            ck = joinpath(tmpd, "mi_ext_ckpt.jld2")
            save_checkpoint(se_ref, ck)
            se_rl = load_checkpoint(ck, CPU())
            @test se_rl.ionosphere.R_dip == se_ref.ionosphere.R_dip
            @test se_rl.ionosphere.omega_corot == se_ref.ionosphere.omega_corot
            @test se_rl.ionosphere.aurora_P == se_ref.ionosphere.aurora_P
            run_simulation!(se_ref; nsteps = 2)
            run_simulation!(se_rl; nsteps = 2)
            @test maximum(abs, se_ref.ionosphere.Phi .- se_rl.ionosphere.Phi) == 0.0
            @test maximum(abs, se_ref.state.fields.B .- se_rl.state.fields.B) == 0.0
        end
    end
end
