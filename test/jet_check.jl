# ==============================================================================
# Advisory JET type-stability & inference check
#
# Run locally with:
#   julia --threads=4 --heap-size-hint=4G --project=@jet test/jet_check.jl
# ==============================================================================

using IonosphereElectrodynamics
using LingXiaoLBM
using KernelAbstractions: CPU
using JET

function _build_hydro_sim(dim::Int, coll)
    N = ntuple(_ -> 6, dim)
    sim = Simulation(; dim = dim, N = N, collision = coll)
    init_fields!(sim; rho = 1.0, u = ntuple(d -> d == 1 ? 0.01 : 0.0, dim))
    return sim
end

_run_step(sim) = step!(sim)

function main()
    report = JET.report_package(LingXiaoLBM; toplevel_logger = nothing)
    reports = JET.get_reports(report)
    println("JET package reports for LingXiaoLBM: ", length(reports))
    for r in reports
        println(r)
    end

    colls = (
        BGKCollision(; tau = 0.8),
        TRTCollision(; tau = 0.8),
        MRTCollision(; tau = 0.8),
        HRRCollision(; tau = 0.8),
    )

    for dim in (1, 2, 3), coll in colls
        sim = _build_hydro_sim(dim, coll)
        JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim)
    end

    # Non-periodic Hydro BCs (2D)
    bcs2_open = DomainBoundaries(
        2;
        faces = (
            RegularizedInflowBoundary(x -> (0.01 * x[2] * (1.0 - x[2]), 0.0)),
            RegularizedOutflowBoundary(; rho_out = 1.0),
            BounceBackBoundary((0.0, 0.0)),
            FreeSlipBoundary(),
        ),
    )
    for coll in (TRTCollision(; tau = 0.8), HRRCollision(; tau = 0.8))
        sim_open = Simulation(
            ; dim = 2, N = (6, 6), bounds = ((0.0, 1.0), (0.0, 1.0)), collision = coll, bcs = bcs2_open
        )
        init_fields!(sim_open; rho = 1.0, u = (0.0, 0.0))
        JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_open)
    end

    # Unified D×C MHD & FieldSplitting (1D3C, 2D2C, 2D3C, 3D3C)
    for (dim, nc, N) in ((1, 3, 6), (2, 2, (6, 6)), (2, 3, (6, 6)), (3, 3, (6, 6, 6))),
            coll in (TRTCollision(; tau = 0.8), HRRCollision(; tau = 0.8))
        bg = UniformBackgroundField(ntuple(a -> a == 1 ? 0.04 : 0.0, nc))
        sim_mhd = Simulation(
            ;
            dim = dim,
            n_comp = nc,
            N = N,
            collision = coll,
            mhd = true,
            field_splitting = bg,
            tau_g = 0.75,
        )
        init_fields!(sim_mhd; rho = 1.0, u = 0.0, B = 0.0)
        JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_mhd)
    end

    # Hartmann Magnetic Wall BCs (Insulating & Conducting)
    for w in (
            InsulatingWallBoundary((0.0, 0.0); u_wall = (0.0, 0.0)),
            ConductingWallBoundary((0.0, 0.0); Bn_wall = 0.0),
        )
        bcs_h = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w, w))
        sim_h = Simulation(
            ;
            dim = 2,
            n_comp = 2,
            N = (4, 8),
            collision = TRTCollision(; tau = 1.4, magic = 3 / 16),
            forcing = ConstantBodyForce((1.0e-6, 0.0)),
            bcs = bcs_h,
            mhd = true,
            field_splitting = UniformBackgroundField((0.0, 0.05)),
            tau_g = 1.4,
        )
        init_fields!(sim_h; rho = 1.0, u = 0.0, B = 0.0)
        JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_h)
    end

    # Phase 2 Compressible Hydro + ThermalWallBoundary + Shock Sensor
    bcs_comp_th = DomainBoundaries(
        2;
        faces = (
            PeriodicBoundary(),
            PeriodicBoundary(),
            ThermalWallBoundary(:isothermal, 1.0; dim = 2, u_wall = (0.0, 0.0)),
            ThermalWallBoundary(:isothermal, 1.4; dim = 2, u_wall = (0.05, 0.0)),
        ),
    )
    sim_comp_th = Simulation(
        ;
        dim = 2,
        n_comp = 2,
        N = (6, 8),
        bounds = ((0.0, 0.75), (0.0, 1.0)),
        collision = HRRCollision(; tau = 0.65),
        bcs = bcs_comp_th,
        compressible = true,
        gamma = 1.4,
        cubic_defect = true,
        shock_sensor = true,
    )
    init_fields!(sim_comp_th; rho = 1.0, u = (0.02, 0.0), T = 1.0)
    JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_comp_th)

    # Phase 2 Compressible MHD + Lattice-GLM (1D3C, 2D2C, 3D3C)
    for (dim, nc, N) in ((1, 3, 8), (2, 2, (8, 8)), (3, 3, (6, 6, 6)))
        sim_cmhd_glm = Simulation(
            ;
            dim = dim,
            n_comp = nc,
            N = N,
            collision = HRRCollision(; tau = 0.6),
            mhd = true,
            tau_g = 0.6,
            compressible = true,
            gamma = 5 / 3,
            cubic_defect = true,
            shock_sensor = true,
            glm = true,
        )
        init_fields!(
            sim_cmhd_glm;
            rho = 1.0,
            u = ntuple(_ -> 0.02, nc),
            p = 0.1,
            B = ntuple(a -> a == 1 ? 0.05 : 0.02, nc),
        )
        JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_cmhd_glm)
    end

    # Phase 2 Compressible Galilean Shift U0 = (1, 0) + Open/FreeSlip BCs
    bcs_u0 = DomainBoundaries(
        2;
        faces = (
            SupersonicInflowBoundary(1.0, (0.95, 0.0), 0.38^2 / 1.4; dim = 2),
            ExtrapolationOutflowBoundary(),
            FreeSlipBoundary(),
            FreeSlipBoundary(),
        ),
    )
    sim_u0 = Simulation(
        ;
        dim = 2,
        n_comp = 2,
        N = (10, 6),
        bounds = ((0.0, 5.0 / 3.0), (0.0, 1.0)),
        collision = HRRCollision(; tau = 0.55),
        bcs = bcs_u0,
        compressible = true,
        gamma = 1.4,
        cubic_defect = true,
        shock_sensor = true,
        U0 = (1, 0),
    )
    init_fields!(sim_u0; rho = 1.0, u = (0.95, 0.0), p = 0.38^2 / 1.4)
    JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_u0)

    # Phase 3 SDF Obstacles & Bouzidi Curved-Wall Closures (Hydro & Compressible MHD + GLM)
    cyl_obs = CylinderObstacle((0.5, 0.5), 0.18; omega = 0.02, thermal_bc = :isothermal, T_wall = 1.05)
    for coll in (TRTCollision(; tau = 0.8), HRRCollision(; tau = 0.8))
        sim_obs = Simulation(
            ;
            dim = 2,
            N = (16, 16),
            bounds = ((0.0, 1.0), (0.0, 1.0)),
            collision = coll,
            obstacles = cyl_obs,
            obstacle_mode = :bouzidi_linear,
        )
        init_fields!(sim_obs; rho = 1.0, u = (0.01, 0.0))
        JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_obs)
    end
    sim_obs_cmhd = Simulation(
        ;
        dim = 2,
        n_comp = 3,
        N = (16, 16),
        bounds = ((0.0, 1.0), (0.0, 1.0)),
        collision = HRRCollision(; tau = 0.7),
        mhd = true,
        tau_g = 0.7,
        compressible = true,
        glm = true,
        shock_sensor = true,
        obstacles = cyl_obs,
    )
    init_fields!(sim_obs_cmhd; rho = 1.0, u = (0.01, 0.0, 0.0), T = 1.0, B = (0.02, 0.01, 0.0))
    JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_obs_cmhd)

    bcs_sponge = DomainBoundaries(
        2;
        faces = (
            RegularizedInflowBoundary((0.03, 0.0)),
            ExtrapolationOutflowBoundary(; sponge_width = 6, sigma_sponge = 0.2),
            BounceBackBoundary((0.0, 0.0)),
            BounceBackBoundary((0.0, 0.0)),
        ),
    )
    sim_sponge = Simulation(
        ;
        dim = 2,
        N = (16, 12),
        bounds = ((0.0, 1.0), (0.0, 0.75)),
        collision = HRRCollision(; tau = 0.6),
        bcs = bcs_sponge,
        obstacles = CylinderObstacle((0.35, 0.375), 0.12),
    )
    init_fields!(sim_sponge; rho = 1.0, u = (0.03, 0.0))
    JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_sponge)

    p_inf = 0.18^2 / (5 / 3)
    bcs_bow2 = DomainBoundaries(
        2;
        faces = (
            SupersonicInflowBoundary(1.0, (0.279, 0.0), p_inf; B_in = (0.0, 0.015), dim = 2, n_comp = 2),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )
    sim_mag_bow2 = Simulation(
        ;
        dim = 2,
        n_comp = 2,
        N = (16, 12),
        bounds = ((-2.0, 2.0), (-1.5, 1.5)),
        collision = HRRCollision(; tau = 0.56),
        bcs = bcs_bow2,
        mhd = true,
        tau_g = 0.58,
        compressible = true,
        gamma = 5 / 3,
        glm = true,
        shock_sensor = true,
        cubic_defect = true,
        field_splitting = LineDipole2D((0.0, -0.18 * 0.25^2), (-0.4, 0.0); r_min = 0.08),
        obstacles = CylinderObstacle((-0.4, 0.0), 0.25; thermal_bc = :adiabatic, magnetic_bc = :insulating),
    )
    init_fields!(sim_mag_bow2; rho = 1.0, u = (0.279, 0.0), p = p_inf, B = (0.0, 0.015))
    JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_mag_bow2)
    JET.@test_opt target_modules = (LingXiaoLBM,) compute_obstacle_force(sim_mag_bow2)
    JET.@test_opt target_modules = (LingXiaoLBM,) compute_obstacle_torque(sim_mag_bow2)

    bcs_bow3 = DomainBoundaries(
        3;
        faces = (
            SupersonicInflowBoundary(
                1.0, (0.279, 0.0, 0.0), p_inf; B_in = (0.0, 0.0, 0.015), dim = 3, n_comp = 3
            ),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )
    sim_mag_bow3 = Simulation(
        ;
        dim = 3,
        n_comp = 3,
        N = (12, 8, 8),
        bounds = ((-1.5, 1.5), (-1.0, 1.0), (-1.0, 1.0)),
        collision = HRRCollision(; tau = 0.56),
        bcs = bcs_bow3,
        mhd = true,
        tau_g = 0.58,
        compressible = true,
        gamma = 5 / 3,
        glm = true,
        shock_sensor = true,
        cubic_defect = true,
        field_splitting = DipoleField((0.0, 0.0, -0.2 * 0.3^3), (-0.3, 0.0, 0.0); r_min = 0.08),
        obstacles = SphereObstacle((-0.3, 0.0, 0.0), 0.3; thermal_bc = :adiabatic, magnetic_bc = :insulating),
    )
    init_fields!(sim_mag_bow3; rho = 1.0, u = (0.279, 0.0, 0.0), p = p_inf, B = (0.0, 0.0, 0.015))
    JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_mag_bow3)
    JET.@test_opt target_modules = (LingXiaoLBM,) compute_obstacle_force(sim_mag_bow3)
    JET.@test_opt target_modules = (LingXiaoLBM,) compute_obstacle_torque(sim_mag_bow3)

    JET.@test_opt target_modules = (LingXiaoLBM,) compute_total_mass(sim_obs_cmhd)
    JET.@test_opt target_modules = (LingXiaoLBM,) compute_total_energy(sim_obs_cmhd)
    JET.@test_opt target_modules = (LingXiaoLBM,) compute_divergence_B(sim_obs_cmhd)

    sim_vec_bow3 = Simulation(
        CPU();
        dim = 3,
        n_comp = 3,
        N = (16, 12, 12),
        bounds = ((-1.0, 1.0), (-0.75, 0.75), (-0.75, 0.75)),
        bcs = bcs_bow3,
        mhd = true,
        tau_g = 0.54,
        mu_visc = 0.002,
        compressible = true,
        compressible_scheme = :vectorial,
        boris_cA = 0.25,
        tau_v = 0.52,
        gamma = 5 / 3,
        glm = true,
        shock_sensor = true,
        field_splitting = DipoleField((0.0, 0.0, -0.2 * 0.3^3), (-0.3, 0.0, 0.0); r_min = 0.08),
        obstacles = SphereObstacle((-0.3, 0.0, 0.0), 0.3; thermal_bc = :adiabatic, magnetic_bc = :insulating),
    )
    init_fields!(sim_vec_bow3; rho = 1.0, u = (0.18, 0.0, 0.0), p = 0.002, B = (0.0, 0.0, 0.02))
    JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_vec_bow3)
    JET.@test_opt target_modules = (LingXiaoLBM,) compute_obstacle_force(sim_vec_bow3)
    JET.@test_opt target_modules = (LingXiaoLBM,) compute_obstacle_torque(sim_vec_bow3)

    bcs_stage1 = DomainBoundaries(
        2;
        faces = (
            SupersonicInflowBoundary(
                (x, t) -> (
                    rho = 1.0 + 0.05 * sin(0.2 * t + x[2]),
                    u = (0.2, 0.0),
                    p = 0.002,
                    B = (0.0, 0.02 * cos(0.1 * t)),
                );
                dim = 2, n_comp = 2,
            ),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )
    sim_stage1 = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = (16, 12),
        bounds = ((-1.0, 1.0), (-0.75, 0.75)),
        bcs = bcs_stage1,
        mhd = true,
        tau_g = 0.54,
        mu_visc = 0.002,
        compressible = true,
        compressible_scheme = :vectorial,
        boris_cA = 0.35,
        tau_v = 0.52,
        gamma = 5 / 3,
        glm = true,
        shock_sensor = true,
        field_splitting = LineDipole2D((0.0, -0.3 * 0.25^2), (-0.2, 0.0); r_min = 0.08),
        obstacles = CylinderObstacle(
            (-0.2, 0.0), 0.25;
            hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.002,
            magnetic_bc = :conducting,
        ),
    )
    init_fields!(sim_stage1; rho = 1.0, u = (0.2, 0.0), p = 0.002, B = (0.0, 0.02))
    JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_stage1)

    sim_hall_v = Simulation(
        CPU();
        dim = 2, n_comp = 3, N = (12, 12), bounds = ((0.0, 12.0), (0.0, 12.0)),
        mhd = true, tau_g = 0.6, mu_visc = 0.002, tau_v = 0.6,
        hall_di = 1.5, compressible = true, compressible_scheme = :vectorial,
        gamma = 5 / 3, glm = true, shock_sensor = false,
        field_splitting = UniformBackgroundField((0.05, 0.0, 0.0)),
    )
    init_fields!(sim_hall_v; rho = 1.0, u = (0.02, 0.01, 0.0), p = 0.2, B = (0.01, 0.02, 0.01))
    JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_hall_v)

    sim_mi3 = Simulation(
        CPU();
        dim = 3, n_comp = 3, N = (12, 12, 12),
        bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        mhd = true, tau_g = 0.56, mu_visc = 0.004, tau_v = 0.56,
        compressible = true, compressible_scheme = :vectorial,
        boris_cA = 0.35, gamma = 5 / 3, glm = true, shock_sensor = true,
        field_splitting = DipoleField((0.0, 0.0, -0.35 * 0.25^3), (0.0, 0.0, 0.0); r_min = 0.08),
        obstacles = SphereObstacle(
            (0.0, 0.0, 0.0), 0.25;
            hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.004,
            magnetic_bc = :conducting,
        ),
        ionosphere = IonosphereConfig(
            ; r_iono = 0.125, r_fac = 0.45, r_ib = 0.25, n_theta_hem = 7, n_phi = 24,
            conductance = UniformConductance(5.0, 1.0), couple_every = 1,
        ),
    )
    init_fields!(sim_mi3; rho = 1.0, u = (0.15, 0.0, 0.0), p = 0.004, B = (0.0, 0.0, -0.02))
    JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_mi3)

    sim_nest2 = Simulation(
        CPU();
        dim = 2, n_comp = 2, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)),
        collision = BGKCollision(; tau = 0.7),
        refinement = NestedRefinementConfig(NestedBox((5:12, 5:12))),
    )
    init_fields!(sim_nest2; rho = 1.0, u = (0.02, 0.01))
    JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_nest2)

    sim_dist = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = (16, 16),
        bounds = ((0.0, 1.0), (0.0, 1.0)),
        collision = HRRCollision(; tau = 0.56),
        mhd = true,
        tau_g = 0.56,
        compressible = true,
        gamma = 5 / 3,
        glm = true,
        shock_sensor = true,
        obstacles = CylinderObstacle((0.5, 0.5), 0.16),
        comm = SimulatedMPIComm(0, 1),
        procs = (1, 1),
    )
    init_fields!(sim_dist; rho = 1.0, u = (0.05, 0.0), p = 0.25, B = (0.0, 0.05))
    JET.@test_opt target_modules = (LingXiaoLBM,) _run_step(sim_dist)
    JET.@test_opt target_modules = (LingXiaoLBM,) compute_total_mass(sim_dist)
    JET.@test_opt target_modules = (LingXiaoLBM,) compute_divergence_B(sim_dist)
    JET.@test_opt target_modules = (LingXiaoLBM,) compute_obstacle_force(sim_dist)

    println("All JET.@test_opt checks passed!")
    return length(reports)
end

main()
