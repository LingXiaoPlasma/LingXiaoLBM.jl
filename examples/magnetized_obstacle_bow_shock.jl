using KernelAbstractions: CPU
using LingXiaoLBM
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

function run_magnetized_obstacle_bow_shock()
    print_header("Supersonic MHD Flow Past a Magnetized Dipole Cylinder (M=1.55)")

    N = example_grid((120, 90), (24, 18))
    bounds = ((-4.0, 4.0), (-3.0, 3.0))
    gamma = 5 / 3
    a_inf = 0.18
    M_inf = 1.55
    u_inf = M_inf * a_inf
    p_inf = a_inf^2 / gamma
    b_imf = 0.015
    R_obs = 0.25
    c_obs = (-0.6, 0.0)
    dx = (bounds[1][2] - bounds[1][1]) / N[1]
    D_lat = 2.0 * R_obs / dx
    mu_lat = u_inf * D_lat / 100.0
    tau_g = 0.5 + 3.0 * mu_lat

    b_surf = 0.25
    dip = LineDipole2D((0.0, -b_surf * R_obs^2), c_obs; r_min = 0.08)
    obs = CylinderObstacle(c_obs, R_obs; thermal_bc = :adiabatic, magnetic_bc = :insulating)
    bcs = DomainBoundaries(
        2;
        faces = (
            SupersonicInflowBoundary(
                1.0, (u_inf, 0.0), p_inf; B_in = (0.0, b_imf), dim = 2, n_comp = 2
            ),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )

    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = N,
        bounds = bounds,
        collision = HRRCollision(; tau = 0.56, sigma = 0.98),
        bcs = bcs,
        mhd = true,
        tau_g = tau_g,
        compressible = true,
        gamma = gamma,
        constant_transport = true,
        mu_visc = mu_lat,
        tau_max = 3.0,
        glm = true,
        glm_alpha = 0.15,
        shock_sensor = true,
        cubic_defect = true,
        field_splitting = dip,
        obstacles = obs,
    )
    init_fields!(
        sim;
        rho = 1.0,
        u = x -> begin
            r2 = (x[1] - c_obs[1])^2 + (x[2] - c_obs[2])^2
            s = clamp(1.0 - R_obs^2 / max(r2, R_obs^2), 0.0, 1.0)
            return (u_inf * s, 0.0)
        end,
        p = p_inf,
        B = (0.0, b_imf),
    )

    nsteps = example_steps(500)
    run_simulation!(sim; nsteps = nsteps)
    F = compute_obstacle_force(sim; include_maxwell = true)
    @printf(
        "Bow Shock (%dx%d, %d steps): floor_hits=%d F_obstacle=(%.4e, %.4e)\n",
        N[1],
        N[2],
        nsteps,
        Int(sim.work.floor_hits[1]),
        Float64(F[1]),
        Float64(F[2]),
    )
    print_summary(sim; title = "Magnetized Bow Shock")
    return nothing
end

run_magnetized_obstacle_bow_shock()
