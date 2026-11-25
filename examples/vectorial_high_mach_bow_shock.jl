using KernelAbstractions: CPU
using LingXiaoLBM
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

function _bow_shock_x(sim::Simulation)
    ir = interior_ranges(sim.grid)
    h = sim.grid.halo
    j_mid = first(ir[2]) + div(length(ir[2]), 2)
    for ix in ir[1]
        sim.obstacles.solid_mask[ix, j_mid] && break
        if sim.state.fields.rho[ix, j_mid] > 1.5
            return cell_coord(sim.grid, 1, ix - h)
        end
    end
    return Inf
end

function run_vectorial_high_mach_bow_shock()
    print_header("High-Mach Vectorial Boris-MHD Bow Shock Past a Magnetized Dipole (M=8, M_A=8)")

    # Isotropic dx in both full (4.2/140 = 0.03, 3.0/100 = 0.03) and smoke (4.2/28 = 0.15, 3.0/20 = 0.15) modes
    N = example_grid((140, 100), (28, 20))
    bounds = ((-2.0, 2.2), (-1.5, 1.5))
    rho_in = 1.0
    u_inf = 0.24
    c_s = 0.03
    M_inf = u_inf / c_s # 8.0
    gamma = 5 / 3
    p_in = rho_in * c_s^2 / gamma
    b_imf = 0.03 # M_A = u_inf / b_imf = 8.0
    R_obs = 0.25
    c_obs = (0.0, 0.0)
    dx = (bounds[1][2] - bounds[1][1]) / N[1]
    D_lat = 2.0 * R_obs / dx
    mu_lat = u_inf * D_lat / 80.0
    tau_g = 0.5 + 3.0 * mu_lat

    # Strong inner dipole (B_surf = 0.6 > c_s,m) stabilized with Boris Alfven limiter (boris_cA = 0.35)
    b_surf = 0.6
    dip = LineDipole2D((0.0, -b_surf * R_obs^2), c_obs; r_min = 0.1)
    obs = CylinderObstacle(c_obs, R_obs; thermal_bc = :adiabatic, magnetic_bc = :insulating)
    bcs = DomainBoundaries(
        2;
        faces = (
            SupersonicInflowBoundary(
                rho_in, (u_inf, 0.0), p_in; B_in = (0.0, b_imf), dim = 2, n_comp = 2
            ),
            ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1),
            ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1),
            ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1),
        ),
    )

    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = N,
        bounds = bounds,
        bcs = bcs,
        obstacles = obs,
        mhd = true,
        field_splitting = dip,
        tau_g = tau_g,
        constant_transport = true,
        mu_visc = mu_lat,
        compressible = true,
        compressible_scheme = :vectorial,
        boris_cA = 0.35,
        tau_v = 0.505,
        gamma = gamma,
        glm = true,
        shock_sensor = true,
    )

    r_cav = 0.65
    init_fields!(
        sim;
        rho = rho_in,
        u = x -> begin
            r = hypot(x[1] - c_obs[1], x[2] - c_obs[2])
            s = clamp((r - R_obs) / (r_cav - R_obs), 0.0, 1.0)^2
            return (u_inf * s, 0.0)
        end,
        p = p_in,
        B = x -> begin
            r = hypot(x[1] - c_obs[1], x[2] - c_obs[2])
            s = clamp((r - R_obs) / (r_cav - R_obs), 0.0, 1.0)^2
            return (0.0, b_imf * s)
        end,
    )

    nsteps = example_steps(360)
    run_simulation!(sim; nsteps = nsteps)

    ir = interior_ranges(sim.grid)
    fluid = [!sim.obstacles.solid_mask[ix, iy] for ix in ir[1], iy in ir[2]]
    rho_fluid = sim.state.fields.rho[ir...][fluid]
    p_fluid = sim.state.fields.p[ir...][fluid]
    x_shock = _bow_shock_x(sim)
    F = compute_obstacle_force(sim; include_maxwell = true)

    @printf(
        "Vectorial Bow Shock (%dx%d, M=%.1f, %d steps): floor_hits=%d max(rho)=%.3f max(p/p_in)=%.1f x_shock=%.3f F=(%.4e, %.4e)\n",
        N[1],
        N[2],
        M_inf,
        nsteps,
        Int(sim.work.floor_hits[1]),
        maximum(rho_fluid),
        maximum(p_fluid) / p_in,
        x_shock,
        Float64(F[1]),
        Float64(F[2]),
    )
    print_summary(sim; title = "High-Mach Vectorial Bow Shock")
    return nothing
end

run_vectorial_high_mach_bow_shock()
