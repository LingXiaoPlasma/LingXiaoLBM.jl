using KernelAbstractions: CPU
using LingXiaoLBM
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

function run_harris_reconnection()
    print_header("2D2C Resistive Harris Current Sheet Magnetic Reconnection")

    Lx = 12.8
    Ly = 6.4
    lam = 0.5
    B0 = 0.13
    T0 = 0.65
    rho_inf = 0.6
    R_gas = 1.0 / 3.0
    gamma = 5.0 / 3.0
    psi0 = 0.06 * B0 * lam
    kx = 2.0 * pi / Lx
    ky = pi / Ly

    N = example_grid((128, 64), (32, 16))
    w_y = ConductingWallBoundary((0.0, 0.0); Bn_wall = 0.0)
    bcs = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w_y, w_y))

    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = N,
        bounds = ((-Lx / 2, Lx / 2), (-Ly / 2, Ly / 2)),
        collision = HRRCollision(; tau = 0.54, sigma = 0.95),
        bcs = bcs,
        mhd = true,
        tau_g = 0.518,
        compressible = true,
        gamma = gamma,
        R_gas = R_gas,
        cubic_defect = true,
        shock_sensor = false,
        glm = true,
    )

    rho_fn = x -> rho_inf + (B0 * B0 / (2.0 * R_gas * T0)) * sech(x[2] / lam)^2
    p_fn = x -> rho_fn(x) * R_gas * T0
    B_fn = x -> (
        B0 * tanh(x[2] / lam) - psi0 * ky * cos(kx * x[1]) * sin(ky * x[2]),
        psi0 * kx * sin(kx * x[1]) * cos(ky * x[2]),
    )
    init_fields!(sim; rho = rho_fn, u = (0.0, 0.0), p = p_fn, B = B_fn)

    rec0 = compute_reconnection_rate(sim; x_point = (0.0, 0.0))
    nsteps = example_steps(400)
    run_simulation!(sim; nsteps = nsteps)
    rec1 = compute_reconnection_rate(sim; x_point = (0.0, 0.0))

    @printf(
        "Harris (%dx%d, %d steps): flux0=%.6e -> flux1=%.6e, Jz_X=%.6e, E_rec=%.3e\n",
        N[1],
        N[2],
        nsteps,
        Float64(rec0.reconnected_flux),
        Float64(rec1.reconnected_flux),
        Float64(rec1.Jz_xpoint),
        Float64(rec1.E_rec),
    )
    print_summary(sim; title = "Harris Reconnection")
    return nothing
end

run_harris_reconnection()
