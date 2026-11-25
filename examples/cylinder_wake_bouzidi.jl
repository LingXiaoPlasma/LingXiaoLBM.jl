using KernelAbstractions: CPU
using LingXiaoLBM
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

function run_cylinder_wake()
    print_header("Schäfer-Turek 2D Cylinder Wake (Curved Bouzidi + Sponge Outflow)")

    L = 2.2
    R = 0.05
    xc = 0.2
    yc = 0.2
    N = example_grid((220, 41), (44, 10))
    H = smoke_mode() ? N[2] * (L / N[1]) : 0.41
    dx = L / N[1]
    D_c_lat = 2.0 * R / dx
    U_mean = 0.02
    U_max = 1.5 * U_mean
    Re = 20.0
    nu_lat = U_mean * D_c_lat / Re
    tau = 0.5 + 3.0 * nu_lat

    bcs = DomainBoundaries(
        2;
        faces = (
            RegularizedInflowBoundary(x -> (4.0 * U_max * x[2] * (H - x[2]) / (H * H), 0.0)),
            ExtrapolationOutflowBoundary(; sponge_width = min(16, N[1] ÷ 4), sigma_sponge = 0.15),
            BounceBackBoundary((0.0, 0.0)),
            BounceBackBoundary((0.0, 0.0)),
        ),
    )
    obs = CylinderObstacle((xc, yc), R)
    sim = Simulation(
        CPU();
        dim = 2,
        N = N,
        bounds = ((0.0, L), (0.0, H)),
        collision = TRTCollision(; tau = tau, magic = 3 / 16),
        bcs = bcs,
        obstacles = obs,
    )
    init_fields!(sim; rho = 1.0, u = (U_mean, 0.0))

    nsteps = example_steps(4000)
    force_cb = ObstacleForceCallback(max(1, nsteps ÷ 4))
    run_simulation!(sim; nsteps = nsteps, callbacks = (force_cb,))

    F = compute_obstacle_force(sim)
    C_D = 2.0 * Float64(F[1]) / (1.0 * U_mean^2 * D_c_lat)
    C_L = 2.0 * Float64(F[2]) / (1.0 * U_mean^2 * D_c_lat)
    @printf("Cylinder Wake (%dx%d, %d steps): Fx=%.6e Fy=%.6e C_D=%.4f C_L=%.4f\n", N[1], N[2], nsteps, F[1], F[2], C_D, C_L)
    print_summary(sim; title = "Cylinder Wake")
    return nothing
end

run_cylinder_wake()
