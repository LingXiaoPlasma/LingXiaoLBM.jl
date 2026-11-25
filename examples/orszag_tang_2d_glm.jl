using KernelAbstractions: CPU
using LingXiaoLBM
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

function run_orszag_tang_2d_glm()
    print_header("2D2C Compressible Orszag-Tang MHD Vortex (D2Q9+D2Q9 + D2Q5 GLM)")

    N = example_grid((128, 128), (24, 24))
    Nx = N[1]
    gamma = 5 / 3
    a0 = 0.25
    p0 = a0 * a0 / gamma
    u0 = 0.6 * a0
    B0 = 0.6 * u0
    nsteps = example_steps(round(Int, 0.5 / (u0 / Nx)))

    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = N,
        bounds = ((0.0, 1.0), (0.0, 1.0)),
        collision = HRRCollision(; tau = 0.515, sigma = 0.98),
        mhd = true,
        tau_g = 0.515,
        compressible = true,
        gamma = gamma,
        cubic_defect = true,
        shock_sensor = true,
        glm = true,
        glm_alpha = 0.08,
    )
    init_fields!(
        sim;
        rho = 1.0,
        u = x -> (-u0 * sin(2 * pi * x[2]), u0 * sin(2 * pi * x[1])),
        p = p0,
        B = x -> (-B0 * sin(2 * pi * x[2]), B0 * sin(4 * pi * x[1])),
    )
    run_simulation!(sim; nsteps = nsteps)

    divb = compute_divergence_B(sim)
    @printf(
        "Orszag-Tang 2D2C (%dx%d, %d steps): floor_hits=%d relL2(divB)=%.3e\n",
        N[1],
        N[2],
        nsteps,
        Int(sim.work.floor_hits[1]),
        Float64(divb.rel_l2),
    )
    print_summary(sim; title = "Orszag-Tang GLM")
    return nothing
end

run_orszag_tang_2d_glm()
