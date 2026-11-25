using KernelAbstractions: CPU
using LingXiaoLBM
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

function _run_hall_harris_case(N, nsteps::Int, hall_di::Float64)
    Nx, Ny = N
    Lx, Ly = Float64(Nx), Float64(Ny)
    B0 = 0.1
    delta = 3.0 * (Ny / 64.0)
    p0 = 0.06
    psi_pert = 0.05 * B0 * Ly / (2.0 * pi)
    w_y = ConductingWallBoundary((0.0, 0.0, 0.0); Bn_wall = 0.0)
    bcs = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w_y, w_y))

    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 3,
        N = N,
        bounds = ((0.0, Lx), (0.0, Ly)),
        bcs = bcs,
        mhd = true,
        tau_g = 0.525,
        mu_visc = 0.0,
        tau_v = 0.525,
        hall_di = hall_di,
        compressible = true,
        compressible_scheme = :vectorial,
        gamma = 5.0 / 3.0,
        glm = true,
        shock_sensor = false,
    )

    init_fields!(
        sim;
        rho = x -> begin
            y = x[2] - 0.5 * Ly
            1.0 + 0.5 * (B0^2 / p0) * sech(y / delta)^2
        end,
        u = (0.0, 0.0, 0.0),
        p = x -> begin
            y = x[2] - 0.5 * Ly
            p0 + 0.5 * B0^2 * sech(y / delta)^2
        end,
        B = x -> begin
            xc = x[1] - 0.5 * Lx
            yc = x[2] - 0.5 * Ly
            bx = B0 * tanh(yc / delta) - psi_pert * (pi / Ly) * cos(2.0 * pi * xc / Lx) * sin(pi * yc / Ly)
            by = psi_pert * (2.0 * pi / Lx) * sin(2.0 * pi * xc / Lx) * cos(pi * yc / Ly)
            return (bx, by, 0.0)
        end,
    )

    rec0 = compute_reconnection_rate(sim; x_point = (0.5 * Lx, 0.5 * Ly))
    run_simulation!(sim; nsteps = nsteps)
    rec1 = compute_reconnection_rate(sim; x_point = (0.5 * Lx, 0.5 * Ly))
    ir = interior_ranges(sim.grid)
    Bz = sim.state.fields.B[ir..., 3]
    return sim, rec0, rec1, Bz, B0
end

function run_hall_reconnection()
    print_header("2D3C Hall-GEM Harris Current Sheet Reconnection (Quadrupolar B_z)")

    N = example_grid((128, 64), (32, 16))
    nsteps = example_steps(400)

    sim_res, rec0_r, rec1_r, Bz_r, B0 = _run_hall_harris_case(N, nsteps, 0.0)
    sim_hall, rec0_h, rec1_h, Bz_h, _ = _run_hall_harris_case(N, nsteps, 2.5)

    dflux_r = Float64(rec1_r.reconnected_flux - rec0_r.reconnected_flux)
    dflux_h = Float64(rec1_h.reconnected_flux - rec0_h.reconnected_flux)
    max_bz_r = maximum(abs, Bz_r)
    max_bz_h = maximum(abs, Bz_h)

    @printf(
        "Resistive (hall_di=0.0, %dx%d, %d steps): dFlux=%.5f, Jz_X=%.5f, max|Bz|=%.2e, floor_hits=%d\n",
        N[1], N[2], nsteps, dflux_r, Float64(rec1_r.Jz_xpoint), max_bz_r, sim_res.work.floor_hits[1],
    )
    @printf(
        "Hall MHD  (hall_di=2.5, %dx%d, %d steps): dFlux=%.5f, Jz_X=%.5f, max|Bz|=%.5f (%.2f%% of B0), floor_hits=%d\n",
        N[1], N[2], nsteps, dflux_h, Float64(rec1_h.Jz_xpoint), max_bz_h, 100.0 * max_bz_h / B0, sim_hall.work.floor_hits[1],
    )
    print_summary(sim_hall; title = "Hall-GEM Reconnection (hall_di=2.5)")
    return nothing
end

run_hall_reconnection()
