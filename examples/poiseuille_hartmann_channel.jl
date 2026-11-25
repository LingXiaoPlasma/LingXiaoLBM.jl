using KernelAbstractions: CPU
using LingXiaoLBM
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

function run_poiseuille_and_hartmann()
    print_header("2D Poiseuille & 1D2C/2D2C Hartmann Channel Flow")

    # 1. 2D1C Poiseuille channel flow (TRT magic = 3/16 for exact halfway wall)
    Ny = smoke_mode() ? 16 : 64
    N_p = (4, Ny)
    G_p = 1.0e-5
    tau_p = 0.8
    lat_p = D2Q9()
    nu_p = lat_p.cs2 * (tau_p - 0.5)
    bcs_p = DomainBoundaries(
        2;
        faces = (
            PeriodicBoundary(),
            PeriodicBoundary(),
            BounceBackBoundary((0.0, 0.0)),
            BounceBackBoundary((0.0, 0.0)),
        ),
    )
    sim_p = Simulation(
        CPU();
        dim = 2,
        N = N_p,
        lattice = lat_p,
        collision = TRTCollision(; tau = tau_p, magic = 3 / 16),
        forcing = ConstantBodyForce((G_p, 0.0)),
        forcing_scheme = GuoForcing(),
        bcs = bcs_p,
    )
    init_fields!(sim_p; rho = 1.0, u = (0.0, 0.0))
    steps_p = example_steps(8000)
    run_simulation!(sim_p; nsteps = steps_p)

    ir_p = interior_ranges(sim_p.grid)
    u_num_p = vec(sim_p.state.fields.u[sim_p.grid.halo + 1, ir_p[2], 1])
    y_c = [j - 0.5 for j in 1:Ny]
    u_ex_p = [G_p / (2 * nu_p) * y * (Ny - y) for y in y_c]
    rel_l2_p = sqrt(sum(abs2, u_num_p .- u_ex_p) / max(sum(abs2, u_ex_p), 1.0e-30))
    @printf("Poiseuille (Ny=%d, %d steps): u_center=%.6e, exact_inf=%.6e, relL2=%.3e\n", Ny, steps_p, maximum(u_num_p), maximum(u_ex_p), rel_l2_p)

    # 2. 2D2C Hartmann MHD channel (Ha = 5.0, insulating & conducting walls)
    Ha = 5.0
    Ny_h = smoke_mode() ? 16 : 96
    N_h = (2, Ny_h)
    L_half = Ny_h / 2
    tau_mag = 1.4
    mu0 = 1.0
    rho0 = 1.0
    G_h = 1.0e-6
    lat_h = D2Q9()
    lat_mh = D2Q5()
    nu_h = lat_h.cs2 * (tau_mag - 0.5)
    eta_h = lat_mh.cs2 * (tau_mag - 0.5)
    B0 = Ha * sqrt(mu0 * rho0 * nu_h * eta_h) / L_half
    w_ins = InsulatingWallBoundary((0.0, 0.0); u_wall = (0.0, 0.0))
    bcs_h = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w_ins, w_ins))
    sim_h = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = N_h,
        lattice = lat_h,
        magnetic_lattice = lat_mh,
        collision = TRTCollision(; tau = tau_mag, magic = 3 / 16),
        forcing = ConstantBodyForce((G_h, 0.0)),
        forcing_scheme = GuoForcing(),
        bcs = bcs_h,
        mhd = true,
        field_splitting = UniformBackgroundField((0.0, B0)),
        tau_g = tau_mag,
        mu0 = mu0,
    )
    init_fields!(sim_h; rho = rho0, u = 0.0, B = 0.0)
    steps_h = example_steps(25000)
    run_simulation!(sim_h; nsteps = steps_h)

    ir_h = interior_ranges(sim_h.grid)
    h_g = sim_h.grid.halo
    ux_h = vec(sim_h.state.fields.u[h_g + 1, ir_h[2], 1])
    s_coord = [(j - 0.5 - L_half) / L_half for j in 1:Ny_h]
    u_ex_h = [(G_h * L_half^2 / (rho0 * nu_h * Ha * tanh(Ha))) * (1.0 - cosh(Ha * s) / cosh(Ha)) for s in s_coord]
    rel_l2_h = sqrt(sum(abs2, ux_h .- u_ex_h) / max(sum(abs2, u_ex_h), 1.0e-30))
    @printf("Hartmann Ha=%.1f (Ny=%d, %d steps): u_max=%.6e, relL2=%.3e\n", Ha, Ny_h, steps_h, maximum(ux_h), rel_l2_h)
    print_summary(sim_h; title = "Hartmann End State")
    return nothing
end

run_poiseuille_and_hartmann()
