using KernelAbstractions: CPU
using LingXiaoLBM
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

function run_magnetosphere_mi_coupling_3d()
    print_header("3D3C Supersonic Southward-IMF Magnetosphere-Ionosphere Coupling Showcase")

    N = example_grid((64, 48, 48), (16, 12, 12))
    nsteps = example_steps(180)

    r_sph = 0.25
    r_cav = 0.65
    rho_inf = 1.0
    u_inf = 0.15
    p_inf = 0.0009
    p_wall = 0.015
    Bz_imf = -0.018
    B_surf = 1.0

    dip = DipoleField((0.0, 0.0, -B_surf * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.08)
    obs = SphereObstacle(
        (0.0, 0.0, 0.0), r_sph;
        hydro_bc = :magnetosphere_inner,
        rho_wall = 1.0,
        p_wall = p_wall,
        magnetic_bc = :conducting,
    )
    iono = IonosphereModel(
        ;
        r_iono = 0.125,
        r_sample = 0.4,
        n_theta = 32,
        n_phi = 64,
        sigma_P = 5.0,
        sigma_H = (th, ph) -> 2.0 * cos(th),
        couple_every = 2,
        u_max = 0.08,
        dirichlet_equator = true,
        tol = 1.0e-11,
    )
    bcs = DomainBoundaries(
        3;
        faces = (
            SupersonicInflowBoundary(rho_inf, (u_inf, 0.0, 0.0), p_inf; dim = 3, B_in = (0.0, 0.0, Bz_imf)),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )

    sim = Simulation(
        CPU();
        dim = 3,
        n_comp = 3,
        N = N,
        bounds = ((-1.6, 2.4), (-1.5, 1.5), (-1.5, 1.5)),
        bcs = bcs,
        mhd = true,
        tau_g = 0.54,
        mu_visc = 0.002,
        compressible = true,
        compressible_scheme = :vectorial,
        boris_cA = 0.22,
        tau_v = 0.535,
        gamma = 5.0 / 3.0,
        glm = true,
        shock_sensor = true,
        field_splitting = dip,
        obstacles = obs,
        ionosphere = iono,
    )

    init_fields!(
        sim;
        rho = rho_inf,
        u = x -> begin
            r = hypot(x[1], x[2], x[3])
            fac = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
            return (u_inf * fac, 0.0, 0.0)
        end,
        p = x -> begin
            r = hypot(x[1], x[2], x[3])
            fac = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
            return p_wall * (1.0 - fac) + p_inf * fac
        end,
        B = (0.0, 0.0, Bz_imf),
    )

    run_simulation!(sim; nsteps = nsteps)

    ir = interior_ranges(sim.grid)
    rho_max = maximum(sim.state.fields.rho[ir...])
    cpcp = compute_cross_polar_cap_potential(sim)
    u_conv_max = maximum(abs, sim.obstacles.links_f.wall_u)
    M_inf = u_inf / sqrt((5.0 / 3.0) * p_inf / rho_inf)
    M_A = u_inf / abs(Bz_imf)

    @printf(
        "Grid=%dx%dx%d, steps=%d, M_inf=%.2f, M_A=%.2f: rho_max=%.3f, CPCP_N=%.4e, CPCP_S=%.4e, max|u_conv|=%.4e, floor_hits=%d\n",
        N[1], N[2], N[3], nsteps, M_inf, M_A, rho_max, cpcp.north, cpcp.south, u_conv_max, sim.work.floor_hits[1],
    )
    print_summary(sim; title = "3D3C Magnetosphere-Ionosphere Coupling")
    return nothing
end

run_magnetosphere_mi_coupling_3d()
