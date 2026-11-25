using KernelAbstractions: CPU
using LingXiaoLBM
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

function run_nested_magnetosphere_3d()
    print_header("3-Level (4:1) Nested 3D3C Magnetosphere-Ionosphere Coupling Showcase")

    is_smoke = get(ENV, "LBM_SMOKE", "0") == "1"
    N0 = is_smoke ? (20, 16, 16) : (40, 32, 32)
    nsteps = is_smoke ? 6 : 45
    ref = is_smoke ?
        NestedRefinementConfig(
            NestedBox((3:12, 5:12, 5:12)),
            NestedBox((6:15, 5:12, 5:12)),
        ) :
        NestedRefinementConfig(
            NestedBox((5:24, 9:24, 9:24)),
            NestedBox((11:30, 9:24, 9:24)),
        )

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
        n_theta = 24,
        n_phi = 48,
        sigma_P = 5.0,
        sigma_H = (th, ph) -> 2.0 * cos(th),
        couple_every = 4,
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
        N = N0,
        bounds = ((-3.0, 7.0), (-4.0, 4.0), (-4.0, 4.0)),
        bcs = bcs,
        mhd = true,
        tau_g = 0.51,
        mu_visc = 0.0005,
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
        refinement = ref,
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

    l2 = finest_level(sim)
    ir2 = interior_ranges(l2.grid)
    rho_max_l2 = maximum(l2.state.fields.rho[ir2...])
    cpcp = compute_cross_polar_cap_potential(sim)
    fh = ntuple(l -> level_sim(sim, l - 1).work.floor_hits[1], num_levels(sim))
    total_cells = sum(prod(level_sim(sim, l - 1).grid.N) for l in 1:num_levels(sim))
    equiv_cells = prod(N0) * (4^3)

    @printf(
        "Levels=%d (dx=%.4f -> %.4f, %.1fx cell savings), coarse_steps=%d (fine_steps=%d): rho_max_L2=%.3f, CPCP_N=%.4e, CPCP_S=%.4e, floor_hits=%s\n",
        num_levels(sim), sim.grid.dx, l2.grid.dx, equiv_cells / total_cells,
        sim.step, l2.step, rho_max_l2, cpcp.north, cpcp.south, string(fh),
    )
    print_summary(sim; title = "3-Level Nested 3D Magnetosphere (Root Level 0)")
    return nothing
end

run_nested_magnetosphere_3d()
