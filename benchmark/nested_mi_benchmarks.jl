# ==============================================================================
# LingXiaoLBM.jl Vectorial Boris/Hall, M-I Coupling & Static 2:1 Nested Benchmarks
#
# Run:
#   julia --startup-file=no --threads=1 --project=benchmark benchmark/nested_mi_benchmarks.jl
#   julia --startup-file=no --threads=4 --project=benchmark benchmark/nested_mi_benchmarks.jl
# ==============================================================================

using KernelAbstractions
using LingXiaoLBM
using Printf

function time_sim(sim::Simulation; warmup::Int = 3, nsteps::Int = 10)
    for _ in 1:warmup
        step!(sim)
    end
    alloc_b = @allocated step!(sim)
    t0 = time_ns()
    for _ in 1:nsteps
        step!(sim)
    end
    t_step = ((time_ns() - t0) * 1.0e-9) / nsteps
    return (t_step = t_step, ms = 1.0e3 * t_step, alloc_b = alloc_b)
end

function total_cells(sim::Simulation)
    s = prod(sim.grid.N)
    lvl = sim.fine
    while lvl isa NestedLevel
        s += prod(lvl.sim.grid.N)
        lvl = lvl.sim.fine
    end
    return s
end

function run_single_level_suite()
    println("-"^92)
    @printf(
        "%-42s | %9s | %8s | %8s | %8s\n",
        "Single-Level 3D3C Case (32^3, Float64)", "ms/step", "MLUPS", "Alloc(B)", "Floor",
    )
    println("-"^92)

    N3 = (32, 32, 32)
    nc = prod(N3)

    # 1. Vectorial Boris-MHD + GLM
    s_vec = Simulation(
        CPU();
        dim = 3,
        n_comp = 3,
        N = N3,
        collision = BGKCollision(; tau = 0.6),
        mhd = true,
        tau_g = 0.6,
        compressible = true,
        compressible_scheme = :vectorial,
        tau_v = 0.6,
        gamma = 5 / 3,
        glm = true,
        boris_cA = 0.25,
    )
    init_fields!(s_vec; rho = 1.0, u = (0.04, 0.0, 0.0), p = 0.02, B = (0.03, 0.01, -0.02))
    r = time_sim(s_vec; nsteps = 10)
    @printf(
        "%-42s | %9.2f | %8.2f | %8d | %8d\n",
        "Vectorial Boris-MHD + GLM", r.ms, nc / (1.0e6 * r.t_step), r.alloc_b, s_vec.work.floor_hits[1],
    )

    # 2. Vectorial Boris + Hall MHD + GLM
    s_hall = Simulation(
        CPU();
        dim = 3,
        n_comp = 3,
        N = N3,
        collision = BGKCollision(; tau = 0.6),
        mhd = true,
        tau_g = 0.6,
        compressible = true,
        compressible_scheme = :vectorial,
        tau_v = 0.6,
        gamma = 5 / 3,
        glm = true,
        boris_cA = 0.25,
        hall_di = 0.15,
    )
    init_fields!(s_hall; rho = 1.0, u = (0.04, 0.0, 0.0), p = 0.02, B = (0.03, 0.01, -0.02))
    r = time_sim(s_hall; nsteps = 10)
    @printf(
        "%-42s | %9.2f | %8.2f | %8d | %8d\n",
        "Vectorial Boris + Hall MHD + GLM", r.ms, nc / (1.0e6 * r.t_step), r.alloc_b, s_hall.work.floor_hits[1],
    )

    # 3. Vectorial Dipole + Tilted M-I (Corotation + Auroral Conductance)
    s_mi = Simulation(
        CPU();
        dim = 3,
        n_comp = 3,
        N = N3,
        bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        collision = BGKCollision(; tau = 0.6),
        mhd = true,
        tau_g = 0.6,
        compressible = true,
        compressible_scheme = :vectorial,
        tau_v = 0.6,
        gamma = 5 / 3,
        glm = true,
        boris_cA = 0.25,
        field_splitting = DipoleField(
            (0.05 * sind(30.0), 0.0, -0.05 * cosd(30.0)),
            (0.0, 0.0, 0.0);
            r_min = 0.5,
        ),
        obstacles = SphereObstacle((0.0, 0.0, 0.0), 0.75; hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.02),
        ionosphere = IonosphereConfig(;
            r_ib = 0.75,
            conductance = AuroralConductance(
                UniformConductance(5.0, 2.0);
                sigma_P_max = 3.0, hall_ratio = 0.5, fac_scale = 0.05, mode = :saturating,
            ),
            n_theta_hem = 9,
            n_phi = 32,
            omega_corot = 0.01,
        ),
    )
    init_fields!(s_mi; rho = 1.0, u = (0.04, 0.0, 0.0), p = 0.02, B = (0.0, 0.0, -0.01))
    r = time_sim(s_mi; nsteps = 10)
    @printf(
        "%-42s | %9.2f | %8.2f | %8d | %8d\n",
        "Vectorial 30deg Dipole + M-I (Corot+Aur)", r.ms, nc / (1.0e6 * r.t_step), r.alloc_b, s_mi.work.floor_hits[1],
    )
    return nothing
end

function run_nested_suite()
    println("-"^92)
    @printf(
        "%-42s | %9s | %8s | %8s | %8s\n",
        "Static 2:1 Nested Refinement Case", "ms/cstep", "Cells", "Alloc(B)", "Reflux",
    )
    println("-"^92)

    function build_nested_2d(refinement)
        s = Simulation(
            CPU();
            dim = 2,
            n_comp = 2,
            N = (64, 64),
            bounds = ((0.0, 1.0), (0.0, 1.0)),
            collision = BGKCollision(; tau = 0.6),
            mhd = true,
            tau_g = 0.6,
            compressible = true,
            compressible_scheme = :vectorial,
            tau_v = 0.6,
            gamma = 5 / 3,
            glm = true,
            refinement = refinement,
        )
        init_fields!(s; rho = 1.0, u = (0.04, -0.02), p = 0.02, B = (0.02, -0.02))
        return s
    end

    lvl2_noreflux = NestedRefinementConfig(NestedBox(((0.25, 0.75), (0.25, 0.75))); reflux = false)
    lvl2_reflux = NestedRefinementConfig(NestedBox(((0.25, 0.75), (0.25, 0.75))); reflux = true)
    lvl3_reflux = NestedRefinementConfig(
        [
            NestedBox(((0.25, 0.75), (0.25, 0.75))),
            NestedBox(((0.375, 0.625), (0.375, 0.625))),
        ];
        reflux = true,
    )

    for (label, ref, rflag, nsteps) in (
            ("2D2C 1-level uniform (64^2)", nothing, "n/a", 15),
            ("2D2C 2-level nested (64^2 + 64^2)", lvl2_noreflux, "off", 10),
            ("2D2C 2-level nested (64^2 + 64^2)", lvl2_reflux, "on", 10),
            ("2D2C 3-level nested (64^2 x 3)", lvl3_reflux, "on", 8),
        )
        s = build_nested_2d(ref)
        r = time_sim(s; nsteps = nsteps)
        @printf("%-42s | %9.2f | %8d | %8d | %8s\n", label, r.ms, total_cells(s), r.alloc_b, rflag)
    end

    function build_nested_3d(refinement)
        s = Simulation(
            CPU();
            dim = 3,
            n_comp = 3,
            N = (24, 24, 24),
            bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            collision = BGKCollision(; tau = 0.6),
            mhd = true,
            tau_g = 0.6,
            compressible = true,
            compressible_scheme = :vectorial,
            tau_v = 0.6,
            gamma = 5 / 3,
            glm = true,
            boris_cA = 0.25,
            field_splitting = DipoleField((0.0, 0.0, -0.05), (0.0, 0.0, 0.0); r_min = 0.5),
            obstacles = SphereObstacle((0.0, 0.0, 0.0), 0.7; hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.02),
            ionosphere = IonosphereConfig(;
                r_ib = 0.7, conductance = UniformConductance(5.0, 2.0), n_theta_hem = 7, n_phi = 16,
            ),
            refinement = refinement,
        )
        init_fields!(s; rho = 1.0, u = (0.04, 0.0, 0.0), p = 0.02, B = (0.0, 0.0, -0.01))
        return s
    end

    lvl3d_noreflux = NestedRefinementConfig(NestedBox(((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))); reflux = false)
    lvl3d_reflux = NestedRefinementConfig(NestedBox(((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))); reflux = true)
    for (label, ref, rflag, nsteps) in (
            ("3D3C 1-level M-I (24^3)", nothing, "n/a", 8),
            ("3D3C 2-level nested M-I (24^3 + 24^3)", lvl3d_noreflux, "off", 5),
            ("3D3C 2-level nested M-I (24^3 + 24^3)", lvl3d_reflux, "on", 5),
        )
        s = build_nested_3d(ref)
        r = time_sim(s; nsteps = nsteps)
        @printf("%-42s | %9.2f | %8d | %8d | %8s\n", label, r.ms, total_cells(s), r.alloc_b, rflag)
    end
    return nothing
end

function main()
    println("="^92)
    @printf(
        "LingXiaoLBM.jl Vectorial, M-I & Nested Benchmarks | Threads = %d | Julia %s\n",
        Threads.nthreads(),
        string(VERSION),
    )
    run_single_level_suite()
    run_nested_suite()
    println("="^92)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
