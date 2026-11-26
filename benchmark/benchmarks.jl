using BenchmarkTools
using KernelAbstractions
using LingXiaoLBM

const SUITE = BenchmarkGroup()

function ideal_bytes_per_lu(sim::Simulation{D, C, FT, HasMHD}) where {D, C, FT, HasMHD}
    qf = length(sim.lattice.w)
    is_vec = sim.comp_params !== nothing && sim.comp_params.scheme === :vectorial
    if is_vec
        q_hydro = (C + 2) * qf
    else
        qt = (C > D && sim.comp_params === nothing) ? (C - D) * length(sim.transverse_lattice.w) : 0
        qh = sim.comp_params === nothing ? 0 : qf
        q_hydro = qf + qt + qh
    end
    qm = HasMHD ? (C + (!isempty(sim.state.fields.psi) ? 1 : 0)) * length(sim.magnetic_lattice.w) : 0
    return 2 * (q_hydro + qm) * sizeof(FT)
end

function step_allocations(sim::Simulation; warmup::Int = 2)
    for _ in 1:warmup
        step!(sim)
    end
    return @allocated step!(sim)
end

function check_allocations()
    s1 = Simulation(CPU(); dim = 1, N = 64, collision = BGKCollision(; tau = 0.8))
    init_fields!(s1; rho = 1.0, u = (0.01,))

    s2 = Simulation(CPU(); dim = 2, N = (16, 16), collision = HRRCollision(; tau = 0.8))
    init_fields!(s2; rho = 1.0, u = (0.01, -0.01))

    s2_mhd = Simulation(
        CPU(); dim = 2, n_comp = 3, N = (16, 16), collision = HRRCollision(; tau = 0.7), mhd = true, tau_g = 0.7
    )
    init_fields!(s2_mhd; rho = 1.0, u = (0.01, 0.0, 0.0), B = (0.02, 0.0, 0.01))

    s3_cmhd = Simulation(
        CPU();
        dim = 3,
        n_comp = 3,
        N = (8, 8, 8),
        collision = HRRCollision(; tau = 0.6),
        mhd = true,
        tau_g = 0.6,
        compressible = true,
        gamma = 5 / 3,
        cubic_defect = true,
        shock_sensor = true,
        glm = true,
    )
    init_fields!(s3_cmhd; rho = 1.0, u = (0.02, 0.0, 0.0), p = 0.1, B = (0.05, 0.02, 0.0))

    s3_vec_hall = Simulation(
        CPU();
        dim = 3,
        n_comp = 3,
        N = (8, 8, 8),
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
    init_fields!(s3_vec_hall; rho = 1.0, u = (0.04, 0.0, 0.0), p = 0.02, B = (0.03, 0.01, -0.02))

    s3_mi = Simulation(
        CPU();
        dim = 3,
        n_comp = 3,
        N = (12, 12, 12),
        bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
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
        obstacles = SphereObstacle((0.0, 0.0, 0.0), 0.8; hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.02),
        ionosphere = IonosphereModel(;
            sigma_P = 5.0,
            sigma_H = 2.0,
            n_theta = 12,
            n_phi = 16,
            omega_corot = 0.01,
            aurora_P = 3.0,
            aurora_H = 1.5,
            aurora_J0 = 0.05,
        ),
    )
    init_fields!(s3_mi; rho = 1.0, u = (0.04, 0.0, 0.0), p = 0.02, B = (0.0, 0.0, -0.01))

    s2_nested = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = (16, 16),
        bounds = ((0.0, 1.0), (0.0, 1.0)),
        collision = BGKCollision(; tau = 0.6),
        mhd = true,
        tau_g = 0.6,
        compressible = true,
        compressible_scheme = :vectorial,
        tau_v = 0.6,
        gamma = 5 / 3,
        glm = true,
        refinement = NestedRefinementConfig(NestedBox(((0.25, 0.75), (0.25, 0.75))); reflux = true),
    )
    init_fields!(s2_nested; rho = 1.0, u = (0.04, -0.02), p = 0.02, B = (0.02, -0.02))

    allocs = (
        d1_bgk = step_allocations(s1),
        d2_hrr = step_allocations(s2),
        d2_mhd = step_allocations(s2_mhd),
        d3_cmhd_glm = step_allocations(s3_cmhd),
        d3_vec_boris_hall = step_allocations(s3_vec_hall),
        d3_mi_tilted = step_allocations(s3_mi),
        d2_nested_reflux = step_allocations(s2_nested),
    )
    for (k, v) in pairs(allocs)
        v == 0 || error("Expected 0-byte per-step CPU allocation for $k, got $v bytes")
    end
    return allocs
end

# -----------------------------------------------------------------------------
# 1. Isothermal Hydrodynamics (1D1C, 2D2C, 3D3C)
# -----------------------------------------------------------------------------
SUITE["hydro_isothermal"] = BenchmarkGroup()

sim_1d1c = Simulation(CPU(); dim = 1, N = 1024, collision = BGKCollision(; tau = 0.8))
init_fields!(sim_1d1c; rho = 1.0, u = x -> (0.02 * sin(2 * pi * x[1]),))
SUITE["hydro_isothermal"]["1d1c_bgk"] = @benchmarkable step!($sim_1d1c)

sim_2d2c_trt = Simulation(CPU(); dim = 2, N = (64, 64), collision = TRTCollision(; tau = 0.8))
init_fields!(sim_2d2c_trt; rho = 1.0, u = x -> (0.02 * sin(2 * pi * x[2]), 0.02 * cos(2 * pi * x[1])))
SUITE["hydro_isothermal"]["2d2c_trt"] = @benchmarkable step!($sim_2d2c_trt)

sim_2d2c_hrr = Simulation(CPU(); dim = 2, N = (64, 64), collision = HRRCollision(; tau = 0.8))
init_fields!(sim_2d2c_hrr; rho = 1.0, u = x -> (0.02 * sin(2 * pi * x[2]), 0.02 * cos(2 * pi * x[1])))
SUITE["hydro_isothermal"]["2d2c_hrr"] = @benchmarkable step!($sim_2d2c_hrr)

sim_3d3c_bgk = Simulation(CPU(); dim = 3, N = (24, 24, 24), collision = BGKCollision(; tau = 0.8))
init_fields!(sim_3d3c_bgk; rho = 1.0, u = (0.02, -0.01, 0.01))
SUITE["hydro_isothermal"]["3d3c_bgk"] = @benchmarkable step!($sim_3d3c_bgk)

sim_3d3c_hrr = Simulation(CPU(); dim = 3, N = (24, 24, 24), collision = HRRCollision(; tau = 0.8))
init_fields!(sim_3d3c_hrr; rho = 1.0, u = (0.02, -0.01, 0.01))
SUITE["hydro_isothermal"]["3d3c_hrr"] = @benchmarkable step!($sim_3d3c_hrr)

# -----------------------------------------------------------------------------
# 2. Isothermal Dellar MHD (1D3C, 2D2C, 2D3C, 3D3C)
# -----------------------------------------------------------------------------
SUITE["mhd_isothermal"] = BenchmarkGroup()

sim_1d3c_mhd = Simulation(
    CPU(); dim = 1, n_comp = 3, N = 1024, collision = HRRCollision(; tau = 0.7), mhd = true, tau_g = 0.7
)
init_fields!(sim_1d3c_mhd; rho = 1.0, u = (0.0, 0.02, 0.01), B = (0.1, -0.02, 0.02))
SUITE["mhd_isothermal"]["1d3c_hrr"] = @benchmarkable step!($sim_1d3c_mhd)

sim_2d2c_mhd = Simulation(
    CPU(); dim = 2, n_comp = 2, N = (64, 64), collision = BGKCollision(; tau = 0.7), mhd = true, tau_g = 0.7
)
init_fields!(sim_2d2c_mhd; rho = 1.0, u = (0.02, -0.01), B = (0.03, 0.02))
SUITE["mhd_isothermal"]["2d2c_bgk"] = @benchmarkable step!($sim_2d2c_mhd)

sim_2d3c_mhd = Simulation(
    CPU(); dim = 2, n_comp = 3, N = (64, 64), collision = HRRCollision(; tau = 0.7), mhd = true, tau_g = 0.7
)
init_fields!(sim_2d3c_mhd; rho = 1.0, u = (0.02, -0.01, 0.01), B = (0.03, 0.02, 0.01))
SUITE["mhd_isothermal"]["2d3c_hrr"] = @benchmarkable step!($sim_2d3c_mhd)

sim_3d3c_mhd = Simulation(
    CPU(); dim = 3, n_comp = 3, N = (24, 24, 24), collision = BGKCollision(; tau = 0.7), mhd = true, tau_g = 0.7
)
init_fields!(sim_3d3c_mhd; rho = 1.0, u = (0.02, -0.01, 0.01), B = (0.03, 0.02, -0.01))
SUITE["mhd_isothermal"]["3d3c_bgk"] = @benchmarkable step!($sim_3d3c_mhd)

# -----------------------------------------------------------------------------
# 3. Compressible MHD + Lattice-GLM + Shock Sensor
# -----------------------------------------------------------------------------
SUITE["mhd_compressible"] = BenchmarkGroup()

bcs_bw = DomainBoundaries(
    1; faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary())
)
sim_1d3c_comp = Simulation(
    CPU();
    dim = 1,
    n_comp = 3,
    N = 256,
    collision = HRRCollision(; tau = 0.56),
    bcs = bcs_bw,
    mhd = true,
    tau_g = 0.56,
    compressible = true,
    gamma = 2.0,
    cubic_defect = true,
    shock_sensor = true,
    glm = true,
)
init_fields!(sim_1d3c_comp; rho = 1.0, u = (0.0, 0.0, 0.0), p = 0.1, B = (0.05, 0.04, 0.02))
SUITE["mhd_compressible"]["1d3c_briowu"] = @benchmarkable step!($sim_1d3c_comp)

sim_2d2c_comp = Simulation(
    CPU();
    dim = 2,
    n_comp = 2,
    N = (48, 48),
    collision = HRRCollision(; tau = 0.56),
    mhd = true,
    tau_g = 0.56,
    compressible = true,
    gamma = 5 / 3,
    cubic_defect = true,
    shock_sensor = true,
    glm = true,
)
init_fields!(sim_2d2c_comp; rho = 1.0, u = (0.05, -0.03), p = 0.2, B = (0.04, -0.04))
SUITE["mhd_compressible"]["2d2c_orszag_glm"] = @benchmarkable step!($sim_2d2c_comp)

sim_3d3c_comp = Simulation(
    CPU();
    dim = 3,
    n_comp = 3,
    N = (16, 16, 16),
    collision = HRRCollision(; tau = 0.56),
    mhd = true,
    tau_g = 0.56,
    compressible = true,
    gamma = 5 / 3,
    cubic_defect = true,
    shock_sensor = true,
    glm = true,
)
init_fields!(sim_3d3c_comp; rho = 1.0, u = (0.04, -0.02, 0.01), p = 0.2, B = (0.04, 0.02, -0.01))
SUITE["mhd_compressible"]["3d3c_orszag_glm"] = @benchmarkable step!($sim_3d3c_comp)

# -----------------------------------------------------------------------------
# 4. Bouzidi Curved Obstacles & Plimpton Halo Sweep
# -----------------------------------------------------------------------------
SUITE["obstacles_mpi"] = BenchmarkGroup()

sim_bouzidi = Simulation(
    CPU();
    dim = 2,
    N = (64, 48),
    bounds = ((0.0, 1.0), (0.0, 0.75)),
    collision = HRRCollision(; tau = 0.6),
    obstacles = CylinderObstacle((0.35, 0.375), 0.12),
)
init_fields!(sim_bouzidi; rho = 1.0, u = (0.03, 0.0))
SUITE["obstacles_mpi"]["2d_bouzidi_cylinder"] = @benchmarkable step!($sim_bouzidi)

halo_part = CartesianPartition(0, (1, 1), (64, 64); halo = 1, periodic = (true, true))
halo_ex = create_ghost_exchange(halo_part.local_grid, CPU(); max_comp = 9)
halo_arr = zeros(Float64, halo_part.local_grid.N_tot..., 9)
SUITE["obstacles_mpi"]["2d_plimpton_halo"] = @benchmarkable exchange_halos!(
    $halo_arr, $halo_ex, $halo_part, $nothing, $(CPU())
)

# -----------------------------------------------------------------------------
# 4b. Vectorial Boris/Hall MHD, M-I Coupling & Static 2:1 Nested Refinement
# -----------------------------------------------------------------------------
SUITE["magnetosphere_nested"] = BenchmarkGroup()

sim_3d_vec_hall = Simulation(
    CPU();
    dim = 3,
    n_comp = 3,
    N = (16, 16, 16),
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
init_fields!(sim_3d_vec_hall; rho = 1.0, u = (0.04, 0.0, 0.0), p = 0.02, B = (0.03, 0.01, -0.02))
SUITE["magnetosphere_nested"]["3d3c_vec_boris_hall"] = @benchmarkable step!($sim_3d_vec_hall)

sim_3d_mi_tilted = Simulation(
    CPU();
    dim = 3,
    n_comp = 3,
    N = (16, 16, 16),
    bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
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
    obstacles = SphereObstacle((0.0, 0.0, 0.0), 0.8; hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.02),
    ionosphere = IonosphereConfig(;
        r_ib = 0.8,
        conductance = AuroralConductance(
            UniformConductance(5.0, 2.0);
            sigma_P_max = 3.0, hall_ratio = 0.5, fac_scale = 0.05, mode = :saturating,
        ),
        n_theta_hem = 9,
        n_phi = 32,
        omega_corot = 0.01,
    ),
)
init_fields!(sim_3d_mi_tilted; rho = 1.0, u = (0.04, 0.0, 0.0), p = 0.02, B = (0.0, 0.0, -0.01))
SUITE["magnetosphere_nested"]["3d3c_mi_tilted_aurora"] = @benchmarkable step!($sim_3d_mi_tilted)

sim_2d_nested_reflux = Simulation(
    CPU();
    dim = 2,
    n_comp = 2,
    N = (24, 24),
    bounds = ((0.0, 1.0), (0.0, 1.0)),
    collision = BGKCollision(; tau = 0.6),
    mhd = true,
    tau_g = 0.6,
    compressible = true,
    compressible_scheme = :vectorial,
    tau_v = 0.6,
    gamma = 5 / 3,
    glm = true,
    refinement = NestedRefinementConfig(NestedBox(((0.25, 0.75), (0.25, 0.75))); reflux = true),
)
init_fields!(sim_2d_nested_reflux; rho = 1.0, u = (0.04, -0.02), p = 0.02, B = (0.02, -0.02))
SUITE["magnetosphere_nested"]["2d2c_nested_reflux"] = @benchmarkable step!($sim_2d_nested_reflux)

sim_3d_nested_mi = Simulation(
    CPU();
    dim = 3,
    n_comp = 3,
    N = (16, 16, 16),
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
    ionosphere = IonosphereModel(; sigma_P = 5.0, sigma_H = 2.0, n_theta = 12, n_phi = 16),
    refinement = NestedRefinementConfig(NestedBox(((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))); reflux = true),
)
init_fields!(sim_3d_nested_mi; rho = 1.0, u = (0.04, 0.0, 0.0), p = 0.02, B = (0.0, 0.0, -0.01))
SUITE["magnetosphere_nested"]["3d3c_nested_mi"] = @benchmarkable step!($sim_3d_nested_mi)

# -----------------------------------------------------------------------------
# 5. Zero-Allocation Gate (CPU steady-state must stay 0 B)
# -----------------------------------------------------------------------------
SUITE["allocations"] = BenchmarkGroup()

sim_alloc_1d = Simulation(CPU(); dim = 1, N = 64, collision = BGKCollision(; tau = 0.8))
init_fields!(sim_alloc_1d; rho = 1.0, u = (0.01,))
sim_alloc_2d = Simulation(CPU(); dim = 2, N = (16, 16), collision = HRRCollision(; tau = 0.8))
init_fields!(sim_alloc_2d; rho = 1.0, u = (0.01, -0.01))
sim_alloc_3d = Simulation(
    CPU();
    dim = 3,
    n_comp = 3,
    N = (8, 8, 8),
    collision = HRRCollision(; tau = 0.6),
    mhd = true,
    tau_g = 0.6,
    compressible = true,
    gamma = 5 / 3,
    cubic_defect = true,
    shock_sensor = true,
    glm = true,
)
init_fields!(sim_alloc_3d; rho = 1.0, u = (0.02, 0.0, 0.0), p = 0.1, B = (0.05, 0.02, 0.0))

SUITE["allocations"]["1d1c_bgk"] = @benchmarkable step_allocations($sim_alloc_1d)
SUITE["allocations"]["2d2c_hrr"] = @benchmarkable step_allocations($sim_alloc_2d)
SUITE["allocations"]["3d3c_cmhd_glm"] = @benchmarkable step_allocations($sim_alloc_3d)

# -----------------------------------------------------------------------------
# 6. CUDA Device Backend (optional when CUDA.jl + GPU present)
# -----------------------------------------------------------------------------
if Base.find_package("CUDA") !== nothing
    try
        @eval import CUDA
        if Base.invokelatest(() -> CUDA.functional())
            SUITE["device"] = BenchmarkGroup()
            gpu = Base.invokelatest(() -> CUDA.CUDABackend())
            for (ft_name, FT) in (("3d3c_bgk_f32", Float32), ("3d3c_bgk_f64", Float64))
                sg = Simulation(
                    gpu; dim = 3, N = (32, 32, 32), collision = BGKCollision(; tau = FT(0.7), FT = FT), FT = FT
                )
                init_fields!(sg; rho = one(FT), u = (FT(0.02), FT(-0.01), FT(0.01)))
                SUITE["device"][ft_name] = @benchmarkable step!($sg)
            end
        end
    catch err
        @warn "CUDA unavailable, skipping device benchmarks" exception = err
    end
end

const BENCH_SIM_MAP = Dict(
    ("hydro_isothermal", "1d1c_bgk") => sim_1d1c,
    ("hydro_isothermal", "2d2c_trt") => sim_2d2c_trt,
    ("hydro_isothermal", "2d2c_hrr") => sim_2d2c_hrr,
    ("hydro_isothermal", "3d3c_bgk") => sim_3d3c_bgk,
    ("hydro_isothermal", "3d3c_hrr") => sim_3d3c_hrr,
    ("mhd_isothermal", "1d3c_hrr") => sim_1d3c_mhd,
    ("mhd_isothermal", "2d2c_bgk") => sim_2d2c_mhd,
    ("mhd_isothermal", "2d3c_hrr") => sim_2d3c_mhd,
    ("mhd_isothermal", "3d3c_bgk") => sim_3d3c_mhd,
    ("mhd_compressible", "1d3c_briowu") => sim_1d3c_comp,
    ("mhd_compressible", "2d2c_orszag_glm") => sim_2d2c_comp,
    ("mhd_compressible", "3d3c_orszag_glm") => sim_3d3c_comp,
    ("obstacles_mpi", "2d_bouzidi_cylinder") => sim_bouzidi,
    ("magnetosphere_nested", "3d3c_vec_boris_hall") => sim_3d_vec_hall,
    ("magnetosphere_nested", "3d3c_mi_tilted_aurora") => sim_3d_mi_tilted,
)

function run_benchmarks(; seconds::Float64 = 0.5, samples::Int = 5)
    println("="^74)
    println(" Running LingXiaoLBM.jl Benchmark Suite (BenchmarkTools)")
    println("="^74)
    allocs = check_allocations()
    println("Allocation gate (0 B CPU): ", allocs)
    results = run(SUITE; seconds = seconds, samples = samples, verbose = true)
    println("\nBenchmark Summary:")
    for (category, group) in results
        println("  [$category]")
        for (bench_name, trial) in group
            med_s = median(trial).time * 1.0e-9
            med_ms = 1.0e3 * med_s
            bytes = trial.memory
            alloc = trial.allocs
            extra = ""
            if haskey(BENCH_SIM_MAP, (category, bench_name))
                sim = BENCH_SIM_MAP[(category, bench_name)]
                ncells = prod(sim.grid.N)
                mlups = ncells / (1.0e6 * med_s)
                gbps = (ideal_bytes_per_lu(sim) * ncells) / (1.0e9 * med_s)
                extra = " | $(round(mlups; digits = 2)) MLUPS | $(round(gbps; digits = 2)) GB/s"
            end
            println(
                "    $(rpad(bench_name, 22)): $(lpad(string(round(med_ms; digits = 3)), 8)) ms" *
                    " | $(alloc) allocs ($(bytes) B)$(extra)",
            )
        end
    end
    println("="^74)
    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_benchmarks()
end
