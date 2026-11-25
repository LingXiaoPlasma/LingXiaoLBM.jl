# ==============================================================================
# LingXiaoLBM.jl CPU Kernel Benchmark & Roof-Line Audit
#
# Run locally with:
#   julia --startup-file=no --threads=1 --project=benchmark benchmark/cpu_kernels.jl
#   julia --startup-file=no --threads=4 --project=benchmark benchmark/cpu_kernels.jl
#
# Set LBM_BENCH_QUICK=1 for quick smoke timings.
# ==============================================================================

using BenchmarkTools: median
using KernelAbstractions
using LingXiaoLBM
using Printf

const QUICK = get(ENV, "LBM_BENCH_QUICK", "0") == "1"
const REPS = QUICK ? 3 : 9

function ideal_bytes_per_lu(sim::Simulation{D, C, FT, HasMHD}) where {D, C, FT, HasMHD}
    qf = length(sim.lattice.w)
    qt = (C > D && sim.comp_params === nothing) ? (C - D) * length(sim.transverse_lattice.w) : 0
    qh = sim.comp_params === nothing ? 0 : qf
    qm = HasMHD ? (C + (!isempty(sim.state.fields.psi) ? 1 : 0)) * length(sim.magnetic_lattice.w) : 0
    return 2 * (qf + qt + qh + qm) * sizeof(FT)
end

function measure_step(sim::Simulation; reps::Int = REPS)
    for _ in 1:3
        step!(sim)
    end
    GC.gc(false)
    alloc_bytes = @allocated step!(sim)
    times = Vector{Float64}(undef, reps)
    for r in 1:reps
        times[r] = @elapsed step!(sim)
    end
    med_s = median(times)
    ncells = prod(sim.grid.N)
    mlups = ncells / (1.0e6 * med_s)
    b_lu = ideal_bytes_per_lu(sim)
    gbps = (b_lu * ncells) / (1.0e9 * med_s)
    return (med_ms = 1.0e3 * med_s, mlups = mlups, gbps = gbps, b_lu = b_lu, alloc_bytes = alloc_bytes)
end

function build_case(
        ;
        dim::Int,
        n_comp::Int,
        N,
        collision,
        mhd::Bool = false,
        compressible::Bool = false,
        glm::Bool = false,
        shock_sensor::Bool = false,
        use_ka_on_cpu::Bool = false,
    )
    sim = Simulation(
        CPU();
        dim = dim,
        n_comp = n_comp,
        N = N,
        lattice = (dim == 3 && compressible) ? D3Q27(Float64) : nothing,
        collision = collision,
        mhd = mhd,
        tau_g = 0.65,
        compressible = compressible,
        gamma = 5 / 3,
        cubic_defect = compressible,
        shock_sensor = shock_sensor,
        glm = glm,
        use_ka_on_cpu = use_ka_on_cpu,
    )
    u0 = ntuple(a -> a == 1 ? 0.02 : (a == 2 ? -0.01 : 0.01), n_comp)
    b0 = ntuple(a -> a == 1 ? 0.03 : 0.01, n_comp)
    if compressible && mhd
        init_fields!(sim; rho = 1.0, u = u0, p = 0.25, B = b0)
    elseif compressible
        init_fields!(sim; rho = 1.0, u = u0, p = 0.25)
    elseif mhd
        init_fields!(sim; rho = 1.0, u = u0, B = b0)
    else
        init_fields!(sim; rho = 1.0, u = u0)
    end
    return sim
end

function run_pair(label::String; kwargs...)
    s_nat = build_case(; kwargs..., use_ka_on_cpu = false)
    r_nat = measure_step(s_nat)
    r_nat.alloc_bytes == 0 ||
        error("Expected 0-byte CPU steady-state allocation for '$label', got $(r_nat.alloc_bytes) B")
    s_nat = nothing

    s_ka = build_case(; kwargs..., use_ka_on_cpu = true)
    r_ka = measure_step(s_ka)
    s_ka = nothing
    GC.gc()

    speedup = r_ka.med_ms / r_nat.med_ms
    @printf(
        "  %-32s | %6.3f ms (%6.2f MLUPS, %5.2f GB/s, %3d B/LU, %d B) | KA %6.3f ms (%5.2f MLUPS) | %.2fx\n",
        label,
        r_nat.med_ms,
        r_nat.mlups,
        r_nat.gbps,
        r_nat.b_lu,
        r_nat.alloc_bytes,
        r_ka.med_ms,
        r_ka.mlups,
        speedup,
    )
    return nothing
end

function main()
    println("="^106)
    @printf(
        "LingXiaoLBM.jl CPU Kernel Benchmark | Julia %s | Threads = %d | %s (%s)\n",
        VERSION,
        Threads.nthreads(),
        Sys.CPU_NAME,
        Sys.KERNEL,
    )
    println("="^106)

    println("\n[1] D x C Topology Matrix (HRRCollision, Polyester vs KA CPU, Float64)")
    run_pair("1D1C Hydro (N=16384)"; dim = 1, n_comp = 1, N = 16384, collision = HRRCollision(; tau = 0.7))
    run_pair(
        "1D3C MHD   (N=16384)"; dim = 1, n_comp = 3, N = 16384, collision = HRRCollision(; tau = 0.7), mhd = true
    )
    run_pair("2D2C Hydro (256x256)"; dim = 2, n_comp = 2, N = (256, 256), collision = HRRCollision(; tau = 0.7))
    run_pair(
        "2D3C MHD   (256x256)"; dim = 2, n_comp = 3, N = (256, 256), collision = HRRCollision(; tau = 0.7), mhd = true
    )
    run_pair("3D3C Hydro (48x48x48)"; dim = 3, n_comp = 3, N = (48, 48, 48), collision = HRRCollision(; tau = 0.7))

    println("\n[2] Collision Operators (2D2C 256x256 & 3D3C 48^3, Isothermal Hydro)")
    for (cname, coll) in (
            ("BGK", BGKCollision(; tau = 0.7)),
            ("TRT", TRTCollision(; tau = 0.7)),
            ("MRT", MRTCollision(; tau = 0.7)),
            ("HRR", HRRCollision(; tau = 0.7)),
        )
        run_pair("2D2C 256x256 $(cname)"; dim = 2, n_comp = 2, N = (256, 256), collision = coll)
    end
    for (cname, coll) in (
            ("BGK", BGKCollision(; tau = 0.7)),
            ("TRT", TRTCollision(; tau = 0.7)),
            ("MRT", MRTCollision(; tau = 0.7)),
            ("HRR", HRRCollision(; tau = 0.7)),
        )
        run_pair("3D3C 48^3    $(cname)"; dim = 3, n_comp = 3, N = (48, 48, 48), collision = coll)
    end

    println("\n[3] 3D3C (48x48x48) Physics Complexity Ladder (Roof-Line Accounting)")
    run_pair("Iso Hydro  (D3Q19 BGK)"; dim = 3, n_comp = 3, N = (48, 48, 48), collision = BGKCollision(; tau = 0.7))
    run_pair(
        "Iso MHD    (D3Q19+D3Q7x3 BGK)";
        dim = 3,
        n_comp = 3,
        N = (48, 48, 48),
        collision = BGKCollision(; tau = 0.7),
        mhd = true,
    )
    run_pair(
        "Comp Hydro (D3Q27x2 HRR)";
        dim = 3,
        n_comp = 3,
        N = (48, 48, 48),
        collision = HRRCollision(; tau = 0.56),
        compressible = true,
        shock_sensor = true,
    )
    run_pair(
        "Comp MHD+GLM (D3Q27x2+Q7x4 HRR)";
        dim = 3,
        n_comp = 3,
        N = (48, 48, 48),
        collision = HRRCollision(; tau = 0.56),
        mhd = true,
        compressible = true,
        glm = true,
        shock_sensor = true,
    )
    println("="^106)
    println("All Polyester CPU configurations verified at 0 B steady-state allocation.")
    return nothing
end

main()
