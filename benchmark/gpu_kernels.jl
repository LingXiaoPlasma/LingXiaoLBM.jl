# ==============================================================================
# LingXiaoLBM.jl CUDA GPU Roof-Line Audit & CPU vs GPU Speedup
#
# Run locally with:
#   julia --startup-file=no --threads=4 --project=. benchmark/gpu_kernels.jl
#
# Set LBM_BENCH_QUICK=1 for smaller grid checks or LBM_GPU_PEAK_GBPS for custom GPUs.
# ==============================================================================

using CUDA
using KernelAbstractions
using LingXiaoLBM
using Printf

CUDA.allowscalar(false)

const QUICK = get(ENV, "LBM_BENCH_QUICK", "0") == "1"
const N_GPU = QUICK ? (48, 48, 48) : (96, 96, 96)
const N_CPU = (48, 48, 48)

function _median(vals::Vector{Float64})
    s = sort(vals)
    n = length(s)
    return isodd(n) ? s[cld(n, 2)] : 0.5 * (s[div(n, 2)] + s[div(n, 2) + 1])
end

function detect_peak_dram_gbps()
    if haskey(ENV, "LBM_GPU_PEAK_GBPS")
        return parse(Float64, ENV["LBM_GPU_PEAK_GBPS"])
    end
    dev = CUDA.device()
    dname = CUDA.name(dev)
    # RTX 5070 uses GDDR7 PAM3 (192-bit @ 28 Gbps = 672.0 GB/s), where CUdevice_attribute
    # memory clock queries often report half-rate signaling clock.
    if occursin("RTX 5070", dname) && !occursin("Ti", dname)
        return 672.0
    end
    return try
        clk_khz = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)
        bus_bits = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)
        bw = 2.0 * clk_khz * 1.0e3 * (bus_bits / 8.0) / 1.0e9
        bw > 10.0 ? bw : 500.0
    catch
        500.0
    end
end

function ideal_bytes_per_lu(sim::Simulation{D, C, FT, HasMHD}) where {D, C, FT, HasMHD}
    qf = length(sim.lattice.w)
    qt = (C > D && sim.comp_params === nothing) ? (C - D) * length(sim.transverse_lattice.w) : 0
    qh = sim.comp_params === nothing ? 0 : qf
    qm = HasMHD ? (C + (!isempty(sim.state.fields.psi) ? 1 : 0)) * length(sim.magnetic_lattice.w) : 0
    return 2 * (qf + qt + qh + qm) * sizeof(FT)
end

function estimated_actual_bytes_per_lu(sim::Simulation{D, C, FT, HasMHD}) where {D, C, FT, HasMHD}
    sim.comp_params === nothing && return ideal_bytes_per_lu(sim)
    # Two-phase compressible step! DRAM footprint per lattice cell (non-cached estimate):
    # Phase 1 streaming pull+moments: read qp + write qp + write macro fields
    # Phase 2 split collide (f, h, phi/g) with register-FD gradients: read/write qp + macro reads
    qf = length(sim.lattice.w)
    qm = HasMHD ? (C + (!isempty(sim.state.fields.psi) ? 1 : 0)) * length(sim.magnetic_lattice.w) : 0
    qp = 2 * qf + qm
    return (3 * qp + 32) * sizeof(FT)
end

function build_3d3c(backend, ::Type{FT}, N, kind::Symbol) where {FT <: AbstractFloat}
    if kind === :iso_hydro
        s = Simulation(backend; dim = 3, n_comp = 3, N = N, collision = BGKCollision(; tau = FT(0.7), FT = FT), FT = FT)
        init_fields!(s; rho = one(FT), u = (FT(0.02), FT(-0.01), FT(0.01)))
        return s
    elseif kind === :iso_hydro_hrr
        s = Simulation(
            backend;
            dim = 3,
            n_comp = 3,
            N = N,
            collision = HRRCollision(; tau = FT(0.56), FT = FT),
            FT = FT,
        )
        init_fields!(s; rho = one(FT), u = (FT(0.02), FT(-0.01), FT(0.01)))
        return s
    elseif kind === :iso_mhd
        s = Simulation(
            backend;
            dim = 3,
            n_comp = 3,
            N = N,
            collision = BGKCollision(; tau = FT(0.7), FT = FT),
            mhd = true,
            tau_g = FT(0.7),
            FT = FT,
        )
        init_fields!(s; rho = one(FT), u = (FT(0.02), FT(-0.01), FT(0.01)), B = (FT(0.03), FT(0.02), FT(-0.01)))
        return s
    else
        s = Simulation(
            backend;
            dim = 3,
            n_comp = 3,
            N = N,
            lattice = D3Q27(FT),
            collision = HRRCollision(; tau = FT(0.56), FT = FT),
            mhd = true,
            tau_g = FT(0.56),
            compressible = true,
            gamma = FT(5 / 3),
            cubic_defect = true,
            shock_sensor = true,
            glm = true,
            FT = FT,
        )
        init_fields!(
            s;
            rho = one(FT),
            u = (FT(0.04), FT(-0.02), FT(0.01)),
            p = FT(0.25),
            B = (FT(0.04), FT(0.02), FT(-0.01)),
        )
        return s
    end
end

function time_sim(sim; is_gpu::Bool, reps::Int)
    n_warmup = is_gpu ? 5 : 3
    for _ in 1:n_warmup
        step!(sim)
        is_gpu && CUDA.synchronize()
    end
    times = Vector{Float64}(undef, reps)
    if is_gpu
        steps_per_rep = 10
        for r in 1:reps
            elapsed = CUDA.@elapsed begin
                for _ in 1:steps_per_rep
                    step!(sim)
                end
            end
            times[r] = elapsed / steps_per_rep
        end
    else
        for r in 1:reps
            t0 = time_ns()
            step!(sim)
            times[r] = (time_ns() - t0) * 1.0e-9
        end
    end
    return _median(times)
end

function main()
    dev = CUDA.device()
    dname = CUDA.name(dev)
    peak_gbps = detect_peak_dram_gbps()
    println("="^112)
    @printf(
        "LingXiaoLBM.jl CUDA Roof-Line Audit | %s (%.1f GB/s Peak DRAM) | CPU Threads = %d | N_gpu = %s\n",
        dname,
        peak_gbps,
        Threads.nthreads(),
        string(N_GPU),
    )
    println("="^112)

    cases = (
        ("Iso Hydro (D3Q19 BGK)", :iso_hydro),
        ("Iso Hydro (D3Q19 HRR)", :iso_hydro_hrr),
        ("Iso MHD   (D3Q19+D3Q7x3 BGK)", :iso_mhd),
        ("Comp MHD+GLM (D3Q27x2+Q7x4 HRR)", :comp_mhd_glm),
    )

    for (label, kind) in cases
        println("\n[$label]")
        for (ft_lbl, FT) in (("Float32", Float32), ("Float64", Float64))
            sc = build_3d3c(CPU(), FT, N_CPU, kind)
            tc = time_sim(sc; is_gpu = false, reps = 5)
            mlups_c = prod(N_CPU) / (1.0e6 * tc)
            sc = nothing
            GC.gc()

            sg = build_3d3c(CUDABackend(), FT, N_GPU, kind)
            tg = time_sim(sg; is_gpu = true, reps = QUICK ? 5 : 15)
            b_ideal = ideal_bytes_per_lu(sg)
            b_actual = estimated_actual_bytes_per_lu(sg)
            mlups_g = prod(N_GPU) / (1.0e6 * tg)
            gbps_ideal = (b_ideal * prod(N_GPU)) / (1.0e9 * tg)
            gbps_actual = (b_actual * prod(N_GPU)) / (1.0e9 * tg)
            util_ideal = 100.0 * gbps_ideal / peak_gbps
            util_actual = 100.0 * gbps_actual / peak_gbps
            speedup = mlups_g / mlups_c
            sg = nothing
            CUDA.reclaim()
            GC.gc()

            if b_actual == b_ideal
                @printf(
                    "  %-7s | CPU %6.2f MLUPS | GPU %7.2f ms | %8.2f MLUPS (%5.1fx CPU) | %4d B/LU | %6.1f GB/s (%5.1f%% peak)\n",
                    ft_lbl, mlups_c, 1.0e3 * tg, mlups_g, speedup, b_ideal, gbps_ideal, util_ideal,
                )
            else
                @printf(
                    "  %-7s | CPU %6.2f MLUPS | GPU %7.2f ms | %8.2f MLUPS (%5.1fx CPU) | %4d B/LU ideal -> %6.1f GB/s (%4.1f%%) | %d B/LU multi-pass -> %6.1f GB/s (%5.1f%%)\n",
                    ft_lbl,
                    mlups_c,
                    1.0e3 * tg,
                    mlups_g,
                    speedup,
                    b_ideal,
                    gbps_ideal,
                    util_ideal,
                    b_actual,
                    gbps_actual,
                    util_actual,
                )
            end
        end
    end
    println("="^112)
    return nothing
end

main()
