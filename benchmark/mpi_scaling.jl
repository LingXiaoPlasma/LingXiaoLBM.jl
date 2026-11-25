# ==============================================================================
# LingXiaoLBM.jl Distributed MPI Strong/Weak Scaling & Halo Fraction Audit
#
# Run locally with Microsoft MPI / OpenMPI / MPICH:
#   mpiexec -n 1 julia --startup-file=no --threads=1 --project=. benchmark/mpi_scaling.jl
#   mpiexec -n 2 julia --startup-file=no --threads=1 --project=. benchmark/mpi_scaling.jl
#   mpiexec -n 4 julia --startup-file=no --threads=1 --project=. benchmark/mpi_scaling.jl
# ==============================================================================

using KernelAbstractions
using LingXiaoLBM
using MPI
using Printf
using TimerOutputs

MPI.Initialized() || MPI.Init()
const COMM = MPI.COMM_WORLD
const RANK = MPI.Comm_rank(COMM)
const NR = MPI.Comm_size(COMM)

function _sum_timer_section(to, target::AbstractString)
    acc = 0
    for (k, child) in pairs(to.inner_timers)
        if k == target
            acc += TimerOutputs.time(child)
        else
            acc += _sum_timer_section(child, target)
        end
    end
    return acc
end

function build_cmhd(dim::Int, N, comm, procs; enable_timer::Bool = true)
    n_comp = dim == 2 ? 2 : 3
    s = Simulation(
        CPU();
        dim = dim,
        n_comp = n_comp,
        N = N,
        collision = HRRCollision(; tau = 0.56),
        mhd = true,
        tau_g = 0.56,
        compressible = true,
        gamma = 5 / 3,
        cubic_defect = true,
        shock_sensor = true,
        glm = true,
        comm = comm,
        procs = procs,
        enable_timer = enable_timer,
    )
    u0 = n_comp == 2 ? (0.05, -0.03) : (0.04, -0.02, 0.01)
    b0 = n_comp == 2 ? (0.04, -0.04) : (0.04, 0.02, -0.01)
    init_fields!(s; rho = 1.0, u = u0, p = 0.25, B = b0)
    return s
end

function time_distributed(dim::Int, N_global, nsteps::Int; procs = nothing)
    sim = build_cmhd(dim, N_global, NR > 1 ? COMM : nothing, NR > 1 ? procs : nothing; enable_timer = true)
    for _ in 1:2
        step!(sim)
    end
    TimerOutputs.reset_timer!(sim.timer)
    MPI.Barrier(COMM)
    t0 = time_ns()
    for _ in 1:nsteps
        step!(sim)
    end
    t_local = (time_ns() - t0) * 1.0e-9
    t_max = MPI.Allreduce(t_local, max, COMM)
    tot_ns = max(TimerOutputs.tottime(sim.timer), 1)
    halo_ns = _sum_timer_section(sim.timer, "mpi_halo")
    halo_pct_loc = 100.0 * halo_ns / tot_ns
    halo_pct_max = MPI.Allreduce(halo_pct_loc, max, COMM)
    t_per_step = t_max / nsteps
    mlups = prod(N_global) / (1.0e6 * t_per_step)
    sim = nothing
    GC.gc()
    return (t_step = t_per_step, mlups = mlups, halo_pct = halo_pct_max)
end

function time_serial_rank0(dim::Int, N_global, nsteps::Int)
    RANK == 0 || return 0.0
    sim = build_cmhd(dim, N_global, nothing, nothing; enable_timer = false)
    for _ in 1:2
        step!(sim)
    end
    t0 = time_ns()
    for _ in 1:nsteps
        step!(sim)
    end
    t_step = ((time_ns() - t0) * 1.0e-9) / nsteps
    sim = nothing
    GC.gc()
    return t_step
end

function main()
    if RANK == 0
        println("="^96)
        @printf("LingXiaoLBM.jl MPI Scaling Audit | Ranks = %d | Threads/Rank = %d\n", NR, Threads.nthreads())
        println("="^96)
        @printf(
            "%-8s | %-22s | %5s | %-11s | %8s | %8s | %7s | %7s | %8s\n",
            "Mode", "Config", "Ranks", "Procs", "GlobalN", "MLUPS", "Speedup", "Eff(%)", "Halo(%)",
        )
        println("-"^96)
    end

    # Strong scaling (2D2C & 3D3C Compressible MHD + GLM)
    strong_cases = (
        ("2D2C CompMHD+GLM", 2, (256, 256), 12),
        ("3D3C CompMHD+GLM", 3, (48, 32, 32), 10),
    )
    for (label, dim, N_g, nsteps) in strong_cases
        procs = compute_process_dims(NR, dim, N_g)
        r = time_distributed(dim, N_g, nsteps; procs = procs)
        t_ser = time_serial_rank0(dim, N_g, nsteps)
        if RANK == 0
            speedup = NR == 1 ? 1.0 : (t_ser / r.t_step)
            eff = 100.0 * speedup / NR
            @printf(
                "%-8s | %-22s | %5d | %-11s | %8d | %8.2f | %7.2f | %7.1f | %8.2f\n",
                "Strong", label, NR, string(procs), prod(N_g), r.mlups, speedup, eff, r.halo_pct,
            )
        end
    end

    # Weak scaling (constant 128^2 cells/rank in 2D, 24^3 cells/rank in 3D)
    weak_cases = (
        ("2D2C 128^2/rank", 2, (128, 128), 12),
        ("3D3C 24^3/rank", 3, (24, 24, 24), 10),
    )
    for (label, dim, N_loc, nsteps) in weak_cases
        procs = compute_process_dims(NR, dim)
        N_g = ntuple(d -> N_loc[d] * procs[d], dim)
        r = time_distributed(dim, N_g, nsteps; procs = procs)
        t_ser_loc = time_serial_rank0(dim, N_loc, nsteps)
        if RANK == 0
            mlups_ser = prod(N_loc) / (1.0e6 * t_ser_loc)
            speedup = NR == 1 ? 1.0 : (r.mlups / mlups_ser)
            weak_eff = NR == 1 ? 100.0 : (100.0 * t_ser_loc / r.t_step)
            @printf(
                "%-8s | %-22s | %5d | %-11s | %8d | %8.2f | %7.2f | %7.1f | %8.2f\n",
                "Weak", label, NR, string(procs), prod(N_g), r.mlups, speedup, weak_eff, r.halo_pct,
            )
        end
    end
    if RANK == 0
        println("="^96)
    end
    MPI.Barrier(COMM)
    return nothing
end

main()
