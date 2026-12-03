# Distributed MPI & GPU Execution

`LingXiaoLBM.jl` executes on NVIDIA GPUs via `LingXiaoBaseCUDAExt` (`CUDA.jl`) and across distributed memory ranks via `ext/LingXiaoLBMMPIExt.jl` (`MPI.jl`) using the Plimpton sequential ghost-inclusive halo sweep.

## 1. GPU Acceleration (`LingXiaoBaseCUDAExt`)

Every core array buffer, grid, boundary, obstacle link list, and workspace implements `Adapt.@adapt_structure` so `Simulation(CUDABackend(); ...)` promotes state arrays onto device memory and launches portable `KernelAbstractions` kernels:

- **SoA Warp Coalescing:** Spatial index `x` is stride-1 across `(N_tot..., Q)` and `(N_tot..., Qm, C_mag)`, aligning adjacent CUDA thread reads/writes within contiguous cache lines.
- **No Scalar Device Indexing:** Production kernels operate strictly under `CUDA.allowscalar(false)`.
- **`Float32` vs `Float64` Precision:** Parameterizing `FT = Float32` halves device VRAM footprint and population memory traffic (for instance `152 B/LU` vs `304 B/LU` on `D3Q19`) while preserving parity within single-precision tolerances ($\sim 10^{-5}$ relative to `CPU()` `Float64`).
- **Async Host Staging:** `BackendServices.jl` provides [`stage_to_host!`](@ref), [`pinned_buffer`](@ref), and [`sync_backend`](@ref) so `Diagnostics`, `VTKCallback`, and checkpoints transfer snapshots cleanly without unnecessary kernel blocking.

```julia
using CUDA, LingXiaoLBM

if CUDA.functional()
    sim = Simulation(
        CUDA.CUDABackend();
        dim = 3,
        n_comp = 3,
        N = (64, 64, 64),
        FT = Float32,
        mhd = true,
        compressible = true,
        glm = true,
    )
    init_fields!(sim; rho = 1.0f0, u = (0.0f0, 0.0f0, 0.0f0), p = 0.1f0, B = (0.0f0, 0.0f0, 0.0f0))
    run_simulation!(sim; nsteps = 10)
end
```

## 2. Plimpton Sequential Ghost-Inclusive Sweep (`LingXiaoLBMMPIExt`)

Because D2Q9, D3Q19, and D3Q27 stream diagonally across edges and corners (e.g., $\mathbf{c}_i = (1, -1, 1)$), a single non-sequential face exchange leaves diagonal ghost corners stale. Instead of maintaining 8-neighbor (2D) or 26-neighbor (3D) corner buffers, `DistributedDomain.jl` performs a Plimpton sequential coordinate sweep in at most $2D$ neighbor messages:

1. **Axis 1 (`x`):** Exchange $\pm x$ interior face slabs `[1:Ny, 1:Nz]`.
2. **Axis 2 (`y`, $D \ge 2$):** Exchange $\pm y$ slabs spanning the full halo-inclusive `x` extent `(1-h):(Nx+h)`. Wait-then-pack automatically propagates all 2D corners.
3. **Axis 3 (`z`, $D = 3$):** Exchange $\pm z$ slabs spanning the full halo-inclusive `x, y` rectangle, populating every 3D edge tube and corner cube.

### Key Properties

- **Compressible & Obstacle Halo Discipline:** `Simulation` automatically expands ghost widths (`halo >= 2` when multi-rank MPI runs with immersed Bouzidi obstacles) and synchronizes macroscopic `(rho, u, p, T, B, psi)` slabs in Pass 2 so centered FD gradients match 1-rank runs to $L_\infty \le 10^{-14}$.
- **Multi-GPU Device Binding & CUDA-Aware Transport:** [`bind_local_gpu!`](@ref)`(comm)` binds each rank to its node-local GPU (`local_comm_rank(comm) % CUDA.ndevices()` via `MPI.COMM_TYPE_SHARED`), while `GhostExchange` accepts `gpu_aware_mpi = false | :auto | true` (`gpu_aware_mpi = true` throws `ArgumentError` when `mpi_has_cuda(comm)` is `false`).
- **Deterministic In-Process Harness:** `make_simulated_comms(nr)` + `run_simulated_ranks` executes multi-rank Plimpton halo sweeps inside ordinary Julia `@async` tasks for fast unit testing (`examples/mpi_plimpton_demo.jl`) and IDE debugging without `mpiexec`.
- **GPU Host Staging Fallback:** When running `CUDABackend()` under MPI without a CUDA-aware transport, `GhostExchange` stages contiguous boundary slabs through host memory automatically.

```julia
using KernelAbstractions: CPU
using LingXiaoLBM

comms = make_simulated_comms(4)
masses = run_simulated_ranks(comms) do c
    sim = Simulation(CPU(); dim = 2, N = (16, 16), comm = c, procs = (2, 2))
    init_fields!(sim; rho = 1.0, u = (0.02, 0.0))
    run_simulation!(sim; nsteps = 5)
    compute_total_mass(sim)
end
```

## 3. Distributed Static `2:1` Nested Refinement

Static `2:1` telescopic nested levels (`refinement = NestedRefinementConfig(...)`) run across MPI ranks in two modes under `LingXiaoLBMMPIExt` and `SimulatedMPIComm`:

- **Co-located Nested MPI:** When all ranks intersect a child `NestedBox` (each overlapping by at least the required coarse margin), every rank holds its local slice of both parent and child grids and advances both levels in lockstep with local coarse↔fine prolongation, restriction, and Berger–Colella flux refluxing.
- **Partial-Overlap Sub-Communicator Nested MPI:** When a refined `NestedBox` covers only a subset of ranks in the parent communicator, `Simulation` splits the parent communicator via `comm_split` into an active child sub-communicator for intersecting ranks and assigns a lightweight `NestedInactiveLevel` placeholder to non-intersecting ranks. Cross-communicator halo prolongation, coarse-cell restriction, and refluxing stay local to active child ranks, while global reductions ([`compute_obstacle_force`](@ref), [`compute_obstacle_torque`](@ref), and `cross_polar_cap_potential`) aggregate cleanly on the root communicator.
- **Parallel I/O & Sharded Restart:** Multi-rank nested runs export per-level parallel `.pvtr` / `.vtr` files and rank-0 `.pvd` collections via [`write_vtk_fields`](@ref) / [`VTKCallback`](@ref), and save/restore sharded per-rank JLD2 checkpoints via [`save_checkpoint`](@ref) / [`load_checkpoint!`](@ref).

```julia
using KernelAbstractions: CPU
using LingXiaoLBM

comms = make_simulated_comms(4)
masses = run_simulated_ranks(comms) do c
    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = (32, 32),
        bounds = ((0.0, 1.0), (0.0, 1.0)),
        mhd = true,
        compressible = true,
        compressible_scheme = :vectorial,
        tau_v = 0.6,
        glm = true,
        refinement = NestedRefinementConfig(NestedBox(((0.125, 0.375), (0.25, 0.75))); reflux = true),
        comm = c,
        procs = (2, 2),
    )
    init_fields!(sim; rho = 1.0, u = (0.04, 0.0), p = 0.05, B = (0.0, 0.02))
    run_simulation!(sim; nsteps = 4)
    compute_total_mass(sim)
end
```
