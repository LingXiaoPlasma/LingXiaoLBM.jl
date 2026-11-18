# Distributed MPI & GPU Execution

`LBM.jl` executes on NVIDIA GPUs via `ext/LBMCUDAExt.jl` (`CUDA.jl`) and across distributed memory ranks via `ext/LBMMPIExt.jl` (`MPI.jl`) using the Plimpton sequential ghost-inclusive halo sweep.

## 1. GPU Acceleration (`LBMCUDAExt`)

Every core array buffer, grid, boundary, obstacle link list, and workspace implements `Adapt.@adapt_structure` so `Simulation(CUDABackend(); ...)` promotes state arrays onto device memory and launches portable `KernelAbstractions` kernels:

- **SoA Warp Coalescing:** Spatial index `x` is stride-1 across `(N_tot..., Q)` and `(N_tot..., Qm, C_mag)`, aligning adjacent CUDA thread reads/writes within contiguous cache lines.
- **No Scalar Device Indexing:** Production kernels operate strictly under `CUDA.allowscalar(false)`.
- **`Float32` vs `Float64` Precision:** Parameterizing `FT = Float32` halves device VRAM footprint and population memory traffic (for instance `152 B/LU` vs `304 B/LU` on `D3Q19`) while preserving parity within single-precision tolerances ($\sim 10^{-5}$ relative to `CPU()` `Float64`).
- **Async Host Staging:** `BackendServices.jl` provides [`stage_to_host!`](@ref), [`pinned_buffer`](@ref), and [`device_synchronize`](@ref) so `Diagnostics`, `VTKCallback`, and checkpoints transfer snapshots cleanly without unnecessary kernel blocking.

```julia
using CUDA, LBM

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

## 2. Plimpton Sequential Ghost-Inclusive Sweep (`LBMMPIExt`)

Because D2Q9, D3Q19, and D3Q27 stream diagonally across edges and corners (e.g., $\mathbf{c}_i = (1, -1, 1)$), a single non-sequential face exchange leaves diagonal ghost corners stale. Instead of maintaining 8-neighbor (2D) or 26-neighbor (3D) corner buffers, `DistributedDomain.jl` performs a Plimpton sequential coordinate sweep in at most $2D$ neighbor messages:

1. **Axis 1 (`x`):** Exchange $\pm x$ interior face slabs `[1:Ny, 1:Nz]`.
2. **Axis 2 (`y`, $D \ge 2$):** Exchange $\pm y$ slabs spanning the full halo-inclusive `x` extent `(1-h):(Nx+h)`. Wait-then-pack automatically propagates all 2D corners.
3. **Axis 3 (`z`, $D = 3$):** Exchange $\pm z$ slabs spanning the full halo-inclusive `x, y` rectangle, populating every 3D edge tube and corner cube.

### Key Properties

- **Compressible & Obstacle Halo Discipline:** `Simulation` automatically expands ghost widths (`halo >= 2` when multi-rank MPI runs with immersed Bouzidi obstacles) and synchronizes macroscopic `(rho, u, p, T, B, psi)` slabs in Pass 2 so centered FD gradients match 1-rank runs to $L_\infty \le 10^{-14}$.
- **Deterministic In-Process Harness:** `make_simulated_comms(nr)` + `run_simulated_ranks` executes multi-rank Plimpton halo sweeps inside ordinary Julia `@async` tasks for fast unit testing (`examples/mpi_plimpton_demo.jl`) and IDE debugging without `mpiexec`.
- **GPU Host Staging Fallback:** When running `CUDABackend()` under MPI without a CUDA-aware transport, `GhostExchange` stages contiguous boundary slabs through host memory automatically.

```julia
using KernelAbstractions: CPU
using LBM

comms = make_simulated_comms(4)
masses = run_simulated_ranks(comms) do c
    sim = Simulation(CPU(); dim = 2, N = (16, 16), comm = c, procs = (2, 2))
    init_fields!(sim; rho = 1.0, u = (0.02, 0.0))
    run_simulation!(sim; nsteps = 5)
    compute_total_mass(sim)
end
```
