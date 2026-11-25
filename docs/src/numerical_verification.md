# Numerical Verification & Regression Gates

Correctness across all `LingXiaoLBM.jl` modules is locked down by continuous automated test suites covering algebraic lattice properties, convergence rates, backend bit-level/FP parity, memory allocations, regression fingerprints, and documentation provenance.

## 1. Lattice Moment Isotropy (`test/test_lattices.jl`)

Every [`VelocitySet`](@ref) verifies exact mass conservation ($\sum_i w_i = 1$), vanishing odd moments, isotropic second/fourth/sixth-order Hermite tensors, weighted Gram-Schmidt MRT orthogonality ($\mathbf{M}\mathbf{W}\mathbf{M}^\top$ diagonal), and involutive opposite direction maps.

## 2. Second-Order Spatial Convergence & Collision Accuracy

Channel Poiseuille (`test/test_poiseuille_couette.jl`), Couette, and 1D2C/2D2C Hartmann (`test/test_hartmann.jl`) benchmarks verify exact spatial second-order convergence under grid refinement and sub-percent accuracy across `BGK`, `TRT` (`magic = 3/16`), `MRT`, and `HRR`.

## 3. CPU vs KernelAbstractions vs CUDA Precision Parity

Every physics regime tests host `Polyester` kernels against portable `KernelAbstractions` (`use_ka_on_cpu = true`) and NVIDIA `CUDA.CUDABackend()`:

- **Host CPU vs KA:** Agrees within $L_\infty \le 10^{-13}$ in `Float64` (`test/test_cylinder_wake.jl`, `test/test_alfven_wave.jl`).
- **Host CPU vs CUDA:** Agrees within FP64 ($< 10^{-12}$) and FP32 ($< 10^{-5}$) tolerances with zero scalar kernel indexing under `CUDA.allowscalar(false)` (`test/test_gpu_backend.jl`).

## 4. Distributed MPI Parity (`L∞ ≤ 10⁻¹⁴`)

`test/test_mpi_distributed.jl` compares 2-rank and 4-rank decompositions against 1-rank serial references across 1D, 2D, and 3D isothermal and compressible Hydro/MHD (including curved Bouzidi obstacles crossing rank boundaries, parallel `.pvtr` export, and sharded JLD2 checkpoint/restart) under both `SimulatedMPIComm` and real `mpiexec` processes (`LingXiaoLBMMPIExt`), verifying machine-precision $L_\infty \le 10^{-14}$ parity. `test/test_nested_refinement.jl` and `test/test_ionosphere_mi.jl` further verify multi-rank parity for co-located and partial-overlap sub-communicator static `2:1` nested MPI and coupled M–I runs.

## 5. Steady-State Allocation Floor (`test/test_alloc_scaling.jl`)

Single-step steady `step!(sim)` execution on CPU (`1D1C` through `3D3C`, `BGK`/`TRT`/`MRT`/`HRR`, compressible MHD + GLM, `:vectorial` Boris/Hall MHD, tilted-dipole M–I with corotation and auroral conductance, and static `2:1` nested refinement with refluxing) is gated at **`0 B` heap allocations** across grid sizes and thread counts (`@allocated == 0` after warmup).

## 6. Reference Fingerprints (`test/reference_fingerprints.jl`)

SHA-locked regression fingerprints across representative `1D`, `2D`, and `3D` Hydro and MHD runs catch unintended numerical drift down to floating-point rounding. `docs/check_figures.jl` ensures `test/reference_fingerprints.jl` matches the SHA recorded when documentation figures were generated.

## 7. Type Stability (`test/jet_check.jl`) & Package Hygiene

`JET.@test_opt` verifies type stability on core hot paths, `Aqua.jl` checks method ambiguities and unbound type parameters, and `ExplicitImports.jl` enforces explicit module imports.

## 8. Reproducing every number

Every benchmark table, plot, and regression metric in this documentation maps to a checked-in script:

| Result Category | Script / Gate | Command Prefix & Notes |
| :--- | :--- | :--- |
| Full BenchmarkTools suite (7 groups + alloc gate) | `benchmark/benchmarks.jl` | `--project=benchmark` (`BenchmarkTools` suite & allocation check) |
| CPU 1T / 4T MLUPS & KA comparison | `benchmark/cpu_kernels.jl` | `--threads=4 --project=benchmark` (`arrowlake-s` host baseline) |
| GPU vs CPU FP32/FP64 & DRAM roof-line | `benchmark/gpu_kernels.jl` | `--project=benchmark` (`CUDABackend()` vs `CPU()` parity & GB/s) |
| MS-MPI 1/2/4-rank strong & weak scaling | `benchmark/mpi_scaling.jl` | `mpiexec -n 4 julia --project=benchmark` (strong & weak scaling) |
| Vectorial Boris/Hall, M–I & nested 2:1 benchmarks | `benchmark/nested_mi_benchmarks.jl` | `--threads=1` / `--threads=4 --project=benchmark` (`0 B` alloc & reflux audit) |
| CPU steady-state `0 B` allocation regression | `test/test_alloc_scaling.jl` | `--project=.` (`@allocated == 0` across 1D–3D Hydro/MHD) |
| Numerical reference fingerprints | `test/reference_fingerprints.jl` | `--project=.` (regression SHA & state locks) |
| Full unit & integration test suite | `test/runtests.jl` | `Pkg.test()` (`Aqua`, `ExplicitImports`, unit/physics, MPI, docs) |
| Documentation figure generation (`CairoMakie`) | `docs/generate_figures.jl` | `--project=docs` (writes 12 PNGs & updates `docs/figures.toml`) |
| Example scripts smoke execution (`LBM_EXAMPLE_STEPS=2`) | `docs/run_examples.jl` | `--project=.` (sequential smoke verification of `examples/`) |
