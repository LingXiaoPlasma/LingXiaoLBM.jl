# AGENTS.md — AI Development Guidelines for LingXiaoLBM.jl

`LingXiaoLBM.jl` is a pure-Julia Struct-of-Arrays (SoA) double-buffered Lattice-Boltzmann solver for 1D, 2D, and 3D weakly compressible (isothermal) and shock-capturing compressible hydrodynamics and visco-resistive magnetohydrodynamics (MHD) across `1D1C` through `3D3C` (`CPU`, `CUDA`, and `MPI`).

Every agent session working in this repository must follow the rules below.

---

## 1. Single Public Simulation Path

- The user-facing simulation path is `Simulation` (`src/simulation/Simulation.jl`) → `init_fields!` → `step!` / `run_simulation!` (dispatching internally to `_step_compressible!` or the isothermal hydro / MHD pull-stream-collide passes in `src/kernels/KernelsHydroCPU.jl`, `KernelsHydroKA.jl`, `src/kernels/KernelsMHDCPU.jl`, `KernelsMHDKA.jl`, and `src/kernels/KernelsCompressible.jl`).
- A capability is **not** implemented until a user can configure, initialize, and advance it through `Simulation`, `init_fields!`, and `step!`. Standalone kernels, parallel state containers, or boundary/closure helpers that `step!` never calls do not count as shipped features.

---

## 2. Capability Tiers & Support Matrix Contract

Every module and feature belongs to one of three tiers:

- **`(a)` Validated on `step!` (listed with a concrete `Verified` test file in `docs/src/support_matrix.md` §§1–4)**: Reachable from `Simulation` / `init_fields!` / `step!` **and** verified against physics or numerical analysis on non-trivial states:
  - analytical laminar/MHD channel profiles, viscous/resistive decay rates, or linear Alfvén dispersion (`test/test_poiseuille_couette.jl`, `test/test_thermal_couette.jl`, `test/test_hartmann.jl`, `test/test_taylor_green_3d.jl`, `test/test_alfven_wave.jl`),
  - Riemann shock tubes, compressible MHD vortex/reconnection benchmarks, curved-body drag/Strouhal numbers, or magnetized bow shocks (`test/test_sod_shock_tube.jl`, `test/test_brio_wu.jl`, `test/test_orszag_tang.jl`, `test/test_cylinder_wake.jl`, `test/test_harris_reconnection.jl`, `test/test_magnetized_obstacle.jl`), or
  - multi-resolution spatial convergence slopes, discrete conservation laws, and machine-precision `CPU` (`Polyester`) / `KernelAbstractions` / `CUDA` / multi-rank `MPI` parity on non-uniform states (`test/test_cpu_kernels.jl`, `test/test_gpu_backend.jl`, `test/test_mpi_distributed.jl`).
- **`(b)` Experimental**: Standalone kernels or prototypes not wired into `Simulation` / `step!`, or features with algebraic/self-consistency checks only. Symbols belonging only to `(b)` modules stay inside their submodule (`LingXiaoLBM.<Submodule>.*`) and **must not** be re-exported from top-level `src/LingXiaoLBM.jl` or claimed as supported in `docs/src/support_matrix.md` §§1–4.
- **`(c)` Toy, facade, or superseded duplicate (delete)**: Code whose name promises physics it does not evolve, mock communication paths that bypass `GhostExchange`, or older kernels left beside their replacements. Delete `(c)` code, its exports, its tests, and its doc claims outright.

Every table row in `docs/src/support_matrix.md` §§1–4 strictly requires **`(a)`** verification with a non-empty `Verified` reference, and out-of-scope regimes must remain explicitly bounded in `docs/src/support_matrix.md` §§5–6.

### Baseline Module Triage (Keep in Sync as PRs Land)

- **`(a)` Core `step!` path**:
  - `core/*` (`TimerUtils`, `BackendServices`, `Units`, `Lattices`, `Grids`, `Distributions`, `Workspace`),
  - `kernels/*` (`Equilibrium`, `Collisions`, `Moments`, `KernelsHydroCPU`, `KernelsHydroKA`, `KernelsMHDCPU`, `KernelsMHDKA`, `KernelsCompressible`, `KernelsVectorial`),
  - `numerics/*` (`Forcing`, `TurbulenceLES`, `CompressibleConfig`, `LatticeGLM`, `CubicDefect`, `ShockSensor`, `NestedRefinement`),
  - `physics/*` (`FieldSplitting`, `Boundaries` + `boundaries/*`, `Obstacles`, `Bouzidi`, `Ionosphere`),
  - `parallel/DistributedDomain.jl` (`CartesianPartition`, Plimpton `GhostExchange` with reusable `MPI.MultiRequest` slots, and the deterministic `SimulatedMPIComm` lockstep test harness sharing the exact `pack_halo_axis!` / `unpack_halo_axis!` path with `ext/LingXiaoLBMMPIExt.jl`) + `LingXiaoBaseCUDAExt`,
  - `simulation/*` (`Simulation`, `Diagnostics`, `IO`, `Callbacks`, `PrecompileWorkload`).
  - *Known wiring notes*:
    - `LatticeGLM` (`glm = true`) is wired into `init_fields!` and `step!` across isothermal MHD (`KernelsMHDCPU`/`KernelsMHDKA`), compressible `:hermite` (`KernelsCompressible`), and compressible `:vectorial` (`KernelsVectorial`).
    - `EDMForcing` (`forcing_scheme = EDMForcing()`) is isothermal-only; passing it with `compressible = true` throws `ArgumentError`.
    - `D1Q5` (`halo = 2`) is verified on `step!` CPU/KA parity (`test/test_cpu_kernels.jl`) and `D3Q15` is verified for 4th-order algebraic isotropy (`test/test_lattices.jl`); compressible shock-capturing benchmarks and `CubicDefect` target the 1-hop Hermite sets (`D1Q3`, `D2Q9`, `D3Q19` / `D3Q27`), while `:vectorial` and Berger–Colella `reflux = true` target axial sets (`D1Q3`/`D1Q3_mag`, `D2Q5`, `D3Q7`).
- **`(b)` Experimental / standalone (do not export from top-level `LBM`)**: None currently in `src/`. Any future experimental module (such as non-uniform / AMR grids under `AbstractLBMGrid` or multi-speed extended stencils) must stay unexported until wired end-to-end into `Simulation` / `step!`.
- **`(c)` Toy, facade, or superseded modules**: None present. Keep native CPU (`Polyester`) and portable (`KernelAbstractions`) kernels paired under the single `Simulation` / `step!` driver rather than introducing parallel state containers or separate stepping APIs.

---

## 3. Workflow: Investigate First

1. **Feasibility report before code**: Design and integration questions require a read-only investigation before editing `src/`. Check SoA array layouts (`(N_tot..., Q)` with spatial `x` stride-1), bytes-per-cell memory footprint, acoustic/fast-magnetosonic CFL and 3-speed positivity bounds ($\|\tilde{\mathbf{u}}\|_\infty + c_f < 1$, $\tau > 0.5$, inner-dipole $v_A$ vs `D3Q7` $c_{s,m} = 0.5$), `Simulation` / `step!` integration points, and overlap with existing modules.
2. **"Not feasible" or "not worth it" is an acceptable outcome**: If a blocking physical or architectural premise fails (for example, high-Mach $M_s \sim 5\text{–}10$ blunt-body global planetary magnetospheres on uniform 1-hop 3-speed lattices with `U0 = 0`, or an abstraction that breaks `0 B` CPU steady-state allocations / GPU scalar-free execution without capability gain), report the finding and stop. Do not build standalone wrappers around a failed premise.
3. **Issues and prompts are questions, not checklists**: Work from concrete physical or numerical problems and resolve blocking questions first. Do not treat "Phase N" feature tables or unedited agent-generated text as specifications.

---

## 4. Acceptance Criteria

Every feature or fix must meet outcome-based criteria:

- **Wired into `Simulation` / `init_fields!` / `step!`**: Reachable from the main simulation driver across `CPU()` (`Polyester`) and `KernelAbstractions` (`use_ka_on_cpu = true` / `CUDABackend()`), with invalid option combinations (such as `tau <= 0.5`, nonzero Galilean shift `U0` across solid walls or internal obstacles, or mismatched partition/communicator sizes) throwing `ArgumentError` rather than silently degrading.
- **Reproduces a known result**: Verified end-to-end against an analytical profile, linear dispersion/damping rate, Riemann solution, or second-order spatial convergence slope.
  - Run smooth convergence, viscous/resistive decay, and linear Alfvén dispersion fits without shock-sensor artificial dissipation (`shock_sensor = false`, `c_hyper = 0`, `c_filter = 0`) and assert `sim.work.floor_hits[1] == 0`. Positivity floors (`rho_floor`, `p_floor`) and shock-capturing filters/hyperviscosity clip unstable or under-resolved runs into bounded wrong answers and degrade smooth accuracy.
- **Zero-allocation & GPU/MPI parity preserved**: Steady-state CPU `step!(sim)` must maintain `0 B` heap allocations after warmup (`test/test_alloc_scaling.jl`), GPU kernels must pass under `CUDA.allowscalar(false)` (`test/test_gpu_backend.jl`), and Plimpton halo sweeps must preserve multi-rank vs serial parity (`test/test_mpi_distributed.jl`).
- **Superseded code deleted**: Remove replaced functions, types, exports, tests, and docs in the same PR.
- **Dependency discipline**: Do not add a package to `[deps]` in `Project.toml` without measuring and reporting `using LingXiaoLBM` load time and precompile time before and after. Put optional hardware/MPI integrations in `[weakdeps]` + `ext/` (`LingXiaoLBMMPIExt`, and `LingXiaoBaseCUDAExt` via `LingXiaoBase`), plotting (`CairoMakie`) in `docs/`, and test-only packages in `[extras]` / `[targets]`.

---

## 5. Banned Patterns

- **Parallel implementations**: Never add a second grid/state container, separate collide-then-stream pipeline beside the double-buffered pull-stream-collide stepper, duplicate halo exchanger alongside Plimpton `GhostExchange`, or alternate simulation driver outside `Simulation`.
- **Unreachable top-level exports**: Never `export` symbols from `src/LingXiaoLBM.jl` that are not part of the public `Simulation` / `step!` workflow (internal kernel drivers in `KernelsHydroCPU`, `KernelsHydroKA`, `KernelsMHDCPU`, `KernelsMHDKA`, and `KernelsCompressible` remain unexported, as must any standalone `(b)` prototypes).
- **Constant- or trivial-state tests as feature verification**:
  - Uniform resting states ($\rho \equiv \text{const}$, $\mathbf{u} \equiv \mathbf{0}$, $\mathbf{B} \equiv \text{const}$) check quadrature weight sums only; streaming shifts, finite-difference velocity/scalar gradients, cubic-defect corrections (`CubicDefect`), Lorentz stresses, and halo exchanges vanish on uniform states.
  - Purely 1D or symmetric states hide transposed velocity/component indices (`c[α, i]`, `g[I..., k, a]`), missing transverse $\phi_{a,k}$ fluxes ($C > D$), sign errors in $\mathbf{B}_0 + \mathbf{B}_1$ background-field cross terms, and broken Plimpton corner propagation across multi-dimensional rank boundaries.
  - Documentation code blocks must use real, current function signatures — syntax-only parsing (`Meta.parseall`) is not enough.
- **Overbroad documentation claims**: Never claim arbitrary lattices, unconditional stability, exact $\nabla \cdot \mathbf{B} = 0$ everywhere in 2D/3D, adaptive mesh refinement, hypersonic blunt-body capability, or full global planetary magnetosphere fidelity (`docs/check_claims.jl` and `docs/src/support_matrix.md` §§5–6).
- **Multi-topic "Phase N" PRs**: Keep each PR scoped to a single bug fix, a single `(c)` removal, or a single coherent capability.

---

## 6. Bug-Fault Testing

Tests must fail when the code is wrong. When adding or revising tests for streaming/collision kernels, equilibria, boundary/Bouzidi closures, MHD/GLM operators, or MPI halo sweeps, verify fault sensitivity on non-uniform states by temporarily injecting plausible bugs (and reverting them before committing):

1. **Flip streaming pull direction or opposite-link indices** (e.g., pull from `I + c_i` instead of `I - c_i - U0`, or swap `lat.opp[i]` in bounce-back / Bouzidi cut links);
2. **Drop a coupling or correction term** (omit the Maxwell stress or $\mathbf{B}_0 \otimes \mathbf{B}_1 + \mathbf{B}_1 \otimes \mathbf{B}_0$ split cross terms, drop the compressible cubic-defect tensor $\Psi_i$, or omit the Guo half-step body-force velocity shift);
3. **Flip a sign** in Dellar induction flux ($u_\beta B_\alpha - B_\beta u_\alpha$), Dedner GLM $\psi$ flux / damping (`LatticeGLM`), or Bouzidi interpolation fraction $q \in (0, 1]$;
4. **Break multi-pass or Plimpton stage ordering** (skip intermediate velocity/macroscopic halo synchronization before HRR `compute_grad_u_*!` or compressible stabilize/filter passes, or pack axis `d > 1` without halo-inclusive spans on axes `< d`).

If a test still passes under any relevant fault above, rewrite the test so it catches the fault, or delete the test if it duplicates a stronger check.

---

## 7. Pull Request Evidence & Independent Review

- **Disclose gaps upfront**: Every PR description must explicitly list:
  1. what is **stubbed** or restricted (`D × C` combinations, lattices, collision models, isothermal vs compressible paths, `U0` / Mach limits, boundary/obstacle closures, `CUDA` / `MPI` support),
  2. what is **unwired** from `Simulation` / `init_fields!` / `step!`, and
  3. what remains **untested** or untestable by the automated suite (e.g., `CUDA` hardware execution when no GPU is available).
- **Commands and verbatim output**: Provide the exact commands run and paste raw terminal output (test counts, fitted convergence slopes/damping rates, `floor_hits`, `@allocated` bytes, CPU/KA/MPI $L_\infty$ diffs, timings) rather than prose summaries.
- **Independent adversarial review**: Review must be performed by a separate agent or fresh session prompted specifically to look for **code that passes its tests while being physically or numerically wrong** (swapped velocity/component indices, missing $\mathbf{B}_0$ split terms, `rho_floor`/`p_floor` or shock-sensor dissipation masking super-CFL instability, broken parity between `Polyester` CPU and `KernelAbstractions` kernels, or documentation claims stronger than test assertions).

---

## 8. Repository Verification & Infrastructure Notes

- **Shell quoting on Windows PowerShell**: Escape double quotes inside `julia -e "..."` as `` `" `` (for example, `julia --project=. -e "using Test, LingXiaoLBM; include(\`"test/test_alfven_wave.jl\`")"`), or use single-quoted `-e '...'` strings when no PowerShell variable interpolation is needed.
- **Iterate with targeted test files** before running the full suite:
  ```powershell
  julia --project=. -e "using Test, LingXiaoLBM; include(\`"test/test_cpu_kernels.jl\`")"
  ```
- **Physics, parity & numerical correctness suites**:
  - Units, lattices & grids: `test/test_units.jl`, `test/test_lattices.jl`, `test/test_grids.jl`
  - Laminar, thermal & MHD channel convergence: `test/test_poiseuille_couette.jl`, `test/test_thermal_couette.jl`, `test/test_hartmann.jl`, `test/test_taylor_green_3d.jl`
  - Waves, shocks & reconnection: `test/test_alfven_wave.jl`, `test/test_field_splitting.jl`, `test/test_sod_shock_tube.jl`, `test/test_brio_wu.jl`, `test/test_orszag_tang.jl`, `test/test_galilean_supersonic.jl`, `test/test_harris_reconnection.jl`
  - Curved obstacles & magnetized bow shocks: `test/test_bouzidi_obstacles.jl`, `test/test_cylinder_wake.jl`, `test/test_magnetized_obstacle.jl`
  - Backends, I/O, allocations & QA: `test/test_cpu_kernels.jl`, `test/test_gpu_backend.jl`, `test/test_mpi_distributed.jl`, `test/test_io_callbacks.jl`, `test/reference_fingerprints.jl`, `test/test_alloc_scaling.jl`, `test/test_aqua.jl`, `test/test_explicit_imports.jl`, `test/jet_check.jl`
- **Documentation consistency gates** (`julia --project=. test/test_docs.jl`):
  These scripts verify **internal consistency only**, never physical correctness:
  - `docs/check_claims.jl`: forbidden phrasing (`FORBIDDEN`), `LATTICE_CONTRACT` vs `src/core/Lattices.jl`, and non-empty `Verified` cells in `docs/src/support_matrix.md`.
  - `docs/check_pages.jl`: `@autodocs` submodule list in `docs/src/api.md` must match `using .<Submodule>` lines in `src/LingXiaoLBM.jl` without duplicates; `pages` in `docs/make.jl` must match `docs/src/**/*.md`.
  - `docs/check_api_coverage.jl` & `test/test_docs.jl`: every exported symbol requires a docstring (`ALLOWLIST_CEILING = 0`), `@docs` blocks in `docs/src/api.md` must name exported symbols, every `examples/*.jl` script (except `example_utils.jl`) must be referenced in `docs/src/` or `README.md`, and `test/test_docs.jl` enforces `length(exported_names()) >= 200`.
  - `docs/check_tables.jl`: `.jl` file paths cited in `docs/src/numerical_verification.md` §8 must exist on disk, and every `benchmark/*.jl` script must be cited there.
  - `docs/check_figures.jl`: hashes source files listed in `docs/figures.toml` (`docs/generate_figures.jl`, `examples/*.jl`, `benchmark/*.jl`) and `test/reference_fingerprints.jl`. Editing a tracked source file or `test/reference_fingerprints.jl` requires regenerating the figure manifest (`julia --project=docs docs/generate_figures.jl`).
- **CI workflows (`.github/workflows/`)**:
  - `CI.yml` enforces `Runic.jl` formatting on `.jl` files, runs `Pkg.test()` across Ubuntu/macOS/Windows, runs `test/test_docs.jl` + `docs/check_figures.jl`, runs weekly smoke examples (`docs/run_examples.jl`), and runs advisory `JET` checks (`test/jet_check.jl`).
  - `mpi.yml` invokes `test/test_mpi_distributed.jl` both single-process (`SimulatedMPIComm`) and under `mpirun -n 1`, `-n 2`, and `-n 4`; update `mpi.yml` and `test/runtests.jl` together whenever renaming or reorganizing distributed tests.
  - `docs.yml` runs all `docs/check_*.jl` gates and builds/deploys `docs/make.jl`; `benchmarks.yml` tracks PR performance against `main` via `AirspeedVelocity` (`benchmark/benchmarks.jl`).
