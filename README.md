# LBM.jl

*Pure-Julia 1D, 2D, and 3D Lattice-Boltzmann solver for compressible hydrodynamics and magnetohydrodynamics (MHD) across CPU, CUDA, and MPI.*

[![CI](https://github.com/henry2004y/LBM.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/henry2004y/LBM.jl/actions/workflows/CI.yml)
[![MPI](https://github.com/henry2004y/LBM.jl/actions/workflows/mpi.yml/badge.svg)](https://github.com/henry2004y/LBM.jl/actions/workflows/mpi.yml)
[![Documentation](https://img.shields.io/badge/docs-vitepress-blue.svg)](https://henry2004y.github.io/LBM.jl/dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

---

## Overview

`LBM.jl` supersedes `grasingerm/lbxflow` with a clean, Struct-of-Arrays (SoA) double-buffered Lattice-Boltzmann framework supporting `1D1C` through `3D3C` hydrodynamics and resistive MHD. It unifies isothermal and shock-capturing compressible regimes under a single compile-time parameterized API running portably on multi-threaded CPUs (`Polyester`), NVIDIA GPUs (`CUDA.jl`), and distributed clusters (`MPI.jl` via the $2D$-message Plimpton sweep).

```mermaid
flowchart TB
    subgraph SETUP["1 · Problem Setup"]
        GRID["UniformGrid{D,FT}<br/>1D1C · 1D2C · 1D3C · 2D2C · 2D3C · 3D3C"]
        LAT["VelocitySet{D,Q,FT}<br/>D1Q3..D3Q27 · D1Q3_mag..D3Q7"]
        BC["Boundaries & Bodies<br/>2D faces · SDF Obstacles + Bouzidi"]
        GRID ~~~ LAT ~~~ BC
    end

    subgraph STEP["2 · Two-Pass Double-Buffered Time Step"]
        HYDRO["Hydro & Transverse<br/>f_i + φ_{a,k} · BGK/TRT/MRT/HRR"]
        COMP["Compressible Shocks<br/>Total energy h_i · Φ_cubic · Sensor"]
        MHD["Dellar Vector MHD<br/>g_{k,α} · B₀ Splitting · GLM ψ"]
        HYDRO --> COMP --> MHD --> HYDRO
    end

    subgraph BACKENDS["Hardware Extensions"]
        CPU["CPU<br/>Polyester (0 B alloc) & KA"]
        CUDA["GPU<br/>LBMCUDAExt (FP32/FP64)"]
        MPI["Distributed<br/>LBMMPIExt Plimpton 2D Sweep"]
        CPU ~~~ CUDA ~~~ MPI
    end

    subgraph OUT["3 · Diagnostics & I/O"]
        DIAG["Conservation & Force<br/>div B · J · Reconnection · F_obs"]
        IO["Restart & ParaView<br/>JLD2 Checkpoints · .vtr / .pvd"]
        DIAG ~~~ IO
    end

    SETUP --> STEP
    BACKENDS -.-> STEP
    STEP --> OUT
```

---

## Key Features

- **Unified `1D1C`–`3D3C` Lattice Hierarchy:** Compile-time `VelocitySet{D, Q, FT}` instances (`D1Q3`, `D1Q5`, `D2Q9`, `D3Q19`, `D3Q27` and magnetic sets `D1Q3_mag`, `D2Q5`, `D2Q9_mag`, `D3Q7`, `D3Q15`) paired with transverse auxiliary distributions $\phi_{a,k}$ when vector components $C > D$.
- **Four Collision Operators, Forcing & LES:** `BGKCollision`, `TRTCollision` (`magic = 3/16`), weighted Gram-Schmidt `MRTCollision`, and Hybrid Recursive Regularization `HRRCollision`, alongside `GuoForcing`/`EDMForcing` and local `SmagorinskyLES`.
- **Compressible Shock-Capturing Physics:** Double-distribution total-energy $h_i$ with tunable $\gamma$ and Prandtl number, third-order Hermite cubic Mach-defect correction $\Psi_i$, integer Galilean stencil shifts $\mathbf{U}_0$, and normalized Ducros/pressure shock sensors.
- **Dellar Vector MHD & Background Field Splitting:** Component-wise magnetic populations $g_{k,\alpha}$ with static analytical splitting $\mathbf{B} = \mathbf{B}_0 + \mathbf{B}_1$ (`UniformBackgroundField`, `LineDipole2D`, `DipoleField`) and hyperbolic-parabolic Lattice-Dedner GLM $\psi$ divergence cleaning.
- **Curved Immersed Obstacles & Domain Boundaries:** SDF primitives (`CylinderObstacle`, `SphereObstacle`, `BoxObstacle`, `EllipsoidObstacle`, `MaskObstacle`, `CustomSDFObstacle`, `UnionObstacle`) with moving/rotating, thermal, and insulating/conducting walls, linear/quadratic Bouzidi curved interpolation, and Wen et al. + Maxwell force evaluation.
- **Zero-Allocation CPU Kernels & Hardware Extensions:** Steady-state `step!(sim)` runs with `0 B` CPU heap allocations under `Polyester`; weakdeps `LBMCUDAExt` (`CUDABackend()`, `Float32`/`Float64`, `CUDA.allowscalar(false)`) and `LBMMPIExt` ($2D$-message Plimpton sequential ghost-inclusive halo sweep + `SimulatedMPIComm`) scale across GPUs and MPI ranks.

---

## Installation

Install `LBM.jl` from the Julia package manager:

```julia
using Pkg
Pkg.add(url = "https://github.com/henry2004y/LBM.jl")
```

To enable GPU acceleration or distributed MPI, install `CUDA` and/or `MPI` in your project environment and load them alongside `LBM`:

```julia
using CUDA, MPI, LBM
```

> **Note on General Registry Registration:** Because `LBM` is a 3-character package name (`< 5` characters), submitting `LBM.jl` to Julia's General Registry triggers the standard 3-day manual naming review window.

---

## Quickstart

### 1D3C Circularly Polarized Alfvén Wave (Field Splitting)

```julia
using KernelAbstractions: CPU
using LBM

sim = Simulation(
    CPU();
    dim = 1,
    n_comp = 3,
    N = 64,
    bounds = ((0.0, 1.0),),
    lattice = D1Q3(),
    magnetic_lattice = D1Q3_mag(),
    collision = BGKCollision(; tau = 0.56),
    mhd = true,
    field_splitting = UniformBackgroundField((0.05, 0.0, 0.0)),
    tau_g = 0.56,
)

init_fields!(
    sim;
    rho = 1.0,
    u = x -> (0.0, -1.0e-4 * cos(2 * pi * x[1]), -1.0e-4 * sin(2 * pi * x[1])),
    B = x -> (0.0, 1.0e-4 * cos(2 * pi * x[1]), 1.0e-4 * sin(2 * pi * x[1])),
)

run_simulation!(sim; nsteps = 160)
```

### 2D2C Compressible Orszag-Tang Vortex (HRR + Shock Sensor + GLM)

```julia
using KernelAbstractions: CPU
using LBM

sim = Simulation(
    CPU();
    dim = 2,
    n_comp = 2,
    N = (128, 128),
    bounds = ((0.0, 1.0), (0.0, 1.0)),
    collision = HRRCollision(; tau = 0.515, sigma = 0.98),
    mhd = true,
    tau_g = 0.515,
    compressible = true,
    gamma = 5 / 3,
    cubic_defect = true,
    shock_sensor = true,
    glm = true,
    glm_alpha = 0.08,
)

u0 = 0.15
B0 = 0.09
init_fields!(
    sim;
    rho = 1.0,
    u = x -> (-u0 * sin(2 * pi * x[2]), u0 * sin(2 * pi * x[1])),
    p = 0.0375,
    B = x -> (-B0 * sin(2 * pi * x[2]), B0 * sin(4 * pi * x[1])),
)

run_simulation!(sim; nsteps = 100)
```

See `examples/` for 8 complete standalone scripts covering Poiseuille/Hartmann flow, Alfvén waves, Sod & Brio-Wu shock tubes, Orszag-Tang GLM, Bouzidi cylinder wakes, Harris sheet reconnection, magnetized dipole bow shocks, and multi-rank Plimpton MPI. Every script supports `LBM_EXAMPLE_STEPS=2` smoke execution via `docs/run_examples.jl`.

---

## Documentation Map

| Page | Topics Covered |
| :--- | :--- |
| [Home](https://henry2004y.github.io/LBM.jl/dev/) | Package architecture, quickstart Hydro & MHD workflows |
| [Getting Started](https://henry2004y.github.io/LBM.jl/dev/getting_started/) | Installation, `LBMUnits` conversions, runnable `examples/` |
| [Support Matrix](https://henry2004y.github.io/LBM.jl/dev/support_matrix/) | Lattice contract (`D1Q3`–`D3Q27`), BCs, backends, verified coverage |
| [Mathematical Formulation](https://henry2004y.github.io/LBM.jl/dev/mathematical_formulation/) | `D × C` transverse populations, BGK/TRT/MRT/HRR, Dellar MHD & splitting |
| [Compressible & Shocks](https://henry2004y.github.io/LBM.jl/dev/compressible_and_shocks/) | Total energy $h_i$, cubic defect $\Psi_i$, shock sensor, Lattice-Dedner GLM |
| [Boundaries & Obstacles](https://henry2004y.github.io/LBM.jl/dev/boundaries_and_obstacles/) | $2D$-face domain BCs, SDF obstacles, Bouzidi curved walls, force computation |
| [Distributed MPI & GPU](https://henry2004y.github.io/LBM.jl/dev/distributed_and_gpu/) | `CUDA` extension (`FP32`/`FP64`), Plimpton $2D$-message MPI sweep |
| [Visualization & I/O](https://henry2004y.github.io/LBM.jl/dev/visualization/) | `.vtr`/`.pvd` ParaView output, `JLD2` checkpoints, `ReadVTK` + `CairoMakie` |
| [Numerical Verification](https://henry2004y.github.io/LBM.jl/dev/numerical_verification/) | Isotropy, convergence, `0 B` allocation gate, reference fingerprints, reproduction table |
| [Physical Validations](https://henry2004y.github.io/LBM.jl/dev/physical_validations/) | 10 canonical fluid and plasma validation benchmarks |
| [Computational Performance](https://henry2004y.github.io/LBM.jl/dev/performance/) | Roof-line analysis, CPU 1T/4T, RTX 5070 GPU, and MS-MPI scaling |
| [API Reference](https://henry2004y.github.io/LBM.jl/dev/api/) | Complete `@autodocs` documentation for all 25 submodules |

---

## Verification & Benchmarks

`LBM.jl` passes 2,400+ unit, physics, parity, QA, and documentation checks across 1D/2D/3D regimes:

| Benchmark / Gate | Verification Criterion | Test File |
| :--- | :--- | :--- |
| **Lattice Isotropy & MRT** | Exact moments, Gram-Schmidt orthogonality, opposite maps | `test/test_lattices.jl` |
| **Poiseuille, Couette & Thermal** | 2nd-order spatial convergence, Brinkman heating profile | `test/test_poiseuille_couette.jl`, `test/test_thermal_couette.jl` |
| **Hartmann MHD Duct (1D/2D)** | Insulating & conducting walls up to $\text{Ha} = 20$ | `test/test_hartmann.jl` |
| **Alfvén Wave & Field Splitting** | Phase speed $v_A = B_0$, resistive damping, current density $\mathbf{J}$ | `test/test_alfven_wave.jl`, `test/test_field_splitting.jl` |
| **3D Taylor-Green Vortex** | Exponential decay $-2\nu k^2 t$, `SmagorinskyLES` | `test/test_taylor_green_3d.jl` |
| **1D Sod & Brio-Wu Shocks** | Exact Riemann $L_1$ match; all 5 MHD waves captured | `test/test_sod_shock_tube.jl`, `test/test_brio_wu.jl` |
| **2D/3D Orszag-Tang GLM** | $>5\times$ monopole reduction via GLM, energy conservation | `test/test_orszag_tang.jl` |
| **Cylinder Wake & Magnetosphere** | Schäfer-Turek $C_D$ / $St$, Bouzidi curved walls, dipole bow shock | `test/test_cylinder_wake.jl`, `test/test_bouzidi_obstacles.jl`, `test/test_magnetized_obstacle.jl` |
| **Harris Sheet Reconnection** | $X$-point $J_z$ peak, flux growth $\Phi(t)$, `2D2C` & `2D3C` guide field | `test/test_harris_reconnection.jl` |
| **CUDA GPU Parity (`LBMCUDAExt`)** | `Float64` ($<10^{-12}$) & `Float32` ($<10^{-5}$), `allowscalar(false)` | `test/test_gpu_backend.jl` |
| **MPI Plimpton Sweep (`LBMMPIExt`)** | 1-, 2-, 4-rank vs serial parity $L_\infty \le 10^{-14}$ (`89.8%`–`93.6%` eff. at 4 ranks) | `test/test_mpi_distributed.jl` |
| **Steady-State Allocations & Locks** | `0 B` CPU heap allocations (`test_alloc_scaling.jl`) & SHA fingerprints | `test/test_alloc_scaling.jl`, `test/reference_fingerprints.jl` |
| **Docs & Provenance** | 100% exported docstrings (`214/214`), SHA-256 figure manifest | `test/test_docs.jl`, `docs/check_figures.jl` |

---

## License

`LBM.jl` is licensed under the [MIT License](LICENSE).
