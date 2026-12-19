```@raw html
---
layout: home

hero:
  name: "LingXiaoLBM.jl"
  text: "Pure-Julia 1D/2D/3D CFD & MHD"
  tagline: "Double-buffered Lattice-Boltzmann hydrodynamics and compressible magnetohydrodynamics across CPU, CUDA, and MPI"
  image:
    src: /logo.svg
    alt: LingXiaoPlasma logo
  actions:
    - theme: brand
      text: Getting Started
      link: /getting_started
    - theme: alt
      text: Support Matrix
      link: /support_matrix
    - theme: alt
      text: API Reference
      link: /api

features:
  - title: Unified D×C Lattice Hierarchy
    details: Supports 1D1C through 3D3C with transverse auxiliary populations, BGK/TRT/MRT/HRR collisions, Guo/EDM forcing, and Smagorinsky LES.
  - title: Compressible & Dellar Vector MHD
    details: Double-distribution total-energy and vectorial Jin–Xin (:vectorial + boris_cA) closures, cubic Mach-defect correction, Ducros/pressure shock sensor, B₀ + B₁ splitting, and Lattice-Dedner GLM.
  - title: CPU · CUDA · Plimpton MPI
    details: Allocation-free Polyester CPU loops, GPU kernels via KernelAbstractions & LingXiaoBaseCUDAExt, and 2D-message Plimpton halo sweeps via LingXiaoLBMMPIExt.
---
```

# LingXiaoLBM.jl Overview

`LingXiaoLBM.jl` (**灵鸮 / 凌霄**, *Língxiāo*) is a pure-Julia Lattice-Boltzmann solver for **1D, 2D, and 3D hydrodynamics and
magnetohydrodynamics (MHD)** in both weakly compressible (isothermal) and compressible
shock-capturing regimes. Inspired by related Julia Lattice-Boltzmann packages such as
[lbxflow](https://github.com/grasingerm/lbxflow), it combines Struct-of-Arrays (SoA)
double-buffered memory layouts with `Polyester.@batch` CPU threading, `CUDA.jl` device
extensions, and distributed `MPI.jl` domain decomposition.

## Architecture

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
        CUDA["GPU<br/>LingXiaoBaseCUDAExt (FP32/FP64)"]
        MPI["Distributed<br/>LingXiaoLBMMPIExt Plimpton 2D Sweep"]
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

## Quickstart: Isothermal Hydrodynamics

```julia
using KernelAbstractions: CPU
using LingXiaoLBM

bcs = DomainBoundaries(
    2;
    faces = (
        PeriodicBoundary(),
        PeriodicBoundary(),
        BounceBackBoundary((0.0, 0.0)),
        BounceBackBoundary((0.0, 0.0)),
    ),
)

sim = Simulation(
    CPU();
    dim = 2,
    N = (32, 64),
    collision = TRTCollision(; tau = 0.8, magic = 3 / 16),
    forcing = ConstantBodyForce((1.0e-5, 0.0)),
    forcing_scheme = GuoForcing(),
    bcs = bcs,
)

init_fields!(sim; rho = 1.0, u = (0.0, 0.0))
run_simulation!(sim; nsteps = 500)
```

## Quickstart: Compressible MHD with GLM

```julia
using KernelAbstractions: CPU
using LingXiaoLBM

sim = Simulation(
    CPU();
    dim = 2,
    n_comp = 2,
    N = (64, 64),
    bounds = ((0.0, 1.0), (0.0, 1.0)),
    collision = HRRCollision(; tau = 0.52, sigma = 0.98),
    mhd = true,
    tau_g = 0.52,
    compressible = true,
    gamma = 5 / 3,
    cubic_defect = true,
    shock_sensor = true,
    glm = true,
    glm_alpha = 0.08,
)

init_fields!(
    sim;
    rho = 1.0,
    u = x -> (-0.15 * sin(2 * pi * x[2]), 0.15 * sin(2 * pi * x[1])),
    p = 0.1,
    B = x -> (-0.09 * sin(2 * pi * x[2]), 0.09 * sin(4 * pi * x[1])),
)

run_simulation!(sim; nsteps = 100)
```

![Compressible Orszag-Tang 2D MHD Vortex](assets/figures/fig_orszag_tang_2d.png)

## Documentation Map

| Page | Topics Covered |
| :--- | :--- |
| [Getting Started](getting_started.md) | Installation, `LBMUnits` conversions, runnable `examples/` |
| [Support Matrix](support_matrix.md) | Lattice contract (`D1Q3`–`D3Q27`), BCs, backends, verified coverage |
| [Mathematical Formulation](mathematical_formulation.md) | `D × C` transverse populations, BGK/TRT/MRT/HRR, Dellar MHD & splitting |
| [Compressible & Shocks](compressible_and_shocks.md) | Total energy $h_i$, cubic defect $\Psi_i$, vectorial Jin–Xin relaxation, Boris limiter, shock sensor, Lattice-Dedner GLM |
| [Boundaries & Obstacles](boundaries_and_obstacles.md) | $2D$-face domain BCs, SDF obstacles, Bouzidi curved walls, force computation |
| [Distributed MPI & GPU](distributed_and_gpu.md) | `CUDA` extension (`FP32`/`FP64`), Plimpton $2D$-message MPI sweep, co-located & partial-overlap nested MPI |
| [Visualization & I/O](visualization.md) | `.vtr`/`.pvtr`/`.pvd` ParaView output, sharded `JLD2` checkpoints, `ReadVTK` + `CairoMakie` |
| [Numerical Verification](numerical_verification.md) | Isotropy, convergence, `0 B` allocation gate, reference fingerprints, reproduction table |
| [Physical Validations](physical_validations.md) | Canonical fluid, shock, reconnection, and 3D M–I validation benchmarks |
| [Computational Performance](performance.md) | Roof-line analysis, CPU 1T/4T, RTX 5070 GPU, MS-MPI scaling, vectorial/M–I & nested `2:1` benchmarks |
| [API Reference](api.md) | Complete `@autodocs` documentation for all 26 submodules |

## Verification & Benchmarks

`LingXiaoLBM.jl` passes 2,400+ unit, physics, parity, QA, and documentation checks across 1D/2D/3D regimes:

| Benchmark / Gate | Verification Criterion | Test File |
| :--- | :--- | :--- |
| **Lattice Isotropy & MRT** | Exact moments, Gram-Schmidt orthogonality, opposite maps | `test/test_lattices.jl` |
| **Poiseuille, Couette & Thermal** | 2nd-order spatial convergence, Brinkman heating profile | `test/test_poiseuille_couette.jl`, `test/test_thermal_couette.jl` |
| **Hartmann MHD Duct (1D/2D)** | Insulating & conducting walls up to $\text{Ha} = 20$ | `test/test_hartmann.jl` |
| **Alfvén Wave & Field Splitting** | Phase speed $v_A = B_0$, resistive damping, current density $\mathbf{J}$ | `test/test_alfven_wave.jl`, `test/test_field_splitting.jl` |
| **3D Taylor-Green Vortex** | Exponential decay $-2\nu k^2 t$, `SmagorinskyLES` | `test/test_taylor_green_3d.jl` |
| **1D Sod & Brio-Wu Shocks** | Exact Riemann $L_1$ match; all 5 MHD waves captured | `test/test_sod_shock_tube.jl`, `test/test_brio_wu.jl` |
| **2D/3D Orszag-Tang GLM** | $>5\times$ monopole reduction via GLM, energy conservation | `test/test_orszag_tang.jl` |
| **Cylinder Wake & Dipole Bow Shock** | Schäfer-Turek $C_D$ / $St$, Bouzidi curved walls, dipole bow shock | `test/test_cylinder_wake.jl`, `test/test_bouzidi_obstacles.jl`, `test/test_magnetized_obstacle.jl` |
| **Vectorial High-Mach & Boris MHD** | $\text{Ma} = 6.0$ shocks, $M_\infty = 6\text{–}8$ dipole bow shocks, Ohmic heating & shear/acoustic damping | `test/test_vectorial_high_mach.jl` |
| **Time-Varying Inflow & Inner Shell** | Driven `(x, t)` solar-wind/IMF turning, `:magnetosphere_inner` absorption & dipole hydrostatic balance | `test/test_stage1_magnetosphere_bcs.jl` |
| **Local Hall MHD (`hall_di`)** | Exact whistler & ion-cyclotron dispersion (`< 0.5%`), energy conservation & quadrupolar $B_z$ reconnection | `test/test_hall_mhd.jl` |
| **Ionosphere M–I Coupling** | 2nd-order spherical elliptic solver ($Y_1^1$, Hall rotation), 3D dipole tilt, corotation, auroral conductance & 3D3C CPCP | `test/test_ionosphere_mi.jl` |
| **Static `2:1` Nested Refinement** | Acoustic-scaling Berger–Oliger sub-cycling, Berger–Colella refluxing, co-located & partial-overlap nested MPI, 3D3C nested M–I | `test/test_nested_refinement.jl` |
| **Harris Sheet Reconnection** | $X$-point $J_z$ peak, flux growth $\Phi(t)$, `2D2C` & `2D3C` guide field | `test/test_harris_reconnection.jl` |
| **CUDA GPU Parity (`LingXiaoBaseCUDAExt`)** | `Float64` ($<10^{-12}$) & `Float32` ($<10^{-5}$), `allowscalar(false)` | `test/test_gpu_backend.jl` |
| **MPI Plimpton Sweep & Parallel I/O** | 1-, 2-, 4-rank parity $L_\infty \le 10^{-14}$ (`89.8%`–`93.6%` eff.), parallel `.pvtr` & sharded JLD2 restart | `test/test_mpi_distributed.jl` |
| **Steady-State Allocations & Locks** | `0 B` CPU heap allocations (`test_alloc_scaling.jl`) & SHA fingerprints | `test/test_alloc_scaling.jl`, `test/reference_fingerprints.jl` |
| **Docs & Provenance** | 100% exported docstrings (`237/237`), SHA-256 figure manifest | `test/test_docs.jl`, `docs/check_figures.jl` |
