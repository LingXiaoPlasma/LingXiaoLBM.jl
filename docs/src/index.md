```@raw html
---
layout: home

hero:
  name: "LBM.jl"
  text: "Pure-Julia 1D/2D/3D CFD & MHD"
  tagline: "Double-buffered Lattice-Boltzmann hydrodynamics and compressible magnetohydrodynamics across CPU, CUDA, and MPI"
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
    details: Double-distribution total-energy closure, cubic Mach-defect correction, Ducros/pressure shock sensor, static B₀ + B₁ splitting, and local Lattice-Dedner GLM.
  - title: CPU · CUDA · Plimpton MPI
    details: Allocation-free Polyester CPU loops, GPU kernels via KernelAbstractions & LBMCUDAExt, and 2D-message Plimpton halo sweeps via LBMMPIExt.
---
```

# LBM.jl Overview

`LBM.jl` is a pure-Julia Lattice-Boltzmann solver for **1D, 2D, and 3D hydrodynamics and
magnetohydrodynamics (MHD)** in both weakly compressible (isothermal) and compressible
shock-capturing regimes. Superseding `grasingerm/lbxflow`, it combines Struct-of-Arrays (SoA)
double-buffered memory layouts with `Polyester.@batch` CPU threading, `CUDA.jl` device
extensions, and distributed `MPI.jl` domain decomposition.

## Architecture

```mermaid
flowchart LR
    U["UniformGrid{D,FT} + LBMUnits"] --> S["Simulation"]
    V["VelocitySet{D,Q,FT} (D1Q3..D3Q27, D3Q7)"] --> S
    B["DomainBoundaries + AbstractObstacle SDFs"] --> S
    S --> H["Hydro Pass: BGK / TRT / MRT / HRR + φ_a"]
    S --> E["Compressible Pass: Total Energy h + Φ_cubic + Sensor"]
    S --> M["MHD Pass: Dellar Vector g_k + B₀ Splitting + GLM ψ"]
    H --> X["Backends: CPU (Polyester/KA) · CUDA · Plimpton MPI"]
    E --> X
    M --> X
    X --> IO["Diagnostics · VTKCallback (.vtr/.pvd) · JLD2"]
```

## Quickstart: Isothermal Hydrodynamics

```julia
using KernelAbstractions: CPU
using LBM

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
using LBM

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

## Documentation Guide

- **New users:** Start with [Getting Started](getting_started.md) and review the exact capability table in [Support Matrix](support_matrix.md).
- **Theory & numerics:** See [Mathematical Formulation](mathematical_formulation.md), [Compressible & Shocks](compressible_and_shocks.md), and [Boundaries & Obstacles](boundaries_and_obstacles.md).
- **Scaling & GPU:** See [Distributed MPI & GPU](distributed_and_gpu.md), [Computational Performance](performance.md), and [Visualization & I/O](visualization.md).
- **Verification & API:** Browse [Numerical Verification](numerical_verification.md), [Physical Validations](physical_validations.md), and the [API Reference](api.md).
