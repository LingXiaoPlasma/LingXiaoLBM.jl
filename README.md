<img align="right" src="docs/src/assets/logo.svg" alt="LingXiaoPlasma logo" width="110">

# LingXiaoLBM.jl

*Pure-Julia 1D, 2D, and 3D Lattice-Boltzmann solver for compressible hydrodynamics and magnetohydrodynamics (MHD) across CPU, CUDA, and MPI.*

[![CI](https://github.com/LingXiaoPlasma/LingXiaoLBM.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/LingXiaoPlasma/LingXiaoLBM.jl/actions/workflows/CI.yml)
[![MPI](https://github.com/LingXiaoPlasma/LingXiaoLBM.jl/actions/workflows/mpi.yml/badge.svg)](https://github.com/LingXiaoPlasma/LingXiaoLBM.jl/actions/workflows/mpi.yml)
[![Documentation](https://img.shields.io/badge/docs-vitepress-blue.svg)](https://lingxiaoplasma.github.io/LingXiaoLBM.jl/dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

---

## Overview

`LingXiaoLBM.jl` (**灵鸮 / 凌霄**, *Língxiāo*) is a pure-Julia Struct-of-Arrays (SoA) double-buffered Lattice-Boltzmann solver supporting `1D1C` through `3D3C` hydrodynamics and resistive MHD. Inspired by [`lbxflow`](https://github.com/grasingerm/lbxflow), it unifies isothermal and shock-capturing compressible regimes under a single compile-time parameterized API running portably on multi-threaded CPUs (`Polyester`), NVIDIA GPUs (`CUDA.jl`), and distributed clusters (`MPI.jl` via the $2D$-message Plimpton sweep).

---

## Key Features

- **Unified `1D1C`–`3D3C` Lattice Hierarchy:** Compile-time `VelocitySet{D, Q, FT}` instances (`D1Q3`, `D1Q5`, `D2Q9`, `D3Q19`, `D3Q27` and magnetic sets `D1Q3_mag`, `D2Q5`, `D2Q9_mag`, `D3Q7`, `D3Q15`) paired with transverse auxiliary distributions $\phi_{a,k}$ when vector components $C > D$.
- **Four Collision Operators, Forcing & LES:** `BGKCollision`, `TRTCollision` (`magic = 3/16`), weighted Gram-Schmidt `MRTCollision`, and Hybrid Recursive Regularization `HRRCollision`, alongside `GuoForcing`/`EDMForcing` and local `SmagorinskyLES`.
- **Compressible Shock-Capturing Physics & Boris MHD:** Default double-distribution total-energy $h_i$ (`compressible_scheme = :hermite`) with tunable $\gamma$, Prandtl number, third-order Hermite cubic Mach-defect correction $\Psi_i$, integer Galilean stencil shifts $\mathbf{U}_0$, and normalized Ducros/pressure shock sensors; plus optional Jin–Xin / Bouchut vectorial relaxation (`compressible_scheme = :vectorial`, `tau_v`) with semi-relativistic Boris Alfvén speed limiting (`boris_cA`) for high-Mach ($M_\infty \sim 6\text{–}8$) shocks and super-lattice dipole bow shocks.
- **Dellar Vector MHD, Field Splitting, Hall MHD & M–I Coupling:** Component-wise magnetic populations $g_{k,\alpha}$ with static analytical splitting $\mathbf{B} = \mathbf{B}_0 + \mathbf{B}_1$ (`UniformBackgroundField`, `LineDipole2D`, `DipoleField`), hyperbolic-parabolic Lattice-Dedner GLM $\psi$ divergence cleaning, local Hall drift (`hall_di`), and 2D spherical thin-shell `IonosphereModel` coupling with arbitrary 3D dipole tilt, planetary corotation (`omega_corot`), and dynamic auroral conductance (`aurora_P`, `aurora_H`, `aurora_J0`).
- **Static `2:1` Nested Refinement & Production Parallel I/O:** Telescopic `NestedRefinementConfig` levels with Berger–Oliger sub-cycling, conservative Berger–Colella flux refluxing (`reflux = true`), co-located and partial-overlap sub-communicator MPI, parallel `.pvtr` / `.vtr` + rank-0 `.pvd` VTK output, and sharded multi-rank JLD2 checkpoint/restart.
- **Curved Immersed Obstacles & Domain Boundaries:** SDF primitives (`CylinderObstacle`, `SphereObstacle`, `BoxObstacle`, `EllipsoidObstacle`, `MaskObstacle`, `CustomSDFObstacle`, `UnionObstacle`) with moving/rotating, thermal, insulating/conducting, and `:magnetosphere_inner` reservoir walls, linear/quadratic Bouzidi curved interpolation, and Wen et al. + Maxwell force evaluation.
- **Zero-Allocation CPU Kernels & Hardware Extensions:** Steady-state `step!(sim)` runs with `0 B` CPU heap allocations under `Polyester`; weakdeps `LingXiaoBaseCUDAExt` (`CUDABackend()`, `Float32`/`Float64`, `CUDA.allowscalar(false)`) and `LingXiaoLBMMPIExt` ($2D$-message Plimpton sequential ghost-inclusive halo sweep + `SimulatedMPIComm`) scale across GPUs and MPI ranks.

---

## Installation

Install `LingXiaoLBM.jl` from the Julia package manager:

```julia
using Pkg
Pkg.add(url = "https://github.com/LingXiaoPlasma/LingXiaoLBM.jl")
```

To enable GPU acceleration or distributed MPI, install `CUDA` and/or `MPI` in your project environment and load them alongside `LingXiaoLBM`:

```julia
using CUDA, MPI, LingXiaoLBM
```

> **Note on General Registry Registration:** Because `LBM` is a 3-character package name (`< 5` characters), submitting `LingXiaoLBM.jl` to Julia's General Registry triggers the standard 3-day manual naming review window.

---

## Quickstart

### 1D3C Circularly Polarized Alfvén Wave (Field Splitting)

```julia
using KernelAbstractions: CPU
using LingXiaoLBM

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
using LingXiaoLBM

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

See `examples/` for 12 complete standalone scripts covering Poiseuille/Hartmann flow, Alfvén waves, Sod & Brio-Wu shock tubes, Orszag-Tang GLM, Bouzidi cylinder wakes, Harris & Hall-GEM reconnection, magnetized & high-Mach vectorial dipole bow shocks, 3D3C M–I coupling, 3-level nested magnetospheres, and multi-rank Plimpton MPI. Every script supports `LBM_EXAMPLE_STEPS=2` smoke execution via `docs/run_examples.jl`.

---

## Scope & Limitations

- **Mach-number envelope:** The default `compressible_scheme = :hermite` on 1-hop 3-speed lattices targets subsonic to moderately supersonic compressible flows ($\text{Ma} \lesssim 1.8\text{–}2.2$ around stationary obstacles with `U0 = 0`; $\text{Ma} \approx 2.0\text{–}3.0$ in non-stagnating streams with integer Galilean shift `U0`). Opting into `compressible_scheme = :vectorial` (Jin–Xin / Bouchut linear vectorial equilibrium) removes the 3-speed polynomial cold-upstream negativity ceiling and extends stationary-obstacle compressible MHD bow shocks up to $M_\infty \sim 6\text{–}8$ (`test/test_vectorial_high_mach.jl`), while remaining governed by the Jin–Xin subcharacteristic bound $\lVert\mathbf{u} - \mathbf{U}_0\rVert + c_{f,\text{Boris}} \le c_s$ ($c_s = \sqrt{4/5} \approx 0.894$ in 1D, $\sqrt{9/20} \approx 0.671$ in 2D, and $\sqrt{3/10} \approx 0.548$ in 3D).
- **Uniform per-level Cartesian grids:** Individual `UniformGrid` levels use uniform isotropic cell spacing `dx` (with static 2:1 cell-aligned `NestedRefinementConfig` patches for multi-level focus), without stretched coordinates or dynamic octree regridding.
- **Local Dedner GLM divergence cleaning:** In 2D and 3D MHD, $\nabla \cdot \mathbf{B}$ errors are damped and transported locally via `LatticeGLM` rather than staggered constrained transport.
- **Space-plasma & magnetosphere applicability:** Well suited for local MHD turbulence, Alfvén waves, resistive and Hall reconnection (`hall_di`), and compact-box dipole bow-shock prototypes (`DipoleField` / `LineDipole2D`, both moderate-Mach `:hermite` and $M_\infty = 6\text{–}8$ `:vectorial` + `boris_cA`) with time-varying inflow BCs and 3D3C `IonosphereElectrodynamics.jl` M–I coupling, while full global ($200\,R_P$) planetary magnetospheres remain out of scope (due to lack of dynamic multi-block AMR and kinetic/electron-pressure closures; see `LingXiaoCoupling.jl`).

---

## Documentation

Full mathematical formulations, architecture diagrams, capability support matrices, physical validation benchmarks, performance audits, and complete API documentation are available in the [LingXiaoLBM.jl Documentation](https://lingxiaoplasma.github.io/LingXiaoLBM.jl/dev/) (built with `DocumenterVitepress.jl`).

---

## Related Packages

- [`lbxflow`](https://github.com/grasingerm/lbxflow) — An earlier Julia Lattice-Boltzmann method package that inspired `LingXiaoLBM.jl`.
- [`LingXiaoBoltz.jl`](https://github.com/LingXiaoPlasma/LingXiaoBoltz.jl) — Companion Julia plasma simulation package sharing the package layout, GPU/MPI test patterns, and documentation infrastructure.

---

## License

`LingXiaoLBM.jl` is licensed under the [MIT License](LICENSE).
