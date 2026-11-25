# API Reference

Every exported symbol across `LingXiaoLBM.jl` carries a docstring. `docs/check_api_coverage.jl` verifies complete docstring coverage, and `docs/check_pages.jl` ensures every submodule included by `src/LingXiaoLBM.jl` appears below.

## Core, Lattices, Grids & Buffers

```@autodocs
Modules = [LingXiaoLBM.Lattices, LingXiaoLBM.Grids, LingXiaoLBM.Units, LingXiaoLBM.Distributions, LingXiaoLBM.Workspace, LingXiaoLBM.BackendServices, LingXiaoLBM.TimerUtils]
Private = false
```

## Collision Operators, Forcing & Turbulence Closures

```@autodocs
Modules = [LingXiaoLBM.Equilibrium, LingXiaoLBM.Collisions, LingXiaoLBM.Moments, LingXiaoLBM.Forcing, LingXiaoLBM.TurbulenceLES]
Private = false
```

## Compressible Physics, Shocks, Refinement & Magnetohydrodynamics

```@autodocs
Modules = [LingXiaoLBM.CompressibleConfig, LingXiaoLBM.CubicDefect, LingXiaoLBM.ShockSensor, LingXiaoLBM.NestedRefinement, LingXiaoLBM.FieldSplitting, LingXiaoLBM.LatticeGLM]
Private = false
```

## Boundary Conditions & Immersed Obstacles

```@autodocs
Modules = [LingXiaoLBM.Boundaries, LingXiaoLBM.Obstacles, LingXiaoLBM.Bouzidi, LingXiaoLBM.Ionosphere]
Private = false
```

## Distributed Execution, Simulation, Diagnostics & I/O

```@autodocs
Modules = [LingXiaoLBM.DistributedDomain, LingXiaoLBM.SimulationModule, LingXiaoLBM.Diagnostics, LingXiaoLBM.SimulationIO, LingXiaoLBM.Callbacks]
Private = false
```

## Profiling Utilities (Re-exported from `TimerOutputs`)

```@docs
reset_timer!
print_timer
```
