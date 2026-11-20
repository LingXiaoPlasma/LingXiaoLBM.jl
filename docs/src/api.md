# API Reference

Every exported symbol across `LBM.jl` carries a docstring. `docs/check_api_coverage.jl` verifies complete docstring coverage, and `docs/check_pages.jl` ensures every submodule included by `src/LBM.jl` appears below.

## Core, Lattices, Grids & Buffers

```@autodocs
Modules = [LBM.Lattices, LBM.Grids, LBM.Units, LBM.Distributions, LBM.Workspace, LBM.BackendServices, LBM.TimerUtils]
Private = false
```

## Collision Operators, Forcing & Turbulence Closures

```@autodocs
Modules = [LBM.Equilibrium, LBM.Collisions, LBM.Moments, LBM.Forcing, LBM.TurbulenceLES]
Private = false
```

## Compressible Physics, Shocks, Refinement & Magnetohydrodynamics

```@autodocs
Modules = [LBM.CompressibleConfig, LBM.CubicDefect, LBM.ShockSensor, LBM.NestedRefinement, LBM.FieldSplitting, LBM.LatticeGLM]
Private = false
```

## Boundary Conditions & Immersed Obstacles

```@autodocs
Modules = [LBM.Boundaries, LBM.Obstacles, LBM.Bouzidi, LBM.Ionosphere]
Private = false
```

## Distributed Execution, Simulation, Diagnostics & I/O

```@autodocs
Modules = [LBM.DistributedDomain, LBM.SimulationModule, LBM.Diagnostics, LBM.SimulationIO, LBM.Callbacks]
Private = false
```

## Profiling Utilities (Re-exported from `TimerOutputs`)

```@docs
reset_timer!
print_timer
```
