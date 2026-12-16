# Getting Started

## Installation

Install `LingXiaoLBM.jl` from the repository or local development path:

```julia
using Pkg
Pkg.develop(url = "https://github.com/LingXiaoPlasma/LingXiaoLBM.jl")
```

To enable NVIDIA GPU execution or multi-rank distributed MPI, also add `CUDA` and/or `MPI` to your active environment so Julia automatically loads `LingXiaoBaseCUDAExt` and `LingXiaoLBMMPIExt`:

```julia
using CUDA, MPI, LingXiaoLBM
```

## Dimensionless Unit Conversion (`LBMUnits`)

Lattice-Boltzmann kernels advance on uniform cell spacing $\Delta x_{\text{lat}} = 1$ and time step $\Delta t_{\text{lat}} = 1$ with isothermal lattice sound speed $c_s^2 = 1/3$. [`LBMUnits`](@ref) translates between physical (or normalized dimensionless) units and lattice quantities:

```julia
using LingXiaoLBM

units_hydro = lbm_units_hydro(;
    L_phys = 1.0,
    U_phys = 1.0,
    nu_phys = 1.0e-3,
    N_L = 100,
    u_lat = 0.05,
)

units_mhd = lbm_units_mhd(;
    L_phys = 1.0,
    U_phys = 1.0,
    nu_phys = 5.0e-4,
    eta_phys = 5.0e-4,
    B_phys = 1.0,
    N_L = 64,
    u_lat = 0.04,
)

@assert isapprox(to_physical_velocity(units_hydro.u_lat, units_hydro), 1.0)
```

- **Relaxation time mapping:** Kinematic viscosity relates to $\tau_f$ through $\nu_{\text{lat}} = c_s^2 (\tau_f - 1/2)$, exposed via [`relaxation_time_from_viscosity`](@ref) and [`viscosity_from_relaxation_time`](@ref).
- **Physical-to-lattice scaling:** Convert fields or diagnostics anytime with [`to_lattice_length`](@ref), [`to_physical_length`](@ref), [`to_lattice_time`](@ref), [`to_physical_time`](@ref), [`to_lattice_velocity`](@ref), [`to_physical_velocity`](@ref), [`to_lattice_pressure`](@ref), [`to_physical_pressure`](@ref), [`to_lattice_B`](@ref), and [`to_physical_B`](@ref).

## First Simulation Workflow

Every workflow follows three steps:

1. **Configure geometry, BCs, and physics** with [`DomainBoundaries`](@ref), [`AbstractObstacle`](@ref) subtypes, [`AbstractCollisionModel`](@ref), and [`Simulation`](@ref).
2. **Initialize consistent moments and equilibrium populations** with [`init_fields!`](@ref).
3. **Advance in time with callbacks** using [`run_simulation!`](@ref) (or single-step [`step!`](@ref)) and inspect [`compute_total_mass`](@ref).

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

run_simulation!(sim; nsteps = 160, callbacks = (SummaryCallback(80),))
```

## Runnable Examples & Smoke Mode

Complete standalone scripts live under `examples/` and can be executed either at full resolution or in fast smoke mode (`LBM_EXAMPLE_STEPS=2`):

| Script | Physics Regimes Demonstrated |
| :--- | :--- |
| `examples/poiseuille_hartmann_channel.jl` | 2D Poiseuille & 2D2C Hartmann flow (`TRTCollision`, `UniformBackgroundField`, insulating walls) |
| `examples/alfven_wave_1d3c.jl` | 1D3C circularly polarized Alfvén wave (`D1Q3` + `D1Q3_mag`, current density diagnostics) |
| `examples/sod_and_briowu_shocks.jl` | 1D1C Sod hydro & 1D2C Brio-Wu MHD shock tubes (`HRRCollision`, `cubic_defect`, `shock_sensor`) |
| `examples/orszag_tang_2d_glm.jl` | 2D2C compressible Orszag-Tang MHD vortex with local Lattice-Dedner GLM |
| `examples/cylinder_wake_bouzidi.jl` | 2D channel cylinder flow with curved Bouzidi walls, sponge outflow, and force callbacks |
| `examples/harris_reconnection_2d.jl` | 2D2C resistive Harris current sheet tearing & reconnection flux diagnostics |
| `examples/magnetized_obstacle_bow_shock.jl` | Supersonic $M_\infty = 1.55$ MHD flow past a magnetized dipole cylinder (`LineDipole2D`) |
| `examples/scaled_magnetosphere_lbm.jl` | Scaled 2D global magnetosphere ($M_A = 3.5, \beta = 1.0$) with `:vectorial` MHD, `boris_cA`, shielded `LineDipole2D`, and `:magnetosphere_inner` obstacle |
| `examples/mpi_plimpton_demo.jl` | 4-rank Plimpton halo sweep parity check using `SimulatedMPIComm` |

To smoke-test every example sequentially in CI or locally:

```sh
julia --project=. docs/run_examples.jl
```

Inspecting available lattice parameters at the REPL:

```julia
using LingXiaoLBM

lat = D3Q19()
println("dim=$(spatial_dim(lat)), Q=$(n_velocities(lat)), halo=$(halo_width(lat))")
```
