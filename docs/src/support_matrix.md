<!-- LATTICE_CONTRACT: D1Q3, D1Q3_mag, D1Q5, D2Q5, D2Q9, D2Q9_mag, D3Q15, D3Q19, D3Q27, D3Q7 -->

# Support Matrix

This page is the single source of truth for implemented and verified capabilities in `LBM.jl` `v0.1`. `docs/check_claims.jl` verifies automatically that every table row carries a concrete `Verified` reference and that the machine-readable `LATTICE_CONTRACT` matches `src/core/Lattices.jl`.

## 1. Compile-Time Velocity Sets (`VelocitySet{D, Q, FT}`)

| Constructor | Role | Spatial Dim ($D$) | $c_s^2$ | Halo | Verified |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `D1Q3` | Hydro & compressible 1D | $1$ | $1/3$ | $1$ | `test/test_lattices.jl`, `test/test_sod_shock_tube.jl` |
| `D1Q5` | High-order 1D hydro | $1$ | $1$ (weighted 5-speed) | $2$ | `test/test_lattices.jl` |
| `D1Q3_mag` | Magnetic vector $g_k$ (1D) | $1$ | $1/3$ | $1$ | `test/test_lattices.jl`, `test/test_alfven_wave.jl` |
| `D2Q9` | Hydro & compressible 2D | $2$ | $1/3$ | $1$ | `test/test_lattices.jl`, `test/test_poiseuille_couette.jl` |
| `D2Q5` | Magnetic vector $g_k$ & GLM $\psi$ (2D) | $2$ | $1/3$ | $1$ | `test/test_lattices.jl`, `test/test_orszag_tang.jl` |
| `D2Q9_mag` | Isotropic 9-speed magnetic set (2D) | $2$ | $1/3$ | $1$ | `test/test_lattices.jl`, `test/test_orszag_tang.jl` |
| `D3Q19` | Isothermal 3D hydro | $3$ | $1/3$ | $1$ | `test/test_lattices.jl`, `test/test_taylor_green_3d.jl` |
| `D3Q27` | Compressible / HRR 3D hydro | $3$ | $1/3$ | $1$ | `test/test_lattices.jl`, `test/test_taylor_green_3d.jl` |
| `D3Q7` | Magnetic vector $g_k$ & GLM $\psi$ (3D) | $3$ | $1/4$ | $1$ | `test/test_lattices.jl`, `test/test_alfven_wave.jl` |
| `D3Q15` | Alternate 3D magnetic / hydro set | $3$ | $1/3$ | $1$ | `test/test_lattices.jl` |

## 2. Dimension–Component (`D × C`) & Physics Regimes

| Configuration | Transverse Populations | Hydrodynamic Physics | MHD & GLM Support | Verified |
| :--- | :---: | :--- | :--- | :--- |
| `1D1C` (`dim=1, n_comp=1`) | $0$ | Isothermal & compressible (Sod) | Hydro-only | `test/test_sod_shock_tube.jl` |
| `1D2C` (`dim=1, n_comp=2`) | $1$ ($\phi_{1,k}$) | Isothermal & compressible | Yes (Hartmann, Brio-Wu) | `test/test_hartmann.jl`, `test/test_brio_wu.jl` |
| `1D3C` (`dim=1, n_comp=3`) | $2$ ($\phi_{1,k}, \phi_{2,k}$) | Isothermal & compressible | Yes (Alfvén, Brio-Wu + $B_z$) | `test/test_alfven_wave.jl`, `test/test_brio_wu.jl` |
| `2D2C` (`dim=2, n_comp=2`) | $0$ | Isothermal & compressible | Yes (Hartmann, Orszag-Tang, Harris) | `test/test_orszag_tang.jl`, `test/test_harris_reconnection.jl` |
| `2D3C` (`dim=2, n_comp=3`) | $1$ ($\phi_{1,k}$) | Isothermal & compressible | Yes (Guide-field Harris sheet) | `test/test_harris_reconnection.jl` |
| `3D3C` (`dim=3, n_comp=3`) | $0$ | Isothermal & compressible | Yes (TGV, 3D Orszag-Tang + GLM) | `test/test_taylor_green_3d.jl`, `test/test_orszag_tang.jl` |

## 3. Collision Operators, Forcing & Subgrid Closures

| Component | Type Name | Key Options | Verified |
| :--- | :--- | :--- | :--- |
| BGK | `BGKCollision` | Single relaxation time $\tau > 0.5$ | `test/test_cpu_kernels.jl`, `test/test_alfven_wave.jl` |
| TRT | `TRTCollision` | Symmetric/antisymmetric split, `magic = 3/16` | `test/test_poiseuille_couette.jl`, `test/test_hartmann.jl` |
| MRT | `MRTCollision` | Weighted Gram-Schmidt moments, `tau_bulk`, `s_ghost` | `test/test_cpu_kernels.jl`, `test/test_taylor_green_3d.jl` |
| HRR | `HRRCollision` | Finite-diff strain blending `sigma ∈ [0, 1]`, 3rd-order Hermite | `test/test_sod_shock_tube.jl`, `test/test_taylor_green_3d.jl` |
| Body forcing | `ConstantBodyForce`, `GuoForcing`, `EDMForcing` | Zero-cost `NoForcing` elision | `test/test_poiseuille_couette.jl`, `test/test_cpu_kernels.jl` |
| Subgrid LES | `SmagorinskyLES`, `NoTurbulenceModel` | Local $|\Pi_{\text{neq}}|$ closure | `test/test_taylor_green_3d.jl` |

## 4. Boundary Conditions, Immersed Obstacles & Backends

| Feature Group | Supported Types / Modes | Verified |
| :--- | :--- | :--- |
| Domain BCs | `PeriodicBoundary`, `BounceBackBoundary`, `ThermalWallBoundary`, `FreeSlipBoundary`, `RegularizedInflowBoundary`, `RegularizedOutflowBoundary`, `SupersonicInflowBoundary`, `ExtrapolationOutflowBoundary`, `InsulatingWallBoundary`, `PrescribedBWallBoundary`, `ConductingWallBoundary`, `InternalRankBoundary` | `test/test_poiseuille_couette.jl`, `test/test_thermal_couette.jl`, `test/test_cylinder_wake.jl`, `test/test_galilean_supersonic.jl`, `test/test_hartmann.jl`, `test/test_mpi_distributed.jl` |
| Obstacles | `CylinderObstacle`, `SphereObstacle`, `BoxObstacle`, `EllipsoidObstacle`, `MaskObstacle`, `CustomSDFObstacle`, `UnionObstacle` (`CompositeObstacle`) | `test/test_bouzidi_obstacles.jl`, `test/test_cylinder_wake.jl`, `test/test_magnetized_obstacle.jl` |
| Curved-wall & forces | Halfway bounce-back, linear/quadratic Bouzidi, Wen et al. (2014) momentum exchange + Maxwell stress | `test/test_bouzidi_obstacles.jl`, `test/test_cylinder_wake.jl` |
| Magnetic splitting | `NoBackgroundField`, `UniformBackgroundField`, `LineDipole2D`, `DipoleField` | `test/test_field_splitting.jl`, `test/test_magnetized_obstacle.jl` |
| Backends & Precision | `CPU()` (`Polyester` + KA, `0 B` CPU steady allocations), `CUDABackend()` (`Float64` & `Float32`), `SimulatedMPIComm`, `LBMMPIExt` (`MPI.Comm`, MS-MPI/OpenMPI) | `test/test_alloc_scaling.jl`, `test/test_gpu_backend.jl`, `test/test_mpi_distributed.jl` |
| I/O & Checkpoints | `.vtr` rectilinear grids & `.pvd` series (`WriteVTK`), `JLD2` binary restart checkpoints | `test/test_io_callbacks.jl` |

## 5. Non-Goals & Claim Discipline Dictionary

The following claims are audited against documentation pages by `docs/check_claims.jl`:

| Disallowed Claim | Accurate Contract in `LBM.jl` `v0.1` |
| :--- | :--- |
| "arbitrary lattice" / "arbitrary-lattice" | Compile-time `VelocitySet{D,Q,FT}` instances listed in §1 (`D1Q3`..`D3Q27`, magnetic `D1Q3_mag`/`D2Q5`/`D2Q9_mag`/`D3Q7`). |
| "unconditionally stable" | Explicit discrete-velocity LBM subject to acoustic/fast-magnetosonic CFL bounds, relaxation positivity ($\tau > 0.5$), and compressible positivity floor guards (`rho_floor`, `p_floor`). |
| "exact div B = 0 everywhere" | Exact $\partial_x B_x = 0$ in periodic 1D; in 2D/3D, divergence errors are damped and transported via local Lattice-Dedner GLM $\psi$ rather than constrained transport. |
| "adaptive mesh refinement" | All `UniformGrid{D,FT}` meshes use uniform isotropic cell spacing `dx` in `v0.1`. |
