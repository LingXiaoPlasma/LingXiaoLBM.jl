<!-- LATTICE_CONTRACT: D1Q3, D1Q3_mag, D1Q5, D2Q5, D2Q9, D2Q9_mag, D3Q15, D3Q19, D3Q27, D3Q7 -->

# Support Matrix

This page is the single source of truth for implemented and verified capabilities in `LingXiaoLBM.jl` `v0.1`. `docs/check_claims.jl` verifies automatically that every table row carries a concrete `Verified` reference and that the machine-readable `LATTICE_CONTRACT` matches `src/core/Lattices.jl`.

## 1. Compile-Time Velocity Sets (`VelocitySet{D, Q, FT}`)

| Constructor | Role | Spatial Dim ($D$) | $c_s^2$ | Halo | Verified |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `D1Q3` | Hydro & compressible 1D | $1$ | $1/3$ | $1$ | `test/test_lattices.jl`, `test/test_sod_shock_tube.jl` |
| `D1Q5` | High-order 1D hydro | $1$ | $1$ (weighted 5-speed) | $2$ | `test/test_lattices.jl` |
| `D1Q3_mag` | Magnetic vector $g_k$ & `:vectorial` 1D (`cs2 = 4//5` default) | $1$ | Tunable (`1/3` mag, `4/5` `:vectorial`) | $1$ | `test/test_lattices.jl`, `test/test_alfven_wave.jl`, `test/test_vectorial_high_mach.jl` |
| `D2Q9` | Hydro & compressible 2D | $2$ | $1/3$ | $1$ | `test/test_lattices.jl`, `test/test_poiseuille_couette.jl` |
| `D2Q5` | Magnetic vector $g_k$, GLM $\psi$ & `:vectorial` 2D (`cs2 = 9//20` default) | $2$ | Tunable (`1/3` mag, `9/20` `:vectorial`) | $1$ | `test/test_lattices.jl`, `test/test_orszag_tang.jl`, `test/test_vectorial_high_mach.jl` |
| `D2Q9_mag` | Isotropic 9-speed magnetic set (2D) | $2$ | $1/3$ | $1$ | `test/test_lattices.jl`, `test/test_orszag_tang.jl` |
| `D3Q19` | Isothermal 3D hydro | $3$ | $1/3$ | $1$ | `test/test_lattices.jl`, `test/test_taylor_green_3d.jl` |
| `D3Q27` | Compressible / HRR 3D hydro | $3$ | $1/3$ | $1$ | `test/test_lattices.jl`, `test/test_taylor_green_3d.jl` |
| `D3Q7` | Magnetic vector $g_k$, GLM $\psi$ & `:vectorial` 3D (`cs2 = 3//10` default) | $3$ | Tunable (`1/4` mag, `3/10` `:vectorial`) | $1$ | `test/test_lattices.jl`, `test/test_alfven_wave.jl`, `test/test_vectorial_high_mach.jl` |
| `D3Q15` | Alternate 3D magnetic / hydro set | $3$ | $1/3$ | $1$ | `test/test_lattices.jl` |

## 2. Dimension–Component (`D × C`) & Physics Regimes

| Configuration | Transverse Populations | Hydrodynamic Physics | MHD & GLM Support | Verified |
| :--- | :---: | :--- | :--- | :--- |
| `1D1C` (`dim=1, n_comp=1`) | $0$ | Isothermal & compressible (Sod, `:vectorial`) | Hydro-only | `test/test_sod_shock_tube.jl`, `test/test_vectorial_high_mach.jl` |
| `1D2C` (`dim=1, n_comp=2`) | $1$ ($\phi_{1,k}$, omitted in `:vectorial`) | Isothermal & compressible | Yes (Hartmann, Brio-Wu, Ohmic heating) | `test/test_hartmann.jl`, `test/test_brio_wu.jl`, `test/test_vectorial_high_mach.jl` |
| `1D3C` (`dim=1, n_comp=3`) | $2$ ($\phi_{1,k}, \phi_{2,k}$, omitted in `:vectorial`) | Isothermal & compressible | Yes (Alfvén, Brio-Wu + $B_z$, Boris) | `test/test_alfven_wave.jl`, `test/test_brio_wu.jl`, `test/test_vectorial_high_mach.jl` |
| `2D2C` (`dim=2, n_comp=2`) | $0$ | Isothermal & compressible | Yes (Hartmann, Orszag-Tang, Harris, Bow2D) | `test/test_orszag_tang.jl`, `test/test_harris_reconnection.jl`, `test/test_vectorial_high_mach.jl` |
| `2D3C` (`dim=2, n_comp=3`) | $1$ ($\phi_{1,k}$, omitted in `:vectorial`) | Isothermal & compressible | Yes (Guide-field Harris, Oblique MHD wave) | `test/test_harris_reconnection.jl`, `test/test_vectorial_high_mach.jl` |
| `3D3C` (`dim=3, n_comp=3`) | $0$ | Isothermal & compressible | Yes (TGV, 3D Orszag-Tang + GLM, Bow3D) | `test/test_taylor_green_3d.jl`, `test/test_orszag_tang.jl`, `test/test_vectorial_high_mach.jl` |

## 3. Collision Operators, Forcing & Subgrid Closures

| Component | Type Name | Key Options | Verified |
| :--- | :--- | :--- | :--- |
| BGK | `BGKCollision` | Single relaxation time $\tau > 0.5$ | `test/test_cpu_kernels.jl`, `test/test_alfven_wave.jl` |
| TRT | `TRTCollision` | Symmetric/antisymmetric split, `magic = 3/16` | `test/test_poiseuille_couette.jl`, `test/test_hartmann.jl` |
| MRT | `MRTCollision` | Weighted Gram-Schmidt moments, `tau_bulk`, `s_ghost` | `test/test_cpu_kernels.jl`, `test/test_taylor_green_3d.jl` |
| HRR | `HRRCollision` | Finite-diff strain blending `sigma ∈ [0, 1]`, 3rd-order Hermite | `test/test_sod_shock_tube.jl`, `test/test_taylor_green_3d.jl` |
| Vectorial Jin–Xin & Boris MHD | `compressible_scheme = :vectorial`, `boris_cA` | Conservative $(\rho,\rho\mathbf{u},E_{\text{tot}})$ linear relaxation (`tau_v`), `apply_vectorial_hydro_bcs!`, `apply_obstacle_vectorial_bcs!`, Boris projection | `test/test_vectorial_high_mach.jl` |
| Local Hall MHD drift | `hall_di` (`n_comp = 3`, `mhd = true`) | Generalized Ohm's law $\mathbf{u}_e = \mathbf{u} - (d_i/\rho)\mathbf{J}$ + conservative Hall Poynting flux $\mathbf{S}_{\text{Hall}}$ across isothermal, `:hermite`, and `:vectorial` | `test/test_hall_mhd.jl` |
| Body forcing | `ConstantBodyForce`, `GuoForcing`, `EDMForcing` | Zero-cost `NoForcing` elision | `test/test_poiseuille_couette.jl`, `test/test_cpu_kernels.jl` |
| Subgrid LES | `SmagorinskyLES`, `NoTurbulenceModel` | Local $|\Pi_{\text{neq}}|$ closure | `test/test_taylor_green_3d.jl` |

## 4. Boundary Conditions, Immersed Obstacles & Backends

| Feature Group | Supported Types / Modes | Verified |
| :--- | :--- | :--- |
| Domain BCs | `PeriodicBoundary`, `BounceBackBoundary`, `ThermalWallBoundary`, `FreeSlipBoundary`, `RegularizedInflowBoundary`, `RegularizedOutflowBoundary`, `SupersonicInflowBoundary` (static & compressible time-varying `(x, t)`), `ExtrapolationOutflowBoundary`, `InsulatingWallBoundary`, `PrescribedBWallBoundary`, `ConductingWallBoundary`, `InternalRankBoundary` | `test/test_poiseuille_couette.jl`, `test/test_thermal_couette.jl`, `test/test_cylinder_wake.jl`, `test/test_galilean_supersonic.jl`, `test/test_hartmann.jl`, `test/test_mpi_distributed.jl`, `test/test_stage1_magnetosphere_bcs.jl` |
| Obstacles | `CylinderObstacle`, `SphereObstacle` (`hydro_bc = :no_slip`, or `:magnetosphere_inner` on `:vectorial`), `BoxObstacle`, `EllipsoidObstacle`, `MaskObstacle`, `CustomSDFObstacle`, `UnionObstacle` (`CompositeObstacle`) | `test/test_bouzidi_obstacles.jl`, `test/test_cylinder_wake.jl`, `test/test_magnetized_obstacle.jl`, `test/test_stage1_magnetosphere_bcs.jl` |
| Curved-wall & forces | Halfway bounce-back, linear/quadratic Bouzidi, Wen et al. (2014) momentum exchange + Maxwell stress | `test/test_bouzidi_obstacles.jl`, `test/test_cylinder_wake.jl` |
| Ionosphere M–I coupling | [`IonosphereConfig`](@ref), [`IonosphereSolver`](@ref), [`IonosphereCoupler`](@ref), [`UniformConductance`](@ref), [`SolarEUVConductance`](@ref), [`MoenBrekkeEUVConductance`](@ref), [`AuroralConductance`](@ref), [`CustomConductance`](@ref), [`solve_ionosphere!`](@ref), [`update_ionosphere!`](@ref), [`reset_ionosphere!`](@ref), [`ionosphere_field_view`](@ref), [`eval_ionosphere_E`](@ref), [`eval_ionosphere_u_exb`](@ref), `cross_polar_cap_potential` ($J_\parallel \to \Sigma_P, \Sigma_H \to \Phi \to \mathbf{E}\times\mathbf{B}_0/|\mathbf{B}_0|^2 + \boldsymbol{\Omega}_{\text{corot}}\times\Delta\mathbf{r}$ onto 3D3C `:magnetosphere_inner` with arbitrary 3D dipole tilt via `IonosphereElectrodynamics.jl`) | `test/test_ionosphere_mi.jl` |
| Static `2:1` nested refinement | `NestedBox`, `NestedRefinementConfig` (telescopic & multi-patch sibling tuples; `reflux = true` Berger–Colella flux refluxing on `:vectorial`; `repartition = true` all-ranks MPI fine load balancing for single-box levels via host-staged transfers), `NestedLevel`, `NestedPatchGroup`, `num_levels`, `num_patches`, `level_sim`, `finest_level` (CPU/KA/CUDA + co-located, partial-overlap, and repartitioned multi-rank MPI `2:1` Berger–Oliger sub-cycling across 1D/2D/3D) | `test/test_nested_refinement.jl`, `test/test_mpi_distributed.jl` |
| Magnetic splitting | `NoBackgroundField`, `UniformBackgroundField`, `LineDipole2D`, `DipoleField` | `test/test_field_splitting.jl`, `test/test_magnetized_obstacle.jl` |
| Backends & Precision | `CPU()` (`Polyester` + KA, `0 B` CPU steady allocations), `CUDABackend()` (`Float64` & `Float32`), `SimulatedMPIComm`, `LingXiaoLBMMPIExt` (`MPI.Comm`, MS-MPI/OpenMPI, `gpu_aware_mpi = false | true | :auto` via `mpi_has_cuda`; live CUDA-aware MPI RDMA hardware untested in CI) | `test/test_alloc_scaling.jl`, `test/test_gpu_backend.jl`, `test/test_mpi_distributed.jl` |
| I/O & Checkpoints | Serial `.vtr` & parallel MPI `.pvtr` + per-rank `.vtr` rectilinear grids (flat & nested) with rank-0 `.pvd` series (`WriteVTK`), serial & multi-rank sharded `JLD2` binary restart checkpoints | `test/test_io_callbacks.jl`, `test/test_mpi_distributed.jl` |

## 5. Non-Goals & Claim Discipline Dictionary

The following claims are audited against documentation pages by `docs/check_claims.jl`:

| Disallowed Claim | Accurate Contract in `LingXiaoLBM.jl` `v0.1` |
| :--- | :--- |
| "arbitrary lattice" / "arbitrary-lattice" | Compile-time `VelocitySet{D,Q,FT}` instances listed in §1 (`D1Q3`..`D3Q27`, magnetic `D1Q3_mag`/`D2Q5`/`D2Q9_mag`/`D3Q7`). |
| "unconditionally stable" | Explicit discrete-velocity LBM subject to acoustic/fast-magnetosonic CFL bounds, relaxation positivity ($\tau > 0.5$), and compressible positivity floor guards (`rho_floor`, `p_floor`). |
| "exact div B = 0 everywhere" | Exact $\partial_x B_x = 0$ in periodic 1D; in 2D/3D, divergence errors are damped and transported via local Lattice-Dedner GLM $\psi$ rather than constrained transport. |
| "adaptive mesh refinement" | All `UniformGrid{D,FT}` meshes use uniform isotropic cell spacing `dx` in `v0.1`. |
| "arbitrary Mach" / "hypersonic blunt-body" | Default `:hermite` targets $\text{Ma} \lesssim 2$ (`U0 = 0`) and $\text{Ma} \lesssim 3$ (`U0 != 0`), while `compressible_scheme = :vectorial` + `boris_cA` extends verified shocks and dipole bow shocks up to $M_\infty = 6\text{–}8$ (`test/test_vectorial_high_mach.jl`), still bounded by the Jin–Xin subcharacteristic speed limit $\lVert\mathbf{u} - \mathbf{U}_0\rVert + c_{f,\text{Boris}} \le c_s$ ($0.894$ 1D, $0.671$ 2D, $0.548$ 3D) ([Compressible & Shocks](compressible_and_shocks.md)). |
| "global planetary magnetosphere" | Supports local MHD turbulence/reconnection, low-Mach `:hermite` bow shocks (`test/test_magnetized_obstacle.jl`), and idealized compact-box high-Mach ($M_\infty = 6\text{–}8$) dipole bow shocks with `:vectorial` + `boris_cA` + 3D3C `IonosphereElectrodynamics.jl` M–I coupling on static `2:1` nested patches (`test/test_vectorial_high_mach.jl`, `test/test_ionosphere_mi.jl`), not full global $200\,R_P$ planetary magnetospheres with dynamic AMR or kinetic closures (§6). |

## 6. Space-Plasma & Magnetosphere Applicability

| Space-Plasma Regime | Suitability in v0.1 | Scope & Governing Constraints |
| :--- | :---: | :--- |
| Local MHD waves, shear layers & turbulence | High | Periodic/shear boxes at $\text{Ma} \lesssim 1.5$ with `2D3C`/`3D3C`, `SmagorinskyLES`, and `glm = true`. |
| Visco-resistive & Hall reconnection (`2D2C`, `2D3C` guide/Hall, `3D3C`) | Good | Validated on Sweet–Parker Harris sheets (`test/test_harris_reconnection.jl`) and Hall-GEM quadrupolar $B_z$ / whistler dispersion via `hall_di` (`test/test_hall_mhd.jl`). |
| Sub-Alfvénic / low-Mach ($M_\infty \lesssim 2$) dipole prototypes (`:hermite`) | Good (Prototype) | `DipoleField` / `LineDipole2D` + `SphereObstacle` / `CylinderObstacle` on compact boxes (`test/test_magnetized_obstacle.jl`). |
| Compact-box high-Mach ($M_\infty \sim 6\text{–}8$) dipole bow shocks (`:vectorial` + `boris_cA`) | Good (Prototype) | Validated in `2D2C` ($M_\infty = 8$) and `3D3C` ($M_\infty = 6$) with super-lattice $B_{\text{surf}} > 0.5$, time-varying `(x, t)` solar-wind/IMF inflow, absorbing `:magnetosphere_inner` inner shells, and 2D spherical M–I potential coupling (`test/test_vectorial_high_mach.jl`, `test/test_stage1_magnetosphere_bcs.jl`, `test/test_ionosphere_mi.jl`), subject to uniform `dx` and explicit CFL. |
| Full global ($200\,R_P$) planetary magnetospheres | Out of Scope | Blocked by uniform-grid `UniformGrid` memory scaling and lack of block-structured AMR. |
| Collisionless kinetic / foreshock / pressure-anisotropy regimes | Out of Scope | Single-fluid Hall-MHD lacks gyrotropic pressure anisotropy ($p_\parallel \ne p_\perp$) and kinetic Vlasov/PIC velocity-space physics. |

Key governing constraints in `v0.1`:

- **Fast-magnetosonic CFL, subcharacteristic bound & Boris Alfvén limiting:** Explicit 1-hop streaming on `:hermite` requires $\lVert\mathbf{u} - \mathbf{U}_0\rVert_\infty + c_f < 1$, while `:vectorial` Jin–Xin relaxation obeys the subcharacteristic speed limit $\lVert\mathbf{u} - \mathbf{U}_0\rVert + c_{f,\text{eff}} \le c_s$ ($0.894$ 1D, $0.671$ 2D, $0.548$ 3D). While `compressible_scheme = :vectorial` removes 3-speed `:hermite` cold-upstream negativity up to $M_\infty \sim 6\text{–}8$ and `boris_cA > 0` caps strong inner-dipole Alfvén signal speeds ($v_{A,\text{eff}} = v_A / \sqrt{1 + v_A^2/c_A^2} \le c_A$), local flow, shock-heated sound speeds, and explicit Hall whistler speeds ($v_H k \sim d_i |\mathbf{B}| k / (\mu_0 \rho)$) must respect these lattice wave bounds.
- **Uniform isotropic grid scaling & static `2:1` nested patches:** Individual [`UniformGrid`](@ref) levels use constant `dx`, while [`NestedRefinementConfig`](@ref) provides static telescopic and multi-patch sibling `2:1` cell-aligned nested patches (`CPU`/`CUDA` and multi-rank MPI supporting full-overlap, partial-overlap sub-communicator, and `repartition = true` all-ranks load-balanced fine decompositions; conservative Berger–Colella coarse–fine flux refluxing on axial `:vectorial` stencils `D1Q3`/`D2Q5`/`D3Q7` via `reflux = true`, and non-refluxed $O(\Delta x^2)$ interfaces on isothermal/`:hermite`) to concentrate resolution around planets/inner shells; dynamic octree regridding remains out of scope in `v0.1`.
- **Inner-sphere & solar-wind boundary closures:** [`SupersonicInflowBoundary`](@ref) supports both static and time-varying `(x, t)` solar-wind/IMF profiles, [`CylinderObstacle`](@ref)/[`SphereObstacle`](@ref) support an absorbing equilibrium reservoir inner shell (`hydro_bc = :magnetosphere_inner`), and [`IonosphereConfig`](@ref) provides 2D spherical height-integrated electrostatic M–I coupling ($J_\parallel \to \Phi \to \mathbf{E}\times\mathbf{B}_0/|\mathbf{B}_0|^2 + \boldsymbol{\Omega}_{\text{corot}}\times\Delta\mathbf{r}$) with arbitrary 3D dipole tilt, planetary corotation, and pluggable conductance models (`UniformConductance`, `SolarEUVConductance`, `MoenBrekkeEUVConductance`, `AuroralConductance`, `CustomConductance`) on 3D3C `:vectorial` centered dipoles with a stationary inner sphere (without empirical ring-current coupling).
- **Single-fluid Hall-MHD closure:** Includes explicit Hall drift ($\mathbf{u}_e = \mathbf{u} - (d_i/\rho)\mathbf{J}$ via `hall_di` for `n_comp = 3`, assuming curl-free $\nabla\times\mathbf{B}_0 = \mathbf{0}$ under `SplitB0` and explicit Hall-CFL $d_i |\mathbf{B}| k_{\max} / (\mu_0 \rho) < c_{s,m}$), but lacks electron-pressure tensor terms, gyrotropic pressure anisotropy ($p_\parallel \ne p_\perp$), and kinetic Vlasov/PIC velocity-space physics.
