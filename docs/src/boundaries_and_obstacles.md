# Domain Boundaries & Immersed Obstacles

`LingXiaoLBM.jl` handles both outer Cartesian face conditions (`DomainBoundaries{D}`) and arbitrary smooth or voxelized immersed obstacles (`AbstractObstacle{D, FT}`) on CPU, CUDA, and multi-rank MPI domains.

## 1. Domain Face Boundary Conditions (`2D` Faces)

`DomainBoundaries(D; faces = (...))` specifies `2D` face conditions ordered `(x_lo, x_hi [, y_lo, y_hi [, z_lo, z_hi]])`:

| BC Type | Physics & Formulation |
| :--- | :--- |
| `PeriodicBoundary()` | Opposite-face periodicity (handled automatically across MPI ranks via `InternalRankBoundary`) |
| `BounceBackBoundary(u_wall)` | Halfway no-slip wall bounce-back with momentum injection $2 w_i \rho_w (\mathbf{c}_i \cdot \mathbf{u}_{\text{wall}}) / c_s^2$ |
| `FreeSlipBoundary()` | Specular normal reflection preserving tangential slip velocity |
| `ThermalWallBoundary(; u_wall, T_wall, adiabatic=false)` | Isothermal or adiabatic wall closure for compressible `h_i` and macroscopic temperature `T` halos |
| `RegularizedInflowBoundary(u_in)` | Zou-He / regularized non-equilibrium reconstruction for prescribed velocity inflow (spatially varying function or constant vector) |
| `RegularizedOutflowBoundary(; rho_out=1.0)` | Fixed static density / pressure open outflow with regularized populations |
| `SupersonicInflowBoundary(rho, u, p; B_in, ...)` / `SupersonicInflowBoundary(profile; ...)` | Static or time-varying `(x, t)` Dirichlet compressible hydrodynamic & magnetic inflow (`update_inflow_bcs!`) |
| `ExtrapolationOutflowBoundary(; sponge_width=0, sigma_sponge=0.0)` | Zero-gradient open extrapolation with optional viscous absorbing sponge layer |
| `InsulatingWallBoundary(B_wall; u_wall)` | Halfway fluid no-slip + anti-bounce-back Dirichlet magnetic wall (alias `PrescribedBWallBoundary`) |
| `ConductingWallBoundary(u_wall; Bn_wall=0.0)` | Normal magnetic Dirichlet $B_n = B_{n,\text{wall}}$ + tangential zero-gradient ($\partial_n B_t = 0$) |

## 2. Immersed Obstacles via Signed Distance Functions (`AbstractObstacle`)

Solid obstacles are defined analytically or from voxel masks via signed distance $\phi(\mathbf{x}) \le 0$ inside the solid and $\phi(\mathbf{x}) > 0$ in the fluid:

- **Analytic primitives:** `CylinderObstacle` (2D disk / 3D finite or infinite cylinder), `SphereObstacle`, `BoxObstacle`, `EllipsoidObstacle`.
- **Custom & boolean bodies:** `MaskObstacle` (arbitrary boolean array), `CustomSDFObstacle` (user `sdf(x)` function), and `UnionObstacle` (`CompositeObstacle`) combining multiple bodies via $\phi(\mathbf{x}) = \min_m \phi_m(\mathbf{x})$.
- **Moving/rotating, thermal, magnetic & reservoir walls:** All primitives support translational `velocity`, angular rotation `omega`, `thermal_bc ∈ (:adiabatic, :isothermal)` with `T_wall`, and `magnetic_bc ∈ (:insulating, :prescribed_B, :conducting, :neumann)` with `B_wall`. `CylinderObstacle` and `SphereObstacle` also support `hydro_bc ∈ (:no_slip, :magnetosphere_inner)` (alias `:reservoir`) with `rho_wall` and `p_wall` for absorbing inner-magnetosphere equilibrium reservoir shells under `compressible = true, compressible_scheme = :vectorial` (`obstacle_hydro_bc`).

## 3. Sparse `BoundaryLinkList`, Bouzidi Curved Walls & Forces

At `Simulation` construction, `Bouzidi.jl` extracts a sparse list of cut fluid–solid lattice links (`BoundaryLinkList`) storing precomputed wall distance fractions $q \in (0, 1]$, surface coordinates, inward/upstream linear indices, wall velocities, and thermal/magnetic wall flags:

- **Curved-wall interpolation (`obstacle_mode`):** `:bounce_back` (staircase), `:bouzidi_linear` (first/second-order cut-cell $q$-interpolation), or `:bouzidi_quadratic` (three-point curved-wall reconstruction).
- **MPI-safe ghost links:** When running distributed MPI (`nr > 1`) with obstacles, `Simulation` automatically enforces `halo >= 2` so upstream Bouzidi points near subdomain cuts remain local.
- **Force evaluation (`compute_obstacle_force`):** Evaluates Wen et al. (2014) Galilean-invariant momentum exchange across cut links plus surface Maxwell stress integral ($\frac{1}{\mu_0}(\mathbf{B}\mathbf{B} - \frac{1}{2}|\mathbf{B}|^2 \mathbf{I})\cdot\mathbf{n}$) when `include_maxwell = true`.

```julia
using KernelAbstractions: CPU
using LingXiaoLBM

cyl = CylinderObstacle((0.5, 0.5), 0.15; magnetic_bc = :insulating)
box = BoxObstacle((1.1, 0.35), (1.3, 0.65); thermal_bc = :adiabatic)
body = UnionObstacle((cyl, box))

sim = Simulation(
    CPU();
    dim = 2,
    N = (64, 32),
    bounds = ((0.0, 2.0), (0.0, 1.0)),
    collision = TRTCollision(; tau = 0.65, magic = 3 / 16),
    obstacles = body,
    obstacle_mode = :bouzidi_quadratic,
)
init_fields!(sim; rho = 1.0, u = (0.02, 0.0))
run_simulation!(sim; nsteps = 20)
F = compute_obstacle_force(sim)
```

![2D Cylinder Wake with Curved Bouzidi](assets/figures/fig_cylinder_wake.png)

![Supersonic MHD Magnetized Cylinder Bow Shock](assets/figures/fig_magnetized_bow_shock.png)

## 4. Magnetosphere–Ionosphere (M–I) Coupling (`IonosphereModel`)

For 3D3C compressible vectorial MHD runs with a non-zero `DipoleField` and a spherical `:magnetosphere_inner` obstacle, passing `ionosphere = IonosphereModel(...)` couples a 2D spherical thin-shell height-integrated ionospheric potential solver on $(\theta, \phi)$ to the inner magnetosphere boundary:

- **Arbitrary 3D Dipole Tilt:** The solver constructs an orthonormal dipole-aligned spherical frame `(R_dip, dip_sign)` from any non-zero 3D dipole moment $\mathbf{m}$, preserving exact identity alignment for $z$-aligned dipoles.
- **Current-Continuity Elliptic Solve:** Samples radial field-aligned current $J_r = \hat{\mathbf{r}} \cdot (\nabla \times \mathbf{B}_1)/\mu_0$ on a shell outside the obstacle, solves $\nabla_\perp \cdot (\boldsymbol{\Sigma} \cdot \nabla_\perp \Phi) = -J_r$ on the spherical $(\theta, \phi)$ grid with Jacobi-preconditioned BiCGSTAB, and maps $\mathbf{u}_{\text{conv}} = (\mathbf{E} \times \mathbf{B}_0)/|\mathbf{B}_0|^2$ back onto `:magnetosphere_inner` cut links (clamped by `u_max`).
- **Planetary Corotation (`omega_corot`):** Accepts a scalar $\omega_z$ or 3-vector $\boldsymbol{\Omega}_{\text{corot}}$ to superpose rigid-body corotation $\boldsymbol{\Omega}_{\text{corot}} \times (\mathbf{r} - \mathbf{c})$ on the inner-shell velocity from $t = 0$.
- **Dynamic Auroral Conductance (`aurora_P`, `aurora_H`, `aurora_J0`):** Updates Pedersen and Hall face conductances in-place (`0 B` allocations) from upward FAC $J_{\text{up}} = \max(J_r, 0)$ via $\Delta\Sigma = \Delta\Sigma_{\text{aur}}\, J_{\text{up}} / (J_{\text{up}} + J_0)$ with dipole-polarity-consistent Hall sign (`-dip_sign`) and zero equatorial-face Hall conductance.
- **Diagnostics:** [`compute_cross_polar_cap_potential`](@ref) returns northern and southern hemisphere cross-polar-cap potentials (`cpcp.north`, `cpcp.south`). See `examples/magnetosphere_mi_coupling_3d.jl` and `examples/nested_magnetosphere_3d.jl`.
