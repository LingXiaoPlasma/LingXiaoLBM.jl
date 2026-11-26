# Physical Validations

`LingXiaoLBM.jl` validates eleven canonical fluid and plasma physics problems spanning viscous channels, incompressible wakes, Alfvén waves, shock tubes, magnetic reconnection, and moderate- to high-Mach magnetized bow shocks. Each regime also has a standalone runnable script under `examples/`.

## 1. Poiseuille & Couette Channel Flows

- **Setup:** 2D1C pressure/body-forced Poiseuille channel (`TRTCollision(; magic = 3/16)`) and moving-wall thermal Couette flow (`ThermalWallBoundary`).
- **Verification:** Recovers parabolic velocity $u_x(y) = \frac{G}{2\nu} y(H - y)$ and Brinkman viscous heating profile to machine/second-order accuracy (`test/test_poiseuille_couette.jl`, `test/test_thermal_couette.jl`, `examples/poiseuille_hartmann_channel.jl`).

## 2. 1D2C & 2D2C Hartmann MHD Ducts

- **Setup:** Cross-channel uniform magnetic field $\mathbf{B}_0$ via `UniformBackgroundField`, tested across Hartmann numbers $\text{Ha} \in \{1, 5, 20\}$ for both `InsulatingWallBoundary` and `ConductingWallBoundary`.
- **Verification:** Reproduces analytical hyperbolic-cosine velocity profiles $u(y)$ and induced parallel field $B(y)$ simultaneously (`test/test_hartmann.jl`, `examples/poiseuille_hartmann_channel.jl`).

![Poiseuille and Hartmann Channel Profiles](assets/figures/fig_poiseuille_hartmann.png)

## 3. 1D3C Circularly Polarized Alfvén Wave

- **Setup:** `1D3C` (`D1Q3` + `D1Q3_mag` with 2 transverse populations $\phi_{1,2}$) in periodic box with `UniformBackgroundField((B0, 0, 0))`.
- **Verification:** Recovers Alfvén phase speed $v_A = B_0 / \sqrt{\mu_0 \rho_0}$, resistive-viscous damping decrement, and analytic current density $J_y = -\partial_x B_z$, $J_z = \partial_x B_y$ (`test/test_alfven_wave.jl`, `examples/alfven_wave_1d3c.jl`).

![1D3C Alfven Wave Dispersion and Current](assets/figures/fig_alfven_dispersion.png)

## 4. 3D3C Taylor-Green Vortex (`D3Q19` & `D3Q27`)

- **Setup:** Periodic $N^3$ triply-periodic Taylor-Green vortex decaying under molecular viscosity and optional `SmagorinskyLES`.
- **Verification:** Matches exponential kinetic-energy decay $-2\nu k^2 t$ and enstrophy conservation within tight tolerances across `CPU()`, `CUDA.CUDABackend()`, and multi-rank MPI (`test/test_taylor_green_3d.jl`).

## 5. 1D1C Sod Shock Tube

- **Setup:** Compressible `HRRCollision` with `gamma = 1.4`, `cubic_defect = true`, and `shock_sensor = true` (`ExtrapolationOutflowBoundary`).
- **Verification:** Captures rarefaction fan, contact discontinuity, and right-going shock closely matching the exact nonlinear Riemann solution with zero positivity floor hits (`test/test_sod_shock_tube.jl`, `examples/sod_and_briowu_shocks.jl`).

## 6. 1D2C & 1D3C Brio-Wu MHD Shock Tube

- **Setup:** Coplanar and non-coplanar magnetic Riemann problem ($\gamma = 2.0$, $B_x = 0.75$) on `Nx = 800`.
- **Verification:** Resolves all five MHD waves (fast rarefaction, slow compound wave, contact discontinuity, slow shock, fast rarefaction) with constant $B_x$ preserved to machine precision (`test/test_brio_wu.jl`, `examples/sod_and_briowu_shocks.jl`).

![1D Sod Hydro and Brio-Wu MHD Shock Tubes](assets/figures/fig_sod_briowu_shocks.png)

## 7. 2D2C & 3D3C Orszag-Tang MHD Vortex

- **Setup:** Compressible MHD turbulence with `glm = true`, `cubic_defect = true`, and `shock_sensor = true`.
- **Verification:** GLM cleaning reduces monopole errors $\nabla\cdot\mathbf{B}$ by over $5\times$ compared to uncleaned runs while capturing crisp current sheets and shock interactions (`test/test_orszag_tang.jl`, `examples/orszag_tang_2d_glm.jl`).

![2D Compressible Orszag-Tang Vortex with GLM](assets/figures/fig_orszag_tang_2d.png)

## 8. Schäfer-Turek 2D Cylinder Wake (`Re = 20` & `Re = 100`)

- **Setup:** Immersed `CylinderObstacle` with curved Bouzidi walls, parabolic `RegularizedInflowBoundary`, and absorbing `ExtrapolationOutflowBoundary` sponge.
- **Verification:** Reproduces steady benchmark drag coefficient $C_D$ at $\text{Re} = 20$ and periodic Kármán vortex shedding Strouhal frequency at $\text{Re} = 100$ (`test/test_cylinder_wake.jl`, `examples/cylinder_wake_bouzidi.jl`).

![Schäfer-Turek 2D Cylinder Flow](assets/figures/fig_cylinder_wake.png)

## 9. 2D2C & 2D3C Resistive Harris Sheet Reconnection

- **Setup:** Equilibrium Harris sheet $\rho(y), B_x(y) = B_0 \tanh(y/\lambda)$ seeded with single-mode flux perturbation (`ConductingWallBoundary` at top/bottom, periodic in $x$).
- **Verification:** Captures $X$-point current sheet intensification, reconnected flux growth $\Phi(t)$, symmetry preservation, and global mass/energy conservation (`test/test_harris_reconnection.jl`, `examples/harris_reconnection_2d.jl`).

```julia
using KernelAbstractions: CPU
using LingXiaoLBM

w_y = ConductingWallBoundary((0.0, 0.0); Bn_wall = 0.0)
bcs = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w_y, w_y))
sim = Simulation(
    CPU();
    dim = 2,
    n_comp = 2,
    N = (32, 16),
    bounds = ((-6.4, 6.4), (-3.2, 3.2)),
    collision = HRRCollision(; tau = 0.54, sigma = 0.95),
    bcs = bcs,
    mhd = true,
    tau_g = 0.518,
    compressible = true,
    gamma = 5 / 3,
    glm = true,
)
init_fields!(sim; rho = 1.0, u = (0.0, 0.0), p = 0.1, B = x -> (0.13 * tanh(x[2] / 0.5), 0.0))
rec = compute_reconnection_rate(sim; x_point = (0.0, 0.0))
```

![2D2C Resistive Harris Sheet Magnetic Reconnection](assets/figures/fig_harris_reconnection.png)

## 10. Supersonic MHD Flow Past a Magnetized Dipole Obstacle

- **Setup:** $M_\infty = 1.55$ `SupersonicInflowBoundary` carrying southward IMF past an adiabatic insulating `CylinderObstacle` paired with `LineDipole2D` field splitting (`field_splitting`).
- **Verification:** Forms a crisp detached bow shock whose standoff distance increases monotonically with surface dipole strength $B_{\text{surf}}$ (`test/test_magnetized_obstacle.jl`, `examples/magnetized_obstacle_bow_shock.jl`, plus multi-rank version in `examples/mpi_plimpton_demo.jl`).
- **Scope & Limitations:** Validates idealized moderate-Mach ($M_\infty = 1.55$) super-Alfvénic bow-shock formation and Tanaka $\mathbf{B}_0 + \mathbf{B}_1$ perturbation splitting around an insulating obstacle (`U0 = 0`). Realistic high-Mach ($M_s \sim 5\text{–}10$) global planetary magnetospheres exceed the 1-hop 3-speed positivity and `D3Q7` Alfvén-speed envelope and require multi-scale grids plus ionospheric coupling; see [Compressible & Shocks](compressible_and_shocks.md) and [Support Matrix](support_matrix.md).

![Supersonic MHD Magnetized Cylinder Bow Shock](assets/figures/fig_magnetized_bow_shock.png)

## 11. High-Mach Vectorial Boris-MHD Dipole Bow Shock ($M_\infty = 8.0, M_A = 8.0$)

- **Setup:** $M_\infty = 8.0$, $M_A = 8.0$ cold supersonic MHD inflow (`compressible_scheme = :vectorial`, `tau_v = 0.505`, `boris_cA = 0.35`, `glm = true`, `shock_sensor = true`) past an adiabatic insulating `CylinderObstacle` with strong `LineDipole2D` field splitting ($B_{\text{surf}} = 0.6 > c_{s,m}$).
- **Verification:** Reaches near-strong-shock compression ($\max \rho / \rho_\infty \approx 3.92$ vs monatomic limit $4.0$, $\max p / p_\infty > 170$) with `floor_hits == 0`, clean magnetic standoff ahead of the unmagnetized cylinder reference, and 3D3C ($M_\infty = 6.0, M_A = 8.0$) parity (`test/test_vectorial_high_mach.jl`, `examples/vectorial_high_mach_bow_shock.jl`).

![High-Mach Vectorial Boris-MHD Dipole Bow Shock](assets/figures/fig_vectorial_high_mach_bow_shock.png)

## 12. 2D3C Hall-GEM Harris Sheet Reconnection (Quadrupolar Hall $B_z$)

- **Setup:** `2D3C` compressible Harris current sheet (`128 × 64`, `compressible_scheme = :vectorial`, `tau_v = tau_g = 0.525`, `glm = true`, `ConductingWallBoundary` on $y$, `PeriodicBoundary` on $x$, $B_0 = 0.10$, $p_0 = 0.06$, $\delta = 3.0$) comparing resistive MHD (`hall_di = 0.0`) against Hall MHD (`hall_di = 2.5`) with zero initial out-of-plane field ($B_z(t=0) = 0$).
- **Verification:** Spontaneously generates the textbook 4-quadrant antisymmetric out-of-plane Hall magnetic field $B_z(x, y)$ around the X-point separatrix ($\max |B_z| / B_0 \approx 4.2\%$ vs $0.0$ in resistive MHD) and accelerates reconnected magnetic flux growth $\Delta\Phi(t)$ with `floor_hits == 0` (`test/test_hall_mhd.jl`, `examples/hall_reconnection_2d.jl`).

![2D3C Hall-GEM Magnetic Reconnection and Quadrupolar Hall Field](assets/figures/fig_hall_reconnection_2d.png)

## 13. 3D3C Supersonic Magnetosphere–Ionosphere Coupling Showcase

- **Setup:** `3D3C` supersonic southward-IMF solar wind ($M_\infty \approx 3.9$, $M_A = 8.3$, `64 × 48 × 48`, `compressible_scheme = :vectorial`, `boris_cA = 0.22`, `tau_v = 0.535`, `tau_g = 0.54`, `glm = true`, `shock_sensor = true`) past a `z`-aligned Earth-like `DipoleField` ($m_z < 0$, $B_{\text{surf}} = 1.0$) surrounding an absorbing `:magnetosphere_inner` `SphereObstacle` (`r = 0.25`, `p_wall = 0.015`) coupled two-way to a `33 × 64` 2D spherical [`IonosphereConfig`](@ref) (`UniformConductance(5.0, 2.0)` with dipole dip-angle tensor, sampling total-$\mathbf{B}$ $J_\parallel$ on `r_fac = 0.40` cleanly inside the magnetosphere and mapping $\mathbf{E} \times \mathbf{B}_0 / |\mathbf{B}_0|^2$ convection back onto the inner shell every 2 steps).
- **Verification:** Forms a crisp 3D detached bow shock and compressed dipole magnetosphere with `floor_hits == 0`, drives a two-cell dawn–dusk polar-cap electrostatic potential $\Phi(\theta, \phi)$ rotated by the Hall conductance tensor (`+y` Dawn positive, `-y` Dusk negative), and maintains symmetric northern/southern cross-polar-cap potential evolution (`test/test_ionosphere_mi.jl`, `examples/magnetosphere_mi_coupling_3d.jl`).

![3D3C Supersonic Magnetosphere-Ionosphere Coupling Showcase](assets/figures/fig_magnetosphere_mi_coupling_3d.png)

## 14. 3-Level (`4:1`) Telescopic Nested 3D3C Magnetosphere–Ionosphere Showcase

- **Setup:** Three-level (`4:1`) static telescopic nested 3D3C southward-IMF magnetosphere (`40 × 32 × 32` per level, `dx = 0.25 -> 0.125 -> 0.0625`, `122,880` total cells vs `2,621,440` equivalent uniform cells — **`21.3×` cell reduction**) spanning `x ∈ [-3, 7]`, `y, z ∈ [-4, 4]` at $M_\infty \approx 3.9, M_A = 8.3$, with `compressible_scheme = :vectorial`, `boris_cA = 0.22`, `DipoleField` ($m_z < 0, B_{\text{surf}} = 1.0$), `:magnetosphere_inner` `SphereObstacle` (`r = 0.25`), and two-way [`IonosphereConfig`](@ref) (`r_fac = 0.40`) on the finest level L2.
- **Verification:** Seamless bow shock and magnetotail propagation across both `2:1` coarse–fine interfaces with `floor_hits == (0, 0, 0)` on all three levels, clean closed-dipole sampling inside `r_sample = 0.40`, and symmetric two-cell dawn–dusk polar convection potential (`CPCP_N ≈ CPCP_S`) (`test/test_nested_refinement.jl`, `examples/nested_magnetosphere_3d.jl`).

![3-Level Nested 3D3C Magnetosphere-Ionosphere Showcase](assets/figures/fig_nested_magnetosphere_3d.png)
