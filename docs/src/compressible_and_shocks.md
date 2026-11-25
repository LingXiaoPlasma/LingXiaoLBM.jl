# Compressible Flows, Shocks & Divergence Cleaning

Standard isothermal LBM fixes $p = \rho c_s^2$ ($c_s^2 = 1/3$) and $\gamma = 1$. Setting `compressible = true` enables a two-pass compressible hydro/MHD solver with arbitrary adiabatic index $\gamma > 1$, adjustable Prandtl number, shock-capturing artificial transport, and local divergence cleaning.

## 1. Double-Distribution Total Energy $h_i$

A scalar population $h_i(\mathbf{x}, t)$ sharing the primary velocity set `lat` evolves total fluid energy $E_{\text{tot}} = \rho e + \frac{1}{2}\rho |\mathbf{u}|^2 + \frac{|\mathbf{B}|^2}{2\mu_0}$ (or fluid enthalpy/energy coupled with Poynting flux $\mathbf{E} \times \mathbf{B} / \mu_0$ in compressible MHD):

- Equation of state: $p = \rho R_{\text{gas}} T$, internal energy $\rho e = p / (\gamma - 1)$.
- Prandtl number decoupling (`prandtl = 0.71` default): viscous stress relaxes at $\tau_f$ while thermal heat flux relaxes with $\tau_h$ scaled by $\text{Pr}$ using corrected heat-flux equilibrium moments in [`equilibrium_energy`](@ref).

## 2. Cubic-Moment Defect $\Psi_i$ & Galilean Shift $\mathbf{U}_0$

On 3-speed-per-axis lattices (`D1Q3`, `D2Q9`, `D3Q27`), discrete lattice velocities satisfy $c_{i\alpha}^3 = c_{i\alpha}$, creating a third-order Hermite defect between discrete third moments and continuous Maxwellian heat/momentum fluxes:

$$\Delta Q_{\alpha\alpha\alpha} = \rho u_\alpha^3 + 3\left(p - \rho c_s^2\right) u_\alpha$$

With `cubic_defect = true`, `CubicDefect.jl` evaluates spatial finite differences of $\Delta Q_{\alpha\alpha\alpha}$ from ghost-synchronized macroscopic fields (Pass 2) and injects the defect correction $\Psi_i$ during collision, restoring Galilean invariance for variable temperature $T \ne c_s^2$ and supersonic Mach numbers.

For flows with a strong uniform drift (such as supersonic inflows along $+x$), specifying an integer lattice shift `U0 = (U0x, ...)` centers the stencil around $\mathbf{U}_0$ while expanding required ghost halos accordingly.

## 3. Ducros/Pressure Shock Sensor & Positivity Guards

When `shock_sensor = true`, `ShockSensor.jl` evaluates a normalized sensor $s(\mathbf{x}) \in [0, 1]$ combining:

- Normalized negative velocity dilatation (Ducros-style $\max(-\nabla\cdot\mathbf{u}, 0) / \sqrt{(\nabla\cdot\mathbf{u})^2 + |\nabla\times\mathbf{u}|^2 + \epsilon}$), and
- Second-difference pressure/density steepness sensor.

Where $s(\mathbf{x}) > 0$, artificial bulk viscosity (`c_art_bulk`), shear viscosity (`c_art_shear`), thermal conductivity (`c_art_kappa`), and magnetic diffusivity (`c_art_eta`) selectively damp post-shock Gibbs oscillations up to `tau_max` while leaving smooth regions crisp. When `c_hyper == 0` (the default for shock tubes), a conservative 1-hop population filter (`c_filter = 0.13` default, weighted by [`evaluate_filter_weight`](@ref)) further damps grid-scale odd-even ($k = \pi$) ripples in `(f, h, phi)` (and 1D `g`) while conserving mass, momentum, total energy, and 1D magnetic flux. Positivity floors (`rho_floor`, `p_floor`) track any clamped states atomically in `sim.work.floor_hits`.

![1D Sod and Brio-Wu Compressible Shocks](assets/figures/fig_sod_briowu_shocks.png)

## 4. Local Lattice-Dedner GLM Divergence Cleaning

Because 2D and 3D vector Dellar MHD evolves each component $B_\alpha$ via its own distribution $g_{k,\alpha}$, numerical truncation or steep shock fronts can generate monopole errors $\nabla \cdot \mathbf{B} \ne 0$. Enabling `glm = true` activates `LatticeGLM.jl`:

- Couples a scalar cleaning potential $\psi(\mathbf{x}, t)$ transported hyperbolically at cleaning speed $c_h$ and damped parabolically with `glm_alpha`:

$$\partial_t \mathbf{B} + \nabla \psi = \dots, \qquad \partial_t \psi + c_h^2 \nabla \cdot \mathbf{B} = -\frac{c_h^2}{c_p^2} \psi$$

- Discretized locally in LBM via centered gradients / Dellar source coupling with zero global Poisson solves, preserving full distributed scaling and GPU locality.

```julia
using KernelAbstractions: CPU
using LingXiaoLBM

bcs = DomainBoundaries(1; faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary()))
sim = Simulation(
    CPU();
    dim = 1,
    N = 100,
    bounds = ((0.0, 1.0),),
    collision = HRRCollision(; tau = 0.505, sigma = 0.98),
    bcs = bcs,
    compressible = true,
    gamma = 1.4,
    cubic_defect = true,
    shock_sensor = true,
)
init_fields!(
    sim;
    rho = x -> x[1] < 0.5 ? 1.0 : 0.125,
    u = 0.0,
    p = x -> (x[1] < 0.5 ? 1.0 : 0.1) / 6.25,
)
run_simulation!(sim; nsteps = 20)
```

![2D Compressible Orszag-Tang MHD Vortex with GLM](assets/figures/fig_orszag_tang_2d.png)

## 5. Mach-Number Envelope, Vectorial Relaxation (`:vectorial`) & Boris MHD

Because `LingXiaoLBM.jl` solves discrete-velocity kinetic equations on explicit 1-hop stencils (`D1Q3`, `D2Q9`, `D3Q27`, and magnetic `D3Q7` with $c_{s,m}^2 = 1/4$), compressible and MHD runs are bounded by discrete-velocity causality, equilibrium positivity, and subcharacteristic wave bounds:

- **Explicit stencil & subcharacteristic ceilings:** On `:hermite` 1-hop 3-speed lattices, explicit pull streaming restricts $|\mathbf{c}_{i}|_\infty \le 1$ per time step, requiring $|\tilde{u}_\alpha| + c_f < 1$ ($\text{practically } \lesssim 0.65\text{–}0.80$). On `:vectorial`, Jin–Xin relaxation uses tuned-sound-speed sets (`D1Q3_mag(cs2=4//5)`, `D2Q5(cs2=9//20)`, `D3Q7(cs2=3//10)`) and obeys the stricter subcharacteristic stability bound $|\lambda_{\max}| \le c_s = \sqrt{c_s^2}$ ($\sqrt{4/5} \approx 0.894$ in 1D, $\sqrt{9/20} \approx 0.671$ in 2D, and $\sqrt{3/10} \approx 0.548$ in 3D):
  $$|\tilde{\mathbf{u}}| + c_{f,\text{eff}} \le c_s, \qquad c_{f,\text{eff}} = \sqrt{\frac{\gamma p}{\rho} + v_{A,\text{eff}}^2}.$$
- **Default Hermite cold-upstream negativity (`compressible_scheme = :hermite`, `U0 = 0`):** To reach $\text{Ma}_\infty = |\mathbf{u}_\infty|/a_\infty \gtrsim 3$ without a Galilean stencil shift, the upstream temperature $T_\infty = p_\infty / \rho_\infty$ must drop far below $c_s^2 = 1/3$. On a 3-speed Hermite polynomial equilibrium ($f_{\pm 1}^{\text{eq}} \propto T \pm \tilde{u} + \tilde{u}^2$ in 1D projection), $T \ll 1/4$ with finite $|\tilde{u}| > T$ drives upstream-pointing populations negative ($f_i^{\text{eq}} < 0$), while strong Rankine–Hugoniot post-shock heating ($T_2/T_1 \propto \text{Ma}_1^2$) crowds $T + |\tilde{\mathbf{u}}|^2 < 1$. Integer shifts `U0 != 0` bypass this for unidirectional channels ($\text{Ma} = 2.5$ in `test/test_galilean_supersonic.jl`), but [`Simulation`](@ref) rejects `U0 != 0` with fixed `obstacles` because body stagnation leaves $|\mathbf{u} - \mathbf{U}_0| = |\mathbf{U}_0| \ge 1$.
- **Vectorial Jin–Xin / Bouchut relaxation (`compressible_scheme = :vectorial`, `tau_v > 0.5`):** Passing `compressible_scheme = :vectorial` evolves the $(C + 2)$-component conservative state $\mathbf{U} = (\rho, \rho\mathbf{u}, E_{\text{tot}})$ via linear vectorial equilibria $f_{i,m}^{\text{eq}} = w_i (U_m + c_s^{-2} \sum_\beta c_{\beta,i} F_{\beta,m})$ ([`equilibrium_vectorial`](@ref)) together with conservative Hydro/MHD flux assembly ([`vectorial_state_and_flux`](@ref)), Navier–Stokes viscous/thermal/resistive gradient closures (including acoustic $-\left(\tau_{\text{mom}} - \frac{1}{2}\right)\partial_t p$ bulk-viscosity compensation), [`apply_vectorial_hydro_bcs!`](@ref), and [`apply_obstacle_vectorial_bcs!`](@ref). Because $f_{i,m}^{\text{eq}}$ is linear in the conservative flux tensor, high-Mach cold upstream states ($T_\infty \ll 1/4$, $\text{Ma}_\infty \sim 6\text{–}8$) no longer trigger quadratic Hermite negativity, provided $|\mathbf{u} - \mathbf{U}_0| + c_{f,\text{eff}} \le c_s$, `tau_v` satisfies $0.5 < \tau_v \le \tau_{\max}$, `forcing_scheme = GuoForcing()`, `les = NoTurbulenceModel()`, and nonzero Galilean shifts `U0 != 0` are restricted to hydrodynamic (`mhd = false`) runs without solid obstacles (`EDMForcing`, `SmagorinskyLES`, and `mhd = true` with `U0 != 0` throw `ArgumentError`, and unsteady flows retain $O((\tau - 0.5)\text{Ma}^2)$ convective relaxation truncation).
- **Semi-relativistic Boris Alfvén limiter (`boris_cA`):** In magnetized dipole configurations (`DipoleField`, `LineDipole2D`) where inner Alfvén speeds exceed the lattice magnetic sound speed ($v_A = |\mathbf{B}|/\sqrt{\mu_0 \rho} \propto r^{-d} > c_{s,m}$), setting `boris_cA > 0` applies a BATS-R-US–style residual Boris inertial projection ([`boris_project`](@ref)) perpendicular to $\mathbf{B}_{\text{tot}}$. This preserves stationary hydrostatic balance, contact advection, and steady Rankine–Hugoniot jumps while bounding linear Alfvén/fast-mode speeds by $v_{A,\text{eff}} = v_A / \sqrt{1 + v_A^2 / c_A^2} \le c_A$ (validated at $v_{A,\text{raw}} = 1.2 > 1$ and $M_\infty = 6\text{–}8$ bow shocks in `test/test_vectorial_high_mach.jl` and `examples/vectorial_high_mach_bow_shock.jl`).

![High-Mach Vectorial Boris-MHD Dipole Bow Shock](assets/figures/fig_vectorial_high_mach_bow_shock.png)

| Flow Regime | Practical $\text{Ma}$ Envelope | Constraints & Reference |
| :--- | :---: | :--- |
| Compressible subsonic / transonic (`:hermite`, `U0 = 0`) | $0\text{–}1.2$ | `HRRCollision` + `cubic_defect = true`. |
| Moderate supersonic blunt-body (`:hermite`, `U0 = 0` + `obstacles`) | $\lesssim 1.8\text{–}2.2$ | Validated at $M_\infty = 1.55$ in `test/test_magnetized_obstacle.jl`. |
| Unidirectional streams (`:hermite`, `U0 != 0`, no obstacles) | $\sim 2.0\text{–}3.0$ | Validated at $\text{Ma} = 2.5$ in `test/test_galilean_supersonic.jl`, provided $\lVert\mathbf{u} - \mathbf{U}_0\rVert_\infty + c_f < 1$. |
| High-Mach shocks & compact dipole bow shocks (`:vectorial` + `boris_cA`) | $6.0\text{–}8.0$ | Validated at $\text{Ma} = 6.0$ Rankine–Hugoniot, `2D2C` $M_\infty = 8.0$ & `3D3C` $M_\infty = 6.0$ bow shocks in `test/test_vectorial_high_mach.jl`; subject to $\lVert\mathbf{u} - \mathbf{U}_0\rVert + c_{f,\text{Boris}} \le c_s$. |
| Extreme hypersonic / full $200\,R_P$ global magnetospheres | Out of scope | Static `2:1` nested refinement and thin-shell M–I coupling are supported, while dynamic AMR, implicit time stepping, and kinetic/ring-current closures remain out of scope (`support_matrix.md` §6). |

## 6. Local Hall MHD (`hall_di`) & Static `2:1` Nested Refinement

- **Local Hall MHD (`hall_di > 0`):** Adds the Hall drift $\mathbf{u}_H = -d_i \mathbf{J} / \rho$ to the induction flux and the conservative Hall Poynting flux to total energy in `:vectorial` compressible MHD, reproducing whistler and ion-cyclotron dispersion ($< 0.5\%$) and quadrupolar $B_z$ Hall reconnection (`examples/hall_reconnection_2d.jl`, `test/test_hall_mhd.jl`).
- **Static `2:1` Telescopic Nested Refinement (`refinement = NestedRefinementConfig(...)`):** Embeds static `2:1` refined child boxes (`NestedBox`) with acoustic-scaling Berger–Oliger sub-cycling ($\Delta t_{\text{fine}} = \Delta t_{\text{coarse}} / 2$), coarse-to-fine ghost prolongation, fine-to-coarse restriction, and conservative Berger–Colella face-flux refluxing (`reflux = true` by default on `:vectorial` levels) to conserve mass, momentum, energy, and magnetic flux across coarse–fine interfaces (`examples/nested_magnetosphere_3d.jl`, `test/test_nested_refinement.jl`).
