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
using LBM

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
