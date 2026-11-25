# Mathematical Formulation

`LingXiaoLBM.jl` solves the discrete-velocity Boltzmann equations across `D` spatial dimensions and `C` vector components ($1 \le D \le C \le 3$) on uniform Cartesian lattices (`dx_lat = 1`, `dt_lat = 1`) using Struct-of-Arrays double buffers.

## 1. Isothermal Hydrodynamics & Transverse Populations (`D × C`)

Primary distribution functions $f_i(\mathbf{x}, t)$ ($i = 1, \dots, Q$) evolve via collision and exact pull streaming:

$$f_i(\mathbf{x} + \mathbf{c}_i, t + 1) = f_i^*(\mathbf{x}, t) = f_i(\mathbf{x}, t) + \Omega_i(f) + S_i$$

In second-order Hermite form on lattices with speed of sound $c_s^2 = 1/3$ (`D1Q3`, `D2Q9`, `D3Q19`) or third-order Hermite form (`D3Q27`), the hydrodynamic equilibrium for density $\rho$ and velocity $\mathbf{u}$ is

$$f_i^{\text{eq}}(\rho, \mathbf{u}) = w_i \rho \left[ 1 + \frac{\mathbf{c}_i \cdot \mathbf{u}}{c_s^2} + \frac{1}{2 c_s^4} \mathbf{H}_i^{(2)} : (\mathbf{u}\mathbf{u}) + \text{MHD stress} \right]$$

where $\mathbf{H}_i^{(2)} = \mathbf{c}_i \mathbf{c}_i - c_s^2 \mathbf{I}$ ([`hermite2`](@ref)) and, for 3D27 / compressible models, [`hermite3`](@ref) provides the third-order tensor term.

### Transverse Components When `C > D`

For reduced-dimensional problems retaining out-of-plane vector components (`1D2C`, `1D3C`, `2D3C`), $C - D$ scalar auxiliary distributions $\phi_{a,k}(\mathbf{x}, t)$ ($a \in \{D+1, \dots, C\}$) advect transverse momentum $\rho u_a$ on a compact transverse stencil `lat_t`:

$$\phi_{a,k}^{\text{eq}} = w_{t,k} \rho u_a \left(1 + \frac{\mathbf{c}_{t,k} \cdot \mathbf{u}_\parallel}{c_{s,t}^2}\right) - w_{t,k} \frac{\mathbf{c}_{t,k} \cdot \mathbf{B}_\parallel}{\mu_0 c_{s,t}^2} B_a$$

This preserves 3D vector MHD dynamics (e.g., 1D3C circularly polarized Alfvén waves and 2D3C guide-field reconnection) without allocating a full higher-dimensional mesh.

## 2. Collision Operators & Forcing

`LingXiaoLBM.jl` provides four zero-allocation inline collision operators dispatched via `AbstractCollisionModel`:

- **BGK (`BGKCollision`):** Single relaxation rate $\omega = 1/\tau_f$, kinematic viscosity $\nu = c_s^2 (\tau_f - 1/2)$.
- **TRT (`TRTCollision`):** Splits $f_i = f_i^+ + f_i^-$ into even/odd parity pairs under $\mathbf{c}_{\bar{i}} = -\mathbf{c}_i$ with independent rates $\omega^+, \omega^-$ linked by the magic parameter $\Lambda = (\tau^+ - 1/2)(\tau^- - 1/2)$. Setting `magic = 3/16` eliminates halfway bounce-back slip error in channel flows.
- **MRT (`MRTCollision`):** Transforms into weighted Gram-Schmidt moment space using static `M` and `M_inv` matrices on [`VelocitySet`](@ref), decoupling shear rate ($\omega_{\text{shear}}$), bulk viscosity ($\omega_{\text{bulk}} = 1/\tau_{\text{bulk}}$), and ghost modes (`s_ghost`).
- **HRR (`HRRCollision`):** Hybrid Recursive Regularization reconstructs off-equilibrium populations by blending the projected second-order non-equilibrium stress with finite-difference strain rate $\mathbf{S} = \frac{1}{2}(\nabla \mathbf{u} + \nabla \mathbf{u}^\top)$ weighted by $\sigma \in [0, 1]$, then projecting recursively onto $\mathbf{H}_i^{(3)}$.

External body forces $\mathbf{F}$ (`ConstantBodyForce`) use either **Guo forcing** (`GuoForcing`, shifting velocity $\mathbf{u} \leftarrow (\sum \mathbf{c}_i f_i + \mathbf{F}/2)/\rho$ with source term $(1 - \omega/2)\mathbf{F}\cdot\dots$) or **Kupershtokh EDM** (`EDMForcing`). Local Smagorinsky subgrid turbulence (`SmagorinskyLES`) dynamically augments $\tau_{\text{eff}}$ using $|\Pi_{\text{neq}}|$ with zero extra stencil reads.

## 3. Dellar Vector MHD & Magnetic Field Splitting

Rather than solving induction in curl-potential form, `LingXiaoLBM.jl` follows Dellar's vector-distribution formulation on magnetic lattices `D1Q3_mag` ($c_{s,m}^2 = 1/2$), `D2Q5` ($c_{s,m}^2 = 1/3$), `D2Q9_mag` ($c_{s,m}^2 = 1/3$), and `D3Q7` ($c_{s,m}^2 = 1/4$). At each cell, a rank-2 vector distribution $g_{k,\alpha}$ ($k = 1\dots Q_m$, $\alpha = 1\dots C$) satisfies:

$$\sum_{k=1}^{Q_m} g_{k,\alpha} = B_{1,\alpha}, \qquad g_{k,\alpha}^{\text{eq}} = w_{m,k} \left[ B_{1,\alpha} + \frac{c_{m,k\beta}}{c_{s,m}^2} \left(u_\beta B_{\text{tot},\alpha} - B_{\text{tot},\beta} u_\alpha\right) \right]$$

where $\mathbf{B}_{\text{tot}} = \mathbf{B}_0(\mathbf{x}) + \mathbf{B}_1(\mathbf{x}, t)$.

### Static Background Field Splitting (`B = B₀ + B₁`)

When an `AbstractBackgroundField` (`UniformBackgroundField`, `LineDipole2D`, or `DipoleField`) is supplied via `field_splitting`, only the perturbation $\mathbf{B}_1 = \mathbf{B} - \mathbf{B}_0$ is evolved by $g_{k,\alpha}$, while $\mathbf{B}_0(\mathbf{x})$ is precomputed once into `fields.B0`:

- Lorentz Maxwell stress in $f_i^{\text{eq}}$ includes total $\mathbf{B}_{\text{tot}}$ minus the background self-force of curl-free $\mathbf{B}_0$.
- Near strong dipoles (`LineDipole2D`, `DipoleField`), evolving $\mathbf{B}_1$ eliminates truncation errors in $|\mathbf{B}_0|^2 / 2\mu_0$ across orders of magnitude variation in field strength.
- Resistivity $\eta = c_{s,m}^2 (\tau_g - 1/2)$ and current density $\mathbf{J} = (\nabla \times \mathbf{B})/\mu_0$ are diagnosed directly either from pre-collision non-equilibrium $g^{\text{neq}}$ ([`diagnose_current_density`](@ref)) or centered finite differences ([`compute_current_density_field`](@ref)).

```julia
using KernelAbstractions: CPU
using LingXiaoLBM

bg = DipoleField((0.0, 0.0, -1.0), (0.0, 0.0, 0.0); r_min = 0.25)
sim = Simulation(
    CPU();
    dim = 3,
    n_comp = 3,
    N = (16, 16, 16),
    bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
    collision = HRRCollision(; tau = 0.58, sigma = 0.98),
    les = SmagorinskyLES(; Cs = 0.16),
    mhd = true,
    field_splitting = bg,
    tau_g = 0.58,
)
init_fields!(sim; rho = 1.0, u = (0.04, 0.0, 0.0), B = (0.0, 0.0, 0.0))
```
