module Ionosphere

using KernelAbstractions: @Const, @index, @kernel, CPU, KernelAbstractions, synchronize
using StaticArrays: SMatrix, SVector
using ..Bouzidi: HYDRO_RESERVOIR, ObstacleBundle
using ..DistributedDomain: global_reduce!
using ..FieldSplitting: DipoleField, evaluate_B0
using ..Grids: UniformGrid, cell_coord
using ..TimerUtils: @_fma

export IonosphereModel,
    IonosphereCoupler,
    build_ionosphere_coupler,
    solve_ionosphere_potential!,
    update_ionosphere!,
    compute_cross_polar_cap_potential

"""
    IonosphereModel(;
        r_iono = nothing,
        r_sample = nothing,
        n_theta = 32,
        n_phi = 64,
        sigma_P = 5.0,
        sigma_H = 0.0,
        aurora_P = 0.0,
        aurora_H = 0.0,
        aurora_J0 = 1.0,
        omega_corot = (0.0, 0.0, 0.0),
        couple_every = 1,
        u_max = 0.15,
        use_dip_factor = false,
        dirichlet_equator = true,
        tol = 1.0e-10,
        max_iter = 400,
    )

Configuration for 2D spherical height-integrated magnetosphere–ionosphere (M–I)
electrostatic potential coupling onto a `:magnetosphere_inner` [`SphereObstacle`](@ref):

1. Samples field-aligned current `J_∥ = J ⋅ b̂` on a magnetospheric shell `r_sample > R_inner`
   and maps `J_r = J_∥ sin(I)` along dipolar field lines (in the dipole's orthonormal frame,
   supporting arbitrary 3D dipole tilt) to the ionospheric shell `r_iono`.
2. Optionally enhances Pedersen/Hall conductances from upward field-aligned current
   (`J_up = max(J_r, 0)`) via saturating auroral precipitation
   `ΔΣ = aurora_{P,H} * J_up / (J_up + aurora_J0)` and solves the 2D spherical elliptic
   conductance equation `∇_⊥ ⋅ (Σ(θ, φ) ⋅ ∇_⊥ Φ) = J_r` via pre-allocated matrix-free
   Jacobi-BiCGSTAB.
3. Maps `E = -∇Φ` (with `E ⋅ B₀ = 0`) back onto the inner-shell reservoir boundary as
   `u_wall = (E × B₀) / |B₀|² + Ω_corot × (r - c)` (capped at `|u_wall| <= u_max` for
   lattice CFL safety).

`sigma_P` (`> 0`) and `sigma_H` may be constants (`Real`) or callables `(theta, phi) -> Real`
in dipole spherical coordinates, where `sigma_H` denotes the signed off-diagonal conductance
`Σ_θφ(θ, φ)`. `omega_corot` may be a scalar `ω_z` or 3-component vector `(ω_x, ω_y, ω_z)`.
Requires a non-zero `DipoleField` centered on a stationary `:magnetosphere_inner`
`SphereObstacle`.
"""
struct IonosphereModel{SP, SH}
    r_iono::Union{Nothing, Float64}
    r_sample::Union{Nothing, Float64}
    n_theta::Int
    n_phi::Int
    sigma_P::SP
    sigma_H::SH
    aurora_P::Float64
    aurora_H::Float64
    aurora_J0::Float64
    omega_corot::SVector{3, Float64}
    couple_every::Int
    u_max::Float64
    use_dip_factor::Bool
    dirichlet_equator::Bool
    tol::Float64
    max_iter::Int
end

function IonosphereModel(
        ;
        r_iono::Union{Nothing, Real} = nothing,
        r_sample::Union{Nothing, Real} = nothing,
        n_theta::Integer = 32,
        n_phi::Integer = 64,
        sigma_P = 5.0,
        sigma_H = 0.0,
        aurora_P::Real = 0.0,
        aurora_H::Real = 0.0,
        aurora_J0::Real = 1.0,
        omega_corot::Union{Real, NTuple{3, Real}, AbstractVector{<:Real}} = (0.0, 0.0, 0.0),
        couple_every::Integer = 1,
        u_max::Real = 0.15,
        use_dip_factor::Bool = false,
        dirichlet_equator::Bool = true,
        tol::Real = 1.0e-10,
        max_iter::Integer = 400,
    )
    nt = Int(n_theta)
    np = Int(n_phi)
    nt >= 8 || throw(ArgumentError("n_theta must be >= 8, got $nt"))
    iseven(nt) || throw(ArgumentError("n_theta must be even for symmetric hemispheres, got $nt"))
    np >= 8 || throw(ArgumentError("n_phi must be >= 8, got $np"))
    r_iono !== nothing && (Float64(r_iono) > 0.0 || throw(ArgumentError("r_iono must be > 0, got $r_iono")))
    r_sample !== nothing && (Float64(r_sample) > 0.0 || throw(ArgumentError("r_sample must be > 0, got $r_sample")))
    if sigma_P isa Real
        Float64(sigma_P) > 0.0 || throw(ArgumentError("sigma_P must be > 0, got $sigma_P"))
    end
    ap = Float64(aurora_P)
    ah = Float64(aurora_H)
    aj0 = Float64(aurora_J0)
    ap >= 0.0 || throw(ArgumentError("aurora_P must be >= 0, got $ap"))
    ah >= 0.0 || throw(ArgumentError("aurora_H must be >= 0, got $ah"))
    aj0 > 0.0 || throw(ArgumentError("aurora_J0 must be > 0, got $aj0"))
    om_vec = if omega_corot isa Real
        SVector{3, Float64}(0.0, 0.0, Float64(omega_corot))
    else
        length(omega_corot) == 3 || throw(ArgumentError("omega_corot must have length 3, got $(length(omega_corot))"))
        SVector{3, Float64}(Float64(omega_corot[1]), Float64(omega_corot[2]), Float64(omega_corot[3]))
    end
    ce = Int(couple_every)
    ce >= 1 || throw(ArgumentError("couple_every must be >= 1, got $ce"))
    um = Float64(u_max)
    um > 0.0 || throw(ArgumentError("u_max must be > 0, got $um"))
    tl = Float64(tol)
    tl > 0.0 || throw(ArgumentError("tol must be > 0, got $tl"))
    mi = Int(max_iter)
    mi >= 1 || throw(ArgumentError("max_iter must be >= 1, got $mi"))
    return IonosphereModel{typeof(sigma_P), typeof(sigma_H)}(
        r_iono === nothing ? nothing : Float64(r_iono),
        r_sample === nothing ? nothing : Float64(r_sample),
        nt,
        np,
        sigma_P,
        sigma_H,
        ap,
        ah,
        aj0,
        om_vec,
        ce,
        um,
        Bool(use_dip_factor),
        Bool(dirichlet_equator),
        tl,
        mi,
    )
end

@inline _eval_cond(c::Real, ::FT, ::FT, ::Type{FT}) where {FT} = FT(c)
@inline _eval_cond(c, th::FT, ph::FT, ::Type{FT}) where {FT} = FT(c(th, ph))

"""
    IonosphereCoupler{FT, DevMat}

Pre-allocated runtime state for the 2D spherical ionospheric potential solver and its
magnetosphere–ionosphere mapping buffers (`0 B` steady-state CPU allocations).
"""
mutable struct IonosphereCoupler{FT <: AbstractFloat, DevMat <: AbstractMatrix{FT}}
    n_theta::Int
    n_phi::Int
    dtheta::FT
    dphi::FT
    r_iono::FT
    r_inner::FT
    r_sample::FT
    center::SVector{3, FT}
    R_dip::SMatrix{3, 3, FT, 9} # columns = (e1, e2, e3) mapping dipole frame -> lab frame
    dip_sign::FT                # +1 if m points along +e3, -1 if m points along -e3 (Earth-like)
    omega_corot::SVector{3, FT}
    couple_every::Int
    u_max::FT
    use_dip_factor::Bool
    dirichlet_equator::Bool
    tol::FT
    max_iter::Int
    sigma_ref::FT
    aurora_P::FT
    aurora_H::FT
    aurora_J0::FT

    # 1D colatitude geometry
    sin_th::Vector{FT}
    cos_th::Vector{FT}
    sin_th_face::Vector{FT} # length n_theta + 1
    area_weight::Vector{FT}
    total_area::FT

    # Active polar-cap mask (false => Dirichlet Phi = 0 in equatorial gap)
    active::Matrix{Bool}

    # Precomputed background (base) and active face conductances:
    # north/south faces: (n_theta + 1, n_phi)
    s_tt_th_base::Matrix{FT}
    s_tp_th_base::Matrix{FT}
    s_tp_ph_base::Matrix{FT}
    s_pp_ph_base::Matrix{FT}
    s_tt_th::Matrix{FT}
    s_tp_th::Matrix{FT}
    # east/west faces: (n_theta, n_phi) — face (i, j) is between j and mod1(j+1, n_phi)
    s_tp_ph::Matrix{FT}
    s_pp_ph::Matrix{FT}
    inv_diag::Matrix{FT}

    # Physical ionospheric fields
    h_Jr::Matrix{FT}
    d_Jr::DevMat
    Phi::Matrix{FT}
    E_theta::Matrix{FT}
    E_phi::Matrix{FT}

    # Pre-allocated BiCGSTAB work vectors (length n_theta * n_phi)
    rhs_v::Vector{FT}
    x_v::Vector{FT}
    r_v::Vector{FT}
    r0_v::Vector{FT}
    p_v::Vector{FT}
    v_v::Vector{FT}
    s_v::Vector{FT}
    t_v::Vector{FT}
    y_v::Vector{FT}
    z_v::Vector{FT}

    # Pre-allocated host staging buffers for inner-shell wall_u (aliased to device on CPU)
    h_links_wall_u::Matrix{FT}
    h_smap_wall_u::Matrix{FT}
    h_links_hydro_kind::Vector{Int}
    h_links_cut_pos::Matrix{FT}
    h_smap_hydro_kind::Vector{Int}
    h_smap_pos::Matrix{FT}

    # Last solver diagnostics
    last_iters::Int
    last_rel_res::FT
end

@inline function _dipole_dip_sin2(th::FT) where {FT}
    c = cos(th)
    return (FT(4) * c * c) / (one(FT) + FT(3) * c * c)
end

function _dipole_frame(moment::SVector{3, FT}) where {FT <: AbstractFloat}
    mn = sqrt(moment[1]^2 + moment[2]^2 + moment[3]^2)
    mn > zero(FT) || throw(ArgumentError("DipoleField moment must be non-zero for IonosphereModel"))
    m_hat = moment / mn
    dip_sign = m_hat[3] < zero(FT) ? -one(FT) : one(FT)
    e3 = dip_sign * m_hat
    if abs(e3[1]) < FT(0.9)
        v1 = SVector{3, FT}(one(FT) - e3[1] * e3[1], -e3[1] * e3[2], -e3[1] * e3[3])
        e1 = v1 / sqrt(v1[1]^2 + v1[2]^2 + v1[3]^2)
        e2 = SVector{3, FT}(
            e3[2] * e1[3] - e3[3] * e1[2],
            e3[3] * e1[1] - e3[1] * e1[3],
            e3[1] * e1[2] - e3[2] * e1[1],
        )
    else
        v2 = SVector{3, FT}(-e3[2] * e3[1], one(FT) - e3[2] * e3[2], -e3[2] * e3[3])
        e2 = v2 / sqrt(v2[1]^2 + v2[2]^2 + v2[3]^2)
        e1 = SVector{3, FT}(
            e2[2] * e3[3] - e2[3] * e3[2],
            e2[3] * e3[1] - e2[1] * e3[3],
            e2[1] * e3[2] - e2[2] * e3[1],
        )
    end
    R = SMatrix{3, 3, FT, 9}(
        e1[1], e1[2], e1[3],
        e2[1], e2[2], e2[3],
        e3[1], e3[2], e3[3],
    )
    return R, dip_sign
end

function _update_auroral_conductance!(c::IonosphereCoupler{FT}) where {FT <: AbstractFloat}
    (c.aurora_P > zero(FT) || c.aurora_H > zero(FT)) || return nothing
    nt, np = c.n_theta, c.n_phi
    dtheta = c.dtheta
    dphi = c.dphi
    inv_r2 = one(FT) / (c.r_iono * c.r_iono)
    inv_dth2 = one(FT) / (dtheta * dtheta)
    inv_dph2 = one(FT) / (dphi * dphi)
    ap = c.aurora_P
    ah = c.aurora_H
    j0 = c.aurora_J0
    use_dip = c.use_dip_factor

    # North/south faces (i_f = 2:nt)
    eq_face = (nt ÷ 2) + 1
    hall_pol = -c.dip_sign
    @inbounds for j in 1:np
        for i_f in 2:nt
            j_up = FT(0.5) * (max(c.h_Jr[i_f - 1, j], zero(FT)) + max(c.h_Jr[i_f, j], zero(FT)))
            f_aur = j_up / (j_up + j0)
            th_f = FT(i_f - 1) * dtheta
            dip_fac = use_dip ? one(FT) / max(_dipole_dip_sin2(th_f), FT(0.05)) : one(FT)
            hemi = i_f == eq_face ? zero(FT) : (cos(th_f) >= zero(FT) ? hall_pol : -hall_pol)
            c.s_tt_th[i_f, j] = c.s_tt_th_base[i_f, j] + ap * f_aur * dip_fac
            c.s_tp_th[i_f, j] = c.s_tp_th_base[i_f, j] + hemi * ah * f_aur * (use_dip ? sqrt(dip_fac) : one(FT))
        end
    end

    # East/west faces (j = 1:np)
    @inbounds for j in 1:np
        jp = j == np ? 1 : (j + 1)
        for i in 1:nt
            j_up = FT(0.5) * (max(c.h_Jr[i, j], zero(FT)) + max(c.h_Jr[i, jp], zero(FT)))
            f_aur = j_up / (j_up + j0)
            th = (FT(i) - FT(0.5)) * dtheta
            dip_fac = use_dip ? one(FT) / max(_dipole_dip_sin2(th), FT(0.05)) : one(FT)
            hemi = c.cos_th[i] >= zero(FT) ? hall_pol : -hall_pol
            c.s_pp_ph[i, j] = c.s_pp_ph_base[i, j] + ap * f_aur
            c.s_tp_ph[i, j] = c.s_tp_ph_base[i, j] + hemi * ah * f_aur * (use_dip ? sqrt(dip_fac) : one(FT))
        end
    end

    # Recompute Jacobi diagonal preconditioner in-place
    @inbounds for j in 1:np
        jm = j == 1 ? np : (j - 1)
        for i in 1:nt
            if !c.active[i, j]
                c.inv_diag[i, j] = one(FT)
            else
                s_i = c.sin_th[i]
                c_th = (c.sin_th_face[i + 1] * c.s_tt_th[i + 1, j] + c.sin_th_face[i] * c.s_tt_th[i, j]) * inv_dth2
                c_ph = (c.s_pp_ph[i, j] + c.s_pp_ph[i, jm]) * (inv_dph2 / s_i)
                diag_val = -(inv_r2 / s_i) * (c_th + c_ph)
                c.inv_diag[i, j] = one(FT) / diag_val
            end
        end
    end
    return nothing
end

function _precompute_ionosphere_operator!(
        active::Matrix{Bool},
        s_tt_th::Matrix{FT},
        s_tp_th::Matrix{FT},
        s_tp_ph::Matrix{FT},
        s_pp_ph::Matrix{FT},
        inv_diag::Matrix{FT},
        sin_th::Vector{FT},
        sin_th_face::Vector{FT},
        dtheta::FT,
        dphi::FT,
        r_iono::FT,
        model::IonosphereModel,
    ) where {FT <: AbstractFloat}
    nt, np = model.n_theta, model.n_phi
    inv_r2 = one(FT) / (r_iono * r_iono)
    inv_dth2 = one(FT) / (dtheta * dtheta)
    inv_dph2 = one(FT) / (dphi * dphi)

    # North/south faces i_f in 1:(nt+1), theta = (i_f - 1) * dtheta
    @inbounds for j in 1:np
        ph = (FT(j) - FT(0.5)) * dphi
        for i_f in 1:(nt + 1)
            th_f = FT(i_f - 1) * dtheta
            if i_f == 1 || i_f == nt + 1
                s_tt_th[i_f, j] = zero(FT)
                s_tp_th[i_f, j] = zero(FT)
            else
                sp = _eval_cond(model.sigma_P, th_f, ph, FT)
                sh = _eval_cond(model.sigma_H, th_f, ph, FT)
                sp > zero(FT) || throw(ArgumentError("sigma_P must be > 0 everywhere, got $sp at (θ=$th_f, φ=$ph)"))
                dip_fac = model.use_dip_factor ? one(FT) / max(_dipole_dip_sin2(th_f), FT(0.05)) : one(FT)
                s_tt_th[i_f, j] = sp * dip_fac
                s_tp_th[i_f, j] = sh * (model.use_dip_factor ? sqrt(dip_fac) : one(FT))
            end
        end
    end

    # East/west faces j in 1:np (between j and j+1), phi_f = j * dphi
    @inbounds for j in 1:np
        ph_f = FT(j) * dphi
        for i in 1:nt
            th = (FT(i) - FT(0.5)) * dtheta
            sp = _eval_cond(model.sigma_P, th, ph_f, FT)
            sh = _eval_cond(model.sigma_H, th, ph_f, FT)
            sp > zero(FT) || throw(ArgumentError("sigma_P must be > 0 everywhere, got $sp at (θ=$th, φ=$ph_f)"))
            dip_fac = model.use_dip_factor ? one(FT) / max(_dipole_dip_sin2(th), FT(0.05)) : one(FT)
            s_pp_ph[i, j] = sp
            s_tp_ph[i, j] = sh * (model.use_dip_factor ? sqrt(dip_fac) : one(FT))
        end
    end

    # Jacobi diagonal preconditioner
    @inbounds for j in 1:np
        jm = j == 1 ? np : (j - 1)
        for i in 1:nt
            if !active[i, j]
                inv_diag[i, j] = one(FT)
            else
                s_i = sin_th[i]
                c_th = (sin_th_face[i + 1] * s_tt_th[i + 1, j] + sin_th_face[i] * s_tt_th[i, j]) * inv_dth2
                c_ph = (s_pp_ph[i, j] + s_pp_ph[i, jm]) * (inv_dph2 / s_i)
                diag_val = -(inv_r2 / s_i) * (c_th + c_ph)
                inv_diag[i, j] = one(FT) / diag_val
            end
        end
    end
    return nothing
end

"""
    build_ionosphere_coupler(
        model::IonosphereModel,
        obs::Union{Nothing, ObstacleBundle},
        grid::Union{Nothing, UniformGrid{3, FT}},
        backend;
        r_inner::Real = 1.0,
        center::NTuple{3, Real} = (0.0, 0.0, 0.0),
        dipole_moment::NTuple{3, Real} = (0.0, 0.0, -1.0),
        FT::Type{<:AbstractFloat} = Float64,
    ) -> IonosphereCoupler{FT}

Construct a pre-allocated [`IonosphereCoupler`](@ref) for either a coupled 3D `Simulation`
(with `obs` and `grid`) or a standalone 2D spherical potential solver test (`obs = nothing`,
`grid = nothing`).
"""
function build_ionosphere_coupler(
        model::IonosphereModel,
        obs::Union{Nothing, ObstacleBundle},
        grid::Union{Nothing, UniformGrid{3}},
        backend;
        r_inner::Real = 1.0,
        center::NTuple{3, Real} = (0.0, 0.0, 0.0),
        dipole_moment::NTuple{3, Real} = (0.0, 0.0, -1.0),
        FT::Type{<:AbstractFloat} = Float64,
    )
    r_in = FT(r_inner)
    r_in > zero(FT) || throw(ArgumentError("r_inner must be > 0, got $r_in"))
    r_io = model.r_iono === nothing ? (FT(0.5) * r_in) : FT(model.r_iono)
    r_io <= r_in || throw(ArgumentError("r_iono ($r_io) must be <= R_inner ($r_in)"))
    dx_val = grid === nothing ? FT(0.1) : FT(grid.dx)
    r_sa = model.r_sample === nothing ? (r_in + FT(2.5) * dx_val) : FT(model.r_sample)
    r_sa > r_in || throw(ArgumentError("r_sample ($r_sa) must be > R_inner ($r_in)"))

    nt, np = model.n_theta, model.n_phi
    dtheta = FT(pi) / FT(nt)
    dphi = FT(2 * pi) / FT(np)

    sin_th = Vector{FT}(undef, nt)
    cos_th = Vector{FT}(undef, nt)
    area_weight = Vector{FT}(undef, nt)
    tot_a = zero(FT)
    @inbounds for i in 1:nt
        th = (FT(i) - FT(0.5)) * dtheta
        s = sin(th)
        sin_th[i] = s
        cos_th[i] = cos(th)
        w = s * dtheta * dphi
        area_weight[i] = w
        tot_a += w * FT(np)
    end
    sin_th_face = Vector{FT}(undef, nt + 1)
    @inbounds for i_f in 1:(nt + 1)
        sin_th_face[i_f] = (i_f == 1 || i_f == nt + 1) ? zero(FT) : sin(FT(i_f - 1) * dtheta)
    end

    # Active polar-cap mask: if dirichlet_equator, equatorial gap (sin(th_I) >= sqrt(r_iono/r_inner)) is pinned to Phi = 0
    sin_th_max = sqrt(r_io / r_in)
    active = Matrix{Bool}(undef, nt, np)
    @inbounds for j in 1:np, i in 1:nt
        active[i, j] = !model.dirichlet_equator || (sin_th[i] < sin_th_max)
    end
    any(active) || throw(ArgumentError("Ionosphere grid has no active polar-cap cells; increase n_theta or r_iono"))

    s_tt_th = zeros(FT, nt + 1, np)
    s_tp_th = zeros(FT, nt + 1, np)
    s_tp_ph = zeros(FT, nt, np)
    s_pp_ph = zeros(FT, nt, np)
    inv_diag = ones(FT, nt, np)
    _precompute_ionosphere_operator!(
        active, s_tt_th, s_tp_th, s_tp_ph, s_pp_ph, inv_diag,
        sin_th, sin_th_face, dtheta, dphi, r_io, model,
    )

    sigma_ref = _eval_cond(model.sigma_P, FT(0.5 * pi), zero(FT), FT)
    h_Jr = zeros(FT, nt, np)
    d_Jr = backend isa CPU ? h_Jr : KernelAbstractions.zeros(backend, FT, nt, np)
    Phi = zeros(FT, nt, np)
    E_theta = zeros(FT, nt, np)
    E_phi = zeros(FT, nt, np)

    n_tot = nt * np
    rhs_v = zeros(FT, n_tot)
    x_v = zeros(FT, n_tot)
    r_v = zeros(FT, n_tot)
    r0_v = zeros(FT, n_tot)
    p_v = zeros(FT, n_tot)
    v_v = zeros(FT, n_tot)
    s_v = zeros(FT, n_tot)
    t_v = zeros(FT, n_tot)
    y_v = zeros(FT, n_tot)
    z_v = zeros(FT, n_tot)

    # Pre-stage obstacle link & solid-map metadata on host for 0 B CPU / scalar-free GPU updates
    if obs !== nothing && grid !== nothing
        links = obs.links_f
        smap = obs.solid_bmap
        h_links_wall_u = backend isa CPU ? (links.wall_u::Matrix{FT}) : Array(links.wall_u)
        h_smap_wall_u = backend isa CPU ? (smap.wall_u::Matrix{FT}) : Array(smap.wall_u)
        h_links_hydro_kind = backend isa CPU ? (links.hydro_kind::Vector{Int}) : Array(links.hydro_kind)
        h_links_cut_pos = backend isa CPU ? (links.cut_pos::Matrix{FT}) : Array(links.cut_pos)
        h_smap_hydro_kind = backend isa CPU ? (smap.hydro_kind::Vector{Int}) : Array(smap.hydro_kind)

        # Precompute physical positions of each solid_bmap cell
        n_s = smap.n_cells
        h_smap_pos = Matrix{FT}(undef, n_s, 3)
        h_s_idx = backend isa CPU ? (smap.solid_idx::Vector{Int}) : Array(smap.solid_idx)
        cis = CartesianIndices(grid.N_tot)
        hg = grid.halo
        @inbounds for idx in 1:n_s
            ci = cis[h_s_idx[idx]]
            h_smap_pos[idx, 1] = cell_coord(grid, 1, ci[1] - hg)
            h_smap_pos[idx, 2] = cell_coord(grid, 2, ci[2] - hg)
            h_smap_pos[idx, 3] = cell_coord(grid, 3, ci[3] - hg)
        end
    else
        h_links_wall_u = zeros(FT, 0, 3)
        h_smap_wall_u = zeros(FT, 0, 3)
        h_links_hydro_kind = Int[]
        h_links_cut_pos = zeros(FT, 0, 3)
        h_smap_hydro_kind = Int[]
        h_smap_pos = zeros(FT, 0, 3)
    end

    R_dip, dip_sign = _dipole_frame(SVector{3, FT}(FT(dipole_moment[1]), FT(dipole_moment[2]), FT(dipole_moment[3])))
    s_tt_th_base = copy(s_tt_th)
    s_tp_th_base = copy(s_tp_th)
    s_tp_ph_base = copy(s_tp_ph)
    s_pp_ph_base = copy(s_pp_ph)

    return IonosphereCoupler{FT, typeof(d_Jr)}(
        nt,
        np,
        dtheta,
        dphi,
        r_io,
        r_in,
        r_sa,
        SVector{3, FT}(FT(center[1]), FT(center[2]), FT(center[3])),
        R_dip,
        dip_sign,
        SVector{3, FT}(FT(model.omega_corot[1]), FT(model.omega_corot[2]), FT(model.omega_corot[3])),
        model.couple_every,
        FT(model.u_max),
        model.use_dip_factor,
        model.dirichlet_equator,
        FT(model.tol),
        model.max_iter,
        sigma_ref,
        FT(model.aurora_P),
        FT(model.aurora_H),
        FT(model.aurora_J0),
        sin_th,
        cos_th,
        sin_th_face,
        area_weight,
        tot_a,
        active,
        s_tt_th_base,
        s_tp_th_base,
        s_tp_ph_base,
        s_pp_ph_base,
        s_tt_th,
        s_tp_th,
        s_tp_ph,
        s_pp_ph,
        inv_diag,
        h_Jr,
        d_Jr,
        Phi,
        E_theta,
        E_phi,
        rhs_v,
        x_v,
        r_v,
        r0_v,
        p_v,
        v_v,
        s_v,
        t_v,
        y_v,
        z_v,
        h_links_wall_u,
        h_smap_wall_u,
        h_links_hydro_kind,
        h_links_cut_pos,
        h_smap_hydro_kind,
        h_smap_pos,
        0,
        zero(FT),
    )
end

# ------------------------------------------------------------------------------
# Matrix-free 2D spherical elliptic operator L(Phi) = div_perp(Sigma * grad_perp Phi)
# ------------------------------------------------------------------------------
@inline function _lin_idx(i::Int, j::Int, nt::Int)
    return i + (j - 1) * nt
end

function _apply_iono_op!(
        out::Vector{FT}, x::Vector{FT}, c::IonosphereCoupler{FT}
    ) where {FT <: AbstractFloat}
    nt = c.n_theta
    np = c.n_phi
    inv_dth = one(FT) / c.dtheta
    inv_dph = one(FT) / c.dphi
    inv_4dth = FT(0.25) * inv_dth
    inv_4dph = FT(0.25) * inv_dph
    inv_r2 = one(FT) / (c.r_iono * c.r_iono)

    # Full-sphere nullspace gauge pinning: subtract (sigma_ref / R_I^2) * mean(x)
    gauge_shift = zero(FT)
    if !c.dirichlet_equator
        s_mean = zero(FT)
        @inbounds for j in 1:np, i in 1:nt
            s_mean += c.area_weight[i] * x[_lin_idx(i, j, nt)]
        end
        gauge_shift = (c.sigma_ref * inv_r2) * (s_mean / c.total_area)
    end

    # Pole ring averages so Phi = const is an exact null vector even with non-uniform Sigma_H,
    # and vertex-based Hall cross-fluxes telescope identically to zero for uniform Sigma_H.
    phi_N = zero(FT)
    phi_S = zero(FT)
    @inbounds for j in 1:np
        phi_N += x[_lin_idx(1, j, nt)]
        phi_S += x[_lin_idx(nt, j, nt)]
    end
    inv_np = one(FT) / FT(np)
    phi_N *= inv_np
    phi_S *= inv_np

    @inbounds for j in 1:np
        jm = j == 1 ? np : (j - 1)
        jp = j == np ? 1 : (j + 1)
        for i in 1:nt
            idx = _lin_idx(i, j, nt)
            if !c.active[i, j]
                out[idx] = x[idx]
                continue
            end
            x_ij = x[idx]
            x_ijp = x[_lin_idx(i, jp, nt)]
            x_ijm = x[_lin_idx(i, jm, nt)]

            # North face (i - 1/2): zero flux at north pole (i == 1)
            F_th_lo = if i == 1
                zero(FT)
            else
                x_im = x[_lin_idx(i - 1, j, nt)]
                x_imp = x[_lin_idx(i - 1, jp, nt)]
                x_imm = x[_lin_idx(i - 1, jm, nt)]
                dphi_f = (x_ijp - x_ijm + x_imp - x_imm) * inv_4dph
                c.sin_th_face[i] * c.s_tt_th[i, j] * (x_ij - x_im) * inv_dth + c.s_tp_th[i, j] * dphi_f
            end

            # South face (i + 1/2): zero flux at south pole (i == nt)
            F_th_hi = if i == nt
                zero(FT)
            else
                x_ip = x[_lin_idx(i + 1, j, nt)]
                x_ipp = x[_lin_idx(i + 1, jp, nt)]
                x_ipm = x[_lin_idx(i + 1, jm, nt)]
                dphi_f = (x_ijp - x_ijm + x_ipp - x_ipm) * inv_4dph
                c.sin_th_face[i + 1] * c.s_tt_th[i + 1, j] * (x_ip - x_ij) * inv_dth + c.s_tp_th[i + 1, j] * dphi_f
            end

            # East face (j + 1/2) & West face (j - 1/2) using vertex-averaged dPhi/dtheta:
            # (Phi_{i+1/2, j±1/2} - Phi_{i-1/2, j±1/2}) / dtheta with Phi_{1/2} = phi_N, Phi_{nt+1/2} = phi_S.
            dth_e, dth_w = if i == 1
                x_ip = x[_lin_idx(2, j, nt)]
                x_ipp = x[_lin_idx(2, jp, nt)]
                x_ipm = x[_lin_idx(2, jm, nt)]
                (
                    (FT(0.25) * (x_ij + x_ip + x_ijp + x_ipp) - phi_N) * inv_dth,
                    (FT(0.25) * (x_ij + x_ip + x_ijm + x_ipm) - phi_N) * inv_dth,
                )
            elseif i == nt
                x_im = x[_lin_idx(nt - 1, j, nt)]
                x_imp = x[_lin_idx(nt - 1, jp, nt)]
                x_imm = x[_lin_idx(nt - 1, jm, nt)]
                (
                    (phi_S - FT(0.25) * (x_im + x_ij + x_imp + x_ijp)) * inv_dth,
                    (phi_S - FT(0.25) * (x_im + x_ij + x_imm + x_ijm)) * inv_dth,
                )
            else
                x_im = x[_lin_idx(i - 1, j, nt)]
                x_imp = x[_lin_idx(i - 1, jp, nt)]
                x_imm = x[_lin_idx(i - 1, jm, nt)]
                x_ip = x[_lin_idx(i + 1, j, nt)]
                x_ipp = x[_lin_idx(i + 1, jp, nt)]
                x_ipm = x[_lin_idx(i + 1, jm, nt)]
                (
                    (x_ip - x_im + x_ipp - x_imp) * inv_4dth,
                    (x_ip - x_im + x_ipm - x_imm) * inv_4dth,
                )
            end

            s_i = c.sin_th[i]
            F_ph_hi = -c.s_tp_ph[i, j] * dth_e + (c.s_pp_ph[i, j] / s_i) * (x_ijp - x_ij) * inv_dph
            F_ph_lo = -c.s_tp_ph[i, jm] * dth_w + (c.s_pp_ph[i, jm] / s_i) * (x_ij - x_ijm) * inv_dph

            div_val = (inv_r2 / s_i) * ((F_th_hi - F_th_lo) * inv_dth + (F_ph_hi - F_ph_lo) * inv_dph)
            out[idx] = div_val - gauge_shift
        end
    end
    return nothing
end

@inline function _vec_dot(a::Vector{FT}, b::Vector{FT}) where {FT}
    s = zero(FT)
    @inbounds for k in eachindex(a)
        s = @_fma(a[k], b[k], s)
    end
    return s
end

@inline function _apply_jacobi_precond!(dst::Vector{FT}, src::Vector{FT}, inv_diag::Matrix{FT}, nt::Int, np::Int) where {FT}
    @inbounds for j in 1:np, i in 1:nt
        k = _lin_idx(i, j, nt)
        dst[k] = inv_diag[i, j] * src[k]
    end
    return nothing
end

function _compute_iono_efield!(c::IonosphereCoupler{FT}) where {FT}
    nt = c.n_theta
    np = c.n_phi
    inv_r = one(FT) / c.r_iono
    inv_2dth = FT(0.5) / c.dtheta
    inv_2dph = FT(0.5) / c.dphi
    @inbounds for j in 1:np
        jm = j == 1 ? np : (j - 1)
        jp = j == np ? 1 : (j + 1)
        for i in 1:nt
            if !c.active[i, j]
                c.E_theta[i, j] = zero(FT)
                c.E_phi[i, j] = zero(FT)
            else
                dph_dth = if i == 1
                    (c.Phi[2, j] - c.Phi[1, j]) / c.dtheta
                elseif i == nt
                    (c.Phi[nt, j] - c.Phi[nt - 1, j]) / c.dtheta
                else
                    (c.Phi[i + 1, j] - c.Phi[i - 1, j]) * inv_2dth
                end
                dph_dph = (c.Phi[i, jp] - c.Phi[i, jm]) * inv_2dph
                c.E_theta[i, j] = -inv_r * dph_dth
                c.E_phi[i, j] = -(inv_r / c.sin_th[i]) * dph_dph
            end
        end
    end
    return nothing
end

"""
    solve_ionosphere_potential!(c::IonosphereCoupler{FT}, Jr::AbstractMatrix{FT} = c.h_Jr) -> (iters, rel_res)

Solve the 2D spherical height-integrated ionospheric potential equation
`∇_⊥ ⋅ (Σ ⋅ ∇_⊥ Φ) = J_r` in-place into `c.Phi` (and update `c.E_theta`, `c.E_phi`) using
pre-allocated matrix-free Jacobi-preconditioned BiCGSTAB (`0 B` CPU heap allocations).
"""
function solve_ionosphere_potential!(
        c::IonosphereCoupler{FT}, Jr::AbstractMatrix{FT} = c.h_Jr
    ) where {FT <: AbstractFloat}
    nt, np = c.n_theta, c.n_phi
    n = nt * np

    # Copy RHS into flat vector; enforce zero global mean in full-sphere Neumann mode
    mean_rhs = zero(FT)
    if !c.dirichlet_equator
        s_m = zero(FT)
        @inbounds for j in 1:np, i in 1:nt
            s_m += c.area_weight[i] * Jr[i, j]
        end
        mean_rhs = s_m / c.total_area
    end
    @inbounds for j in 1:np, i in 1:nt
        k = _lin_idx(i, j, nt)
        c.rhs_v[k] = c.active[i, j] ? (Jr[i, j] - mean_rhs) : zero(FT)
        c.x_v[k] = c.active[i, j] ? c.Phi[i, j] : zero(FT)
    end

    rhs_norm = sqrt(_vec_dot(c.rhs_v, c.rhs_v))
    if rhs_norm <= FT(1.0e-30)
        fill!(c.Phi, zero(FT))
        fill!(c.E_theta, zero(FT))
        fill!(c.E_phi, zero(FT))
        c.last_iters = 0
        c.last_rel_res = zero(FT)
        return 0, zero(FT)
    end

    # Initial residual r = b - A * x
    _apply_iono_op!(c.v_v, c.x_v, c)
    @inbounds for k in 1:n
        rk = c.rhs_v[k] - c.v_v[k]
        c.r_v[k] = rk
        c.r0_v[k] = rk
        c.p_v[k] = zero(FT)
        c.v_v[k] = zero(FT)
    end

    rel_res = sqrt(_vec_dot(c.r_v, c.r_v)) / rhs_norm
    if rel_res <= c.tol
        @inbounds for j in 1:np, i in 1:nt
            c.Phi[i, j] = c.x_v[_lin_idx(i, j, nt)]
        end
        _compute_iono_efield!(c)
        c.last_iters = 0
        c.last_rel_res = rel_res
        return 0, rel_res
    end

    rho_old = one(FT)
    alpha = one(FT)
    omega = one(FT)
    iters = 0
    fresh_shadow = true
    r0_norm = sqrt(_vec_dot(c.r0_v, c.r0_v))

    for it in 1:(c.max_iter)
        iters = it
        rho_new = _vec_dot(c.r0_v, c.r_v)
        r_norm = sqrt(_vec_dot(c.r_v, c.r_v))
        if abs(rho_new) <= FT(1.0e-8) * r0_norm * r_norm
            # Refresh shadow residual r0 = r to avoid BiCGSTAB stagnation on stiff polar/Hall matrices
            @inbounds for k in 1:n
                rk = c.r_v[k]
                c.r0_v[k] = rk
                c.p_v[k] = rk
            end
            r0_norm = r_norm
            rho_new = r_norm * r_norm
            rho_new <= FT(1.0e-30) && break
            fresh_shadow = true
        end
        if fresh_shadow
            @inbounds for k in 1:n
                c.p_v[k] = c.r_v[k]
            end
            fresh_shadow = false
        else
            beta = (rho_new / rho_old) * (alpha / omega)
            @inbounds for k in 1:n
                c.p_v[k] = c.r_v[k] + beta * (c.p_v[k] - omega * c.v_v[k])
            end
        end

        _apply_jacobi_precond!(c.y_v, c.p_v, c.inv_diag, nt, np)
        _apply_iono_op!(c.v_v, c.y_v, c)
        denom = _vec_dot(c.r0_v, c.v_v)
        if abs(denom) <= FT(1.0e-30)
            fresh_shadow = true
            @inbounds for k in 1:n
                c.r0_v[k] = c.r_v[k]
            end
            r0_norm = r_norm
            continue
        end
        alpha = rho_new / denom

        @inbounds for k in 1:n
            c.s_v[k] = c.r_v[k] - alpha * c.v_v[k]
        end
        s_norm = sqrt(_vec_dot(c.s_v, c.s_v))
        if s_norm / rhs_norm <= c.tol
            @inbounds for k in 1:n
                c.x_v[k] += alpha * c.y_v[k]
            end
            rel_res = s_norm / rhs_norm
            break
        end

        _apply_jacobi_precond!(c.z_v, c.s_v, c.inv_diag, nt, np)
        _apply_iono_op!(c.t_v, c.z_v, c)
        tt = _vec_dot(c.t_v, c.t_v)
        abs(tt) <= FT(1.0e-30) && break
        omega = _vec_dot(c.t_v, c.s_v) / tt

        @inbounds for k in 1:n
            c.x_v[k] += alpha * c.y_v[k] + omega * c.z_v[k]
            c.r_v[k] = c.s_v[k] - omega * c.t_v[k]
        end
        rel_res = sqrt(_vec_dot(c.r_v, c.r_v)) / rhs_norm
        rho_old = rho_new
        rel_res <= c.tol && break
        if abs(omega) <= FT(1.0e-14)
            @inbounds for k in 1:n
                c.r0_v[k] = c.r_v[k]
            end
            r0_norm = rel_res * rhs_norm
            fresh_shadow = true
            omega = one(FT)
        end
    end

    # Remove residual mean drift in full-sphere Neumann mode
    phi_mean = zero(FT)
    if !c.dirichlet_equator
        sm = zero(FT)
        @inbounds for j in 1:np, i in 1:nt
            sm += c.area_weight[i] * c.x_v[_lin_idx(i, j, nt)]
        end
        phi_mean = sm / c.total_area
    end
    @inbounds for j in 1:np, i in 1:nt
        c.Phi[i, j] = c.active[i, j] ? (c.x_v[_lin_idx(i, j, nt)] - phi_mean) : zero(FT)
    end
    _compute_iono_efield!(c)
    c.last_iters = iters
    c.last_rel_res = rel_res
    return iters, rel_res
end

# ------------------------------------------------------------------------------
# Sampling J_parallel on R_sample (CPU + KA/CUDA scalar-free)
# ------------------------------------------------------------------------------
@inline function _curl_B_at_cell(B_arr, ix::Int, iy::Int, iz::Int, inv_2dx::FT, inv_mu0::FT) where {FT}
    @inbounds begin
        dBz_dy = (B_arr[ix, iy + 1, iz, 3] - B_arr[ix, iy - 1, iz, 3]) * inv_2dx
        dBy_dz = (B_arr[ix, iy, iz + 1, 2] - B_arr[ix, iy, iz - 1, 2]) * inv_2dx
        dBx_dz = (B_arr[ix, iy, iz + 1, 1] - B_arr[ix, iy, iz - 1, 1]) * inv_2dx
        dBz_dx = (B_arr[ix + 1, iy, iz, 3] - B_arr[ix - 1, iy, iz, 3]) * inv_2dx
        dBy_dx = (B_arr[ix + 1, iy, iz, 2] - B_arr[ix - 1, iy, iz, 2]) * inv_2dx
        dBx_dy = (B_arr[ix, iy + 1, iz, 1] - B_arr[ix, iy - 1, iz, 1]) * inv_2dx
        return SVector{3, FT}(
            inv_mu0 * (dBz_dy - dBy_dz),
            inv_mu0 * (dBx_dz - dBz_dx),
            inv_mu0 * (dBy_dx - dBx_dy),
        )
    end
end

@inline function _sample_Jr_point(
        i::Int, j::Int,
        B_arr, dip::DipoleField{FT}, grid::UniformGrid{3, FT},
        dtheta::FT, dphi::FT, r_iono::FT, r_sample::FT, center::SVector{3, FT},
        R_dip::SMatrix{3, 3, FT, 9}, dip_sign::FT, inv_mu0::FT,
    ) where {FT}
    th_i = (FT(i) - FT(0.5)) * dtheta
    ph = (FT(j) - FT(0.5)) * dphi
    sin_i = sin(th_i)
    cos_i = cos(th_i)
    ratio = r_sample / r_iono
    sin_s_sq = ratio * sin_i * sin_i
    if sin_s_sq >= one(FT)
        return zero(FT)
    end
    sin_s = sqrt(sin_s_sq)
    cos_s = copysign(sqrt(max(one(FT) - sin_s_sq, zero(FT))), cos_i)

    r_dip_unit = SVector{3, FT}(sin_s * cos(ph), sin_s * sin(ph), cos_s)
    r_lab = R_dip * r_dip_unit
    xs = center[1] + r_sample * r_lab[1]
    ys = center[2] + r_sample * r_lab[2]
    zs = center[3] + r_sample * r_lab[3]

    dx = grid.dx
    ox, oy, oz = grid.origin[1], grid.origin[2], grid.origin[3]
    Nx, Ny, Nz = grid.N[1], grid.N[2], grid.N[3]
    # Half-open rank ownership [origin, origin + N*dx) guarantees exact single-rank ownership under MPI
    if !(ox <= xs < ox + FT(Nx) * dx && oy <= ys < oy + FT(Ny) * dx && oz <= zs < oz + FT(Nz) * dx)
        return zero(FT)
    end

    h = grid.halo
    inv_dx = one(FT) / dx
    inv_2dx = FT(0.5) * inv_dx
    fx = (xs - ox) * inv_dx + FT(0.5)
    fy = (ys - oy) * inv_dx + FT(0.5)
    fz = (zs - oz) * inv_dx + FT(0.5)
    ix0 = floor(Int, fx)
    iy0 = floor(Int, fy)
    iz0 = floor(Int, fz)
    wx = fx - FT(ix0)
    wy = fy - FT(iy0)
    wz = fz - FT(iz0)

    gx = h + ix0
    gy = h + iy0
    gz = h + iz0
    # Guard stencil bounds (gx-1 >= 1 and gx+2 <= N_tot)
    if gx < 2 || gy < 2 || gz < 2 ||
            gx + 2 > grid.N_tot[1] || gy + 2 > grid.N_tot[2] || gz + 2 > grid.N_tot[3]
        return zero(FT)
    end

    J000 = _curl_B_at_cell(B_arr, gx, gy, gz, inv_2dx, inv_mu0)
    J100 = _curl_B_at_cell(B_arr, gx + 1, gy, gz, inv_2dx, inv_mu0)
    J010 = _curl_B_at_cell(B_arr, gx, gy + 1, gz, inv_2dx, inv_mu0)
    J110 = _curl_B_at_cell(B_arr, gx + 1, gy + 1, gz, inv_2dx, inv_mu0)
    J001 = _curl_B_at_cell(B_arr, gx, gy, gz + 1, inv_2dx, inv_mu0)
    J101 = _curl_B_at_cell(B_arr, gx + 1, gy, gz + 1, inv_2dx, inv_mu0)
    J011 = _curl_B_at_cell(B_arr, gx, gy + 1, gz + 1, inv_2dx, inv_mu0)
    J111 = _curl_B_at_cell(B_arr, gx + 1, gy + 1, gz + 1, inv_2dx, inv_mu0)

    c00 = J000 * (one(FT) - wx) + J100 * wx
    c10 = J010 * (one(FT) - wx) + J110 * wx
    c01 = J001 * (one(FT) - wx) + J101 * wx
    c11 = J011 * (one(FT) - wx) + J111 * wx
    c0 = c00 * (one(FT) - wy) + c10 * wy
    c1 = c01 * (one(FT) - wy) + c11 * wy
    J_vec = c0 * (one(FT) - wz) + c1 * wz

    B0_s = evaluate_B0(dip, SVector{3, FT}(xs, ys, zs), Val(3))
    b0_norm = sqrt(B0_s[1]^2 + B0_s[2]^2 + B0_s[3]^2)
    b0_norm > FT(1.0e-30) || return zero(FT)
    J_par_s = (J_vec[1] * B0_s[1] + J_vec[2] * B0_s[2] + J_vec[3] * B0_s[3]) / b0_norm

    # Flux-tube mapping B_I / B_s = (r_s / r_I)^3 * sqrt((1 + 3 cos^2 th_I) / (1 + 3 cos^2 th_s))
    # multiplied by (b̂_0 ⋅ r̂) = dip_sign * 2 cos(th_I) / sqrt(1 + 3 cos^2 th_I)
    b_scale_sinI = dip_sign * (ratio * ratio * ratio) * (FT(2) * cos_i) / sqrt(one(FT) + FT(3) * cos_s * cos_s)
    return J_par_s * b_scale_sinI
end

@kernel function _sample_Jr_kernel!(
        d_Jr, @Const(B_arr), dip::DipoleField{FT}, grid::UniformGrid{3, FT},
        dtheta::FT, dphi::FT, r_iono::FT, r_sample::FT, center::SVector{3, FT},
        R_dip::SMatrix{3, 3, FT, 9}, dip_sign::FT, inv_mu0::FT,
    ) where {FT}
    i, j = @index(Global, NTuple)
    @inbounds d_Jr[i, j] = _sample_Jr_point(
        i, j, B_arr, dip, grid, dtheta, dphi, r_iono, r_sample, center, R_dip, dip_sign, inv_mu0,
    )
end

# ------------------------------------------------------------------------------
# Map ionospheric (E_theta, E_phi) -> inner-shell ExB0 / |B0|^2 convection velocity
# ------------------------------------------------------------------------------
@inline function _bilinear_iono(arr::Matrix{FT}, th::FT, ph::FT, dtheta::FT, dphi::FT, nt::Int, np::Int) where {FT}
    fi = th / dtheta + FT(0.5)
    fj = mod(ph, FT(2 * pi)) / dphi + FT(0.5)
    i0 = clamp(floor(Int, fi), 1, nt - 1)
    wi = clamp(fi - FT(i0), zero(FT), one(FT))
    j0_raw = floor(Int, fj)
    wj = fj - FT(j0_raw)
    j0 = mod1(j0_raw, np)
    j1 = j0 == np ? 1 : (j0 + 1)
    @inbounds begin
        v00 = arr[i0, j0]
        v10 = arr[i0 + 1, j0]
        v01 = arr[i0, j1]
        v11 = arr[i0 + 1, j1]
        return (v00 * (one(FT) - wi) + v10 * wi) * (one(FT) - wj) +
            (v01 * (one(FT) - wi) + v11 * wi) * wj
    end
end

@inline function _corotation_velocity(pos::SVector{3, FT}, c::IonosphereCoupler{FT}) where {FT}
    dr = pos - c.center
    om = c.omega_corot
    u_cor = SVector{3, FT}(
        om[2] * dr[3] - om[3] * dr[2],
        om[3] * dr[1] - om[1] * dr[3],
        om[1] * dr[2] - om[2] * dr[1],
    )
    um = sqrt(u_cor[1]^2 + u_cor[2]^2 + u_cor[3]^2)
    return um > c.u_max ? (u_cor * (c.u_max / um)) : u_cor
end

@inline function _map_convection_velocity(
        pos::SVector{3, FT}, c::IonosphereCoupler{FT}, dip::DipoleField{FT}
    ) where {FT}
    dr_lab = pos - c.center
    r = sqrt(dr_lab[1]^2 + dr_lab[2]^2 + dr_lab[3]^2)
    r > FT(1.0e-12) || return zero(SVector{3, FT})

    # Corotation velocity Ω_planet × (r - c) in lab frame
    om = c.omega_corot
    u_cor_x = om[2] * dr_lab[3] - om[3] * dr_lab[2]
    u_cor_y = om[3] * dr_lab[1] - om[1] * dr_lab[3]
    u_cor_z = om[1] * dr_lab[2] - om[2] * dr_lab[1]

    # Transform displacement into dipole-aligned frame
    dr_dip = transpose(c.R_dip) * dr_lab
    rx, ry, rz = dr_dip[1], dr_dip[2], dr_dip[3]

    cos_th = clamp(rz / r, -one(FT), one(FT))
    sin_th = sqrt(max(one(FT) - cos_th * cos_th, zero(FT)))
    if sin_th <= FT(1.0e-8)
        u_mag = sqrt(u_cor_x^2 + u_cor_y^2 + u_cor_z^2)
        return u_mag > c.u_max ?
            SVector{3, FT}(u_cor_x * (c.u_max / u_mag), u_cor_y * (c.u_max / u_mag), u_cor_z * (c.u_max / u_mag)) :
            SVector{3, FT}(u_cor_x, u_cor_y, u_cor_z)
    end
    ph = atan(ry, rx)

    # Dipole mapping: sin^2(th_I) = (r_iono / r) * sin^2(th)
    ratio_in = c.r_iono / max(r, c.r_iono)
    sin_i_sq = ratio_in * sin_th * sin_th
    if c.dirichlet_equator && sin_i_sq >= (c.r_iono / c.r_inner)
        u_mag = sqrt(u_cor_x^2 + u_cor_y^2 + u_cor_z^2)
        return u_mag > c.u_max ?
            SVector{3, FT}(u_cor_x * (c.u_max / u_mag), u_cor_y * (c.u_max / u_mag), u_cor_z * (c.u_max / u_mag)) :
            SVector{3, FT}(u_cor_x, u_cor_y, u_cor_z)
    end
    sin_i = sqrt(min(sin_i_sq, one(FT)))
    cos_i = copysign(sqrt(max(one(FT) - sin_i * sin_i, FT(1.0e-12))), cos_th)
    th_i = acos(clamp(cos_i, -one(FT), one(FT)))

    E_th_i = _bilinear_iono(c.E_theta, th_i, ph, c.dtheta, c.dphi, c.n_theta, c.n_phi)
    E_ph_i = _bilinear_iono(c.E_phi, th_i, ph, c.dtheta, c.dphi, c.n_theta, c.n_phi)

    # Dipole mapping Jacobian along equipotential field lines (sin(th_I) = sqrt(r_iono / r) * sin(th)):
    s_ratio = ratio_in * sqrt(ratio_in)
    E_ph_m = s_ratio * E_ph_i
    E_th_m = s_ratio * (cos_th / cos_i) * E_th_i

    B0 = evaluate_B0(dip, pos, Val(3))
    b0_sq = B0[1]^2 + B0[2]^2 + B0[3]^2
    if b0_sq <= FT(1.0e-30)
        u_mag = sqrt(u_cor_x^2 + u_cor_y^2 + u_cor_z^2)
        return u_mag > c.u_max ?
            SVector{3, FT}(u_cor_x * (c.u_max / u_mag), u_cor_y * (c.u_max / u_mag), u_cor_z * (c.u_max / u_mag)) :
            SVector{3, FT}(u_cor_x, u_cor_y, u_cor_z)
    end

    cos_ph = rx / (r * sin_th)
    sin_ph = ry / (r * sin_th)
    e_r = c.R_dip * SVector{3, FT}(sin_th * cos_ph, sin_th * sin_ph, cos_th)
    e_th = c.R_dip * SVector{3, FT}(cos_th * cos_ph, cos_th * sin_ph, -sin_th)
    e_ph = c.R_dip * SVector{3, FT}(-sin_ph, cos_ph, zero(FT))

    B0_r = B0[1] * e_r[1] + B0[2] * e_r[2] + B0[3] * e_r[3]
    B0_th = B0[1] * e_th[1] + B0[2] * e_th[2] + B0[3] * e_th[3]
    E_r_m = abs(B0_r) > FT(1.0e-12) * sqrt(b0_sq) ? -(E_th_m * B0_th / B0_r) : zero(FT)

    E_vec = E_r_m * e_r + E_th_m * e_th + E_ph_m * e_ph
    # u_wall = (E × B0) / |B0|^2 + Ω_corot × (r - c)
    inv_b0_sq = one(FT) / b0_sq
    u_x = (E_vec[2] * B0[3] - E_vec[3] * B0[2]) * inv_b0_sq + u_cor_x
    u_y = (E_vec[3] * B0[1] - E_vec[1] * B0[3]) * inv_b0_sq + u_cor_y
    u_z = (E_vec[1] * B0[2] - E_vec[2] * B0[1]) * inv_b0_sq + u_cor_z

    u_mag = sqrt(u_x * u_x + u_y * u_y + u_z * u_z)
    if u_mag > c.u_max
        fac = c.u_max / u_mag
        return SVector{3, FT}(u_x * fac, u_y * fac, u_z * fac)
    end
    return SVector{3, FT}(u_x, u_y, u_z)
end

"""
    update_ionosphere!(c, B_arr, dip, obs, grid, inv_mu0, comm, backend; use_ka=false)

Execute one magnetosphere–ionosphere coupling cycle:
1. Sample `J_∥` on `r_sample` and map `J_r` to the dipole-aligned ionosphere grid (`CPU` or `KA`/`CUDA`).
2. Globally reduce `J_r` across MPI ranks (`global_reduce!`).
3. Update dynamic auroral Pedersen/Hall conductances (when `aurora_P > 0` or `aurora_H > 0`)
   and solve `∇_⊥ ⋅ (Σ ⋅ ∇_⊥ Φ) = J_r` via [`solve_ionosphere_potential!`](@ref).
4. Map `u_wall = (E × B₀) / |B₀|² + Ω_corot × (r - c)` onto `:magnetosphere_inner` `wall_u` buffers.
"""
function update_ionosphere!(
        c::IonosphereCoupler{FT},
        B_arr::AbstractArray{FT},
        dip::DipoleField{FT},
        obs::ObstacleBundle{3, 3, FT},
        grid::UniformGrid{3, FT},
        inv_mu0::FT,
        comm,
        backend;
        use_ka::Bool = false,
    ) where {FT <: AbstractFloat}
    nt, np = c.n_theta, c.n_phi
    if !use_ka && backend isa CPU && B_arr isa Array
        @inbounds for j in 1:np, i in 1:nt
            c.h_Jr[i, j] = _sample_Jr_point(
                i, j, B_arr, dip, grid, c.dtheta, c.dphi, c.r_iono, c.r_sample, c.center,
                c.R_dip, c.dip_sign, inv_mu0,
            )
        end
    else
        k = _sample_Jr_kernel!(backend)
        k(
            c.d_Jr, B_arr, dip, grid, c.dtheta, c.dphi, c.r_iono, c.r_sample, c.center,
            c.R_dip, c.dip_sign, inv_mu0;
            ndrange = (nt, np),
        )
        synchronize(backend)
        if !(backend isa CPU)
            copyto!(c.h_Jr, c.d_Jr)
        end
    end

    global_reduce!(c.h_Jr, +, comm)
    _update_auroral_conductance!(c)
    solve_ionosphere_potential!(c, c.h_Jr)

    # Update inner-shell reservoir wall_u on links_f and solid_bmap
    n_links = length(c.h_links_hydro_kind)
    @inbounds for l in 1:n_links
        if c.h_links_hydro_kind[l] == HYDRO_RESERVOIR
            pos = SVector{3, FT}(c.h_links_cut_pos[l, 1], c.h_links_cut_pos[l, 2], c.h_links_cut_pos[l, 3])
            u_c = _map_convection_velocity(pos, c, dip)
            c.h_links_wall_u[l, 1] = u_c[1]
            c.h_links_wall_u[l, 2] = u_c[2]
            c.h_links_wall_u[l, 3] = u_c[3]
        end
    end
    n_s = length(c.h_smap_hydro_kind)
    @inbounds for idx in 1:n_s
        if c.h_smap_hydro_kind[idx] == HYDRO_RESERVOIR
            pos = SVector{3, FT}(c.h_smap_pos[idx, 1], c.h_smap_pos[idx, 2], c.h_smap_pos[idx, 3])
            u_c = _map_convection_velocity(pos, c, dip)
            c.h_smap_wall_u[idx, 1] = u_c[1]
            c.h_smap_wall_u[idx, 2] = u_c[2]
            c.h_smap_wall_u[idx, 3] = u_c[3]
        end
    end

    if !(backend isa CPU)
        n_links > 0 && copyto!(obs.links_f.wall_u, c.h_links_wall_u)
        n_s > 0 && copyto!(obs.solid_bmap.wall_u, c.h_smap_wall_u)
    end
    return nothing
end

function reset_ionosphere!(
        c::IonosphereCoupler{FT},
        obs::ObstacleBundle{3, 3, FT},
        backend,
    ) where {FT <: AbstractFloat}
    fill!(c.h_Jr, zero(FT))
    fill!(c.Phi, zero(FT))
    fill!(c.E_theta, zero(FT))
    fill!(c.E_phi, zero(FT))
    fill!(c.x_v, zero(FT))
    c.last_iters = 0
    c.last_rel_res = zero(FT)
    if c.aurora_P > zero(FT) || c.aurora_H > zero(FT)
        copyto!(c.s_tt_th, c.s_tt_th_base)
        copyto!(c.s_tp_th, c.s_tp_th_base)
        copyto!(c.s_tp_ph, c.s_tp_ph_base)
        copyto!(c.s_pp_ph, c.s_pp_ph_base)
        _update_auroral_conductance!(c)
    end
    if !(backend isa CPU)
        fill!(c.d_Jr, zero(FT))
    end
    n_links = length(c.h_links_hydro_kind)
    @inbounds for l in 1:n_links
        if c.h_links_hydro_kind[l] == HYDRO_RESERVOIR
            pos = SVector{3, FT}(c.h_links_cut_pos[l, 1], c.h_links_cut_pos[l, 2], c.h_links_cut_pos[l, 3])
            u_c = _corotation_velocity(pos, c)
            c.h_links_wall_u[l, 1] = u_c[1]
            c.h_links_wall_u[l, 2] = u_c[2]
            c.h_links_wall_u[l, 3] = u_c[3]
        end
    end
    n_s = length(c.h_smap_hydro_kind)
    @inbounds for idx in 1:n_s
        if c.h_smap_hydro_kind[idx] == HYDRO_RESERVOIR
            pos = SVector{3, FT}(c.h_smap_pos[idx, 1], c.h_smap_pos[idx, 2], c.h_smap_pos[idx, 3])
            u_c = _corotation_velocity(pos, c)
            c.h_smap_wall_u[idx, 1] = u_c[1]
            c.h_smap_wall_u[idx, 2] = u_c[2]
            c.h_smap_wall_u[idx, 3] = u_c[3]
        end
    end
    if !(backend isa CPU)
        n_links > 0 && copyto!(obs.links_f.wall_u, c.h_links_wall_u)
        n_s > 0 && copyto!(obs.solid_bmap.wall_u, c.h_smap_wall_u)
    end
    return nothing
end

"""
    compute_cross_polar_cap_potential(c::IonosphereCoupler{FT}) -> NamedTuple{(:north, :south), Tuple{FT, FT}}
    compute_cross_polar_cap_potential(sim) -> NamedTuple{(:north, :south), Tuple{FT, FT}}

Compute the northern and southern cross-polar-cap potential drops
`Φ_max - Φ_min` across active cells in each hemisphere.
"""
function compute_cross_polar_cap_potential(c::IonosphereCoupler{FT}) where {FT <: AbstractFloat}
    nt_half = c.n_theta ÷ 2
    n_min, n_max = FT(Inf), FT(-Inf)
    s_min, s_max = FT(Inf), FT(-Inf)
    @inbounds for j in 1:(c.n_phi)
        for i in 1:nt_half
            if c.active[i, j]
                v = c.Phi[i, j]
                n_min = min(n_min, v)
                n_max = max(n_max, v)
            end
        end
        for i in (nt_half + 1):(c.n_theta)
            if c.active[i, j]
                v = c.Phi[i, j]
                s_min = min(s_min, v)
                s_max = max(s_max, v)
            end
        end
    end
    north = isfinite(n_max) ? (n_max - n_min) : zero(FT)
    south = isfinite(s_max) ? (s_max - s_min) : zero(FT)
    return (north = north, south = south)
end

end # module Ionosphere
