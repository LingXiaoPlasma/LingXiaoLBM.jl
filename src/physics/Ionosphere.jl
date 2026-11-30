module Ionosphere

using KernelAbstractions: @Const, @index, @kernel, CPU, KernelAbstractions
using ..BackendServices: _launch_ka, _sync_cpu_ka!
using IonosphereElectrodynamics:
    IonosphereElectrodynamics,
    AbstractConductanceModel,
    AuroralConductance,
    CustomConductance,
    DipoleFrame,
    IonosphereConfig,
    IonosphereFieldView,
    IonosphereSolver,
    MoenBrekkeEUVConductance,
    SolarEUVConductance,
    UniformConductance,
    cross_polar_cap_potential,
    dipole_fac_sample_point,
    eval_ionosphere_E,
    eval_ionosphere_u_exb,
    ionosphere_field_view,
    reset_ionosphere!,
    solve_ionosphere!
using StaticArrays: SVector
using ..Bouzidi: HYDRO_RESERVOIR, ObstacleBundle
using ..DistributedDomain: global_reduce!
using ..FieldSplitting: DipoleField, evaluate_B0
using ..Grids: UniformGrid, cell_coord

export AbstractConductanceModel,
    UniformConductance,
    SolarEUVConductance,
    MoenBrekkeEUVConductance,
    AuroralConductance,
    CustomConductance,
    IonosphereConfig,
    IonosphereSolver,
    IonosphereCoupler,
    build_ionosphere_coupler,
    update_ionosphere!,
    solve_ionosphere!,
    reset_ionosphere!,
    ionosphere_field_view,
    eval_ionosphere_E,
    eval_ionosphere_u_exb,
    cross_polar_cap_potential

"""
    IonosphereCoupler{FT, C, DevMat}

LBM adapter owning an [`IonosphereElectrodynamics.IonosphereSolver`](@ref) and pre-allocated
host/device staging buffers for zero-allocation 3D magnetosphere–ionosphere coupling.
"""
mutable struct IonosphereCoupler{
        FT <: AbstractFloat,
        C <: AbstractConductanceModel,
        DevMat <: AbstractMatrix{FT},
    }
    solver::IonosphereSolver{FT, C}
    r_inner::FT
    r_sample::FT
    couple_every::Int
    u_max::FT

    d_Jr::DevMat

    h_links_f_wall_u::Matrix{FT}
    h_links_f_hydro_kind::Vector{Int}
    h_links_f_cut_pos::Matrix{FT}

    h_links_m_wall_u::Matrix{FT}
    h_links_m_hydro_kind::Vector{Int}
    h_links_m_cut_pos::Matrix{FT}

    h_smap_wall_u::Matrix{FT}
    h_smap_hydro_kind::Vector{Int}
    h_smap_pos::Matrix{FT}
end

"""
    build_ionosphere_coupler(
        cfg::IonosphereConfig,
        obs::Union{Nothing, ObstacleBundle},
        grid::Union{Nothing, UniformGrid{3}},
        backend;
        r_inner::Real = 1.0,
        center::NTuple{3, Real} = (0.0, 0.0, 0.0),
        dipole_moment::NTuple{3, Real} = (0.0, 0.0, -1.0),
        FT::Type{<:AbstractFloat} = Float64,
    ) -> IonosphereCoupler

Construct a pre-allocated [`IonosphereCoupler`](@ref) backed by
[`IonosphereElectrodynamics.IonosphereSolver`](@ref) for a coupled 3D `Simulation` or a
standalone test (`obs = nothing, grid = nothing`).
"""
function build_ionosphere_coupler(
        cfg::IonosphereConfig,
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
    r_io = cfg.r_iono === nothing ? (FT(0.5) * r_in) : FT(cfg.r_iono)
    r_io <= r_in || throw(ArgumentError("r_iono ($r_io) must be <= R_inner ($r_in)"))
    dx_val = grid === nothing ? FT(0.1) : FT(grid.dx)
    r_sa = cfg.r_fac === nothing ? (r_in + FT(2.5) * dx_val) : FT(cfg.r_fac)
    r_sa > r_in || throw(ArgumentError("r_fac ($r_sa) must be > R_inner ($r_in)"))

    lat_deg = cfg.lat_boundary_deg !== nothing ? cfg.lat_boundary_deg :
        (r_io < r_in ? (FT(90) - rad2deg(asin(sqrt(r_io / r_in)))) : FT(20))

    solver = IonosphereSolver(
        cfg;
        r_iono = r_io,
        dipole_moment = dipole_moment,
        center = center,
        lat_boundary_deg = lat_deg,
        FT = FT,
    )

    nt = solver.n_theta
    np = solver.n_phi
    d_Jr = backend isa CPU ? solver.jr_outward : KernelAbstractions.zeros(backend, FT, nt, np)

    if obs !== nothing && grid !== nothing
        links_f = obs.links_f
        smap = obs.solid_bmap
        h_links_f_wall_u = backend isa CPU ? (links_f.wall_u::Matrix{FT}) : Array(links_f.wall_u)
        h_links_f_hydro_kind = backend isa CPU ? (links_f.hydro_kind::Vector{Int}) : Array(links_f.hydro_kind)
        h_links_f_cut_pos = backend isa CPU ? (links_f.cut_pos::Matrix{FT}) : Array(links_f.cut_pos)

        if obs.links_m !== nothing
            links_m = obs.links_m
            h_links_m_wall_u = backend isa CPU ? (links_m.wall_u::Matrix{FT}) : Array(links_m.wall_u)
            h_links_m_hydro_kind = backend isa CPU ? (links_m.hydro_kind::Vector{Int}) : Array(links_m.hydro_kind)
            h_links_m_cut_pos = backend isa CPU ? (links_m.cut_pos::Matrix{FT}) : Array(links_m.cut_pos)
        else
            h_links_m_wall_u = zeros(FT, 0, 3)
            h_links_m_hydro_kind = Int[]
            h_links_m_cut_pos = zeros(FT, 0, 3)
        end

        h_smap_wall_u = backend isa CPU ? (smap.wall_u::Matrix{FT}) : Array(smap.wall_u)
        h_smap_hydro_kind = backend isa CPU ? (smap.hydro_kind::Vector{Int}) : Array(smap.hydro_kind)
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
        h_links_f_wall_u = zeros(FT, 0, 3)
        h_links_f_hydro_kind = Int[]
        h_links_f_cut_pos = zeros(FT, 0, 3)
        h_links_m_wall_u = zeros(FT, 0, 3)
        h_links_m_hydro_kind = Int[]
        h_links_m_cut_pos = zeros(FT, 0, 3)
        h_smap_wall_u = zeros(FT, 0, 3)
        h_smap_hydro_kind = Int[]
        h_smap_pos = zeros(FT, 0, 3)
    end

    return IonosphereCoupler{FT, typeof(solver.config.conductance), typeof(d_Jr)}(
        solver,
        r_in,
        r_sa,
        cfg.couple_every,
        FT(cfg.u_max),
        d_Jr,
        h_links_f_wall_u,
        h_links_f_hydro_kind,
        h_links_f_cut_pos,
        h_links_m_wall_u,
        h_links_m_hydro_kind,
        h_links_m_cut_pos,
        h_smap_wall_u,
        h_smap_hydro_kind,
        h_smap_pos,
    )
end

# ------------------------------------------------------------------------------
# Total-B FAC Sampling on r_sample (CPU + KA/CUDA scalar-free)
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

@inline function _B1_at_cell(B_arr, ix::Int, iy::Int, iz::Int, ::Type{FT}) where {FT}
    @inbounds return SVector{3, FT}(B_arr[ix, iy, iz, 1], B_arr[ix, iy, iz, 2], B_arr[ix, iy, iz, 3])
end

@inline function _sample_Jr_point(
        i::Int, j::Int,
        B_arr, dip::DipoleField{FT}, grid::UniformGrid{3, FT},
        frame::DipoleFrame{FT}, dtheta::FT, dphi::FT, r_sample::FT, inv_mu0::FT,
    ) where {FT}
    th_i = FT(i - 1) * dtheta
    ph = FT(j - 1) * dphi
    valid, x_fac, _, _, b_iono_mag, br_over_b_iono = dipole_fac_sample_point(frame, th_i, ph, r_sample)
    valid || return zero(FT)

    xs, ys, zs = x_fac[1], x_fac[2], x_fac[3]
    dx = grid.dx
    ox, oy, oz = grid.origin[1], grid.origin[2], grid.origin[3]
    Nx, Ny, Nz = grid.N[1], grid.N[2], grid.N[3]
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

    B000 = _B1_at_cell(B_arr, gx, gy, gz, FT)
    B100 = _B1_at_cell(B_arr, gx + 1, gy, gz, FT)
    B010 = _B1_at_cell(B_arr, gx, gy + 1, gz, FT)
    B110 = _B1_at_cell(B_arr, gx + 1, gy + 1, gz, FT)
    B001 = _B1_at_cell(B_arr, gx, gy, gz + 1, FT)
    B101 = _B1_at_cell(B_arr, gx + 1, gy, gz + 1, FT)
    B011 = _B1_at_cell(B_arr, gx, gy + 1, gz + 1, FT)
    B111 = _B1_at_cell(B_arr, gx + 1, gy + 1, gz + 1, FT)

    b00 = B000 * (one(FT) - wx) + B100 * wx
    b10 = B010 * (one(FT) - wx) + B110 * wx
    b01 = B001 * (one(FT) - wx) + B101 * wx
    b11 = B011 * (one(FT) - wx) + B111 * wx
    b0_w = b00 * (one(FT) - wy) + b10 * wy
    b1_w = b01 * (one(FT) - wy) + b11 * wy
    B1_vec = b0_w * (one(FT) - wz) + b1_w * wz

    B_tot = evaluate_B0(dip, x_fac, Val(3)) + B1_vec
    b_tot_norm = sqrt(B_tot[1]^2 + B_tot[2]^2 + B_tot[3]^2)
    b_tot_norm > FT(1.0e-30) || return zero(FT)
    j_par_s = (J_vec[1] * B_tot[1] + J_vec[2] * B_tot[2] + J_vec[3] * B_tot[3]) / b_tot_norm

    return j_par_s * (b_iono_mag / b_tot_norm) * br_over_b_iono
end

@kernel function _sample_Jr_kernel!(
        d_Jr, @Const(B_arr), dip::DipoleField{FT}, grid::UniformGrid{3, FT},
        frame::DipoleFrame{FT}, dtheta::FT, dphi::FT, r_sample::FT, inv_mu0::FT,
    ) where {FT}
    i, j = @index(Global, NTuple)
    @inbounds d_Jr[i, j] = _sample_Jr_point(
        i, j, B_arr, dip, grid, frame, dtheta, dphi, r_sample, inv_mu0,
    )
end

@inline function _corotation_velocity(pos::SVector{3, FT}, view::IonosphereFieldView{FT}, u_max::FT) where {FT}
    dr = pos - view.frame.center
    om = view.omega_corot
    u_cor = SVector{3, FT}(
        om[2] * dr[3] - om[3] * dr[2],
        om[3] * dr[1] - om[1] * dr[3],
        om[1] * dr[2] - om[2] * dr[1],
    )
    um = sqrt(u_cor[1]^2 + u_cor[2]^2 + u_cor[3]^2)
    return um > u_max ? (u_cor * (u_max / um)) : u_cor
end

@inline function _update_wall_u_buffers!(
        c::IonosphereCoupler{FT}, view::IonosphereFieldView{FT}, dip::DipoleField{FT}, corot_only::Bool,
    ) where {FT}
    u_max = c.u_max
    n_lf = length(c.h_links_f_hydro_kind)
    @inbounds for l in 1:n_lf
        if c.h_links_f_hydro_kind[l] == HYDRO_RESERVOIR
            pos = SVector{3, FT}(c.h_links_f_cut_pos[l, 1], c.h_links_f_cut_pos[l, 2], c.h_links_f_cut_pos[l, 3])
            u_c = corot_only ? _corotation_velocity(pos, view, u_max) :
                eval_ionosphere_u_exb(view, pos, evaluate_B0(dip, pos, Val(3)); u_max = u_max)
            c.h_links_f_wall_u[l, 1] = u_c[1]
            c.h_links_f_wall_u[l, 2] = u_c[2]
            c.h_links_f_wall_u[l, 3] = u_c[3]
        end
    end

    n_lm = length(c.h_links_m_hydro_kind)
    @inbounds for l in 1:n_lm
        if c.h_links_m_hydro_kind[l] == HYDRO_RESERVOIR
            pos = SVector{3, FT}(c.h_links_m_cut_pos[l, 1], c.h_links_m_cut_pos[l, 2], c.h_links_m_cut_pos[l, 3])
            u_c = corot_only ? _corotation_velocity(pos, view, u_max) :
                eval_ionosphere_u_exb(view, pos, evaluate_B0(dip, pos, Val(3)); u_max = u_max)
            c.h_links_m_wall_u[l, 1] = u_c[1]
            c.h_links_m_wall_u[l, 2] = u_c[2]
            c.h_links_m_wall_u[l, 3] = u_c[3]
        end
    end

    n_s = length(c.h_smap_hydro_kind)
    @inbounds for idx in 1:n_s
        if c.h_smap_hydro_kind[idx] == HYDRO_RESERVOIR
            pos = SVector{3, FT}(c.h_smap_pos[idx, 1], c.h_smap_pos[idx, 2], c.h_smap_pos[idx, 3])
            u_c = corot_only ? _corotation_velocity(pos, view, u_max) :
                eval_ionosphere_u_exb(view, pos, evaluate_B0(dip, pos, Val(3)); u_max = u_max)
            c.h_smap_wall_u[idx, 1] = u_c[1]
            c.h_smap_wall_u[idx, 2] = u_c[2]
            c.h_smap_wall_u[idx, 3] = u_c[3]
        end
    end
    return nothing
end

"""
    update_ionosphere!(c, B_arr, dip, obs, grid, inv_mu0, comm, backend; use_ka=false, t=0.0)

Execute one magnetosphere–ionosphere coupling cycle:
1. Sample total-``\\mathbf{B}`` field-aligned current ``J_\\parallel = \\mathbf{J}\\cdot\\hat{\\mathbf{b}}``
   on `r_sample` and map `J_r^{outward}` onto the dipole-aligned ionosphere grid (`CPU` or `KA`/`CUDA`).
2. Globally reduce `jr_outward` across MPI ranks (`global_reduce!`).
3. Solve ``\\nabla_h \\cdot (\\boldsymbol{\\Sigma} \\cdot \\nabla_h \\Phi) = J_r^{\\text{outward}}``
   via [`IonosphereElectrodynamics.solve_ionosphere!`](@ref).
4. Map ``\\mathbf{u} = (\\mathbf{E}_{\\text{conv}} \\times \\mathbf{B}_0) / |\\mathbf{B}_0|^2 + \\boldsymbol{\\Omega}_{\\text{corot}} \\times \\Delta\\mathbf{r}``
   onto `:magnetosphere_inner` `wall_u` buffers (`links_f`, `links_m`, and `solid_bmap`).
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
        t::Real = zero(FT),
    ) where {FT <: AbstractFloat}
    sol = c.solver
    nt, np = sol.n_theta, sol.n_phi
    if !use_ka && backend isa CPU && B_arr isa Array
        @inbounds for j in 1:np, i in 1:nt
            sol.jr_outward[i, j] = _sample_Jr_point(
                i, j, B_arr, dip, grid, sol.frame, sol.dtheta, sol.dphi, c.r_sample, inv_mu0,
            )
        end
    else
        k = _launch_ka(_sample_Jr_kernel!, backend, Val(2))
        k(
            c.d_Jr, B_arr, dip, grid, sol.frame, sol.dtheta, sol.dphi, c.r_sample, inv_mu0;
            ndrange = (nt, np),
        )
        _sync_cpu_ka!(backend)
        if !(backend isa CPU)
            copyto!(sol.jr_outward, c.d_Jr)
        end
    end

    global_reduce!(sol.jr_outward, +, comm)
    solve_ionosphere!(sol; t = t)

    view = ionosphere_field_view(sol)
    _update_wall_u_buffers!(c, view, dip, false)

    if !(backend isa CPU)
        length(c.h_links_f_hydro_kind) > 0 && copyto!(obs.links_f.wall_u, c.h_links_f_wall_u)
        obs.links_m !== nothing && length(c.h_links_m_hydro_kind) > 0 && copyto!(obs.links_m.wall_u, c.h_links_m_wall_u)
        length(c.h_smap_hydro_kind) > 0 && copyto!(obs.solid_bmap.wall_u, c.h_smap_wall_u)
    end
    return nothing
end

function IonosphereElectrodynamics.reset_ionosphere!(
        c::IonosphereCoupler{FT},
        obs::ObstacleBundle{3, 3, FT},
        dip::DipoleField{FT},
        backend,
    ) where {FT <: AbstractFloat}
    reset_ionosphere!(c.solver)
    if !(backend isa CPU)
        fill!(c.d_Jr, zero(FT))
    end
    view = ionosphere_field_view(c.solver)
    _update_wall_u_buffers!(c, view, dip, true)
    if !(backend isa CPU)
        length(c.h_links_f_hydro_kind) > 0 && copyto!(obs.links_f.wall_u, c.h_links_f_wall_u)
        obs.links_m !== nothing && length(c.h_links_m_hydro_kind) > 0 && copyto!(obs.links_m.wall_u, c.h_links_m_wall_u)
        length(c.h_smap_hydro_kind) > 0 && copyto!(obs.solid_bmap.wall_u, c.h_smap_wall_u)
    end
    return nothing
end

IonosphereElectrodynamics.cross_polar_cap_potential(c::IonosphereCoupler) =
    cross_polar_cap_potential(c.solver)

end # module Ionosphere
