# ------------------------------------------------------------------------------
# Total-energy h_i boundary conditions & compressible macroscopic ghost fills
# ------------------------------------------------------------------------------
@inline function _wall_energy_flux_adiabatic!(
        h_src,
        u_arr,
        p_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        u_wall::SVector{C, FT},
        cparams::CompressibleParams{D, C, FT},
        axis::Int,
        inward_sign::Int,
        vc::Val{C},
    ) where {D, Q, C, FT}
    u_w_tilde = u_wall - cparams.U0_ft
    w_speed_sq = zero(FT)
    @inbounds for a in 1:C
        w_speed_sq = @_fma(u_w_tilde[a], u_w_tilde[a], w_speed_sq)
    end
    if w_speed_sq == zero(FT)
        @inbounds for q in 1:Q
            if lat.c[axis, q] * inward_sign > 0
                I_g = _shift_ci(I_b, lat, q)
                oq = lat.opp[q]
                _set_pop!(h_src, I_g, q, _get_pop(h_src, I_b, oq))
            end
        end
    else
        I_2 = _adj_interior_ci(I_b, axis, inward_sign)
        u_b = _read_u_vec(u_arr, I_b, vc)
        u_2 = _read_u_vec(u_arr, I_2, vc)
        p_b = max(_get_rho(p_arr, I_b), cparams.p_floor)
        mu_w = cparams.constant_transport ? cparams.mu_0_visc : p_b * (cparams.tau_f - FT(0.5))
        q_E_wall = zero(FT)
        @inbounds for a in 1:C
            du_da = FT(inward_sign) * (FT(3) * u_b[a] - (FT(1) / FT(3)) * u_2[a] - (FT(8) / FT(3)) * u_wall[a])
            tau_na = (a == axis) ? (FT(4) / FT(3)) * mu_w * du_da : mu_w * du_da
            q_E_wall -= u_w_tilde[a] * tau_na
        end
        pref = FT(2) * lat.inv_cs2 * q_E_wall
        @inbounds for q in 1:Q
            if lat.c[axis, q] * inward_sign > 0
                I_g = _shift_ci(I_b, lat, q)
                oq = lat.opp[q]
                val = @_fma(pref * lat.w[q], FT(lat.c[axis, q]), _get_pop(h_src, I_b, oq))
                _set_pop!(h_src, I_g, q, val)
            end
        end
    end
    return nothing
end

@inline function _cell_energy_face_bc!(
        h_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        bc::ThermalWallBoundary{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        axis::Int,
        inward_sign::Int,
        vc::Val{C},
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    if bc.adiabatic
        _wall_energy_flux_adiabatic!(
            h_src, u_arr, p_arr, I_b, lat, bc.u_wall, cparams, axis, inward_sign, vc,
        )
    else
        p_w = max(_get_rho(p_arr, I_b), cparams.p_floor)
        rho_w = max(p_w / (cparams.R_gas * bc.T_wall), cparams.rho_floor)
        u_w_tilde = bc.u_wall - cparams.U0_ft
        B_evol_w = HasMHD ? _read_u_vec(B_arr, I_b, vc) : zero(SVector{C, FT})
        B0_w = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, I_b, vc) : zero(SVector{C, FT})
        u_sq = zero(FT)
        b_sq = zero(FT)
        @inbounds for a in 1:C
            u_sq = @_fma(u_w_tilde[a], u_w_tilde[a], u_sq)
            if HasMHD
                b_sq = @_fma(B_evol_w[a], B_evol_w[a], b_sq)
            end
        end
        E_w_tilde = p_w / (cparams.gamma - one(FT)) + FT(0.5) * rho_w * u_sq +
            (HasMHD ? FT(0.5) * cparams.inv_mu0 * b_sq : zero(FT))
        q_Ew, R_Ew = compute_energy_flux_and_tensor(
            E_w_tilde, rho_w, u_w_tilde, p_w, B_evol_w, B0_w, cparams.inv_mu0, lat.cs2,
            Val(D), Val(HasMHD), Val(SplitB0),
        )
        @inbounds for q in 1:Q
            if lat.c[axis, q] * inward_sign > 0
                I_g = _shift_ci(I_b, lat, q)
                oq = lat.opp[q]
                h_eq_q = equilibrium_energy(lat, q, E_w_tilde, q_Ew, R_Ew)
                h_eq_oq = equilibrium_energy(lat, oq, E_w_tilde, q_Ew, R_Ew)
                _set_pop!(h_src, I_g, q, h_eq_q + h_eq_oq - _get_pop(h_src, I_b, oq))
            end
        end
    end
    return nothing
end

@inline function _cell_energy_face_bc!(
        h_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        bc::Union{BounceBackBoundary{C, FT}, InsulatingWallBoundary{C, FT}, ConductingWallBoundary{C, FT}},
        cparams::CompressibleParams{D, C, FT},
        axis::Int,
        inward_sign::Int,
        vc::Val{C},
    ) where {D, Q, C, FT}
    _wall_energy_flux_adiabatic!(
        h_src, u_arr, p_arr, I_b, lat, bc.u_wall, cparams, axis, inward_sign, vc,
    )
    return nothing
end

@inline function _cell_energy_face_bc!(
        h_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        ::FreeSlipBoundary,
        cparams::CompressibleParams{D, C, FT},
        axis::Int,
        inward_sign::Int,
        vc::Val{C},
    ) where {D, Q, C, FT}
    _cell_free_slip!(h_src, I_b, lat, refl, axis, inward_sign)
    return nothing
end

@inline function _cell_energy_face_bc!(
        h_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        ::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        cparams::CompressibleParams{D, C, FT},
        axis::Int,
        inward_sign::Int,
        vc::Val{C},
    ) where {D, Q, C, FT}
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            I_g = _shift_ci(I_b, lat, q)
            _set_pop!(h_src, I_g, q, _get_pop(h_src, I_b, q))
        end
    end
    return nothing
end

@kernel function _energy_face_2d_kernel!(
        h_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), B_arr, B0_arr,
        lat::VelocitySet{2, Q, FT}, refl::SVector{Q, Int}, bc,
        cparams::CompressibleParams{2, C, FT}, h::Int, N_ax::Int,
        axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_energy_face_bc!(
        h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, I_b, lat, refl, bc, cparams,
        axis, inward_sign, vc,
    )
end

@kernel function _energy_face_3d_kernel!(
        h_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), B_arr, B0_arr,
        lat::VelocitySet{3, Q, FT}, refl::SVector{Q, Int}, bc,
        cparams::CompressibleParams{3, C, FT}, h::Int, N_ax::Int,
        axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
    _cell_energy_face_bc!(
        h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, I_b, lat, refl, bc, cparams,
        axis, inward_sign, vc,
    )
end

function _apply_face_energy_bc!(
        ::PeriodicBoundary, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid, lat, cparams, axis::Int, side::Int, vc, backend, use_ka::Bool
    )
    return nothing
end
@inline function _apply_face_energy_bc!(
        ::InternalRankBoundary, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid, lat, cparams, axis::Int, side::Int, vc, backend, use_ka::Bool
    )
    return nothing
end

@kernel function _energy_face_1d_kernel!(
        h_src, @Const(rho_arr), @Const(u_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr),
        lat::VelocitySet{1, Q, FT}, refl::SVector{Q, Int}, bc,
        cparams::CompressibleParams{1, C, FT}, k_b::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_energy_face_bc!(
            h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_b), lat, refl, bc, cparams,
            1, inward_sign, vc,
        )
    end
end

function _apply_face_energy_bc!(
        bc::NonPeriodicDomainBC, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{1, FT}, lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {Q, C, FT}
    if bc isa FreeSlipBoundary
        _apply_face_pop_bc!(bc, h_src, rho_arr, u_arr, grid, lat, axis, side, vc, backend, use_ka)
        return nothing
    end
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, 1)
    if !use_ka && backend isa CPU && h_src isa Array
        _cell_energy_face_bc!(
            h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, CartesianIndex(k_b), lat, refl, bc, cparams,
            1, inward, vc,
        )
    else
        k = _energy_face_1d_kernel!(backend)
        k(h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, refl, bc, cparams, k_b, inward, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_energy_bc!(
        bc::NonPeriodicDomainBC, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{2, FT}, lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {Q, C, FT}
    if bc isa FreeSlipBoundary
        _apply_face_pop_bc!(bc, h_src, rho_arr, u_arr, grid, lat, axis, side, vc, backend, use_ka)
        return nothing
    end
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, axis)
    if !use_ka && backend isa CPU && h_src isa Array
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(axis, k_b, h + kt)
            _cell_energy_face_bc!(
                h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, I_b, lat, refl, bc, cparams,
                axis, inward, vc,
            )
        end
    else
        k = _launch_ka(_energy_face_2d_kernel!, backend, Val(1))
        k(
            h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, refl, bc, cparams,
            h, N_ax, axis, side, inward, vc; ndrange = (Nt,),
        )
    end
    return nothing
end

function _apply_face_energy_bc!(
        bc::NonPeriodicDomainBC, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr,
        grid::UniformGrid{3, FT}, lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {Q, C, FT}
    if bc isa FreeSlipBoundary
        _apply_face_pop_bc!(bc, h_src, rho_arr, u_arr, grid, lat, axis, side, vc, backend, use_ka)
        return nothing
    end
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, axis)
    if !use_ka && backend isa CPU && h_src isa Array
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
            _cell_energy_face_bc!(
                h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, I_b, lat, refl, bc, cparams,
                axis, inward, vc,
            )
        end
    else
        k = _launch_ka(_energy_face_3d_kernel!, backend, Val(2))
        k(
            h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, lat, refl, bc, cparams,
            h, N_ax, axis, side, inward, vc; ndrange = (N1, N2),
        )
    end
    return nothing
end

@inline _apply_energy_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary},
    h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka
) = _apply_face_energy_bc!(bc, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka)
@inline _apply_energy_wall_only!(::AbstractDomainBC, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka) = nothing

@inline _apply_energy_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        SupersonicInflowBoundary,
        ExtrapolationOutflowBoundary,
    },
    h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka
) = _apply_face_energy_bc!(bc, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka)
@inline _apply_energy_open_only!(::AbstractDomainBC, h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, cparams, ax, side, vc, backend, use_ka) = nothing

"""
    apply_energy_bcs!(h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat, bcs,
                      cparams, vc, backend; use_ka=false)

Apply periodic, isothermal anti-bounce-back, adiabatic bounce-back (with moving wall
viscous work), free-slip, or open-face boundary conditions on total energy `h_src`.
"""
function apply_energy_bcs!(
        h_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        bcs::DomainBoundaries{1},
        cparams::CompressibleParams{1, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, C, FT}
    lat_k = _gpu_lat(backend, lat)
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(h_src, grid, Q, backend, use_ka)
    else
        _apply_face_energy_bc!(bcs.faces[1], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka)
        _apply_face_energy_bc!(bcs.faces[2], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka)
    end
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

function apply_energy_bcs!(
        h_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        bcs::DomainBoundaries{2},
        cparams::CompressibleParams{2, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, C, FT}
    lat_k = _gpu_lat(backend, lat)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(h_src, grid, Q, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    _apply_energy_wall_only!(bcs.faces[1], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[2], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[3], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 1, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[4], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 2, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[1], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[2], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[3], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 1, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[4], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 2, vc, backend, use_ka)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

function apply_energy_bcs!(
        h_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        bcs::DomainBoundaries{3},
        cparams::CompressibleParams{3, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, C, FT}
    lat_k = _gpu_lat(backend, lat)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_sweep!(
            h_src, grid, Q, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z
        )
    end
    _apply_energy_wall_only!(bcs.faces[1], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[2], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[3], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 1, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[4], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 2, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[5], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 3, 1, vc, backend, use_ka)
    _apply_energy_wall_only!(bcs.faces[6], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 3, 2, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[1], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[2], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[3], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 1, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[4], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 2, 2, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[5], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 3, 1, vc, backend, use_ka)
    _apply_energy_open_only!(bcs.faces[6], h_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, grid, lat_k, cparams, 3, 2, vc, backend, use_ka)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

# Macroscopic ghost cell fills for compressible finite-difference stencils
@inline function _set_scalar!(arr, I::CartesianIndex{1}, v)
    @inbounds arr[I[1]] = v
    return nothing
end
@inline function _set_scalar!(arr, I::CartesianIndex{2}, v)
    @inbounds arr[I[1], I[2]] = v
    return nothing
end
@inline function _set_scalar!(arr, I::CartesianIndex{3}, v)
    @inbounds arr[I[1], I[2], I[3]] = v
    return nothing
end

@inline function _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        bc::ThermalWallBoundary{C, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD},
        axis::Int,
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    _set_ghost_u_cell!(u_arr, I_g, I_b, I_2, bc.u_wall, axis, vc)
    p_b = _get_rho(p_arr, I_b)
    _set_scalar!(p_arr, I_g, p_b)
    if bc.adiabatic
        _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
        _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    else
        T_b = _get_rho(T_arr, I_b)
        T_g = max(FT(2) * bc.T_wall - T_b, FT(0.1) * bc.T_wall)
        rho_g = max(p_b / (cparams.R_gas * T_g), cparams.rho_floor)
        _set_scalar!(T_arr, I_g, T_g)
        _set_scalar!(rho_arr, I_g, rho_g)
    end
    if HasMHD
        @inbounds for a in 1:C
            _set_u_comp!(B_arr, I_g, a, _get_u_comp(B_arr, I_b, a))
        end
    end
    return nothing
end

@inline function _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        bc::BounceBackBoundary{C, FT},
        ::CompressibleParams{D, C, FT, HasMHD},
        axis::Int,
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    _set_ghost_u_cell!(u_arr, I_g, I_b, I_2, bc.u_wall, axis, vc)
    _set_scalar!(p_arr, I_g, _get_rho(p_arr, I_b))
    _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
    _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    if HasMHD
        @inbounds for a in 1:C
            _set_u_comp!(B_arr, I_g, a, _get_u_comp(B_arr, I_b, a))
        end
    end
    return nothing
end

@inline function _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        bc::InsulatingWallBoundary{C, FT},
        ::CompressibleParams{D, C, FT, HasMHD},
        axis::Int,
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    _set_ghost_u_cell!(u_arr, I_g, I_b, I_2, bc.u_wall, axis, vc)
    _set_scalar!(p_arr, I_g, _get_rho(p_arr, I_b))
    _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
    _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    if HasMHD
        @inbounds for a in 1:C
            _set_u_comp!(B_arr, I_g, a, FT(2) * bc.B_wall[a] - _get_u_comp(B_arr, I_b, a))
        end
    end
    return nothing
end

@inline function _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        bc::ConductingWallBoundary{C, FT},
        ::CompressibleParams{D, C, FT, HasMHD},
        axis::Int,
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    _set_ghost_u_cell!(u_arr, I_g, I_b, I_2, bc.u_wall, axis, vc)
    _set_scalar!(p_arr, I_g, _get_rho(p_arr, I_b))
    _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
    _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    if HasMHD
        @inbounds for a in 1:C
            Bb = _get_u_comp(B_arr, I_b, a)
            _set_u_comp!(B_arr, I_g, a, a == axis ? (FT(2) * bc.Bn_wall - Bb) : Bb)
        end
    end
    return nothing
end

@inline function _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        bc::FreeSlipBoundary,
        ::CompressibleParams{D, C, FT, HasMHD},
        axis::Int,
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    _set_ghost_u_cell!(u_arr, I_g, I_b, I_2, bc, axis, vc)
    _set_scalar!(p_arr, I_g, _get_rho(p_arr, I_b))
    _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
    _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    if HasMHD
        @inbounds for a in 1:C
            Bb = _get_u_comp(B_arr, I_b, a)
            _set_u_comp!(B_arr, I_g, a, a == axis ? -Bb : Bb)
        end
    end
    return nothing
end

@inline function _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        ::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        ::CompressibleParams{D, C, FT, HasMHD},
        axis::Int,
        vc::Val{C},
    ) where {D, C, FT, HasMHD}
    _set_ghost_u_cell!(u_arr, I_g, I_b, I_2, Val(:extrapolate), axis, vc)
    _set_scalar!(p_arr, I_g, _get_rho(p_arr, I_b))
    _set_scalar!(T_arr, I_g, _get_rho(T_arr, I_b))
    _set_scalar!(rho_arr, I_g, _get_rho(rho_arr, I_b))
    if HasMHD
        @inbounds for a in 1:C
            _set_u_comp!(B_arr, I_g, a, _get_u_comp(B_arr, I_b, a))
        end
    end
    return nothing
end

@kernel function _comp_macro_2d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams::CompressibleParams{2, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}
    ) where {C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        _make_ci_2d(axis, k_g, h + kt), _make_ci_2d(axis, k_b, h + kt), _make_ci_2d(axis, k_2, h + kt),
        bc, cparams, axis, vc,
    )
end

@kernel function _comp_macro_3d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams::CompressibleParams{3, C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}
    ) where {C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    _set_ghost_macro_cell!(
        rho_arr, u_arr, p_arr, T_arr, B_arr,
        _make_ci_3d(axis, k_g, h + k1, h + k2), _make_ci_3d(axis, k_b, h + k1, h + k2),
        _make_ci_3d(axis, k_2, h + k1, h + k2),
        bc, cparams, axis, vc,
    )
end

function _apply_face_comp_macro_bc!(
        ::PeriodicBoundary, rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid, cparams, axis, side, vc, backend, use_ka
    )
    return nothing
end
@inline function _apply_face_comp_macro_bc!(
        ::InternalRankBoundary, rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid, cparams, axis, side, vc, backend, use_ka
    )
    return nothing
end

@kernel function _comp_macro_1d_kernel!(
        rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams::CompressibleParams{1, C, FT},
        k_g::Int, k_b::Int, k_2::Int, vc::Val{C}
    ) where {C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _set_ghost_macro_cell!(
            rho_arr, u_arr, p_arr, T_arr, B_arr,
            CartesianIndex(k_g), CartesianIndex(k_b), CartesianIndex(k_2),
            bc, cparams, 1, vc,
        )
    end
end

function _apply_face_comp_macro_bc!(
        bc::NonPeriodicDomainBC, rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{1, FT}, cparams::CompressibleParams{1, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {C, FT}
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k_g = side == 1 ? h : (h + Nx + 1)
    k_2 = side == 1 ? min(h + 2, h + Nx) : max(h + Nx - 1, h + 1)
    if !use_ka && backend isa CPU && rho_arr isa Array
        _set_ghost_macro_cell!(
            rho_arr, u_arr, p_arr, T_arr, B_arr,
            CartesianIndex(k_g), CartesianIndex(k_b), CartesianIndex(k_2),
            bc, cparams, 1, vc,
        )
    else
        k = _comp_macro_1d_kernel!(backend)
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams, k_g, k_b, k_2, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_comp_macro_bc!(
        bc::NonPeriodicDomainBC, rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{2, FT}, cparams::CompressibleParams{2, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    if !use_ka && backend isa CPU && rho_arr isa Array
        @_cpu_batch for kt in 1:Nt
            _set_ghost_macro_cell!(
                rho_arr, u_arr, p_arr, T_arr, B_arr,
                _make_ci_2d(axis, k_g, h + kt), _make_ci_2d(axis, k_b, h + kt), _make_ci_2d(axis, k_2, h + kt),
                bc, cparams, axis, vc,
            )
        end
    else
        k = _launch_ka(_comp_macro_2d_kernel!, backend, Val(1))
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams, h, N_ax, axis, side, vc; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_comp_macro_bc!(
        bc::NonPeriodicDomainBC, rho_arr, u_arr, p_arr, T_arr, B_arr,
        grid::UniformGrid{3, FT}, cparams::CompressibleParams{3, C, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {C, FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    if !use_ka && backend isa CPU && rho_arr isa Array
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            _set_ghost_macro_cell!(
                rho_arr, u_arr, p_arr, T_arr, B_arr,
                _make_ci_3d(axis, k_g, h + k1, h + k2), _make_ci_3d(axis, k_b, h + k1, h + k2),
                _make_ci_3d(axis, k_2, h + k1, h + k2),
                bc, cparams, axis, vc,
            )
        end
    else
        k = _launch_ka(_comp_macro_3d_kernel!, backend, Val(2))
        k(rho_arr, u_arr, p_arr, T_arr, B_arr, bc, cparams, h, N_ax, axis, side, vc; ndrange = (N1, N2))
    end
    return nothing
end

@kernel function _psi_face_2d_kernel!(psi_arr, val_or_copy, is_inflow::Bool, h::Int, N_ax::Int, axis::Int, side::Int)
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, kt)
    pv = is_inflow ? val_or_copy : _get_rho(psi_arr, I_b)
    @inbounds for g in 1:h
        _set_scalar!(psi_arr, _make_ci_2d(axis, k0 + g, kt), pv)
    end
end

@kernel function _psi_face_3d_kernel!(psi_arr, val_or_copy, is_inflow::Bool, h::Int, N_ax::Int, axis::Int, side::Int)
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, k1, k2)
    pv = is_inflow ? val_or_copy : _get_rho(psi_arr, I_b)
    @inbounds for g in 1:h
        _set_scalar!(psi_arr, _make_ci_3d(axis, k0 + g, k1, k2), pv)
    end
end

function _apply_face_psi_bc!(::PeriodicBoundary, psi_arr, grid, axis::Int, side::Int, backend, use_ka::Bool)
    return nothing
end
@inline function _apply_face_psi_bc!(::InternalRankBoundary, psi_arr, grid, axis::Int, side::Int, backend, use_ka::Bool)
    return nothing
end

@kernel function _psi_face_1d_kernel!(psi_arr, val_or_copy, is_inflow::Bool, h::Int, k_b::Int, k0::Int)
    idx = @index(Global, Linear)
    if idx == 1
        pv = is_inflow ? val_or_copy : _get_rho(psi_arr, CartesianIndex(k_b))
        @inbounds for g in 1:h
            _set_scalar!(psi_arr, CartesianIndex(k0 + g), pv)
        end
    end
end

function _apply_face_psi_bc!(
        bc::Union{NonPeriodicDomainBC, SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        psi_arr, grid::UniformGrid{1, FT}, axis::Int, side::Int, backend, use_ka::Bool
    ) where {FT}
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k0 = side == 1 ? 0 : (h + Nx)
    is_inflow = bc isa SupersonicInflowBoundary
    cval = is_inflow ? FT(bc.psi_in) : zero(FT)
    if !use_ka && backend isa CPU && psi_arr isa Array
        pv = is_inflow ? cval : _get_rho(psi_arr, CartesianIndex(k_b))
        for g in 1:h
            _set_scalar!(psi_arr, CartesianIndex(k0 + g), pv)
        end
    else
        k = _psi_face_1d_kernel!(backend)
        k(psi_arr, cval, is_inflow, h, k_b, k0; ndrange = (1,))
    end
    return nothing
end

function _apply_face_psi_bc!(
        bc::Union{NonPeriodicDomainBC, SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        psi_arr, grid::UniformGrid{2, FT}, axis::Int, side::Int, backend, use_ka::Bool
    ) where {FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    is_inflow = bc isa SupersonicInflowBoundary
    cval = is_inflow ? FT(bc.psi_in) : zero(FT)
    if !use_ka && backend isa CPU && psi_arr isa Array
        @_cpu_batch for kt in 1:Nt_tot
            I_b = _make_ci_2d(axis, k_b, kt)
            pv = is_inflow ? cval : _get_rho(psi_arr, I_b)
            for g in 1:h
                _set_scalar!(psi_arr, _make_ci_2d(axis, k0 + g, kt), pv)
            end
        end
    else
        k = _launch_ka(_psi_face_2d_kernel!, backend, Val(1))
        k(psi_arr, cval, is_inflow, h, N_ax, axis, side; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_psi_bc!(
        bc::Union{NonPeriodicDomainBC, SupersonicInflowBoundary{<:Any, <:Any, Nothing}, ExtrapolationOutflowBoundary},
        psi_arr, grid::UniformGrid{3, FT}, axis::Int, side::Int, backend, use_ka::Bool
    ) where {FT}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    is_inflow = bc isa SupersonicInflowBoundary
    cval = is_inflow ? FT(bc.psi_in) : zero(FT)
    if !use_ka && backend isa CPU && psi_arr isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            I_b = _make_ci_3d(axis, k_b, k1, k2)
            pv = is_inflow ? cval : _get_rho(psi_arr, I_b)
            for g in 1:h
                _set_scalar!(psi_arr, _make_ci_3d(axis, k0 + g, k1, k2), pv)
            end
        end
    else
        k = _launch_ka(_psi_face_3d_kernel!, backend, Val(2))
        k(psi_arr, cval, is_inflow, h, N_ax, axis, side; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

"""
    apply_compressible_macro_bcs!(rho_arr, u_arr, p_arr, T_arr, B_arr, psi_arr, grid, bcs,
                                  cparams, vc, backend; use_ka=false)

Synchronize 1-cell ghost halos of macroscopic arrays `(rho, u, p, T, B, psi)` for Pass-2
compressible centered finite differences (`∇u`, `∇T`, `∇ρ`, `Φ_cubic`, shock sensor).
"""
function apply_compressible_macro_bcs!(
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        T_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        psi_arr::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        bcs::DomainBoundaries{1},
        cparams::CompressibleParams{1, C, FT, HasMHD, SplitB0, HasGLM},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
        B0_arr = nothing,
    ) where {C, FT, HasMHD, SplitB0, HasGLM}
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_scalar_sweep!(rho_arr, grid, backend, use_ka)
        _apply_periodic_scalar_sweep!(p_arr, grid, backend, use_ka)
        _apply_periodic_scalar_sweep!(T_arr, grid, backend, use_ka)
        _apply_periodic_sweep!(u_arr, grid, C, backend, use_ka)
        HasMHD && _apply_periodic_sweep!(B_arr, grid, C, backend, use_ka)
        HasGLM && _apply_periodic_scalar_sweep!(psi_arr, grid, backend, use_ka)
    else
        for (side, f) in ((1, bcs.faces[1]), (2, bcs.faces[2]))
            if f isa ExtrapolationOutflowBoundary
                _apply_face_comp_macro_bc!(f, rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 1, side, vc, backend, use_ka; B0_arr = B0_arr)
            else
                _apply_face_comp_macro_bc!(f, rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, 1, side, vc, backend, use_ka)
            end
        end
        if HasGLM
            _apply_face_psi_bc!(bcs.faces[1], psi_arr, grid, 1, 1, backend, use_ka)
            _apply_face_psi_bc!(bcs.faces[2], psi_arr, grid, 1, 2, backend, use_ka)
        end
    end
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

@inline _apply_macro_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary},
    rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, ax, side, vc, backend, use_ka
) = _apply_face_comp_macro_bc!(bc, rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, ax, side, vc, backend, use_ka)
@inline _apply_macro_wall_only!(::AbstractDomainBC, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, ax, side, vc, backend, use_ka) = nothing

@inline _apply_macro_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        SupersonicInflowBoundary,
    },
    rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, ax, side, vc, backend, use_ka
) = _apply_face_comp_macro_bc!(bc, rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, ax, side, vc, backend, use_ka)
@inline _apply_macro_open_only!(
    bc::ExtrapolationOutflowBoundary,
    rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, ax, side, vc, backend, use_ka
) = _apply_face_comp_macro_bc!(bc, rho_arr, u_arr, p_arr, T_arr, B_arr, grid, cparams, ax, side, vc, backend, use_ka; B0_arr = B0_arr)
@inline _apply_macro_open_only!(::AbstractDomainBC, rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, ax, side, vc, backend, use_ka) = nothing

function apply_compressible_macro_bcs!(
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        T_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        psi_arr::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        bcs::DomainBoundaries{2},
        cparams::CompressibleParams{2, C, FT, HasMHD, SplitB0, HasGLM},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
        B0_arr = nothing,
    ) where {C, FT, HasMHD, SplitB0, HasGLM}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_compressible_macro_sweep!(
            rho_arr, p_arr, T_arr, u_arr, B_arr, psi_arr,
            grid, vc, Val(HasMHD), Val(HasGLM), backend, use_ka;
            per_x = per_x, per_y = per_y,
        )
    end
    _apply_macro_wall_only!(bcs.faces[1], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 1, 1, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[2], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 1, 2, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[3], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 2, 1, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[4], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 2, 2, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[1], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 1, 1, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[2], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 1, 2, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[3], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 2, 1, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[4], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 2, 2, vc, backend, use_ka)
    if HasGLM
        _apply_face_psi_bc!(bcs.faces[1], psi_arr, grid, 1, 1, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[2], psi_arr, grid, 1, 2, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[3], psi_arr, grid, 2, 1, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[4], psi_arr, grid, 2, 2, backend, use_ka)
    end
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

function apply_compressible_macro_bcs!(
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        T_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        psi_arr::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        bcs::DomainBoundaries{3},
        cparams::CompressibleParams{3, C, FT, HasMHD, SplitB0, HasGLM},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
        B0_arr = nothing,
    ) where {C, FT, HasMHD, SplitB0, HasGLM}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_compressible_macro_sweep!(
            rho_arr, p_arr, T_arr, u_arr, B_arr, psi_arr,
            grid, vc, Val(HasMHD), Val(HasGLM), backend, use_ka;
            per_x = per_x, per_y = per_y, per_z = per_z,
        )
    end
    _apply_macro_wall_only!(bcs.faces[1], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 1, 1, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[2], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 1, 2, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[3], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 2, 1, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[4], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 2, 2, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[5], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 3, 1, vc, backend, use_ka)
    _apply_macro_wall_only!(bcs.faces[6], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 3, 2, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[1], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 1, 1, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[2], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 1, 2, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[3], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 2, 1, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[4], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 2, 2, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[5], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 3, 1, vc, backend, use_ka)
    _apply_macro_open_only!(bcs.faces[6], rho_arr, u_arr, p_arr, T_arr, B_arr, B0_arr, grid, cparams, 3, 2, vc, backend, use_ka)
    if HasGLM
        _apply_face_psi_bc!(bcs.faces[1], psi_arr, grid, 1, 1, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[2], psi_arr, grid, 1, 2, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[3], psi_arr, grid, 2, 1, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[4], psi_arr, grid, 2, 2, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[5], psi_arr, grid, 3, 1, backend, use_ka)
        _apply_face_psi_bc!(bcs.faces[6], psi_arr, grid, 3, 2, backend, use_ka)
    end
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Compressible f_i wall bounce-back (incorporates non-isothermal p != rho*cs2)
# ------------------------------------------------------------------------------
@inline function _cell_compressible_bounce_back!(
        pop_src,
        rho_arr,
        p_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        bc::WallBounceDomainBC,
        cparams::CompressibleParams{D, C, FT},
        axis::Int,
        inward_sign::Int,
    ) where {D, Q, C, FT}
    p_w = max(_get_rho(p_arr, I_b), cparams.p_floor)
    rho_w = if bc isa ThermalWallBoundary && !bc.adiabatic
        max(p_w / (cparams.R_gas * bc.T_wall), cparams.rho_floor)
    else
        max(_get_rho(rho_arr, I_b), cparams.rho_floor)
    end
    u_w_tilde = bc.u_wall - cparams.U0_ft
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            I_g = _shift_ci(I_b, lat, q)
            oq = lat.opp[q]
            c_dot_u = zero(FT)
            for d in 1:D
                c_dot_u = @_fma(FT(lat.c[d, q]), u_w_tilde[d], c_dot_u)
            end
            h3_q = D > 1 ? hermite3_compressible_equilibrium_term(lat, q, rho_w, u_w_tilde, p_w) : zero(FT)
            val = _get_pop(pop_src, I_b, oq) + FT(2) * lat.w[q] * @_fma(rho_w * lat.inv_cs2, c_dot_u, h3_q)
            _set_pop!(pop_src, I_g, q, val)
        end
    end
    return nothing
end

@kernel function _comp_bb_face_2d_kernel!(
        pop_src, @Const(rho_arr), @Const(p_arr), lat::VelocitySet{2, Q, FT}, bc,
        cparams::CompressibleParams{2, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Q, C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_compressible_bounce_back!(pop_src, rho_arr, p_arr, I_b, lat, bc, cparams, axis, inward_sign)
end

@kernel function _comp_bb_face_3d_kernel!(
        pop_src, @Const(rho_arr), @Const(p_arr), lat::VelocitySet{3, Q, FT}, bc,
        cparams::CompressibleParams{3, C, FT}, h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
    _cell_compressible_bounce_back!(pop_src, rho_arr, p_arr, I_b, lat, bc, cparams, axis, inward_sign)
end

@kernel function _comp_bb_face_1d_kernel!(
        pop_src, @Const(rho_arr), @Const(p_arr), lat::VelocitySet{1, Q, FT}, bc,
        cparams::CompressibleParams{1, C, FT}, k_b::Int, inward_sign::Int
    ) where {Q, C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_compressible_bounce_back!(pop_src, rho_arr, p_arr, CartesianIndex(k_b), lat, bc, cparams, 1, inward_sign)
    end
end

@inline function _apply_face_comp_pop_bc!(
        ::InternalRankBoundary, pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams,
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C}
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::WallBounceDomainBC,
        pop_src,
        rho_arr,
        u_arr,
        p_arr,
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        cparams::CompressibleParams{1, C, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    if !use_ka && backend isa CPU && pop_src isa Array
        _cell_compressible_bounce_back!(
            pop_src, rho_arr, p_arr, CartesianIndex(k_b), lat, bc, cparams, 1, inward,
        )
    else
        k = _comp_bb_face_1d_kernel!(backend)
        k(pop_src, rho_arr, p_arr, lat, bc, cparams, k_b, inward; ndrange = (1,))
    end
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::WallBounceDomainBC,
        pop_src,
        rho_arr,
        u_arr,
        p_arr,
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(axis, k_b, h + kt)
            _cell_compressible_bounce_back!(pop_src, rho_arr, p_arr, I_b, lat, bc, cparams, axis, inward)
        end
    else
        k = _launch_ka(_comp_bb_face_2d_kernel!, backend, Val(1))
        k(pop_src, rho_arr, p_arr, lat, bc, cparams, h, N_ax, axis, side, inward; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::WallBounceDomainBC,
        pop_src,
        rho_arr,
        u_arr,
        p_arr,
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
            _cell_compressible_bounce_back!(pop_src, rho_arr, p_arr, I_b, lat, bc, cparams, axis, inward)
        end
    else
        k = _launch_ka(_comp_bb_face_3d_kernel!, backend, Val(2))
        k(pop_src, rho_arr, p_arr, lat, bc, cparams, h, N_ax, axis, side, inward; ndrange = (N1, N2))
    end
    return nothing
end

function _apply_face_comp_pop_bc!(
        bc::AbstractDomainBC, pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams,
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C}
    return _apply_face_pop_bc!(bc, pop_src, rho_arr, u_arr, grid, lat, axis, side, vc, backend, use_ka)
end

@inline _apply_comp_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary},
    pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka
) = _apply_face_comp_pop_bc!(bc, pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka)
@inline _apply_comp_wall_only!(::AbstractDomainBC, pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka) = nothing

@inline _apply_comp_open_only!(
    bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
    pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka, B0_arr,
) = _apply_face_pop_bc!(bc, pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka)
@inline _apply_comp_open_only!(
    bc::Union{SupersonicInflowBoundary, ExtrapolationOutflowBoundary},
    pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka, B0_arr,
) = _apply_face_comp_pop_bc!(bc, pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka; B0_arr = B0_arr)
@inline _apply_comp_open_only!(::AbstractDomainBC, pop_src, rho_arr, u_arr, p_arr, grid, lat, cparams, ax, side, vc, backend, use_ka, B0_arr) = nothing

"""
    apply_compressible_population_bcs!(pop_src, rho_arr, u_arr, p_arr, grid, lat, bcs,
                                       cparams, vc, backend; use_ka=false, B0_arr=nothing)

Compressible analogue of `apply_population_bcs!` using exact variable-temperature
equilibrium odd differences (`p != rho * cs2`) on moving bounce-back walls, and
perturbation-MHD stress deviators under `SplitB0` when `B0_arr` is provided.
"""
function apply_compressible_population_bcs!(
        pop_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        bcs::DomainBoundaries{1},
        cparams::CompressibleParams{1, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
        B0_arr = nothing,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    lat_k = _gpu_lat(backend, lat)
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(pop_src, grid, Q, backend, use_ka)
    else
        _apply_comp_wall_only!(bcs.faces[1], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka)
        _apply_comp_wall_only!(bcs.faces[2], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka)
        _apply_comp_open_only!(bcs.faces[1], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka, B0_arr)
        _apply_comp_open_only!(bcs.faces[2], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka, B0_arr)
    end
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

function apply_compressible_population_bcs!(
        pop_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        bcs::DomainBoundaries{2},
        cparams::CompressibleParams{2, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
        B0_arr = nothing,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    lat_k = _gpu_lat(backend, lat)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(pop_src, grid, Q, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    _apply_comp_wall_only!(bcs.faces[1], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[2], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[3], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 2, 1, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[4], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 2, 2, vc, backend, use_ka)
    _apply_comp_open_only!(bcs.faces[1], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka, B0_arr)
    _apply_comp_open_only!(bcs.faces[2], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka, B0_arr)
    _apply_comp_open_only!(bcs.faces[3], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 2, 1, vc, backend, use_ka, B0_arr)
    _apply_comp_open_only!(bcs.faces[4], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 2, 2, vc, backend, use_ka, B0_arr)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

function apply_compressible_population_bcs!(
        pop_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        p_arr::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        bcs::DomainBoundaries{3},
        cparams::CompressibleParams{3, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
        B0_arr = nothing,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    lat_k = _gpu_lat(backend, lat)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_sweep!(
            pop_src, grid, Q, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z
        )
    end
    _apply_comp_wall_only!(bcs.faces[1], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[2], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[3], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 2, 1, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[4], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 2, 2, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[5], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 3, 1, vc, backend, use_ka)
    _apply_comp_wall_only!(bcs.faces[6], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 3, 2, vc, backend, use_ka)
    _apply_comp_open_only!(bcs.faces[1], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 1, 1, vc, backend, use_ka, B0_arr)
    _apply_comp_open_only!(bcs.faces[2], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 1, 2, vc, backend, use_ka, B0_arr)
    _apply_comp_open_only!(bcs.faces[3], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 2, 1, vc, backend, use_ka, B0_arr)
    _apply_comp_open_only!(bcs.faces[4], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 2, 2, vc, backend, use_ka, B0_arr)
    _apply_comp_open_only!(bcs.faces[5], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 3, 1, vc, backend, use_ka, B0_arr)
    _apply_comp_open_only!(bcs.faces[6], pop_src, rho_arr, u_arr, p_arr, grid, lat_k, cparams, 3, 2, vc, backend, use_ka, B0_arr)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end
