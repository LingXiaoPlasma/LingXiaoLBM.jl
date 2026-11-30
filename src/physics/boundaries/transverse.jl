# ------------------------------------------------------------------------------
# Transverse auxiliary distribution ϕ_{a,k} boundary conditions (C > D)
# ------------------------------------------------------------------------------
@inline function _cell_phi_abb!(
        phi_src,
        rho_arr,
        I_b::CartesianIndex{D},
        lat_t::VelocitySet{D, Qt, FT},
        u_wall_a::FT,
        axis::Int,
        inward_sign::Int,
    ) where {D, Qt, FT}
    rho_b = _get_rho(rho_arr, I_b)
    pref = FT(2) * rho_b * u_wall_a
    @inbounds for k in 1:Qt
        if lat_t.c[axis, k] * inward_sign > 0
            I_g = _shift_ci(I_b, lat_t, k)
            ok = lat_t.opp[k]
            val = @_fma(pref, lat_t.w[k], -_get_pop(phi_src, I_b, ok))
            _set_pop!(phi_src, I_g, k, val)
        end
    end
    return nothing
end

@inline function _cell_phi_reg_bc!(
        phi_src,
        rho_arr,
        u_arr,
        B_arr,
        B0_arr,
        inv_mu0::FT,
        I_b::CartesianIndex{D},
        lat_t::VelocitySet{D, Qt, FT},
        spec,
        axis::Int,
        inward_sign::Int,
        t1::Int,
        t2::Int,
        a_comp::Int,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
    ) where {D, Qt, C, FT, HasMHD, SplitB0}
    phi_known = SVector{Qt, FT}(
        ntuple(Val(Qt)) do k
            if lat_t.c[axis, k] * inward_sign <= 0
                _get_pop(phi_src, _shift_ci(I_b, lat_t, k), k)
            else
                zero(FT)
            end
        end,
    )

    rho_b, u_b = if spec isa RegularizedOutflowBoundary
        rho_out = spec.rho_out
        u_adj = _read_u_vec(u_arr, _adj_interior_ci(I_b, axis, inward_sign), vc)
        u_vec = spec.extrapolate_tangential ? u_adj : zero(SVector{C, FT})
        (rho_out, u_vec)
    else
        u_w = _inflow_vec(spec, t1, t2, vc, FT)
        (_get_rho(rho_arr, I_b), u_w)
    end

    B_b = HasMHD ? _read_u_vec(B_arr, I_b, vc) : zero(SVector{C, FT})
    B0_b = (HasMHD && SplitB0) ? _read_u_vec(B0_arr, I_b, vc) : zero(SVector{C, FT})
    @inbounds u_ba = u_b[a_comp]
    @inbounds B_ba = B_b[a_comp]
    @inbounds B0_ba = B0_b[a_comp]
    flux_a = compute_transverse_flux(
        rho_b, u_ba, u_b, B_ba, B_b, B0_ba, B0_b, inv_mu0, Val(D), vmhd, vsplit
    )
    rho_ua = rho_b * u_ba
    phi_eq = SVector{Qt, FT}(
        ntuple(k -> equilibrium_transverse(lat_t, k, rho_ua, flux_a), Val(Qt)),
    )

    @inbounds for k in 1:Qt
        if lat_t.c[axis, k] * inward_sign > 0
            ok = lat_t.opp[k]
            phi_reg = phi_eq[k] - (phi_known[ok] - phi_eq[ok])
            _set_pop!(phi_src, _shift_ci(I_b, lat_t, k), k, phi_reg)
        end
    end
    return nothing
end

@kernel function _phi_abb_face_2d_kernel!(
        phi_src, @Const(rho_arr), lat_t::VelocitySet{2, Qt, FT}, u_wall_a::FT,
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Qt, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_phi_abb!(phi_src, rho_arr, I_b, lat_t, u_wall_a, axis, inward_sign)
end

@kernel function _phi_reg_arr_2d_kernel!(
        phi_src, @Const(rho_arr), @Const(u_arr), B_arr, B0_arr, inv_mu0::FT,
        lat_t::VelocitySet{2, Qt, FT}, @Const(prof), h::Int, N_ax::Int, axis::Int, side::Int,
        inward_sign::Int, t2_dummy::Int, a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}
    ) where {Qt, FT, C, HasMHD, SplitB0}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_phi_reg_bc!(
        phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, I_b, lat_t, prof,
        axis, inward_sign, kt, t2_dummy, a_comp, vc, vmhd, vsplit,
    )
end

@kernel function _phi_reg_const_2d_kernel!(
        phi_src, @Const(rho_arr), @Const(u_arr), B_arr, B0_arr, inv_mu0::FT,
        lat_t::VelocitySet{2, Qt, FT}, spec, h::Int, N_ax::Int, axis::Int, side::Int,
        inward_sign::Int, t2_dummy::Int, a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}
    ) where {Qt, FT, C, HasMHD, SplitB0}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_phi_reg_bc!(
        phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, I_b, lat_t, spec,
        axis, inward_sign, kt, t2_dummy, a_comp, vc, vmhd, vsplit,
    )
end

function _apply_face_phi_bc!(
        ::PeriodicBoundary, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t,
        axis::Int, side::Int, a_comp::Int, vc, vmhd, vsplit, backend, use_ka::Bool
    )
    return nothing
end
@inline function _apply_face_phi_bc!(
        ::InternalRankBoundary, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t,
        axis::Int, side::Int, a_comp::Int, vc, vmhd, vsplit, backend, use_ka::Bool
    )
    return nothing
end

@kernel function _phi_abb_face_1d_kernel!(
        phi_src, @Const(rho_arr), lat_t::VelocitySet{1, Qt, FT}, u_wa::FT, k_b::Int, inward_sign::Int
    ) where {Qt, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_phi_abb!(phi_src, rho_arr, CartesianIndex(k_b), lat_t, u_wa, 1, inward_sign)
    end
end

function _apply_face_phi_bc!(
        bc::WallBounceDomainBC, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0,
        grid::UniformGrid{1, FT}, lat_t::VelocitySet{1, Qt, FT},
        axis::Int, side::Int, a_comp::Int, vc::Val{C}, vmhd, vsplit, backend, use_ka::Bool
    ) where {Qt, FT, C}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    @inbounds u_wa = FT(bc.u_wall[a_comp])
    if !use_ka && backend isa CPU && phi_src isa Array
        _cell_phi_abb!(phi_src, rho_arr, CartesianIndex(k_b), lat_t, u_wa, 1, inward)
    else
        k = _phi_abb_face_1d_kernel!(backend)
        k(phi_src, rho_arr, lat_t, u_wa, k_b, inward; ndrange = (1,))
    end
    return nothing
end

function _apply_face_phi_bc!(
        bc::WallBounceDomainBC, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0,
        grid::UniformGrid{2, FT}, lat_t::VelocitySet{2, Qt, FT},
        axis::Int, side::Int, a_comp::Int, vc::Val{C}, vmhd, vsplit, backend, use_ka::Bool
    ) where {Qt, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    @inbounds u_wa = FT(bc.u_wall[a_comp])
    if !use_ka && backend isa CPU && phi_src isa Array
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(axis, k_b, h + kt)
            _cell_phi_abb!(phi_src, rho_arr, I_b, lat_t, u_wa, axis, inward)
        end
    else
        k = _launch_ka(_phi_abb_face_2d_kernel!, backend, Val(1))
        k(phi_src, rho_arr, lat_t, u_wa, h, N_ax, axis, side, inward; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_phi_bc!(
        ::FreeSlipBoundary, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0,
        grid::UniformGrid{1, FT}, lat_t::VelocitySet{1, Qt, FT},
        axis::Int, side::Int, a_comp::Int, vc::Val{C}, vmhd, vsplit, backend, use_ka::Bool
    ) where {Qt, FT, C}
    _apply_face_pop_bc!(FreeSlipBoundary(), phi_src, rho_arr, u_arr, grid, lat_t, axis, side, vc, backend, use_ka)
    return nothing
end

function _apply_face_phi_bc!(
        ::FreeSlipBoundary, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0,
        grid::UniformGrid{2, FT}, lat_t::VelocitySet{2, Qt, FT},
        axis::Int, side::Int, a_comp::Int, vc::Val{C}, vmhd, vsplit, backend, use_ka::Bool
    ) where {Qt, FT, C}
    _apply_face_pop_bc!(FreeSlipBoundary(), phi_src, rho_arr, u_arr, grid, lat_t, axis, side, vc, backend, use_ka)
    return nothing
end

@kernel function _phi_reg_1d_kernel!(
        phi_src, @Const(rho_arr), @Const(u_arr), @Const(B_arr), @Const(B0_arr), inv_mu0::FT,
        lat_t::VelocitySet{1, Qt, FT}, spec, k_b::Int, inward_sign::Int, a_comp::Int,
        vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}
    ) where {Qt, FT, C, HasMHD, SplitB0}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_phi_reg_bc!(
            phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, CartesianIndex(k_b), lat_t, spec,
            1, inward_sign, 1, 1, a_comp, vc, vmhd, vsplit,
        )
    end
end

function _apply_face_phi_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0::FT,
        grid::UniformGrid{1, FT}, lat_t::VelocitySet{1, Qt, FT},
        axis::Int, side::Int, a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}, backend, use_ka::Bool
    ) where {Qt, FT, C, HasMHD, SplitB0}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    spec = _pop_reg_spec(bc)
    if !use_ka && backend isa CPU && phi_src isa Array
        _cell_phi_reg_bc!(
            phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, CartesianIndex(k_b), lat_t, spec,
            1, inward, 1, 1, a_comp, vc, vmhd, vsplit,
        )
    else
        k = _phi_reg_1d_kernel!(backend)
        k(
            phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, lat_t, spec, k_b, inward,
            a_comp, vc, vmhd, vsplit; ndrange = (1,),
        )
    end
    return nothing
end

function _apply_face_phi_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0::FT,
        grid::UniformGrid{2, FT}, lat_t::VelocitySet{2, Qt, FT},
        axis::Int, side::Int, a_comp::Int, vc::Val{C}, vmhd::Val{HasMHD}, vsplit::Val{SplitB0}, backend, use_ka::Bool
    ) where {Qt, FT, C, HasMHD, SplitB0}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    inward = side == 1 ? 1 : -1
    spec = _pop_reg_spec(bc)
    if !use_ka && backend isa CPU && phi_src isa Array
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(axis, k_b, h + kt)
            _cell_phi_reg_bc!(
                phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, I_b, lat_t, spec,
                axis, inward, kt, 1, a_comp, vc, vmhd, vsplit,
            )
        end
    else
        k = spec isa AbstractArray ? _launch_ka(_phi_reg_arr_2d_kernel!, backend, Val(1)) : _launch_ka(_phi_reg_const_2d_kernel!, backend, Val(1))
        k(
            phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, lat_t, spec,
            h, N_ax, axis, side, inward, 1, a_comp, vc, vmhd, vsplit; ndrange = (Nt,),
        )
    end
    return nothing
end

@inline _apply_phi_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary},
    phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka
) = _apply_face_phi_bc!(bc, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka)
@inline _apply_phi_wall_only!(::AbstractDomainBC, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka) = nothing

@inline _apply_phi_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        ExtrapolationOutflowBoundary,
    },
    phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift
) = _apply_face_phi_bc!(bc, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka)
@inline _apply_phi_open_only!(
    bc::SupersonicInflowBoundary,
    phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift
) = _apply_face_phi_bc!(
    bc, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka;
    u_shift = u_shift,
)
@inline _apply_phi_open_only!(::AbstractDomainBC, phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t, ax, side, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift) = nothing

"""
    apply_transverse_bcs!(phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_t,
                          bcs, a_comp, vc, vmhd, vsplit, backend; use_ka=false, u_shift=zero)

Apply ghost halo boundary conditions for transverse auxiliary momentum distribution `ϕ_{a,k}`.
"""
function apply_transverse_bcs!(
        phi_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        inv_mu0::FT,
        grid::UniformGrid{1, FT},
        lat_t::VelocitySet{1, Qt, FT},
        bcs::DomainBoundaries{1},
        a_comp::Int,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
        backend;
        use_ka::Bool = false,
        u_shift::SVector{C, FT} = zero(SVector{C, FT}),
    ) where {Qt, FT, C, HasMHD, SplitB0}
    lat_tk = _gpu_lat(backend, lat_t)
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(phi_src, grid, Qt, backend, use_ka)
    else
        _apply_phi_open_only!(bcs.faces[1], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_tk, 1, 1, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift)
        _apply_phi_open_only!(bcs.faces[2], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_tk, 1, 2, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift)
        _apply_phi_wall_only!(bcs.faces[1], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_tk, 1, 1, a_comp, vc, vmhd, vsplit, backend, use_ka)
        _apply_phi_wall_only!(bcs.faces[2], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_tk, 1, 2, a_comp, vc, vmhd, vsplit, backend, use_ka)
    end
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

function apply_transverse_bcs!(
        phi_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        B_arr::AbstractArray{FT},
        B0_arr::AbstractArray{FT},
        inv_mu0::FT,
        grid::UniformGrid{2, FT},
        lat_t::VelocitySet{2, Qt, FT},
        bcs::DomainBoundaries{2},
        a_comp::Int,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
        backend;
        use_ka::Bool = false,
        u_shift::SVector{C, FT} = zero(SVector{C, FT}),
    ) where {Qt, FT, C, HasMHD, SplitB0}
    lat_tk = _gpu_lat(backend, lat_t)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(phi_src, grid, Qt, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    _apply_phi_wall_only!(bcs.faces[1], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_tk, 1, 1, a_comp, vc, vmhd, vsplit, backend, use_ka)
    _apply_phi_wall_only!(bcs.faces[2], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_tk, 1, 2, a_comp, vc, vmhd, vsplit, backend, use_ka)
    _apply_phi_wall_only!(bcs.faces[3], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_tk, 2, 1, a_comp, vc, vmhd, vsplit, backend, use_ka)
    _apply_phi_wall_only!(bcs.faces[4], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_tk, 2, 2, a_comp, vc, vmhd, vsplit, backend, use_ka)
    _apply_phi_open_only!(bcs.faces[1], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_tk, 1, 1, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift)
    _apply_phi_open_only!(bcs.faces[2], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_tk, 1, 2, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift)
    _apply_phi_open_only!(bcs.faces[3], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_tk, 2, 1, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift)
    _apply_phi_open_only!(bcs.faces[4], phi_src, rho_arr, u_arr, B_arr, B0_arr, inv_mu0, grid, lat_tk, 2, 2, a_comp, vc, vmhd, vsplit, backend, use_ka, u_shift)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end
