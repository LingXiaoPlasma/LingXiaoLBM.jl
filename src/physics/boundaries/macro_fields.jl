# ------------------------------------------------------------------------------
# Macroscopic velocity ghost fills (for centered FD grad_u in HRR)
# ------------------------------------------------------------------------------
@inline function _set_u_comp!(u, I::CartesianIndex{1}, a::Int, v)
    @inbounds u[I[1], a] = v
    return nothing
end
@inline function _set_u_comp!(u, I::CartesianIndex{2}, a::Int, v)
    @inbounds u[I[1], I[2], a] = v
    return nothing
end
@inline function _set_u_comp!(u, I::CartesianIndex{3}, a::Int, v)
    @inbounds u[I[1], I[2], I[3], a] = v
    return nothing
end

@inline function _get_u_comp(u, I::CartesianIndex{1}, a::Int)
    @inbounds return u[I[1], a]
end
@inline function _get_u_comp(u, I::CartesianIndex{2}, a::Int)
    @inbounds return u[I[1], I[2], a]
end
@inline function _get_u_comp(u, I::CartesianIndex{3}, a::Int)
    @inbounds return u[I[1], I[2], I[3], a]
end

@inline function _set_ghost_u_cell!(
        u, I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        u_wall::SVector{C, FT}, axis::Int, ::Val{C}
    ) where {D, C, FT}
    # Halfway wall: u_wall = (u_b + u_g)/2 => u_g = 2*u_wall - u_b
    @inbounds for a in 1:C
        _set_u_comp!(u, I_g, a, FT(2) * u_wall[a] - _get_u_comp(u, I_b, a))
    end
    return nothing
end

@inline function _set_ghost_u_cell!(
        u, I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        ::FreeSlipBoundary, axis::Int, ::Val{C}
    ) where {D, C}
    # Normal velocity antisymmetric across halfway wall; tangential symmetric
    @inbounds for a in 1:C
        ub = _get_u_comp(u, I_b, a)
        _set_u_comp!(u, I_g, a, a == axis ? -ub : ub)
    end
    return nothing
end

@inline function _set_ghost_u_cell!(
        u, I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, I_2::CartesianIndex{D},
        ::Val{:extrapolate}, axis::Int, ::Val{C}
    ) where {D, C}
    # Linear extrapolation from boundary node and first interior node so centered FD matches 1-sided
    FT = eltype(u)
    @inbounds for a in 1:C
        _set_u_comp!(u, I_g, a, FT(2) * _get_u_comp(u, I_b, a) - _get_u_comp(u, I_2, a))
    end
    return nothing
end

@inline _vel_bc_spec(bc::WallBounceDomainBC) = bc.u_wall
@inline _vel_bc_spec(bc::FreeSlipBoundary) = bc
@inline _vel_bc_spec(::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary}) = Val(:extrapolate)

@kernel function _vel_face_2d_kernel!(u, bc, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    _set_ghost_u_cell!(
        u, _make_ci_2d(axis, k_g, h + kt), _make_ci_2d(axis, k_b, h + kt), _make_ci_2d(axis, k_2, h + kt),
        bc, axis, vc,
    )
end

@kernel function _vel_face_3d_kernel!(u, bc, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    _set_ghost_u_cell!(
        u, _make_ci_3d(axis, k_g, h + k1, h + k2), _make_ci_3d(axis, k_b, h + k1, h + k2), _make_ci_3d(axis, k_2, h + k1, h + k2),
        bc, axis, vc,
    )
end

const NonPeriodicDomainBC = Union{
    BounceBackBoundary,
    ThermalWallBoundary,
    FreeSlipBoundary,
    RegularizedInflowBoundary,
    RegularizedOutflowBoundary,
    InsulatingWallBoundary,
    ConductingWallBoundary,
}

function _apply_face_vel_bc!(::PeriodicBoundary, u, grid, axis, side, vc, backend, use_ka)
    return nothing
end
@inline _apply_face_vel_bc!(::InternalRankBoundary, u, grid, axis, side, vc, backend, use_ka) = nothing

@kernel function _vel_face_1d_kernel!(u, vspec, k_g::Int, k_b::Int, k_2::Int, vc::Val{C}) where {C}
    idx = @index(Global, Linear)
    if idx == 1
        _set_ghost_u_cell!(u, CartesianIndex(k_g), CartesianIndex(k_b), CartesianIndex(k_2), vspec, 1, vc)
    end
end

function _apply_face_vel_bc!(
        bc::NonPeriodicDomainBC, u, grid::UniformGrid{1, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {FT, C}
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k_g = side == 1 ? h : (h + Nx + 1)
    k_2 = side == 1 ? min(h + 2, h + Nx) : max(h + Nx - 1, h + 1)
    vspec = _vel_bc_spec(bc)
    if !use_ka && backend isa CPU && u isa Array
        _set_ghost_u_cell!(u, CartesianIndex(k_g), CartesianIndex(k_b), CartesianIndex(k_2), vspec, 1, vc)
    else
        k = _vel_face_1d_kernel!(backend)
        k(u, vspec, k_g, k_b, k_2, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_vel_bc!(
        bc::NonPeriodicDomainBC, u, grid::UniformGrid{2, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    vspec = _vel_bc_spec(bc)
    if !use_ka && backend isa CPU && u isa Array
        @_cpu_batch for kt in 1:Nt
            _set_ghost_u_cell!(
                u, _make_ci_2d(axis, k_g, h + kt), _make_ci_2d(axis, k_b, h + kt), _make_ci_2d(axis, k_2, h + kt),
                vspec, axis, vc,
            )
        end
    else
        k = _launch_ka(_vel_face_2d_kernel!, backend, Val(1))
        k(u, vspec, h, N_ax, axis, side, vc; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_vel_bc!(
        bc::NonPeriodicDomainBC, u, grid::UniformGrid{3, FT}, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    k_2 = side == 1 ? min(h + 2, h + N_ax) : max(h + N_ax - 1, h + 1)
    vspec = _vel_bc_spec(bc)
    if !use_ka && backend isa CPU && u isa Array
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            _set_ghost_u_cell!(
                u, _make_ci_3d(axis, k_g, h + k1, h + k2), _make_ci_3d(axis, k_b, h + k1, h + k2), _make_ci_3d(axis, k_2, h + k1, h + k2),
                vspec, axis, vc,
            )
        end
    else
        k = _launch_ka(_vel_face_3d_kernel!, backend, Val(2))
        k(u, vspec, h, N_ax, axis, side, vc; ndrange = (N1, N2))
    end
    return nothing
end

"""
    apply_velocity_bcs!(u, grid, bcs, vc, backend; use_ka=false)

Fill ghost halo values of velocity array `u` (`(N_tot..., C)`) for finite-difference stencils.
"""
function apply_velocity_bcs!(
        u::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        bcs::DomainBoundaries{1},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {FT, C}
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(u, grid, C, backend, use_ka)
    else
        _apply_face_vel_bc!(bcs.faces[1], u, grid, 1, 1, vc, backend, use_ka)
        _apply_face_vel_bc!(bcs.faces[2], u, grid, 1, 2, vc, backend, use_ka)
    end
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

@inline _apply_vel_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary}, u, grid, ax, side, vc, backend, use_ka
) = _apply_face_vel_bc!(bc, u, grid, ax, side, vc, backend, use_ka)
@inline _apply_vel_wall_only!(::AbstractDomainBC, u, grid, ax, side, vc, backend, use_ka) = nothing

@inline _apply_vel_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        SupersonicInflowBoundary,
        ExtrapolationOutflowBoundary,
    },
    u, grid, ax, side, vc, backend, use_ka
) = _apply_face_vel_bc!(bc, u, grid, ax, side, vc, backend, use_ka)
@inline _apply_vel_open_only!(::AbstractDomainBC, u, grid, ax, side, vc, backend, use_ka) = nothing

function apply_velocity_bcs!(
        u::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        bcs::DomainBoundaries{2},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {FT, C}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(u, grid, C, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    _apply_vel_wall_only!(bcs.faces[1], u, grid, 1, 1, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[2], u, grid, 1, 2, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[3], u, grid, 2, 1, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[4], u, grid, 2, 2, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[1], u, grid, 1, 1, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[2], u, grid, 1, 2, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[3], u, grid, 2, 1, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[4], u, grid, 2, 2, vc, backend, use_ka)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

function apply_velocity_bcs!(
        u::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        bcs::DomainBoundaries{3},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {FT, C}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_sweep!(
            u, grid, C, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z
        )
    end
    _apply_vel_wall_only!(bcs.faces[1], u, grid, 1, 1, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[2], u, grid, 1, 2, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[3], u, grid, 2, 1, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[4], u, grid, 2, 2, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[5], u, grid, 3, 1, vc, backend, use_ka)
    _apply_vel_wall_only!(bcs.faces[6], u, grid, 3, 2, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[1], u, grid, 1, 1, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[2], u, grid, 1, 2, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[3], u, grid, 2, 1, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[4], u, grid, 2, 2, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[5], u, grid, 3, 1, vc, backend, use_ka)
    _apply_vel_open_only!(bcs.faces[6], u, grid, 3, 2, vc, backend, use_ka)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

@inline _mag_macro_bc_proxy(bc::PeriodicBoundary, ::Type{FT}, ::Val{C}) where {FT, C} = bc
@inline _mag_macro_bc_proxy(bc::InternalRankBoundary, ::Type{FT}, ::Val{C}) where {FT, C} = bc
@inline _mag_macro_bc_proxy(bc::FreeSlipBoundary, ::Type{FT}, ::Val{C}) where {FT, C} = bc
@inline _mag_macro_bc_proxy(bc::InsulatingWallBoundary{C, FT}, ::Type{FT}, ::Val{C}) where {FT, C} =
    BounceBackBoundary{C, FT}(bc.B_wall)
@inline _mag_macro_bc_proxy(bc::SupersonicInflowBoundary{C, FT, Nothing}, ::Type{FT}, ::Val{C}) where {FT, C} =
    SupersonicInflowBoundary{C, FT, Nothing}(zero(FT), bc.B_in, zero(FT), bc.B_in, zero(FT), nothing)
@inline _mag_macro_bc_proxy(::AbstractDomainBC, ::Type{FT}, ::Val{C}) where {FT, C} =
    ExtrapolationOutflowBoundary{FT}(0, zero(FT))

@inline function _set_cond_mag_cell!(B_arr, I_g::CartesianIndex{D}, I_b::CartesianIndex{D}, Bn_wall::FT, axis::Int, ::Val{C}) where {D, C, FT}
    @inbounds for a in 1:C
        bv = _get_u_comp(B_arr, I_b, a)
        _set_u_comp!(B_arr, I_g, a, a == axis ? (FT(2) * Bn_wall - bv) : bv)
    end
    return nothing
end

@kernel function _cond_mag_face_1d_kernel!(B_arr, Bn_wall::FT, k_g::Int, k_b::Int, vc::Val{C}) where {FT, C}
    idx = @index(Global, Linear)
    if idx == 1
        _set_cond_mag_cell!(B_arr, CartesianIndex(k_g), CartesianIndex(k_b), Bn_wall, 1, vc)
    end
end

@kernel function _cond_mag_face_2d_kernel!(B_arr, Bn_wall::FT, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {FT, C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _set_cond_mag_cell!(B_arr, _make_ci_2d(axis, k_g, h + kt), _make_ci_2d(axis, k_b, h + kt), Bn_wall, axis, vc)
end

@kernel function _cond_mag_face_3d_kernel!(B_arr, Bn_wall::FT, h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {FT, C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _set_cond_mag_cell!(B_arr, _make_ci_3d(axis, k_g, h + k1, h + k2), _make_ci_3d(axis, k_b, h + k1, h + k2), Bn_wall, axis, vc)
end

@inline function _apply_face_mag_field_bc!(
        bc::ConductingWallBoundary{C, FT}, B_arr, grid::UniformGrid{1, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    if bc.Bn_wall == zero(FT)
        _apply_face_vel_bc!(FreeSlipBoundary(), B_arr, grid, axis, side, vc, backend, use_ka)
        return nothing
    end
    h = grid.halo
    Nx = grid.N[1]
    k_b = side == 1 ? (h + 1) : (h + Nx)
    k_g = side == 1 ? h : (h + Nx + 1)
    if !use_ka && backend isa CPU && B_arr isa Array
        _set_cond_mag_cell!(B_arr, CartesianIndex(k_g), CartesianIndex(k_b), bc.Bn_wall, 1, vc)
    else
        k = _cond_mag_face_1d_kernel!(backend)
        k(B_arr, bc.Bn_wall, k_g, k_b, vc; ndrange = (1,))
    end
    return nothing
end

@inline function _apply_face_mag_field_bc!(
        bc::ConductingWallBoundary{C, FT}, B_arr, grid::UniformGrid{2, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    if bc.Bn_wall == zero(FT)
        _apply_face_vel_bc!(FreeSlipBoundary(), B_arr, grid, axis, side, vc, backend, use_ka)
        return nothing
    end
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt = grid.N[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    if !use_ka && backend isa CPU && B_arr isa Array
        args = (B_arr, bc.Bn_wall, h, k_g, k_b, axis)
        @_cpu_batch for kt in 1:Nt
            _set_cond_mag_cell!(
                args[1], _make_ci_2d(args[6], args[4], args[3] + kt),
                _make_ci_2d(args[6], args[5], args[3] + kt), args[2], args[6], vc,
            )
        end
    else
        k = _launch_ka(_cond_mag_face_2d_kernel!, backend, Val(1))
        k(B_arr, bc.Bn_wall, h, N_ax, axis, side, vc; ndrange = (Nt,))
    end
    return nothing
end

@inline function _apply_face_mag_field_bc!(
        bc::ConductingWallBoundary{C, FT}, B_arr, grid::UniformGrid{3, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {FT, C}
    if bc.Bn_wall == zero(FT)
        _apply_face_vel_bc!(FreeSlipBoundary(), B_arr, grid, axis, side, vc, backend, use_ka)
        return nothing
    end
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1, N2 = grid.N[t1], grid.N[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    if !use_ka && backend isa CPU && B_arr isa Array
        args = (B_arr, bc.Bn_wall, h, k_g, k_b, axis, N1)
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, args[7])
            k2 = fld1(lin, args[7])
            _set_cond_mag_cell!(
                args[1], _make_ci_3d(args[6], args[4], args[3] + k1, args[3] + k2),
                _make_ci_3d(args[6], args[5], args[3] + k1, args[3] + k2), args[2], args[6], vc,
            )
        end
    else
        k = _launch_ka(_cond_mag_face_3d_kernel!, backend, Val(2))
        k(B_arr, bc.Bn_wall, h, N_ax, axis, side, vc; ndrange = (N1, N2))
    end
    return nothing
end

@inline function _copy_split_B_cell!(B_arr, B0_arr, I_dst::CartesianIndex{D}, I_src::CartesianIndex{D}, ::Val{C}) where {D, C}
    @inbounds for a in 1:C
        _set_u_comp!(B_arr, I_dst, a, _get_u_comp(B_arr, I_src, a) + _get_u_comp(B0_arr, I_src, a) - _get_u_comp(B0_arr, I_dst, a))
    end
    return nothing
end

@kernel function _extrap_split_B_1d_kernel!(B_arr, @Const(B0_arr), k_b::Int, k0::Int, vc::Val{C}) where {C}
    g = @index(Global, Linear)
    _copy_split_B_cell!(B_arr, B0_arr, CartesianIndex(k0 + g), CartesianIndex(k_b), vc)
end

@kernel function _extrap_split_B_2d_kernel!(B_arr, @Const(B0_arr), h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, kt)
    @inbounds for g in 1:h
        _copy_split_B_cell!(B_arr, B0_arr, _make_ci_2d(axis, k0 + g, kt), I_b, vc)
    end
end

@kernel function _extrap_split_B_3d_kernel!(B_arr, @Const(B0_arr), h::Int, N_ax::Int, axis::Int, side::Int, vc::Val{C}) where {C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k0 = side == 1 ? 0 : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, k1, k2)
    @inbounds for g in 1:h
        _copy_split_B_cell!(B_arr, B0_arr, _make_ci_3d(axis, k0 + g, k1, k2), I_b, vc)
    end
end

@inline function _apply_face_mag_field_bc!(
        bc::ExtrapolationOutflowBoundary, B_arr, grid::UniformGrid{1, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        B0_arr = nothing,
    ) where {FT, C}
    if bc.extrapolate_total_B && B0_arr !== nothing
        h = grid.halo
        k_b = side == 1 ? (h + 1) : (h + grid.N[1])
        k0 = side == 1 ? 0 : (h + grid.N[1])
        if !use_ka && backend isa CPU && B_arr isa Array
            I_b = CartesianIndex(k_b)
            for g in 1:h
                _copy_split_B_cell!(B_arr, B0_arr, CartesianIndex(k0 + g), I_b, vc)
            end
        else
            k = _extrap_split_B_1d_kernel!(backend)
            k(B_arr, B0_arr, k_b, k0, vc; ndrange = (h,))
        end
        return nothing
    end
    proxy = _mag_macro_bc_proxy(bc, FT, vc)
    _apply_face_vel_bc!(proxy, B_arr, grid, axis, side, vc, backend, use_ka)
    return nothing
end

@inline function _apply_face_mag_field_bc!(
        bc::ExtrapolationOutflowBoundary, B_arr, grid::UniformGrid{2, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        B0_arr = nothing,
    ) where {FT, C}
    if bc.extrapolate_total_B && B0_arr !== nothing
        h = grid.halo
        N_ax = grid.N[axis]
        t_ax = axis == 1 ? 2 : 1
        Nt_tot = grid.N_tot[t_ax]
        k_b = side == 1 ? (h + 1) : (h + N_ax)
        k0 = side == 1 ? 0 : (h + N_ax)
        if !use_ka && backend isa CPU && B_arr isa Array
            args = (B_arr, B0_arr, h, k_b, k0, axis)
            @_cpu_batch for kt in 1:Nt_tot
                I_b = _make_ci_2d(args[6], args[4], kt)
                for g in 1:args[3]
                    _copy_split_B_cell!(args[1], args[2], _make_ci_2d(args[6], args[5] + g, kt), I_b, vc)
                end
            end
        else
            k = _launch_ka(_extrap_split_B_2d_kernel!, backend, Val(1))
            k(B_arr, B0_arr, h, N_ax, axis, side, vc; ndrange = (Nt_tot,))
        end
        return nothing
    end
    proxy = _mag_macro_bc_proxy(bc, FT, vc)
    _apply_face_vel_bc!(proxy, B_arr, grid, axis, side, vc, backend, use_ka)
    return nothing
end

@inline function _apply_face_mag_field_bc!(
        bc::ExtrapolationOutflowBoundary, B_arr, grid::UniformGrid{3, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool;
        B0_arr = nothing,
    ) where {FT, C}
    if bc.extrapolate_total_B && B0_arr !== nothing
        h = grid.halo
        N_ax = grid.N[axis]
        t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
        N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
        k_b = side == 1 ? (h + 1) : (h + N_ax)
        k0 = side == 1 ? 0 : (h + N_ax)
        if !use_ka && backend isa CPU && B_arr isa Array
            args = (B_arr, B0_arr, h, k_b, k0, axis, N1_tot)
            @_cpu_batch for lin in 1:(N1_tot * N2_tot)
                k1 = mod1(lin, args[7])
                k2 = fld1(lin, args[7])
                I_b = _make_ci_3d(args[6], args[4], k1, k2)
                for g in 1:args[3]
                    _copy_split_B_cell!(args[1], args[2], _make_ci_3d(args[6], args[5] + g, k1, k2), I_b, vc)
                end
            end
        else
            k = _launch_ka(_extrap_split_B_3d_kernel!, backend, Val(2))
            k(B_arr, B0_arr, h, N_ax, axis, side, vc; ndrange = (N1_tot, N2_tot))
        end
        return nothing
    end
    proxy = _mag_macro_bc_proxy(bc, FT, vc)
    _apply_face_vel_bc!(proxy, B_arr, grid, axis, side, vc, backend, use_ka)
    return nothing
end

@inline function _apply_face_mag_field_bc!(
        bc::AbstractDomainBC, B_arr, grid::UniformGrid{D, FT},
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {D, FT, C}
    proxy = _mag_macro_bc_proxy(bc, FT, vc)
    _apply_face_vel_bc!(proxy, B_arr, grid, axis, side, vc, backend, use_ka)
    return nothing
end

@inline _apply_mag_field_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary}, B_arr, B0_arr, grid, ax, side, vc, backend, use_ka
) = _apply_face_mag_field_bc!(bc, B_arr, grid, ax, side, vc, backend, use_ka)
@inline _apply_mag_field_wall_only!(::AbstractDomainBC, B_arr, B0_arr, grid, ax, side, vc, backend, use_ka) = nothing

@inline _apply_mag_field_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        SupersonicInflowBoundary,
    },
    B_arr, B0_arr, grid, ax, side, vc, backend, use_ka
) = _apply_face_mag_field_bc!(bc, B_arr, grid, ax, side, vc, backend, use_ka)
@inline _apply_mag_field_open_only!(
    bc::ExtrapolationOutflowBoundary,
    B_arr, B0_arr, grid, ax, side, vc, backend, use_ka
) = _apply_face_mag_field_bc!(bc, B_arr, grid, ax, side, vc, backend, use_ka; B0_arr = B0_arr)
@inline _apply_mag_field_open_only!(::AbstractDomainBC, B_arr, B0_arr, grid, ax, side, vc, backend, use_ka) = nothing

"""
    apply_magnetic_field_bcs!(B_arr, grid, bcs, vc, backend; use_ka=false, B0_arr=nothing)

Populate ghost-layer magnetic field values `B_arr` on all domain faces for centered
finite-difference current density `J = (∇ × B₁) / μ₀` (Hall MHD) in isothermal runs.
When `B0_arr` is supplied with `ExtrapolationOutflowBoundary`, extrapolates total `B = B₁ + B₀`.
"""
function apply_magnetic_field_bcs!(
        B_arr::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        bcs::DomainBoundaries{1},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
        B0_arr = nothing,
    ) where {FT, C}
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(B_arr, grid, C, backend, use_ka)
    else
        for (side, f) in ((1, bcs.faces[1]), (2, bcs.faces[2]))
            if f isa ExtrapolationOutflowBoundary
                _apply_face_mag_field_bc!(f, B_arr, grid, 1, side, vc, backend, use_ka; B0_arr = B0_arr)
            else
                _apply_face_mag_field_bc!(f, B_arr, grid, 1, side, vc, backend, use_ka)
            end
        end
    end
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

function apply_magnetic_field_bcs!(
        B_arr::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        bcs::DomainBoundaries{2},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
        B0_arr = nothing,
    ) where {FT, C}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(B_arr, grid, C, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    _apply_mag_field_wall_only!(bcs.faces[1], B_arr, B0_arr, grid, 1, 1, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[2], B_arr, B0_arr, grid, 1, 2, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[3], B_arr, B0_arr, grid, 2, 1, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[4], B_arr, B0_arr, grid, 2, 2, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[1], B_arr, B0_arr, grid, 1, 1, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[2], B_arr, B0_arr, grid, 1, 2, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[3], B_arr, B0_arr, grid, 2, 1, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[4], B_arr, B0_arr, grid, 2, 2, vc, backend, use_ka)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

function apply_magnetic_field_bcs!(
        B_arr::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        bcs::DomainBoundaries{3},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
        B0_arr = nothing,
    ) where {FT, C}
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    per_z = bcs.faces[5] isa PeriodicBoundary
    if per_x || per_y || per_z
        _apply_periodic_sweep!(
            B_arr, grid, C, backend, use_ka; per_x = per_x, per_y = per_y, per_z = per_z
        )
    end
    _apply_mag_field_wall_only!(bcs.faces[1], B_arr, B0_arr, grid, 1, 1, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[2], B_arr, B0_arr, grid, 1, 2, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[3], B_arr, B0_arr, grid, 2, 1, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[4], B_arr, B0_arr, grid, 2, 2, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[5], B_arr, B0_arr, grid, 3, 1, vc, backend, use_ka)
    _apply_mag_field_wall_only!(bcs.faces[6], B_arr, B0_arr, grid, 3, 2, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[1], B_arr, B0_arr, grid, 1, 1, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[2], B_arr, B0_arr, grid, 1, 2, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[3], B_arr, B0_arr, grid, 2, 1, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[4], B_arr, B0_arr, grid, 2, 2, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[5], B_arr, B0_arr, grid, 3, 1, vc, backend, use_ka)
    _apply_mag_field_open_only!(bcs.faces[6], B_arr, B0_arr, grid, 3, 2, vc, backend, use_ka)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end
