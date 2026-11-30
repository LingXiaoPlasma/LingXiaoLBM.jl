# ------------------------------------------------------------------------------
# Halfway Bounce-Back & Free-Slip cell helpers (unified over D ∈ {1, 2, 3})
# ------------------------------------------------------------------------------
@inline function _make_ci_2d(axis::Int, k_b::Int, kt::Int)
    return axis == 1 ? CartesianIndex(k_b, kt) : CartesianIndex(kt, k_b)
end

@inline function _make_ci_3d(axis::Int, k_b::Int, k1::Int, k2::Int)
    if axis == 1
        return CartesianIndex(k_b, k1, k2)
    elseif axis == 2
        return CartesianIndex(k1, k_b, k2)
    else
        return CartesianIndex(k1, k2, k_b)
    end
end

@inline function _shift_ci(I::CartesianIndex{1}, lat::VelocitySet{1}, q::Int)
    return @inbounds CartesianIndex(I[1] - lat.c[1, q])
end
@inline function _shift_ci(I::CartesianIndex{2}, lat::VelocitySet{2}, q::Int)
    return @inbounds CartesianIndex(I[1] - lat.c[1, q], I[2] - lat.c[2, q])
end
@inline function _shift_ci(I::CartesianIndex{3}, lat::VelocitySet{3}, q::Int)
    return @inbounds CartesianIndex(I[1] - lat.c[1, q], I[2] - lat.c[2, q], I[3] - lat.c[3, q])
end

@inline function _shift_tan_ci(I::CartesianIndex{1}, ::VelocitySet{1}, ::Int, ::Int)
    return I
end
@inline function _shift_tan_ci(I::CartesianIndex{2}, lat::VelocitySet{2}, axis::Int, q::Int)
    @inbounds return axis == 1 ? CartesianIndex(I[1], I[2] - lat.c[2, q]) :
        CartesianIndex(I[1] - lat.c[1, q], I[2])
end
@inline function _shift_tan_ci(I::CartesianIndex{3}, lat::VelocitySet{3}, axis::Int, q::Int)
    @inbounds if axis == 1
        return CartesianIndex(I[1], I[2] - lat.c[2, q], I[3] - lat.c[3, q])
    elseif axis == 2
        return CartesianIndex(I[1] - lat.c[1, q], I[2], I[3] - lat.c[3, q])
    else
        return CartesianIndex(I[1] - lat.c[1, q], I[2] - lat.c[2, q], I[3])
    end
end

@inline _get_pop(arr, I::CartesianIndex{1}, q::Int) = @inbounds arr[I[1], q]
@inline _get_pop(arr, I::CartesianIndex{2}, q::Int) = @inbounds arr[I[1], I[2], q]
@inline _get_pop(arr, I::CartesianIndex{3}, q::Int) = @inbounds arr[I[1], I[2], I[3], q]

@inline _set_pop!(arr, I::CartesianIndex{1}, q::Int, v) = (@inbounds arr[I[1], q] = v; nothing)
@inline _set_pop!(arr, I::CartesianIndex{2}, q::Int, v) = (@inbounds arr[I[1], I[2], q] = v; nothing)
@inline _set_pop!(arr, I::CartesianIndex{3}, q::Int, v) = (@inbounds arr[I[1], I[2], I[3], q] = v; nothing)

@inline _get_rho(arr, I::CartesianIndex{1}) = @inbounds arr[I[1]]
@inline _get_rho(arr, I::CartesianIndex{2}) = @inbounds arr[I[1], I[2]]
@inline _get_rho(arr, I::CartesianIndex{3}) = @inbounds arr[I[1], I[2], I[3]]

@inline function _cell_bounce_back!(
        pop_src,
        rho_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        u_wall::SVector{C, FT},
        axis::Int,
        inward_sign::Int,
    ) where {D, Q, C, FT}
    rho_b = _get_rho(rho_arr, I_b)
    pref = FT(2) * rho_b * lat.inv_cs2
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            I_g = _shift_ci(I_b, lat, q)
            oq = lat.opp[q]
            c_dot_u = zero(FT)
            for d in 1:D
                c_dot_u = @_fma(FT(lat.c[d, q]), u_wall[d], c_dot_u)
            end
            val = _get_pop(pop_src, I_b, oq) + pref * lat.w[q] * c_dot_u
            _set_pop!(pop_src, I_g, q, val)
        end
    end
    return nothing
end

@inline function _cell_free_slip!(
        pop_src,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        axis::Int,
        inward_sign::Int,
    ) where {D, Q, FT}
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            I_g = _shift_ci(I_b, lat, q)
            I_tan = _shift_tan_ci(I_b, lat, axis, q)
            qr = refl[q]
            _set_pop!(pop_src, I_g, q, _get_pop(pop_src, I_tan, qr))
        end
    end
    return nothing
end

@inline function _direct_free_slip_cell!(
        pop_src,
        I_g::CartesianIndex{D},
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        refl::SVector{Q, Int},
        axis::Int,
        inward_sign::Int,
    ) where {D, Q, FT}
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            _set_pop!(pop_src, I_g, q, _get_pop(pop_src, I_b, refl[q]))
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Regularized Inflow / Outflow ghost-slot reconstruction (Latt & Chopard 2008)
# ------------------------------------------------------------------------------
@inline _read_profile_2d(prof, kt::Int, ::Val{C}) where {C} =
    SVector{C, eltype(prof)}(ntuple(a -> @inbounds(prof[kt, a]), Val(C)))
@inline _read_profile_3d(prof, k1::Int, k2::Int, ::Val{C}) where {C} =
    SVector{C, eltype(prof)}(ntuple(a -> @inbounds(prof[k1, k2, a]), Val(C)))

@inline function _inflow_vec(prof::SVector{C, FT}, ::Int, ::Int, ::Val{C}, ::Type{FT}) where {C, FT}
    return prof
end
@inline function _inflow_vec(prof::AbstractArray{FT, 2}, k1::Int, ::Int, vc::Val{C}, ::Type{FT}) where {C, FT}
    return _read_profile_2d(prof, k1, vc)
end
@inline function _inflow_vec(prof::AbstractArray{FT, 3}, k1::Int, k2::Int, vc::Val{C}, ::Type{FT}) where {C, FT}
    return _read_profile_3d(prof, k1, k2, vc)
end

@inline function _adj_interior_ci(I::CartesianIndex{1}, ::Int, s::Int)
    return CartesianIndex(I[1] + s)
end
@inline function _adj_interior_ci(I::CartesianIndex{2}, axis::Int, s::Int)
    return axis == 1 ? CartesianIndex(I[1] + s, I[2]) : CartesianIndex(I[1], I[2] + s)
end
@inline function _adj_interior_ci(I::CartesianIndex{3}, axis::Int, s::Int)
    if axis == 1
        return CartesianIndex(I[1] + s, I[2], I[3])
    elseif axis == 2
        return CartesianIndex(I[1], I[2] + s, I[3])
    else
        return CartesianIndex(I[1], I[2], I[3] + s)
    end
end

@inline function _read_u_vec(u_arr, I::CartesianIndex{1}, ::Val{C}) where {C}
    return SVector{C, eltype(u_arr)}(ntuple(a -> @inbounds(u_arr[I[1], a]), Val(C)))
end
@inline function _read_u_vec(u_arr, I::CartesianIndex{2}, ::Val{C}) where {C}
    return SVector{C, eltype(u_arr)}(ntuple(a -> @inbounds(u_arr[I[1], I[2], a]), Val(C)))
end
@inline function _read_u_vec(u_arr, I::CartesianIndex{3}, ::Val{C}) where {C}
    return SVector{C, eltype(u_arr)}(ntuple(a -> @inbounds(u_arr[I[1], I[2], I[3], a]), Val(C)))
end

@inline function _cell_regularized_bc!(
        pop_src,
        u_arr,
        I_b::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        spec,
        axis::Int,
        inward_sign::Int,
        t1::Int,
        t2::Int,
        vc::Val{C},
    ) where {D, Q, C, FT}
    # Pull known incoming/tangential populations at I_b (where c_{q, axis} * inward_sign <= 0)
    f_known = SVector{Q, FT}(
        ntuple(Val(Q)) do q
            if lat.c[axis, q] * inward_sign <= 0
                _get_pop(pop_src, _shift_ci(I_b, lat, q), q)
            else
                zero(FT)
            end
        end,
    )

    s0 = zero(FT)
    sm = zero(FT)
    @inbounds for q in 1:Q
        m = lat.c[axis, q] * inward_sign
        if m == 0
            s0 += f_known[q]
        elseif m < 0
            sm += f_known[q]
        end
    end

    rho_b, u_b = if spec isa RegularizedOutflowBoundary
        rho_out = spec.rho_out
        u_n_inward = one(FT) - (s0 + FT(2) * sm) / rho_out
        u_n_out = FT(inward_sign) * u_n_inward
        u_adj = spec.extrapolate_tangential ? _read_u_vec(u_arr, _adj_interior_ci(I_b, axis, inward_sign), vc) :
            zero(SVector{C, FT})
        u_vec = SVector{C, FT}(ntuple(a -> a == axis ? u_n_out : @inbounds(u_adj[a]), Val(C)))
        (rho_out, u_vec)
    else
        u_w = _inflow_vec(spec, t1, t2, vc, FT)
        @inbounds u_n_in = FT(inward_sign) * u_w[axis]
        rho_in = (s0 + FT(2) * sm) / (one(FT) - u_n_in)
        (rho_in, u_w)
    end

    z_vec = zero(SVector{C, FT})
    pi_dev = compute_stress_deviator(
        rho_b, u_b, rho_b * lat.cs2, z_vec, z_vec, one(FT), lat.cs2, Val(D), Val(false), Val(false)
    )
    f_eq = SVector{Q, FT}(
        ntuple(q -> equilibrium_hydro(lat, q, rho_b, u_b, pi_dev, Val(false)), Val(Q)),
    )

    # Bounce-back of non-equilibrium for unknown directions -> full off-equilibrium stress Π^{(1)}
    f_neq = SVector{Q, FT}(
        ntuple(Val(Q)) do q
            @inbounds if lat.c[axis, q] * inward_sign <= 0
                f_known[q] - f_eq[q]
            else
                oq = lat.opp[q]
                f_known[oq] - f_eq[oq]
            end
        end,
    )

    pi1 = SMatrix{D, D, FT, D * D}(
        ntuple(Val(D * D)) do idx
            α = mod1(idx, D)
            β = fld1(idx, D)
            acc = zero(FT)
            @inbounds for q in 1:Q
                acc = @_fma(FT(lat.c[α, q] * lat.c[β, q]), f_neq[q], acc)
            end
            acc
        end,
    )

    inv_cs4 = lat.inv_cs4
    @inbounds for q in 1:Q
        if lat.c[axis, q] * inward_sign > 0
            h2_sum = zero(FT)
            for α in 1:D, β in 1:D
                h2_sum = @_fma(pi1[α, β], hermite2(lat, q, α, β), h2_sum)
            end
            f_reg = @_fma(lat.w[q] * FT(0.5) * inv_cs4, h2_sum, f_eq[q])
            I_g = _shift_ci(I_b, lat, q)
            _set_pop!(pop_src, I_g, q, f_reg)
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Dispatch non-periodic population face BCs (CPU Polyester & KA)
# ------------------------------------------------------------------------------
@kernel function _bb_face_2d_kernel!(
        pop_src, @Const(rho_arr), lat::VelocitySet{2, Q, FT}, u_wall::SVector{C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Q, C, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_bounce_back!(pop_src, rho_arr, I_b, lat, u_wall, axis, inward_sign)
end

@kernel function _bb_face_3d_kernel!(
        pop_src, @Const(rho_arr), lat::VelocitySet{3, Q, FT}, u_wall::SVector{C, FT},
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Q, C, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
    _cell_bounce_back!(pop_src, rho_arr, I_b, lat, u_wall, axis, inward_sign)
end

@kernel function _fs_face_2d_kernel!(
        pop_src, lat::VelocitySet{2, Q, FT}, refl::SVector{Q, Int},
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Q, FT}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _direct_free_slip_cell!(pop_src, _make_ci_2d(axis, k_g, kt), _make_ci_2d(axis, k_b, kt), lat, refl, axis, inward_sign)
end

@kernel function _fs_face_3d_kernel!(
        pop_src, lat::VelocitySet{3, Q, FT}, refl::SVector{Q, Int},
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int
    ) where {Q, FT}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    _direct_free_slip_cell!(pop_src, _make_ci_3d(axis, k_g, k1, k2), _make_ci_3d(axis, k_b, k1, k2), lat, refl, axis, inward_sign)
end

@kernel function _reg_arr_face_2d_kernel!(
        pop_src, @Const(u_arr), lat::VelocitySet{2, Q, FT}, @Const(prof),
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, FT, C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_regularized_bc!(pop_src, u_arr, I_b, lat, prof, axis, inward_sign, kt, 1, vc)
end

@kernel function _reg_arr_face_3d_kernel!(
        pop_src, @Const(u_arr), lat::VelocitySet{3, Q, FT}, @Const(prof),
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, FT, C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
    _cell_regularized_bc!(pop_src, u_arr, I_b, lat, prof, axis, inward_sign, k1, k2, vc)
end

@kernel function _reg_const_face_2d_kernel!(
        pop_src, @Const(u_arr), lat::VelocitySet{2, Q, FT}, spec,
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, FT, C}
    kt = @index(Global, Linear)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_2d(axis, k_b, h + kt)
    _cell_regularized_bc!(pop_src, u_arr, I_b, lat, spec, axis, inward_sign, kt, 1, vc)
end

@kernel function _reg_const_face_3d_kernel!(
        pop_src, @Const(u_arr), lat::VelocitySet{3, Q, FT}, spec,
        h::Int, N_ax::Int, axis::Int, side::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, FT, C}
    k1, k2 = @index(Global, NTuple)
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
    _cell_regularized_bc!(pop_src, u_arr, I_b, lat, spec, axis, inward_sign, k1, k2, vc)
end

function _apply_face_pop_bc!(
        ::PeriodicBoundary, pop_src, rho_arr, u_arr, grid, lat, axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool
    ) where {C}
    return nothing
end
@inline function _apply_face_pop_bc!(
        ::InternalRankBoundary, pop_src, rho_arr, u_arr, grid, lat,
        axis::Int, side::Int, vc::Val{C}, backend, use_ka::Bool,
    ) where {C}
    return nothing
end

@kernel function _bb_face_1d_kernel!(
        pop_src, @Const(rho_arr), lat::VelocitySet{1, Q, FT}, u_wall::SVector{C, FT},
        k_b::Int, inward_sign::Int
    ) where {Q, C, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_bounce_back!(pop_src, rho_arr, CartesianIndex(k_b), lat, u_wall, 1, inward_sign)
    end
end

function _apply_face_pop_bc!(
        bc::WallBounceDomainBC,
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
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
        _cell_bounce_back!(pop_src, rho_arr, CartesianIndex(k_b), lat, bc.u_wall, 1, inward)
    else
        k = _bb_face_1d_kernel!(backend)
        k(pop_src, rho_arr, lat, bc.u_wall, k_b, inward; ndrange = (1,))
    end
    return nothing
end

function _apply_face_pop_bc!(
        bc::WallBounceDomainBC,
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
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
    u_w = bc.u_wall
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(axis, k_b, h + kt)
            _cell_bounce_back!(pop_src, rho_arr, I_b, lat, u_w, axis, inward)
        end
    else
        k = _launch_ka(_bb_face_2d_kernel!, backend, Val(1))
        k(pop_src, rho_arr, lat, u_w, h, N_ax, axis, side, inward; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_pop_bc!(
        bc::WallBounceDomainBC,
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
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
    u_w = bc.u_wall
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
            _cell_bounce_back!(pop_src, rho_arr, I_b, lat, u_w, axis, inward)
        end
    else
        k = _launch_ka(_bb_face_3d_kernel!, backend, Val(2))
        k(pop_src, rho_arr, lat, u_w, h, N_ax, axis, side, inward; ndrange = (N1, N2))
    end
    return nothing
end

@kernel function _fs_face_1d_kernel!(
        pop_src, lat::VelocitySet{1, Q, FT}, refl::SVector{Q, Int}, k_b::Int, inward_sign::Int
    ) where {Q, FT}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_free_slip!(pop_src, CartesianIndex(k_b), lat, refl, 1, inward_sign)
    end
end

function _apply_face_pop_bc!(
        ::FreeSlipBoundary,
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, 1)
    if !use_ka && backend isa CPU && pop_src isa Array
        _cell_free_slip!(pop_src, CartesianIndex(k_b), lat, refl, 1, inward)
    else
        k = _fs_face_1d_kernel!(backend)
        k(pop_src, lat, refl, k_b, inward; ndrange = (1,))
    end
    return nothing
end

function _apply_face_pop_bc!(
        ::FreeSlipBoundary,
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t_ax = axis == 1 ? 2 : 1
    Nt_tot = grid.N_tot[t_ax]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, axis)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for kt in 1:Nt_tot
            _direct_free_slip_cell!(
                pop_src, _make_ci_2d(axis, k_g, kt), _make_ci_2d(axis, k_b, kt), lat, refl, axis, inward,
            )
        end
    else
        k = _launch_ka(_fs_face_2d_kernel!, backend, Val(1))
        k(pop_src, lat, refl, h, N_ax, axis, side, inward; ndrange = (Nt_tot,))
    end
    return nothing
end

function _apply_face_pop_bc!(
        ::FreeSlipBoundary,
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    N_ax = grid.N[axis]
    t1, t2 = axis == 1 ? (2, 3) : (axis == 2 ? (1, 3) : (1, 2))
    N1_tot, N2_tot = grid.N_tot[t1], grid.N_tot[t2]
    k_b = side == 1 ? (h + 1) : (h + N_ax)
    k_g = side == 1 ? h : (h + N_ax + 1)
    inward = side == 1 ? 1 : -1
    refl = _specular_map(lat, axis)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for lin in 1:(N1_tot * N2_tot)
            k1 = mod1(lin, N1_tot)
            k2 = fld1(lin, N1_tot)
            _direct_free_slip_cell!(
                pop_src, _make_ci_3d(axis, k_g, k1, k2), _make_ci_3d(axis, k_b, k1, k2), lat, refl, axis, inward,
            )
        end
    else
        k = _launch_ka(_fs_face_3d_kernel!, backend, Val(2))
        k(pop_src, lat, refl, h, N_ax, axis, side, inward; ndrange = (N1_tot, N2_tot))
    end
    return nothing
end

@inline _pop_reg_spec(bc::RegularizedInflowBoundary) = bc.profile
@inline _pop_reg_spec(bc::RegularizedOutflowBoundary) = bc

@kernel function _reg_face_1d_kernel!(
        pop_src, @Const(u_arr), lat::VelocitySet{1, Q, FT}, spec, k_b::Int, inward_sign::Int, vc::Val{C}
    ) where {Q, FT, C}
    idx = @index(Global, Linear)
    if idx == 1
        _cell_regularized_bc!(pop_src, u_arr, CartesianIndex(k_b), lat, spec, 1, inward_sign, 1, 1, vc)
    end
end

function _apply_face_pop_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        axis::Int,
        side::Int,
        vc::Val{C},
        backend,
        use_ka::Bool,
    ) where {Q, FT, C}
    h = grid.halo
    k_b = side == 1 ? (h + 1) : (h + grid.N[1])
    inward = side == 1 ? 1 : -1
    spec = _pop_reg_spec(bc)
    if !use_ka && backend isa CPU && pop_src isa Array
        _cell_regularized_bc!(pop_src, u_arr, CartesianIndex(k_b), lat, spec, 1, inward, 1, 1, vc)
    else
        k = _reg_face_1d_kernel!(backend)
        k(pop_src, u_arr, lat, spec, k_b, inward, vc; ndrange = (1,))
    end
    return nothing
end

function _apply_face_pop_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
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
    spec = _pop_reg_spec(bc)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for kt in 1:Nt
            I_b = _make_ci_2d(axis, k_b, h + kt)
            _cell_regularized_bc!(pop_src, u_arr, I_b, lat, spec, axis, inward, kt, 1, vc)
        end
    else
        k = spec isa AbstractArray ? _launch_ka(_reg_arr_face_2d_kernel!, backend, Val(1)) : _launch_ka(_reg_const_face_2d_kernel!, backend, Val(1))
        k(pop_src, u_arr, lat, spec, h, N_ax, axis, side, inward, vc; ndrange = (Nt,))
    end
    return nothing
end

function _apply_face_pop_bc!(
        bc::Union{RegularizedInflowBoundary, RegularizedOutflowBoundary},
        pop_src,
        rho_arr,
        u_arr,
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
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
    spec = _pop_reg_spec(bc)
    if !use_ka && backend isa CPU && pop_src isa Array
        @_cpu_batch for lin in 1:(N1 * N2)
            k1 = mod1(lin, N1)
            k2 = fld1(lin, N1)
            I_b = _make_ci_3d(axis, k_b, h + k1, h + k2)
            _cell_regularized_bc!(pop_src, u_arr, I_b, lat, spec, axis, inward, k1, k2, vc)
        end
    else
        k = spec isa AbstractArray ? _launch_ka(_reg_arr_face_3d_kernel!, backend, Val(2)) : _launch_ka(_reg_const_face_3d_kernel!, backend, Val(2))
        k(pop_src, u_arr, lat, spec, h, N_ax, axis, side, inward, vc; ndrange = (N1, N2))
    end
    return nothing
end

@inline _apply_wall_only!(
    bc::Union{WallBounceDomainBC, FreeSlipBoundary}, pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka
) = _apply_face_pop_bc!(bc, pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka)
@inline _apply_wall_only!(::AbstractDomainBC, pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka) = nothing

@inline _apply_open_only!(
    bc::Union{
        RegularizedInflowBoundary,
        RegularizedOutflowBoundary,
        SupersonicInflowBoundary,
        ExtrapolationOutflowBoundary,
    },
    pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka
) = _apply_face_pop_bc!(bc, pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka)
@inline _apply_open_only!(::AbstractDomainBC, pop_src, rho_arr, u_arr, grid, lat, ax, side, vc, backend, use_ka) = nothing

"""
    apply_population_bcs!(pop_src, rho_arr, u_arr, grid, lat, bcs, vc, backend; use_ka=false)

Fill ghost halos of post-collision population array `pop_src` for periodic, wall, and open
domain faces (running periodic sweeps first, then bounce-back/free-slip walls, then
regularized open faces).
"""
function apply_population_bcs!(
        pop_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        bcs::DomainBoundaries{1},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    lat_k = _gpu_lat(backend, lat)
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(pop_src, grid, Q, backend, use_ka)
    else
        _apply_face_pop_bc!(bcs.faces[1], pop_src, rho_arr, u_arr, grid, lat_k, 1, 1, vc, backend, use_ka)
        _apply_face_pop_bc!(bcs.faces[2], pop_src, rho_arr, u_arr, grid, lat_k, 1, 2, vc, backend, use_ka)
    end
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

function apply_population_bcs!(
        pop_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        bcs::DomainBoundaries{2},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
    ) where {Q, FT, C}
    _validate_periodic_pairs(bcs)
    lat_k = _gpu_lat(backend, lat)
    per_x = bcs.faces[1] isa PeriodicBoundary
    per_y = bcs.faces[3] isa PeriodicBoundary
    if per_x || per_y
        _apply_periodic_sweep!(pop_src, grid, Q, backend, use_ka; per_x = per_x, per_y = per_y)
    end
    # Unroll heterogeneous tuple faces literally for 0 B type-stable dispatch
    _apply_wall_only!(bcs.faces[1], pop_src, rho_arr, u_arr, grid, lat_k, 1, 1, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[2], pop_src, rho_arr, u_arr, grid, lat_k, 1, 2, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[3], pop_src, rho_arr, u_arr, grid, lat_k, 2, 1, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[4], pop_src, rho_arr, u_arr, grid, lat_k, 2, 2, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[1], pop_src, rho_arr, u_arr, grid, lat_k, 1, 1, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[2], pop_src, rho_arr, u_arr, grid, lat_k, 1, 2, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[3], pop_src, rho_arr, u_arr, grid, lat_k, 2, 1, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[4], pop_src, rho_arr, u_arr, grid, lat_k, 2, 2, vc, backend, use_ka)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end

function apply_population_bcs!(
        pop_src::AbstractArray{FT},
        rho_arr::AbstractArray{FT},
        u_arr::AbstractArray{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        bcs::DomainBoundaries{3},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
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
    _apply_wall_only!(bcs.faces[1], pop_src, rho_arr, u_arr, grid, lat_k, 1, 1, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[2], pop_src, rho_arr, u_arr, grid, lat_k, 1, 2, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[3], pop_src, rho_arr, u_arr, grid, lat_k, 2, 1, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[4], pop_src, rho_arr, u_arr, grid, lat_k, 2, 2, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[5], pop_src, rho_arr, u_arr, grid, lat_k, 3, 1, vc, backend, use_ka)
    _apply_wall_only!(bcs.faces[6], pop_src, rho_arr, u_arr, grid, lat_k, 3, 2, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[1], pop_src, rho_arr, u_arr, grid, lat_k, 1, 1, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[2], pop_src, rho_arr, u_arr, grid, lat_k, 1, 2, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[3], pop_src, rho_arr, u_arr, grid, lat_k, 2, 1, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[4], pop_src, rho_arr, u_arr, grid, lat_k, 2, 2, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[5], pop_src, rho_arr, u_arr, grid, lat_k, 3, 1, vc, backend, use_ka)
    _apply_open_only!(bcs.faces[6], pop_src, rho_arr, u_arr, grid, lat_k, 3, 2, vc, backend, use_ka)
    if use_ka
        _sync_cpu_ka!(backend)
    end
    return nothing
end
