# ------------------------------------------------------------------------------
# 6. Galilean-invariant surface force & torque diagnostics
# ------------------------------------------------------------------------------
function _force_scale_factor(sim, scale::Symbol, ::Val{D}, ::Type{FT}) where {D, FT <: AbstractFloat}
    dx = sim.grid.dx
    area_scale = D == 1 ? one(FT) : (D == 2 ? dx : dx * dx)
    if scale === :lattice
        return one(FT)
    elseif scale === :grid
        return area_scale
    elseif scale === :physical
        u = sim.units
        return u.rho_phys * (u.c_lat^2) * area_scale
    else
        throw(ArgumentError("scale must be :grid, :lattice, or :physical, got :$scale"))
    end
end

@inline _as_host(a::Array) = a
@inline _as_host(a::AbstractArray) = Array(a)

function _extract_active_host_arrays(sim)
    fields = sim.state.fields
    f_src = _as_host(sim.parity ? sim.state.f.b : sim.state.f.a)
    rho_h = _as_host(fields.rho)
    B_h = _as_host(fields.B)
    B0_h = _as_host(fields.B0)
    phi = sim.state.phi
    phi_tup = phi === nothing ? () : map(p -> _as_host(sim.parity ? p.b : p.a), phi)
    return f_src, phi_tup, rho_h, B_h, B0_h
end

@inline function _eval_link_f_in(
        f_h::AbstractArray{FT},
        rho_h::AbstractArray{FT},
        links::BoundaryLinkList{D, C, FT},
        lat::VelocitySet{D, Q, FT},
        mode_code::Int,
        l::Int,
    ) where {D, Q, C, FT}
    n_sp = links.n_spatial
    @inbounds begin
        sf = links.fluid_idx[l]
        sff = links.upstream_idx[l]
        sfff = links.upstream2_idx[l]
        i = links.dir_i[l]
        oi = links.opp_i[l]
        q = links.q[l]
        vup = links.is_valid_up[l]

        i_off = (i - 1) * n_sp
        oi_off = (oi - 1) * n_sp
        f_f = f_h[sf + i_off]
        f_ff = f_h[sff + i_off]
        f_fff = f_h[sfff + i_off]
        f_fo = f_h[sf + oi_off]
        f_off = f_h[sff + oi_off]

        c_dot_u = zero(FT)
        for d in 1:D
            c_dot_u = @_fma(FT(lat.c[d, i]), links.wall_u[l, d], c_dot_u)
        end
        delta_w = lat.w[i] * rho_h[sf] * c_dot_u * lat.inv_cs2
        f_in = _bouzidi_pop_value(f_f, f_ff, f_fff, f_fo, f_off, delta_w, q, vup, mode_code)
        return f_f, f_in
    end
end

@inline function _maxwell_link_traction(
        B1::SVector{C, FT},
        B0::SVector{C, FT},
        dS::SVector{D, FT},
        b1_ds::FT,
        b0_ds::FT,
        half_bsq::FT,
        inv_mu0::FT,
        split_b0::Bool,
    ) where {D, C, FT}
    return SVector{C, FT}(
        ntuple(
            (
                @inline function (a)
                    tension = split_b0 ?
                        ((B0[a] + B1[a]) * b1_ds + B1[a] * b0_ds) :
                        (B1[a] * b1_ds)
                    return inv_mu0 * (tension - (a <= D ? half_bsq * dS[a] : zero(FT)))
                end
            ), Val(C)
        ),
    )
end

@inline function _link_force_lattice(
        f_h::AbstractArray{FT},
        rho_h::AbstractArray{FT},
        B_h::AbstractArray{FT},
        B0_h::AbstractArray{FT},
        links::BoundaryLinkList{D, C, FT},
        lat::VelocitySet{D, Q, FT},
        inv_mu0::FT,
        mode_code::Int,
        has_mhd::Bool,
        split_b0::Bool,
        include_maxwell::Bool,
        l::Int,
    ) where {D, Q, C, FT}
    f_f, f_in = _eval_link_f_in(f_h, rho_h, links, lat, mode_code, l)
    n_sp = links.n_spatial
    return @inbounds begin
        i = links.dir_i[l]
        sf = links.fluid_idx[l]
        F_lat = SVector{C, FT}(
            ntuple(
                (
                    @inline function (a)
                        uw_a = links.wall_u[l, a]
                        if a <= D
                            ca = FT(lat.c[a, i])
                            (ca - uw_a) * f_f + (ca + uw_a) * f_in
                        else
                            -uw_a * (f_f - f_in)
                        end
                    end
                ), Val(C)
            ),
        )
        if !has_mhd || include_maxwell
            return F_lat
        else
            B1 = SVector{C, FT}(ntuple(@inline(a -> B_h[sf + (a - 1) * n_sp]), Val(C)))
            B0 = split_b0 ?
                SVector{C, FT}(ntuple(@inline(a -> B0_h[sf + (a - 1) * n_sp]), Val(C))) :
                zero(SVector{C, FT})
            b_sq_pert = sum(abs2, B1)
            if split_b0
                for a in 1:C
                    b_sq_pert = @_fma(FT(2) * B0[a], B1[a], b_sq_pert)
                end
            end
            dS = SVector{D, FT}(ntuple(@inline(d -> -FT(2) * lat.w[i] * lat.inv_cs2 * FT(lat.c[d, i])), Val(D)))
            b1_dot_acc = zero(FT)
            b0_dot_acc = zero(FT)
            for d in 1:D
                b1_dot_acc = @_fma(B1[d], dS[d], b1_dot_acc)
                if split_b0
                    b0_dot_acc = @_fma(B0[d], dS[d], b0_dot_acc)
                end
            end
            half_bsq = FT(0.5) * b_sq_pert
            F_max_pert = _maxwell_link_traction(
                B1, B0, dS, b1_dot_acc, b0_dot_acc, half_bsq, inv_mu0, split_b0,
            )
            return F_lat - F_max_pert
        end
    end
end

@inline _zero_force_from_state(::StateBundle{D, C, FT}) where {D, C, FT} = zero(SVector{C, FT})

function _sync_force_halos!(sim)
    dist = sim.dist
    dist === nothing && return nothing
    f_src = sim.parity ? sim.state.f.b : sim.state.f.a
    exchange_halos!(
        f_src, dist.exchange, dist.partition, dist.comm, sim.backend; use_ka = sim.use_ka_on_cpu,
    )
    phi = sim.state.phi
    if phi !== nothing
        for p in phi
            p_src = sim.parity ? p.b : p.a
            exchange_halos!(
                p_src, dist.exchange, dist.partition, dist.comm, sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
    end
    return nothing
end

@inline function _link_force_vectorial_lattice(
        f_h::AbstractArray{FT},
        rho_h::AbstractArray{FT},
        p_h::AbstractArray{FT},
        B_h::AbstractArray{FT},
        B0_h::AbstractArray{FT},
        links::BoundaryLinkList{D, C, FT},
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        inv_mu0::FT,
        mode_code::Int,
        has_mhd::Bool,
        split_b0::Bool,
        include_maxwell::Bool,
        l::Int,
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    n_sp = links.n_spatial
    use_curved = mode_code != MODE_BOUNCE_BACK
    return @inbounds begin
        sf = links.fluid_idx[l]
        sff = links.upstream_idx[l]
        sfff = links.upstream2_idx[l]
        i = links.dir_i[l]
        oi = links.opp_i[l]
        q_val = links.q[l]
        vup = links.is_valid_up[l]

        B1 = has_mhd ? SVector{C, FT}(ntuple(@inline(a -> B_h[sf + (a - 1) * n_sp]), Val(C))) : zero(SVector{C, FT})
        B0 = (has_mhd && split_b0) ? SVector{C, FT}(ntuple(@inline(a -> B0_h[sf + (a - 1) * n_sp]), Val(C))) : zero(SVector{C, FT})
        u_w = SVector{C, FT}(ntuple(@inline(a -> links.wall_u[l, a]), Val(C)))

        F_lat = if links.hydro_kind[l] == HYDRO_RESERVOIR
            rho_r = links.wall_rho[l]
            p_r = links.wall_p[l]
            U_r, F_r = vectorial_state_and_flux(
                rho_r, u_w, p_r, B1, B0, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
                cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
            )
            col_f1 = (i - 1) * n_sp
            f_f_1 = f_h[sf + col_f1]
            f_in_1 = equilibrium_vectorial(lat, oi, 1, U_r, F_r)
            dm_flux_r = f_f_1 - f_in_1
            SVector{C, FT}(
                ntuple(
                    (
                        @inline function (a)
                            m = 1 + a
                            col_fm = (i - 1 + Q * (m - 1)) * n_sp
                            f_fa = f_h[sf + col_fm]
                            f_ina = equilibrium_vectorial(lat, oi, m, U_r, F_r)
                            (f_fa - f_ina) - u_w[a] * dm_flux_r
                        end
                    ), Val(C)
                ),
            )
        else
            rho_f = max(rho_h[sf], cparams.rho_floor)
            is_iso = links.thermal_kind[l] != THERMAL_ADIABATIC
            p_w = max(p_h[sf], cparams.p_floor)
            rho_w = is_iso ? max(p_w / (cparams.R_gas * links.wall_T[l]), cparams.rho_floor) : rho_f

            c_dot_u = zero(FT)
            for d in 1:D
                c_dot_u = @_fma(FT(lat.c[d, i]), u_w[d], c_dot_u)
            end
            delta_mass = lat.w[i] * rho_w * c_dot_u * lat.inv_cs2
            col_f1 = (i - 1) * n_sp
            col_o1 = (oi - 1) * n_sp
            f_f_1 = f_h[sf + col_f1]
            f_in_1 = _bouzidi_pop_value(
                f_f_1, f_h[sff + col_f1], f_h[sfff + col_f1],
                f_h[sf + col_o1], f_h[sff + col_o1], delta_mass, q_val, vup, mode_code,
            )
            dm_flux_w = f_f_1 - f_in_1

            m_Bw = rho_w * u_w
            two_w = FT(2) * lat.w[i]

            SVector{C, FT}(
                ntuple(
                    (
                        @inline function (a)
                            m = 1 + a
                            col_fm = (i - 1 + Q * (m - 1)) * n_sp
                            col_om = (oi - 1 + Q * (m - 1)) * n_sp
                            f_fa = f_h[sf + col_fm]
                            f_ina = _curved_abb(
                                f_fa, f_h[sff + col_fm], f_h[sf + col_om],
                                two_w * m_Bw[a], q_val, vup, use_curved,
                            )
                            (f_fa - f_ina) - u_w[a] * dm_flux_w
                        end
                    ), Val(C)
                ),
            )
        end

        if !has_mhd || include_maxwell
            return F_lat
        else
            b_sq_pert = sum(abs2, B1)
            if split_b0
                for a in 1:C
                    b_sq_pert = @_fma(FT(2) * B0[a], B1[a], b_sq_pert)
                end
            end
            dS = SVector{D, FT}(ntuple(@inline(d -> -FT(2) * lat.w[i] * lat.inv_cs2 * FT(lat.c[d, i])), Val(D)))
            b1_dot_acc = zero(FT)
            b0_dot_acc = zero(FT)
            for d in 1:D
                b1_dot_acc = @_fma(B1[d], dS[d], b1_dot_acc)
                if split_b0
                    b0_dot_acc = @_fma(B0[d], dS[d], b0_dot_acc)
                end
            end
            half_bsq = FT(0.5) * b_sq_pert
            F_max_pert = _maxwell_link_traction(
                B1, B0, dS, b1_dot_acc, b0_dot_acc, half_bsq, inv_mu0, split_b0,
            )
            return F_lat - F_max_pert
        end
    end
end

@kernel function _bouzidi_force_links_kernel!(
        out,
        @Const(f_arr),
        @Const(rho_arr),
        @Const(B_arr),
        @Const(B0_arr),
        links::BoundaryLinkList{D, C, FT},
        lat::VelocitySet{D, Q, FT},
        inv_mu0::FT,
        mode_code::Int,
        has_mhd::Bool,
        split_b0::Bool,
        include_maxwell::Bool,
        target_id::Int,
    ) where {D, Q, C, FT}
    l = @index(Global)
    @inbounds if target_id == 0 || links.obstacle_id[l] == target_id
        Fl = _link_force_lattice(
            f_arr, rho_arr, B_arr, B0_arr, links, lat, inv_mu0, mode_code,
            has_mhd, split_b0, include_maxwell, l,
        )
        for a in 1:C
            out[l, a] = Fl[a]
        end
    else
        for a in 1:C
            out[l, a] = zero(FT)
        end
    end
end

@kernel function _bouzidi_force_vectorial_links_kernel!(
        out,
        @Const(f_arr),
        @Const(rho_arr),
        @Const(p_arr),
        @Const(B_arr),
        @Const(B0_arr),
        links::BoundaryLinkList{D, C, FT},
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT},
        inv_mu0::FT,
        mode_code::Int,
        has_mhd::Bool,
        split_b0::Bool,
        include_maxwell::Bool,
        target_id::Int,
    ) where {D, Q, C, FT}
    l = @index(Global)
    @inbounds if target_id == 0 || links.obstacle_id[l] == target_id
        Fl = _link_force_vectorial_lattice(
            f_arr, rho_arr, p_arr, B_arr, B0_arr, links, lat, cparams, inv_mu0, mode_code,
            has_mhd, split_b0, include_maxwell, l,
        )
        for a in 1:C
            out[l, a] = Fl[a]
        end
    else
        for a in 1:C
            out[l, a] = zero(FT)
        end
    end
end

@kernel function _bouzidi_force_transverse_kernel!(
        out,
        @Const(phi_arr),
        @Const(rho_arr),
        links_t::BoundaryLinkList{D, C, FT},
        lat_t::VelocitySet{D, Qt, FT},
        a_comp::Int,
        use_curved::Bool,
        target_id::Int,
    ) where {D, Qt, C, FT}
    l = @index(Global)
    @inbounds if target_id == 0 || links_t.obstacle_id[l] == target_id
        n_sp = links_t.n_spatial
        sf = links_t.fluid_idx[l]
        sff = links_t.upstream_idx[l]
        k = links_t.dir_i[l]
        ok = links_t.opp_i[l]
        q = links_t.q[l]
        vup = links_t.is_valid_up[l]
        k_off = (k - 1) * n_sp
        ok_off = (ok - 1) * n_sp
        rho_f = rho_arr[sf]
        p_f = phi_arr[sf + k_off]
        p_ff = phi_arr[sff + k_off]
        p_fo = phi_arr[sf + ok_off]
        psi_sym = FT(2) * lat_t.w[k] * rho_f * links_t.wall_u[l, a_comp]
        p_in = _curved_abb(p_f, p_ff, p_fo, psi_sym, q, vup, use_curved)
        out[l] = p_f - p_in
    else
        out[l] = zero(FT)
    end
end

@kernel function _bouzidi_torque2d_links_kernel!(
        out,
        @Const(f_arr),
        @Const(rho_arr),
        @Const(B_arr),
        @Const(B0_arr),
        links::BoundaryLinkList{2, C, FT},
        lat::VelocitySet{2, Q, FT},
        inv_mu0::FT,
        mode_code::Int,
        has_mhd::Bool,
        split_b0::Bool,
        include_maxwell::Bool,
        target_id::Int,
        c_vec::SVector{2, FT},
        lever_scale::FT,
    ) where {Q, C, FT}
    l = @index(Global)
    @inbounds if target_id == 0 || links.obstacle_id[l] == target_id
        Fl = _link_force_lattice(
            f_arr, rho_arr, B_arr, B0_arr, links, lat, inv_mu0, mode_code,
            has_mhd, split_b0, include_maxwell, l,
        )
        rx = (links.cut_pos[l, 1] - c_vec[1]) * lever_scale
        ry = (links.cut_pos[l, 2] - c_vec[2]) * lever_scale
        out[l] = rx * Fl[2] - ry * Fl[1]
    else
        out[l] = zero(FT)
    end
end

@kernel function _bouzidi_torque2d_vectorial_links_kernel!(
        out,
        @Const(f_arr),
        @Const(rho_arr),
        @Const(p_arr),
        @Const(B_arr),
        @Const(B0_arr),
        links::BoundaryLinkList{2, C, FT},
        lat::VelocitySet{2, Q, FT},
        cparams::CompressibleParams{2, C, FT},
        inv_mu0::FT,
        mode_code::Int,
        has_mhd::Bool,
        split_b0::Bool,
        include_maxwell::Bool,
        target_id::Int,
        c_vec::SVector{2, FT},
        lever_scale::FT,
    ) where {Q, C, FT}
    l = @index(Global)
    @inbounds if target_id == 0 || links.obstacle_id[l] == target_id
        Fl = _link_force_vectorial_lattice(
            f_arr, rho_arr, p_arr, B_arr, B0_arr, links, lat, cparams, inv_mu0, mode_code,
            has_mhd, split_b0, include_maxwell, l,
        )
        rx = (links.cut_pos[l, 1] - c_vec[1]) * lever_scale
        ry = (links.cut_pos[l, 2] - c_vec[2]) * lever_scale
        out[l] = rx * Fl[2] - ry * Fl[1]
    else
        out[l] = zero(FT)
    end
end

@kernel function _bouzidi_torque3d_links_kernel!(
        out,
        @Const(f_arr),
        @Const(rho_arr),
        @Const(B_arr),
        @Const(B0_arr),
        links::BoundaryLinkList{3, C, FT},
        lat::VelocitySet{3, Q, FT},
        inv_mu0::FT,
        mode_code::Int,
        has_mhd::Bool,
        split_b0::Bool,
        include_maxwell::Bool,
        target_id::Int,
        c_vec::SVector{3, FT},
        lever_scale::FT,
    ) where {Q, C, FT}
    l = @index(Global)
    @inbounds if target_id == 0 || links.obstacle_id[l] == target_id
        Fl = _link_force_lattice(
            f_arr, rho_arr, B_arr, B0_arr, links, lat, inv_mu0, mode_code,
            has_mhd, split_b0, include_maxwell, l,
        )
        rx = (links.cut_pos[l, 1] - c_vec[1]) * lever_scale
        ry = (links.cut_pos[l, 2] - c_vec[2]) * lever_scale
        rz = (links.cut_pos[l, 3] - c_vec[3]) * lever_scale
        fx = Fl[1]
        fy = Fl[2]
        fz = C >= 3 ? Fl[3] : zero(FT)
        out[l, 1] = ry * fz - rz * fy
        out[l, 2] = rz * fx - rx * fz
        out[l, 3] = rx * fy - ry * fx
    else
        out[l, 1] = zero(FT)
        out[l, 2] = zero(FT)
        out[l, 3] = zero(FT)
    end
end

@kernel function _bouzidi_torque3d_vectorial_links_kernel!(
        out,
        @Const(f_arr),
        @Const(rho_arr),
        @Const(p_arr),
        @Const(B_arr),
        @Const(B0_arr),
        links::BoundaryLinkList{3, C, FT},
        lat::VelocitySet{3, Q, FT},
        cparams::CompressibleParams{3, C, FT},
        inv_mu0::FT,
        mode_code::Int,
        has_mhd::Bool,
        split_b0::Bool,
        include_maxwell::Bool,
        target_id::Int,
        c_vec::SVector{3, FT},
        lever_scale::FT,
    ) where {Q, C, FT}
    l = @index(Global)
    @inbounds if target_id == 0 || links.obstacle_id[l] == target_id
        Fl = _link_force_vectorial_lattice(
            f_arr, rho_arr, p_arr, B_arr, B0_arr, links, lat, cparams, inv_mu0, mode_code,
            has_mhd, split_b0, include_maxwell, l,
        )
        rx = (links.cut_pos[l, 1] - c_vec[1]) * lever_scale
        ry = (links.cut_pos[l, 2] - c_vec[2]) * lever_scale
        rz = (links.cut_pos[l, 3] - c_vec[3]) * lever_scale
        fx = Fl[1]
        fy = Fl[2]
        fz = C >= 3 ? Fl[3] : zero(FT)
        out[l, 1] = ry * fz - rz * fy
        out[l, 2] = rz * fx - rx * fz
        out[l, 3] = rx * fy - ry * fx
    else
        out[l, 1] = zero(FT)
        out[l, 2] = zero(FT)
        out[l, 3] = zero(FT)
    end
end

function _compute_obstacle_force_bundle(
        sim,
        obs::ObstacleBundle{D, C, FT},
        obstacle_id::Union{Nothing, Integer},
        include_maxwell::Bool,
        scale::Symbol,
        reduce_comm,
    ) where {D, C, FT}
    _sync_force_halos!(sim)
    f_active = sim.parity ? sim.state.f.b : sim.state.f.a
    fields = sim.state.fields
    is_vec = ndims(f_active) == D + 2
    cparams = sim.comp_params
    links = obs.links_f
    lat = sim.lattice
    mode_code = _mode_to_int(obs.mode)
    has_mhd = !isempty(fields.B)
    split_b0 = !isempty(fields.B0)
    inv_mu0 = sim.inv_mu0
    target_id = obstacle_id === nothing ? 0 : Int(obstacle_id)

    F_tot = if f_active isa Array
        f_h, phi_tup, rho_h, B_h, B0_h = _extract_active_host_arrays(sim)
        p_h = is_vec ? _as_host(fields.p) : FT[]
        links_h_f = _to_host_links(links)
        acc = zero(SVector{C, FT})
        @inbounds for l in 1:links_h_f.n_links
            if target_id == 0 || links_h_f.obstacle_id[l] == target_id
                acc += if is_vec
                    _link_force_vectorial_lattice(
                        f_h, rho_h, p_h, B_h, B0_h, links_h_f, lat, cparams, inv_mu0, mode_code,
                        has_mhd, split_b0, include_maxwell, l,
                    )
                else
                    _link_force_lattice(
                        f_h, rho_h, B_h, B0_h, links_h_f, lat, inv_mu0, mode_code,
                        has_mhd, split_b0, include_maxwell, l,
                    )
                end
            end
        end

        if !is_vec && C > D && obs.links_t !== nothing && !isempty(phi_tup)
            links_t_h = _to_host_links(obs.links_t)
            lat_t = sim.transverse_lattice
            use_curved = mode_code != MODE_BOUNCE_BACK
            n_sp = links_t_h.n_spatial
            @inbounds for l in 1:links_t_h.n_links
                if target_id == 0 || links_t_h.obstacle_id[l] == target_id
                    sf = links_t_h.fluid_idx[l]
                    sff = links_t_h.upstream_idx[l]
                    k = links_t_h.dir_i[l]
                    ok = links_t_h.opp_i[l]
                    q = links_t_h.q[l]
                    vup = links_t_h.is_valid_up[l]
                    k_off = (k - 1) * n_sp
                    ok_off = (ok - 1) * n_sp
                    rho_f = rho_h[sf]
                    for m in 1:(C - D)
                        phi_arr = phi_tup[m]
                        a_comp = D + m
                        p_f = phi_arr[sf + k_off]
                        p_ff = phi_arr[sff + k_off]
                        p_fo = phi_arr[sf + ok_off]
                        psi_sym = FT(2) * lat_t.w[k] * rho_f * links_t_h.wall_u[l, a_comp]
                        p_in = _curved_abb(p_f, p_ff, p_fo, psi_sym, q, vup, use_curved)
                        acc = Base.setindex(acc, acc[a_comp] + (p_f - p_in), a_comp)
                    end
                end
            end
        end
        acc
    else
        acc = zero(SVector{C, FT})
        if links.n_links > 0
            lat_k = _gpu_lat(sim.backend, lat)
            buf = KernelAbstractions.zeros(sim.backend, FT, links.n_links, C)
            if is_vec
                k = _launch_ka(_bouzidi_force_vectorial_links_kernel!, sim.backend, Val(1))
                k(
                    buf, f_active, fields.rho, fields.p, fields.B, fields.B0, links, lat_k, cparams,
                    inv_mu0, mode_code, has_mhd, split_b0, include_maxwell, target_id;
                    ndrange = links.n_links,
                )
            else
                k = _launch_ka(_bouzidi_force_links_kernel!, sim.backend, Val(1))
                k(
                    buf, f_active, fields.rho, fields.B, fields.B0, links, lat_k, inv_mu0, mode_code,
                    has_mhd, split_b0, include_maxwell, target_id;
                    ndrange = links.n_links,
                )
            end
            _sync_cpu_ka!(sim.backend)
            row = Array(sum(buf; dims = 1))
            acc = SVector{C, FT}(ntuple(@inline(a -> @inbounds(row[1, a])), Val(C)))
        end

        if !is_vec && C > D && obs.links_t !== nothing && sim.state.phi !== nothing && obs.links_t.n_links > 0
            links_t = obs.links_t
            lat_tk = _gpu_lat(sim.backend, sim.transverse_lattice)
            use_curved = mode_code != MODE_BOUNCE_BACK
            buf_t = KernelAbstractions.zeros(sim.backend, FT, links_t.n_links)
            kt = _launch_ka(_bouzidi_force_transverse_kernel!, sim.backend, Val(1))
            phi = sim.state.phi
            for m in 1:(C - D)
                phi_arr = sim.parity ? phi[m].b : phi[m].a
                a_comp = D + m
                kt(
                    buf_t, phi_arr, fields.rho, links_t, lat_tk, a_comp, use_curved, target_id;
                    ndrange = links_t.n_links,
                )
                _sync_cpu_ka!(sim.backend)
                acc = Base.setindex(acc, acc[a_comp] + sum(buf_t), a_comp)
            end
        end
        acc
    end

    F_scaled = F_tot * _force_scale_factor(sim, scale, Val(D), FT)
    if reduce_comm !== nothing
        F_scaled = SVector{C, FT}(global_reduce(SVector{C, Float64}(F_scaled), +, reduce_comm))
    end
    return F_scaled
end

"""
    compute_obstacle_force(sim; obstacle_id=nothing, include_maxwell=true, scale=:grid) -> SVector{C, FT}

Compute total hydrodynamic (Wen et al. 2014 Galilean-invariant momentum exchange across
`BoundaryLinkList`) and magnetic Maxwell stress force exerted by the fluid on obstacles
matching `obstacle_id` (or all obstacles when `obstacle_id === nothing`).
"""
function compute_obstacle_force(
        sim;
        obstacle_id::Union{Nothing, Integer} = nothing,
        include_maxwell::Bool = true,
        scale::Symbol = :grid,
        _reduce_comm = nothing,
    )
    rcomm = _reduce_comm === nothing ? (sim.dist === nothing ? nothing : sim.dist.comm) : _reduce_comm
    obs = sim.obstacles
    if obs === nothing && hasproperty(sim, :fine) && sim.fine !== nothing
        if hasproperty(sim.fine, :sim)
            return compute_obstacle_force(
                sim.fine.sim;
                obstacle_id = obstacle_id,
                include_maxwell = include_maxwell,
                scale = scale,
                _reduce_comm = rcomm,
            )
        end
        z = _zero_force_from_state(sim.state)
        if rcomm !== nothing
            C = length(z)
            FT = eltype(z)
            return SVector{C, FT}(global_reduce(SVector{C, Float64}(z), +, rcomm))
        end
        return z
    end
    obs === nothing && return _zero_force_from_state(sim.state)
    return _compute_obstacle_force_bundle(sim, obs, obstacle_id, include_maxwell, scale, rcomm)
end

function _to_host_links(links::BoundaryLinkList{D, C, FT, Vector{Int}, Vector{FT}, Matrix{FT}}) where {D, C, FT}
    return links
end

function _to_host_links(links::BoundaryLinkList{D, C, FT}) where {D, C, FT}
    return BoundaryLinkList{D, C, FT, Vector{Int}, Vector{FT}, Matrix{FT}}(
        links.n_links,
        links.n_spatial,
        links.n_vel,
        Array(links.fluid_idx),
        Array(links.solid_idx),
        Array(links.upstream_idx),
        Array(links.upstream2_idx),
        Array(links.dir_i),
        Array(links.opp_i),
        Array(links.is_valid_up),
        Array(links.obstacle_id),
        Array(links.thermal_kind),
        Array(links.mag_kind),
        Array(links.hydro_kind),
        Array(links.q),
        Array(links.wall_T),
        Array(links.wall_rho),
        Array(links.wall_p),
        Array(links.cut_pos),
        Array(links.wall_normal),
        Array(links.wall_u),
        Array(links.wall_B),
    )
end

@inline function _zero_torque_from_state(::StateBundle{D, C, FT}) where {D, C, FT}
    D >= 2 || throw(ArgumentError("Torque is undefined for 1D geometry"))
    return D == 2 ? zero(FT) : zero(SVector{3, FT})
end

@inline function _single_obs_center(o, fallback::SVector{D, FT}) where {D, FT}
    return hasproperty(o, :center) ? SVector{D, FT}(getproperty(o, :center)) : fallback
end

@inline _tuple_obs_center(::Tuple{}, ::Int, ::Int, fallback::SVector{D, FT}) where {D, FT} = fallback

@inline function _tuple_obs_center(tup::Tuple, idx::Int, cur::Int, fallback::SVector{D, FT}) where {D, FT}
    cur == idx && return _single_obs_center(first(tup), fallback)
    return _tuple_obs_center(Base.tail(tup), idx, cur + 1, fallback)
end

function _compute_obstacle_torque_bundle(
        sim,
        obs::ObstacleBundle{D, C, FT},
        center,
        obstacle_id::Union{Nothing, Integer},
        include_maxwell::Bool,
        scale::Symbol,
        reduce_comm,
    ) where {D, C, FT}
    D >= 2 || throw(ArgumentError("Torque is undefined for 1D geometry"))
    _sync_force_halos!(sim)
    bnds = sim.dist === nothing ? sim.grid.bounds : sim.dist.partition.global_bounds
    fallback = SVector{D, FT}(ntuple(d -> FT(0.5) * (bnds[d][1] + bnds[d][2]), Val(D)))
    c_vec = if center !== nothing
        SVector{D, FT}(ntuple(d -> FT(center[d]), Val(D)))
    else
        target_c = obstacle_id === nothing ? 1 : Int(obstacle_id)
        _tuple_obs_center(obs.obstacles, target_c, 1, fallback)
    end

    f_active = sim.parity ? sim.state.f.b : sim.state.f.a
    fields = sim.state.fields
    is_vec = ndims(f_active) == D + 2
    cparams = sim.comp_params
    links = obs.links_f
    lat = sim.lattice
    mode_code = _mode_to_int(obs.mode)
    has_mhd = !isempty(fields.B)
    split_b0 = !isempty(fields.B0)
    inv_mu0 = sim.inv_mu0
    target_id = obstacle_id === nothing ? 0 : Int(obstacle_id)

    force_scale = _force_scale_factor(sim, scale, Val(D), FT)
    lever_scale = scale === :lattice ? (one(FT) / sim.grid.dx) : one(FT)

    if D == 2
        tau_z = if f_active isa Array
            f_h, _, rho_h, B_h, B0_h = _extract_active_host_arrays(sim)
            p_h = is_vec ? _as_host(fields.p) : FT[]
            links_h = _to_host_links(links)
            acc = zero(FT)
            @inbounds for l in 1:links_h.n_links
                if target_id == 0 || links_h.obstacle_id[l] == target_id
                    Fl = if is_vec
                        _link_force_vectorial_lattice(
                            f_h, rho_h, p_h, B_h, B0_h, links_h, lat, cparams, inv_mu0, mode_code,
                            has_mhd, split_b0, include_maxwell, l,
                        )
                    else
                        _link_force_lattice(
                            f_h, rho_h, B_h, B0_h, links_h, lat, inv_mu0, mode_code,
                            has_mhd, split_b0, include_maxwell, l,
                        )
                    end
                    rx = (links_h.cut_pos[l, 1] - c_vec[1]) * lever_scale
                    ry = (links_h.cut_pos[l, 2] - c_vec[2]) * lever_scale
                    acc += rx * Fl[2] - ry * Fl[1]
                end
            end
            acc
        elseif links.n_links > 0
            lat_k = _gpu_lat(sim.backend, lat)
            buf = KernelAbstractions.zeros(sim.backend, FT, links.n_links)
            if is_vec
                k = _launch_ka(_bouzidi_torque2d_vectorial_links_kernel!, sim.backend, Val(1))
                k(
                    buf, f_active, fields.rho, fields.p, fields.B, fields.B0, links, lat_k, cparams,
                    inv_mu0, mode_code, has_mhd, split_b0, include_maxwell, target_id, c_vec, lever_scale;
                    ndrange = links.n_links,
                )
            else
                k = _launch_ka(_bouzidi_torque2d_links_kernel!, sim.backend, Val(1))
                k(
                    buf, f_active, fields.rho, fields.B, fields.B0, links, lat_k, inv_mu0, mode_code,
                    has_mhd, split_b0, include_maxwell, target_id, c_vec, lever_scale;
                    ndrange = links.n_links,
                )
            end
            _sync_cpu_ka!(sim.backend)
            sum(buf)
        else
            zero(FT)
        end
        tau_z_scaled = tau_z * force_scale
        if reduce_comm !== nothing
            tau_z_scaled = FT(global_reduce(Float64(tau_z_scaled), +, reduce_comm))
        end
        return tau_z_scaled
    else
        tau = if f_active isa Array
            f_h, _, rho_h, B_h, B0_h = _extract_active_host_arrays(sim)
            p_h = is_vec ? _as_host(fields.p) : FT[]
            links_h = _to_host_links(links)
            acc = zero(SVector{3, FT})
            @inbounds for l in 1:links_h.n_links
                if target_id == 0 || links_h.obstacle_id[l] == target_id
                    Fl = if is_vec
                        _link_force_vectorial_lattice(
                            f_h, rho_h, p_h, B_h, B0_h, links_h, lat, cparams, inv_mu0, mode_code,
                            has_mhd, split_b0, include_maxwell, l,
                        )
                    else
                        _link_force_lattice(
                            f_h, rho_h, B_h, B0_h, links_h, lat, inv_mu0, mode_code,
                            has_mhd, split_b0, include_maxwell, l,
                        )
                    end
                    rx = (links_h.cut_pos[l, 1] - c_vec[1]) * lever_scale
                    ry = (links_h.cut_pos[l, 2] - c_vec[2]) * lever_scale
                    rz = (links_h.cut_pos[l, 3] - c_vec[3]) * lever_scale
                    fx = Fl[1]
                    fy = Fl[2]
                    fz = C >= 3 ? Fl[3] : zero(FT)
                    acc += SVector{3, FT}(ry * fz - rz * fy, rz * fx - rx * fz, rx * fy - ry * fx)
                end
            end
            acc
        elseif links.n_links > 0
            lat_k = _gpu_lat(sim.backend, lat)
            buf = KernelAbstractions.zeros(sim.backend, FT, links.n_links, 3)
            if is_vec
                k = _launch_ka(_bouzidi_torque3d_vectorial_links_kernel!, sim.backend, Val(1))
                k(
                    buf, f_active, fields.rho, fields.p, fields.B, fields.B0, links, lat_k, cparams,
                    inv_mu0, mode_code, has_mhd, split_b0, include_maxwell, target_id, c_vec, lever_scale;
                    ndrange = links.n_links,
                )
            else
                k = _launch_ka(_bouzidi_torque3d_links_kernel!, sim.backend, Val(1))
                k(
                    buf, f_active, fields.rho, fields.B, fields.B0, links, lat_k, inv_mu0, mode_code,
                    has_mhd, split_b0, include_maxwell, target_id, c_vec, lever_scale;
                    ndrange = links.n_links,
                )
            end
            _sync_cpu_ka!(sim.backend)
            row = Array(sum(buf; dims = 1))
            @inbounds SVector{3, FT}(row[1, 1], row[1, 2], row[1, 3])
        else
            zero(SVector{3, FT})
        end
        tau_scaled = tau * force_scale
        if reduce_comm !== nothing
            tau_scaled = SVector{3, FT}(global_reduce(SVector{3, Float64}(tau_scaled), +, reduce_comm))
        end
        return tau_scaled
    end
end

"""
    compute_obstacle_torque(sim, center=nothing; obstacle_id=nothing, include_maxwell=true, scale=:grid)

Compute hydrodynamic + magnetic torque around `center` (defaults to the referenced obstacle's
`center` when available, or grid center) at exact cut points `x_w = cut_pos[l]`.
Returns scalar torque `τ_z` in `D=2` and `SVector{3, FT}` in `D=3`.
"""
function compute_obstacle_torque(
        sim,
        center = nothing;
        obstacle_id::Union{Nothing, Integer} = nothing,
        include_maxwell::Bool = true,
        scale::Symbol = :grid,
        _reduce_comm = nothing,
    )
    rcomm = _reduce_comm === nothing ? (sim.dist === nothing ? nothing : sim.dist.comm) : _reduce_comm
    obs = sim.obstacles
    if obs === nothing && hasproperty(sim, :fine) && sim.fine !== nothing
        if hasproperty(sim.fine, :sim)
            return compute_obstacle_torque(
                sim.fine.sim,
                center;
                obstacle_id = obstacle_id,
                include_maxwell = include_maxwell,
                scale = scale,
                _reduce_comm = rcomm,
            )
        end
        z = _zero_torque_from_state(sim.state)
        if rcomm !== nothing
            if z isa SVector
                FT = eltype(z)
                return SVector{3, FT}(global_reduce(SVector{3, Float64}(z), +, rcomm))
            else
                FT = typeof(z)
                return FT(global_reduce(Float64(z), +, rcomm))
            end
        end
        return z
    end
    obs === nothing && return _zero_torque_from_state(sim.state)
    return _compute_obstacle_torque_bundle(sim, obs, center, obstacle_id, include_maxwell, scale, rcomm)
end
