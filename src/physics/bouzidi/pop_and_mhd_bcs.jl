# ------------------------------------------------------------------------------
# Curved-wall reflection formulas (Bouzidi 2001 & Zhang 2012 anti-bounce-back)
# ------------------------------------------------------------------------------
@inline function _bouzidi_pop_value(
        f_f::FT,
        f_ff::FT,
        f_fff::FT,
        f_fo::FT,
        f_off::FT,
        delta_w::FT,
        q::FT,
        valid_up::Int,
        mode_code::Int,
    ) where {FT <: AbstractFloat}
    two = FT(2)
    if mode_code == MODE_BOUNCE_BACK || (q < FT(0.5) && valid_up == 0)
        return f_f - two * delta_w
    elseif mode_code == MODE_BOUZIDI_QUADRATIC && valid_up >= 2
        if q < FT(0.5)
            w0 = q * (one(FT) + two * q)
            w1 = one(FT) - FT(4) * q * q
            w2 = -q * (one(FT) - two * q)
            return @_fma(w0, f_f, @_fma(w1, f_ff, w2 * f_fff)) - two * delta_w
        else
            inv_denom = one(FT) / (q * (one(FT) + two * q))
            w1 = (two * q - one(FT)) / q
            w2 = (one(FT) - two * q) / (one(FT) + two * q)
            return inv_denom * f_f + @_fma(w1, f_fo, w2 * f_off) - (two * inv_denom) * delta_w
        end
    else
        # Linear Bouzidi (or quadratic automatic fallback when valid_up == 1)
        if q < FT(0.5)
            two_q = two * q
            return @_fma(two_q, f_f, (one(FT) - two_q) * f_ff) - two * delta_w
        else
            inv_2q = one(FT) / (two * q)
            return inv_2q * f_f + ((two * q - one(FT)) * inv_2q) * f_fo - (delta_w / q)
        end
    end
end

@inline function _curved_abb(
        psi_f::FT,
        psi_ff::FT,
        psi_fo::FT,
        psi_sym_w::FT,
        q::FT,
        valid_up::Int,
        use_curved::Bool,
    ) where {FT <: AbstractFloat}
    if !use_curved || (q < FT(0.5) && valid_up == 0)
        return psi_sym_w - psi_f
    elseif q < FT(0.5)
        two_q = FT(2) * q
        return psi_sym_w - @_fma(two_q, psi_f, (one(FT) - two_q) * psi_ff)
    else
        inv_2q = one(FT) / (FT(2) * q)
        return inv_2q * (psi_sym_w - psi_f) + ((FT(2) * q - one(FT)) * inv_2q) * psi_fo
    end
end

@inline function _link_arrays(links::BoundaryLinkList)
    return (
        links.fluid_idx,
        links.solid_idx,
        links.upstream_idx,
        links.upstream2_idx,
        links.dir_i,
        links.opp_i,
        links.is_valid_up,
        links.thermal_kind,
        links.mag_kind,
        links.q,
        links.wall_T,
        links.wall_normal,
        links.wall_u,
        links.wall_B,
        links.hydro_kind,
        links.wall_rho,
        links.wall_p,
    )
end

@inline function _smap_arrays(smap::SolidBoundaryMap)
    return (
        smap.solid_idx,
        smap.fluid_idx,
        smap.thermal_kind,
        smap.mag_kind,
        smap.wall_T,
        smap.wall_u,
        smap.wall_B,
        smap.hydro_kind,
        smap.wall_rho,
        smap.wall_p,
    )
end

# ------------------------------------------------------------------------------
# 1. Hydrodynamic population f_* curved-wall closure
# ------------------------------------------------------------------------------
@inline function _link_pop_bc_raw!(
        f_src,
        rho_arr,
        larrs::Tuple,
        n_sp::Int,
        lat::VelocitySet{D, Q, FT},
        mode_code::Int,
        l::Int,
    ) where {D, Q, FT}
    fluid_idx, solid_idx, upstream_idx, upstream2_idx, dir_i, opp_i, is_valid_up, _, _, q_arr, _, _, wall_u, _, hydro_kind, wall_rho, wall_p = larrs
    @inbounds begin
        sf = fluid_idx[l]
        ss = solid_idx[l]
        sff = upstream_idx[l]
        sfff = upstream2_idx[l]
        i = dir_i[l]
        oi = opp_i[l]
        q = q_arr[l]
        vup = is_valid_up[l]

        i_off = (i - 1) * n_sp
        oi_off = (oi - 1) * n_sp
        f_f = f_src[sf + i_off]
        f_ff = f_src[sff + i_off]
        f_fff = f_src[sfff + i_off]
        f_fo = f_src[sf + oi_off]
        f_off = f_src[sff + oi_off]

        c_dot_u = zero(FT)
        for d in 1:D
            c_dot_u = @_fma(FT(lat.c[d, i]), wall_u[l, d], c_dot_u)
        end
        delta_w = lat.w[i] * rho_arr[sf] * c_dot_u * lat.inv_cs2
        f_src[ss + oi_off] = _bouzidi_pop_value(f_f, f_ff, f_fff, f_fo, f_off, delta_w, q, vup, mode_code)
    end
    return nothing
end

@inline function _link_pop_bc!(
        f_src,
        rho_arr,
        links::BoundaryLinkList,
        lat::VelocitySet,
        mode_code::Int,
        l::Int,
    )
    return _link_pop_bc_raw!(f_src, rho_arr, _link_arrays(links), links.n_spatial, lat, mode_code, l)
end

@kernel function _obstacle_pop_bc_kernel!(
        f_src, @Const(rho_arr), links::BoundaryLinkList, lat::VelocitySet, mode_code::Int
    )
    l = @index(Global, Linear)
    _link_pop_bc!(f_src, rho_arr, links, lat, mode_code, l)
end

"""
    apply_obstacle_pop_bcs!(f_src, rho_arr, lat, obs::ObstacleBundle, backend; use_ka=false)

Enforce no-slip wall bounce-back or linear/quadratic Bouzidi curved-wall interpolation on
the primary distribution `f_src` across all solid-fluid links in `obs.links_f`.
"""
function apply_obstacle_pop_bcs!(
        f_src,
        rho_arr,
        lat::VelocitySet{D, Q, FT},
        obs::ObstacleBundle{D, C, FT},
        backend;
        use_ka::Bool = false,
    ) where {D, Q, C, FT}
    links = obs.links_f
    links.n_links == 0 && return nothing
    mode_code = _mode_to_int(obs.mode)
    if !use_ka && backend isa KernelAbstractions.CPU && f_src isa Array
        larrs = _link_arrays(links)
        n_sp = links.n_spatial
        n_links = links.n_links
        @_cpu_batch for l in 1:n_links
            _link_pop_bc_raw!(f_src, rho_arr, larrs, n_sp, lat, mode_code, l)
        end
    else
        k = _launch_ka(_obstacle_pop_bc_kernel!, backend, Val(1))
        k(f_src, rho_arr, links, _gpu_lat(backend, lat), mode_code; ndrange = links.n_links)
        _sync_cpu_ka!(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 2. Transverse auxiliary population phi_{a,k} curved-wall closure
# ------------------------------------------------------------------------------
@inline function _link_transverse_bc_raw!(
        phi_src,
        rho_arr,
        larrs::Tuple,
        n_sp::Int,
        lat_t::VelocitySet{D, Qt, FT},
        a_comp::Int,
        use_curved::Bool,
        l::Int,
    ) where {D, Qt, FT}
    fluid_idx, solid_idx, upstream_idx, _, dir_i, opp_i, is_valid_up, _, _, q_arr, _, _, wall_u, _, hydro_kind, wall_rho, _ = larrs
    @inbounds begin
        sf = fluid_idx[l]
        ss = solid_idx[l]
        sff = upstream_idx[l]
        k = dir_i[l]
        ok = opp_i[l]
        q = q_arr[l]
        vup = is_valid_up[l]

        k_off = (k - 1) * n_sp
        ok_off = (ok - 1) * n_sp
        psi_f = phi_src[sf + k_off]
        psi_ff = phi_src[sff + k_off]
        psi_fo = phi_src[sf + ok_off]
        psi_sym = FT(2) * lat_t.w[k] * rho_arr[sf] * wall_u[l, a_comp]
        phi_src[ss + ok_off] = _curved_abb(psi_f, psi_ff, psi_fo, psi_sym, q, vup, use_curved)
    end
    return nothing
end

@inline function _link_transverse_bc!(
        phi_src,
        rho_arr,
        links::BoundaryLinkList,
        lat_t::VelocitySet,
        a_comp::Int,
        use_curved::Bool,
        l::Int,
    )
    return _link_transverse_bc_raw!(phi_src, rho_arr, _link_arrays(links), links.n_spatial, lat_t, a_comp, use_curved, l)
end

@kernel function _obstacle_trans_bc_kernel!(
        phi_src, @Const(rho_arr), links::BoundaryLinkList, lat_t::VelocitySet, a_comp::Int, use_curved::Bool
    )
    l = @index(Global, Linear)
    _link_transverse_bc!(phi_src, rho_arr, links, lat_t, a_comp, use_curved, l)
end

"""
    apply_obstacle_transverse_bcs!(phi_src, rho_arr, lat_t, obs::ObstacleBundle, a_comp, backend; use_ka=false)

Enforce no-slip transverse velocity anti-bounce-back (and Bouzidi curved-wall interpolation)
on auxiliary transverse distribution `phi_{a_comp}` across `obs.links_t`.
"""
function apply_obstacle_transverse_bcs!(
        phi_src,
        rho_arr,
        lat_t::VelocitySet{D, Qt, FT},
        obs::ObstacleBundle{D, C, FT},
        a_comp::Int,
        backend;
        use_ka::Bool = false,
    ) where {D, Qt, C, FT}
    links = obs.links_t
    (links === nothing || links.n_links == 0) && return nothing
    use_curved = obs.mode !== :bounce_back
    if !use_ka && backend isa KernelAbstractions.CPU && phi_src isa Array
        larrs = _link_arrays(links)
        n_sp = links.n_spatial
        n_links = links.n_links
        @_cpu_batch for l in 1:n_links
            _link_transverse_bc_raw!(phi_src, rho_arr, larrs, n_sp, lat_t, a_comp, use_curved, l)
        end
    else
        k = _launch_ka(_obstacle_trans_bc_kernel!, backend, Val(1))
        k(phi_src, rho_arr, links, _gpu_lat(backend, lat_t), a_comp, use_curved; ndrange = links.n_links)
        _sync_cpu_ka!(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 3. Total-energy h_i curved-wall closure (isothermal & adiabatic)
# ------------------------------------------------------------------------------
@inline function _link_energy_bc_raw!(
        h_src,
        p_arr,
        B_arr,
        B0_arr,
        larrs::Tuple,
        n_sp::Int,
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        use_curved::Bool,
        mode_code::Int,
        l::Int,
    ) where {D, Q, C, FT, HasMHD, SplitB0}
    fluid_idx, solid_idx, upstream_idx, upstream2_idx, dir_i, opp_i, is_valid_up, thermal_kind, _, q_arr, wall_T, _, wall_u, _, hydro_kind, wall_rho, wall_p = larrs
    @inbounds begin
        sf = fluid_idx[l]
        ss = solid_idx[l]
        sff = upstream_idx[l]
        sfff = upstream2_idx[l]
        i = dir_i[l]
        oi = opp_i[l]
        i_off = (i - 1) * n_sp
        oi_off = (oi - 1) * n_sp

        if thermal_kind[l] == THERMAL_ADIABATIC
            h_f = h_src[sf + i_off]
            h_ff = h_src[sff + i_off]
            h_fff = h_src[sfff + i_off]
            h_fo = h_src[sf + oi_off]
            h_off = h_src[sff + oi_off]
            h_src[ss + oi_off] = _bouzidi_pop_value(
                h_f, h_ff, h_fff, h_fo, h_off, zero(FT), q_arr[l], is_valid_up[l], mode_code,
            )
        else
            p_w = max(p_arr[sf], cparams.p_floor)
            rho_w = max(p_w / (cparams.R_gas * wall_T[l]), cparams.rho_floor)
            u_w = SVector{C, FT}(ntuple(a -> wall_u[l, a], Val(C)))
            B_evol_w = if HasMHD
                SVector{C, FT}(ntuple(a -> B_arr[sf + (a - 1) * n_sp], Val(C)))
            else
                zero(SVector{C, FT})
            end
            B0_w = if HasMHD && SplitB0
                SVector{C, FT}(ntuple(a -> B0_arr[sf + (a - 1) * n_sp], Val(C)))
            else
                zero(SVector{C, FT})
            end
            u_sq = zero(FT)
            b_sq = zero(FT)
            for a in 1:C
                u_sq = @_fma(u_w[a], u_w[a], u_sq)
                if HasMHD
                    b_sq = @_fma(B_evol_w[a], B_evol_w[a], b_sq)
                end
            end
            E_w = p_w / (cparams.gamma - one(FT)) + FT(0.5) * rho_w * u_sq +
                (HasMHD ? FT(0.5) * cparams.inv_mu0 * b_sq : zero(FT))
            q_Ew, R_Ew = compute_energy_flux_and_tensor(
                E_w, rho_w, u_w, p_w, B_evol_w, B0_w, cparams.inv_mu0, lat.cs2,
                Val(D), Val(HasMHD), Val(SplitB0),
            )
            psi_sym = equilibrium_energy(lat, i, E_w, q_Ew, R_Ew) +
                equilibrium_energy(lat, oi, E_w, q_Ew, R_Ew)
            h_f = h_src[sf + i_off]
            h_ff = h_src[sff + i_off]
            h_fo = h_src[sf + oi_off]
            h_src[ss + oi_off] = _curved_abb(
                h_f, h_ff, h_fo, psi_sym, q_arr[l], is_valid_up[l], use_curved,
            )
        end
    end
    return nothing
end

@inline function _link_energy_bc!(
        h_src,
        p_arr,
        B_arr,
        B0_arr,
        links::BoundaryLinkList,
        lat::VelocitySet,
        cparams::CompressibleParams,
        use_curved::Bool,
        mode_code::Int,
        l::Int,
    )
    return _link_energy_bc_raw!(
        h_src, p_arr, B_arr, B0_arr, _link_arrays(links), links.n_spatial, lat, cparams, use_curved, mode_code, l,
    )
end

@kernel function _obstacle_energy_bc_kernel!(
        h_src,
        @Const(p_arr),
        @Const(B_arr),
        @Const(B0_arr),
        links::BoundaryLinkList,
        lat::VelocitySet,
        cparams::CompressibleParams,
        use_curved::Bool,
        mode_code::Int,
    )
    l = @index(Global, Linear)
    _link_energy_bc!(h_src, p_arr, B_arr, B0_arr, links, lat, cparams, use_curved, mode_code, l)
end

"""
    apply_obstacle_energy_bcs!(h_src, p_arr, B_arr, B0_arr, lat, cparams, obs::ObstacleBundle, backend; use_ka=false)

Enforce adiabatic (Neumann) or isothermal (anti-bounce-back / Bouzidi curved-wall)
thermal boundary conditions on the total-energy population `h_src` across `obs.links_f`.
"""
function apply_obstacle_energy_bcs!(
        h_src,
        p_arr,
        B_arr,
        B0_arr,
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT},
        obs::ObstacleBundle{D, C, FT},
        backend;
        use_ka::Bool = false,
    ) where {D, Q, C, FT}
    links = obs.links_f
    links.n_links == 0 && return nothing
    use_curved = obs.mode !== :bounce_back
    mode_code = _mode_to_int(obs.mode)
    if !use_ka && backend isa KernelAbstractions.CPU && h_src isa Array
        larrs = _link_arrays(links)
        n_sp = links.n_spatial
        n_links = links.n_links
        @_cpu_batch for l in 1:n_links
            _link_energy_bc_raw!(h_src, p_arr, B_arr, B0_arr, larrs, n_sp, lat, cparams, use_curved, mode_code, l)
        end
    else
        k = _launch_ka(_obstacle_energy_bc_kernel!, backend, Val(1))
        k(h_src, p_arr, B_arr, B0_arr, links, _gpu_lat(backend, lat), cparams, use_curved, mode_code; ndrange = links.n_links)
        _sync_cpu_ka!(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 4. Vector magnetic g_k (+ GLM ψ) curved-wall closure
# ------------------------------------------------------------------------------
@inline _mag_ncomp_lin(g::AbstractArray{<:Any, 3}) = size(g, 3)
@inline _mag_ncomp_lin(g::AbstractArray{<:Any, 4}) = size(g, 4)
@inline _mag_ncomp_lin(g::AbstractArray{<:Any, 5}) = size(g, 5)

@inline function _link_magnetic_bc_raw!(
        g_src,
        B_arr,
        B0_arr,
        larrs::Tuple,
        n_sp::Int,
        lat_m::VelocitySet{D, Qm, FT},
        use_curved::Bool,
        vc::Val{C},
        l::Int,
    ) where {D, Qm, C, FT}
    fluid_idx, solid_idx, upstream_idx, _, dir_i, opp_i, is_valid_up, _, mag_kind, q_arr, _, wall_normal, wall_u, wall_B, hydro_kind, _, _ = larrs
    C_mag = _mag_ncomp_lin(g_src)
    @inbounds begin
        sf = fluid_idx[l]
        ss = solid_idx[l]
        sff = upstream_idx[l]
        k = dir_i[l]
        ok = opp_i[l]
        q = q_arr[l]
        vup = is_valid_up[l]
        mk = mag_kind[l]
        two_wk = FT(2) * lat_m.w[k]

        if mk == MAG_INSULATING
            for c in 1:C
                col_f = (k - 1 + Qm * (c - 1)) * n_sp
                col_o = (ok - 1 + Qm * (c - 1)) * n_sp
                psi_sym = two_wk * wall_B[l, c]
                g_src[ss + col_o] = _curved_abb(
                    g_src[sf + col_f], g_src[sff + col_f], g_src[sf + col_o],
                    psi_sym, q, vup, use_curved,
                )
            end
            if C_mag > C
                col_f = (k - 1 + Qm * C) * n_sp
                col_o = (ok - 1 + Qm * C) * n_sp
                g_src[ss + col_o] = _curved_abb(
                    g_src[sf + col_f], g_src[sff + col_f], g_src[sf + col_o],
                    zero(FT), q, vup, use_curved,
                )
            end
        elseif mk == MAG_CONDUCTING
            n_pad = SVector{C, FT}(ntuple(c -> c <= D ? wall_normal[l, c] : zero(FT), vc))
            gf_vec = SVector{C, FT}(ntuple(c -> g_src[sf + (k - 1 + Qm * (c - 1)) * n_sp], vc))
            gff_vec = SVector{C, FT}(ntuple(c -> g_src[sff + (k - 1 + Qm * (c - 1)) * n_sp], vc))
            gfo_vec = SVector{C, FT}(ntuple(c -> g_src[sf + (ok - 1 + Qm * (c - 1)) * n_sp], vc))
            bw_vec = SVector{C, FT}(ntuple(c -> wall_B[l, c], vc))

            gf_n = zero(FT)
            gff_n = zero(FT)
            gfo_n = zero(FT)
            bw_n = zero(FT)
            for c in 1:C
                nc = n_pad[c]
                gf_n = @_fma(gf_vec[c], nc, gf_n)
                gff_n = @_fma(gff_vec[c], nc, gff_n)
                gfo_n = @_fma(gfo_vec[c], nc, gfo_n)
                bw_n = @_fma(bw_vec[c], nc, bw_n)
            end
            gin_n = _curved_abb(gf_n, gff_n, gfo_n, two_wk * bw_n, q, vup, use_curved)

            # Moving-conductor tangential induction flux shift when wall_u != 0 (e.g. M-I ExB reservoir)
            has_uw = hydro_kind[l] == HYDRO_RESERVOIR && B_arr !== nothing
            flux_vec = if has_uw
                uw = SVector{C, FT}(ntuple(c -> wall_u[l, c], vc))
                btot = if B0_arr !== nothing
                    SVector{C, FT}(ntuple(c -> B_arr[sf + (c - 1) * n_sp] + B0_arr[sf + (c - 1) * n_sp], vc))
                else
                    SVector{C, FT}(ntuple(c -> B_arr[sf + (c - 1) * n_sp], vc))
                end
                SVector{C, FT}(
                    ntuple(vc) do a
                        fl = zero(FT)
                        for b in 1:D
                            fl = @_fma(FT(lat_m.c[b, k]), uw[b] * btot[a] - btot[b] * uw[a], fl)
                        end
                        fl
                    end,
                )
            else
                zero(SVector{C, FT})
            end
            flux_n = zero(FT)
            if has_uw
                for c in 1:C
                    flux_n = @_fma(flux_vec[c], n_pad[c], flux_n)
                end
            end
            shift_coef = two_wk * lat_m.inv_cs2

            for c in 1:C
                col_o = (ok - 1 + Qm * (c - 1)) * n_sp
                gt_fc = gf_vec[c] - gf_n * n_pad[c]
                if has_uw
                    flux_tc = flux_vec[c] - flux_n * n_pad[c]
                    gt_fc -= shift_coef * flux_tc
                end
                g_src[ss + col_o] = @_fma(gin_n, n_pad[c], gt_fc)
            end
            if C_mag > C
                col_f = (k - 1 + Qm * C) * n_sp
                col_o = (ok - 1 + Qm * C) * n_sp
                g_src[ss + col_o] = g_src[sf + col_f]
            end
        else
            for c in 1:C_mag
                col_f = (k - 1 + Qm * (c - 1)) * n_sp
                col_o = (ok - 1 + Qm * (c - 1)) * n_sp
                g_src[ss + col_o] = g_src[sf + col_f]
            end
        end
    end
    return nothing
end

@inline function _link_magnetic_bc!(
        g_src,
        B_arr,
        B0_arr,
        links::BoundaryLinkList,
        lat_m::VelocitySet,
        use_curved::Bool,
        vc::Val{C},
        l::Int,
    ) where {C}
    return _link_magnetic_bc_raw!(g_src, B_arr, B0_arr, _link_arrays(links), links.n_spatial, lat_m, use_curved, vc, l)
end

@kernel function _obstacle_mag_bc_kernel!(
        g_src, B_arr, B0_arr, links::BoundaryLinkList, lat_m::VelocitySet, use_curved::Bool, vc::Val{C}
    ) where {C}
    l = @index(Global, Linear)
    _link_magnetic_bc!(g_src, B_arr, B0_arr, links, lat_m, use_curved, vc, l)
end

"""
    apply_obstacle_magnetic_bcs!(g_src, lat_m, obs::ObstacleBundle, vc, backend; use_ka=false, B_arr=nothing, B0_arr=nothing)

Enforce insulating, prescribed-`B`, conducting (including moving-conductor ``\\mathbf{u}_w\\times\\mathbf{B}``
tangential induction flux when `B_arr` is supplied), or Neumann surface magnetic boundary
conditions on Dellar vector buffer `g_src` across `obs.links_m`.
"""
function apply_obstacle_magnetic_bcs!(
        g_src,
        lat_m::VelocitySet{D, Qm, FT},
        obs::ObstacleBundle{D, C, FT},
        vc::Val{C},
        backend;
        use_ka::Bool = false,
        B_arr = nothing,
        B0_arr = nothing,
    ) where {D, Qm, C, FT}
    links = obs.links_m
    (links === nothing || links.n_links == 0) && return nothing
    use_curved = obs.mode !== :bounce_back
    if !use_ka && backend isa KernelAbstractions.CPU && g_src isa Array
        larrs = _link_arrays(links)
        n_sp = links.n_spatial
        n_links = links.n_links
        @_cpu_batch for l in 1:n_links
            _link_magnetic_bc_raw!(g_src, B_arr, B0_arr, larrs, n_sp, lat_m, use_curved, vc, l)
        end
    else
        k = _launch_ka(_obstacle_mag_bc_kernel!, backend, Val(1))
        k(g_src, B_arr, B0_arr, links, _gpu_lat(backend, lat_m), use_curved, vc; ndrange = links.n_links)
        _sync_cpu_ka!(backend)
    end
    return nothing
end
