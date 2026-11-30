# ------------------------------------------------------------------------------
# 4b. Vectorial Jin-Xin / Bouchut Obstacle Boundary Conditions (f_src: Q x (C+2))
# ------------------------------------------------------------------------------
@inline function _link_vectorial_bc_raw!(
        f_src,
        rho_arr,
        p_arr,
        B_arr,
        B0_arr,
        larrs,
        n_sp::Int,
        lat::VelocitySet{D, Q, FT},
        cparams::CompressibleParams{D, C, FT, HasMHD, SplitB0},
        use_curved::Bool,
        mode_code::Int,
        l::Int,
    ) where {D, Q, C, FT <: AbstractFloat, HasMHD, SplitB0}
    (fluid_idx, solid_idx, upstream_idx, upstream2_idx, dir_i, opp_i, is_valid_up, thermal_kind, _, q_arr, wall_T, _, wall_u, _, hydro_kind, wall_rho, wall_p) = larrs
    @inbounds begin
        sf = fluid_idx[l]
        ss = solid_idx[l]
        sff = upstream_idx[l]
        sfff = upstream2_idx[l]
        i = dir_i[l]
        oi = opp_i[l]
        q_val = q_arr[l]
        vup = is_valid_up[l]

        u_w = SVector{C, FT}(ntuple(a -> wall_u[l, a], Val(C)))
        B_evol_w = HasMHD ? SVector{C, FT}(ntuple(a -> B_arr[sf + (a - 1) * n_sp], Val(C))) : zero(SVector{C, FT})
        B0_w = (HasMHD && SplitB0) ? SVector{C, FT}(ntuple(a -> B0_arr[sf + (a - 1) * n_sp], Val(C))) : zero(SVector{C, FT})

        if hydro_kind[l] == HYDRO_RESERVOIR
            rho_r = wall_rho[l]
            p_r = wall_p[l]
            U_r, F_r = vectorial_state_and_flux(
                rho_r, u_w, p_r, B_evol_w, B0_w, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2,
                cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
            )
            for m in 1:(C + 2)
                col_om = (oi - 1 + Q * (m - 1)) * n_sp
                f_src[ss + col_om] = equilibrium_vectorial(lat, oi, m, U_r, F_r)
            end
            return nothing
        end

        rho_f = max(rho_arr[sf], cparams.rho_floor)
        is_iso = thermal_kind[l] != THERMAL_ADIABATIC
        p_w = max(p_arr[sf], cparams.p_floor)
        rho_w = is_iso ? max(p_w / (cparams.R_gas * wall_T[l]), cparams.rho_floor) : rho_f

        c_dot_u = zero(FT)
        for d in 1:D
            c_dot_u = @_fma(FT(lat.c[d, i]), u_w[d], c_dot_u)
        end
        delta_mass = lat.w[i] * rho_w * c_dot_u * lat.inv_cs2
        col_f1 = (i - 1) * n_sp
        col_o1 = (oi - 1) * n_sp
        f_src[ss + col_o1] = _bouzidi_pop_value(
            f_src[sf + col_f1], f_src[sff + col_f1], f_src[sfff + col_f1],
            f_src[sf + col_o1], f_src[sff + col_o1], delta_mass, q_val, vup, mode_code,
        )

        B_tot_w = (HasMHD && SplitB0) ? (B_evol_w + B0_w) : B_evol_w
        m_Bw = rho_w * u_w
        two_w = FT(2) * lat.w[i]

        for a in 1:C
            m = 1 + a
            col_fm = (i - 1 + Q * (m - 1)) * n_sp
            col_om = (oi - 1 + Q * (m - 1)) * n_sp
            psi_sym = two_w * m_Bw[a]
            f_src[ss + col_om] = _curved_abb(
                f_src[sf + col_fm], f_src[sff + col_fm], f_src[sf + col_om],
                psi_sym, q_val, vup, use_curved,
            )
        end

        mE = C + 2
        col_fE = (i - 1 + Q * (mE - 1)) * n_sp
        col_oE = (oi - 1 + Q * (mE - 1)) * n_sp
        if !is_iso
            E_w_ad = vectorial_total_energy(
                rho_w, u_w, p_w, B_evol_w, B_tot_w, cparams.gamma, cparams.inv_mu0, zero(FT), Val(HasMHD),
            )
            delta_E = lat.w[i] * (E_w_ad + p_w) * c_dot_u * lat.inv_cs2
            f_src[ss + col_oE] = _bouzidi_pop_value(
                f_src[sf + col_fE], f_src[sff + col_fE], f_src[sfff + col_fE],
                f_src[sf + col_oE], f_src[sff + col_oE], delta_E, q_val, vup, mode_code,
            )
        else
            E_w = vectorial_total_energy(
                rho_w, u_w, p_w, B_evol_w, B_tot_w, cparams.gamma, cparams.inv_mu0, cparams.boris_inv_cA2, Val(HasMHD),
            )
            psi_sym_E = two_w * E_w
            f_src[ss + col_oE] = _curved_abb(
                f_src[sf + col_fE], f_src[sff + col_fE], f_src[sf + col_oE],
                psi_sym_E, q_val, vup, use_curved,
            )
        end
    end
    return nothing
end

@kernel function _obstacle_vectorial_bc_kernel!(
        f_src, @Const(rho_arr), @Const(p_arr), @Const(B_arr), @Const(B0_arr),
        links::BoundaryLinkList, lat::VelocitySet, cparams::CompressibleParams,
        use_curved::Bool, mode_code::Int,
    )
    l = @index(Global, Linear)
    _link_vectorial_bc_raw!(
        f_src, rho_arr, p_arr, B_arr, B0_arr, _link_arrays(links), links.n_spatial,
        lat, cparams, use_curved, mode_code, l,
    )
end

"""
    apply_obstacle_vectorial_bcs!(f_src, rho_arr, p_arr, B_arr, B0_arr, lat, cparams, obs::ObstacleBundle, backend; use_ka=false)

Enforce no-slip velocity, isothermal/adiabatic thermal, and Boris-MHD curved-wall
Bouzidi boundary conditions on the vectorial Jin–Xin buffer `f_src` across `obs.links_f`.
"""
function apply_obstacle_vectorial_bcs!(
        f_src,
        rho_arr,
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
    if !use_ka && backend isa KernelAbstractions.CPU && f_src isa Array
        larrs = _link_arrays(links)
        n_sp = links.n_spatial
        n_links = links.n_links
        @_cpu_batch for l in 1:n_links
            _link_vectorial_bc_raw!(
                f_src, rho_arr, p_arr, B_arr, B0_arr, larrs, n_sp,
                lat, cparams, use_curved, mode_code, l,
            )
        end
    else
        k = _launch_ka(_obstacle_vectorial_bc_kernel!, backend, Val(1))
        k(f_src, rho_arr, p_arr, B_arr, B0_arr, links, _gpu_lat(backend, lat), cparams, use_curved, mode_code; ndrange = links.n_links)
        _sync_cpu_ka!(backend)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# 5. Solid boundary macroscopic extrapolation (guards centered FD stencils)
# ------------------------------------------------------------------------------
@inline function _cell_obstacle_macro_bc_raw!(
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        psi_arr,
        sarrs::Tuple,
        n_sp::Int,
        ::Val{C},
        ::Val{HasMHD},
        ::Val{IsComp},
        idx::Int,
        ::Type{FT},
    ) where {C, FT, HasMHD, IsComp}
    solid_idx, fluid_idx, thermal_kind, mag_kind, wall_T, wall_u, wall_B, hydro_kind, wall_rho, wall_p = sarrs
    @inbounds begin
        ss = solid_idx[idx]
        sf = fluid_idx[idx]

        if hydro_kind[idx] == HYDRO_RESERVOIR
            rho_arr[ss] = wall_rho[idx]
            p_arr[ss] = wall_p[idx]
            for c in 1:C
                off_s = ss + (c - 1) * n_sp
                u_arr[off_s] = wall_u[idx, c]
            end
            if IsComp
                T_arr[ss] = wall_T[idx]
                E_arr[ss] = E_arr[sf]
            end
        else
            rho_arr[ss] = rho_arr[sf]
            p_arr[ss] = p_arr[sf]
            for c in 1:C
                off_s = ss + (c - 1) * n_sp
                off_f = sf + (c - 1) * n_sp
                u_arr[off_s] = FT(2) * wall_u[idx, c] - u_arr[off_f]
            end

            if IsComp
                if thermal_kind[idx] == THERMAL_ISOTHERMAL
                    Tw = wall_T[idx]
                    T_ext = FT(2) * Tw - T_arr[sf]
                    T_arr[ss] = max(T_ext, FT(0.25) * Tw)
                else
                    T_arr[ss] = T_arr[sf]
                end
                E_arr[ss] = E_arr[sf]
            end
        end

        if HasMHD && !isempty(B_arr)
            mk = mag_kind[idx]
            if mk == MAG_INSULATING
                for c in 1:C
                    off_s = ss + (c - 1) * n_sp
                    off_f = sf + (c - 1) * n_sp
                    B_arr[off_s] = FT(2) * wall_B[idx, c] - B_arr[off_f]
                end
            else
                for c in 1:C
                    off_s = ss + (c - 1) * n_sp
                    off_f = sf + (c - 1) * n_sp
                    B_arr[off_s] = B_arr[off_f]
                end
            end
            if !isempty(psi_arr)
                psi_arr[ss] = zero(FT)
            end
        end
    end
    return nothing
end

@inline function _cell_obstacle_macro_bc!(
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        psi_arr,
        smap::SolidBoundaryMap{FT},
        vc::Val{C},
        vmhd::Val{HasMHD},
        vcomp::Val{IsComp},
        idx::Int,
    ) where {C, FT, HasMHD, IsComp}
    return _cell_obstacle_macro_bc_raw!(
        rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, psi_arr,
        _smap_arrays(smap), smap.n_spatial, vc, vmhd, vcomp, idx, FT,
    )
end

@kernel function _obstacle_macro_bc_kernel!(
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        psi_arr,
        smap::SolidBoundaryMap,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vcomp::Val{IsComp},
    ) where {C, HasMHD, IsComp}
    idx = @index(Global, Linear)
    _cell_obstacle_macro_bc!(rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, psi_arr, smap, vc, vmhd, vcomp, idx)
end

"""
    apply_obstacle_macro_bcs!(rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, psi_arr,
                              obs::ObstacleBundle, vc, vmhd, vcomp, backend; use_ka=false)

Populate solid boundary cells adjacent to fluid cells (`obs.solid_bmap`) with interior
velocity/temperature/magnetic boundary values so Pass-2 finite-difference stencils (`∇u`,
`∇T`, shock sensor, and div-B diagnostics) see consistent surface data.
"""
function apply_obstacle_macro_bcs!(
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        psi_arr,
        obs::ObstacleBundle{D, C, FT},
        vc::Val{C},
        vmhd::Val{HasMHD},
        vcomp::Val{IsComp},
        backend;
        use_ka::Bool = false,
    ) where {D, C, FT, HasMHD, IsComp}
    smap = obs.solid_bmap
    smap.n_cells == 0 && return nothing
    if !use_ka && backend isa KernelAbstractions.CPU && u_arr isa Array
        sarrs = _smap_arrays(smap)
        n_sp = smap.n_spatial
        n_cells = smap.n_cells
        arr_bufs = (rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, psi_arr)
        @_cpu_batch for idx in 1:n_cells
            _cell_obstacle_macro_bc_raw!(
                arr_bufs[1], arr_bufs[2], arr_bufs[3], arr_bufs[4], arr_bufs[5], arr_bufs[6], arr_bufs[7],
                sarrs, n_sp, vc, vmhd, vcomp, idx, FT,
            )
        end
    else
        k = _launch_ka(_obstacle_macro_bc_kernel!, backend, Val(1))
        k(rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, psi_arr, smap, vc, vmhd, vcomp; ndrange = smap.n_cells)
        _sync_cpu_ka!(backend)
    end
    return nothing
end
