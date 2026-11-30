# ------------------------------------------------------------------------------
# Conservative Berger–Colella Coarse–Fine Flux Refluxing (:vectorial axial stencils)
# ------------------------------------------------------------------------------
@inline function _face_coarse_idx(
        ::Int, c_ax::Int, ::NTuple{1, Int}, ::Int, ::Int, ::Int
    )
    return (c_ax,)
end

@inline function _face_coarse_idx(
        d::Int, c_ax::Int, starts::NTuple{2, Int}, h_c::Int, it1::Int, ::Int
    )
    return d == 1 ? (c_ax, h_c + starts[2] - 1 + it1) : (h_c + starts[1] - 1 + it1, c_ax)
end

@inline function _face_coarse_idx(
        d::Int, c_ax::Int, starts::NTuple{3, Int}, h_c::Int, it1::Int, it2::Int
    )
    if d == 1
        return (c_ax, h_c + starts[2] - 1 + it1, h_c + starts[3] - 1 + it2)
    elseif d == 2
        return (h_c + starts[1] - 1 + it1, c_ax, h_c + starts[3] - 1 + it2)
    else
        return (h_c + starts[1] - 1 + it1, h_c + starts[2] - 1 + it2, c_ax)
    end
end

@inline function _fine_face_flux_sum(
        arr, ::Val{1}, ::Int, f_int_d::Int, f_gh_d::Int, ::Int, ::Int, ::Int,
        q_out::Int, q_in::Int, m::Int, ::Type{FT},
    ) where {FT}
    @inbounds return arr[f_int_d, q_out, m] - arr[f_gh_d, q_in, m]
end

@inline function _fine_face_flux_sum(
        arr, ::Val{2}, d::Int, f_int_d::Int, f_gh_d::Int, h_f::Int, it1::Int, ::Int,
        q_out::Int, q_in::Int, m::Int, ::Type{FT},
    ) where {FT}
    ft0 = h_f + 2 * (it1 - 1) + 1
    @inbounds if d == 1
        return (arr[f_int_d, ft0, q_out, m] - arr[f_gh_d, ft0, q_in, m]) +
            (arr[f_int_d, ft0 + 1, q_out, m] - arr[f_gh_d, ft0 + 1, q_in, m])
    else
        return (arr[ft0, f_int_d, q_out, m] - arr[ft0, f_gh_d, q_in, m]) +
            (arr[ft0 + 1, f_int_d, q_out, m] - arr[ft0 + 1, f_gh_d, q_in, m])
    end
end

@inline function _fine_face_flux_sum(
        arr, ::Val{3}, d::Int, f_int_d::Int, f_gh_d::Int, h_f::Int, it1::Int, it2::Int,
        q_out::Int, q_in::Int, m::Int, ::Type{FT},
    ) where {FT}
    ft1 = h_f + 2 * (it1 - 1) + 1
    ft2 = h_f + 2 * (it2 - 1) + 1
    acc = zero(FT)
    @inbounds for o2 in 0:1, o1 in 0:1
        if d == 1
            acc += arr[f_int_d, ft1 + o1, ft2 + o2, q_out, m] - arr[f_gh_d, ft1 + o1, ft2 + o2, q_in, m]
        elseif d == 2
            acc += arr[ft1 + o1, f_int_d, ft2 + o2, q_out, m] - arr[ft1 + o1, f_gh_d, ft2 + o2, q_in, m]
        else
            acc += arr[ft1 + o1, ft2 + o2, f_int_d, q_out, m] - arr[ft1 + o1, ft2 + o2, f_gh_d, q_in, m]
        end
    end
    return acc
end

@kernel function _reflux_record_coarse_kernel!(
        df_arr, @Const(c_arr), d::Int, c_ext_d::Int, c_int_d::Int,
        q_in::Int, q_out::Int, starts::NTuple{D, Int}, h_c::Int, n_comp::Int,
    ) where {D}
    it1, it2 = @index(Global, NTuple)
    c_ext = _face_coarse_idx(d, c_ext_d, starts, h_c, it1, it2)
    c_int = _face_coarse_idx(d, c_int_d, starts, h_c, it1, it2)
    @inbounds for m in 1:n_comp
        df_arr[it1, it2, m] = c_arr[c_ext..., q_in, m] - c_arr[c_int..., q_out, m]
    end
end

@kernel function _reflux_record_fine_kernel!(
        df_arr, @Const(f_arr), d::Int, f_int_d::Int, f_gh_d::Int,
        q_out::Int, q_in::Int, h_f::Int, vol_wt::FT, n_comp::Int, ::Val{D},
    ) where {D, FT}
    it1, it2 = @index(Global, NTuple)
    @inbounds for m in 1:n_comp
        df_arr[it1, it2, m] += vol_wt * _fine_face_flux_sum(
            f_arr, Val(D), d, f_int_d, f_gh_d, h_f, it1, it2, q_out, q_in, m, FT,
        )
    end
end

@inline function _reflux_apply_cell!(
        c_f, c_g, df_f, df_g,
        rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, floor_hits, solid_mask,
        lat::VelocitySet{D, Q, FT}, lat_m::VelocitySet{D, Qm, FT},
        c_ext::NTuple{D, Int}, it1::Int, it2::Int,
        gamma::FT, inv_R::FT, rho_floor::FT, p_floor::FT, inv_mu0::FT, boris_inv_cA2::FT,
        F_vec::SVector{C, FT}, use_force::Bool,
        ::Val{C}, has_mhd::Bool, split_b0::Bool,
    ) where {D, Q, Qm, C, FT <: AbstractFloat}
    if solid_mask !== nothing && @inbounds(solid_mask[c_ext...])
        return nothing
    end
    @inbounds begin
        for m in 1:(C + 2)
            dm = df_f[it1, it2, m]
            for q in 1:Q
                c_f[c_ext..., q, m] += lat.w[q] * dm
            end
        end
        B_evol = if has_mhd && c_g !== nothing && df_g !== nothing
            for a in 1:C
                da = df_g[it1, it2, a]
                for k in 1:Qm
                    c_g[c_ext..., k, a] += lat_m.w[k] * da
                end
            end
            SVector{C, FT}(
                ntuple(Val(C)) do a
                    sb = zero(FT)
                    for k in 1:Qm
                        sb += c_g[c_ext..., k, a]
                    end
                    B_arr[c_ext..., a] = sb
                    sb
                end,
            )
        else
            zero(SVector{C, FT})
        end

        rho_raw = zero(FT)
        E_raw = zero(FT)
        for q in 1:Q
            rho_raw += c_f[c_ext..., q, 1]
            E_raw += c_f[c_ext..., q, C + 2]
        end
        hit_rho = rho_raw < rho_floor
        rho = hit_rho ? rho_floor : rho_raw
        m_raw = SVector{C, FT}(
            ntuple(Val(C)) do a
                sm = zero(FT)
                for q in 1:Q
                    sm += c_f[c_ext..., q, 1 + a]
                end
                sm
            end,
        )
        m_phys = use_force ? (m_raw - FT(0.5) * F_vec) : m_raw
        B0_vec = (has_mhd && split_b0) ? SVector{C, FT}(ntuple(a -> B0_arr[c_ext..., a], Val(C))) : zero(SVector{C, FT})
        B_tot = (has_mhd && split_b0) ? (B_evol + B0_vec) : B_evol

        u_tilde = m_phys / rho
        if has_mhd && boris_inv_cA2 > zero(FT)
            u_prev = SVector{C, FT}(ntuple(a -> u_arr[c_ext..., a], Val(C)))
            m_base = rho * u_prev
            m_new = m_base + boris_project(rho, m_phys - m_base, B_tot, inv_mu0, boris_inv_cA2)
            u_lab = m_new / rho
        else
            m_new = m_phys
            u_lab = u_tilde
        end

        u_dot_F = zero(FT)
        kin_e = zero(FT)
        mag_e_pert = zero(FT)
        mag_e_tot = zero(FT)
        u_lab_sq = zero(FT)
        for a in 1:C
            if use_force
                u_dot_F += u_tilde[a] * F_vec[a]
            end
            kin_e += u_tilde[a] * m_phys[a]
            u_lab_sq += u_lab[a] * u_lab[a]
            if has_mhd
                mag_e_pert += B_evol[a] * B_evol[a]
                mag_e_tot += B_tot[a] * B_tot[a]
            end
        end
        kin_e *= FT(0.5)
        mag_e_pert *= FT(0.5) * inv_mu0
        mag_e_tot *= FT(0.5) * inv_mu0

        E_phys = use_force ? (E_raw - FT(0.5) * u_dot_F) : E_raw
        p_raw = (gamma - one(FT)) * (E_phys - kin_e - mag_e_pert)
        hit_p = p_raw < p_floor
        p = hit_p ? p_floor : p_raw
        T = p * inv_R / rho
        if hit_rho || hit_p
            Atomix.@atomic floor_hits[1] += 1
        end
        E_lab = p / (gamma - one(FT)) + FT(0.5) * rho * u_lab_sq + mag_e_tot

        if has_mhd && boris_inv_cA2 > zero(FT)
            dE_b = FT(0.5) * rho * u_lab_sq - kin_e
            for q in 1:Q
                wq = lat.w[q]
                for a in 1:C
                    c_f[c_ext..., q, 1 + a] += wq * (m_new[a] - m_phys[a])
                end
                c_f[c_ext..., q, C + 2] += wq * dE_b
            end
        end

        rho_arr[c_ext...] = rho
        for a in 1:C
            u_arr[c_ext..., a] = u_lab[a]
        end
        p_arr[c_ext...] = p
        T_arr[c_ext...] = T
        E_arr[c_ext...] = E_lab
    end
    return nothing
end

@kernel function _reflux_apply_coarse_kernel!(
        c_f, c_g, @Const(df_f), @Const(df_g),
        rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, @Const(B0_arr), floor_hits, @Const(solid_mask),
        lat::VelocitySet{D, Q, FT}, lat_m::VelocitySet{D, Qm, FT},
        d::Int, c_ext_d::Int, starts::NTuple{D, Int}, h_c::Int,
        gamma::FT, inv_R::FT, rho_floor::FT, p_floor::FT, inv_mu0::FT, boris_inv_cA2::FT,
        F_vec::SVector{C, FT}, use_force::Bool,
        vc::Val{C}, has_mhd::Bool, split_b0::Bool,
    ) where {D, Q, Qm, C, FT}
    it1, it2 = @index(Global, NTuple)
    c_ext = _face_coarse_idx(d, c_ext_d, starts, h_c, it1, it2)
    _reflux_apply_cell!(
        c_f, c_g, df_f, df_g,
        rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, floor_hits, solid_mask,
        lat, lat_m, c_ext, it1, it2,
        gamma, inv_R, rho_floor, p_floor, inv_mu0, boris_inv_cA2,
        F_vec, use_force, vc, has_mhd, split_b0,
    )
end

function reflux_record_coarse!(coarse_sim, fine_level::NestedLevel{D, SimF, FT, Nothing}) where {D, SimF, FT}
    return nothing
end

function reflux_record_coarse!(
        coarse_sim, fine_level::NestedLevel{D, SimF, FT, <:RefluxRegister{D, FT}}
    ) where {D, SimF, FT}
    reg = fine_level.reflux
    p_ranges = fine_level.parent_ranges
    starts = ntuple(d -> first(p_ranges[d]), Val(D))
    spans = ntuple(d -> length(p_ranges[d]), Val(D))
    h_c = coarse_sim.grid.halo
    be = coarse_sim.backend
    use_ka = coarse_sim.use_ka_on_cpu
    c_f = active_src(coarse_sim.state.f, coarse_sim.parity)
    c_g = (reg.df_g !== nothing && coarse_sim.state.g !== nothing) ? active_src(coarse_sim.state.g, coarse_sim.parity) : nothing
    M_f = size(c_f, D + 2)
    C_g = size(coarse_sim.state.fields.u, D + 1)
    is_cpu_fast = !use_ka && be isa CPU && c_f isa Array

    for f_id in 1:(2 * D)
        @inbounds fine_level.cf_mask[f_id] || continue
        d = (f_id + 1) ÷ 2
        is_lo = isodd(f_id)
        c_ext_d = is_lo ? (h_c + first(p_ranges[d]) - 1) : (h_c + last(p_ranges[d]) + 1)
        c_int_d = is_lo ? (h_c + first(p_ranges[d])) : (h_c + last(p_ranges[d]))
        q_in = is_lo ? reg.q_pos[d] : reg.q_neg[d]
        q_out = is_lo ? reg.q_neg[d] : reg.q_pos[d]
        nt1, nt2 = _face_transverse_spans(spans, d)
        df_f_face = reg.df_f[f_id]
        if is_cpu_fast
            @inbounds for it2 in 1:nt2, it1 in 1:nt1
                c_ext = _face_coarse_idx(d, c_ext_d, starts, h_c, it1, it2)
                c_int = _face_coarse_idx(d, c_int_d, starts, h_c, it1, it2)
                for m in 1:M_f
                    df_f_face[it1, it2, m] = c_f[c_ext..., q_in, m] - c_f[c_int..., q_out, m]
                end
            end
        else
            _launch_ka(_reflux_record_coarse_kernel!, be, Val(2))(
                df_f_face, c_f, d, c_ext_d, c_int_d, q_in, q_out, starts, h_c, M_f;
                ndrange = (nt1, nt2),
            )
        end
        if c_g !== nothing && reg.df_g !== nothing
            qm_in = is_lo ? reg.qm_pos[d] : reg.qm_neg[d]
            qm_out = is_lo ? reg.qm_neg[d] : reg.qm_pos[d]
            df_g_face = reg.df_g[f_id]
            if is_cpu_fast
                @inbounds for it2 in 1:nt2, it1 in 1:nt1
                    c_ext = _face_coarse_idx(d, c_ext_d, starts, h_c, it1, it2)
                    c_int = _face_coarse_idx(d, c_int_d, starts, h_c, it1, it2)
                    for a in 1:C_g
                        df_g_face[it1, it2, a] = c_g[c_ext..., qm_in, a] - c_g[c_int..., qm_out, a]
                    end
                end
            else
                _launch_ka(_reflux_record_coarse_kernel!, be, Val(2))(
                    df_g_face, c_g, d, c_ext_d, c_int_d, qm_in, qm_out, starts, h_c, C_g;
                    ndrange = (nt1, nt2),
                )
            end
        end
    end
    is_cpu_fast || _sync_cpu_ka!(be)
    return nothing
end

function reflux_record_fine!(fine_level::NestedLevel{D, SimF, FT, Nothing}) where {D, SimF, FT}
    return nothing
end

function reflux_record_fine!(
        fine_level::NestedLevel{D, SimF, FT, <:RefluxRegister{D, FT}}
    ) where {D, SimF, FT}
    reg = fine_level.reflux
    fine_sim = fine_level.sim
    spans = ntuple(d -> length(fine_level.parent_ranges[d]), Val(D))
    h_f = fine_sim.grid.halo
    N_f = fine_sim.grid.N
    be = fine_sim.backend
    use_ka = fine_sim.use_ka_on_cpu
    f_f = active_src(fine_sim.state.f, fine_sim.parity)
    f_g = (reg.df_g !== nothing && fine_sim.state.g !== nothing) ? active_src(fine_sim.state.g, fine_sim.parity) : nothing
    M_f = size(f_f, D + 2)
    C_g = size(fine_sim.state.fields.u, D + 1)
    vol_wt = one(FT) / FT(1 << D)
    is_cpu_fast = !use_ka && be isa CPU && f_f isa Array

    for f_id in 1:(2 * D)
        @inbounds fine_level.cf_mask[f_id] || continue
        d = (f_id + 1) ÷ 2
        is_lo = isodd(f_id)
        f_int_d = is_lo ? (h_f + 1) : (h_f + N_f[d])
        f_gh_d = is_lo ? h_f : (h_f + N_f[d] + 1)
        q_in = is_lo ? reg.q_pos[d] : reg.q_neg[d]
        q_out = is_lo ? reg.q_neg[d] : reg.q_pos[d]
        nt1, nt2 = _face_transverse_spans(spans, d)
        df_f_face = reg.df_f[f_id]
        if is_cpu_fast
            @inbounds for it2 in 1:nt2, it1 in 1:nt1
                for m in 1:M_f
                    df_f_face[it1, it2, m] += vol_wt * _fine_face_flux_sum(
                        f_f, Val(D), d, f_int_d, f_gh_d, h_f, it1, it2, q_out, q_in, m, FT,
                    )
                end
            end
        else
            _launch_ka(_reflux_record_fine_kernel!, be, Val(2))(
                df_f_face, f_f, d, f_int_d, f_gh_d, q_out, q_in, h_f, vol_wt, M_f, Val(D);
                ndrange = (nt1, nt2),
            )
        end
        if f_g !== nothing && reg.df_g !== nothing
            qm_in = is_lo ? reg.qm_pos[d] : reg.qm_neg[d]
            qm_out = is_lo ? reg.qm_neg[d] : reg.qm_pos[d]
            df_g_face = reg.df_g[f_id]
            if is_cpu_fast
                @inbounds for it2 in 1:nt2, it1 in 1:nt1
                    for a in 1:C_g
                        df_g_face[it1, it2, a] += vol_wt * _fine_face_flux_sum(
                            f_g, Val(D), d, f_int_d, f_gh_d, h_f, it1, it2, qm_out, qm_in, a, FT,
                        )
                    end
                end
            else
                _launch_ka(_reflux_record_fine_kernel!, be, Val(2))(
                    df_g_face, f_g, d, f_int_d, f_gh_d, qm_out, qm_in, h_f, vol_wt, C_g, Val(D);
                    ndrange = (nt1, nt2),
                )
            end
        end
    end
    is_cpu_fast || _sync_cpu_ka!(be)
    return nothing
end

function reflux_apply_coarse!(coarse_sim, fine_level::NestedLevel{D, SimF, FT, Nothing}) where {D, SimF, FT}
    return nothing
end

function reflux_apply_coarse!(
        coarse_sim, fine_level::NestedLevel{D, SimF, FT, <:RefluxRegister{D, FT}}
    ) where {D, SimF, FT}
    reg = fine_level.reflux
    p_ranges = fine_level.parent_ranges
    starts = ntuple(d -> first(p_ranges[d]), Val(D))
    spans = ntuple(d -> length(p_ranges[d]), Val(D))
    h_c = coarse_sim.grid.halo
    be = coarse_sim.backend
    use_ka = coarse_sim.use_ka_on_cpu
    c_f = active_src(coarse_sim.state.f, coarse_sim.parity)
    c_g = (reg.df_g !== nothing && coarse_sim.state.g !== nothing) ? active_src(coarse_sim.state.g, coarse_sim.parity) : nothing
    cf = coarse_sim.state.fields
    cparams = coarse_sim.comp_params
    lat = coarse_sim.lattice
    lat_m = coarse_sim.magnetic_lattice
    solid_mask = coarse_sim.obstacles === nothing ? nothing : coarse_sim.obstacles.solid_mask
    vc = _macro_ncomp(cf)
    has_mhd = c_g !== nothing
    split_b0 = !isempty(cf.B0)
    use_force = has_forcing(coarse_sim.forcing)
    F_vec = eval_body_force(coarse_sim.forcing, vc, FT)
    floor_hits = coarse_sim.work.floor_hits
    gamma = cparams.gamma
    inv_R = one(FT) / cparams.R_gas
    rho_floor = cparams.rho_floor
    p_floor = cparams.p_floor
    inv_mu0 = coarse_sim.inv_mu0
    boris_inv_cA2 = cparams.boris_inv_cA2
    is_cpu_fast = !use_ka && be isa CPU && c_f isa Array

    for f_id in 1:(2 * D)
        @inbounds fine_level.cf_mask[f_id] || continue
        d = (f_id + 1) ÷ 2
        is_lo = isodd(f_id)
        c_ext_d = is_lo ? (h_c + first(p_ranges[d]) - 1) : (h_c + last(p_ranges[d]) + 1)
        nt1, nt2 = _face_transverse_spans(spans, d)
        df_f_face = reg.df_f[f_id]
        df_g_face = reg.df_g === nothing ? nothing : reg.df_g[f_id]
        if is_cpu_fast
            for it2 in 1:nt2, it1 in 1:nt1
                c_ext = _face_coarse_idx(d, c_ext_d, starts, h_c, it1, it2)
                _reflux_apply_cell!(
                    c_f, c_g, df_f_face, df_g_face,
                    cf.rho, cf.u, cf.p, cf.T, cf.E_tot, cf.B, cf.B0, floor_hits, solid_mask,
                    lat, lat_m, c_ext, it1, it2,
                    gamma, inv_R, rho_floor, p_floor, inv_mu0, boris_inv_cA2,
                    F_vec, use_force, vc, has_mhd, split_b0,
                )
            end
        else
            _launch_ka(_reflux_apply_coarse_kernel!, be, Val(2))(
                c_f, c_g, df_f_face, df_g_face,
                cf.rho, cf.u, cf.p, cf.T, cf.E_tot, cf.B, cf.B0, floor_hits, solid_mask,
                _gpu_lat(be, lat), _gpu_lat(be, lat_m), d, c_ext_d, starts, h_c,
                gamma, inv_R, rho_floor, p_floor, inv_mu0, boris_inv_cA2,
                F_vec, use_force, vc, has_mhd, split_b0;
                ndrange = (nt1, nt2),
            )
        end
    end
    is_cpu_fast || _sync_cpu_ka!(be)
    return nothing
end

"""
    num_levels(sim) -> Int

Return the total number of grid levels in `sim` (`1` for a uniform grid, `L >= 2` for a
nested multi-level simulation).
"""
function num_levels(sim)
    sim.fine === nothing && return 1
    sim.fine isa NestedInactiveLevel && return 1 + sim.fine.n_sub_levels
    sim.fine isa NestedPatchGroup && return 2
    return 1 + num_levels(sim.fine.sim)
end

"""
    num_patches(sim, level::Int = 1) -> Int

Return the number of sibling patches at 0-based refinement level `level` (`1` for level 0
or single-patch telescopic levels, `M >= 2` for a multi-patch sibling level).
"""
function num_patches(sim, level::Int = 1)
    level >= 0 || throw(ArgumentError("Refinement level must be >= 0, got $level"))
    level < num_levels(sim) || throw(ArgumentError("Requested level $level exceeds num_levels(sim) - 1"))
    level == 0 && return 1
    if sim.fine isa NestedPatchGroup
        level == 1 && return length(sim.fine.patches)
        throw(ArgumentError("Requested level $level exceeds num_levels(sim) - 1"))
    end
    if sim.fine isa NestedInactiveLevel
        return level == sim.fine.n_sub_levels ? sim.fine.n_finest_patches : 1
    end
    return num_patches(sim.fine.sim, level - 1)
end

"""
    level_sim(sim, level::Int; patch::Int = 1)

Return the `Simulation` at 0-based refinement level `level` (`0` is the root coarse level,
`num_levels(sim) - 1` is the finest level). For multi-patch sibling levels, select patch
`1 <= patch <= num_patches(sim, level)`.
"""
function level_sim(sim, level::Int; patch::Int = 1)
    level >= 0 || throw(ArgumentError("Refinement level must be >= 0, got $level"))
    level == 0 && return sim
    sim.fine === nothing && throw(ArgumentError("Requested level $level exceeds num_levels(sim) - 1"))
    sim.fine isa NestedInactiveLevel && throw(ArgumentError("Current MPI rank does not own refinement level $level"))
    if sim.fine isa NestedPatchGroup
        level == 1 || throw(ArgumentError("Requested level $level exceeds num_levels(sim) - 1"))
        1 <= patch <= length(sim.fine.patches) || throw(
            ArgumentError("Patch index $patch out of range 1:$(length(sim.fine.patches))"),
        )
        p = sim.fine.patches[patch]
        p isa NestedInactiveLevel && throw(ArgumentError("Current MPI rank does not own patch $patch at refinement level $level"))
        return p.sim
    end
    return level_sim(sim.fine.sim, level - 1; patch = patch)
end

"""
    finest_level(sim; patch::Int = 1)

Return the finest-level `Simulation` owned by this rank in `sim` (returns `sim` itself for a
uniform grid or an inactive outer MPI rank). For multi-patch finest levels, selects `patch`
(default `1`).
"""
function finest_level(sim; patch::Int = 1)
    if sim.fine === nothing || sim.fine isa NestedInactiveLevel
        return sim
    elseif sim.fine isa NestedPatchGroup
        1 <= patch <= length(sim.fine.patches) || throw(
            ArgumentError("Patch index $patch out of range 1:$(length(sim.fine.patches))"),
        )
        p = sim.fine.patches[patch]
        return p isa NestedInactiveLevel ? sim : p.sim
    else
        return finest_level(sim.fine.sim; patch = patch)
    end
end

"""
    is_level_active(sim, level::Int; patch::Int = 1) -> Bool

Return `true` if the current rank owns 0-based refinement level `level` (and sibling `patch`
when the level is a `NestedPatchGroup`). Throws `ArgumentError` if `level` or `patch` is
out of range.
"""
function is_level_active(sim, level::Int; patch::Int = 1)
    level >= 0 || throw(ArgumentError("Refinement level must be >= 0, got $level"))
    level < num_levels(sim) || throw(ArgumentError("Requested level $level exceeds num_levels(sim) - 1"))
    level == 0 && return true
    if sim.fine isa NestedInactiveLevel
        np = level == sim.fine.n_sub_levels ? sim.fine.n_finest_patches : 1
        1 <= patch <= np || throw(ArgumentError("Patch index $patch out of range 1:$np"))
        return false
    end
    if sim.fine isa NestedPatchGroup
        1 <= patch <= length(sim.fine.patches) || throw(
            ArgumentError("Patch index $patch out of range 1:$(length(sim.fine.patches))"),
        )
        return !(sim.fine.patches[patch] isa NestedInactiveLevel)
    end
    return is_level_active(sim.fine.sim, level - 1; patch = patch)
end
