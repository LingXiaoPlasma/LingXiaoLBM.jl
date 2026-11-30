function _sync_nested_parent_halos!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    sim.dist === nothing && return nothing
    is_comp = sim.comp_params !== nothing
    is_vec = is_comp && _is_vectorial(sim.comp_params)
    f_src = active_src(sim.state.f, sim.parity)
    phi1_src = (C - D >= 1 && !is_vec && sim.state.phi !== nothing) ? active_src(sim.state.phi[1], sim.parity) : nothing
    phi2_src = (C - D >= 2 && !is_vec && sim.state.phi !== nothing) ? active_src(sim.state.phi[2], sim.parity) : nothing
    h_src = (is_comp && !is_vec && sim.state.h !== nothing) ? active_src(sim.state.h, sim.parity) : nothing
    g_src = HasMHD ? active_src(sim.state.g, sim.parity) : nothing
    fields = sim.state.fields
    @optional_timeit sim.timer "mpi_halo" begin
        _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, phi1_src, phi2_src, h_src, g_src)
        _sync_macro_halos!(
            sim.dist, sim.backend, sim.use_ka_on_cpu,
            fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
            Val(is_comp), Val(HasMHD),
        )
    end
    return nothing
end

"""
    step!(sim::Simulation{D, C, FT, HasMHD, SplitB0})

Advance the simulation by one lattice time step `Δt_lat = 1` (`sim.dt` in physical time).
When `sim` has `2:1` nested refinement levels (`sim.fine !== nothing`), executes recursive
acoustic-scaling Berger–Oliger sub-cycling (2 fine sub-steps per coarse step with
space-time prolongation and conservative fine-to-coarse restriction).
"""
function step!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    if sim.fine === nothing
        return _step_single_level!(sim)
    elseif sim.fine isa NestedInactiveLevel
        _step_single_level!(sim)
        _sync_nested_parent_halos!(sim)
        if sim.comp_params === nothing && !HasMHD && sim.dist !== nothing
            exchange_halos!(
                sim.state.fields.u, sim.dist.exchange, sim.dist.partition, sim.dist.comm, sim.backend;
                use_ka = sim.use_ka_on_cpu, tag_base = 610,
            )
        end
        _sync_nested_parent_halos!(sim)
        return sim
    elseif sim.fine isa NestedPatchGroup
        patches = sim.fine.patches
        @optional_timeit sim.timer "nested_prolong" _foreach_patch(patches) do p
            p isa NestedLevel && prolongate_ghost_halo!(p, sim, zero(FT))
        end
        @optional_timeit sim.timer "nested_reflux" _foreach_patch(patches) do p
            if p isa NestedLevel
                reflux_record_coarse!(sim, p)
                reflux_record_fine!(p)
            end
        end
        _step_single_level!(sim)
        _foreach_patch(patches) do p
            p isa NestedLevel && step!(p.sim)
        end
        _sync_nested_parent_halos!(sim)
        @optional_timeit sim.timer "nested_prolong" _foreach_patch(patches) do p
            p isa NestedLevel && prolongate_ghost_halo!(p, sim, FT(0.5))
        end
        @optional_timeit sim.timer "nested_reflux" _foreach_patch(patches) do p
            p isa NestedLevel && reflux_record_fine!(p)
        end
        _foreach_patch(patches) do p
            p isa NestedLevel && step!(p.sim)
        end
        @optional_timeit sim.timer "nested_restrict" _foreach_patch(patches) do p
            if p isa NestedLevel
                restrict_to_coarse!(sim, p)
            elseif sim.comp_params === nothing && !HasMHD && sim.dist !== nothing
                exchange_halos!(
                    sim.state.fields.u, sim.dist.exchange, sim.dist.partition, sim.dist.comm, sim.backend;
                    use_ka = sim.use_ka_on_cpu, tag_base = 610,
                )
            end
        end
        @optional_timeit sim.timer "nested_reflux" _foreach_patch(patches) do p
            p isa NestedLevel && reflux_apply_coarse!(sim, p)
        end
        _sync_nested_parent_halos!(sim)
        return sim
    end
    if sim.fine.repartition !== nothing
        rep = sim.fine.repartition
        @optional_timeit sim.timer "nested_prolong" begin
            repartition_gather_coarse!(rep, sim)
            prolongate_ghost_halo!(sim.fine, rep.stage, zero(FT))
        end
        @optional_timeit sim.timer "nested_reflux" begin
            reflux_record_coarse!(rep.stage, sim.fine)
            reflux_record_fine!(sim.fine)
        end
        _step_single_level!(sim)
        step!(sim.fine.sim)
        _sync_nested_parent_halos!(sim)
        @optional_timeit sim.timer "nested_prolong" begin
            repartition_gather_coarse!(rep, sim)
            prolongate_ghost_halo!(sim.fine, rep.stage, FT(0.5))
        end
        @optional_timeit sim.timer "nested_reflux" reflux_record_fine!(sim.fine)
        step!(sim.fine.sim)
        @optional_timeit sim.timer "nested_restrict" begin
            restrict_to_coarse!(rep.stage, sim.fine)
            if sim.comp_params === nothing && !HasMHD
                repartition_sync_stage_u!(rep, sim)
                restrict_to_coarse!(rep.stage, sim.fine)
            end
        end
        @optional_timeit sim.timer "nested_reflux" reflux_apply_coarse!(rep.stage, sim.fine)
        @optional_timeit sim.timer "nested_restrict" repartition_scatter_coarse!(
            rep, sim; include_reflux = (sim.fine.reflux !== nothing),
        )
        _sync_nested_parent_halos!(sim)
        return sim
    end
    @optional_timeit sim.timer "nested_prolong" prolongate_ghost_halo!(sim.fine, sim, zero(FT))
    @optional_timeit sim.timer "nested_reflux" begin
        reflux_record_coarse!(sim, sim.fine)
        reflux_record_fine!(sim.fine)
    end
    _step_single_level!(sim)
    step!(sim.fine.sim)
    _sync_nested_parent_halos!(sim)
    @optional_timeit sim.timer "nested_prolong" prolongate_ghost_halo!(sim.fine, sim, FT(0.5))
    @optional_timeit sim.timer "nested_reflux" reflux_record_fine!(sim.fine)
    step!(sim.fine.sim)
    @optional_timeit sim.timer "nested_restrict" restrict_to_coarse!(sim, sim.fine)
    @optional_timeit sim.timer "nested_reflux" reflux_apply_coarse!(sim, sim.fine)
    _sync_nested_parent_halos!(sim)
    return sim
end

@inline function _update_transverse_source!(
        phi_buf,
        lat_t::VelocitySet{D, Qt, FT},
        I::CartesianIndex{D},
        a::Int,
        rho_old::FT,
        u_tilde_old::SVector{C, FT},
        rho_new::FT,
        u_tilde_new::SVector{C, FT},
        B_evol::SVector{C, FT},
        B0_vec::SVector{C, FT},
        inv_mu0::FT,
        vd::Val{D},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
    ) where {D, Qt, C, FT <: AbstractFloat, HasMHD, SplitB0}
    phi_buf === nothing && return nothing
    fl_old = compute_transverse_flux(
        rho_old, @inbounds(u_tilde_old[a]), u_tilde_old, @inbounds(B_evol[a]), B_evol,
        @inbounds(B0_vec[a]), B0_vec, inv_mu0, vd, vmhd, vsplit,
    )
    fl_new = compute_transverse_flux(
        rho_new, @inbounds(u_tilde_new[a]), u_tilde_new, @inbounds(B_evol[a]), B_evol,
        @inbounds(B0_vec[a]), B0_vec, inv_mu0, vd, vmhd, vsplit,
    )
    p_cur = _read_pop(phi_buf, I, Val(Qt), FT)
    mom_old = rho_old * @inbounds(u_tilde_old[a])
    mom_new = rho_new * @inbounds(u_tilde_new[a])
    p_upd = SVector{Qt, FT}(
        ntuple(Val(Qt)) do k
            @inbounds p_cur[k] + (
                equilibrium_transverse(lat_t, k, mom_new, fl_new) -
                equilibrium_transverse(lat_t, k, mom_old, fl_old)
            )
        end,
    )
    _write_pop!(phi_buf, I, p_upd)
    return nothing
end

@inline function _cell_source_half_step!(
        f_buf,
        phi1_buf,
        phi2_buf,
        h_buf,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        B0_arr,
        solid_mask,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        source::AbstractSourceModel,
        origin::NTuple{D, FT},
        dx::FT,
        halo::Int,
        dt_frac::FT,
        t_eval::FT,
        inv_mu0::FT,
        cparams,
        ::Val{C},
        ::Val{HasMHD},
        ::Val{SplitB0},
        ::Val{true},
        ::Val{true},
    ) where {D, Q, Qt, C, FT <: AbstractFloat, HasMHD, SplitB0}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    vc = Val(C)
    vd = Val(D)
    vmhd = Val(HasMHD)
    vsplit = Val(SplitB0)

    x = _cell_x(origin, dx, halo, I)
    rho_old = _read_scalar(rho_arr, I)
    u_old = _read_vec(u_arr, I, vc, FT)
    p_old = _read_scalar(p_arr, I)
    B_evol = HasMHD ? _read_vec(B_arr, I, vc, FT) : zero(SVector{C, FT})
    B0_vec = (HasMHD && SplitB0) ? _read_vec(B0_arr, I, vc, FT) : zero(SVector{C, FT})
    B_tot = (HasMHD && SplitB0) ? (B_evol + B0_vec) : B_evol

    S_rho, S_mom, S_E = eval_source(source, I, x, rho_old, u_old, p_old, B_tot, t_eval, vc, FT)
    rho_new = max(rho_old + dt_frac * S_rho, cparams.rho_floor)
    u_new = (rho_old * u_old + dt_frac * S_mom) / rho_new

    inv_mu0_eff = cparams.inv_mu0
    gamma = cparams.gamma
    u_sq_old = zero(FT)
    u_sq_new = zero(FT)
    b_sq_tot = zero(FT)
    @inbounds for a in 1:C
        u_sq_old += u_old[a] * u_old[a]
        u_sq_new += u_new[a] * u_new[a]
        if HasMHD
            b_sq_tot += B_tot[a] * B_tot[a]
        end
    end
    e_mag_tot = HasMHD ? FT(0.5) * inv_mu0_eff * b_sq_tot : zero(FT)
    E_old = p_old / (gamma - one(FT)) + FT(0.5) * rho_old * u_sq_old + e_mag_tot
    p_new = max((gamma - one(FT)) * ((E_old + dt_frac * S_E) - FT(0.5) * rho_new * u_sq_new - e_mag_tot), cparams.p_floor)
    E_new = p_new / (gamma - one(FT)) + FT(0.5) * rho_new * u_sq_new + e_mag_tot
    T_new = p_new / (rho_new * cparams.R_gas)

    U_old, F_old = vectorial_state_and_flux(
        rho_old, u_old, p_old, B_evol, B0_vec, gamma, inv_mu0_eff, cparams.boris_inv_cA2,
        cparams.U0, vd, vmhd, vsplit,
    )
    U_new, F_new = vectorial_state_and_flux(
        rho_new, u_new, p_new, B_evol, B0_vec, gamma, inv_mu0_eff, cparams.boris_inv_cA2,
        cparams.U0, vd, vmhd, vsplit,
    )
    f_cur = _read_mag(f_buf, I, Val(Q), Val(C + 2), FT)
    f_upd = SMatrix{Q, C + 2, FT, Q * (C + 2)}(
        ntuple(Val(Q * (C + 2))) do idx
            i = mod1(idx, Q)
            m = fld1(idx, Q)
            @inbounds f_cur[i, m] + (
                equilibrium_vectorial(lat, i, m, U_new, F_new) -
                equilibrium_vectorial(lat, i, m, U_old, F_old)
            )
        end,
    )
    _write_mag!(f_buf, I, f_upd)
    _write_scalar!(rho_arr, I, rho_new)
    _write_vec!(u_arr, I, u_new)
    _write_scalar!(p_arr, I, p_new)
    _write_scalar!(T_arr, I, T_new)
    _write_scalar!(E_arr, I, E_new)
    return nothing
end

@inline function _cell_source_half_step!(
        f_buf,
        phi1_buf,
        phi2_buf,
        h_buf,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        B0_arr,
        solid_mask,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        source::AbstractSourceModel,
        origin::NTuple{D, FT},
        dx::FT,
        halo::Int,
        dt_frac::FT,
        t_eval::FT,
        inv_mu0::FT,
        cparams,
        ::Val{C},
        ::Val{HasMHD},
        ::Val{SplitB0},
        ::Val{true},
        ::Val{false},
    ) where {D, Q, Qt, C, FT <: AbstractFloat, HasMHD, SplitB0}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    vc = Val(C)
    vd = Val(D)
    vmhd = Val(HasMHD)
    vsplit = Val(SplitB0)

    x = _cell_x(origin, dx, halo, I)
    rho_old = _read_scalar(rho_arr, I)
    u_old = _read_vec(u_arr, I, vc, FT)
    p_old = _read_scalar(p_arr, I)
    B_evol = HasMHD ? _read_vec(B_arr, I, vc, FT) : zero(SVector{C, FT})
    B0_vec = (HasMHD && SplitB0) ? _read_vec(B0_arr, I, vc, FT) : zero(SVector{C, FT})
    B_tot = (HasMHD && SplitB0) ? (B_evol + B0_vec) : B_evol

    S_rho, S_mom, S_E = eval_source(source, I, x, rho_old, u_old, p_old, B_tot, t_eval, vc, FT)
    rho_new = max(rho_old + dt_frac * S_rho, cparams.rho_floor)
    u_new = (rho_old * u_old + dt_frac * S_mom) / rho_new

    u_tilde_old = SVector{C, FT}(
        ntuple(a -> a <= D ? @inbounds(u_old[a] - cparams.U0[a]) : @inbounds(u_old[a]), vc),
    )
    u_tilde_new = SVector{C, FT}(
        ntuple(a -> a <= D ? @inbounds(u_new[a] - cparams.U0[a]) : @inbounds(u_new[a]), vc),
    )

    gamma = cparams.gamma
    u_sq_old = zero(FT)
    u_sq_new = zero(FT)
    u_sq_tilde_old = zero(FT)
    u_sq_tilde_new = zero(FT)
    b_sq_evol = zero(FT)
    b_sq_tot = zero(FT)
    @inbounds for a in 1:C
        u_sq_old += u_old[a] * u_old[a]
        u_sq_new += u_new[a] * u_new[a]
        u_sq_tilde_old += u_tilde_old[a] * u_tilde_old[a]
        u_sq_tilde_new += u_tilde_new[a] * u_tilde_new[a]
        if HasMHD
            b_sq_evol += B_evol[a] * B_evol[a]
            b_sq_tot += B_tot[a] * B_tot[a]
        end
    end
    e_mag_evol = HasMHD ? FT(0.5) * inv_mu0 * b_sq_evol : zero(FT)
    e_mag_tot = HasMHD ? FT(0.5) * inv_mu0 * b_sq_tot : zero(FT)
    E_old = p_old / (gamma - one(FT)) + FT(0.5) * rho_old * u_sq_old + e_mag_tot
    p_new = max((gamma - one(FT)) * ((E_old + dt_frac * S_E) - FT(0.5) * rho_new * u_sq_new - e_mag_tot), cparams.p_floor)
    E_lab_new = p_new / (gamma - one(FT)) + FT(0.5) * rho_new * u_sq_new + e_mag_tot
    T_new = p_new / (rho_new * cparams.R_gas)

    pi_old = compute_stress_deviator(
        rho_old, u_tilde_old, p_old, B_evol, B0_vec, inv_mu0, lat.cs2, vd, vmhd, vsplit,
    )
    pi_new = compute_stress_deviator(
        rho_new, u_tilde_new, p_new, B_evol, B0_vec, inv_mu0, lat.cs2, vd, vmhd, vsplit,
    )
    f_cur = _read_pop(f_buf, I, Val(Q), FT)
    f_upd = SVector{Q, FT}(
        ntuple(Val(Q)) do i
            feq_o = equilibrium_hydro(lat, i, rho_old, u_tilde_old, pi_old, Val(false)) +
                (D > 1 ? @inbounds(lat.w[i]) * hermite3_compressible_equilibrium_term(lat, i, rho_old, u_tilde_old, p_old) : zero(FT))
            feq_n = equilibrium_hydro(lat, i, rho_new, u_tilde_new, pi_new, Val(false)) +
                (D > 1 ? @inbounds(lat.w[i]) * hermite3_compressible_equilibrium_term(lat, i, rho_new, u_tilde_new, p_new) : zero(FT))
            @inbounds f_cur[i] + (feq_n - feq_o)
        end,
    )
    _write_pop!(f_buf, I, f_upd)

    if C - D >= 1
        _update_transverse_source!(
            phi1_buf, lat_t, I, D + 1, rho_old, u_tilde_old, rho_new, u_tilde_new,
            B_evol, B0_vec, inv_mu0, vd, vmhd, vsplit,
        )
    end
    if C - D >= 2
        _update_transverse_source!(
            phi2_buf, lat_t, I, D + 2, rho_old, u_tilde_old, rho_new, u_tilde_new,
            B_evol, B0_vec, inv_mu0, vd, vmhd, vsplit,
        )
    end

    if h_buf !== nothing
        E_tilde_old = p_old / (gamma - one(FT)) + FT(0.5) * rho_old * u_sq_tilde_old +
            (SplitB0 ? e_mag_evol : e_mag_tot)
        E_tilde_new = p_new / (gamma - one(FT)) + FT(0.5) * rho_new * u_sq_tilde_new +
            (SplitB0 ? e_mag_evol : e_mag_tot)
        q_old, R_old = compute_energy_flux_and_tensor(
            E_tilde_old, rho_old, u_tilde_old, p_old, SplitB0 ? B_evol : B_tot, B0_vec,
            inv_mu0, lat.cs2, vd, vmhd, vsplit,
        )
        q_new, R_new = compute_energy_flux_and_tensor(
            E_tilde_new, rho_new, u_tilde_new, p_new, SplitB0 ? B_evol : B_tot, B0_vec,
            inv_mu0, lat.cs2, vd, vmhd, vsplit,
        )
        h_cur = _read_pop(h_buf, I, Val(Q), FT)
        h_upd = SVector{Q, FT}(
            ntuple(Val(Q)) do i
                @inbounds h_cur[i] + (
                    equilibrium_energy(lat, i, E_tilde_new, q_new, R_new) -
                    equilibrium_energy(lat, i, E_tilde_old, q_old, R_old)
                )
            end,
        )
        _write_pop!(h_buf, I, h_upd)
    end

    _write_scalar!(rho_arr, I, rho_new)
    _write_vec!(u_arr, I, u_new)
    _write_scalar!(p_arr, I, p_new)
    _write_scalar!(T_arr, I, T_new)
    _write_scalar!(E_arr, I, E_lab_new)
    return nothing
end

@inline function _cell_source_half_step!(
        f_buf,
        phi1_buf,
        phi2_buf,
        h_buf,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        B0_arr,
        solid_mask,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        source::AbstractSourceModel,
        origin::NTuple{D, FT},
        dx::FT,
        halo::Int,
        dt_frac::FT,
        t_eval::FT,
        inv_mu0::FT,
        cparams,
        ::Val{C},
        ::Val{HasMHD},
        ::Val{SplitB0},
        ::Val{false},
        ::Val{false},
    ) where {D, Q, Qt, C, FT <: AbstractFloat, HasMHD, SplitB0}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    vc = Val(C)
    vd = Val(D)
    vmhd = Val(HasMHD)
    vsplit = Val(SplitB0)

    x = _cell_x(origin, dx, halo, I)
    rho_old = _read_scalar(rho_arr, I)
    u_old = _read_vec(u_arr, I, vc, FT)
    p_old = rho_old * lat.cs2
    B_evol = HasMHD ? _read_vec(B_arr, I, vc, FT) : zero(SVector{C, FT})
    B0_vec = (HasMHD && SplitB0) ? _read_vec(B0_arr, I, vc, FT) : zero(SVector{C, FT})
    B_tot = (HasMHD && SplitB0) ? (B_evol + B0_vec) : B_evol

    S_rho, S_mom, _ = eval_source(source, I, x, rho_old, u_old, p_old, B_tot, t_eval, vc, FT)
    rho_new = max(rho_old + dt_frac * S_rho, eps(FT))
    u_new = (rho_old * u_old + dt_frac * S_mom) / rho_new
    p_new = rho_new * lat.cs2

    pi_old = compute_stress_deviator(
        rho_old, u_old, p_old, B_evol, B0_vec, inv_mu0, lat.cs2, vd, vmhd, vsplit,
    )
    pi_new = compute_stress_deviator(
        rho_new, u_new, p_new, B_evol, B0_vec, inv_mu0, lat.cs2, vd, vmhd, vsplit,
    )
    f_cur = _read_pop(f_buf, I, Val(Q), FT)
    f_upd = SVector{Q, FT}(
        ntuple(Val(Q)) do i
            feq_o = equilibrium_hydro(lat, i, rho_old, u_old, pi_old, Val(false))
            feq_n = equilibrium_hydro(lat, i, rho_new, u_new, pi_new, Val(false))
            @inbounds f_cur[i] + (feq_n - feq_o)
        end,
    )
    _write_pop!(f_buf, I, f_upd)

    if C - D >= 1
        _update_transverse_source!(
            phi1_buf, lat_t, I, D + 1, rho_old, u_old, rho_new, u_new,
            B_evol, B0_vec, inv_mu0, vd, vmhd, vsplit,
        )
    end
    if C - D >= 2
        _update_transverse_source!(
            phi2_buf, lat_t, I, D + 2, rho_old, u_old, rho_new, u_new,
            B_evol, B0_vec, inv_mu0, vd, vmhd, vsplit,
        )
    end

    _write_scalar!(rho_arr, I, rho_new)
    _write_vec!(u_arr, I, u_new)
    _write_scalar!(p_arr, I, p_new)
    return nothing
end

@kernel function _source_half_step_kernel!(
        f_buf,
        phi1_buf,
        phi2_buf,
        h_buf,
        rho_arr,
        u_arr,
        p_arr,
        T_arr,
        E_arr,
        B_arr,
        B0_arr,
        solid_mask,
        ir_cart,
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        source,
        origin::NTuple{D, FT},
        dx::FT,
        halo::Int,
        dt_frac::FT,
        t_eval::FT,
        inv_mu0::FT,
        cparams,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
        vcomp::Val{IsComp},
        vvec::Val{IsVec},
    ) where {D, Q, Qt, C, FT <: AbstractFloat, HasMHD, SplitB0, IsComp, IsVec}
    idx = @index(Global, Linear)
    if idx <= length(ir_cart)
        I = @inbounds ir_cart[idx]
        _cell_source_half_step!(
            f_buf, phi1_buf, phi2_buf, h_buf,
            rho_arr, u_arr, p_arr, T_arr, E_arr, B_arr, B0_arr, solid_mask,
            I, lat, lat_t, source, origin, dx, halo, dt_frac, t_eval, inv_mu0, cparams,
            vc, vmhd, vsplit, vcomp, vvec,
        )
    end
end

@inline function _apply_source_half_step!(
        sim::Simulation{D, C, FT, HasMHD, SplitB0},
        dt_frac::FT;
        use_dst::Bool,
        t_eval::FT,
    ) where {D, C, FT, HasMHD, SplitB0}
    has_source(sim.source) || return nothing

    f_buf = use_dst ? active_dst(sim.state.f, sim.parity) : active_src(sim.state.f, sim.parity)
    phi_state = sim.state.phi
    phi1_buf = if phi_state === nothing
        nothing
    else
        use_dst ? active_dst(phi_state[1], sim.parity) : active_src(phi_state[1], sim.parity)
    end
    phi2_buf = if phi_state === nothing || length(phi_state) < 2
        nothing
    else
        use_dst ? active_dst(phi_state[2], sim.parity) : active_src(phi_state[2], sim.parity)
    end
    h_buf = sim.state.h === nothing ? nothing :
        (use_dst ? active_dst(sim.state.h, sim.parity) : active_src(sim.state.h, sim.parity))

    fields = sim.state.fields
    obs = sim.obstacles
    solid_mask = obs === nothing ? nothing : obs.solid_mask
    grid = sim.grid
    lat = sim.lattice
    lat_t = sim.transverse_lattice
    cparams = sim.comp_params
    is_comp = cparams !== nothing
    is_vec = is_comp && _is_vectorial(cparams)
    inv_mu0 = is_comp ? cparams.inv_mu0 : sim.inv_mu0
    ir = interior_ranges(grid)
    ir_cart = CartesianIndices(ir)

    use_cpu_fast = !sim.use_ka_on_cpu && sim.backend isa CPU && f_buf isa Array
    if use_cpu_fast
        @inbounds for I in ir_cart
            _cell_source_half_step!(
                f_buf, phi1_buf, phi2_buf, h_buf,
                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.B0, solid_mask,
                I, lat, lat_t, sim.source, grid.origin, grid.dx, grid.halo, dt_frac, t_eval, inv_mu0, cparams,
                Val(C), Val(HasMHD), Val(SplitB0), Val(is_comp), Val(is_vec),
            )
        end
    else
        kern = _source_half_step_kernel!(sim.backend)
        kern(
            f_buf, phi1_buf, phi2_buf, h_buf,
            fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.B0, solid_mask,
            ir_cart, lat, lat_t, sim.source, grid.origin, grid.dx, grid.halo, dt_frac, t_eval, inv_mu0, cparams,
            Val(C), Val(HasMHD), Val(SplitB0), Val(is_comp), Val(is_vec);
            ndrange = length(ir_cart),
        )
    end
    return nothing
end

function _step_single_level!(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    if has_source(sim.source)
        @optional_timeit sim.timer "source_half" _apply_source_half_step!(
            sim, FT(0.5); use_dst = false, t_eval = sim.t,
        )
    end
    if sim.comp_params !== nothing
        if _is_vectorial(sim.comp_params)
            _step_vectorial!(sim)
        else
            _step_compressible!(sim)
        end
        if has_source(sim.source)
            @optional_timeit sim.timer "source_half" _apply_source_half_step!(
                sim, FT(0.5); use_dst = true, t_eval = sim.t + sim.dt,
            )
        end
        if !(sim.backend isa CPU)
            synchronize(sim.backend)
        end
        sim.parity = !sim.parity
        sim.step += 1
        sim.t += sim.dt
        return sim
    end

    grid = sim.grid
    lat = sim.lattice
    obs = sim.obstacles
    solid_mask = obs === nothing ? nothing : obs.solid_mask
    f_src = active_src(sim.state.f, sim.parity)
    f_dst = active_dst(sim.state.f, sim.parity)
    fields = sim.state.fields
    use_cpu_fast = !sim.use_ka_on_cpu && sim.backend isa CPU && f_src isa Array
    vc = Val(C)

    @optional_timeit sim.timer "bcs" begin
        if sim.dist !== nothing
            @optional_timeit sim.timer "mpi_halo" begin
                _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, nothing, nothing, nothing, nothing)
            end
        end
        apply_population_bcs!(
            f_src, fields.rho, fields.u, grid, lat, sim.bcs, vc, sim.backend;
            use_ka = sim.use_ka_on_cpu,
        )
        if obs !== nothing
            apply_obstacle_pop_bcs!(
                f_src, fields.rho, lat, obs, sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        end
    end

    if !HasMHD && C == D
        if sim.collision isa HRRCollision
            @optional_timeit sim.timer "hrr_pull_moments" begin
                if use_cpu_fast
                    hrr_pull_moments_hydro_cpu!(
                        f_dst, f_src, fields.rho, fields.u, fields.p, grid, lat, sim.forcing, vc,
                        solid_mask; t = sim.t,
                    )
                else
                    hrr_pull_moments_hydro_ka!(
                        sim.backend, f_dst, f_src, fields.rho, fields.u, fields.p, grid, lat, sim.forcing, vc,
                        solid_mask; t = sim.t,
                    )
                end
            end
            @optional_timeit sim.timer "hrr_grad_u" begin
                if sim.dist !== nothing
                    @optional_timeit sim.timer "mpi_halo" begin
                        if obs !== nothing
                            _sync_macro_halos!(
                                sim.dist, sim.backend, sim.use_ka_on_cpu,
                                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                                Val(false), Val(false),
                            )
                        else
                            _sync_vel_only_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, fields.u)
                        end
                    end
                end
                apply_velocity_bcs!(
                    fields.u, grid, sim.bcs, vc, sim.backend; use_ka = sim.use_ka_on_cpu
                )
                if obs !== nothing
                    apply_obstacle_macro_bcs!(
                        fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                        obs, vc, Val(false), Val(false), sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
                if use_cpu_fast
                    compute_grad_u_cpu!(sim.work.grad_u, fields.u, grid, vc, solid_mask)
                else
                    compute_grad_u_ka!(sim.backend, sim.work.grad_u, fields.u, grid, vc, solid_mask)
                end
            end
            @optional_timeit sim.timer "hrr_collide" begin
                if use_cpu_fast
                    hrr_collide_hydro_cpu!(
                        f_dst, fields.rho, fields.u, fields.p, sim.work.grad_u,
                        grid, lat, sim.collision, sim.forcing, sim.forcing_scheme, sim.les, vc,
                        solid_mask; t = sim.t,
                    )
                else
                    hrr_collide_hydro_ka!(
                        sim.backend, f_dst, fields.rho, fields.u, fields.p, sim.work.grad_u,
                        grid, lat, sim.collision, sim.forcing, sim.forcing_scheme, sim.les, vc,
                        solid_mask; t = sim.t,
                    )
                end
            end
        else
            @optional_timeit sim.timer "pull_collide" begin
                if use_cpu_fast
                    step_hydro_cpu!(
                        f_dst, f_src, fields.rho, fields.u, fields.p,
                        grid, lat, sim.collision, sim.forcing, sim.forcing_scheme, sim.les, vc,
                        solid_mask; t = sim.t,
                    )
                else
                    step_hydro_ka!(
                        sim.backend, f_dst, f_src, fields.rho, fields.u, fields.p,
                        grid, lat, sim.collision, sim.forcing, sim.forcing_scheme, sim.les, vc,
                        solid_mask; t = sim.t,
                    )
                end
            end
        end
    else
        lat_t = sim.transverse_lattice
        lat_m = sim.magnetic_lattice
        vmhd = Val(HasMHD)
        vsplit = Val(SplitB0)
        inv_mu0 = sim.inv_mu0
        tau_g = sim.tau_g

        phi1_dst, phi1_src, phi2_dst, phi2_src = if C - D == 0
            (nothing, nothing, nothing, nothing)
        elseif C - D == 1
            (active_dst(sim.state.phi[1], sim.parity), active_src(sim.state.phi[1], sim.parity), nothing, nothing)
        else
            (
                active_dst(sim.state.phi[1], sim.parity),
                active_src(sim.state.phi[1], sim.parity),
                active_dst(sim.state.phi[2], sim.parity),
                active_src(sim.state.phi[2], sim.parity),
            )
        end
        g_dst = HasMHD ? active_dst(sim.state.g, sim.parity) : nothing
        g_src = HasMHD ? active_src(sim.state.g, sim.parity) : nothing

        @optional_timeit sim.timer "mhd_bcs" begin
            if sim.dist !== nothing
                @optional_timeit sim.timer "mpi_halo" begin
                    _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, nothing, phi1_src, phi2_src, nothing, g_src)
                end
            end
            if C - D >= 1 && phi1_src !== nothing
                apply_transverse_bcs!(
                    phi1_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t,
                    sim.bcs, D + 1, vc, vmhd, vsplit, sim.backend; use_ka = sim.use_ka_on_cpu,
                )
            end
            if C - D >= 2 && phi2_src !== nothing
                apply_transverse_bcs!(
                    phi2_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t,
                    sim.bcs, D + 2, vc, vmhd, vsplit, sim.backend; use_ka = sim.use_ka_on_cpu,
                )
            end
            if HasMHD && g_src !== nothing
                apply_magnetic_bcs!(
                    g_src, grid, lat_m, sim.bcs, vc, sim.backend;
                    use_ka = sim.use_ka_on_cpu, ch2 = sim.glm_ch2,
                    B0_arr = SplitB0 ? fields.B0 : nothing,
                )
            end
            if obs !== nothing
                if C - D >= 1 && phi1_src !== nothing
                    apply_obstacle_transverse_bcs!(
                        phi1_src, fields.rho, lat_t, obs, D + 1, sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
                if C - D >= 2 && phi2_src !== nothing
                    apply_obstacle_transverse_bcs!(
                        phi2_src, fields.rho, lat_t, obs, D + 2, sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
                if HasMHD && g_src !== nothing
                    apply_obstacle_magnetic_bcs!(
                        g_src, lat_m, obs, vc, sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
            end
        end

        has_hall = HasMHD && sim.hall_di > zero(FT)
        has_glm = HasMHD && !isempty(fields.psi)
        d_psi_half = has_glm ? sqrt(sim.glm_damping) : one(FT)
        if sim.collision isa HRRCollision || has_hall
            @optional_timeit sim.timer "hrr_pull_moments_mhd" begin
                if use_cpu_fast
                    if has_glm
                        hrr_pull_moments_mhd_cpu!(
                            f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B,
                            grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask,
                            fields.psi, d_psi_half, Val(true); t = sim.t,
                        )
                    else
                        hrr_pull_moments_mhd_cpu!(
                            f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B,
                            grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask;
                            t = sim.t,
                        )
                    end
                else
                    if has_glm
                        hrr_pull_moments_mhd_ka!(
                            sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B,
                            grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask,
                            fields.psi, d_psi_half, Val(true); t = sim.t,
                        )
                    else
                        hrr_pull_moments_mhd_ka!(
                            sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B,
                            grid, lat, lat_t, lat_m, sim.forcing, vc, vmhd, solid_mask;
                            t = sim.t,
                        )
                    end
                end
            end
            @optional_timeit sim.timer "hrr_grad_u" begin
                if sim.dist !== nothing
                    @optional_timeit sim.timer "mpi_halo" begin
                        if obs !== nothing || has_hall
                            _sync_macro_halos!(
                                sim.dist, sim.backend, sim.use_ka_on_cpu,
                                fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                                Val(false), vmhd,
                            )
                        else
                            _sync_vel_only_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, fields.u)
                        end
                    end
                end
                if sim.collision isa HRRCollision
                    apply_velocity_bcs!(
                        fields.u, grid, sim.bcs, vc, sim.backend; use_ka = sim.use_ka_on_cpu
                    )
                end
                if has_hall
                    apply_magnetic_field_bcs!(
                        fields.B, grid, sim.bcs, vc, sim.backend; use_ka = sim.use_ka_on_cpu
                    )
                end
                if obs !== nothing
                    apply_obstacle_macro_bcs!(
                        fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
                        obs, vc, vmhd, Val(false), sim.backend; use_ka = sim.use_ka_on_cpu,
                    )
                end
                if sim.collision isa HRRCollision
                    if use_cpu_fast
                        compute_grad_u_cpu!(sim.work.grad_u, fields.u, grid, vc, solid_mask)
                    else
                        compute_grad_u_ka!(sim.backend, sim.work.grad_u, fields.u, grid, vc, solid_mask)
                    end
                end
            end
            @optional_timeit sim.timer "hrr_collide_mhd" begin
                if use_cpu_fast
                    if has_glm
                        hrr_collide_mhd_cpu!(
                            f_dst, phi1_dst, phi2_dst, g_dst,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask, sim.hall_di,
                            fields.psi, sim.tau_psi, sim.glm_ch2, d_psi_half, Val(true); t = sim.t,
                        )
                    else
                        hrr_collide_mhd_cpu!(
                            f_dst, phi1_dst, phi2_dst, g_dst,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask, sim.hall_di;
                            t = sim.t,
                        )
                    end
                else
                    if has_glm
                        hrr_collide_mhd_ka!(
                            sim.backend, f_dst, phi1_dst, phi2_dst, g_dst,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask, sim.hall_di,
                            fields.psi, sim.tau_psi, sim.glm_ch2, d_psi_half, Val(true); t = sim.t,
                        )
                    else
                        hrr_collide_mhd_ka!(
                            sim.backend, f_dst, phi1_dst, phi2_dst, g_dst,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0, sim.work.grad_u,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask, sim.hall_di;
                            t = sim.t,
                        )
                    end
                end
            end
        else
            @optional_timeit sim.timer "pull_collide_mhd" begin
                if use_cpu_fast
                    if has_glm
                        step_mhd_cpu!(
                            f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask,
                            fields.psi, sim.tau_psi, sim.glm_ch2, d_psi_half, Val(true); t = sim.t,
                        )
                    else
                        step_mhd_cpu!(
                            f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask;
                            t = sim.t,
                        )
                    end
                else
                    if has_glm
                        step_mhd_ka!(
                            sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask,
                            fields.psi, sim.tau_psi, sim.glm_ch2, d_psi_half, Val(true); t = sim.t,
                        )
                    else
                        step_mhd_ka!(
                            sim.backend, f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src,
                            fields.rho, fields.u, fields.p, fields.B, fields.B0,
                            grid, lat, lat_t, lat_m, sim.collision, tau_g, inv_mu0,
                            sim.forcing, sim.forcing_scheme, sim.les, vc, vmhd, vsplit, solid_mask;
                            t = sim.t,
                        )
                    end
                end
            end
        end
    end

    if has_source(sim.source)
        @optional_timeit sim.timer "source_half" _apply_source_half_step!(
            sim, FT(0.5); use_dst = true, t_eval = sim.t + sim.dt,
        )
    end

    if !(sim.backend isa CPU)
        synchronize(sim.backend)
    end

    sim.parity = !sim.parity
    sim.step += 1
    sim.t += sim.dt
    return sim
end

"""
    total_magnetic_field(sim::Simulation) -> Array{FT}

Return total magnetic field `B_tot = B₀ + B₁` (or `B` when no splitting is active) as a host `Array`.
"""
function total_magnetic_field(sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    HasMHD || throw(ArgumentError("Simulation does not have MHD enabled"))
    return SplitB0 ? (Array(sim.state.fields.B) .+ Array(sim.state.fields.B0)) : copy(Array(sim.state.fields.B))
end

"""
    run_simulation!(sim::Simulation; nsteps=nothing, t_end=nothing, callbacks=())

Run the simulation for `nsteps` lattice steps or until `sim.t >= t_end`.
"""
function run_simulation!(
        sim::Simulation; nsteps::Union{Nothing, Integer} = nothing, t_end::Union{Nothing, Real} = nothing, callbacks = ()
    )
    nsteps !== nothing || t_end !== nothing || throw(ArgumentError("Specify nsteps or t_end"))
    n_target = nsteps === nothing ? typemax(Int) : Int(nsteps)
    t_target = t_end === nothing ? typemax(sim.t) : typeof(sim.t)(t_end)

    count = 0
    while count < n_target && sim.t < t_target
        step!(sim)
        count += 1
        for cb in callbacks
            cb(sim)
        end
    end
    return sim
end

function Base.show(io::IO, sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    n_obs = sim.obstacles === nothing ? 0 : length(sim.obstacles.obstacles)
    comp_flag = sim.comp_params !== nothing
    n_lvl = num_levels(sim)
    has_iono = finest_level(sim).ionosphere !== nothing
    lvl_str = n_lvl > 1 ? ", levels=$n_lvl" : ""
    iono_str = has_iono ? ", iono=true" : ""
    print(
        io,
        "Simulation($(D)D$(C)C, $FT, N=$(sim.grid.N), comp=$comp_flag, mhd=$HasMHD, splitB0=$SplitB0, obs=$n_obs$(lvl_str)$(iono_str), step=$(sim.step), t=$(sim.t))",
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", sim::Simulation{D, C, FT, HasMHD, SplitB0}) where {D, C, FT, HasMHD, SplitB0}
    n_obs = sim.obstacles === nothing ? 0 : length(sim.obstacles.obstacles)
    comp_flag = sim.comp_params !== nothing
    n_lvl = num_levels(sim)
    has_iono = finest_level(sim).ionosphere !== nothing
    lvl_str = n_lvl > 1 ? ", levels=$n_lvl" : ""
    iono_str = has_iono ? ", ionosphere=true" : ""
    print(
        io,
        "Simulation{$(D)D$(C)C, $FT}(N=$(sim.grid.N), compressible=$comp_flag, mhd=$HasMHD, split_b0=$SplitB0, obstacles=$n_obs$(lvl_str)$(iono_str), step=$(sim.step), t=$(sim.t))",
    )
    return nothing
end

"""
    reset_timer!(sim::Simulation)
    reset_timer!(to::TimerOutput)

Reset timing counters on `sim.timer` (recursively across active nested levels; no-op if
`sim.timer === nothing`) or on `TimerOutput`.
"""
function TimerOutputs.reset_timer!(sim::Simulation)
    sim.timer === nothing || TimerOutputs.reset_timer!(sim.timer)
    if sim.fine isa NestedLevel
        TimerOutputs.reset_timer!(sim.fine.sim)
    elseif sim.fine isa NestedPatchGroup
        _foreach_patch(sim.fine.patches) do p
            p isa NestedLevel && TimerOutputs.reset_timer!(p.sim)
        end
    end
    return nothing
end

"""
    print_timer([io::IO = stdout, ] sim::Simulation; kwargs...)
    print_timer([io::IO = stdout, ] to::TimerOutput; kwargs...)

Print formatted `TimerOutputs` breakdown for `sim.timer` (or notify when profiling is disabled).
"""
function TimerOutputs.print_timer(io::IO, sim::Simulation; kwargs...)
    if sim.timer === nothing
        println(io, "Simulation timer profiling is disabled (construct Simulation(..., enable_timer=true)).")
        return nothing
    end
    TimerOutputs.print_timer(io, sim.timer; kwargs...)
    return nothing
end
TimerOutputs.print_timer(sim::Simulation; kwargs...) = TimerOutputs.print_timer(stdout, sim; kwargs...)

function Ionosphere.cross_polar_cap_potential(sim::Simulation)
    leaf = finest_level(sim)
    if sim.dist === nothing
        leaf.ionosphere !== nothing || throw(ArgumentError("Simulation has no IonosphereConfig attached."))
        return cross_polar_cap_potential(leaf.ionosphere)
    end
    comm = sim.dist.comm
    has_any = global_reduce(leaf.ionosphere !== nothing ? 1 : 0, +, comm) > 0
    has_any || throw(ArgumentError("Simulation has no IonosphereConfig attached."))
    loc = leaf.ionosphere !== nothing ? cross_polar_cap_potential(leaf.ionosphere) : (north = 0.0, south = 0.0)
    return (
        north = global_reduce(Float64(loc.north), max, comm),
        south = global_reduce(Float64(loc.south), max, comm),
    )
end
