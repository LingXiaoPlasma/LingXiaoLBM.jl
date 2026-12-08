@inline function _coerce_vec(val, x::SVector{D, FT}, ::Val{C}, ::Type{FT}) where {D, C, FT}
    if val isa Function
        raw = val(x)
        return raw isa Number ? SVector{C, FT}(ntuple(a -> a == 1 ? FT(raw) : zero(FT), Val(C))) :
            SVector{C, FT}(FT.(raw))
    elseif val isa Real
        return SVector{C, FT}(ntuple(a -> a == 1 ? FT(val) : zero(FT), Val(C)))
    else
        return SVector{C, FT}(FT.(val))
    end
end

"""
    init_fields!(sim::Simulation{D, C, FT, HasMHD, SplitB0};
                 rho=1.0, u=0.0, p=nothing, T=nothing, B=0.0, psi=0.0)

Initialize macroscopic fields, background `B0`, and post-collision equilibrium populations
`(f*, ϕ*, [h*,] g*)` consistently across all grid points (and synchronize boundary ghost halos).
"""
function init_fields!(
        sim::Simulation{D, C, FT, HasMHD, SplitB0};
        rho::Union{Real, Function} = one(FT),
        u::Union{Real, NTuple{C, Real}, SVector{C, <:Real}, AbstractVector{<:Real}, Function} = ntuple(_ -> zero(FT), C),
        p::Union{Nothing, Real, Function} = nothing,
        T::Union{Nothing, Real, Function} = nothing,
        B::Union{Real, NTuple{C, Real}, SVector{C, <:Real}, AbstractVector{<:Real}, Function} = ntuple(_ -> zero(FT), C),
        psi::Union{Real, Function} = zero(FT),
    ) where {D, C, FT, HasMHD, SplitB0}
    grid = sim.grid
    lat = sim.lattice
    lat_t = sim.transverse_lattice
    lat_m = sim.magnetic_lattice
    cparams = sim.comp_params
    is_comp = cparams !== nothing
    is_vec = is_comp && _is_vectorial(cparams)
    f_src = active_src(sim.state.f, sim.parity)
    f_dst = active_dst(sim.state.f, sim.parity)
    fields = sim.state.fields
    Q = length(lat.w)
    Qt = length(lat_t.w)
    Qm = length(lat_m.w)

    if HasMHD && SplitB0
        if sim.dist === nothing
            populate_B0!(fields.B0, grid, sim.field_splitting, Val(C))
        else
            populate_B0!(
                fields.B0,
                grid,
                sim.field_splitting,
                Val(C);
                global_origin = sim.dist.partition.global_origin,
                index_offset = sim.dist.partition.index_offset,
            )
        end
    end
    fill!(sim.work.floor_hits, 0)

    is_host = sim.backend isa CPU && f_src isa Array
    f_host = is_host ? f_src : zeros(FT, size(f_src)...)
    rho_host = is_host ? fields.rho : zeros(FT, size(fields.rho)...)
    u_host = is_host ? fields.u : zeros(FT, size(fields.u)...)
    p_host = is_host ? fields.p : zeros(FT, size(fields.p)...)
    T_host = is_comp ? (is_host ? fields.T : zeros(FT, size(fields.T)...)) : zeros(FT, ntuple(_ -> 0, D)...)
    E_host = is_comp ? (is_host ? fields.E_tot : zeros(FT, size(fields.E_tot)...)) : zeros(FT, ntuple(_ -> 0, D)...)
    B_host = HasMHD ? (is_host ? fields.B : zeros(FT, size(fields.B)...)) : zeros(FT, ntuple(_ -> 0, D)..., C)
    has_glm = HasMHD && !isempty(fields.psi)
    psi_host = has_glm ? (is_host ? fields.psi : zeros(FT, size(fields.psi)...)) : zeros(FT, ntuple(_ -> 0, D)...)

    phi1_src = (C - D >= 1 && sim.state.phi !== nothing) ? active_src(sim.state.phi[1], sim.parity) : nothing
    phi1_dst = (C - D >= 1 && sim.state.phi !== nothing) ? active_dst(sim.state.phi[1], sim.parity) : nothing
    phi2_src = (C - D >= 2 && sim.state.phi !== nothing) ? active_src(sim.state.phi[2], sim.parity) : nothing
    phi2_dst = (C - D >= 2 && sim.state.phi !== nothing) ? active_dst(sim.state.phi[2], sim.parity) : nothing
    phi1_host = phi1_src === nothing ? nothing : (is_host ? phi1_src : zeros(FT, size(phi1_src)...))
    phi2_host = phi2_src === nothing ? nothing : (is_host ? phi2_src : zeros(FT, size(phi2_src)...))

    h_src = (is_comp && sim.state.h !== nothing) ? active_src(sim.state.h, sim.parity) : nothing
    h_dst = (is_comp && sim.state.h !== nothing) ? active_dst(sim.state.h, sim.parity) : nothing
    h_host = h_src === nothing ? nothing : (is_host ? h_src : zeros(FT, size(h_src)...))

    g_src = HasMHD ? active_src(sim.state.g, sim.parity) : nothing
    g_dst = HasMHD ? active_dst(sim.state.g, sim.parity) : nothing
    g_host = g_src === nothing ? nothing : (is_host ? g_src : zeros(FT, size(g_src)...))

    h_w = grid.halo
    inv_mu0 = sim.inv_mu0
    obs = sim.obstacles
    g_orig = sim.dist === nothing ? grid.origin : sim.dist.partition.global_origin
    idx_off = sim.dist === nothing ? ntuple(_ -> 0, Val(D)) : sim.dist.partition.index_offset
    solid_mask_host = obs === nothing ? nothing : (obs.solid_mask isa Array ? obs.solid_mask : Array(obs.solid_mask))
    for I in CartesianIndices(interior_ranges(grid))
        is_sol = solid_mask_host !== nothing && @inbounds(solid_mask_host[I])
        x = SVector{D, FT}(
            ntuple(d -> g_orig[d] + (FT(idx_off[d] + I[d] - h_w) - FT(0.5)) * grid.dx, Val(D)),
        )
        rho_val = is_sol ? one(FT) : (rho isa Function ? FT(rho(x)) : FT(rho))
        u_val = is_sol ? zero(SVector{C, FT}) : _coerce_vec(u, x, Val(C), FT)
        B_val = (HasMHD && !is_sol) ? _coerce_vec(B, x, Val(C), FT) : zero(SVector{C, FT})
        B0_val = (HasMHD && SplitB0 && !is_sol) ? evaluate_B0(sim.field_splitting, x, Val(C)) : zero(SVector{C, FT})

        u_tilde = is_comp ? (u_val - cparams.U0_ft) : u_val
        p_val, T_val = if is_comp
            if is_sol
                (cparams.R_gas, one(FT))
            elseif p !== nothing
                pv = p isa Function ? FT(p(x)) : FT(p)
                (pv, pv / (rho_val * cparams.R_gas))
            elseif T !== nothing
                tv = T isa Function ? FT(T(x)) : FT(T)
                (rho_val * cparams.R_gas * tv, tv)
            else
                (rho_val * cparams.R_gas, one(FT))
            end
        else
            (is_sol ? lat.cs2 : (p === nothing ? rho_val * lat.cs2 : (p isa Function ? FT(p(x)) : FT(p))), one(FT))
        end

        _write_scalar!(rho_host, I, rho_val)
        _write_scalar!(p_host, I, p_val)
        _write_vec!(u_host, I, u_val)
        if HasMHD
            _write_vec!(B_host, I, B_val)
        end

        if is_vec
            U_vec, F_vec = vectorial_state_and_flux(
                rho_val, u_val, p_val, B_val, B0_val, cparams.gamma, inv_mu0, cparams.boris_inv_cA2,
                cparams.U0, Val(D), Val(HasMHD), Val(SplitB0),
            )
            f_mat = SMatrix{Q, C + 2, FT, Q * (C + 2)}(
                ntuple(Val(Q * (C + 2))) do idx
                    i = mod1(idx, Q)
                    m = fld1(idx, Q)
                    equilibrium_vectorial(lat, i, m, U_vec, F_vec)
                end,
            )
            _write_mag!(f_host, I, f_mat)
            B_tot = B_val + B0_val
            u_sq_lab = zero(FT)
            b_sq_tot = zero(FT)
            @inbounds for a in 1:C
                u_sq_lab += u_val[a] * u_val[a]
                if HasMHD
                    b_sq_tot += B_tot[a] * B_tot[a]
                end
            end
            e_mag_tot = HasMHD ? FT(0.5) * inv_mu0 * b_sq_tot : zero(FT)
            E_lab = p_val / (cparams.gamma - one(FT)) + FT(0.5) * rho_val * u_sq_lab + e_mag_tot
            _write_scalar!(T_host, I, T_val)
            _write_scalar!(E_host, I, E_lab)
        else
            pi_dev = compute_stress_deviator(
                rho_val, u_tilde, p_val, B_val, B0_val, inv_mu0, lat.cs2,
                Val(D), Val(HasMHD), Val(SplitB0),
            )
            f_eq = SVector{Q, FT}(
                ntuple(Val(Q)) do i
                    base = equilibrium_hydro(lat, i, rho_val, u_tilde, pi_dev, Val(false))
                    if is_comp && D > 1
                        @inbounds base + lat.w[i] * hermite3_compressible_equilibrium_term(lat, i, rho_val, u_tilde, p_val)
                    else
                        base
                    end
                end,
            )
            _write_pop!(f_host, I, f_eq)

            if is_comp && h_host !== nothing
                B_tot = B_val + B0_val
                u_sq_tilde = zero(FT)
                u_sq_lab = zero(FT)
                b_sq_evol = zero(FT)
                b_sq_tot = zero(FT)
                @inbounds for a in 1:C
                    u_sq_tilde += u_tilde[a] * u_tilde[a]
                    u_sq_lab += u_val[a] * u_val[a]
                    if HasMHD
                        b_sq_evol += B_val[a] * B_val[a]
                        b_sq_tot += B_tot[a] * B_tot[a]
                    end
                end
                e_mag_evol = HasMHD ? FT(0.5) * inv_mu0 * b_sq_evol : zero(FT)
                e_mag_tot = HasMHD ? FT(0.5) * inv_mu0 * b_sq_tot : zero(FT)
                E_tilde = p_val / (cparams.gamma - one(FT)) + FT(0.5) * rho_val * u_sq_tilde +
                    (SplitB0 ? e_mag_evol : e_mag_tot)
                E_lab = p_val / (cparams.gamma - one(FT)) + FT(0.5) * rho_val * u_sq_lab + e_mag_tot
                _write_scalar!(T_host, I, T_val)
                _write_scalar!(E_host, I, E_lab)
                q_E, R_E_dev = compute_energy_flux_and_tensor(
                    E_tilde, rho_val, u_tilde, p_val, SplitB0 ? B_val : B_tot, B0_val,
                    inv_mu0, lat.cs2, Val(D), Val(HasMHD), Val(SplitB0),
                )
                h_eq = SVector{Q, FT}(
                    ntuple(i -> equilibrium_energy(lat, i, E_tilde, q_E, R_E_dev), Val(Q)),
                )
                _write_pop!(h_host, I, h_eq)
            end
        end

        if C - D >= 1 && phi1_host !== nothing
            a = D + 1
            flux1 = compute_transverse_flux(
                rho_val, u_tilde[a], u_tilde, B_val[a], B_val, B0_val[a], B0_val,
                inv_mu0, Val(D), Val(HasMHD), Val(SplitB0),
            )
            phi1_eq = SVector{Qt, FT}(
                ntuple(k -> equilibrium_transverse(lat_t, k, rho_val * u_tilde[a], flux1), Val(Qt)),
            )
            _write_pop!(phi1_host, I, phi1_eq)
        end
        if C - D >= 2 && phi2_host !== nothing
            a = D + 2
            flux2 = compute_transverse_flux(
                rho_val, u_tilde[a], u_tilde, B_val[a], B_val, B0_val[a], B0_val,
                inv_mu0, Val(D), Val(HasMHD), Val(SplitB0),
            )
            phi2_eq = SVector{Qt, FT}(
                ntuple(k -> equilibrium_transverse(lat_t, k, rho_val * u_tilde[a], flux2), Val(Qt)),
            )
            _write_pop!(phi2_host, I, phi2_eq)
        end
        if HasMHD && g_host !== nothing
            B_tot = B_val + B0_val
            if has_glm
                psi_val = is_sol ? zero(FT) : (psi isa Function ? FT(psi(x)) : FT(psi))
                _write_scalar!(psi_host, I, psi_val)
                u0_mag = is_comp ? cparams.U0_ft : zero(SVector{D, FT})
                g_eq_vecs = ntuple(
                    k -> equilibrium_magnetic_glm(
                        lat_m, k, u_tilde, B_val, B_tot, psi_val, sim.glm_ch2, u0_mag, Val(C + 1),
                    ),
                    Val(Qm),
                )
                g_mat = SMatrix{Qm, C + 1, FT, Qm * (C + 1)}(
                    ntuple(Val(Qm * (C + 1))) do idx
                        k = mod1(idx, Qm)
                        a = fld1(idx, Qm)
                        @inbounds g_eq_vecs[k][a]
                    end,
                )
                _write_mag!(g_host, I, g_mat)
            else
                u0_mag = is_comp ? cparams.U0_ft : zero(SVector{D, FT})
                g_eq_vecs = ntuple(k -> equilibrium_magnetic(lat_m, k, u_tilde, B_val, B_tot, u0_mag), Val(Qm))
                g_mat = SMatrix{Qm, C, FT, Qm * C}(
                    ntuple(Val(Qm * C)) do idx
                        k = mod1(idx, Qm)
                        a = fld1(idx, Qm)
                        @inbounds g_eq_vecs[k][a]
                    end,
                )
                _write_mag!(g_host, I, g_mat)
            end
        end
    end

    if !is_host
        copyto!(f_src, f_host)
        copyto!(fields.rho, rho_host)
        copyto!(fields.u, u_host)
        copyto!(fields.p, p_host)
        if is_comp
            copyto!(fields.T, T_host)
            copyto!(fields.E_tot, E_host)
            h_src !== nothing && copyto!(h_src, h_host)
        end
        HasMHD && copyto!(fields.B, B_host)
        has_glm && copyto!(fields.psi, psi_host)
        phi1_src !== nothing && copyto!(phi1_src, phi1_host)
        phi2_src !== nothing && copyto!(phi2_src, phi2_host)
        g_src !== nothing && copyto!(g_src, g_host)
    end

    copyto!(f_dst, f_src)
    h_src !== nothing && copyto!(h_dst, h_src)
    phi1_src !== nothing && copyto!(phi1_dst, phi1_src)
    phi2_src !== nothing && copyto!(phi2_dst, phi2_src)
    g_src !== nothing && copyto!(g_dst, g_src)

    if sim.dist !== nothing
        _sync_pop_halos!(sim.dist, sim.backend, sim.use_ka_on_cpu, f_src, phi1_src, phi2_src, h_src, g_src)
        _sync_macro_halos!(
            sim.dist, sim.backend, sim.use_ka_on_cpu,
            fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
            Val(is_comp), Val(HasMHD),
        )
    end

    update_inflow_bcs!(sim.bcs, grid, sim.t, Val(C), sim.backend)
    b0_ghost = (HasMHD && SplitB0) ? fields.B0 : nothing
    if is_comp
        apply_compressible_macro_bcs!(
            fields.rho, fields.u, fields.p, fields.T, fields.B, fields.psi,
            grid, sim.bcs, cparams, Val(C), sim.backend;
            use_ka = sim.use_ka_on_cpu, B0_arr = b0_ghost,
        )
    end
    if is_vec
        apply_vectorial_hydro_bcs!(
            f_src, fields.rho, fields.u, fields.p, fields.B, fields.B0, grid, lat, sim.bcs, cparams,
            Val(C), sim.backend; use_ka = sim.use_ka_on_cpu,
        )
    elseif is_comp
        apply_compressible_population_bcs!(
            f_src, fields.rho, fields.u, fields.p, grid, lat, sim.bcs, cparams, Val(C), sim.backend;
            use_ka = sim.use_ka_on_cpu, B0_arr = b0_ghost,
        )
    else
        apply_population_bcs!(
            f_src, fields.rho, fields.u, grid, lat, sim.bcs, Val(C), sim.backend; use_ka = sim.use_ka_on_cpu
        )
    end
    if C - D >= 1 && phi1_src !== nothing
        apply_transverse_bcs!(
            phi1_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t, sim.bcs,
            D + 1, Val(C), Val(HasMHD), Val(SplitB0), sim.backend;
            use_ka = sim.use_ka_on_cpu,
            u_shift = is_comp ? cparams.U0_ft : zero(SVector{C, FT}),
        )
    end
    if C - D >= 2 && phi2_src !== nothing
        apply_transverse_bcs!(
            phi2_src, fields.rho, fields.u, fields.B, fields.B0, inv_mu0, grid, lat_t, sim.bcs,
            D + 2, Val(C), Val(HasMHD), Val(SplitB0), sim.backend;
            use_ka = sim.use_ka_on_cpu,
            u_shift = is_comp ? cparams.U0_ft : zero(SVector{C, FT}),
        )
    end
    if is_comp && h_src !== nothing
        apply_energy_bcs!(
            h_src, fields.rho, fields.u, fields.p, fields.B, fields.B0,
            grid, lat, sim.bcs, cparams, Val(C), sim.backend; use_ka = sim.use_ka_on_cpu,
        )
    end
    if HasMHD && g_src !== nothing
        apply_magnetic_bcs!(
            g_src, grid, lat_m, sim.bcs, Val(C), sim.backend;
            use_ka = sim.use_ka_on_cpu,
            ch2 = sim.glm_ch2,
            u_shift = is_comp ? cparams.U0_ft : zero(SVector{C, FT}),
            B0_arr = b0_ghost,
        )
    end
    if is_comp
        apply_compressible_macro_bcs!(
            fields.rho, fields.u, fields.p, fields.T, fields.B, fields.psi,
            grid, sim.bcs, cparams, Val(C), sim.backend;
            use_ka = sim.use_ka_on_cpu, B0_arr = b0_ghost,
        )
    else
        apply_velocity_bcs!(fields.u, grid, sim.bcs, Val(C), sim.backend; use_ka = sim.use_ka_on_cpu)
    end
    if obs !== nothing
        if sim.ionosphere !== nothing && sim.field_splitting isa DipoleField
            Ionosphere.reset_ionosphere!(sim.ionosphere, obs, sim.field_splitting, sim.backend)
        end
        apply_obstacle_macro_bcs!(
            fields.rho, fields.u, fields.p, fields.T, fields.E_tot, fields.B, fields.psi,
            obs, Val(C), Val(HasMHD), Val(is_comp), sim.backend; use_ka = sim.use_ka_on_cpu,
        )
        if is_vec
            apply_obstacle_vectorial_bcs!(
                f_src, fields.rho, fields.p, fields.B, fields.B0,
                lat, cparams, obs, sim.backend; use_ka = sim.use_ka_on_cpu,
            )
        else
            apply_obstacle_pop_bcs!(f_src, fields.rho, lat, obs, sim.backend; use_ka = sim.use_ka_on_cpu)
        end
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
        if is_comp && h_src !== nothing
            apply_obstacle_energy_bcs!(
                h_src, fields.p, fields.B, fields.B0, lat, cparams, obs, sim.backend;
                use_ka = sim.use_ka_on_cpu,
            )
        end
        if HasMHD && g_src !== nothing
            apply_obstacle_magnetic_bcs!(
                g_src, lat_m, obs, Val(C), sim.backend;
                use_ka = sim.use_ka_on_cpu,
                B_arr = fields.B,
                B0_arr = SplitB0 ? fields.B0 : nothing,
            )
        end
    end
    if sim.fine isa NestedInactiveLevel
        if !is_comp && !HasMHD && sim.dist !== nothing
            exchange_halos!(
                fields.u, sim.dist.exchange, sim.dist.partition, sim.dist.comm, sim.backend;
                use_ka = sim.use_ka_on_cpu, tag_base = 610,
            )
        end
        _sync_nested_parent_halos!(sim)
    elseif sim.fine isa NestedPatchGroup
        _foreach_patch(sim.fine.patches) do patch
            if patch isa NestedLevel
                init_fields!(patch.sim; rho = rho, u = u, p = p, T = T, B = B, psi = psi)
                restrict_to_coarse!(sim, patch)
            elseif !is_comp && !HasMHD && sim.dist !== nothing
                exchange_halos!(
                    fields.u, sim.dist.exchange, sim.dist.partition, sim.dist.comm, sim.backend;
                    use_ka = sim.use_ka_on_cpu, tag_base = 610,
                )
            end
        end
        _sync_nested_parent_halos!(sim)
        _foreach_patch(sim.fine.patches) do patch
            patch isa NestedLevel && prolongate_ghost_halo!(patch, sim, zero(FT))
        end
    elseif sim.fine !== nothing
        if sim.fine.repartition !== nothing
            rep = sim.fine.repartition
            init_fields!(sim.fine.sim; rho = rho, u = u, p = p, T = T, B = B, psi = psi)
            repartition_gather_coarse!(rep, sim; include_b0 = true)
            restrict_to_coarse!(rep.stage, sim.fine)
            if !is_comp && !HasMHD
                repartition_sync_stage_u!(rep, sim)
                restrict_to_coarse!(rep.stage, sim.fine)
            end
            repartition_scatter_coarse!(rep, sim; include_reflux = false)
            _sync_nested_parent_halos!(sim)
            repartition_gather_coarse!(rep, sim)
            prolongate_ghost_halo!(sim.fine, rep.stage, zero(FT))
        else
            init_fields!(sim.fine.sim; rho = rho, u = u, p = p, T = T, B = B, psi = psi)
            restrict_to_coarse!(sim, sim.fine)
            _sync_nested_parent_halos!(sim)
            prolongate_ghost_halo!(sim.fine, sim, zero(FT))
        end
    end
    return sim
end
