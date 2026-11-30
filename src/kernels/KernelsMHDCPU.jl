module KernelsMHDCPU

using StaticArrays: SMatrix, SVector
using ..Collisions:
    AbstractCollisionModel,
    collide_cell,
    collide_magnetic,
    collide_transverse,
    needs_grad_u
using ..Equilibrium: compute_hall_drift, compute_transverse_flux
using ..Forcing:
    AbstractForcing,
    AbstractForcingScheme,
    _forcing_array,
    _forcing_proxy,
    _reconstruct_forcing,
    _resolve_force
using ..Grids: UniformGrid, interior_range
using ..KernelsHydroCPU:
    _fd_grad_u,
    _pull_pop,
    _read_grad_u,
    _read_pop,
    _read_scalar,
    _read_vec,
    _write_pop!,
    _write_scalar!,
    _write_vec!,
    _write_vec_at!
using ..Lattices: VelocitySet
using ..LatticeGLM: collide_magnetic_glm, extract_magnetic_glm_moment
using ..Moments:
    extract_hydro_moments,
    extract_magnetic_moment,
    extract_transverse_moment
using ..TimerUtils: @_cpu_batch
using ..TurbulenceLES: AbstractTurbulenceModel

export _pull_mag,
    _read_mag,
    _write_mag!,
    _cell_pull_collide_mhd!,
    _cell_pull_mag_moments_only!,
    _cell_pull_collide_mhd_hydro_only!,
    _cell_pull_collide_mhd_mag_only!,
    _cell_hrr_pull_moments_mhd!,
    _cell_hrr_collide_mhd!,
    step_mhd_cpu!,
    hrr_pull_moments_mhd_cpu!,
    hrr_collide_mhd_cpu!

@inline _pull_mag_at(src, lat::VelocitySet{1}, I::CartesianIndex{1}, k::Int, a::Int) =
    @inbounds src[I[1] - lat.c[1, k], k, a]
@inline _pull_mag_at(src, lat::VelocitySet{2}, I::CartesianIndex{2}, k::Int, a::Int) =
    @inbounds src[I[1] - lat.c[1, k], I[2] - lat.c[2, k], k, a]
@inline _pull_mag_at(src, lat::VelocitySet{3}, I::CartesianIndex{3}, k::Int, a::Int) =
    @inbounds src[I[1] - lat.c[1, k], I[2] - lat.c[2, k], I[3] - lat.c[3, k], k, a]

@inline function _pull_mag(
        src, lat_m::VelocitySet{D, Qm, FT}, I::CartesianIndex{D}, ::Val{C}
    ) where {D, Qm, C, FT}
    return SMatrix{Qm, C, FT, Qm * C}(
        ntuple(
            (
                @inline function (idx)

                    k = mod1(idx, Qm)
                    a = fld1(idx, Qm)
                    return _pull_mag_at(src, lat_m, I, k, a)

                end
            ), Val(Qm * C)
        ),
    )
end

@inline _read_mag_at(arr, I::CartesianIndex{1}, k::Int, a::Int) = @inbounds arr[I[1], k, a]
@inline _read_mag_at(arr, I::CartesianIndex{2}, k::Int, a::Int) = @inbounds arr[I[1], I[2], k, a]
@inline _read_mag_at(arr, I::CartesianIndex{3}, k::Int, a::Int) = @inbounds arr[I[1], I[2], I[3], k, a]

@inline function _read_mag(
        arr, I::CartesianIndex{D}, ::Val{Qm}, ::Val{C}, ::Type{FT}
    ) where {D, Qm, C, FT}
    return SMatrix{Qm, C, FT, Qm * C}(
        ntuple(
            (
                @inline function (idx)

                    k = mod1(idx, Qm)
                    a = fld1(idx, Qm)
                    return _read_mag_at(arr, I, k, a)

                end
            ), Val(Qm * C)
        ),
    )
end

@inline function _write_mag!(dst, I::CartesianIndex{1}, v::SMatrix{Qm, C}) where {Qm, C}
    @inbounds for a in 1:C, k in 1:Qm
        dst[I[1], k, a] = v[k, a]
    end
    return nothing
end

@inline function _write_mag!(dst, I::CartesianIndex{2}, v::SMatrix{Qm, C}) where {Qm, C}
    @inbounds for a in 1:C, k in 1:Qm
        dst[I[1], I[2], k, a] = v[k, a]
    end
    return nothing
end

@inline function _write_mag!(dst, I::CartesianIndex{3}, v::SMatrix{Qm, C}) where {Qm, C}
    @inbounds for a in 1:C, k in 1:Qm
        dst[I[1], I[2], I[3], k, a] = v[k, a]
    end
    return nothing
end

@inline function _cell_pull_collide_mhd!(
        f_dst,
        f_src,
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        g_dst,
        g_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        coll::AbstractCollisionModel{FT},
        tau_g::FT,
        inv_mu0::FT,
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
        solid_mask = nothing,
        hall_di::FT = zero(FT),
        psi_arr = nothing,
        tau_psi::FT = one(FT),
        glm_ch2::FT = lat_m.cs2,
        d_psi_half::FT = one(FT),
        vglm::Val{HasGLM} = Val(false),
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, C, FT, HasMHD, SplitB0, HasGLM}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    f_loc = _pull_pop(f_src, lat, I)
    B_prev = HasMHD ? _read_vec(B_arr, I, vc, FT) : zero(SVector{C, FT})
    F_vec = _resolve_force(forcing, I, origin, dx, halo, sum(f_loc), _read_vec(u_arr, I, vc, FT), B_prev, t, vc, FT)
    rho, u_in = extract_hydro_moments(lat, f_loc, F_vec, forcing)
    p = rho * lat.cs2

    phi1_loc = (C - D >= 1 && phi1_src !== nothing) ? _pull_pop(phi1_src, lat_t, I) :
        zero(SVector{Qt, FT})
    @inbounds u_t1 = (C - D >= 1 && phi1_src !== nothing) ?
        extract_transverse_moment(lat_t, phi1_loc, rho, F_vec[D + 1], forcing) : zero(FT)

    phi2_loc = (C - D >= 2 && phi2_src !== nothing) ? _pull_pop(phi2_src, lat_t, I) :
        zero(SVector{Qt, FT})
    @inbounds u_t2 = (C - D >= 2 && phi2_src !== nothing) ?
        extract_transverse_moment(lat_t, phi2_loc, rho, F_vec[D + 2], forcing) : zero(FT)

    u_full = SVector{C, FT}(
        ntuple(@inline(a -> a <= D ? @inbounds(u_in[a]) : (a == D + 1 ? u_t1 : u_t2)), vc),
    )

    vc_mag = Val(HasGLM ? C + 1 : C)
    g_loc = (HasMHD && g_src !== nothing) ? _pull_mag(g_src, lat_m, I, vc_mag) :
        zero(SMatrix{Qm, HasGLM ? C + 1 : C, FT})
    B_evol, psi = if HasMHD && g_src !== nothing
        if HasGLM
            extract_magnetic_glm_moment(g_loc, d_psi_half, vc)
        else
            (extract_magnetic_moment(g_loc), zero(FT))
        end
    else
        (zero(SVector{C, FT}), zero(FT))
    end
    B0_vec = (HasMHD && SplitB0) ? _read_vec(B0_arr, I, vc, FT) : zero(SVector{C, FT})

    _write_scalar!(rho_arr, I, rho)
    _write_scalar!(p_arr, I, p)
    _write_vec!(u_arr, I, u_full)
    if HasMHD
        _write_vec!(B_arr, I, B_evol)
        if HasGLM && psi_arr !== nothing
            _write_scalar!(psi_arr, I, psi)
        end
    end

    z_grad = zero(SMatrix{D, C, FT})
    f_star = collide_cell(
        coll, lat, f_loc, rho, u_full, p, B_evol, B0_vec, inv_mu0, F_vec, forcing, scheme, les,
        z_grad, vmhd, vsplit,
    )
    _write_pop!(f_dst, I, f_star)

    if C - D >= 1 && phi1_dst !== nothing && phi1_src !== nothing
        @inbounds begin
            flux1 = compute_transverse_flux(
                rho, u_full[D + 1], u_full, B_evol[D + 1], B_evol, B0_vec[D + 1], B0_vec,
                inv_mu0, Val(D), vmhd, vsplit,
            )
            phi1_star = collide_transverse(
                coll, lat_t, phi1_loc, rho * u_full[D + 1], u_full[D + 1], u_full,
                flux1, F_vec[D + 1], F_vec, forcing,
            )
        end
        _write_pop!(phi1_dst, I, phi1_star)
    end

    if C - D >= 2 && phi2_dst !== nothing && phi2_src !== nothing
        @inbounds begin
            flux2 = compute_transverse_flux(
                rho, u_full[D + 2], u_full, B_evol[D + 2], B_evol, B0_vec[D + 2], B0_vec,
                inv_mu0, Val(D), vmhd, vsplit,
            )
            phi2_star = collide_transverse(
                coll, lat_t, phi2_loc, rho * u_full[D + 2], u_full[D + 2], u_full,
                flux2, F_vec[D + 2], F_vec, forcing,
            )
        end
        _write_pop!(phi2_dst, I, phi2_star)
    end

    if HasMHD && g_dst !== nothing && g_src !== nothing
        B_tot = B_evol + B0_vec
        g_star = if HasGLM
            collide_magnetic_glm(
                tau_g, tau_psi, d_psi_half, glm_ch2, lat_m, g_loc,
                u_full, B_evol, B_tot, psi, zero(SVector{D, FT}), vc,
            )
        else
            collide_magnetic(tau_g, lat_m, g_loc, u_full, B_evol, B_tot)
        end
        _write_mag!(g_dst, I, g_star)
    end

    return nothing
end

@inline function _cell_pull_mag_moments_only!(
        g_src,
        B_arr,
        psi_arr,
        I::CartesianIndex{D},
        lat_m::VelocitySet{D, Qm, FT},
        vc::Val{C},
        solid_mask = nothing,
        d_psi_half::FT = one(FT),
        vglm::Val{HasGLM} = Val(false),
    ) where {D, Qm, C, FT, HasGLM}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    @inbounds for a in 1:C
        ba = zero(FT)
        for k in 1:Qm
            ba += _pull_mag_at(g_src, lat_m, I, k, a)
        end
        _write_vec_at!(B_arr, I, a, ba)
    end
    if HasGLM && psi_arr !== nothing
        psi_raw = zero(FT)
        @inbounds for k in 1:Qm
            psi_raw += _pull_mag_at(g_src, lat_m, I, k, C + 1)
        end
        _write_scalar!(psi_arr, I, d_psi_half * psi_raw)
    end
    return nothing
end

@inline function _cell_pull_collide_mhd_hydro_only!(
        f_dst,
        f_src,
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        coll::AbstractCollisionModel{FT},
        inv_mu0::FT,
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
        solid_mask = nothing,
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Q, Qt, C, FT, HasMHD, SplitB0}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    f_loc = _pull_pop(f_src, lat, I)
    B_evol = HasMHD ? _read_vec(B_arr, I, vc, FT) : zero(SVector{C, FT})
    F_vec = _resolve_force(forcing, I, origin, dx, halo, sum(f_loc), _read_vec(u_arr, I, vc, FT), B_evol, t, vc, FT)
    rho, u_in = extract_hydro_moments(lat, f_loc, F_vec, forcing)
    p = rho * lat.cs2

    phi1_loc = (C - D >= 1 && phi1_src !== nothing) ? _pull_pop(phi1_src, lat_t, I) :
        zero(SVector{Qt, FT})
    @inbounds u_t1 = (C - D >= 1 && phi1_src !== nothing) ?
        extract_transverse_moment(lat_t, phi1_loc, rho, F_vec[D + 1], forcing) : zero(FT)

    phi2_loc = (C - D >= 2 && phi2_src !== nothing) ? _pull_pop(phi2_src, lat_t, I) :
        zero(SVector{Qt, FT})
    @inbounds u_t2 = (C - D >= 2 && phi2_src !== nothing) ?
        extract_transverse_moment(lat_t, phi2_loc, rho, F_vec[D + 2], forcing) : zero(FT)

    u_full = SVector{C, FT}(
        ntuple(@inline(a -> a <= D ? @inbounds(u_in[a]) : (a == D + 1 ? u_t1 : u_t2)), vc),
    )
    B0_vec = (HasMHD && SplitB0) ? _read_vec(B0_arr, I, vc, FT) : zero(SVector{C, FT})

    _write_scalar!(rho_arr, I, rho)
    _write_scalar!(p_arr, I, p)
    _write_vec!(u_arr, I, u_full)

    z_grad = zero(SMatrix{D, C, FT})
    f_star = collide_cell(
        coll, lat, f_loc, rho, u_full, p, B_evol, B0_vec, inv_mu0, F_vec, forcing, scheme, les,
        z_grad, vmhd, vsplit,
    )
    _write_pop!(f_dst, I, f_star)

    if C - D >= 1 && phi1_dst !== nothing && phi1_src !== nothing
        @inbounds begin
            flux1 = compute_transverse_flux(
                rho, u_full[D + 1], u_full, B_evol[D + 1], B_evol, B0_vec[D + 1], B0_vec,
                inv_mu0, Val(D), vmhd, vsplit,
            )
            phi1_star = collide_transverse(
                coll, lat_t, phi1_loc, rho * u_full[D + 1], u_full[D + 1], u_full,
                flux1, F_vec[D + 1], F_vec, forcing,
            )
        end
        _write_pop!(phi1_dst, I, phi1_star)
    end

    if C - D >= 2 && phi2_dst !== nothing && phi2_src !== nothing
        @inbounds begin
            flux2 = compute_transverse_flux(
                rho, u_full[D + 2], u_full, B_evol[D + 2], B_evol, B0_vec[D + 2], B0_vec,
                inv_mu0, Val(D), vmhd, vsplit,
            )
            phi2_star = collide_transverse(
                coll, lat_t, phi2_loc, rho * u_full[D + 2], u_full[D + 2], u_full,
                flux2, F_vec[D + 2], F_vec, forcing,
            )
        end
        _write_pop!(phi2_dst, I, phi2_star)
    end

    return nothing
end

@inline function _cell_pull_collide_mhd_mag_only!(
        g_dst,
        g_src,
        u_arr,
        B_arr,
        B0_arr,
        psi_arr,
        I::CartesianIndex{D},
        lat_m::VelocitySet{D, Qm, FT},
        tau_g::FT,
        vc::Val{C},
        vsplit::Val{SplitB0},
        solid_mask = nothing,
        tau_psi::FT = one(FT),
        glm_ch2::FT = lat_m.cs2,
        d_psi_half::FT = one(FT),
        vglm::Val{HasGLM} = Val(false),
    ) where {D, Qm, C, FT, SplitB0, HasGLM}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    vc_mag = Val(HasGLM ? C + 1 : C)
    g_loc = _pull_mag(g_src, lat_m, I, vc_mag)
    u_full = _read_vec(u_arr, I, vc, FT)
    B_evol = _read_vec(B_arr, I, vc, FT)
    B0_vec = SplitB0 ? _read_vec(B0_arr, I, vc, FT) : zero(SVector{C, FT})
    B_tot = B_evol + B0_vec
    g_star = if HasGLM
        psi = psi_arr !== nothing ? _read_scalar(psi_arr, I) : extract_magnetic_glm_moment(g_loc, d_psi_half, vc)[2]
        collide_magnetic_glm(
            tau_g, tau_psi, d_psi_half, glm_ch2, lat_m, g_loc,
            u_full, B_evol, B_tot, psi, zero(SVector{D, FT}), vc,
        )
    else
        collide_magnetic(tau_g, lat_m, g_loc, u_full, B_evol, B_tot)
    end
    _write_mag!(g_dst, I, g_star)
    return nothing
end

@inline function _cell_hrr_pull_moments_mhd!(
        f_dst,
        f_src,
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        g_dst,
        g_src,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        vmhd::Val{HasMHD},
        solid_mask = nothing,
        psi_arr = nothing,
        d_psi_half::FT = one(FT),
        vglm::Val{HasGLM} = Val(false),
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, C, FT, HasMHD, HasGLM}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    f_loc = _pull_pop(f_src, lat, I)
    _write_pop!(f_dst, I, f_loc)
    B_prev = HasMHD ? _read_vec(B_arr, I, vc, FT) : zero(SVector{C, FT})
    F_vec = _resolve_force(forcing, I, origin, dx, halo, sum(f_loc), _read_vec(u_arr, I, vc, FT), B_prev, t, vc, FT)
    rho, u_in = extract_hydro_moments(lat, f_loc, F_vec, forcing)

    phi1_loc = (C - D >= 1 && phi1_src !== nothing) ? _pull_pop(phi1_src, lat_t, I) :
        zero(SVector{Qt, FT})
    if C - D >= 1 && phi1_dst !== nothing && phi1_src !== nothing
        _write_pop!(phi1_dst, I, phi1_loc)
    end
    @inbounds u_t1 = (C - D >= 1 && phi1_src !== nothing) ?
        extract_transverse_moment(lat_t, phi1_loc, rho, F_vec[D + 1], forcing) : zero(FT)

    phi2_loc = (C - D >= 2 && phi2_src !== nothing) ? _pull_pop(phi2_src, lat_t, I) :
        zero(SVector{Qt, FT})
    if C - D >= 2 && phi2_dst !== nothing && phi2_src !== nothing
        _write_pop!(phi2_dst, I, phi2_loc)
    end
    @inbounds u_t2 = (C - D >= 2 && phi2_src !== nothing) ?
        extract_transverse_moment(lat_t, phi2_loc, rho, F_vec[D + 2], forcing) : zero(FT)

    u_full = SVector{C, FT}(
        ntuple(@inline(a -> a <= D ? @inbounds(u_in[a]) : (a == D + 1 ? u_t1 : u_t2)), vc),
    )

    _write_scalar!(rho_arr, I, rho)
    _write_scalar!(p_arr, I, rho * lat.cs2)
    _write_vec!(u_arr, I, u_full)

    if HasMHD && g_dst !== nothing && g_src !== nothing
        vc_mag = Val(HasGLM ? C + 1 : C)
        g_loc = _pull_mag(g_src, lat_m, I, vc_mag)
        _write_mag!(g_dst, I, g_loc)
        if HasGLM
            B_evol, psi = extract_magnetic_glm_moment(g_loc, d_psi_half, vc)
            _write_vec!(B_arr, I, B_evol)
            if psi_arr !== nothing
                _write_scalar!(psi_arr, I, psi)
            end
        else
            B_evol = extract_magnetic_moment(g_loc)
            _write_vec!(B_arr, I, B_evol)
        end
    end
    return nothing
end

@inline function _cell_hrr_collide_mhd!(
        f_dst,
        phi1_dst,
        phi2_dst,
        g_dst,
        rho_arr,
        u_arr,
        p_arr,
        B_arr,
        B0_arr,
        grad_u,
        I::CartesianIndex{D},
        lat::VelocitySet{D, Q, FT},
        lat_t::VelocitySet{D, Qt, FT},
        lat_m::VelocitySet{D, Qm, FT},
        coll::AbstractCollisionModel{FT},
        tau_g::FT,
        inv_mu0::FT,
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        vc::Val{C},
        vmhd::Val{HasMHD},
        vsplit::Val{SplitB0},
        solid_mask = nothing,
        hall_di::FT = zero(FT),
        psi_arr = nothing,
        tau_psi::FT = one(FT),
        glm_ch2::FT = lat_m.cs2,
        d_psi_half::FT = one(FT),
        vglm::Val{HasGLM} = Val(false),
        origin::NTuple{D, FT} = ntuple(_ -> zero(FT), Val(D)),
        dx::FT = one(FT),
        halo::Int = 1,
        t::FT = zero(FT),
    ) where {D, Q, Qt, Qm, C, FT, HasMHD, SplitB0, HasGLM}
    if solid_mask !== nothing && @inbounds(solid_mask[I])
        return nothing
    end
    f_loc = _read_pop(f_dst, I, Val(Q), FT)
    rho = _read_scalar(rho_arr, I)
    u_full = _read_vec(u_arr, I, vc, FT)
    p = _read_scalar(p_arr, I)
    B_evol = HasMHD ? _read_vec(B_arr, I, vc, FT) : zero(SVector{C, FT})
    B0_vec = (HasMHD && SplitB0) ? _read_vec(B0_arr, I, vc, FT) : zero(SVector{C, FT})
    g_u = needs_grad_u(coll) ?
        (grad_u === nothing ? _fd_grad_u(u_arr, I, vc, FT) : _read_grad_u(grad_u, I, Val(D), vc, FT)) :
        zero(SMatrix{D, C, FT})
    F_vec = _resolve_force(forcing, I, origin, dx, halo, rho, u_full, B_evol, t, vc, FT)

    f_star = collide_cell(
        coll, lat, f_loc, rho, u_full, p, B_evol, B0_vec, inv_mu0, F_vec, forcing, scheme, les,
        g_u, vmhd, vsplit,
    )
    _write_pop!(f_dst, I, f_star)

    if C - D >= 1 && phi1_dst !== nothing
        phi1_loc = _read_pop(phi1_dst, I, Val(Qt), FT)
        @inbounds begin
            flux1 = compute_transverse_flux(
                rho, u_full[D + 1], u_full, B_evol[D + 1], B_evol, B0_vec[D + 1], B0_vec,
                inv_mu0, Val(D), vmhd, vsplit,
            )
            phi1_star = collide_transverse(
                coll, lat_t, phi1_loc, rho * u_full[D + 1], u_full[D + 1], u_full,
                flux1, F_vec[D + 1], F_vec, forcing,
            )
        end
        _write_pop!(phi1_dst, I, phi1_star)
    end

    if C - D >= 2 && phi2_dst !== nothing
        phi2_loc = _read_pop(phi2_dst, I, Val(Qt), FT)
        @inbounds begin
            flux2 = compute_transverse_flux(
                rho, u_full[D + 2], u_full, B_evol[D + 2], B_evol, B0_vec[D + 2], B0_vec,
                inv_mu0, Val(D), vmhd, vsplit,
            )
            phi2_star = collide_transverse(
                coll, lat_t, phi2_loc, rho * u_full[D + 2], u_full[D + 2], u_full,
                flux2, F_vec[D + 2], F_vec, forcing,
            )
        end
        _write_pop!(phi2_dst, I, phi2_star)
    end

    if HasMHD && g_dst !== nothing
        vc_mag = Val(HasGLM ? C + 1 : C)
        g_loc = _read_mag(g_dst, I, Val(Qm), vc_mag, FT)
        B_tot = B_evol + B0_vec
        u_ind = if hall_di > zero(FT)
            grad_B = _fd_grad_u(B_arr, I, vc, FT)
            u_full + compute_hall_drift(grad_B, rho, hall_di, inv_mu0)
        else
            u_full
        end
        g_star = if HasGLM
            psi = psi_arr !== nothing ? _read_scalar(psi_arr, I) : zero(FT)
            collide_magnetic_glm(
                tau_g, tau_psi, d_psi_half, glm_ch2, lat_m, g_loc,
                u_ind, B_evol, B_tot, psi, zero(SVector{D, FT}), vc,
            )
        else
            collide_magnetic(tau_g, lat_m, g_loc, u_ind, B_evol, B_tot)
        end
        _write_mag!(g_dst, I, g_star)
    end

    return nothing
end

@inline _unwrap_mcfg(::Val{T}) where {T} = (Val(T[1]), Val(T[2]), Val(T[3]), Val(T[4]))
@inline _unwrap_pmcfg(::Val{T}) where {T} = (Val(T[1]), Val(T[2]), Val(T[3]))

# ------------------------------------------------------------------------------
# Native Polyester CPU drivers (D ∈ {1, 2, 3}, 0 B heap allocation)
# Bundle args into stack tuples so `@_cpu_batch` captures stay compact (<= 6 vars).
# ------------------------------------------------------------------------------
function step_mhd_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        g_dst,
        g_src,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        lat_t::VelocitySet{1, Qt, FT},
        lat_m::VelocitySet{1, Qm, FT},
        coll::AbstractCollisionModel{FT},
        tau_g::FT,
        inv_mu0::FT,
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        ::Val{C},
        ::Val{HasMHD},
        ::Val{SplitB0},
        solid_mask = nothing,
        psi_arr = nothing,
        tau_psi::FT = one(FT),
        glm_ch2::FT = lat_m.cs2,
        d_psi_half::FT = one(FT),
        ::Val{HasGLM} = Val(false);
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, FT, C, HasMHD, SplitB0, HasGLM}
    xr = interior_range(grid, 1)
    mcfg = Val{(C, HasMHD, SplitB0, HasGLM)}()
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, solid_mask, psi_arr, F_arr)
    cfg = (lat, lat_t, lat_m, coll, tau_g, inv_mu0, f_proxy, scheme, les, tau_psi, glm_ch2, d_psi_half, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for ix in xr
        vc, vmhd, vsplit, vglm = _unwrap_mcfg(mcfg)
        _cell_pull_collide_mhd!(
            bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
            bufs[9], bufs[10], bufs[11], bufs[12], bufs[13], CartesianIndex(ix),
            cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[6], _reconstruct_forcing(cfg[7], bufs[16]), cfg[8], cfg[9],
            vc, vmhd, vsplit, bufs[14], zero(FT), bufs[15], cfg[10], cfg[11], cfg[12], vglm,
            cfg[13], cfg[14], cfg[15], cfg[16],
        )
    end
    return nothing
end

function step_mhd_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        g_dst,
        g_src,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        lat_t::VelocitySet{2, Qt, FT},
        lat_m::VelocitySet{2, Qm, FT},
        coll::AbstractCollisionModel{FT},
        tau_g::FT,
        inv_mu0::FT,
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        ::Val{C},
        ::Val{HasMHD},
        ::Val{SplitB0},
        solid_mask = nothing,
        psi_arr = nothing,
        tau_psi::FT = one(FT),
        glm_ch2::FT = lat_m.cs2,
        d_psi_half::FT = one(FT),
        ::Val{HasGLM} = Val(false);
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, FT, C, HasMHD, SplitB0, HasGLM}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    mcfg = Val{(C, HasMHD, SplitB0, HasGLM)}()
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, solid_mask, psi_arr, F_arr)
    cfg = (lat, lat_t, lat_m, coll, tau_g, inv_mu0, f_proxy, scheme, les, tau_psi, glm_ch2, d_psi_half, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for iy in yr
        vc, vmhd, vsplit, vglm = _unwrap_mcfg(mcfg)
        f_eff = _reconstruct_forcing(cfg[7], bufs[16])
        for ix in xr
            _cell_pull_collide_mhd!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
                bufs[9], bufs[10], bufs[11], bufs[12], bufs[13], CartesianIndex(ix, iy),
                cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[6], f_eff, cfg[8], cfg[9],
                vc, vmhd, vsplit, bufs[14], zero(FT), bufs[15], cfg[10], cfg[11], cfg[12], vglm,
                cfg[13], cfg[14], cfg[15], cfg[16],
            )
        end
    end
    return nothing
end

function step_mhd_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        g_dst,
        g_src,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        lat_t::VelocitySet{3, Qt, FT},
        lat_m::VelocitySet{3, Qm, FT},
        coll::AbstractCollisionModel{FT},
        tau_g::FT,
        inv_mu0::FT,
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        ::Val{C},
        ::Val{HasMHD},
        ::Val{SplitB0},
        solid_mask = nothing,
        psi_arr = nothing,
        tau_psi::FT = one(FT),
        glm_ch2::FT = lat_m.cs2,
        d_psi_half::FT = one(FT),
        ::Val{HasGLM} = Val(false);
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, FT, C, HasMHD, SplitB0, HasGLM}
    xr = interior_range(grid, 1)
    Ny = grid.N[2]
    nyz = Ny * grid.N[3]
    h = grid.halo
    mcfg = Val{(C, HasMHD, SplitB0, HasGLM)}()
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, g_dst, g_src, rho_arr, u_arr, p_arr, B_arr, B0_arr, solid_mask, psi_arr, F_arr)
    cfg = (lat, lat_m, coll, tau_g, inv_mu0, f_proxy, scheme, les, tau_psi, glm_ch2, d_psi_half, grid.origin, grid.dx, h, t)
    @_cpu_batch for lin_yz in 1:nyz
        vc, vmhd, vsplit, vglm = _unwrap_mcfg(mcfg)
        f_eff = _reconstruct_forcing(cfg[6], bufs[12])
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            _cell_pull_collide_mhd!(
                bufs[1], bufs[2], nothing, nothing, nothing, nothing, bufs[3], bufs[4],
                bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], CartesianIndex(ix, iy, iz),
                cfg[1], cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], f_eff, cfg[7], cfg[8],
                vc, vmhd, vsplit, bufs[10], zero(FT), bufs[11], cfg[9], cfg[10], cfg[11], vglm,
                cfg[12], cfg[13], cfg[14], cfg[15],
            )
        end
    end
    return nothing
end

function hrr_pull_moments_mhd_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        g_dst,
        g_src,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        B_arr::Array{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        lat_t::VelocitySet{1, Qt, FT},
        lat_m::VelocitySet{1, Qm, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        vmhd::Val{HasMHD},
        solid_mask = nothing,
        psi_arr = nothing,
        d_psi_half::FT = one(FT),
        ::Val{HasGLM} = Val(false);
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, FT, C, HasMHD, HasGLM}
    xr = interior_range(grid, 1)
    pmcfg = Val{(C, HasMHD, HasGLM)}()
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src, rho_arr, u_arr, p_arr, B_arr, solid_mask, psi_arr, F_arr)
    cfg = (lat, lat_t, lat_m, f_proxy, d_psi_half, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for ix in xr
        vc_, vmhd_, vglm = _unwrap_pmcfg(pmcfg)
        _cell_hrr_pull_moments_mhd!(
            bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
            bufs[9], bufs[10], bufs[11], bufs[12], CartesianIndex(ix),
            cfg[1], cfg[2], cfg[3], _reconstruct_forcing(cfg[4], bufs[15]), vc_, vmhd_, bufs[13], bufs[14], cfg[5], vglm,
            cfg[6], cfg[7], cfg[8], cfg[9],
        )
    end
    return nothing
end

function hrr_pull_moments_mhd_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        g_dst,
        g_src,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        B_arr::Array{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        lat_t::VelocitySet{2, Qt, FT},
        lat_m::VelocitySet{2, Qm, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        vmhd::Val{HasMHD},
        solid_mask = nothing,
        psi_arr = nothing,
        d_psi_half::FT = one(FT),
        ::Val{HasGLM} = Val(false);
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, FT, C, HasMHD, HasGLM}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    pmcfg = Val{(C, HasMHD, HasGLM)}()
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, phi1_dst, phi1_src, phi2_dst, phi2_src, g_dst, g_src, rho_arr, u_arr, p_arr, B_arr, solid_mask, psi_arr, F_arr)
    cfg = (lat, lat_t, lat_m, f_proxy, d_psi_half, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for iy in yr
        vc_, vmhd_, vglm = _unwrap_pmcfg(pmcfg)
        f_eff = _reconstruct_forcing(cfg[4], bufs[15])
        for ix in xr
            _cell_hrr_pull_moments_mhd!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
                bufs[9], bufs[10], bufs[11], bufs[12], CartesianIndex(ix, iy),
                cfg[1], cfg[2], cfg[3], f_eff, vc_, vmhd_, bufs[13], bufs[14], cfg[5], vglm,
                cfg[6], cfg[7], cfg[8], cfg[9],
            )
        end
    end
    return nothing
end

function hrr_pull_moments_mhd_cpu!(
        f_dst::Array{FT},
        f_src::Array{FT},
        phi1_dst,
        phi1_src,
        phi2_dst,
        phi2_src,
        g_dst,
        g_src,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        B_arr::Array{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        lat_t::VelocitySet{3, Qt, FT},
        lat_m::VelocitySet{3, Qm, FT},
        forcing::AbstractForcing,
        vc::Val{C},
        vmhd::Val{HasMHD},
        solid_mask = nothing,
        psi_arr = nothing,
        d_psi_half::FT = one(FT),
        ::Val{HasGLM} = Val(false);
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, FT, C, HasMHD, HasGLM}
    xr = interior_range(grid, 1)
    Ny = grid.N[2]
    Nz = grid.N[3]
    h = grid.halo
    pmcfg = Val{(C, HasMHD, HasGLM)}()
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, f_src, g_dst, g_src, rho_arr, u_arr, p_arr, B_arr, solid_mask, psi_arr, F_arr)
    cfg = (lat, lat_m, f_proxy, d_psi_half, grid.origin, grid.dx, h, t)
    @_cpu_batch for lin_yz in 1:(Ny * Nz)
        vc_, vmhd_, vglm = _unwrap_pmcfg(pmcfg)
        f_eff = _reconstruct_forcing(cfg[3], bufs[11])
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            _cell_hrr_pull_moments_mhd!(
                bufs[1], bufs[2], nothing, nothing, nothing, nothing, bufs[3], bufs[4],
                bufs[5], bufs[6], bufs[7], bufs[8], CartesianIndex(ix, iy, iz),
                cfg[1], cfg[1], cfg[2], f_eff, vc_, vmhd_, bufs[9], bufs[10], cfg[4], vglm,
                cfg[5], cfg[6], cfg[7], cfg[8],
            )
        end
    end
    return nothing
end

function hrr_collide_mhd_cpu!(
        f_dst::Array{FT},
        phi1_dst,
        phi2_dst,
        g_dst,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        grad_u::Array{FT},
        grid::UniformGrid{1, FT},
        lat::VelocitySet{1, Q, FT},
        lat_t::VelocitySet{1, Qt, FT},
        lat_m::VelocitySet{1, Qm, FT},
        coll::AbstractCollisionModel{FT},
        tau_g::FT,
        inv_mu0::FT,
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        ::Val{C},
        ::Val{HasMHD},
        ::Val{SplitB0},
        solid_mask = nothing,
        hall_di::FT = zero(FT),
        psi_arr = nothing,
        tau_psi::FT = one(FT),
        glm_ch2::FT = lat_m.cs2,
        d_psi_half::FT = one(FT),
        ::Val{HasGLM} = Val(false);
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, FT, C, HasMHD, SplitB0, HasGLM}
    xr = interior_range(grid, 1)
    mcfg = Val{(C, HasMHD, SplitB0, HasGLM)}()
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, phi1_dst, phi2_dst, g_dst, rho_arr, u_arr, p_arr, B_arr, B0_arr, grad_u, solid_mask, psi_arr, F_arr)
    cfg = (lat, lat_t, lat_m, coll, tau_g, inv_mu0, f_proxy, scheme, les, hall_di, tau_psi, glm_ch2, d_psi_half, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for ix in xr
        vc, vmhd, vsplit, vglm = _unwrap_mcfg(mcfg)
        _cell_hrr_collide_mhd!(
            bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], bufs[10],
            CartesianIndex(ix), cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[6], _reconstruct_forcing(cfg[7], bufs[13]), cfg[8], cfg[9],
            vc, vmhd, vsplit, bufs[11], cfg[10], bufs[12], cfg[11], cfg[12], cfg[13], vglm,
            cfg[14], cfg[15], cfg[16], cfg[17],
        )
    end
    return nothing
end

function hrr_collide_mhd_cpu!(
        f_dst::Array{FT},
        phi1_dst,
        phi2_dst,
        g_dst,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        grad_u::Array{FT},
        grid::UniformGrid{2, FT},
        lat::VelocitySet{2, Q, FT},
        lat_t::VelocitySet{2, Qt, FT},
        lat_m::VelocitySet{2, Qm, FT},
        coll::AbstractCollisionModel{FT},
        tau_g::FT,
        inv_mu0::FT,
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        ::Val{C},
        ::Val{HasMHD},
        ::Val{SplitB0},
        solid_mask = nothing,
        hall_di::FT = zero(FT),
        psi_arr = nothing,
        tau_psi::FT = one(FT),
        glm_ch2::FT = lat_m.cs2,
        d_psi_half::FT = one(FT),
        ::Val{HasGLM} = Val(false);
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, FT, C, HasMHD, SplitB0, HasGLM}
    xr = interior_range(grid, 1)
    yr = interior_range(grid, 2)
    mcfg = Val{(C, HasMHD, SplitB0, HasGLM)}()
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, phi1_dst, phi2_dst, g_dst, rho_arr, u_arr, p_arr, B_arr, B0_arr, grad_u, solid_mask, psi_arr, F_arr)
    cfg = (lat, lat_t, lat_m, coll, tau_g, inv_mu0, f_proxy, scheme, les, hall_di, tau_psi, glm_ch2, d_psi_half, grid.origin, grid.dx, grid.halo, t)
    @_cpu_batch for iy in yr
        vc, vmhd, vsplit, vglm = _unwrap_mcfg(mcfg)
        f_eff = _reconstruct_forcing(cfg[7], bufs[13])
        for ix in xr
            _cell_hrr_collide_mhd!(
                bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9], bufs[10],
                CartesianIndex(ix, iy), cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[6], f_eff, cfg[8], cfg[9],
                vc, vmhd, vsplit, bufs[11], cfg[10], bufs[12], cfg[11], cfg[12], cfg[13], vglm,
                cfg[14], cfg[15], cfg[16], cfg[17],
            )
        end
    end
    return nothing
end

function hrr_collide_mhd_cpu!(
        f_dst::Array{FT},
        phi1_dst,
        phi2_dst,
        g_dst,
        rho_arr::Array{FT},
        u_arr::Array{FT},
        p_arr::Array{FT},
        B_arr::Array{FT},
        B0_arr::Array{FT},
        grad_u::Array{FT},
        grid::UniformGrid{3, FT},
        lat::VelocitySet{3, Q, FT},
        lat_t::VelocitySet{3, Qt, FT},
        lat_m::VelocitySet{3, Qm, FT},
        coll::AbstractCollisionModel{FT},
        tau_g::FT,
        inv_mu0::FT,
        forcing::AbstractForcing,
        scheme::AbstractForcingScheme,
        les::AbstractTurbulenceModel,
        ::Val{C},
        ::Val{HasMHD},
        ::Val{SplitB0},
        solid_mask = nothing,
        hall_di::FT = zero(FT),
        psi_arr = nothing,
        tau_psi::FT = one(FT),
        glm_ch2::FT = lat_m.cs2,
        d_psi_half::FT = one(FT),
        ::Val{HasGLM} = Val(false);
        t::FT = zero(FT),
    ) where {Q, Qt, Qm, FT, C, HasMHD, SplitB0, HasGLM}
    xr = interior_range(grid, 1)
    Ny = grid.N[2]
    nyz = Ny * grid.N[3]
    h = grid.halo
    mcfg = Val{(C, HasMHD, SplitB0, HasGLM)}()
    F_arr = _forcing_array(forcing)
    f_proxy = _forcing_proxy(forcing)
    bufs = (f_dst, g_dst, rho_arr, u_arr, p_arr, B_arr, B0_arr, grad_u, solid_mask, psi_arr, F_arr)
    cfg = (lat, lat_m, coll, tau_g, inv_mu0, f_proxy, scheme, les, hall_di, tau_psi, glm_ch2, d_psi_half, grid.origin, grid.dx, h, t)
    @_cpu_batch for lin_yz in 1:nyz
        vc, vmhd, vsplit, vglm = _unwrap_mcfg(mcfg)
        f_eff = _reconstruct_forcing(cfg[6], bufs[11])
        iy = h + mod1(lin_yz, Ny)
        iz = h + fld1(lin_yz, Ny)
        for ix in xr
            _cell_hrr_collide_mhd!(
                bufs[1], nothing, nothing, bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8],
                CartesianIndex(ix, iy, iz), cfg[1], cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], f_eff, cfg[7], cfg[8],
                vc, vmhd, vsplit, bufs[9], cfg[9], bufs[10], cfg[10], cfg[11], cfg[12], vglm,
                cfg[13], cfg[14], cfg[15], cfg[16],
            )
        end
    end
    return nothing
end

end # module KernelsMHDCPU
