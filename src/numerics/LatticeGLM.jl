module LatticeGLM

using StaticArrays: SMatrix, SVector
using ..Grids: UniformGrid, interior_ranges
using ..Lattices: VelocitySet
using ..TimerUtils: @_fma

export extract_magnetic_glm_moment,
    equilibrium_magnetic_glm,
    collide_magnetic_glm,
    divergence_B_l2

"""
    extract_magnetic_glm_moment(g_loc, d_psi_half, ::Val{C}) -> (B_evol, psi)

Recover the macroscopic evolving magnetic field `B_evol` and half-step damped Dedner GLM
scalar potential `psi = d_psi_half * sum_k g_{k, C+1}` from an augmented `(Qm × (C + 1))`
cell matrix.
"""
@inline function extract_magnetic_glm_moment(
        g_loc::SMatrix{Qm, C_mag, FT},
        d_psi_half::FT,
        ::Val{C},
    ) where {Qm, C_mag, C, FT <: AbstractFloat}
    B_evol = SVector{C, FT}(
        ntuple(Val(C)) do a
            s = zero(FT)
            @inbounds for k in 1:Qm
                s += g_loc[k, a]
            end
            s
        end,
    )
    psi_raw = zero(FT)
    @inbounds for k in 1:Qm
        psi_raw += g_loc[k, C + 1]
    end
    return B_evol, d_psi_half * psi_raw
end

@inline function _eq_glm_component(
        lat_m::VelocitySet{D, Qm, FT},
        k::Int,
        a::Int,
        u_tilde::SVector{C, FT},
        B_evol::SVector{C, FT},
        B_tot::SVector{C, FT},
        psi::FT,
        psi_damped::FT,
        ch2::FT,
        U0_ft::SVector{NU, FT},
        ::Val{C},
    ) where {D, Qm, C, NU, FT <: AbstractFloat}
    @inbounds w_k = lat_m.w[k]
    inv_cs2 = lat_m.inv_cs2
    if a <= C
        flux = zero(FT)
        @inbounds begin
            u0_a = a <= NU ? U0_ft[a] : zero(FT)
            u_a = u_tilde[a] + u0_a
            B_a = B_tot[a]
            for β in 1:D
                u0_β = β <= NU ? U0_ft[β] : zero(FT)
                u_β = u_tilde[β] + u0_β
                adv_ind = @_fma(u_β, B_a, -B_tot[β] * u_a)
                if u0_β != zero(FT)
                    adv_ind -= u0_β * B_evol[a]
                end
                term = (a == β) ? (adv_ind + psi) : adv_ind
                flux = @_fma(FT(lat_m.c[β, k]), term, flux)
            end
            return w_k * @_fma(inv_cs2, flux, B_evol[a])
        end
    else
        flux_psi = zero(FT)
        @inbounds for β in 1:D
            u0_β = β <= NU ? U0_ft[β] : zero(FT)
            psi_fl = ch2 * B_evol[β]
            if u0_β != zero(FT)
                psi_fl -= u0_β * psi
            end
            flux_psi = @_fma(FT(lat_m.c[β, k]), psi_fl, flux_psi)
        end
        return w_k * @_fma(inv_cs2, flux_psi, psi_damped)
    end
end

"""
    equilibrium_magnetic_glm(lat_m, k, u_tilde, B_evol, B_tot, psi, ch2, U0_ft, ::Val{C_mag})
        -> SVector{C_mag, FT}

Evaluate the augmented `(C + 1)`-component Dellar-Dedner GLM equilibrium vector
`g_k^{eq}` for discrete magnetic velocity index `k`.
"""
@inline function equilibrium_magnetic_glm(
        lat_m::VelocitySet{D, Qm, FT},
        k::Int,
        u_tilde::SVector{C, FT},
        B_evol::SVector{C, FT},
        B_tot::SVector{C, FT},
        psi::FT,
        ch2::FT,
        U0_ft::SVector{NU, FT},
        ::Val{C_mag} = Val(C + 1),
    ) where {D, Qm, C, NU, FT <: AbstractFloat, C_mag}
    return SVector{C_mag, FT}(
        ntuple(Val(C_mag)) do a
            _eq_glm_component(
                lat_m, k, a, u_tilde, B_evol, B_tot, psi, psi, ch2, U0_ft, Val(C),
            )
        end,
    )
end

"""
    collide_magnetic_glm(tau_g_eff, tau_psi, d_psi_half, ch2, lat_m, g_loc,
                         u_tilde, B_evol, B_tot, psi, U0_ft, ::Val{C}) -> SMatrix{Qm, C_mag, FT}

Collide augmented vector magnetic + GLM potential populations `g_loc` using `(B, u, ψ)`
induction equilibrium (`ω_g = 1/τ_g_eff`) and parabolic-hyperbolic damped cleaning
equilibrium (`ω_ψ = 1/τ_ψ`, `ψ_eq = d_psi_half * ψ`).
"""
@inline function collide_magnetic_glm(
        tau_g_eff::FT,
        tau_psi::FT,
        d_psi_half::FT,
        ch2::FT,
        lat_m::VelocitySet{D, Qm, FT},
        g_loc::SMatrix{Qm, C_mag, FT},
        u_tilde::SVector{C, FT},
        B_evol::SVector{C, FT},
        B_tot::SVector{C, FT},
        psi::FT,
        U0_ft::SVector{NU, FT},
        ::Val{C},
    ) where {D, Qm, C_mag, C, NU, FT <: AbstractFloat}
    omega_g = one(FT) / tau_g_eff
    omega_psi = one(FT) / tau_psi
    psi_damped = d_psi_half * psi
    return SMatrix{Qm, C_mag, FT, Qm * C_mag}(
        ntuple(Val(Qm * C_mag)) do idx
            k = mod1(idx, Qm)
            a = fld1(idx, Qm)
            g_eq_ka = _eq_glm_component(
                lat_m, k, a, u_tilde, B_evol, B_tot, psi, psi_damped, ch2, U0_ft, Val(C),
            )
            w_a = a <= C ? omega_g : omega_psi
            @inbounds @_fma(-w_a, g_loc[k, a] - g_eq_ka, g_loc[k, a])
        end,
    )
end

"""
    divergence_B_l2(B_arr, grid) -> (div_l2, B_l2, rel_div_l2)

Compute the RMS `L_2` norm of centered-FD `∇ ⋅ B`, RMS `||B||_{L_2}`, and the
dimensionless normalized divergence `||∇ ⋅ B||_{L_2} / ||B||_{L_2}` over interior cells.
"""
function divergence_B_l2(
        B_arr::AbstractArray{FT},
        grid::UniformGrid{D, FT},
    ) where {D, FT <: AbstractFloat}
    B_host = B_arr isa Array ? B_arr : Array(B_arr)
    ir = interior_ranges(grid)
    inv_2dx = FT(0.5) / grid.dx
    C = size(B_host, D + 1)
    sum_div_sq = zero(FT)
    sum_b_sq = zero(FT)
    ncells = 0
    if D == 1
        @inbounds for ix in ir[1]
            div_b = inv_2dx * (B_host[ix + 1, 1] - B_host[ix - 1, 1])
            sum_div_sq += div_b * div_b
            for a in 1:C
                b = B_host[ix, a]
                sum_b_sq += b * b
            end
            ncells += 1
        end
    elseif D == 2
        @inbounds for iy in ir[2], ix in ir[1]
            div_b = inv_2dx * (
                (B_host[ix + 1, iy, 1] - B_host[ix - 1, iy, 1]) +
                    (B_host[ix, iy + 1, 2] - B_host[ix, iy - 1, 2])
            )
            sum_div_sq += div_b * div_b
            for a in 1:C
                b = B_host[ix, iy, a]
                sum_b_sq += b * b
            end
            ncells += 1
        end
    else
        @inbounds for iz in ir[3], iy in ir[2], ix in ir[1]
            div_b = inv_2dx * (
                (B_host[ix + 1, iy, iz, 1] - B_host[ix - 1, iy, iz, 1]) +
                    (B_host[ix, iy + 1, iz, 2] - B_host[ix, iy - 1, iz, 2]) +
                    (B_host[ix, iy, iz + 1, 3] - B_host[ix, iy, iz - 1, 3])
            )
            sum_div_sq += div_b * div_b
            for a in 1:C
                b = B_host[ix, iy, iz, a]
                sum_b_sq += b * b
            end
            ncells += 1
        end
    end
    div_l2 = sqrt(sum_div_sq / max(ncells, 1))
    B_l2 = sqrt(sum_b_sq / max(ncells, 1))
    return div_l2, B_l2, div_l2 / max(B_l2, eps(FT))
end

end # module LatticeGLM
