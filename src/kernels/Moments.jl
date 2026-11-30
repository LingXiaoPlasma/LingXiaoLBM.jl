module Moments

using StaticArrays: SMatrix, SVector
using ..Lattices: VelocitySet
using ..Forcing: AbstractForcing, has_forcing
using ..TimerUtils: @_fma

export extract_hydro_moments,
    extract_compressible_hydro_moments,
    extract_transverse_moment,
    extract_magnetic_moment,
    extract_energy_moment,
    extract_compressible_primitives,
    diagnose_current_density

"""
    extract_hydro_moments(lat::VelocitySet{D, Q, FT}, f_loc::SVector{Q, FT}, F::SVector{C, FT},
                          forcing::AbstractForcing) -> (rho, u_inplane)

Compute macroscopic density `rho` and in-plane momentum-based velocity `u_inplane::SVector{D, FT}`
including the `+ F / (2 rho)` forcing half-step shift when forcing is active.
"""
@inline function extract_hydro_moments(
        lat::VelocitySet{D, Q, FT},
        f_loc::SVector{Q, FT},
        F::SVector{C, FT},
        forcing::AbstractForcing,
    ) where {D, Q, C, FT <: AbstractFloat}
    rho = zero(FT)
    @inbounds for i in 1:Q
        rho += f_loc[i]
    end
    inv_rho = one(FT) / rho
    has_f = has_forcing(forcing)
    u_in = SVector{D, FT}(
        ntuple(
            (
                @inline function (α)

                    mom = zero(FT)
                    @inbounds for i in 1:Q
                        mom = @_fma(FT(lat.c[α, i]), f_loc[i], mom)
                    end
                    if has_f
                        @inbounds mom = @_fma(FT(0.5), F[α], mom)
                    end
                    return mom * inv_rho

                end
            ), Val(D)
        ),
    )
    return rho, u_in
end

"""
    extract_transverse_moment(lat_t, phi_loc, rho, F_a, forcing) -> FT

Compute out-of-plane velocity `u_a = (sum_k ϕ_{a,k} + F_a / 2) / rho`.
"""
@inline function extract_transverse_moment(
        ::VelocitySet{D, Qt, FT},
        phi_loc::SVector{Qt, FT},
        rho::FT,
        F_a::FT,
        forcing::AbstractForcing,
    ) where {D, Qt, FT <: AbstractFloat}
    mom = zero(FT)
    @inbounds for k in 1:Qt
        mom += phi_loc[k]
    end
    if has_forcing(forcing)
        mom = @_fma(FT(0.5), F_a, mom)
    end
    return mom / rho
end

"""
    extract_magnetic_moment(g_loc::SMatrix{Qm, C, FT}) -> SVector{C, FT}

Compute magnetic field vector `B = sum_{k=1}^{Qm} g_k`.
"""
@inline function extract_magnetic_moment(
        g_loc::SMatrix{Qm, C, FT}
    ) where {Qm, C, FT <: AbstractFloat}
    return SVector{C, FT}(
        ntuple(
            (
                @inline function (α)

                    b = zero(FT)
                    @inbounds for k in 1:Qm
                        b += g_loc[k, α]
                    end
                    return b

                end
            ), Val(C)
        ),
    )
end

@inline function _scaled_curl_term(
        lat_m::VelocitySet{D, Qm, FT},
        g_loc::SMatrix{Qm, C, FT},
        g_eq::SMatrix{Qm, C, FT},
        inv_pref::FT,
        d::Int,
        c::Int,
    ) where {D, Qm, C, FT <: AbstractFloat}
    if d > D || c > C
        return zero(FT)
    end
    m1 = zero(FT)
    @inbounds for k in 1:Qm
        m1 = @_fma(FT(lat_m.c[d, k]), g_loc[k, c] - g_eq[k, c], m1)
    end
    return inv_pref * m1
end

"""
    diagnose_current_density(lat_m::VelocitySet{D, Qm, FT}, g_loc::SMatrix{Qm, C, FT},
                             g_eq::SMatrix{Qm, C, FT}, tau_g::FT, inv_mu0::FT) -> SVector{3, FT}

Locally diagnose electric current density `J = (∇ × B) / μ₀` from the first
non-equilibrium moment of Dellar's vector distribution `g_k` without finite differences.
"""
@inline function diagnose_current_density(
        lat_m::VelocitySet{D, Qm, FT},
        g_loc::SMatrix{Qm, C, FT},
        g_eq::SMatrix{Qm, C, FT},
        tau_g::FT,
        inv_mu0::FT,
    ) where {D, Qm, C, FT <: AbstractFloat}
    inv_pref = -inv_mu0 / (tau_g * lat_m.cs2)
    J1 = _scaled_curl_term(lat_m, g_loc, g_eq, inv_pref, 2, 3) -
        _scaled_curl_term(lat_m, g_loc, g_eq, inv_pref, 3, 2)
    J2 = _scaled_curl_term(lat_m, g_loc, g_eq, inv_pref, 3, 1) -
        _scaled_curl_term(lat_m, g_loc, g_eq, inv_pref, 1, 3)
    J3 = _scaled_curl_term(lat_m, g_loc, g_eq, inv_pref, 1, 2) -
        _scaled_curl_term(lat_m, g_loc, g_eq, inv_pref, 2, 1)
    return SVector{3, FT}(J1, J2, J3)
end

"""
    extract_compressible_hydro_moments(lat, f_loc, F, forcing, rho_floor) -> (rho, u_in, hit_rho)

Compute density `rho` (floored at `rho_floor`) and shifted-frame velocity `u_in`.
"""
@inline function extract_compressible_hydro_moments(
        lat::VelocitySet{D, Q, FT},
        f_loc::SVector{Q, FT},
        F::SVector{C, FT},
        forcing::AbstractForcing,
        rho_floor::FT,
    ) where {D, Q, C, FT <: AbstractFloat}
    rho_raw = zero(FT)
    @inbounds for i in 1:Q
        rho_raw += f_loc[i]
    end
    hit_rho = rho_raw < rho_floor
    rho = max(rho_raw, rho_floor)
    inv_rho = one(FT) / rho
    has_f = has_forcing(forcing)
    u_in = SVector{D, FT}(
        ntuple(
            (
                @inline function (α)

                    mom = zero(FT)
                    @inbounds for i in 1:Q
                        mom = @_fma(FT(lat.c[α, i]), f_loc[i], mom)
                    end
                    if has_f
                        @inbounds mom = @_fma(FT(0.5), F[α], mom)
                    end
                    return mom * inv_rho

                end
            ), Val(D)
        ),
    )
    return rho, u_in, hit_rho
end

"""
    extract_energy_moment(h_loc::SVector{Q, FT}) -> FT

Compute total energy density `rho E = sum_{i=1}^Q h_i` in the lattice reference frame.
"""
@inline function extract_energy_moment(
        h_loc::SVector{Q, FT}
    ) where {Q, FT <: AbstractFloat}
    E = zero(FT)
    @inbounds for i in 1:Q
        E += h_loc[i]
    end
    return E
end

"""
    extract_compressible_primitives(rho, u_tilde, E_tot_tilde, B_energy,
                                    inv_mu0, gamma, R_gas, p_floor, ::Val{HasMHD})
        -> (p, T, hit_p)

Recover pressure `p` and temperature `T` from conserved energy `E_tot_tilde`, kinetic
energy in the shifted frame, and magnetic energy (when `HasMHD`), clamping `p >= p_floor`.
Under `SplitB0` Tanaka splitting, `B_energy` is `B_evol` (`B₁`) so `E_tot_tilde` evolves `E₁`;
otherwise `B_energy` is `B_tot`.
"""
@inline function extract_compressible_primitives(
        rho::FT,
        u_tilde::SVector{C, FT},
        E_tot_tilde::FT,
        B_tot::SVector{C, FT},
        inv_mu0::FT,
        gamma::FT,
        R_gas::FT,
        p_floor::FT,
        ::Val{HasMHD},
    ) where {C, FT <: AbstractFloat, HasMHD}
    u_sq = zero(FT)
    @inbounds for a in 1:C
        u_sq = @_fma(u_tilde[a], u_tilde[a], u_sq)
    end
    e_kin = FT(0.5) * rho * u_sq
    e_mag = if HasMHD
        b_sq = zero(FT)
        @inbounds for a in 1:C
            b_sq = @_fma(B_tot[a], B_tot[a], b_sq)
        end
        FT(0.5) * inv_mu0 * b_sq
    else
        zero(FT)
    end
    p_raw = (gamma - one(FT)) * (E_tot_tilde - e_kin - e_mag)
    hit_p = p_raw < p_floor
    p = max(p_raw, p_floor)
    T = p / (rho * R_gas)
    return p, T, hit_p
end

end # module Moments
