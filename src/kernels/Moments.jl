module Moments

using StaticArrays: SMatrix, SVector
using ..Lattices: VelocitySet
using ..Forcing: AbstractForcing, has_forcing
using ..TimerUtils: @_fma

export extract_hydro_moments,
    extract_transverse_moment,
    extract_magnetic_moment,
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
        ntuple(Val(D)) do α
            mom = zero(FT)
            @inbounds for i in 1:Q
                mom = @_fma(FT(lat.c[α, i]), f_loc[i], mom)
            end
            if has_f
                @inbounds mom = @_fma(FT(0.5), F[α], mom)
            end
            mom * inv_rho
        end,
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
        ntuple(Val(C)) do α
            b = zero(FT)
            @inbounds for k in 1:Qm
                b += g_loc[k, α]
            end
            b
        end,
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

end # module Moments
