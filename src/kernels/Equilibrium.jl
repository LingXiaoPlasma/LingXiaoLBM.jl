module Equilibrium

using StaticArrays: SMatrix, SVector
using ..Lattices: VelocitySet, hermite3
using ..TimerUtils: @_fma

export compute_stress_deviator,
    compute_transverse_flux,
    compute_energy_flux_and_tensor,
    equilibrium_hydro,
    equilibrium_transverse,
    equilibrium_magnetic,
    equilibrium_energy,
    hermite3_equilibrium_term,
    hermite3_compressible_equilibrium_term,
    hermite3_hrr_term,
    boris_momentum,
    boris_velocity,
    boris_project,
    vectorial_total_energy,
    vectorial_state_and_flux,
    equilibrium_vectorial,
    compute_hall_drift,
    compute_hall_poynting_flux

"""
    compute_stress_deviator(rho, u, p, B, B0, inv_mu0, cs2, ::Val{D}, ::Val{HasMHD}, ::Val{SplitB0}) -> SMatrix{D, D, FT}

Compute `Π^{(0)}_{αβ} - ρ cs^2 δ_{αβ}` over in-plane indices `α, β ∈ 1:D`, incorporating
pressure `p` and conservative Maxwell stress (with `B0 * B0` static self-stress cancelled
when `SplitB0 == true`).
"""
@inline function compute_stress_deviator(
        rho::FT,
        u::SVector{C, FT},
        p::FT,
        B::SVector{C, FT},
        B0::SVector{C, FT},
        inv_mu0::FT,
        cs2::FT,
        ::Val{D},
        ::Val{HasMHD},
        ::Val{SplitB0},
    ) where {D, C, FT <: AbstractFloat, HasMHD, SplitB0}
    p_iso_dev = p - rho * cs2
    p_mag = if HasMHD
        if SplitB0
            b_sq_pert = zero(FT)
            @inbounds for a in 1:C
                b_sq_pert = @_fma(B[a], B[a], b_sq_pert)
                b_sq_pert = @_fma(FT(2) * B0[a], B[a], b_sq_pert)
            end
            FT(0.5) * inv_mu0 * b_sq_pert
        else
            b_sq = zero(FT)
            @inbounds for a in 1:C
                b_sq = @_fma(B[a], B[a], b_sq)
            end
            FT(0.5) * inv_mu0 * b_sq
        end
    else
        zero(FT)
    end
    p_diag = p_iso_dev + p_mag

    return SMatrix{D, D, FT}(
        ntuple(
            (
                @inline function (idx)

                    α = mod1(idx, D)
                    β = fld1(idx, D)
                    val = @_fma(rho, u[α] * u[β], α == β ? p_diag : zero(FT))
                    if HasMHD
                        if SplitB0
                            bb = @_fma(B0[α], B[β], @_fma(B[α], B0[β], B[α] * B[β]))
                            val -= inv_mu0 * bb
                        else
                            val -= inv_mu0 * B[α] * B[β]
                        end
                    end
                    return val

                end
            ), Val(D * D)
        ),
    )
end

"""
    hermite3_equilibrium_term(lat::VelocitySet{D, Q, FT}, i::Int, u::SVector{C, FT}) -> FT

Evaluate the 3rd-order Hermite equilibrium contraction (without the weight `w_i` or density
`rho` prefactor), using the exact `D3Q19` dual Gram projection on `H^{(3)}_{αββ}`.
"""
@inline function hermite3_equilibrium_term(
        lat::VelocitySet{D, Q, FT}, i::Int, u::SVector{C, FT}
    ) where {D, Q, C, FT <: AbstractFloat}
    inv_cs6 = lat.inv_cs4 * lat.inv_cs2
    if D == 1
        return zero(FT)
    elseif D == 2
        @inbounds u1, u2 = u[1], u[2]
        a122 = u1 * u2 * u2
        a211 = u2 * u1 * u1
        return FT(0.5) * inv_cs6 * (
            @_fma(a122, hermite3(lat, i, 1, 2, 2), a211 * hermite3(lat, i, 2, 1, 1))
        )
    else
        @inbounds u1, u2, u3 = u[1], u[2], u[3]
        a122 = u1 * u2 * u2
        a133 = u1 * u3 * u3
        a211 = u2 * u1 * u1
        a233 = u2 * u[3] * u[3]
        a311 = u3 * u1 * u1
        a322 = u3 * u2 * u2
        if Q == 19
            s = @_fma(
                @_fma(FT(2), a122, a133),
                hermite3(lat, i, 1, 2, 2),
                @_fma(
                    @_fma(FT(2), a133, a122),
                    hermite3(lat, i, 1, 3, 3),
                    @_fma(
                        @_fma(FT(2), a211, a233),
                        hermite3(lat, i, 2, 1, 1),
                        @_fma(
                            @_fma(FT(2), a233, a211),
                            hermite3(lat, i, 2, 3, 3),
                            @_fma(
                                @_fma(FT(2), a311, a322),
                                hermite3(lat, i, 3, 1, 1),
                                @_fma(FT(2), a322, a311) * hermite3(lat, i, 3, 2, 2),
                            ),
                        ),
                    ),
                ),
            )
            return (inv_cs6 / FT(3)) * s
        else
            s2 = @_fma(
                a122,
                hermite3(lat, i, 1, 2, 2),
                @_fma(
                    a133,
                    hermite3(lat, i, 1, 3, 3),
                    @_fma(
                        a211,
                        hermite3(lat, i, 2, 1, 1),
                        @_fma(
                            a233,
                            hermite3(lat, i, 2, 3, 3),
                            @_fma(a311, hermite3(lat, i, 3, 1, 1), a322 * hermite3(lat, i, 3, 2, 2)),
                        ),
                    ),
                ),
            )
            a123 = u1 * u2 * u3
            return @_fma(inv_cs6, a123 * hermite3(lat, i, 1, 2, 3), FT(0.5) * inv_cs6 * s2)
        end
    end
end

"""
    hermite3_hrr_term(lat::VelocitySet{D, Q, FT}, i::Int, u::SVector{C, FT},
                      a1::SMatrix{D, D, FT}) -> FT

Evaluate the recursive 3rd-order Hermite off-equilibrium contraction (without `w_i`) from
velocity `u` and symmetric 2nd-order off-equilibrium tensor `a1`.
"""
@inline function hermite3_hrr_term(
        lat::VelocitySet{D, Q, FT}, i::Int, u::SVector{C, FT}, a1::SMatrix{D, D, FT}
    ) where {D, Q, C, FT <: AbstractFloat}
    inv_cs6 = lat.inv_cs4 * lat.inv_cs2
    if D == 1
        return zero(FT)
    elseif D == 2
        @inbounds begin
            u1, u2 = u[1], u[2]
            a122 = @_fma(FT(2), u2 * a1[1, 2], u1 * a1[2, 2])
            a211 = @_fma(FT(2), u1 * a1[2, 1], u2 * a1[1, 1])
        end
        return FT(0.5) * inv_cs6 * (
            @_fma(a122, hermite3(lat, i, 1, 2, 2), a211 * hermite3(lat, i, 2, 1, 1))
        )
    else
        @inbounds begin
            u1, u2, u3 = u[1], u[2], u[3]
            a122 = @_fma(FT(2), u2 * a1[1, 2], u1 * a1[2, 2])
            a133 = @_fma(FT(2), u3 * a1[1, 3], u1 * a1[3, 3])
            a211 = @_fma(FT(2), u1 * a1[2, 1], u2 * a1[1, 1])
            a233 = @_fma(FT(2), u3 * a1[2, 3], u2 * a1[3, 3])
            a311 = @_fma(FT(2), u1 * a1[3, 1], u3 * a1[1, 1])
            a322 = @_fma(FT(2), u2 * a1[3, 2], u3 * a1[2, 2])
        end
        if Q == 19
            s = @_fma(
                @_fma(FT(2), a122, a133),
                hermite3(lat, i, 1, 2, 2),
                @_fma(
                    @_fma(FT(2), a133, a122),
                    hermite3(lat, i, 1, 3, 3),
                    @_fma(
                        @_fma(FT(2), a211, a233),
                        hermite3(lat, i, 2, 1, 1),
                        @_fma(
                            @_fma(FT(2), a233, a211),
                            hermite3(lat, i, 2, 3, 3),
                            @_fma(
                                @_fma(FT(2), a311, a322),
                                hermite3(lat, i, 3, 1, 1),
                                @_fma(FT(2), a322, a311) * hermite3(lat, i, 3, 2, 2),
                            ),
                        ),
                    ),
                ),
            )
            return (inv_cs6 / FT(3)) * s
        else
            s2 = @_fma(
                a122,
                hermite3(lat, i, 1, 2, 2),
                @_fma(
                    a133,
                    hermite3(lat, i, 1, 3, 3),
                    @_fma(
                        a211,
                        hermite3(lat, i, 2, 1, 1),
                        @_fma(
                            a233,
                            hermite3(lat, i, 2, 3, 3),
                            @_fma(a311, hermite3(lat, i, 3, 1, 1), a322 * hermite3(lat, i, 3, 2, 2)),
                        ),
                    ),
                ),
            )
            @inbounds a123 = @_fma(u1, a1[2, 3], @_fma(u2, a1[1, 3], u3 * a1[1, 2]))
            return @_fma(inv_cs6, a123 * hermite3(lat, i, 1, 2, 3), FT(0.5) * inv_cs6 * s2)
        end
    end
end

"""
    equilibrium_hydro(lat::VelocitySet{D, Q, FT}, i::Int, rho::FT, u::SVector{C, FT},
                      pi_dev::SMatrix{D, D, FT}, ::Val{ThirdOrder}) -> FT

Evaluate the discrete fluid equilibrium `f_i^{eq}` for velocity index `i`.
"""
@inline function equilibrium_hydro(
        lat::VelocitySet{D, Q, FT},
        i::Int,
        rho::FT,
        u::SVector{C, FT},
        pi_dev::SMatrix{D, D, FT},
        ::Val{ThirdOrder},
    ) where {D, Q, C, FT <: AbstractFloat, ThirdOrder}
    cs2 = lat.cs2
    inv_cs2 = lat.inv_cs2
    inv_cs4 = lat.inv_cs4

    c_dot_u = zero(FT)
    h2_contraction = zero(FT)
    @inbounds for α in 1:D
        cα = FT(lat.c[α, i])
        c_dot_u = @_fma(cα, u[α], c_dot_u)
        for β in 1:D
            cβ = FT(lat.c[β, i])
            h2 = @_fma(cα, cβ, α == β ? -cs2 : zero(FT))
            h2_contraction = @_fma(pi_dev[α, β], h2, h2_contraction)
        end
    end

    val = @_fma(
        rho * inv_cs2,
        c_dot_u,
        @_fma(FT(0.5) * inv_cs4, h2_contraction, rho),
    )

    if ThirdOrder && D > 1
        val = @_fma(rho, hermite3_equilibrium_term(lat, i, u), val)
    end

    @inbounds return lat.w[i] * val
end

"""
    compute_transverse_flux(rho, u_a, u, B_a, B, B0_a, B0, inv_mu0, ::Val{D}, ::Val{HasMHD}, ::Val{SplitB0}) -> SVector{D, FT}

Compute the in-plane flux `ρ u_a u_β - (1/μ₀) (B B)_aβ` for out-of-plane momentum
component `a > D` (cancelling the static `B0_a B0_β` self-stress when `SplitB0 == true`).
"""
@inline function compute_transverse_flux(
        rho::FT,
        u_a::FT,
        u::SVector{C, FT},
        B_a::FT,
        B::SVector{C, FT},
        B0_a::FT,
        B0::SVector{C, FT},
        inv_mu0::FT,
        ::Val{D},
        ::Val{HasMHD},
        ::Val{SplitB0},
    ) where {D, C, FT <: AbstractFloat, HasMHD, SplitB0}
    return SVector{D, FT}(
        ntuple(
            (
                @inline function (β)

                    return @inbounds begin
                        adv = rho * u_a * u[β]
                        if HasMHD
                            if SplitB0
                                bb = @_fma(B0_a, B[β], @_fma(B_a, B0[β], B_a * B[β]))
                                adv - inv_mu0 * bb
                            else
                                adv - inv_mu0 * B_a * B[β]
                            end
                        else
                            adv
                        end
                    end

                end
            ), Val(D)
        ),
    )
end

"""
    equilibrium_transverse(lat_t::VelocitySet{D, Qt, FT}, k::Int, rho_ua::FT, flux_a::SVector{D, FT}) -> FT

Evaluate equilibrium scalar distribution `ϕ_{a,k}^{eq}` for out-of-plane velocity component `a > D`.
"""
@inline function equilibrium_transverse(
        lat_t::VelocitySet{D, Qt, FT},
        k::Int,
        rho_ua::FT,
        flux_a::SVector{D, FT},
    ) where {D, Qt, FT <: AbstractFloat}
    c_dot_f = zero(FT)
    @inbounds for β in 1:D
        c_dot_f = @_fma(FT(lat_t.c[β, k]), flux_a[β], c_dot_f)
    end
    @inbounds return lat_t.w[k] * @_fma(lat_t.inv_cs2, c_dot_f, rho_ua)
end

"""
    equilibrium_magnetic(lat_m::VelocitySet{D, Qm, FT}, k::Int, u::SVector{C, FT},
                         B_evol::SVector{C, FT}, B_tot::SVector{C, FT}) -> SVector{C, FT}

Evaluate Dellar (2002) vector magnetic equilibrium `g_k^{eq}` for discrete velocity index `k`.
When background field splitting is active, `B_evol = B₁` and `B_tot = B₀ + B₁`.
"""
@inline function equilibrium_magnetic(
        lat_m::VelocitySet{D, Qm, FT},
        k::Int,
        u::SVector{C, FT},
        B_evol::SVector{C, FT},
        B_tot::SVector{C, FT},
        U0_ft::SVector{NU, FT} = zero(SVector{D, FT}),
    ) where {D, Qm, C, NU, FT <: AbstractFloat}
    w_k = @inbounds lat_m.w[k]
    inv_cs2 = lat_m.inv_cs2
    return SVector{C, FT}(
        ntuple(
            (
                @inline function (α)

                    u0_α = α <= NU ? @inbounds(U0_ft[α]) : zero(FT)
                    u_lab_α = @inbounds u[α] + u0_α
                    flux = zero(FT)
                    @inbounds for β in 1:D
                        u0_β = β <= NU ? U0_ft[β] : zero(FT)
                        u_lab_β = u[β] + u0_β
                        λ_βα = @_fma(u_lab_β, B_tot[α], -B_tot[β] * u_lab_α)
                        if u0_β != zero(FT)
                            λ_βα -= u0_β * B_evol[α]
                        end
                        flux = @_fma(FT(lat_m.c[β, k]), λ_βα, flux)
                    end
                    return @inbounds w_k * @_fma(inv_cs2, flux, B_evol[α])

                end
            ), Val(C)
        ),
    )
end

"""
    hermite3_compressible_equilibrium_term(lat::VelocitySet{D, Q, FT}, i::Int,
                                           rho::FT, u::SVector{C, FT}, p::FT) -> FT

Evaluate the compressible 3rd-order Hermite off-diagonal equilibrium contraction
(without `w_i`) incorporating non-isothermal pressure `p != rho * cs2` so that
`sum_i c_{iα} c_{iβ}^2 f_i^{eq} = ρ u_α u_β^2 + p u_α` for `α != β`.
"""
@inline function hermite3_compressible_equilibrium_term(
        lat::VelocitySet{D, Q, FT}, i::Int, rho::FT, u::SVector{C, FT}, p::FT
    ) where {D, Q, C, FT <: AbstractFloat}
    inv_cs6 = lat.inv_cs4 * lat.inv_cs2
    p_dev = p - rho * lat.cs2
    if D == 1
        return zero(FT)
    elseif D == 2
        @inbounds u1, u2 = u[1], u[2]
        a122 = @_fma(rho * u1, u2 * u2, p_dev * u1)
        a211 = @_fma(rho * u2, u1 * u1, p_dev * u2)
        return FT(0.5) * inv_cs6 * (
            @_fma(a122, hermite3(lat, i, 1, 2, 2), a211 * hermite3(lat, i, 2, 1, 1))
        )
    else
        @inbounds u1, u2, u3 = u[1], u[2], u[3]
        a122 = @_fma(rho * u1, u2 * u2, p_dev * u1)
        a133 = @_fma(rho * u1, u3 * u3, p_dev * u1)
        a211 = @_fma(rho * u2, u1 * u1, p_dev * u2)
        a233 = @_fma(rho * u2, u3 * u3, p_dev * u2)
        a311 = @_fma(rho * u3, u1 * u1, p_dev * u3)
        a322 = @_fma(rho * u3, u2 * u2, p_dev * u3)
        if Q == 19
            s = @_fma(
                @_fma(FT(2), a122, a133),
                hermite3(lat, i, 1, 2, 2),
                @_fma(
                    @_fma(FT(2), a133, a122),
                    hermite3(lat, i, 1, 3, 3),
                    @_fma(
                        @_fma(FT(2), a211, a233),
                        hermite3(lat, i, 2, 1, 1),
                        @_fma(
                            @_fma(FT(2), a233, a211),
                            hermite3(lat, i, 2, 3, 3),
                            @_fma(
                                @_fma(FT(2), a311, a322),
                                hermite3(lat, i, 3, 1, 1),
                                @_fma(FT(2), a322, a311) * hermite3(lat, i, 3, 2, 2),
                            ),
                        ),
                    ),
                ),
            )
            return (inv_cs6 / FT(3)) * s
        else
            s2 = @_fma(
                a122,
                hermite3(lat, i, 1, 2, 2),
                @_fma(
                    a133,
                    hermite3(lat, i, 1, 3, 3),
                    @_fma(
                        a211,
                        hermite3(lat, i, 2, 1, 1),
                        @_fma(
                            a233,
                            hermite3(lat, i, 2, 3, 3),
                            @_fma(a311, hermite3(lat, i, 3, 1, 1), a322 * hermite3(lat, i, 3, 2, 2)),
                        ),
                    ),
                ),
            )
            a123 = rho * u1 * u2 * u3
            return @_fma(inv_cs6, a123 * hermite3(lat, i, 1, 2, 3), FT(0.5) * inv_cs6 * s2)
        end
    end
end

"""
    compute_energy_flux_and_tensor(E_tot_tilde, rho, u_tilde, p, B_evol, [B0,] inv_mu0,
                                   cs2, ::Val{D}, ::Val{HasMHD}, [::Val{SplitB0}]) -> (q_E, R_E_dev)

Compute conservative total-energy flux `q_E^{(0)}` (in-plane `SVector{D, FT}`) and the
deviatoric second-order energy flux tensor `R_E^{(0)} - cs2 * E_tot * I` (`SMatrix{D, D, FT}`)
including ideal-gas enthalpy and conservative MHD Poynting flux. When `SplitB0 == true`,
uses Tanaka (1994) strictly positive perturbation energy `E_1` splitting around force-free `B_0`.
"""
@inline function compute_energy_flux_and_tensor(
        E_tot_tilde::FT,
        rho::FT,
        u_tilde::SVector{C, FT},
        p::FT,
        B_evol::SVector{C, FT},
        B0::SVector{C, FT},
        inv_mu0::FT,
        cs2::FT,
        ::Val{D},
        ::Val{HasMHD},
        ::Val{SplitB0},
    ) where {D, C, FT <: AbstractFloat, HasMHD, SplitB0}
    e_mag = if HasMHD
        b_sq = zero(FT)
        @inbounds for a in 1:C
            b_sq = @_fma(B_evol[a], B_evol[a], b_sq)
        end
        FT(0.5) * inv_mu0 * b_sq
    else
        zero(FT)
    end
    b0_dot_b1 = if HasMHD && SplitB0
        s = zero(FT)
        @inbounds for a in 1:C
            s = @_fma(B0[a], B_evol[a], s)
        end
        s
    else
        zero(FT)
    end
    H_flux = E_tot_tilde + p + e_mag + (HasMHD && SplitB0 ? inv_mu0 * b0_dot_b1 : zero(FT))
    u_dot_B = if HasMHD
        s = zero(FT)
        @inbounds for a in 1:C
            s = @_fma(u_tilde[a], B_evol[a], s)
        end
        s
    else
        zero(FT)
    end

    q_E = SVector{D, FT}(
        ntuple(
            (
                @inline function (α)

                    return @inbounds begin
                        val = H_flux * u_tilde[α]
                        if HasMHD
                            b_poynt = SplitB0 ? (B_evol[α] + B0[α]) : B_evol[α]
                            val - inv_mu0 * u_dot_B * b_poynt
                        else
                            val
                        end
                    end

                end
            ), Val(D)
        ),
    )

    p_over_rho = p / rho
    R_E_dev = SMatrix{D, D, FT, D * D}(
        ntuple(
            (
                @inline function (idx)

                    α = mod1(idx, D)
                    β = fld1(idx, D)
                    return @inbounds begin
                        val = FT(0.5) * (q_E[α] * u_tilde[β] + q_E[β] * u_tilde[α]) + p * u_tilde[α] * u_tilde[β]
                        if α == β
                            val += p_over_rho * H_flux - cs2 * E_tot_tilde
                        end
                        if HasMHD
                            if SplitB0
                                bb = @_fma(B0[α], B_evol[β], @_fma(B_evol[α], B0[β], B_evol[α] * B_evol[β]))
                                val -= p_over_rho * inv_mu0 * bb
                            else
                                val -= p_over_rho * inv_mu0 * B_evol[α] * B_evol[β]
                            end
                        end
                        val
                    end

                end
            ), Val(D * D)
        ),
    )
    return q_E, R_E_dev
end

@inline function compute_energy_flux_and_tensor(
        E_tot_tilde::FT,
        rho::FT,
        u_tilde::SVector{C, FT},
        p::FT,
        B_tot::SVector{C, FT},
        inv_mu0::FT,
        cs2::FT,
        vd::Val{D},
        vmhd::Val{HasMHD},
    ) where {D, C, FT <: AbstractFloat, HasMHD}
    return compute_energy_flux_and_tensor(
        E_tot_tilde, rho, u_tilde, p, B_tot, zero(SVector{C, FT}), inv_mu0, cs2, vd, vmhd, Val(false),
    )
end

"""
    equilibrium_energy(lat, i, E_tot_tilde, q_E, R_E_dev) -> FT

Evaluate the discrete 2nd-order Hermite equilibrium `h_i^{eq}` for total energy `E_tot_tilde`.
"""
@inline function equilibrium_energy(
        lat::VelocitySet{D, Q, FT},
        i::Int,
        E_tot_tilde::FT,
        q_E::SVector{D, FT},
        R_E_dev::SMatrix{D, D, FT},
    ) where {D, Q, FT <: AbstractFloat}
    cs2 = lat.cs2
    inv_cs2 = lat.inv_cs2
    inv_cs4 = lat.inv_cs4
    c_dot_q = zero(FT)
    h2_sum = zero(FT)
    @inbounds for α in 1:D
        cα = FT(lat.c[α, i])
        c_dot_q = @_fma(cα, q_E[α], c_dot_q)
        for β in 1:D
            cβ = FT(lat.c[β, i])
            h2 = @_fma(cα, cβ, α == β ? -cs2 : zero(FT))
            h2_sum = @_fma(R_E_dev[α, β], h2, h2_sum)
        end
    end
    val = @_fma(inv_cs2, c_dot_q, @_fma(FT(0.5) * inv_cs4, h2_sum, E_tot_tilde))
    @inbounds return lat.w[i] * val
end

@inline function _svec_dot(a::SVector{C, FT}, b::SVector{C, FT}) where {C, FT <: AbstractFloat}
    acc = zero(FT)
    @inbounds for i in 1:C
        acc = @_fma(a[i], b[i], acc)
    end
    return acc
end

"""
    boris_momentum(rho, u, B_tot, inv_mu0, boris_inv_cA2) -> SVector{C, FT}

Compute the conservative semi-relativistic Boris momentum
`m_B = (rho + alpha * |B_tot|^2) * u - alpha * (B_tot ⋅ u) * B_tot`
where `alpha = inv_mu0 * boris_inv_cA2`. Reducible cleanly to `rho * u` when `boris_inv_cA2 == 0`.
"""
@inline function boris_momentum(
        rho::FT,
        u::SVector{C, FT},
        B_tot::SVector{C, FT},
        inv_mu0::FT,
        boris_inv_cA2::FT,
    ) where {C, FT <: AbstractFloat}
    if boris_inv_cA2 <= zero(FT) || inv_mu0 <= zero(FT)
        return rho * u
    end
    alpha = inv_mu0 * boris_inv_cA2
    b_sq = _svec_dot(B_tot, B_tot)
    b_dot_u = _svec_dot(B_tot, u)
    return (rho + alpha * b_sq) * u - (alpha * b_dot_u) * B_tot
end

"""
    boris_velocity(rho, m_B, B_tot, inv_mu0, boris_inv_cA2) -> SVector{C, FT}

Recover physical velocity `u` from conservative Boris momentum `m_B` via the
exact closed-form Sherman–Morrison inverse, singularity-free even when `|B_tot| == 0`.
"""
@inline function boris_velocity(
        rho::FT,
        m_B::SVector{C, FT},
        B_tot::SVector{C, FT},
        inv_mu0::FT,
        boris_inv_cA2::FT,
    ) where {C, FT <: AbstractFloat}
    if boris_inv_cA2 <= zero(FT) || inv_mu0 <= zero(FT)
        return m_B / rho
    end
    alpha = inv_mu0 * boris_inv_cA2
    b_sq = _svec_dot(B_tot, B_tot)
    rho_eff = rho + alpha * b_sq
    b_dot_m = _svec_dot(B_tot, m_B)
    return (m_B + ((alpha / rho) * b_dot_m) * B_tot) / rho_eff
end

"""
    boris_project(rho, dm, B_tot, inv_mu0, boris_inv_cA2) -> SVector{C, FT}

Apply the semi-relativistic Boris inertial suppression tensor `rho * M_B^{-1}` to a
momentum increment `dm`, leaving components parallel to `B_tot` untouched (`factor = 1`)
and damping perpendicular components by `gamma_A^2 = 1 / (1 + v_A^2 / c_A^2)`.
"""
@inline function boris_project(
        rho::FT,
        dm::SVector{C, FT},
        B_tot::SVector{C, FT},
        inv_mu0::FT,
        boris_inv_cA2::FT,
    ) where {C, FT <: AbstractFloat}
    return rho * boris_velocity(rho, dm, B_tot, inv_mu0, boris_inv_cA2)
end

"""
    vectorial_total_energy(rho, u, p, B_pert, B_tot, gamma, inv_mu0, boris_inv_cA2, ::Val{HasMHD})

Compute the conservative Hydro/MHD total energy density (using perturbation magnetic energy
when `B_pert == B_1` under `B_0` splitting).
"""
@inline function vectorial_total_energy(
        rho::FT,
        u::SVector{C, FT},
        p::FT,
        B_pert::SVector{C, FT},
        B_tot::SVector{C, FT},
        gamma::FT,
        inv_mu0::FT,
        boris_inv_cA2::FT,
        ::Val{HasMHD},
    ) where {C, FT <: AbstractFloat, HasMHD}
    kin_e = FT(0.5) * rho * _svec_dot(u, u)
    mag_e = HasMHD ? FT(0.5) * inv_mu0 * _svec_dot(B_pert, B_pert) : zero(FT)
    return kin_e + p / (gamma - one(FT)) + mag_e
end

"""
    vectorial_state_and_flux(
        rho, u, p, B_pert, B0, gamma, inv_mu0, boris_inv_cA2, U0,
        ::Val{D}, ::Val{HasMHD}, ::Val{SplitB0}
    ) -> (U::SVector{C+2, FT}, F::SMatrix{D, C+2, FT})

Build the conservative state vector `U = (rho, rho * u..., E_tot)` and Galilean-shifted
inviscid Hydro/MHD flux tensor `F[β, m]` (`β ∈ 1:D`, `m ∈ 1:C+2`) for the Jin–Xin / Bouchut
vectorial lattice-Boltzmann formulation. Under `SplitB0`, momentum flux uses the exact
perturbation Maxwell stress (vanishing identically at equilibrium `u = 0, B_pert = 0` in
any curl-free static `B0`), and energy flux uses the Tanaka perturbation Poynting flux.
"""
@inline function vectorial_state_and_flux(
        rho::FT,
        u::SVector{C, FT},
        p::FT,
        B_pert::SVector{C, FT},
        B0::SVector{C, FT},
        gamma::FT,
        inv_mu0::FT,
        boris_inv_cA2::FT,
        U0::SVector{D, Int},
        ::Val{D},
        ::Val{HasMHD},
        ::Val{SplitB0},
    ) where {D, C, FT <: AbstractFloat, HasMHD, SplitB0}
    B_tot = (HasMHD && SplitB0) ? (B_pert + B0) : B_pert
    m_vec = rho * u
    kin_e = FT(0.5) * rho * _svec_dot(u, u)
    mag_e = HasMHD ? FT(0.5) * inv_mu0 * _svec_dot(B_pert, B_pert) : zero(FT)
    E_tot = kin_e + p / (gamma - one(FT)) + mag_e
    H_hydro = kin_e + (gamma / (gamma - one(FT))) * p

    p_mag_pert = if !HasMHD
        zero(FT)
    elseif SplitB0
        inv_mu0 * (_svec_dot(B0, B_pert) + FT(0.5) * _svec_dot(B_pert, B_pert))
    else
        FT(0.5) * inv_mu0 * _svec_dot(B_pert, B_pert)
    end
    Btot_dot_Bpert = HasMHD ? _svec_dot(B_tot, B_pert) : zero(FT)
    u_dot_Bpert = HasMHD ? _svec_dot(u, B_pert) : zero(FT)

    U = SVector{C + 2, FT}(
        ntuple(
            @inline(
                m -> begin
                    if m == 1
                        rho
                    elseif m <= C + 1
                        m_vec[m - 1]
                    else
                        E_tot
                    end
                end
            ), Val(C + 2)
        ),
    )

    F = SMatrix{D, C + 2, FT}(
        ntuple(
            @inline(
                idx -> begin
                    β = ((idx - 1) % D) + 1
                    m = ((idx - 1) ÷ D) + 1
                    f_lab = if m == 1
                        rho * u[β]
                    elseif m <= C + 1
                        a = m - 1
                        mom_fl = rho * u[a] * u[β] + (a == β ? p : zero(FT))
                        if HasMHD
                            max_cross = if SplitB0
                                B0[a] * B_pert[β] + B_pert[a] * B0[β] + B_pert[a] * B_pert[β]
                            else
                                B_pert[a] * B_pert[β]
                            end
                            mom_fl + (a == β ? p_mag_pert : zero(FT)) - inv_mu0 * max_cross
                        else
                            mom_fl
                        end
                    else
                        e_fl = H_hydro * u[β]
                        if HasMHD
                            e_fl + inv_mu0 * (Btot_dot_Bpert * u[β] - u_dot_Bpert * B_tot[β])
                        else
                            e_fl
                        end
                    end
                    f_lab - FT(U0[β]) * U[m]
                end
            ), Val(D * (C + 2))
        ),
    )
    return U, F
end

"""
    equilibrium_vectorial(lat::VelocitySet{D, Q, FT}, i::Int, m::Int, U, F) -> FT

Evaluate the Jin–Xin / Bouchut linear vectorial equilibrium population
`w_i * (U[m] + inv_cs2 * sum_β c_{β,i} * F[β, m])` for velocity direction `i`
and conserved component `m ∈ 1:C+2`.
"""
@inline function equilibrium_vectorial(
        lat::VelocitySet{D, Q, FT},
        i::Int,
        m::Int,
        U::SVector{M, FT},
        F::SMatrix{D, M, FT},
    ) where {D, Q, M, FT <: AbstractFloat}
    flux_proj = zero(FT)
    @inbounds for β in 1:D
        flux_proj = @_fma(FT(lat.c[β, i]), F[β, m], flux_proj)
    end
    @inbounds return lat.w[i] * @_fma(lat.inv_cs2, flux_proj, U[m])
end

"""
    compute_hall_drift(grad_B::SMatrix{D, C, FT}, rho::FT, hall_di::FT, inv_mu0::FT) -> SVector{C, FT}

Compute the Hall electron-ion drift velocity `u_Hall = -(d_i / ρ) J = -(d_i / (μ₀ ρ)) (∇ × B₁)`
from the spatial gradient matrix `grad_B[β, α] = ∂_β B_{1,α}` in lattice units.
Returns zero when `hall_di <= 0` or `C < 3`.
"""
@inline function compute_hall_drift(
        grad_B::SMatrix{D, C, FT},
        rho::FT,
        hall_di::FT,
        inv_mu0::FT,
    ) where {D, C, FT <: AbstractFloat}
    if !(hall_di > zero(FT)) || C < 3
        return zero(SVector{C, FT})
    end
    scale = -(hall_di * inv_mu0) / rho
    @inbounds if D == 1
        return SVector{C, FT}(zero(FT), -scale * grad_B[1, 3], scale * grad_B[1, 2])
    elseif D == 2
        return SVector{C, FT}(
            scale * grad_B[2, 3],
            -scale * grad_B[1, 3],
            scale * (grad_B[1, 2] - grad_B[2, 1]),
        )
    else
        return SVector{C, FT}(
            scale * (grad_B[2, 3] - grad_B[3, 2]),
            scale * (grad_B[3, 1] - grad_B[1, 3]),
            scale * (grad_B[1, 2] - grad_B[2, 1]),
        )
    end
end

"""
    compute_hall_poynting_flux(u_hall, B_evol, B_tot, inv_mu0, ::Val{D}) -> SVector{D, FT}

Compute the conservative Hall Poynting energy flux
`S_Hall = (1/μ₀) [ (B_tot ⋅ B₁) u_Hall - (u_Hall ⋅ B₁) B_tot ]`
associated with the Hall electric field `E_Hall = -u_Hall × B_tot = (d_i / ρ) J × B_tot`.
"""
@inline function compute_hall_poynting_flux(
        u_hall::SVector{C, FT},
        B_evol::SVector{C, FT},
        B_tot::SVector{C, FT},
        inv_mu0::FT,
        ::Val{D},
    ) where {D, C, FT <: AbstractFloat}
    btot_dot_b1 = zero(FT)
    uh_dot_b1 = zero(FT)
    @inbounds for a in 1:C
        btot_dot_b1 = @_fma(B_tot[a], B_evol[a], btot_dot_b1)
        uh_dot_b1 = @_fma(u_hall[a], B_evol[a], uh_dot_b1)
    end
    @inbounds if D == 1
        return SVector{1, FT}(inv_mu0 * @_fma(btot_dot_b1, u_hall[1], -uh_dot_b1 * B_tot[1]))
    elseif D == 2
        return SVector{2, FT}(
            inv_mu0 * @_fma(btot_dot_b1, u_hall[1], -uh_dot_b1 * B_tot[1]),
            inv_mu0 * @_fma(btot_dot_b1, u_hall[2], -uh_dot_b1 * B_tot[2]),
        )
    else
        return SVector{3, FT}(
            inv_mu0 * @_fma(btot_dot_b1, u_hall[1], -uh_dot_b1 * B_tot[1]),
            inv_mu0 * @_fma(btot_dot_b1, u_hall[2], -uh_dot_b1 * B_tot[2]),
            inv_mu0 * @_fma(btot_dot_b1, u_hall[3], -uh_dot_b1 * B_tot[3]),
        )
    end
end

end # module Equilibrium
