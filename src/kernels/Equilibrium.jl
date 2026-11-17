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
    hermite3_hrr_term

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
        ntuple(Val(D * D)) do idx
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
            val
        end,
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
        ntuple(Val(D)) do β
            @inbounds begin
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
        end,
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
    ) where {D, Qm, C, FT <: AbstractFloat}
    w_k = @inbounds lat_m.w[k]
    inv_cs2 = lat_m.inv_cs2
    return SVector{C, FT}(
        ntuple(Val(C)) do α
            flux = zero(FT)
            @inbounds for β in 1:D
                λ_βα = @_fma(u[β], B_tot[α], -B_tot[β] * u[α])
                flux = @_fma(FT(lat_m.c[β, k]), λ_βα, flux)
            end
            @inbounds w_k * @_fma(inv_cs2, flux, B_evol[α])
        end,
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
        ntuple(Val(D)) do α
            @inbounds begin
                val = H_flux * u_tilde[α]
                if HasMHD
                    b_poynt = SplitB0 ? (B_evol[α] + B0[α]) : B_evol[α]
                    val - inv_mu0 * u_dot_B * b_poynt
                else
                    val
                end
            end
        end,
    )

    p_over_rho = p / rho
    R_E_dev = SMatrix{D, D, FT, D * D}(
        ntuple(Val(D * D)) do idx
            α = mod1(idx, D)
            β = fld1(idx, D)
            @inbounds begin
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
        end,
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

end # module Equilibrium
