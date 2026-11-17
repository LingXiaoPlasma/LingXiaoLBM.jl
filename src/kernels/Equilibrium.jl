module Equilibrium

using StaticArrays: SMatrix, SVector
using ..Lattices: VelocitySet, hermite3
using ..TimerUtils: @_fma

export compute_stress_deviator, equilibrium_hydro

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
        inv_cs6 = inv_cs4 * inv_cs2
        h3_contraction = zero(FT)
        @inbounds for α in 1:D, β in 1:D, γ in 1:D
            if !(α == β && β == γ)
                h3_contraction = @_fma(
                    u[α] * u[β] * u[γ],
                    hermite3(lat, i, α, β, γ),
                    h3_contraction,
                )
            end
        end
        val = @_fma((rho / FT(6)) * inv_cs6, h3_contraction, val)
    end

    @inbounds return lat.w[i] * val
end

end # module Equilibrium
