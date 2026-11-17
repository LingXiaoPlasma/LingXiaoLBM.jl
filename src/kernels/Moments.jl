module Moments

using StaticArrays: SVector
using ..Lattices: VelocitySet
using ..Forcing: AbstractForcing, has_forcing
using ..TimerUtils: @_fma

export extract_hydro_moments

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

end # module Moments
