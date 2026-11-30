module LingXiaoLBMExosphereExt

using Exosphere: Exosphere
using LingXiaoLBM: LingXiaoLBM
using StaticArrays: SVector

@inline function LingXiaoLBM.Forcing.eval_source(
        src::LingXiaoLBM.Forcing.ExosphereMassLoading,
        ::CartesianIndex{D},
        x::SVector{D, FT},
        rho::FT,
        u::SVector{C, FT},
        p::FT,
        B::SVector{C, FT},
        t::FT,
        ::Val{C},
        ::Type{FT},
    ) where {D, C, FT <: AbstractFloat}
    _ = B
    x3 = SVector{3, Float64}(
        Float64(x[1]),
        D >= 2 ? Float64(x[2]) : 0.0,
        D == 3 ? Float64(x[3]) : 0.0,
    )
    rho_phys = max(Float64(rho) * Float64(src.rho_scale), 0.0)
    n_phys = rho_phys / Float64(src.m_ion)
    u3_phys = SVector{3, Float64}(
        Float64(u[1]) * Float64(src.u_scale),
        C >= 2 ? Float64(u[2]) * Float64(src.u_scale) : 0.0,
        C >= 3 ? Float64(u[3]) * Float64(src.u_scale) : 0.0,
    )
    p_phys = max(Float64(p) * Float64(src.E_scale), 0.0)
    T_phys = n_phys > 0.0 ? p_phys / (n_phys * Float64(src.kB)) : 0.0
    m_i = Float64(src.m_ion)
    plasma = Exosphere.PlasmaState(n_phys, u3_phys, T_phys, m_i)

    ms = Exosphere.couple_point!(
        src.model, x3, src.channels, plasma;
        x = x3, t = Float64(t), species = src.species, kB = Float64(src.kB),
    )

    dt_f = Float64(src.dt_scale) * Float64(src.scale)
    inv_rho_s = 1.0 / Float64(src.rho_scale)
    inv_mom_s = inv_rho_s / Float64(src.u_scale)
    inv_E_s = 1.0 / Float64(src.E_scale)
    m_src = Float64(Exosphere.species_mass(src.model, src.species))

    s_rho = FT((m_src * Float64(ms.dn)) * dt_f * inv_rho_s)
    s_mom = SVector{C, FT}(ntuple(a -> FT(ms.dmom[a] * dt_f * inv_mom_s), Val(C)))
    s_E = FT(ms.dE * dt_f * inv_E_s)
    return (s_rho, s_mom, s_E)
end

end # module LingXiaoLBMExosphereExt
