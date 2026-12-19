module Ionosphere

export IonosphereCoupler,
    build_ionosphere_coupler,
    update_ionosphere!,
    reset_ionosphere!,
    cross_polar_cap_potential

function _iono_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoLBM.$fn` requires `IonosphereElectrodynamics` (`using IonosphereElectrodynamics`) to load `LingXiaoLBMIonosphereExt`.",
        ),
    )
end

"""
    IonosphereCoupler{FT, C, DevMat, S}

LBM adapter owning an `IonosphereElectrodynamics.IonosphereSolver` and pre-allocated
host/device staging buffers for zero-allocation 3D magnetosphere–ionosphere coupling.

Requires `using IonosphereElectrodynamics` to load `LingXiaoLBMIonosphereExt`.
"""
mutable struct IonosphereCoupler{
        FT <: AbstractFloat,
        C,
        DevMat <: AbstractMatrix{FT},
        S,
    }
    solver::S
    r_inner::FT
    r_sample::FT
    couple_every::Int
    u_max::FT

    d_Jr::DevMat

    h_links_f_wall_u::Matrix{FT}
    h_links_f_hydro_kind::Vector{Int}
    h_links_f_cut_pos::Matrix{FT}

    h_links_m_wall_u::Matrix{FT}
    h_links_m_hydro_kind::Vector{Int}
    h_links_m_cut_pos::Matrix{FT}

    h_smap_wall_u::Matrix{FT}
    h_smap_hydro_kind::Vector{Int}
    h_smap_pos::Matrix{FT}
end

# 3-parameter compatibility alias used by IO.jl
IonosphereCoupler{FT, C, DevMat}(args...) where {FT <: AbstractFloat, C, DevMat <: AbstractMatrix{FT}} =
    IonosphereCoupler{FT, C, DevMat, typeof(args[1])}(args...)

"""
    build_ionosphere_coupler(cfg, state, obstacles, backend; r_inner, dipole_moment, center) -> IonosphereCoupler

Construct an [`IonosphereCoupler`](@ref) wrapping an `IonosphereElectrodynamics.IonosphereSolver`
and pre-allocated staging buffers for 3D magnetosphere–ionosphere coupling.

Requires `using IonosphereElectrodynamics` to load `LingXiaoLBMIonosphereExt`.
"""
build_ionosphere_coupler(args...; kwargs...) = _iono_ext_missing("build_ionosphere_coupler")

"""
    update_ionosphere!(coupler, sim) -> IonosphereCoupler

Extract field-aligned currents from `sim`, solve the 2D spherical ionospheric potential
equation, and update the inner-boundary velocity staging buffers in `coupler`.

Requires `using IonosphereElectrodynamics` to load `LingXiaoLBMIonosphereExt`.
"""
update_ionosphere!(args...; kwargs...) = _iono_ext_missing("update_ionosphere!")

"""
    reset_ionosphere!(coupler) -> IonosphereCoupler

Reset the ionospheric potential solver state inside `coupler`.

Requires `using IonosphereElectrodynamics` to load `LingXiaoLBMIonosphereExt`.
"""
reset_ionosphere!(args...; kwargs...) = _iono_ext_missing("reset_ionosphere!")

"""
    cross_polar_cap_potential(coupler)

Return the northern and southern hemisphere cross-polar-cap potentials from `coupler`.

Requires `using IonosphereElectrodynamics` to load `LingXiaoLBMIonosphereExt`.
"""
cross_polar_cap_potential(args...; kwargs...) = _iono_ext_missing("cross_polar_cap_potential")

end # module Ionosphere
