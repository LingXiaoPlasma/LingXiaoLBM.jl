module Distributions

using Adapt: Adapt
using KernelAbstractions: KernelAbstractions
using ..Grids: UniformGrid
using ..Lattices: VelocitySet

export PopulationBuffer,
    MagneticPopulationBuffer,
    MacroscopicFields,
    StateBundle,
    active_src,
    active_dst,
    allocate_population_buffer,
    allocate_magnetic_buffer,
    allocate_macroscopic_fields,
    allocate_state_bundle

"""
    PopulationBuffer{D, Q, FT<:AbstractFloat, Arr<:AbstractArray{FT}}

Double-buffered SoA population array of shape `(N_tot..., Q)` where spatial `x` is
stride-1. Keeping `a` and `b` immutable makes the struct `isbits`-friendly under
`Adapt` while `parity::Bool` selects `(src, dst)` at zero runtime cost.
"""
struct PopulationBuffer{D, Q, FT <: AbstractFloat, Arr <: AbstractArray{FT}}
    a::Arr
    b::Arr
end

function Adapt.adapt_structure(to, buf::PopulationBuffer{D, Q, FT}) where {D, Q, FT}
    a = Adapt.adapt(to, buf.a)
    b = Adapt.adapt(to, buf.b)
    return PopulationBuffer{D, Q, FT, typeof(a)}(a, b)
end

"""
    active_src(buf, parity::Bool)

Return the read-source array of a double-buffered population or magnetic buffer (`buf.b`
when `parity == true`, `buf.a` otherwise).
"""
@inline active_src(buf::PopulationBuffer, parity::Bool) = parity ? buf.b : buf.a

"""
    active_dst(buf, parity::Bool)

Return the write-destination array of a double-buffered population or magnetic buffer
(`buf.a` when `parity == true`, `buf.b` otherwise).
"""
@inline active_dst(buf::PopulationBuffer, parity::Bool) = parity ? buf.a : buf.b

"""
    MagneticPopulationBuffer{D, Qm, C_mag, FT<:AbstractFloat, Arr<:AbstractArray{FT}}

Double-buffered SoA vector magnetic population array of shape `(N_tot..., Qm, C_mag)`.
"""
struct MagneticPopulationBuffer{D, Qm, C_mag, FT <: AbstractFloat, Arr <: AbstractArray{FT}}
    a::Arr
    b::Arr
end

function Adapt.adapt_structure(
        to, buf::MagneticPopulationBuffer{D, Qm, C_mag, FT}
    ) where {D, Qm, C_mag, FT}
    a = Adapt.adapt(to, buf.a)
    b = Adapt.adapt(to, buf.b)
    return MagneticPopulationBuffer{D, Qm, C_mag, FT, typeof(a)}(a, b)
end

@inline active_src(buf::MagneticPopulationBuffer, parity::Bool) = parity ? buf.b : buf.a
@inline active_dst(buf::MagneticPopulationBuffer, parity::Bool) = parity ? buf.a : buf.b

"""
    MacroscopicFields{D, C, FT<:AbstractFloat, SArr, VArr}

Macroscopic fluid and electromagnetic fields stored in SoA layout `(N_tot...)` and
`(N_tot..., C)` in lattice units (`dx_lat = 1, dt_lat = 1`). Unused fields (such as
`T`, `E_tot`, `B`, `B0`, `psi`, `shock_sensor` in isothermal hydro) are zero-length arrays.
"""
struct MacroscopicFields{D, C, FT <: AbstractFloat, SArr <: AbstractArray{FT}, VArr <: AbstractArray{FT}}
    rho::SArr
    u::VArr
    p::SArr
    T::SArr
    E_tot::SArr
    B::VArr
    B0::VArr
    psi::SArr
    shock_sensor::SArr
end

function Adapt.adapt_structure(to, fld::MacroscopicFields{D, C, FT}) where {D, C, FT}
    rho = Adapt.adapt(to, fld.rho)
    u = Adapt.adapt(to, fld.u)
    p = Adapt.adapt(to, fld.p)
    T = Adapt.adapt(to, fld.T)
    E_tot = Adapt.adapt(to, fld.E_tot)
    B = Adapt.adapt(to, fld.B)
    B0 = Adapt.adapt(to, fld.B0)
    psi = Adapt.adapt(to, fld.psi)
    sensor = Adapt.adapt(to, fld.shock_sensor)
    return MacroscopicFields{D, C, FT, typeof(rho), typeof(u)}(
        rho, u, p, T, E_tot, B, B0, psi, sensor,
    )
end

"""
    StateBundle{D, C, FT<:AbstractFloat, FBuf, PhiBuf, HBuf, GBuf, Fields}

Unified container holding active distribution buffers (`f`, optional transverse `phi`,
optional total-energy `h`, optional vector magnetic `g`) and `MacroscopicFields`.
"""
struct StateBundle{D, C, FT <: AbstractFloat, FBuf, PhiBuf, HBuf, GBuf, Fields}
    f::FBuf
    phi::PhiBuf
    h::HBuf
    g::GBuf
    fields::Fields
end

function Adapt.adapt_structure(to, st::StateBundle{D, C, FT}) where {D, C, FT}
    f = Adapt.adapt(to, st.f)
    phi = st.phi === nothing ? nothing : Adapt.adapt(to, st.phi)
    h = st.h === nothing ? nothing : Adapt.adapt(to, st.h)
    g = st.g === nothing ? nothing : Adapt.adapt(to, st.g)
    fields = Adapt.adapt(to, st.fields)
    return StateBundle{D, C, FT, typeof(f), typeof(phi), typeof(h), typeof(g), typeof(fields)}(
        f, phi, h, g, fields,
    )
end

"""
    allocate_population_buffer(backend, grid::UniformGrid{D, FT}, lat::VelocitySet{D, Q, FT})

Allocate a double-buffered [`PopulationBuffer`](@ref) on `backend` with shape
`(grid.N_tot..., Q)`.
"""
function allocate_population_buffer(
        backend, grid::UniformGrid{D, FT}, ::VelocitySet{D, Q, FT}
    ) where {D, Q, FT}
    dims = (grid.N_tot..., Q)
    a = KernelAbstractions.zeros(backend, FT, dims...)
    b = KernelAbstractions.zeros(backend, FT, dims...)
    return PopulationBuffer{D, Q, FT, typeof(a)}(a, b)
end

"""
    allocate_magnetic_buffer(backend, grid::UniformGrid{D, FT}, lat_m::VelocitySet{D, Qm, FT}, ::Val{C_mag})

Allocate a double-buffered [`MagneticPopulationBuffer`](@ref) on `backend` with shape
`(grid.N_tot..., Qm, C_mag)`.
"""
function allocate_magnetic_buffer(
        backend, grid::UniformGrid{D, FT}, ::VelocitySet{D, Qm, FT}, ::Val{C_mag}
    ) where {D, Qm, FT, C_mag}
    dims = (grid.N_tot..., Qm, C_mag)
    a = KernelAbstractions.zeros(backend, FT, dims...)
    b = KernelAbstractions.zeros(backend, FT, dims...)
    return MagneticPopulationBuffer{D, Qm, C_mag, FT, typeof(a)}(a, b)
end

"""
    allocate_macroscopic_fields(backend, grid::UniformGrid{D, FT}, ::Val{C}; kwargs...)

Allocate a [`MacroscopicFields`](@ref) struct on `backend`, allocating optional fields
(`T`, `E_tot`, `B`, `B0`, `psi`, `sensor`) only when enabled and empty `0`-length sentinels
otherwise.
"""
function allocate_macroscopic_fields(
        backend,
        grid::UniformGrid{D, FT},
        ::Val{C};
        compressible::Bool = false,
        mhd::Bool = false,
        field_splitting::Bool = false,
        glm::Bool = false,
        shock_sensor::Bool = false,
    ) where {D, C, FT}
    1 <= D <= C <= 3 || throw(ArgumentError("Must satisfy 1 <= D <= C <= 3, got D=$D, C=$C"))
    rho = KernelAbstractions.zeros(backend, FT, grid.N_tot...)
    u = KernelAbstractions.zeros(backend, FT, grid.N_tot..., C)
    p = KernelAbstractions.zeros(backend, FT, grid.N_tot...)

    empty_s = KernelAbstractions.zeros(backend, FT, ntuple(_ -> 0, D)...)
    empty_v = KernelAbstractions.zeros(backend, FT, ntuple(_ -> 0, D)..., C)

    T = compressible ? KernelAbstractions.zeros(backend, FT, grid.N_tot...) : empty_s
    E_tot = compressible ? KernelAbstractions.zeros(backend, FT, grid.N_tot...) : empty_s
    B = mhd ? KernelAbstractions.zeros(backend, FT, grid.N_tot..., C) : empty_v
    B0 = (mhd && field_splitting) ? KernelAbstractions.zeros(backend, FT, grid.N_tot..., C) : empty_v
    psi = (mhd && glm) ? KernelAbstractions.zeros(backend, FT, grid.N_tot...) : empty_s
    sensor = shock_sensor ? KernelAbstractions.zeros(backend, FT, grid.N_tot...) : empty_s

    return MacroscopicFields{D, C, FT, typeof(rho), typeof(u)}(
        rho, u, p, T, E_tot, B, B0, psi, sensor
    )
end

"""
    allocate_state_bundle(backend, grid, lat_f, ::Val{C}; kwargs...)

Allocate the complete [`StateBundle`](@ref) (populations `f`, optional transverse `phi`,
total energy `h`, magnetic `g`, and macroscopic fields) on `backend`.
"""
function allocate_state_bundle(
        backend,
        grid::UniformGrid{D, FT},
        lat_f::VelocitySet{D, Q, FT},
        ::Val{C};
        lat_trans::Union{Nothing, VelocitySet{D}} = nothing,
        lat_m::Union{Nothing, VelocitySet{D}} = nothing,
        compressible::Bool = false,
        vectorial::Bool = false,
        mhd::Bool = false,
        field_splitting::Bool = false,
        glm::Bool = false,
        shock_sensor::Bool = false,
    ) where {D, Q, FT, C}
    1 <= D <= C <= 3 || throw(ArgumentError("Must satisfy 1 <= D <= C <= 3, got D=$D, C=$C"))

    is_vec = compressible && vectorial
    f_buf = is_vec ? allocate_magnetic_buffer(backend, grid, lat_f, Val(C + 2)) :
        allocate_population_buffer(backend, grid, lat_f)

    n_trans = C - D
    phi_buf = if !is_vec && n_trans > 0
        lat_t = lat_trans === nothing ? error("lat_trans required when C > D") : lat_trans
        ntuple(_ -> allocate_population_buffer(backend, grid, lat_t), n_trans)
    else
        nothing
    end

    h_buf = (compressible && !is_vec) ? allocate_population_buffer(backend, grid, lat_f) : nothing

    g_buf = if mhd
        lat_mag = lat_m === nothing ? error("lat_m required when mhd=true") : lat_m
        c_mag = glm ? C + 1 : C
        allocate_magnetic_buffer(backend, grid, lat_mag, Val(c_mag))
    else
        nothing
    end

    fields = allocate_macroscopic_fields(
        backend,
        grid,
        Val(C);
        compressible = compressible,
        mhd = mhd,
        field_splitting = field_splitting,
        glm = glm,
        shock_sensor = shock_sensor,
    )

    return StateBundle{
        D,
        C,
        FT,
        typeof(f_buf),
        typeof(phi_buf),
        typeof(h_buf),
        typeof(g_buf),
        typeof(fields),
    }(
        f_buf, phi_buf, h_buf, g_buf, fields
    )
end

end # module Distributions
