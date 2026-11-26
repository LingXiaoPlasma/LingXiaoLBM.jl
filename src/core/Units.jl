module Units

using LingXiaoBase: AbstractPlasmaUnits

export LBMUnits,
    lbm_units_hydro,
    lbm_units_mhd,
    to_physical_velocity,
    to_lattice_velocity,
    to_physical_length,
    to_lattice_length,
    to_physical_time,
    to_lattice_time,
    to_physical_B,
    to_lattice_B,
    to_physical_pressure,
    to_lattice_pressure,
    relaxation_time_from_viscosity,
    viscosity_from_relaxation_time

"""
    LBMUnits{FT<:AbstractFloat} <: AbstractPlasmaUnits

Conversion scales and dimensionless-to-lattice parameter mapping between physical (or
dimensionless) simulation units and LBM lattice units (`dx_lat = 1, dt_lat = 1`).
"""
struct LBMUnits{FT <: AbstractFloat} <: AbstractPlasmaUnits
    L_phys::FT
    U_phys::FT
    rho_phys::FT
    B_phys::FT
    mu0_phys::FT
    dx::FT
    dt::FT
    c_lat::FT
    mu0_lat::FT
    u_lat::FT
    B_lat::FT
    nu_lat::FT
    eta_lat::FT
    tau_f::FT
    tau_g::FT
end

function LBMUnits(
        ;
        L_phys::Real = 1.0,
        U_phys::Real = 1.0,
        rho_phys::Real = 1.0,
        B_phys::Real = 0.0,
        mu0_phys::Real = 1.0,
        dx::Real = 1.0,
        dt::Real = 1.0,
        mu0_lat::Real = 1.0,
        u_lat::Real = 0.05,
        B_lat::Real = 0.0,
        nu_lat::Real = 0.01,
        eta_lat::Real = 0.01,
        tau_f::Real = 0.53,
        tau_g::Real = 0.53,
        FT::Type{<:AbstractFloat} = Float64,
    )
    tau_f > 0.5 || throw(ArgumentError("tau_f must be > 0.5 for positivity/stability, got $tau_f"))
    tau_g > 0.5 || throw(ArgumentError("tau_g must be > 0.5 for positivity/stability, got $tau_g"))
    dx > 0 || throw(ArgumentError("dx must be positive, got $dx"))
    dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
    return LBMUnits{FT}(
        FT(L_phys),
        FT(U_phys),
        FT(rho_phys),
        FT(B_phys),
        FT(mu0_phys),
        FT(dx),
        FT(dt),
        FT(dx / dt),
        FT(mu0_lat),
        FT(u_lat),
        FT(B_lat),
        FT(nu_lat),
        FT(eta_lat),
        FT(tau_f),
        FT(tau_g),
    )
end

"""
    relaxation_time_from_viscosity(nu_lat, cs2=1/3) -> Real

Compute LBM BGK relaxation time `tau = nu_lat / cs2 + 1/2`.
"""
@inline function relaxation_time_from_viscosity(nu_lat::FT, cs2::FT = FT(1) / FT(3)) where {FT <: AbstractFloat}
    nu_lat > zero(FT) || throw(ArgumentError("Lattice diffusivity/viscosity must be > 0, got $nu_lat"))
    return nu_lat / cs2 + FT(0.5)
end

"""
    viscosity_from_relaxation_time(tau, cs2=1/3) -> Real

Compute lattice kinematic viscosity/diffusivity `nu_lat = cs2 * (tau - 1/2)`.
"""
@inline function viscosity_from_relaxation_time(tau::FT, cs2::FT = FT(1) / FT(3)) where {FT <: AbstractFloat}
    tau > FT(0.5) || throw(ArgumentError("Relaxation time tau must be > 0.5, got $tau"))
    return cs2 * (tau - FT(0.5))
end

"""
    lbm_units_hydro(; Nx_char, Re, Ma, cs2=1/3, L_phys=1.0, U_phys=1.0, rho_phys=1.0,
                      compressible=false, warn_stability=true, FT=Float64) -> LBMUnits{FT}

Construct consistent acoustic-scaled `LBMUnits` from Reynolds number `Re` and Mach number `Ma`.
"""
function lbm_units_hydro(
        ;
        Nx_char::Integer,
        Re::Real,
        Ma::Real,
        cs2::Real = 1 / 3,
        L_phys::Real = 1.0,
        U_phys::Real = 1.0,
        rho_phys::Real = 1.0,
        compressible::Bool = false,
        warn_stability::Bool = true,
        FT::Type{<:AbstractFloat} = Float64,
    )
    Nx_char > 0 || throw(ArgumentError("Nx_char must be > 0, got $Nx_char"))
    Re > 0 || throw(ArgumentError("Re must be > 0, got $Re"))
    Ma > 0 || throw(ArgumentError("Ma must be > 0, got $Ma"))

    cs2_ft = FT(cs2)
    u_lat = FT(Ma) * sqrt(cs2_ft)
    nu_lat = u_lat * FT(Nx_char) / FT(Re)
    tau_f = relaxation_time_from_viscosity(nu_lat, cs2_ft)
    tau_f > FT(0.5) || throw(ArgumentError("Computed tau_f = $tau_f <= 0.5"))

    if warn_stability
        if tau_f < FT(0.505)
            @warn "Low relaxation time tau_f=$tau_f (< 0.505); consider TRT/MRT/HRR or higher resolution."
        end
        if !compressible && Ma > 0.3
            @warn "Lattice Mach number Ma=$Ma > 0.3 in isothermal mode; enable compressible mode for accuracy."
        end
    end

    dx = FT(L_phys) / FT(Nx_char)
    c_lat = FT(U_phys) / u_lat
    dt = dx / c_lat

    return LBMUnits{FT}(
        FT(L_phys),
        FT(U_phys),
        FT(rho_phys),
        zero(FT),
        one(FT),
        dx,
        dt,
        c_lat,
        one(FT),
        u_lat,
        zero(FT),
        nu_lat,
        nu_lat,
        tau_f,
        tau_f,
    )
end

"""
    lbm_units_mhd(; Nx_char, Re, Ma, Ha=0.0, Pm=1.0, beta=Inf, cs2=1/3, csm2=1/3,
                    L_phys=1.0, U_phys=1.0, rho_phys=1.0, mu0_phys=1.0, mu0_lat=1.0,
                    compressible=false, warn_stability=true, FT=Float64) -> LBMUnits{FT}

Construct consistent acoustic-scaled MHD `LBMUnits` from `(Re, Ma, Ha, Pm, beta)`.
When `Ha > 0`, `B_lat` is fixed by the Hartmann number `Ha = B_lat * Nx_char / sqrt(mu0_lat * nu_lat * eta_lat)`.
Otherwise when `isfinite(beta)`, `B_lat = sqrt(2 * mu0_lat * cs2 / beta)`.
"""
function lbm_units_mhd(
        ;
        Nx_char::Integer,
        Re::Real,
        Ma::Real,
        Ha::Real = 0.0,
        Pm::Real = 1.0,
        beta::Real = Inf,
        cs2::Real = 1 / 3,
        csm2::Real = 1 / 3,
        L_phys::Real = 1.0,
        U_phys::Real = 1.0,
        rho_phys::Real = 1.0,
        mu0_phys::Real = 1.0,
        mu0_lat::Real = 1.0,
        compressible::Bool = false,
        warn_stability::Bool = true,
        FT::Type{<:AbstractFloat} = Float64,
    )
    Nx_char > 0 || throw(ArgumentError("Nx_char must be > 0, got $Nx_char"))
    Re > 0 || throw(ArgumentError("Re must be > 0, got $Re"))
    Ma > 0 || throw(ArgumentError("Ma must be > 0, got $Ma"))
    Pm > 0 || throw(ArgumentError("Magnetic Prandtl number Pm must be > 0, got $Pm"))
    Ha >= 0 || throw(ArgumentError("Hartmann number Ha must be >= 0, got $Ha"))

    cs2_ft = FT(cs2)
    csm2_ft = FT(csm2)
    mu0_lat_ft = FT(mu0_lat)
    mu0_phys_ft = FT(mu0_phys)

    u_lat = FT(Ma) * sqrt(cs2_ft)
    nu_lat = u_lat * FT(Nx_char) / FT(Re)
    eta_lat = nu_lat / FT(Pm)
    tau_f = relaxation_time_from_viscosity(nu_lat, cs2_ft)
    tau_g = relaxation_time_from_viscosity(eta_lat, csm2_ft)

    if Ha > 0 && isfinite(beta)
        B_ha = FT(Ha) * sqrt(mu0_lat_ft * nu_lat * eta_lat) / FT(Nx_char)
        B_beta = sqrt(FT(2) * mu0_lat_ft * cs2_ft / FT(beta))
        if !isapprox(B_ha, B_beta; rtol = 1.0e-6)
            throw(ArgumentError("Ha=$Ha and beta=$beta overdetermine B_lat ($B_ha vs $B_beta)"))
        end
        B_lat = B_ha
    elseif Ha > 0
        B_lat = FT(Ha) * sqrt(mu0_lat_ft * nu_lat * eta_lat) / FT(Nx_char)
    elseif isfinite(beta)
        beta > 0 || throw(ArgumentError("Plasma beta must be > 0, got $beta"))
        B_lat = sqrt(FT(2) * mu0_lat_ft * cs2_ft / FT(beta))
    else
        B_lat = zero(FT)
    end

    if warn_stability
        if tau_f < FT(0.505) || tau_g < FT(0.505)
            @warn "Low relaxation time (tau_f=$tau_f, tau_g=$tau_g); consider higher resolution or TRT/MRT/HRR."
        end
        if !compressible && Ma > 0.3
            @warn "Lattice Mach number Ma=$Ma > 0.3 in isothermal mode; enable compressible mode for accuracy."
        end
    end

    dx = FT(L_phys) / FT(Nx_char)
    c_lat = FT(U_phys) / u_lat
    dt = dx / c_lat
    B_scale = sqrt((mu0_phys_ft / mu0_lat_ft) * FT(rho_phys)) * c_lat
    B_phys = B_lat * B_scale

    return LBMUnits{FT}(
        FT(L_phys),
        FT(U_phys),
        FT(rho_phys),
        B_phys,
        mu0_phys_ft,
        dx,
        dt,
        c_lat,
        mu0_lat_ft,
        u_lat,
        B_lat,
        nu_lat,
        eta_lat,
        tau_f,
        tau_g,
    )
end

"""
    to_physical_velocity(u_lat, u::LBMUnits)

Convert lattice velocity `u_lat` (`dx_lat/dt_lat`) to physical units (`u_lat * dx / dt`).
"""
@inline to_physical_velocity(u_lat::Real, u::LBMUnits{FT}) where {FT} = FT(u_lat) * u.c_lat

"""
    to_lattice_velocity(u_phys, u::LBMUnits)

Convert physical velocity `u_phys` to lattice units (`u_phys * dt / dx`).
"""
@inline to_lattice_velocity(u_phys::Real, u::LBMUnits{FT}) where {FT} = FT(u_phys) / u.c_lat

"""
    to_physical_length(x_lat, u::LBMUnits)

Convert lattice length `x_lat` (grid cells) to physical units (`x_lat * dx`).
"""
@inline to_physical_length(x_lat::Real, u::LBMUnits{FT}) where {FT} = FT(x_lat) * u.dx

"""
    to_lattice_length(x_phys, u::LBMUnits)

Convert physical length `x_phys` to lattice cells (`x_phys / dx`).
"""
@inline to_lattice_length(x_phys::Real, u::LBMUnits{FT}) where {FT} = FT(x_phys) / u.dx

"""
    to_physical_time(t_lat, u::LBMUnits)

Convert lattice step count/time `t_lat` to physical time (`t_lat * dt`).
"""
@inline to_physical_time(t_lat::Real, u::LBMUnits{FT}) where {FT} = FT(t_lat) * u.dt

"""
    to_lattice_time(t_phys, u::LBMUnits)

Convert physical time `t_phys` to lattice time units (`t_phys / dt`).
"""
@inline to_lattice_time(t_phys::Real, u::LBMUnits{FT}) where {FT} = FT(t_phys) / u.dt

@inline function _b_scale(u::LBMUnits{FT}) where {FT}
    return sqrt((u.mu0_phys / u.mu0_lat) * u.rho_phys) * u.c_lat
end

"""
    to_physical_B(B_lat, u::LBMUnits)

Convert lattice magnetic field `B_lat` to physical units using Alfvén-velocity scaling.
"""
@inline to_physical_B(B_lat::Real, u::LBMUnits{FT}) where {FT} = FT(B_lat) * _b_scale(u)

"""
    to_lattice_B(B_phys, u::LBMUnits)

Convert physical magnetic field `B_phys` to lattice units using Alfvén-velocity scaling.
"""
@inline to_lattice_B(B_phys::Real, u::LBMUnits{FT}) where {FT} = FT(B_phys) / _b_scale(u)

"""
    to_physical_pressure(p_lat, u::LBMUnits)

Convert lattice pressure `p_lat` to physical pressure (`p_lat * rho_phys * (dx / dt)^2`).
"""
@inline to_physical_pressure(p_lat::Real, u::LBMUnits{FT}) where {FT} = FT(p_lat) * u.rho_phys * (u.c_lat^2)

"""
    to_lattice_pressure(p_phys, u::LBMUnits)

Convert physical pressure `p_phys` to lattice pressure (`p_phys / (rho_phys * (dx / dt)^2)`).
"""
@inline to_lattice_pressure(p_phys::Real, u::LBMUnits{FT}) where {FT} = FT(p_phys) / (u.rho_phys * (u.c_lat^2))

end # module Units
