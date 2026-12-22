module CompressibleConfig

using StaticArrays: SVector

export CompressibleParams

"""
    CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor, IsVectorial}

Immutable `isbits` parameter bundle for compressible Hydro/MHD kernels (both `:hermite`
double-distribution and `:vectorial` Jin-Xin / Bouchut relaxation with optional Boris
Alfvén limiting), cubic-moment defect correction, shock capturing, Lattice-GLM cleaning,
and optional Galilean reference shift `U0`.
"""
struct CompressibleParams{D, C, FT <: AbstractFloat, HasMHD, SplitB0, HasGLM, HasSensor, IsVectorial}
    gamma::FT
    R_gas::FT
    cp::FT
    cv::FT
    prandtl::FT
    mu_0_visc::FT
    zeta_0_visc::FT
    tau_f::FT
    tau_h::FT
    tau_g::FT
    tau_psi::FT
    tau_v::FT
    sigma_hrr::FT
    inv_mu0::FT
    boris_inv_cA2::FT
    hall_di::FT
    rho_floor::FT
    p_floor::FT
    glm_ch2::FT
    glm_damping::FT
    chi_th::FT
    chi_sat::FT
    c_art_bulk::FT
    c_art_shear::FT
    c_art_kappa::FT
    c_art_eta::FT
    c_hyper::FT
    c_hyper_B::FT
    c_filter::FT
    tau_max::FT
    constant_transport::Bool
    cubic_corr::Bool
    U0::SVector{D, Int}
    U0_ft::SVector{C, FT}
end

function CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor, IsVectorial}(
        ;
        gamma::FT,
        R_gas::FT,
        prandtl::FT,
        mu_0_visc::FT,
        zeta_0_visc::FT = zero(FT),
        tau_f::FT,
        tau_h::FT,
        tau_g::FT,
        tau_psi::FT,
        tau_v::FT = FT(0.502),
        sigma_hrr::FT,
        inv_mu0::FT,
        boris_inv_cA2::FT = zero(FT),
        hall_di::FT = zero(FT),
        rho_floor::FT = FT(1.0e-8),
        p_floor::FT = FT(1.0e-8),
        glm_ch2::FT = zero(FT),
        glm_damping::FT = one(FT),
        chi_th::FT = FT(0.01),
        chi_sat::FT = FT(0.12),
        c_art_bulk::FT = FT(0.8),
        c_art_shear::FT = FT(0.25),
        c_art_kappa::FT = FT(0.3),
        c_art_eta::FT = FT(0.2),
        c_hyper::FT = zero(FT),
        c_hyper_B::FT = zero(FT),
        c_filter::FT = zero(FT),
        tau_max::FT = FT(5.0),
        constant_transport::Bool = true,
        cubic_corr::Bool = true,
        U0::SVector{D, Int} = zero(SVector{D, Int}),
    ) where {D, C, FT <: AbstractFloat, HasMHD, SplitB0, HasGLM, HasSensor, IsVectorial}
    cv = R_gas / (gamma - one(FT))
    cp = gamma * cv
    U0_ft = SVector{C, FT}(ntuple(a -> a <= D ? FT(@inbounds(U0[a])) : zero(FT), Val(C)))
    return CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor, IsVectorial}(
        gamma,
        R_gas,
        cp,
        cv,
        prandtl,
        mu_0_visc,
        zeta_0_visc,
        tau_f,
        tau_h,
        tau_g,
        tau_psi,
        tau_v,
        sigma_hrr,
        inv_mu0,
        boris_inv_cA2,
        hall_di,
        rho_floor,
        p_floor,
        glm_ch2,
        glm_damping,
        chi_th,
        chi_sat,
        c_art_bulk,
        c_art_shear,
        c_art_kappa,
        c_art_eta,
        c_hyper,
        c_hyper_B,
        c_filter,
        tau_max,
        constant_transport,
        cubic_corr,
        U0,
        U0_ft,
    )
end

function CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor}(
        ; kwargs...
    ) where {D, C, FT <: AbstractFloat, HasMHD, SplitB0, HasGLM, HasSensor}
    return CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor, false}(; kwargs...)
end

end # module CompressibleConfig
