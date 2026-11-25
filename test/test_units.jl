using Test
using LingXiaoLBM

@testset "LBMUnits Hydro & MHD" begin
    u_h = lbm_units_hydro(; Nx_char = 64, Re = 100.0, Ma = 0.1)
    @test u_h.u_lat ≈ 0.1 * sqrt(1 / 3)
    @test u_h.nu_lat ≈ u_h.u_lat * 64 / 100.0
    @test u_h.tau_f ≈ relaxation_time_from_viscosity(u_h.nu_lat)
    @test viscosity_from_relaxation_time(u_h.tau_f) ≈ u_h.nu_lat

    @test to_physical_velocity(to_lattice_velocity(2.5, u_h), u_h) ≈ 2.5
    @test to_physical_length(to_lattice_length(0.4, u_h), u_h) ≈ 0.4
    @test to_physical_time(to_lattice_time(0.75, u_h), u_h) ≈ 0.75
    @test to_physical_pressure(to_lattice_pressure(3.2, u_h), u_h) ≈ 3.2

    u_m = lbm_units_mhd(; Nx_char = 40, Re = 50.0, Ma = 0.05, Ha = 5.0, Pm = 2.0)
    @test u_m.eta_lat ≈ u_m.nu_lat / 2.0
    @test u_m.B_lat * 40 / sqrt(u_m.mu0_lat * u_m.nu_lat * u_m.eta_lat) ≈ 5.0
    @test to_physical_B(to_lattice_B(1.25, u_m), u_m) ≈ 1.25

    u_beta = lbm_units_mhd(; Nx_char = 32, Re = 40.0, Ma = 0.05, beta = 2.0)
    @test 2 * u_beta.mu0_lat * (1 / 3) / (u_beta.B_lat^2) ≈ 2.0

    @test_throws ArgumentError LBMUnits(; tau_f = 0.5)
    @test_throws ArgumentError LBMUnits(; tau_g = 0.49)
    @test_throws ArgumentError lbm_units_mhd(; Nx_char = 32, Re = 40.0, Ma = 0.05, Ha = 5.0, beta = 1.0)
end
