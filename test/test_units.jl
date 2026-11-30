using Test
using KernelAbstractions: CPU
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

@testset "M1C: LBMUnits + NestedRefinementConfig & SummaryCallback rank guard" begin
    u_m = lbm_units_mhd(; Nx_char = 32, Re = 40.0, Ma = 0.05, Ha = 2.0, Pm = 1.0)
    ref = NestedRefinementConfig(NestedBox((9:24, 9:24)))
    sim = Simulation(
        CPU();
        dim = 2, n_comp = 2, N = (32, 32), bounds = ((0.0, 1.0), (0.0, 1.0)),
        mhd = true, units = u_m, refinement = ref,
    )
    @test is_level_active(sim, 1)
    fine = level_sim(sim, 1)
    @test fine.units.dx ≈ 0.5 * u_m.dx
    @test fine.units.dt ≈ 0.5 * u_m.dt
    @test fine.units.L_phys ≈ u_m.L_phys
    @test fine.units.nu_lat ≈ 2.0 * u_m.nu_lat
    @test fine.units.eta_lat ≈ 2.0 * u_m.eta_lat

    init_fields!(sim; rho = 1.0, u = (0.01, 0.0), B = (0.02, 0.0))
    comms = make_simulated_comms(2)
    outputs = run_simulated_ranks(comms) do c
        sm = Simulation(CPU(); dim = 2, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)), comm = c, procs = (2, 1))
        init_fields!(sm; rho = 1.0, u = (0.01, 0.0))
        io = IOBuffer()
        cb = SummaryCallback(1; io = io)
        run_simulation!(sm; nsteps = 1, callbacks = (cb,))
        String(take!(io))
    end
    @test !isempty(outputs[1])
    @test isempty(outputs[2])
end
