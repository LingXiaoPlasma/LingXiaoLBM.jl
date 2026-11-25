using KernelAbstractions: CPU
using LingXiaoLBM
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

function run_alfven_wave()
    print_header("1D3C Circularly Polarized Alfven Wave (Field Splitting)")

    Nx = smoke_mode() ? 16 : 64
    B0 = 0.05
    delta = 1.0e-4
    tau_val = 0.56
    lat = D1Q3()
    lat_m = D1Q3_mag()
    k_phys = 2 * pi

    b_ic = x -> (0.0, delta * cos(k_phys * x[1]), delta * sin(k_phys * x[1]))
    u_ic = x -> (0.0, -delta * cos(k_phys * x[1]), -delta * sin(k_phys * x[1]))

    sim = Simulation(
        CPU();
        dim = 1,
        n_comp = 3,
        N = Nx,
        bounds = ((0.0, 1.0),),
        lattice = lat,
        magnetic_lattice = lat_m,
        collision = BGKCollision(; tau = tau_val),
        mhd = true,
        field_splitting = UniformBackgroundField((B0, 0.0, 0.0)),
        tau_g = tau_val,
        mu0 = 1.0,
    )
    init_fields!(sim; rho = 1.0, u = u_ic, B = b_ic)

    steps1 = example_steps(160)
    run_simulation!(sim; nsteps = steps1)
    k_lat = 2 * pi / Nx
    ir = interior_ranges(sim.grid)
    xs_lat = [j - 0.5 for j in 1:Nx]
    By1 = @view sim.state.fields.B[ir[1], 2]
    Bz1 = @view sim.state.fields.B[ir[1], 3]
    m1 = sum((By1[j] + im * Bz1[j]) * exp(-im * k_lat * xs_lat[j]) for j in 1:Nx) / Nx

    steps2 = example_steps(320)
    run_simulation!(sim; nsteps = steps2)
    By2 = @view sim.state.fields.B[ir[1], 2]
    Bz2 = @view sim.state.fields.B[ir[1], 3]
    m2 = sum((By2[j] + im * Bz2[j]) * exp(-im * k_lat * xs_lat[j]) for j in 1:Nx) / Nx

    dphi = mod2pi(angle(m1 / m2))
    vA_meas = dphi / (k_lat * steps2)
    @printf("Mode-1 phase shift dphi=%.4f rad -> measured v_A=%.5f (exact B0=%.5f)\n", dphi, vA_meas, B0)
    print_summary(sim; title = "Alfven 1D3C")
    return nothing
end

run_alfven_wave()
