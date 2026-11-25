using KernelAbstractions: CPU
using LingXiaoLBM
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

function run_shock_tubes()
    print_header("1D Compressible Shock Tubes: Sod Hydro & Brio-Wu MHD")

    # 1. 1D1C Sod shock tube
    Nx_sod = smoke_mode() ? 32 : 400
    Su_sod = 2.5
    steps_sod = example_steps(round(Int, Nx_sod * Su_sod * 0.2))
    bcs1 = DomainBoundaries(1; faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary()))
    sim_sod = Simulation(
        CPU();
        dim = 1,
        N = Nx_sod,
        bounds = ((0.0, 1.0),),
        collision = HRRCollision(; tau = 0.502, sigma = 0.98),
        bcs = bcs1,
        compressible = true,
        gamma = 1.4,
        prandtl = 0.71,
        cubic_defect = true,
        shock_sensor = true,
    )
    init_fields!(
        sim_sod;
        rho = x -> x[1] < 0.5 ? 1.0 : 0.125,
        u = 0.0,
        p = x -> (x[1] < 0.5 ? 1.0 : 0.1) / (Su_sod^2),
    )
    run_simulation!(sim_sod; nsteps = steps_sod)
    @printf(
        "Sod 1D1C (Nx=%d, %d steps): floor_hits=%d, max_sensor=%.4f\n",
        Nx_sod,
        steps_sod,
        Int(sim_sod.work.floor_hits[1]),
        maximum(sim_sod.state.fields.shock_sensor),
    )
    print_summary(sim_sod; title = "Sod 1D1C")

    # 2. 1D2C Brio-Wu MHD shock tube
    Nx_bw = smoke_mode() ? 32 : 800
    Su_bw = 8.0
    steps_bw = example_steps(round(Int, Nx_bw * Su_bw * 0.1))
    sim_bw = Simulation(
        CPU();
        dim = 1,
        n_comp = 2,
        N = Nx_bw,
        bounds = ((0.0, 1.0),),
        collision = HRRCollision(; tau = 0.515, sigma = 0.98),
        bcs = bcs1,
        mhd = true,
        tau_g = 0.515,
        compressible = true,
        gamma = 2.0,
        prandtl = 0.71,
        cubic_defect = true,
        shock_sensor = true,
    )
    init_fields!(
        sim_bw;
        rho = x -> x[1] < 0.5 ? 1.0 : 0.125,
        u = (0.0, 0.0),
        p = x -> (x[1] < 0.5 ? 1.0 : 0.1) / (Su_bw^2),
        B = x -> (0.75 / Su_bw, (x[1] < 0.5 ? 1.0 : -1.0) / Su_bw),
    )
    run_simulation!(sim_bw; nsteps = steps_bw)
    @printf(
        "Brio-Wu 1D2C (Nx=%d, %d steps): floor_hits=%d\n",
        Nx_bw,
        steps_bw,
        Int(sim_bw.work.floor_hits[1]),
    )
    print_summary(sim_bw; title = "Brio-Wu 1D2C")
    return nothing
end

run_shock_tubes()
