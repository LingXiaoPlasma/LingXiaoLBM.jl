using KernelAbstractions: CPU
using LingXiaoLBM
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

function run_mpi_plimpton_demo()
    print_header("Distributed 2D2C Compressible MHD Plimpton Halo Sweep Demo (4 Ranks)")

    N = example_grid((32, 32), (16, 16))
    procs = (2, 2)
    bounds = ((0.0, 1.0), (0.0, 1.0))
    nsteps = example_steps(12)

    u_ic = x -> (0.04 * sin(2 * pi * x[2]), 0.03 * cos(2 * pi * x[1]))
    B_ic = x -> (-0.02 * sin(2 * pi * x[2]), 0.02 * sin(4 * pi * x[1]))

    function make_sim(; comm = nothing, procs_arg = nothing)
        s = Simulation(
            CPU();
            dim = 2,
            n_comp = 2,
            N = N,
            bounds = bounds,
            collision = HRRCollision(; tau = 0.58, sigma = 0.98),
            mhd = true,
            tau_g = 0.56,
            compressible = true,
            gamma = 5 / 3,
            cubic_defect = true,
            shock_sensor = true,
            glm = true,
            comm = comm,
            procs = procs_arg,
        )
        init_fields!(s; rho = 1.0, u = u_ic, p = 0.08, B = B_ic)
        return s
    end

    # Single-rank serial reference
    sim_ref = make_sim()
    run_simulation!(sim_ref; nsteps = nsteps)
    m_ref = compute_total_mass(sim_ref)
    e_ref = compute_total_energy(sim_ref)

    # 4-rank simulated Plimpton domain decomposition
    comms = make_simulated_comms(4)
    ranks = run_simulated_ranks(comms) do c
        s = make_sim(; comm = c, procs_arg = procs)
        run_simulation!(s; nsteps = nsteps)
        return (
            mass = compute_total_mass(s),
            energy = compute_total_energy(s),
            divb = compute_divergence_B(s).l2,
        )
    end

    diff_m = abs(Float64(ranks[1].mass) - Float64(m_ref))
    diff_e = abs(Float64(ranks[1].energy) - Float64(e_ref))
    @printf(
        "4-rank Plimpton vs 1-rank (%dx%d, %d steps): |dmass|=%.3e |dE_tot|=%.3e l2(divB)=%.3e\n",
        N[1],
        N[2],
        nsteps,
        diff_m,
        diff_e,
        Float64(ranks[1].divb),
    )
    print_summary(sim_ref; title = "Plimpton Reference")
    return nothing
end

run_mpi_plimpton_demo()
