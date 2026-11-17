# ==============================================================================
# Advisory JET type-stability & inference check
#
# Run locally with:
#   julia --threads=4 --heap-size-hint=4G --project=@jet test/jet_check.jl
# ==============================================================================

using LBM
using JET

function _build_hydro_sim(dim::Int, coll)
    N = ntuple(_ -> 6, dim)
    sim = Simulation(; dim = dim, N = N, collision = coll)
    init_fields!(sim; rho = 1.0, u = ntuple(d -> d == 1 ? 0.01 : 0.0, dim))
    return sim
end

_run_step(sim) = step!(sim)

function main()
    report = JET.report_package(LBM; toplevel_logger = nothing)
    reports = JET.get_reports(report)
    println("JET package reports for LBM: ", length(reports))
    for r in reports
        println(r)
    end

    colls = (
        BGKCollision(; tau = 0.8),
        TRTCollision(; tau = 0.8),
        MRTCollision(; tau = 0.8),
        HRRCollision(; tau = 0.8),
    )

    for dim in (1, 2, 3), coll in colls
        sim = _build_hydro_sim(dim, coll)
        JET.@test_opt target_modules = (LBM,) _run_step(sim)
    end

    # Non-periodic Hydro BCs (2D)
    bcs2_open = DomainBoundaries(
        2;
        faces = (
            RegularizedInflowBoundary(x -> (0.01 * x[2] * (1.0 - x[2]), 0.0)),
            RegularizedOutflowBoundary(; rho_out = 1.0),
            BounceBackBoundary((0.0, 0.0)),
            FreeSlipBoundary(),
        ),
    )
    for coll in (TRTCollision(; tau = 0.8), HRRCollision(; tau = 0.8))
        sim_open = Simulation(
            ; dim = 2, N = (6, 6), bounds = ((0.0, 1.0), (0.0, 1.0)), collision = coll, bcs = bcs2_open
        )
        init_fields!(sim_open; rho = 1.0, u = (0.0, 0.0))
        JET.@test_opt target_modules = (LBM,) _run_step(sim_open)
    end

    # Unified D×C MHD & FieldSplitting (1D3C, 2D2C, 2D3C, 3D3C)
    for (dim, nc, N) in ((1, 3, 6), (2, 2, (6, 6)), (2, 3, (6, 6)), (3, 3, (6, 6, 6))),
            coll in (TRTCollision(; tau = 0.8), HRRCollision(; tau = 0.8))
        bg = UniformBackgroundField(ntuple(a -> a == 1 ? 0.04 : 0.0, nc))
        sim_mhd = Simulation(
            ;
            dim = dim,
            n_comp = nc,
            N = N,
            collision = coll,
            mhd = true,
            field_splitting = bg,
            tau_g = 0.75,
        )
        init_fields!(sim_mhd; rho = 1.0, u = 0.0, B = 0.0)
        JET.@test_opt target_modules = (LBM,) _run_step(sim_mhd)
    end

    # Hartmann Magnetic Wall BCs (Insulating & Conducting)
    for w in (
            InsulatingWallBoundary((0.0, 0.0); u_wall = (0.0, 0.0)),
            ConductingWallBoundary((0.0, 0.0); Bn_wall = 0.0),
        )
        bcs_h = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w, w))
        sim_h = Simulation(
            ;
            dim = 2,
            n_comp = 2,
            N = (4, 8),
            collision = TRTCollision(; tau = 1.4, magic = 3 / 16),
            forcing = ConstantBodyForce((1.0e-6, 0.0)),
            bcs = bcs_h,
            mhd = true,
            field_splitting = UniformBackgroundField((0.0, 0.05)),
            tau_g = 1.4,
        )
        init_fields!(sim_h; rho = 1.0, u = 0.0, B = 0.0)
        JET.@test_opt target_modules = (LBM,) _run_step(sim_h)
    end

    println("All JET.@test_opt checks passed!")
    return length(reports)
end

main()
