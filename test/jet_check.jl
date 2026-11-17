# ==============================================================================
# Advisory JET type-stability & inference check
#
# Run locally with:
#   julia --threads=4 --heap-size-hint=4G -e 'using Pkg; Pkg.activate(; temp=true); Pkg.develop(path="."); Pkg.add("JET"); include("test/jet_check.jl")'
# ==============================================================================

using LBM
using JET

function _build_sim(dim::Int, coll)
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
        sim = _build_sim(dim, coll)
        JET.@test_opt target_modules = (LBM,) _run_step(sim)
    end
    println("All JET.@test_opt checks passed!")
    return length(reports)
end

main()
