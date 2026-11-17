using Test
using Aqua
using LBM

@testset "Aqua QA" begin
    Aqua.test_all(
        LBM;
        ambiguities = true,
        unbound_args = true,
        undefined_exports = true,
        project_extras = true,
        stale_deps = true,
        deps_compat = (check_extras = false, ignore = [:LinearAlgebra]),
        piracies = true,
    )
end
