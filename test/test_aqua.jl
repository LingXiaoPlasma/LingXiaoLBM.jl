using Test
using Aqua
using LingXiaoLBM

@testset "Aqua QA" begin
    Aqua.test_all(
        LingXiaoLBM;
        ambiguities = true,
        unbound_args = true,
        undefined_exports = true,
        project_extras = true,
        stale_deps = true,
        deps_compat = (check_extras = false, ignore = [:LinearAlgebra]),
        piracies = true,
    )
end
