using Test
using ExplicitImports
using LingXiaoLBM

@testset "ExplicitImports QA" begin
    @test check_no_implicit_imports(LingXiaoLBM) === nothing
    @test check_no_stale_explicit_imports(LingXiaoLBM) === nothing
end
