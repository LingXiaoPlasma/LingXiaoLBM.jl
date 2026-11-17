using Test
using ExplicitImports
using LBM

@testset "ExplicitImports QA" begin
    @test check_no_implicit_imports(LBM) === nothing
    @test check_no_stale_explicit_imports(LBM) === nothing
end
