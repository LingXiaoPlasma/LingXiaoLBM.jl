using Test
using Adapt
using LingXiaoLBM

@testset "UniformGrid 1D/2D/3D" begin
    g1 = UniformGrid(16; bounds = ((0.0, 2.0),), halo = 2)
    @test total_size(g1) == (20,)
    @test interior_range(g1, 1) == 3:18
    @test g1.dx ≈ 0.125
    @test first(cell_coords(g1)[1]) ≈ 0.0625
    @test last(cell_coords(g1)[1]) ≈ 1.9375

    g2 = UniformGrid((8, 12); bounds = ((-1.0, 1.0), (0.0, 3.0)))
    @test g2.dx ≈ 0.25
    @test total_size(g2) == (10, 14)
    @test interior_ranges(g2) == (2:9, 2:13)
    @test cell_coord(g2, 1, 1) ≈ -0.875

    g3 = UniformGrid(4, 6, 8; dx = 0.5f0, FT = Float32)
    @test g3.dx === 0.5f0
    @test total_size(g3) == (6, 8, 10)
    @test Adapt.adapt(Array, g3) === g3

    @test_throws ArgumentError UniformGrid((4, 8); bounds = ((0.0, 1.0), (0.0, 4.0)))
end
