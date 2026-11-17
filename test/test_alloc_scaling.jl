using Test
using KernelAbstractions
using LBM

function _measure_step_alloc(sim; n = 4)
    run_step() = step!(sim)
    run_step()
    run_step()
    GC.gc()
    return @allocated for _ in 1:n
        run_step()
    end
end

@testset "Allocation Floor: 0 B CPU steady-state step!" begin
    collisions = [
        BGKCollision(; tau = 0.8),
        TRTCollision(; tau = 0.8),
        MRTCollision(; tau = 0.8, tau_bulk = 1.0),
        HRRCollision(; tau = 0.8, sigma = 0.98),
    ]

    for dim in (1, 2, 3), coll in collisions
        N = ntuple(_ -> dim == 3 ? 6 : 12, dim)
        sim = Simulation(CPU(); dim = dim, N = N, collision = coll)
        init_fields!(sim; rho = 1.0, u = ntuple(d -> d == 1 ? 0.02 : 0.0, dim))
        bytes = _measure_step_alloc(sim)
        @testset "$(dim)D $(typeof(coll).name.name)" begin
            @test bytes == 0
        end
    end

    @testset "2D & 3D Non-Periodic BCs 0 B" begin
        bcs2 = DomainBoundaries(
            2;
            faces = (
                RegularizedInflowBoundary(x -> (0.01 * x[2] * (1.0 - x[2]), 0.0)),
                RegularizedOutflowBoundary(; rho_out = 1.0),
                BounceBackBoundary((0.0, 0.0)),
                FreeSlipBoundary(),
            ),
        )
        for coll in (TRTCollision(; tau = 0.8), HRRCollision(; tau = 0.8))
            sim = Simulation(
                CPU(); dim = 2, N = (8, 8), bounds = ((0.0, 1.0), (0.0, 1.0)), collision = coll, bcs = bcs2
            )
            init_fields!(sim; rho = 1.0, u = (0.0, 0.0))
            @test _measure_step_alloc(sim) == 0
        end

        bcs3 = DomainBoundaries(
            3;
            faces = (
                RegularizedInflowBoundary(x -> (0.01 * x[2] * (1.0 - x[2]), 0.0, 0.0)),
                RegularizedOutflowBoundary(; rho_out = 1.0),
                BounceBackBoundary((0.0, 0.0, 0.0)),
                FreeSlipBoundary(),
                PeriodicBoundary(),
                PeriodicBoundary(),
            ),
        )
        for coll in (TRTCollision(; tau = 0.8), HRRCollision(; tau = 0.8))
            sim = Simulation(
                CPU();
                dim = 3,
                N = (6, 6, 6),
                bounds = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
                collision = coll,
                bcs = bcs3,
            )
            init_fields!(sim; rho = 1.0, u = (0.0, 0.0, 0.0))
            @test _measure_step_alloc(sim) == 0
        end
    end
end
