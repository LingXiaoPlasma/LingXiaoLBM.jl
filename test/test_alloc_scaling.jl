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
end
