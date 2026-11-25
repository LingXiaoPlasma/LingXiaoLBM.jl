using Test
using KernelAbstractions
using StaticArrays
using LingXiaoLBM

function _init_shear_wave!(sim::Simulation{D, C, FT}) where {D, C, FT}
    init_fields!(
        sim;
        rho = x -> one(FT) + FT(0.01) * sin(FT(2pi) * x[1]),
        u = x -> begin
            if D == 1
                SVector{C, FT}(ntuple(a -> a == 1 ? FT(0.02) * cos(FT(2pi) * x[1]) : zero(FT), Val(C)))
            elseif D == 2
                SVector{C, FT}(
                    ntuple(
                        a -> a == 1 ? FT(0.02) * sin(FT(2pi) * x[2]) :
                            (a == 2 ? FT(0.015) * cos(FT(2pi) * x[1]) : zero(FT)),
                        Val(C),
                    ),
                )
            else
                SVector{C, FT}(
                    FT(0.02) * sin(FT(2pi) * x[2]),
                    FT(0.015) * cos(FT(2pi) * x[3]),
                    FT(0.01) * sin(FT(2pi) * x[1]),
                )
            end
        end,
    )
    return sim
end

@testset "CPU Polyester vs KA Parity & Conservation" begin
    configs = [
        (1, (16,), D1Q3()),
        (1, (16,), D1Q5()),
        (2, (8, 8), D2Q9()),
        (3, (6, 6, 6), D3Q19()),
        (3, (6, 6, 6), D3Q27()),
    ]
    collisions = [
        BGKCollision(; tau = 0.8),
        TRTCollision(; tau = 0.8, magic = 3 / 16),
        MRTCollision(; tau = 0.8, tau_bulk = 1.1, s_ghost = 1.2),
        HRRCollision(; tau = 0.8, sigma = 0.95),
    ]

    for (dim, N, lat) in configs, coll in collisions
        bounds = ntuple(_ -> (0.0, 1.0), dim)
        forcing = dim == 1 ? NoForcing() : ConstantBodyForce(ntuple(d -> d == 1 ? 1.0e-5 : 0.0, dim))
        scheme = (coll isa BGKCollision && dim == 2) ? EDMForcing() : GuoForcing()
        les = (coll isa HRRCollision && dim == 2) ? SmagorinskyLES(; Cs = 0.16) : NoTurbulenceModel()

        sim_cpu = Simulation(
            CPU();
            dim = dim,
            N = N,
            bounds = bounds,
            lattice = lat,
            collision = coll,
            forcing = forcing,
            forcing_scheme = scheme,
            les = les,
            use_ka_on_cpu = false,
        )
        sim_ka = Simulation(
            CPU();
            dim = dim,
            N = N,
            bounds = bounds,
            lattice = lat,
            collision = coll,
            forcing = forcing,
            forcing_scheme = scheme,
            les = les,
            use_ka_on_cpu = true,
        )

        _init_shear_wave!(sim_cpu)
        _init_shear_wave!(sim_ka)

        ir = interior_ranges(sim_cpu.grid)
        mass0 = sum(@view sim_cpu.state.fields.rho[ir...])

        run_simulation!(sim_cpu; nsteps = 5)
        run_simulation!(sim_ka; nsteps = 5)

        f_cpu = active_src(sim_cpu.state.f, sim_cpu.parity)
        f_ka = active_src(sim_ka.state.f, sim_ka.parity)

        @test maximum(abs, @view(f_cpu[ir..., :]) .- @view(f_ka[ir..., :])) <= 100 * eps(Float64)
        @test maximum(abs, @view(sim_cpu.state.fields.rho[ir...]) .- @view(sim_ka.state.fields.rho[ir...])) <= 100 * eps(Float64)
        @test maximum(abs, @view(sim_cpu.state.fields.u[ir..., :]) .- @view(sim_ka.state.fields.u[ir..., :])) <= 100 * eps(Float64)

        mass1 = sum(@view sim_cpu.state.fields.rho[ir...])
        @test isapprox(mass1, mass0; rtol = 1.0e-13)
    end
end
