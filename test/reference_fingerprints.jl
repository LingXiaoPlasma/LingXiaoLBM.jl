using Test
using KernelAbstractions
using LBM

function _collect_fingerprint(sim::Simulation)
    ir = interior_ranges(sim.grid)
    rho = @view sim.state.fields.rho[ir...]
    u = @view sim.state.fields.u[ir..., :]
    rho_sum = sum(rho)
    u_l2 = sqrt(sum(abs2, u))
    b_l2 = isempty(sim.state.fields.B) ? 0.0 : sqrt(sum(abs2, @view(sim.state.fields.B[ir..., :])))
    return (rho_sum, u_l2, b_l2)
end

@testset "Phase 1 Reference Fingerprints (CPU Polyester & KA Parity)" begin
    for use_ka in (false, true)
        @testset "2D2C Poiseuille (use_ka=$use_ka)" begin
            bcs = DomainBoundaries(
                2;
                faces = (
                    PeriodicBoundary(),
                    PeriodicBoundary(),
                    BounceBackBoundary((0.0, 0.0)),
                    BounceBackBoundary((0.0, 0.0)),
                ),
            )
            sim = Simulation(
                CPU();
                dim = 2,
                N = (4, 12),
                collision = TRTCollision(; tau = 0.8, magic = 3 / 16),
                forcing = ConstantBodyForce((2.0e-5, 0.0)),
                bcs = bcs,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(sim)
            run_simulation!(sim; nsteps = 25)
            rs, ul2, bl2 = _collect_fingerprint(sim)
            @test isapprox(rs, 47.999999999999915; rtol = 1.0e-13)
            @test isapprox(ul2, 0.0028647296985212967; rtol = 1.0e-13)
            @test bl2 == 0.0
        end

        @testset "3D3C Taylor-Green HRR (use_ka=$use_ka)" begin
            sim = Simulation(
                CPU();
                dim = 3,
                N = (8, 8, 8),
                bounds = ((0.0, 2 * pi), (0.0, 2 * pi), (0.0, 2 * pi)),
                lattice = D3Q19(),
                collision = HRRCollision(; tau = 0.8, sigma = 0.98),
                use_ka_on_cpu = use_ka,
            )
            init_fields!(
                sim;
                rho = 1.0,
                u = x -> (1.0e-3 * sin(x[1]) * cos(x[2]) * cos(x[3]), -1.0e-3 * cos(x[1]) * sin(x[2]) * cos(x[3]), 0.0),
            )
            run_simulation!(sim; nsteps = 15)
            rs, ul2, _ = _collect_fingerprint(sim)
            @test isapprox(rs, 511.99999999999574; rtol = 1.0e-13)
            @test isapprox(ul2, 0.00059364577048383761; rtol = 1.0e-13)
        end

        @testset "1D3C Alfvén Wave Split (use_ka=$use_ka)" begin
            sim = Simulation(
                CPU();
                dim = 1,
                n_comp = 3,
                N = 32,
                bounds = ((0.0, 1.0),),
                collision = BGKCollision(; tau = 0.56),
                mhd = true,
                field_splitting = UniformBackgroundField((0.05, 0.0, 0.0)),
                tau_g = 0.56,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(
                sim;
                rho = 1.0,
                u = x -> (0.0, -1.0e-4 * cos(2 * pi * x[1]), -1.0e-4 * sin(2 * pi * x[1])),
                B = x -> (0.0, 1.0e-4 * cos(2 * pi * x[1]), 1.0e-4 * sin(2 * pi * x[1])),
            )
            run_simulation!(sim; nsteps = 25)
            rs, ul2, bl2 = _collect_fingerprint(sim)
            @test isapprox(rs, 31.999999999999908; rtol = 1.0e-13)
            @test isapprox(ul2, 0.00055318553338620194; rtol = 1.0e-13)
            @test isapprox(bl2, 0.00055318553338620053; rtol = 1.0e-13)
        end

        @testset "2D2C Hartmann Insulating & Conducting (use_ka=$use_ka)" begin
            cases = (
                (false, (63.999999999999943, 0.00015596906283137096, 7.2528574489855019e-6)),
                (true, (63.999999999999929, 0.0001552142977341602, 1.6990905826057966e-5)),
            )
            for (conducting, expected) in cases
                w = conducting ? ConductingWallBoundary((0.0, 0.0); Bn_wall = 0.0) :
                    InsulatingWallBoundary((0.0, 0.0); u_wall = (0.0, 0.0))
                bcs = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w, w))
                sim = Simulation(
                    CPU();
                    dim = 2,
                    n_comp = 2,
                    N = (4, 16),
                    collision = TRTCollision(; tau = 1.4, magic = 3 / 16),
                    forcing = ConstantBodyForce((1.0e-6, 0.0)),
                    bcs = bcs,
                    mhd = true,
                    field_splitting = UniformBackgroundField((0.0, 0.05)),
                    tau_g = 1.4,
                    use_ka_on_cpu = use_ka,
                )
                init_fields!(sim; rho = 1.0, u = 0.0, B = 0.0)
                run_simulation!(sim; nsteps = 25)
                rs, ul2, bl2 = _collect_fingerprint(sim)
                @test isapprox(rs, expected[1]; rtol = 1.0e-13)
                @test isapprox(ul2, expected[2]; rtol = 1.0e-13)
                @test isapprox(bl2, expected[3]; rtol = 1.0e-13)
            end
        end
    end
end
