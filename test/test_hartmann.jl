using Test
using KernelAbstractions
using LingXiaoLBM

function _hartmann_exact(xi::Real, L::Real, Ha::Real, G::Real, rho0::Real, mu0::Real, nu::Real, B0::Real, conducting::Bool)
    s = xi / L
    if conducting
        u_ex = (G * L * L / (rho0 * nu * Ha * Ha)) * (1.0 - cosh(Ha * s) / cosh(Ha))
        B_ex = (mu0 * G * L / B0) * (sinh(Ha * s) / (Ha * cosh(Ha)) - s)
        return u_ex, B_ex
    else
        u_ex = (G * L * L / (rho0 * nu * Ha * tanh(Ha))) * (1.0 - cosh(Ha * s) / cosh(Ha))
        B_ex = (mu0 * G * L / B0) * (sinh(Ha * s) / sinh(Ha) - s)
        return u_ex, B_ex
    end
end

@testset "1D2C & 2D2C Hartmann Channel Flow (Insulating & Conducting Walls)" begin
    tau_mag = 1.4
    coll = TRTCollision(; tau = tau_mag, magic = 3 / 16)
    rho0 = 1.0
    mu0 = 1.0
    G = 1.0e-6

    @testset "$(dim)D2C $(conducting ? "Conducting" : "Insulating") Wall (Ha=$Ha)" for dim in (1, 2),
            conducting in (false, true),
            Ha in (1.0, 5.0, 20.0)
        N_n = Ha == 1.0 ? 96 : (Ha == 5.0 ? 104 : 240)
        L = N_n / 2
        N = dim == 1 ? N_n : (2, N_n)

        w_lo = conducting ? ConductingWallBoundary((0.0, 0.0); Bn_wall = 0.0) :
            InsulatingWallBoundary((0.0, 0.0); u_wall = (0.0, 0.0))
        w_hi = w_lo
        bcs = if dim == 1
            DomainBoundaries(1; faces = (w_lo, w_hi))
        else
            DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w_lo, w_hi))
        end

        lat = dim == 1 ? D1Q3() : D2Q9()
        lat_m = dim == 1 ? D1Q3_mag() : D2Q5()
        nu = lat.cs2 * (tau_mag - 0.5)
        eta = lat_m.cs2 * (tau_mag - 0.5)
        B0 = Ha * sqrt(mu0 * rho0 * nu * eta) / L

        bg = dim == 1 ? UniformBackgroundField((B0, 0.0)) : UniformBackgroundField((0.0, B0))
        forcing = dim == 1 ? ConstantBodyForce((0.0, G)) : ConstantBodyForce((G, 0.0))

        sim = Simulation(
            CPU();
            dim = dim,
            n_comp = 2,
            N = N,
            lattice = lat,
            magnetic_lattice = lat_m,
            collision = coll,
            forcing = forcing,
            forcing_scheme = GuoForcing(),
            bcs = bcs,
            mhd = true,
            field_splitting = bg,
            tau_g = tau_mag,
            mu0 = mu0,
        )
        init_fields!(sim; rho = rho0, u = 0.0, B = 0.0)

        s_comp = dim == 1 ? 2 : 1
        ir = interior_ranges(sim.grid)
        h = sim.grid.halo
        u_prev = zeros(N_n)
        B_prev = zeros(N_n)
        max_steps = 200000
        block = 500
        for _ in 1:(max_steps ÷ block)
            run_simulation!(sim; nsteps = block)
            u_curr = dim == 1 ? vec(sim.state.fields.u[ir[1], s_comp]) :
                vec(sim.state.fields.u[h + 1, ir[2], s_comp])
            B_curr = dim == 1 ? vec(sim.state.fields.B[ir[1], s_comp]) :
                vec(sim.state.fields.B[h + 1, ir[2], s_comp])
            rel_diff_u = sqrt(sum(abs2, u_curr .- u_prev)) / max(sqrt(sum(abs2, u_curr)), 1.0e-30)
            rel_diff_B = sqrt(sum(abs2, B_curr .- B_prev)) / max(sqrt(sum(abs2, B_curr)), 1.0e-30)
            u_prev .= u_curr
            B_prev .= B_curr
            if max(rel_diff_u, rel_diff_B) < 1.0e-8
                break
            end
        end

        u_num = dim == 1 ? vec(sim.state.fields.u[ir[1], s_comp]) :
            vec(sim.state.fields.u[h + 1, ir[2], s_comp])
        B_num = dim == 1 ? vec(sim.state.fields.B[ir[1], s_comp]) :
            vec(sim.state.fields.B[h + 1, ir[2], s_comp])

        u_ex = zeros(N_n)
        B_ex = zeros(N_n)
        for j in 1:N_n
            xi = (j - 0.5) - L
            u_ex[j], B_ex[j] = _hartmann_exact(xi, L, Ha, G, rho0, mu0, nu, B0, conducting)
        end

        rel_l2_u = sqrt(sum(abs2, u_num .- u_ex) / sum(abs2, u_ex))
        rel_l2_B = sqrt(sum(abs2, B_num .- B_ex) / sum(abs2, B_ex))
        @test rel_l2_u < 1.0e-3
        @test rel_l2_B < 1.0e-3
    end

    @testset "2D2C Hartmann KA Parity (Insulating & Conducting)" begin
        N_n = 16
        L = N_n / 2
        nu = (1 / 3) * (tau_mag - 0.5)
        B0 = 5.0 * sqrt(nu * nu) / L
        for conducting in (false, true)
            w = conducting ? ConductingWallBoundary((0.0, 0.0); Bn_wall = 0.0) :
                InsulatingWallBoundary((0.0, 0.0); u_wall = (0.0, 0.0))
            bcs = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w, w))
            sim_cpu = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (4, N_n),
                collision = coll,
                forcing = ConstantBodyForce((G, 0.0)),
                bcs = bcs,
                mhd = true,
                field_splitting = UniformBackgroundField((0.0, B0)),
                tau_g = tau_mag,
            )
            sim_ka = Simulation(
                CPU();
                dim = 2,
                n_comp = 2,
                N = (4, N_n),
                collision = coll,
                forcing = ConstantBodyForce((G, 0.0)),
                bcs = bcs,
                mhd = true,
                field_splitting = UniformBackgroundField((0.0, B0)),
                tau_g = tau_mag,
                use_ka_on_cpu = true,
            )
            init_fields!(sim_cpu; rho = rho0, u = 0.0, B = 0.0)
            init_fields!(sim_ka; rho = rho0, u = 0.0, B = 0.0)
            run_simulation!(sim_cpu; nsteps = 25)
            run_simulation!(sim_ka; nsteps = 25)
            ir = interior_ranges(sim_cpu.grid)
            @test maximum(abs, @view(sim_cpu.state.fields.u[ir..., :]) .- @view(sim_ka.state.fields.u[ir..., :])) <= 1.0e-13
            @test maximum(abs, @view(sim_cpu.state.fields.B[ir..., :]) .- @view(sim_ka.state.fields.B[ir..., :])) <= 1.0e-13
        end
    end
end
