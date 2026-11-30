using Test
using KernelAbstractions: CPU
using LingXiaoLBM

function _normal_shock_jump(rho1::Float64, M1n::Float64, gamma::Float64)
    m2 = M1n * M1n
    rho_ratio = ((gamma + 1.0) * m2) / ((gamma - 1.0) * m2 + 2.0)
    p_ratio = 1.0 + (2.0 * gamma / (gamma + 1.0)) * (m2 - 1.0)
    return rho1 * rho_ratio, p_ratio
end

function _theta_from_beta(M::Float64, beta::Float64, gamma::Float64)
    s2 = sin(beta)^2
    return atan(2.0 * cot(beta) * (M^2 * s2 - 1.0) / (M^2 * (gamma + cos(2.0 * beta)) + 2.0))
end

function _solve_weak_beta(M::Float64, theta::Float64, gamma::Float64)
    lo = asin(1.0 / M) + 1.0e-6
    hi = atan(sqrt(1.0 / max(M^2 - 1.0, 1.0e-6))) + 0.45 * (0.5 * pi - asin(1.0 / M))
    # Scan for peak deflection angle to bound the weak-shock branch cleanly
    best_b = lo
    best_t = -1.0
    for b in range(lo, 0.48 * pi; length = 200)
        t = _theta_from_beta(M, b, gamma)
        if t > best_t
            best_t = t
            best_b = b
        end
    end
    hi = best_b
    for _ in 1:60
        mid = 0.5 * (lo + hi)
        if _theta_from_beta(M, mid, gamma) < theta
            lo = mid
        else
            hi = mid
        end
    end
    return 0.5 * (lo + hi)
end

function _oblique_shock_downstream(rho1::Float64, ux1::Float64, uy1::Float64, p1::Float64, beta::Float64, turn_sign::Float64, gamma::Float64)
    a1 = sqrt(gamma * p1 / rho1)
    u1_mag = hypot(ux1, uy1)
    M1 = u1_mag / a1
    M1n = M1 * sin(beta)
    rho2, p_ratio = _normal_shock_jump(rho1, M1n, gamma)
    p2 = p1 * p_ratio
    theta = _theta_from_beta(M1, beta, gamma)
    u1_angle = atan(uy1, ux1)
    u2_angle = u1_angle + turn_sign * theta
    u1n = u1_mag * sin(beta)
    u1t = u1_mag * cos(beta)
    u2n = u1n * (rho1 / rho2)
    u2_mag = hypot(u2n, u1t)
    return rho2, u2_mag * cos(u2_angle), u2_mag * sin(u2_angle), p2, theta
end

@testset "M11: Galilean Shift U0 High-Mach Supersonic Verification" begin
    @testset "Ma = 2.5 Supersonic Entropy Pulse Advection (1D1C & 2D2C, U0 = (1,...))" begin
        gamma = 1.4
        a0 = 0.38
        p0 = a0 * a0 / gamma
        u_lab = 2.5 * a0 # Ma = 2.5, u_lab = 0.95 -> u_tilde = -0.05

        for dim in (1, 2), use_ka in (false, true)
            N = dim == 1 ? 160 : (96, 32)
            bounds = dim == 1 ? ((0.0, 1.0),) : ((0.0, 1.0), (0.0, 1.0 / 3.0))
            U0 = dim == 1 ? (1,) : (1, 0)
            nsteps = 100
            sim = Simulation(
                CPU();
                dim = dim,
                n_comp = dim,
                N = N,
                bounds = bounds,
                collision = HRRCollision(; tau = 0.5005, sigma = 0.99),
                compressible = true,
                gamma = gamma,
                cubic_defect = true,
                U0 = U0,
                use_ka_on_cpu = use_ka,
            )
            u0_vec = dim == 1 ? (u_lab,) : (u_lab, 0.0)
            init_fields!(
                sim;
                rho = x -> begin
                    dx = mod(x[1] - 0.5 + 0.5, 1.0) - 0.5
                    1.0 + 0.1 * exp(-(dx / 0.08)^2)
                end,
                u = u0_vec,
                p = p0,
            )
            ir = interior_ranges(sim.grid)
            mass0 = sum(@view(sim.state.fields.rho[ir...]))
            E0 = sum(@view(sim.state.fields.E_tot[ir...]))
            run_simulation!(sim; nsteps = nsteps)

            @test sim.work.floor_hits[1] == 0
            rho_num = @view(sim.state.fields.rho[ir...])
            mass1 = sum(rho_num)
            E1 = sum(@view(sim.state.fields.E_tot[ir...]))
            @test abs(mass1 - mass0) / mass0 < 1.0e-12
            @test abs(E1 - E0) / E0 < 1.0e-12

            x_center = mod(0.5 + u_lab * nsteps * sim.grid.dx, 1.0)
            rho_exact = if dim == 1
                [
                    begin
                        dx = mod(cell_coord(sim.grid, 1, ix) - x_center + 0.5, 1.0) - 0.5
                        1.0 + 0.1 * exp(-(dx / 0.08)^2)
                    end for ix in 1:N
                ]
            else
                [
                    begin
                        dx = mod(cell_coord(sim.grid, 1, ix) - x_center + 0.5, 1.0) - 0.5
                        1.0 + 0.1 * exp(-(dx / 0.08)^2)
                    end for ix in 1:N[1], _ in 1:N[2]
                ]
            end
            rel_l2 = sqrt(sum(abs2, rho_num .- rho_exact) / sum(abs2, rho_exact))
            @test rel_l2 < 5.0e-3
        end

        # Explicit 1D CPU vs KA parity check at Ma = 2.5
        s_cpu, s_ka = ntuple(2) do idx
            s = Simulation(
                CPU();
                dim = 1,
                N = 120,
                bounds = ((0.0, 1.0),),
                collision = HRRCollision(; tau = 0.502, sigma = 0.98),
                compressible = true,
                gamma = gamma,
                cubic_defect = true,
                shock_sensor = true,
                U0 = (1,),
                use_ka_on_cpu = (idx == 2),
            )
            init_fields!(
                s;
                rho = x -> 1.0 + 0.1 * exp(-((mod(x[1] - 0.5 + 0.5, 1.0) - 0.5) / 0.08)^2),
                u = (u_lab,),
                p = p0,
            )
            run_simulation!(s; nsteps = 40)
            s
        end
        ir1 = interior_ranges(s_cpu.grid)
        @test maximum(abs, @view(s_cpu.state.fields.rho[ir1...]) .- @view(s_ka.state.fields.rho[ir1...])) < 1.0e-12
        @test maximum(abs, @view(s_cpu.state.fields.p[ir1...]) .- @view(s_ka.state.fields.p[ir1...])) < 1.0e-12
        @test maximum(abs, @view(s_cpu.state.fields.u[ir1..., :]) .- @view(s_ka.state.fields.u[ir1..., :])) < 1.0e-12
    end

    @testset "1D3C Ma = 2.5 Supersonic MHD Inflow/Outflow & Shift-Wall Guard" begin
        gamma = 5 / 3
        a0 = 0.38
        p0 = a0 * a0 / gamma
        u_in = (2.5 * a0, 0.08, -0.05)
        B_in = (0.05, 0.04, -0.03)
        bcs_mhd = DomainBoundaries(
            1;
            faces = (
                SupersonicInflowBoundary(1.0, u_in, p0; B_in = B_in, dim = 1, n_comp = 3),
                ExtrapolationOutflowBoundary(),
            ),
        )
        sim = Simulation(
            CPU();
            dim = 1,
            n_comp = 3,
            N = 64,
            bounds = ((0.0, 1.0),),
            collision = HRRCollision(; tau = 0.55, sigma = 0.98),
            bcs = bcs_mhd,
            mhd = true,
            tau_g = 0.55,
            compressible = true,
            gamma = gamma,
            cubic_defect = true,
            shock_sensor = true,
            glm = true,
            U0 = (1,),
        )
        init_fields!(sim; rho = 1.0, u = u_in, p = p0, B = B_in)
        run_simulation!(sim; nsteps = 80)

        @test sim.work.floor_hits[1] == 0
        ir = interior_ranges(sim.grid)
        @test maximum(abs, @view(sim.state.fields.rho[ir...]) .- 1.0) < 1.0e-12
        @test maximum(abs, @view(sim.state.fields.p[ir...]) .- p0) < 1.0e-12
        for a in 1:3
            @test maximum(abs, @view(sim.state.fields.u[ir..., a]) .- u_in[a]) < 1.0e-12
            @test maximum(abs, @view(sim.state.fields.B[ir..., a]) .- B_in[a]) < 1.0e-12
        end

        @test_throws ArgumentError Simulation(
            CPU();
            dim = 2,
            N = (16, 16),
            bcs = DomainBoundaries(
                2;
                faces = (PeriodicBoundary(), PeriodicBoundary(), FreeSlipBoundary(), FreeSlipBoundary()),
            ),
            compressible = true,
            U0 = (0, 1),
        )
    end

    @testset "2D2C Ma = 2.5 Oblique Shock Reflection in Channel (U0 = (1, 0))" begin
        gamma = 1.4
        rho1 = 1.0
        a1 = 0.38
        p1 = rho1 * a1^2 / gamma
        ux1 = 2.5 * a1
        uy1 = 0.0
        beta1 = deg2rad(29.0)

        rho2, ux2, uy2, p2, theta = _oblique_shock_downstream(rho1, ux1, uy1, p1, beta1, -1.0, gamma)
        a2 = sqrt(gamma * p2 / rho2)
        M2 = hypot(ux2, uy2) / a2
        beta2 = _solve_weak_beta(M2, theta, gamma)
        rho3, ux3, uy3, p3, _ = _oblique_shock_downstream(rho2, ux2, uy2, p2, beta2, +1.0, gamma)
        @test abs(uy3) < 1.0e-10

        bcs = DomainBoundaries(
            2;
            faces = (
                SupersonicInflowBoundary(rho1, (ux1, uy1), p1; dim = 2),
                ExtrapolationOutflowBoundary(),
                FreeSlipBoundary(),
                SupersonicInflowBoundary(rho2, (ux2, uy2), p2; dim = 2),
            ),
        )
        Nx, Ny = 180, 60
        sim = Simulation(
            CPU();
            dim = 2,
            n_comp = 2,
            N = (Nx, Ny),
            bounds = ((0.0, 3.0), (0.0, 1.0)),
            collision = HRRCollision(; tau = 0.515, sigma = 0.98),
            bcs = bcs,
            compressible = true,
            gamma = gamma,
            cubic_defect = true,
            shock_sensor = true,
            U0 = (1, 0),
        )
        init_fields!(sim; rho = rho1, u = (ux1, uy1), p = p1)
        run_simulation!(sim; nsteps = 1200)

        @test sim.work.floor_hits[1] == 0
        ir = interior_ranges(sim.grid)
        p_int = @view(sim.state.fields.p[ir...])
        rho_int = @view(sim.state.fields.rho[ir...])
        u_int = @view(sim.state.fields.u[ir..., :])
        @test all(isfinite, rho_int)
        @test all(isfinite, p_int)
        @test all(isfinite, u_int)

        xs = [cell_coord(sim.grid, 1, ix) for ix in 1:Nx]
        ys = [cell_coord(sim.grid, 2, iy) for iy in 1:Ny]

        # Region 1 (upstream): x in [0.2, 0.6], y in [0.1, 0.4]
        i1 = findall(x -> 0.2 <= x <= 0.6, xs)
        j1 = findall(y -> 0.1 <= y <= 0.4, ys)
        p1_num = sum(@view(p_int[i1, j1])) / (length(i1) * length(j1))
        @test abs(p1_num - p1) / p1 < 0.01

        # Region 2 (post-incident): x in [1.2, 1.6], y in [0.65, 0.85]
        i2 = findall(x -> 1.2 <= x <= 1.6, xs)
        j2 = findall(y -> 0.65 <= y <= 0.85, ys)
        p2_num = sum(@view(p_int[i2, j2])) / (length(i2) * length(j2))
        @test abs((p2_num / p1) - (p2 / p1)) / (p2 / p1) < 0.05

        # Region 3 (post-reflected): x in [2.3, 2.8], y in [0.05, 0.20]
        i3 = findall(x -> 2.3 <= x <= 2.8, xs)
        j3 = findall(y -> 0.05 <= y <= 0.2, ys)
        p3_num = sum(@view(p_int[i3, j3])) / (length(i3) * length(j3))
        uy3_num = sum(@view(u_int[i3, j3, 2])) / (length(i3) * length(j3))
        @test abs((p3_num / p1) - (p3 / p1)) / (p3 / p1) < 0.06
        @test abs(uy3_num) < 0.02
    end

    @testset "M1C: Non-unit density sponge, compressible outflow sponge, and SmagorinskyLES" begin
        # 1) Isothermal ExtrapolationOutflowBoundary sponge at rho = 3.5 preserves rho with rho_ref=3.5 or rho_ref=nothing
        for rr in (3.5, nothing)
            bcs_iso = DomainBoundaries(
                1;
                faces = (
                    RegularizedOutflowBoundary(; rho_out = 3.5),
                    ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.8, rho_ref = rr),
                ),
            )
            s_iso = Simulation(
                CPU();
                dim = 1, n_comp = 1, N = 24, bounds = ((0.0, 1.0),),
                collision = BGKCollision(; tau = 0.8), bcs = bcs_iso, compressible = false,
            )
            init_fields!(s_iso; rho = 3.5, u = (0.02,))
            run_simulation!(s_iso; nsteps = 6)
            ir1 = interior_ranges(s_iso.grid)
            @test maximum(abs, @view(s_iso.state.fields.rho[ir1...]) .- 3.5) < 0.05
        end

        # 2) Compressible :hermite ExtrapolationOutflowBoundary sponge damps outward pulse
        bcs_comp = DomainBoundaries(
            1;
            faces = (
                SupersonicInflowBoundary(2.0, (0.25,), 0.4; dim = 1),
                ExtrapolationOutflowBoundary(; sponge_width = 5, sigma_sponge = 0.6),
            ),
        )
        s_comp = Simulation(
            CPU();
            dim = 1, n_comp = 1, N = 32, bounds = ((0.0, 1.0),),
            collision = HRRCollision(; tau = 0.7), bcs = bcs_comp, compressible = true, gamma = 5 / 3,
        )
        init_fields!(s_comp; rho = 2.0, u = x -> (0.25 + 0.03 * exp(-((x[1] - 0.8) / 0.08)^2),), p = 0.4)
        run_simulation!(s_comp; nsteps = 8)
        ir_c = interior_ranges(s_comp.grid)
        @test all(isfinite, @view(s_comp.state.fields.rho[ir_c...]))
        @test maximum(abs, @view(s_comp.state.fields.rho[ir_c...]) .- 2.0) < 0.3

        # 3) SmagorinskyLES alters compressible :hermite dissipation compared to NoTurbulenceModel
        s_no_les = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)),
            collision = HRRCollision(; tau = 0.65), compressible = true, les = NoTurbulenceModel(),
        )
        s_les = Simulation(
            CPU();
            dim = 2, n_comp = 2, N = (16, 16), bounds = ((0.0, 1.0), (0.0, 1.0)),
            collision = HRRCollision(; tau = 0.65), compressible = true, les = SmagorinskyLES(; Cs = 0.2),
        )
        for s in (s_no_les, s_les)
            init_fields!(
                s;
                rho = 1.0,
                u = x -> (0.15 * sin(2 * pi * x[2]), 0.1 * sin(2 * pi * x[1])),
                p = 0.3,
            )
            run_simulation!(s; nsteps = 5)
        end
        ir2 = interior_ranges(s_no_les.grid)
        @test maximum(abs, @view(s_les.state.fields.u[ir2..., :]) .- @view(s_no_les.state.fields.u[ir2..., :])) > 1.0e-7
    end
end
