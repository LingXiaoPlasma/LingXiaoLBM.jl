using Test
using KernelAbstractions: CPU
using LingXiaoLBM

function _sod_pressure_f(p::Float64, rho_k::Float64, p_k::Float64, a_k::Float64, gamma::Float64)
    if p > p_k
        A = 2.0 / ((gamma + 1.0) * rho_k)
        B = (gamma - 1.0) / (gamma + 1.0) * p_k
        q = sqrt(A / (p + B))
        f = (p - p_k) * q
        df = q * (1.0 - 0.5 * (p - p_k) / (p + B))
        return f, df
    else
        pr = p / p_k
        f = (2.0 * a_k / (gamma - 1.0)) * (pr^((gamma - 1.0) / (2.0 * gamma)) - 1.0)
        df = (1.0 / (rho_k * a_k)) * pr^(-(gamma + 1.0) / (2.0 * gamma))
        return f, df
    end
end

function exact_sod_profile(
        x::AbstractVector{Float64}, t::Float64;
        x0::Float64 = 0.5, gamma::Float64 = 1.4,
        rhoL::Float64 = 1.0, uL::Float64 = 0.0, pL::Float64 = 1.0,
        rhoR::Float64 = 0.125, uR::Float64 = 0.0, pR::Float64 = 0.1,
    )
    aL = sqrt(gamma * pL / rhoL)
    aR = sqrt(gamma * pR / rhoR)
    p_star = 0.5 * (pL + pR)
    for _ in 1:50
        fL, dfL = _sod_pressure_f(p_star, rhoL, pL, aL, gamma)
        fR, dfR = _sod_pressure_f(p_star, rhoR, pR, aR, gamma)
        res = fL + fR + uR - uL
        p_next = max(1.0e-12, p_star - res / (dfL + dfR))
        if abs(p_next - p_star) / (p_next + p_star) < 1.0e-13
            p_star = p_next
            break
        end
        p_star = p_next
    end
    fL, _ = _sod_pressure_f(p_star, rhoL, pL, aL, gamma)
    fR, _ = _sod_pressure_f(p_star, rhoR, pR, aR, gamma)
    u_star = 0.5 * (uL + uR) + 0.5 * (fR - fL)

    n = length(x)
    rho_ex = similar(x)
    u_ex = similar(x)
    p_ex = similar(x)
    gp1 = gamma + 1.0
    gm1 = gamma - 1.0
    g_ratio = gm1 / gp1

    for i in 1:n
        xi = (x[i] - x0) / t
        if xi <= u_star
            if p_star > pL
                SL = uL - aL * sqrt((gp1 / (2.0 * gamma)) * (p_star / pL) + gm1 / (2.0 * gamma))
                if xi <= SL
                    rho_ex[i], u_ex[i], p_ex[i] = rhoL, uL, pL
                else
                    rho_ex[i] = rhoL * ((p_star / pL + g_ratio) / (g_ratio * p_star / pL + 1.0))
                    u_ex[i] = u_star
                    p_ex[i] = p_star
                end
            else
                SHL = uL - aL
                a_star_L = aL * (p_star / pL)^(gm1 / (2.0 * gamma))
                STL = u_star - a_star_L
                if xi <= SHL
                    rho_ex[i], u_ex[i], p_ex[i] = rhoL, uL, pL
                elseif xi >= STL
                    rho_ex[i] = rhoL * (p_star / pL)^(1.0 / gamma)
                    u_ex[i] = u_star
                    p_ex[i] = p_star
                else
                    u_ex[i] = (2.0 / gp1) * (aL + 0.5 * gm1 * uL + xi)
                    a = (2.0 / gp1) * (aL + 0.5 * gm1 * (uL - xi))
                    rho_ex[i] = rhoL * (a / aL)^(2.0 / gm1)
                    p_ex[i] = pL * (a / aL)^(2.0 * gamma / gm1)
                end
            end
        else
            if p_star > pR
                SR = uR + aR * sqrt((gp1 / (2.0 * gamma)) * (p_star / pR) + gm1 / (2.0 * gamma))
                if xi >= SR
                    rho_ex[i], u_ex[i], p_ex[i] = rhoR, uR, pR
                else
                    rho_ex[i] = rhoR * ((p_star / pR + g_ratio) / (g_ratio * p_star / pR + 1.0))
                    u_ex[i] = u_star
                    p_ex[i] = p_star
                end
            else
                SHR = uR + aR
                a_star_R = aR * (p_star / pR)^(gm1 / (2.0 * gamma))
                STR = u_star + a_star_R
                if xi >= SHR
                    rho_ex[i], u_ex[i], p_ex[i] = rhoR, uR, pR
                elseif xi <= STR
                    rho_ex[i] = rhoR * (p_star / pR)^(1.0 / gamma)
                    u_ex[i] = u_star
                    p_ex[i] = p_star
                else
                    u_ex[i] = (2.0 / gp1) * (-aR + 0.5 * gm1 * uR + xi)
                    a = (2.0 / gp1) * (aR - 0.5 * gm1 * (uR - xi))
                    rho_ex[i] = rhoR * (a / aR)^(2.0 / gm1)
                    p_ex[i] = pR * (a / aR)^(2.0 * gamma / gm1)
                end
            end
        end
    end
    return rho_ex, u_ex, p_ex
end

@testset "M8: Cubic-Moment Correction, Shock Sensor & 1D1C Sod Shock Tube" begin
    @testset "Cubic defect identity on D1Q3/D2Q9" begin
        @test delta_Q_diag(1.2, 0.25, 0.3, 1.0 / 3.0) ≈
            1.2 * 0.25^3 + 3.0 * (0.3 - 1.2 / 3.0) * 0.25
    end

    @testset "1D1C Sod Shock Tube vs Exact Riemann Solver (Nx = 400)" begin
        gamma = 1.4
        Nx = 400
        t_phys = 0.2
        Su = 2.5
        nsteps = round(Int, Nx * Su * t_phys)
        bcs = DomainBoundaries(1; faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary()))
        sim = Simulation(
            CPU();
            dim = 1,
            N = Nx,
            bounds = ((0.0, 1.0),),
            collision = HRRCollision(; tau = 0.502, sigma = 0.98),
            bcs = bcs,
            compressible = true,
            gamma = gamma,
            prandtl = 0.71,
            cubic_defect = true,
            shock_sensor = true,
        )
        init_fields!(
            sim;
            rho = x -> x[1] < 0.5 ? 1.0 : 0.125,
            u = 0.0,
            p = x -> (x[1] < 0.5 ? 1.0 : 0.1) / (Su * Su),
        )
        run_simulation!(sim; nsteps = nsteps)

        @test sim.work.floor_hits[1] == 0
        ir = interior_ranges(sim.grid)
        x = [cell_coord(sim.grid, 1, ix) for ix in 1:Nx]
        rho_num = sim.state.fields.rho[ir...]
        u_num = sim.state.fields.u[ir..., 1] .* Su
        p_num = sim.state.fields.p[ir...] .* (Su * Su)
        s_num = sim.state.fields.shock_sensor[ir...]

        rho_ex, u_ex, p_ex = exact_sod_profile(x, t_phys; gamma = gamma)
        l1_rho = sum(abs, rho_num .- rho_ex) / sum(rho_ex)
        l1_p = sum(abs, p_num .- p_ex) / sum(p_ex)
        l1_u = sum(abs, u_num .- u_ex) / Nx

        @test l1_rho < 0.02
        @test l1_p < 0.02
        @test l1_u < 0.03
        @test sum(abs, diff(rho_num)) < 1.65
        # Shock sensor stays off in smooth undisturbed plateaus and activates across the shock
        @test maximum(s_num) > 0.1
        @test maximum(s_num[1:20]) == 0.0
        @test maximum(s_num[(end - 20):end]) == 0.0
    end

    @testset "CPU Polyester vs KA Parity on 1D1C Sod" begin
        Nx = 100
        Su = 2.5
        bcs = DomainBoundaries(1; faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary()))
        sims = map((false, true)) do use_ka
            s = Simulation(
                CPU();
                dim = 1,
                N = Nx,
                bounds = ((0.0, 1.0),),
                collision = HRRCollision(; tau = 0.502, sigma = 0.98),
                bcs = bcs,
                compressible = true,
                gamma = 1.4,
                cubic_defect = true,
                shock_sensor = true,
                use_ka_on_cpu = use_ka,
            )
            init_fields!(
                s;
                rho = x -> x[1] < 0.5 ? 1.0 : 0.125,
                u = 0.0,
                p = x -> (x[1] < 0.5 ? 1.0 : 0.1) / (Su * Su),
            )
            run_simulation!(s; nsteps = 50)
            s
        end
        ir = interior_ranges(sims[1].grid)
        @test sims[1].work.floor_hits[1] == 0
        @test sims[2].work.floor_hits[1] == 0
        @test maximum(abs, sims[1].state.fields.rho[ir...] .- sims[2].state.fields.rho[ir...]) < 1.0e-12
        @test maximum(abs, sims[1].state.fields.u[ir..., 1] .- sims[2].state.fields.u[ir..., 1]) < 1.0e-12
        @test maximum(abs, sims[1].state.fields.p[ir...] .- sims[2].state.fields.p[ir...]) < 1.0e-12
        @test maximum(abs, sims[1].state.fields.E_tot[ir...] .- sims[2].state.fields.E_tot[ir...]) < 1.0e-12
        @test maximum(abs, sims[1].state.fields.shock_sensor[ir...] .- sims[2].state.fields.shock_sensor[ir...]) < 1.0e-12
    end

    @testset "Discrete Mass, Momentum & Total Energy Conservation (< 1e-12)" begin
        Nx = 200
        Su = 2.5
        sim = Simulation(
            CPU();
            dim = 1,
            N = Nx,
            bounds = ((0.0, 1.0),),
            collision = HRRCollision(; tau = 0.502, sigma = 0.98),
            compressible = true,
            gamma = 1.4,
            cubic_defect = true,
            shock_sensor = true,
        )
        init_fields!(
            sim;
            rho = x -> (0.25 <= x[1] < 0.75) ? 1.0 : 0.125,
            u = 0.0,
            p = x -> ((0.25 <= x[1] < 0.75) ? 1.0 : 0.1) / (Su * Su),
        )
        ir = interior_ranges(sim.grid)
        M0 = sum(@view sim.state.fields.rho[ir...])
        P0 = sum(@view(sim.state.fields.rho[ir...]) .* @view(sim.state.fields.u[ir..., 1]))
        E0 = sum(@view sim.state.fields.E_tot[ir...])

        run_simulation!(sim; nsteps = 100)

        M1 = sum(@view sim.state.fields.rho[ir...])
        P1 = sum(@view(sim.state.fields.rho[ir...]) .* @view(sim.state.fields.u[ir..., 1]))
        E1 = sum(@view sim.state.fields.E_tot[ir...])

        @test sim.work.floor_hits[1] == 0
        @test abs(M1 - M0) / abs(M0) < 1.0e-12
        @test abs(P1 - P0) < 1.0e-12
        @test abs(E1 - E0) / abs(E0) < 1.0e-12
    end
end
