using Test
using KernelAbstractions
using StaticArrays
using LingXiaoLBM

function _init_tgv_chapman_enskog!(sim::Simulation, U0::Float64, bounds)
    grid = sim.grid
    lat = sim.lattice
    h = grid.halo
    Q = length(lat.w)
    dx = grid.dx
    tau = collision_tau(sim.collision)
    f_src = active_src(sim.state.f, sim.parity)
    f_dst = active_dst(sim.state.f, sim.parity)
    fields = sim.state.fields
    z_vec = zero(SVector{3, Float64})

    for I in CartesianIndices(interior_ranges(grid))
        x = SVector{3, Float64}(ntuple(d -> cell_coord(grid, d, I[d] - h), 3))
        ux = U0 * sin(x[1]) * cos(x[2]) * cos(x[3])
        uy = -U0 * cos(x[1]) * sin(x[2]) * cos(x[3])
        uz = 0.0
        u_val = SVector{3, Float64}(ux, uy, uz)
        rho_val = 1.0 + (U0 * U0 / (16.0 * lat.cs2)) * (cos(2x[1]) + cos(2x[2])) * (cos(2x[3]) + 2.0)
        p_val = rho_val * lat.cs2

        fields.rho[I] = rho_val
        fields.p[I] = p_val
        fields.u[I, 1] = ux
        fields.u[I, 2] = uy
        fields.u[I, 3] = uz

        # Lattice-unit symmetric strain-rate tensor S_{αβ} = dx * ∂_{(α} u_{β)}
        s_xx = dx * U0 * cos(x[1]) * cos(x[2]) * cos(x[3])
        s_yy = -s_xx
        s_xz = -0.5 * dx * U0 * sin(x[1]) * cos(x[2]) * sin(x[3])
        s_yz = 0.5 * dx * U0 * cos(x[1]) * sin(x[2]) * sin(x[3])
        S = SMatrix{3, 3, Float64, 9}(
            s_xx, 0.0, s_xz,
            0.0, s_yy, s_yz,
            s_xz, s_yz, 0.0,
        )

        pi_dev = compute_stress_deviator(
            rho_val, u_val, p_val, z_vec, z_vec, 1.0, lat.cs2, Val(3), Val(false), Val(false)
        )
        for q in 1:Q
            feq = equilibrium_hydro(lat, q, rho_val, u_val, pi_dev, Val(false))
            h2_S = 0.0
            for α in 1:3, β in 1:3
                h2_S += hermite2(lat, q, α, β) * S[α, β]
            end
            f_src[I, q] = feq - (tau - 1.0) * rho_val * lat.inv_cs2 * lat.w[q] * h2_S
        end
    end
    copyto!(f_dst, f_src)
    apply_population_bcs!(f_src, fields.rho, fields.u, grid, lat, sim.bcs, Val(3), sim.backend)
    apply_velocity_bcs!(fields.u, grid, sim.bcs, Val(3), sim.backend)
    return sim
end

@testset "3D Taylor-Green Vortex Decay & Spatial Convergence" begin
    @testset "Viscous Dissipation Rate (< 1% error across 4 collisions & D3Q19/D3Q27)" begin
        N = 32
        U0 = 1.0e-3
        tau = 0.8
        k_lat = 2 * pi / N
        bounds = ((0.0, 2 * pi), (0.0, 2 * pi), (0.0, 2 * pi))
        u_ic = x -> (U0 * sin(x[1]) * cos(x[2]) * cos(x[3]), -U0 * cos(x[1]) * sin(x[2]) * cos(x[3]), 0.0)

        for lat in (D3Q19(), D3Q27()),
                coll in (
                    BGKCollision(; tau = tau),
                    TRTCollision(; tau = tau),
                    MRTCollision(; tau = tau),
                    HRRCollision(; tau = tau, sigma = 0.98),
                )
            sim = Simulation(
                CPU(); dim = 3, N = (N, N, N), bounds = bounds, lattice = lat, collision = coll
            )
            rho_ic = x -> 1.0 + (U0 * U0 / (16.0 * lat.cs2)) * (cos(2x[1]) + cos(2x[2])) * (cos(2x[3]) + 2.0)
            init_fields!(sim; rho = rho_ic, u = u_ic)

            ir = interior_ranges(sim.grid)
            run_simulation!(sim; nsteps = 30)
            Ek1 = 0.5 * sum(
                @view(sim.state.fields.rho[ir...]) .* (
                    @view(sim.state.fields.u[ir..., 1]) .^ 2 .+
                        @view(sim.state.fields.u[ir..., 2]) .^ 2 .+
                        @view(sim.state.fields.u[ir..., 3]) .^ 2
                ),
            )
            run_simulation!(sim; nsteps = 120)
            Ek2 = 0.5 * sum(
                @view(sim.state.fields.rho[ir...]) .* (
                    @view(sim.state.fields.u[ir..., 1]) .^ 2 .+
                        @view(sim.state.fields.u[ir..., 2]) .^ 2 .+
                        @view(sim.state.fields.u[ir..., 3]) .^ 2
                ),
            )

            nu_exact = lat.cs2 * (tau - 0.5)
            nu_fit = -log(Ek2 / Ek1) / (6.0 * k_lat * k_lat * 120.0)
            @test abs(nu_fit - nu_exact) / nu_exact < 0.01
        end
    end

    @testset "2nd-Order Spatial Convergence (16^3 -> 32^3 diffusive scaling)" begin
        tau = 0.8
        bounds = ((0.0, 2 * pi), (0.0, 2 * pi), (0.0, 2 * pi))
        lat = D3Q27()
        nu = lat.cs2 * (tau - 0.5)

        for coll in (TRTCollision(; tau = tau), HRRCollision(; tau = tau, sigma = 0.98))
            errs = Float64[]
            for (N, nsteps, U0) in ((16, 32, 1.0e-7), (32, 128, 0.5e-7))
                sim = Simulation(
                    CPU(); dim = 3, N = (N, N, N), bounds = bounds, lattice = lat, collision = coll
                )
                _init_tgv_chapman_enskog!(sim, U0, bounds)
                run_simulation!(sim; nsteps = nsteps)

                k_lat = 2 * pi / N
                decay = exp(-3.0 * nu * k_lat * k_lat * nsteps)
                ir = interior_ranges(sim.grid)
                h = sim.grid.halo
                sq_err = 0.0
                sq_ref = 0.0
                for I in CartesianIndices(ir)
                    x = SVector{3, Float64}(ntuple(d -> cell_coord(sim.grid, d, I[d] - h), 3))
                    ux_ex = U0 * decay * sin(x[1]) * cos(x[2]) * cos(x[3])
                    uy_ex = -U0 * decay * cos(x[1]) * sin(x[2]) * cos(x[3])
                    ux_n = sim.state.fields.u[I, 1]
                    uy_n = sim.state.fields.u[I, 2]
                    uz_n = sim.state.fields.u[I, 3]
                    sq_err += (ux_n - ux_ex)^2 + (uy_n - uy_ex)^2 + uz_n^2
                    sq_ref += ux_ex^2 + uy_ex^2
                end
                push!(errs, sqrt(sq_err / sq_ref))
            end
            order = log2(errs[1] / errs[2])
            @test order >= 1.9
        end
    end
end
