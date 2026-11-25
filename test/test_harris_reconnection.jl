using KernelAbstractions: CPU
using LingXiaoLBM
using Test

"""
    _run_harris_case(; n_comp, N, nsteps, Bg = 0.0, use_ka_on_cpu = false)

Run a 2D compressible resistive Harris current sheet benchmark (`2D2C` when
`n_comp == 2`, `2D3C` guide-field reconnection when `n_comp == 3` with out-of-plane
`Bg`) and return summary diagnostics for growth, symmetry, divergence, and
conservation checks.
"""
function _run_harris_case(;
        n_comp::Int,
        N::Tuple{Int, Int},
        nsteps::Int,
        Bg::Float64 = 0.0,
        use_ka_on_cpu::Bool = false,
    )
    Lx = 12.8
    Ly = 6.4
    lam = 0.5
    B0 = 0.13
    T0 = 0.65
    rho_inf = 0.6
    R_gas = 1.0 / 3.0
    gamma = 5.0 / 3.0
    psi0 = 0.06 * B0 * lam
    kx = 2.0 * pi / Lx
    ky = pi / Ly

    w_y = ConductingWallBoundary(ntuple(_ -> 0.0, n_comp); Bn_wall = 0.0)
    bcs = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w_y, w_y))

    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = n_comp,
        N = N,
        bounds = ((-Lx / 2, Lx / 2), (-Ly / 2, Ly / 2)),
        collision = HRRCollision(; tau = 0.54, sigma = 0.95),
        bcs = bcs,
        mhd = true,
        tau_g = 0.518,
        compressible = true,
        gamma = gamma,
        R_gas = R_gas,
        cubic_defect = true,
        shock_sensor = false,
        glm = true,
        use_ka_on_cpu = use_ka_on_cpu,
    )

    rho_fn = x -> rho_inf + (B0 * B0 / (2.0 * R_gas * T0)) * sech(x[2] / lam)^2
    p_fn = x -> rho_fn(x) * R_gas * T0
    B_fn = if n_comp == 2
        x -> (
            B0 * tanh(x[2] / lam) - psi0 * ky * cos(kx * x[1]) * sin(ky * x[2]),
            psi0 * kx * sin(kx * x[1]) * cos(ky * x[2]),
        )
    else
        x -> (
            B0 * tanh(x[2] / lam) - psi0 * ky * cos(kx * x[1]) * sin(ky * x[2]),
            psi0 * kx * sin(kx * x[1]) * cos(ky * x[2]),
            Bg,
        )
    end

    init_fields!(sim; rho = rho_fn, u = ntuple(_ -> 0.0, n_comp), p = p_fn, B = B_fn)

    mass0 = compute_total_mass(sim)
    energy0 = compute_total_energy(sim)
    rec0 = compute_reconnection_rate(sim; x_point = (0.0, 0.0))

    ir = interior_ranges(sim.grid)
    nx, ny = N
    jx_lo = nx ÷ 2
    jx_hi = jx_lo + 1
    jy_lo = ny ÷ 2
    jy_hi = jy_lo + 1
    ix_lo = ir[1][jx_lo]
    ix_hi = ix_lo + 1
    iy_lo = ir[2][jy_lo]
    iy_hi = iy_lo + 1

    flux0 = rec0.reconnected_flux
    flux_series = Float64[flux0]
    jz_x_peak = abs(rec0.Jz_xpoint)

    stride = max(1, nsteps ÷ 5)
    remaining = nsteps
    while remaining > 0
        chunk = min(stride, remaining)
        run_simulation!(sim; nsteps = chunk)
        remaining -= chunk
        rec = compute_reconnection_rate(sim; x_point = (0.0, 0.0))
        push!(flux_series, rec.reconnected_flux)
        jz_x_peak = max(jz_x_peak, abs(rec.Jz_xpoint))
    end

    B = sim.state.fields.B
    u = sim.state.fields.u
    J = compute_current_density_field(sim)

    jz_X = 0.25 * (
        abs(J[jx_lo, jy_lo, 3]) + abs(J[jx_hi, jy_lo, 3]) +
            abs(J[jx_lo, jy_hi, 3]) + abs(J[jx_hi, jy_hi, 3])
    )
    jz_O = 0.25 * (
        abs(J[1, jy_lo, 3]) + abs(J[nx, jy_lo, 3]) +
            abs(J[1, jy_hi, 3]) + abs(J[nx, jy_hi, 3])
    )

    sym_ux = maximum(ix -> abs(u[ix, iy_lo, 1] + u[ir[1][end] - (ix - ir[1][1]), iy_lo, 1]), ir[1])
    sym_By = maximum(ix -> abs(B[ix, iy_lo, 2] + B[ir[1][end] - (ix - ir[1][1]), iy_lo, 2]), ir[1])
    _, _, rel_divB = divergence_B_l2(B, sim.grid)

    dm = abs(compute_total_mass(sim) - mass0) / mass0
    de = abs(compute_total_energy(sim) - energy0) / energy0

    uy_top = minimum(@view(u[ir[1], ir[2][end] - ny ÷ 4, 2]))
    uy_bot = maximum(@view(u[ir[1], ir[2][1] + ny ÷ 4, 2]))
    ux_right = maximum(@view(u[ix_hi:ir[1][end], iy_lo:iy_hi, 1]))
    ux_left = minimum(@view(u[ir[1][1]:ix_lo, iy_lo:iy_hi, 1]))

    # Island topology across the X-point and O-point cuts
    By_right_mean = sum(@view(B[ix_hi:ir[1][end], iy_lo:iy_hi, 2])) / (2 * jx_lo)
    By_left_mean = sum(@view(B[ir[1][1]:ix_lo, iy_lo:iy_hi, 2])) / (2 * jx_lo)
    Bx_upper_O = B[ir[1][1], iy_hi, 1]
    Bx_lower_O = B[ir[1][1], iy_lo, 1]

    uz_max = n_comp == 3 ? maximum(abs, @view(u[ir[1], ir[2], 3])) : 0.0
    Bz_dev_max = n_comp == 3 ? maximum(x -> abs(x - Bg), @view(B[ir[1], ir[2], 3])) : 0.0

    return (;
        sim,
        hits = sim.work.floor_hits[1],
        flux_series,
        flux_ratio = flux_series[end] / flux0,
        jz_x0 = abs(rec0.Jz_xpoint),
        jz_x_peak,
        xo_ratio = jz_X / jz_O,
        sym = max(sym_ux, sym_By),
        rel_divB,
        dm,
        de,
        uy_top,
        uy_bot,
        ux_left,
        ux_right,
        By_right_mean,
        By_left_mean,
        Bx_upper_O,
        Bx_lower_O,
        uz_max,
        Bz_dev_max,
    )
end

@testset "M15: 2D2C & 2D3C Resistive Harris Sheet Tearing & Reconnection" begin
    @testset "2D2C Resistive Harris Tearing (192x96)" begin
        res = _run_harris_case(; n_comp = 2, N = (192, 96), nsteps = 2500)
        @test res.hits == 0
        @test all(i -> res.flux_series[i + 1] > res.flux_series[i], 1:(length(res.flux_series) - 1))
        @test res.flux_ratio > 1.7
        @test res.jz_x_peak > res.jz_x0
        @test res.xo_ratio > 1.45
        @test res.uy_top < -1.0e-4 && res.uy_bot > 1.0e-4
        @test res.ux_right > 1.0e-3 && res.ux_left < -1.0e-3
        @test res.By_right_mean > 0.0 && res.By_left_mean < 0.0
        @test res.Bx_upper_O > 0.0 && res.Bx_lower_O < 0.0
        @test res.sym < 1.0e-12
        @test res.rel_divB < 1.0e-3
        @test res.dm < 1.0e-11
        @test res.de < 1.0e-11
    end

    @testset "2D3C Guide-Field Resistive Harris Reconnection (144x72, Bg = 0.065)" begin
        res = _run_harris_case(; n_comp = 3, N = (144, 72), nsteps = 2200, Bg = 0.065)
        @test res.hits == 0
        @test all(i -> res.flux_series[i + 1] > res.flux_series[i], 1:(length(res.flux_series) - 1))
        @test res.flux_ratio > 1.85
        @test res.jz_x_peak > res.jz_x0
        @test res.xo_ratio > 1.35
        @test res.uz_max > 1.0e-5
        @test res.Bz_dev_max > 1.0e-4
        @test res.sym < 1.0e-12
        @test res.rel_divB < 1.0e-3
        @test res.dm < 1.0e-11
        @test res.de < 1.0e-11
    end

    @testset "CPU Polyester vs KA Kernel Parity (2D3C Short Run)" begin
        res_cpu = _run_harris_case(; n_comp = 3, N = (64, 32), nsteps = 40, Bg = 0.065, use_ka_on_cpu = false)
        res_ka = _run_harris_case(; n_comp = 3, N = (64, 32), nsteps = 40, Bg = 0.065, use_ka_on_cpu = true)
        ir = interior_ranges(res_cpu.sim.grid)
        @test maximum(abs, @view(res_cpu.sim.state.fields.rho[ir...]) .- @view(res_ka.sim.state.fields.rho[ir...])) < 1.0e-13
        @test maximum(abs, @view(res_cpu.sim.state.fields.u[ir..., :]) .- @view(res_ka.sim.state.fields.u[ir..., :])) < 1.0e-13
        @test maximum(abs, @view(res_cpu.sim.state.fields.B[ir..., :]) .- @view(res_ka.sim.state.fields.B[ir..., :])) < 1.0e-13
    end

    GC.gc()
end
