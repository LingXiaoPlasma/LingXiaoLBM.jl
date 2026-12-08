# Scaled 2D Global Magnetosphere Benchmark (Vectorial Compressible MHD LBM)
#
# Matches the dimensionless geometry, plasma beta, Mach numbers, shielded 2D line dipole,
# subsolar/shell diagnostics, and binary snapshot schema of
# `LingXiaoFluid.jl/examples/scaled_magnetosphere_mhd.jl` (`ideal` case) and
# `LingXiaoPIC.jl/examples/scaled_magnetosphere_hybrid.jl` using `LingXiaoLBM`'s
# `:vectorial` Jin-Xin/Bouchut compressible MHD scheme with Boris Alfven limiter (`boris_cA`),
# Lattice-Dedner GLM divergence cleaning, `LineDipole2D` split background field, and
# `:magnetosphere_inner` circular boundary.
#
# Supported cases (`CASES` env var, comma-separated):
#   - `vectorial`:            2D2C `:vectorial` + `magnetic_bc = :conducting` (B1_n = 0, d_n B1_t = 0)
#   - `vectorial_insulating`: 2D2C `:vectorial` + `magnetic_bc = :insulating` (line-tied B1 = 0)
#   - `vectorial_nested`:     2D2C `:vectorial` with 2-level 2:1 `NestedRefinementConfig`
#
# Run standalone:
#   julia --project=LingXiaoLBM.jl LingXiaoLBM.jl/examples/scaled_magnetosphere_lbm.jl

using KernelAbstractions: CPU
using LingXiaoLBM
using Printf
using StaticArrays

include(joinpath(@__DIR__, "example_utils.jl"))

function _parse_bool_env(key::String, default::Bool)
    val = lowercase(strip(get(ENV, key, default ? "true" : "false")))
    return val in ("1", "true", "yes", "on")
end

"""
    _shielded_delta_B(x, y, z, m_dip, B_imf_vec, r1, r2)

Initial perturbation field `δB(t = 0) = ∇×((g(r) - 1) A_z ẑ) + B_imf` such that
`B_tot(0) = B0 + δB(0)` is divergence-free everywhere, equals the unshielded 2D
line dipole + `B_imf` for `r <= r1`, and equals `B_imf` identically for `r >= r2`,
matching `LingXiaoFluid.jl` and `LingXiaoPIC.jl`.
"""
function _shielded_delta_B(
        x::Real, y::Real, z::Real, m_dip::Real, B_imf_vec::NTuple{3, Float64}, r1::Real, r2::Real,
    )
    xf = Float64(x)
    yf = Float64(y)
    r = hypot(xf, yf)
    if r <= r1 || r < 1.0e-12
        return B_imf_vec
    end
    r2_inv = 1.0 / (r * r)
    r4_inv = r2_inv * r2_inv
    Az = Float64(m_dip) * xf * r2_inv
    b0x = -2.0 * Float64(m_dip) * xf * yf * r4_inv
    b0y = Float64(m_dip) * (xf * xf - yf * yf) * r4_inv
    if r >= r2
        w = -1.0
        dg_dr = 0.0
    else
        s = (r - r1) / (r2 - r1)
        g = 1.0 - s^3 * (10.0 - 15.0 * s + 6.0 * s^2)
        w = g - 1.0
        dg_dr = -30.0 * s^2 * (1.0 - s)^2 / (r2 - r1)
    end
    coeff = Az * dg_dr / r
    return (
        B_imf_vec[1] + w * b0x + coeff * yf,
        B_imf_vec[2] + w * b0y - coeff * xf,
        B_imf_vec[3],
    )
end

@inline function _sw_taper(x::Float64, y::Float64, R_mp_init::Float64, tanh_width::Float64)
    return 0.5 * (1.0 + tanh((hypot(x, y) - R_mp_init) / tanh_width))
end

function _compute_curl_z_2d(bx1::Matrix{Float64}, by1::Matrix{Float64}, dx::Float64)
    nx, ny = size(bx1)
    jz = zeros(Float64, nx, ny)
    inv_2dx = 0.5 / dx
    @inbounds for j in 2:(ny - 1), i in 2:(nx - 1)
        jz[i, j] = (by1[i + 1, j] - by1[i - 1, j]) * inv_2dx -
            (bx1[i, j + 1] - bx1[i, j - 1]) * inv_2dx
    end
    return jz
end

function _compute_subsolar_metrics(
        xr::Vector{Float64}, yr::Vector{Float64},
        ni_norm::Matrix{Float64}, ux::Matrix{Float64}, by_tot::Matrix{Float64},
        R_body::Float64, imf_sign::Float64, u_sw::Float64,
    )
    abs_y = abs.(yr)
    min_ay = minimum(abs_y)
    j_rows = findall(v -> abs(v - min_ay) <= 1.0e-9 + 1.0e-6, abs_y)
    nx = length(xr)

    x_bs = NaN
    x_mp = NaN
    prev_by = NaN
    prev_x = NaN

    for i in 1:nx
        x = xr[i]
        x >= -R_body && break
        ni_c = sum(@view ni_norm[i, j_rows]) / length(j_rows)
        ux_c = sum(@view ux[i, j_rows]) / length(j_rows)
        by_c = sum(@view by_tot[i, j_rows]) / length(j_rows)

        if isnan(x_bs) && ni_c >= 1.5
            x_bs = x
        end
        if imf_sign < 0.0
            if !isnan(prev_by) && prev_by <= 0.0 && by_c > 0.0
                alpha = abs(prev_by) / max(1.0e-30, abs(prev_by) + abs(by_c))
                x_mp = prev_x + alpha * (x - prev_x)
            end
        elseif isnan(x_mp) && !isnan(x_bs) && ux_c <= 0.25 * u_sw
            x_mp = x
        end
        prev_by = by_c
        prev_x = x
    end
    return x_bs, x_mp
end

function _write_magnetosphere_snapshot_bin(
        path::String,
        xr::Vector{Float64}, yr::Vector{Float64},
        ni_norm::Matrix{Float64}, ne_norm::Matrix{Float64},
        rhoq_norm::Matrix{Float64}, epar_norm::Matrix{Float64},
        bx::Matrix{Float64}, by::Matrix{Float64}, bz::Matrix{Float64},
        ex::Matrix{Float64}, ey::Matrix{Float64}, ez::Matrix{Float64},
        R_body::Float64, R_collar::Float64,
    )
    nx, ny = size(ni_norm)
    open(path, "w") do io
        write(
            io,
            Float64(nx), Float64(ny),
            Float64(first(xr)), Float64(last(xr)),
            Float64(first(yr)), Float64(last(yr)),
            R_body, R_collar,
        )
        write(io, Matrix{Float64}(ni_norm))
        write(io, Matrix{Float64}(ne_norm))
        write(io, Matrix{Float64}(rhoq_norm))
        write(io, Matrix{Float64}(epar_norm))
        write(io, Matrix{Float64}(bx))
        write(io, Matrix{Float64}(by))
        write(io, Matrix{Float64}(bz))
        write(io, Matrix{Float64}(ex))
        write(io, Matrix{Float64}(ey))
        write(io, Matrix{Float64}(ez))
    end
    return path
end

function _compute_lbm_diagnostics(sim::Simulation, params)
    grid = sim.grid
    ir = interior_ranges(grid)
    h = grid.halo
    nx = length(ir[1])
    ny = length(ir[2])
    xr = Float64[cell_coord(grid, 1, ix - h) for ix in ir[1]]
    yr = Float64[cell_coord(grid, 2, iy - h) for iy in ir[2]]

    rho_h = Array(sim.state.fields.rho)
    u_h = Array(sim.state.fields.u)
    b1_h = Array(sim.state.fields.B)
    btot_h = total_magnetic_field(sim)

    c_lat = params.c_lat
    ni_norm = Float64.(rho_h[ir[1], ir[2]])
    ne_norm = copy(ni_norm)
    rhoq_norm = zeros(Float64, nx, ny)

    ux = Float64.(u_h[ir[1], ir[2], 1]) .* c_lat
    uy = Float64.(u_h[ir[1], ir[2], 2]) .* c_lat
    bx1 = Float64.(b1_h[ir[1], ir[2], 1]) .* c_lat
    by1 = Float64.(b1_h[ir[1], ir[2], 2]) .* c_lat
    bx = Float64.(btot_h[ir[1], ir[2], 1]) .* c_lat
    by = Float64.(btot_h[ir[1], ir[2], 2]) .* c_lat
    bz = zeros(Float64, nx, ny)

    jz = _compute_curl_z_2d(bx1, by1, params.dx)
    ex = zeros(Float64, nx, ny)
    ey = zeros(Float64, nx, ny)
    ez = -(ux .* by .- uy .* bx) .+ params.eta_phys .* jz

    epar_norm = zeros(Float64, nx, ny)
    r_shell_hi = params.R_body + 3.0 * params.dx
    inv_E_sw = 1.0 / max(1.0e-30, abs(params.E_sw_z))

    max_ni_norm = 0.0
    epar_shell_sq = 0.0
    epar_shell_max = 0.0
    n_shell = 0
    @inbounds for j in 1:ny, i in 1:nx
        r = hypot(xr[i], yr[j])
        bmag = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        ep = bmag > 1.0e-12 ? (ex[i, j] * bx[i, j] + ey[i, j] * by[i, j] + ez[i, j] * bz[i, j]) / bmag : 0.0
        ep_n = ep * inv_E_sw
        epar_norm[i, j] = ep_n
        if r > params.R_body
            ni_norm[i, j] > max_ni_norm && (max_ni_norm = ni_norm[i, j])
        end
        if params.R_body < r <= r_shell_hi
            n_shell += 1
            epar_shell_sq += ep_n * ep_n
            abs(ep_n) > epar_shell_max && (epar_shell_max = abs(ep_n))
        end
    end
    rms_Epar_shell = n_shell > 0 ? sqrt(epar_shell_sq / n_shell) : 0.0
    x_bs, x_mp = _compute_subsolar_metrics(
        xr, yr, ni_norm, ux, by, params.R_body, params.imf_sign, params.u_sw,
    )

    return (
        xr = xr, yr = yr,
        ni_norm = ni_norm, ne_norm = ne_norm, rhoq_norm = rhoq_norm,
        epar_norm = epar_norm,
        bx = bx, by = by, bz = bz, ex = ex, ey = ey, ez = ez,
        max_ni_norm = max_ni_norm,
        rms_Epar_shell = rms_Epar_shell,
        max_Epar_shell = epar_shell_max,
        x_bs = x_bs, x_mp = x_mp,
    )
end

function _load_lbm_params()
    imf_sign = parse(Float64, get(ENV, "IMF_SIGN", "-1.0"))
    beta_i = parse(Float64, get(ENV, "BETA_I", "0.25"))
    beta_e = parse(Float64, get(ENV, "BETA_E", "0.75"))
    p_tot_sw = 0.5 * (beta_i + beta_e)
    u_sw = 3.5
    B_imf_vec = (0.0, imf_sign, 0.0)
    E_sw_z = -imf_sign * u_sw

    R_mp_init = parse(Float64, get(ENV, "R_MP", "10.0"))
    scale = R_mp_init / 10.0
    R_body = 3.2 * scale
    R_collar = 5.6 * scale
    m_dip = 400.0 * scale * scale
    r_shield_1 = 6.5 * scale
    r_shield_2 = 17.5 * scale
    tanh_width = 1.5 * scale

    dx_default = smoke_mode() ? "1.6" : "0.8"
    dx = parse(Float64, get(ENV, "DX", dx_default))
    x_lo = parse(Float64, get(ENV, "X_LO", string(-36.0 * scale)))
    x_hi = parse(Float64, get(ENV, "X_HI", string(44.0 * scale)))
    y_half = parse(Float64, get(ENV, "Y_HALF", string(32.0 * scale)))
    nx = round(Int, (x_hi - x_lo) / dx)
    ny = round(Int, (2.0 * y_half) / dx)
    y_bc = lowercase(strip(get(ENV, "Y_BC", "open")))
    y_bc in ("open", "outflow", "inflow") ||
        throw(ArgumentError("Unsupported Y_BC=$y_bc (expected open, outflow, or inflow)"))

    u_sw_lat = parse(Float64, get(ENV, "U_SW_LAT", "0.14"))
    c_lat = u_sw / u_sw_lat
    boris_cA = parse(Float64, get(ENV, "BORIS_CA", "0.30"))
    tau_v = parse(Float64, get(ENV, "TAU_V", "0.53"))
    tau_g = parse(Float64, get(ENV, "TAU_G", "0.53"))
    glm_ch = parse(Float64, get(ENV, "GLM_CH", "0.12"))
    glm_alpha = parse(Float64, get(ENV, "GLM_ALPHA", "1.0"))
    dt_phys = dx / c_lat
    eta_lat = 0.45 * (tau_g - 0.5)
    eta_phys = eta_lat * c_lat * dx

    t_end = parse(Float64, get(ENV, "T_END", "11.52"))
    diag_every_t = parse(Float64, get(ENV, "DIAG_EVERY_T", "0.36"))
    snap_every_t = parse(Float64, get(ENV, "SNAP_EVERY_T", "0.0"))
    max_steps_env = parse(Int, get(ENV, "MAX_STEPS", "0"))
    max_steps = smoke_mode() ? example_steps(max_steps_env) : max_steps_env
    rho_body_frac = parse(Float64, get(ENV, "RHO_BODY_FRAC", "0.35"))
    t_body_frac = parse(Float64, get(ENV, "T_BODY_FRAC", "0.5"))

    default_out = smoke_mode() ? joinpath(pwd(), "output_magnetosphere_lbm_smoke") :
        joinpath(@__DIR__, "output_magnetosphere")
    out_dir = get(ENV, "OUT_DIR", default_out)
    mkpath(out_dir)

    return (
        imf_sign = imf_sign, beta_i = beta_i, beta_e = beta_e, p_tot_sw = p_tot_sw,
        u_sw = u_sw, B_imf_vec = B_imf_vec, E_sw_z = E_sw_z,
        R_mp_init = R_mp_init, scale = scale, R_body = R_body, R_collar = R_collar,
        m_dip = m_dip, r_shield_1 = r_shield_1, r_shield_2 = r_shield_2, tanh_width = tanh_width,
        dx = dx, x_lo = x_lo, x_hi = x_hi, y_half = y_half, nx = nx, ny = ny, y_bc = y_bc,
        u_sw_lat = u_sw_lat, c_lat = c_lat, boris_cA = boris_cA, tau_v = tau_v, tau_g = tau_g,
        glm_ch = glm_ch, glm_alpha = glm_alpha, dt_phys = dt_phys, eta_phys = eta_phys,
        t_end = t_end, diag_every_t = diag_every_t, snap_every_t = snap_every_t,
        max_steps = max_steps, rho_body_frac = rho_body_frac, t_body_frac = t_body_frac,
        out_dir = out_dir,
    )
end

function run_lbm_case(case_name::String, p)
    mag_bc = if case_name == "vectorial" || case_name == "vectorial_nested"
        :conducting
    elseif case_name == "vectorial_insulating"
        :insulating
    else
        throw(ArgumentError("Unknown LBM magnetosphere case: $case_name"))
    end
    use_nested = (case_name == "vectorial_nested")

    c_lat = p.c_lat
    inv_c = 1.0 / c_lat
    inv_c2 = inv_c * inv_c

    B_imf_lat = (0.0, p.imf_sign * inv_c)
    m_dip_lat = p.m_dip * inv_c
    p_sw_lat = p.p_tot_sw * inv_c2
    p_body_lat = p.rho_body_frac * p.t_body_frac * p.p_tot_sw * inv_c2

    dip = LineDipole2D((0.0, -m_dip_lat), (0.0, 0.0); r_min = 0.5 * p.R_body)
    obs = CylinderObstacle(
        (0.0, 0.0), p.R_body;
        hydro_bc = :magnetosphere_inner,
        rho_wall = p.rho_body_frac,
        p_wall = p_body_lat,
        magnetic_bc = mag_bc,
    )

    function _make_shielded_inflow(axis::Int, side::Int)
        shift_x = axis == 1 ? (side == 1 ? -0.5 * p.dx : 0.5 * p.dx) : 0.0
        shift_y = axis == 2 ? (side == 1 ? -0.5 * p.dx : 0.5 * p.dx) : 0.0
        return SupersonicInflowBoundary(
            (coord, t) -> begin
                x_g = SVector{2, Float64}(coord[1] + shift_x, coord[2] + shift_y)
                b0 = evaluate_B0(dip, x_g, Val(2))
                return (
                    rho = 1.0,
                    u = (p.u_sw_lat, 0.0),
                    p = p_sw_lat,
                    B = (B_imf_lat[1] - b0[1], B_imf_lat[2] - b0[2]),
                )
            end;
            dim = 2,
            n_comp = 2,
        )
    end

    outflow_bc = ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1, extrapolate_total_B = true)
    y_lo_bc = p.y_bc == "inflow" ? _make_shielded_inflow(2, 1) : outflow_bc
    y_hi_bc = p.y_bc == "inflow" ? _make_shielded_inflow(2, 2) : outflow_bc

    bcs = DomainBoundaries(
        2;
        faces = (
            _make_shielded_inflow(1, 1),
            outflow_bc,
            y_lo_bc,
            y_hi_bc,
        ),
    )

    ref = if use_nested
        i_lo = max(3, floor(Int, (-18.0 * p.scale - p.x_lo) / p.dx) + 1)
        i_hi = min(p.nx - 2, ceil(Int, (18.0 * p.scale - p.x_lo) / p.dx))
        j_lo = max(3, floor(Int, (-18.0 * p.scale + p.y_half) / p.dx) + 1)
        j_hi = min(p.ny - 2, ceil(Int, (18.0 * p.scale + p.y_half) / p.dx))
        NestedRefinementConfig(NestedBox((i_lo:i_hi, j_lo:j_hi)))
    else
        nothing
    end

    units = LBMUnits(
        ;
        L_phys = 1.0,
        U_phys = 1.0,
        rho_phys = 1.0,
        B_phys = 1.0,
        dx = p.dx,
        dt = p.dt_phys,
        u_lat = p.u_sw_lat,
        B_lat = inv_c,
        tau_f = p.tau_v,
        tau_g = p.tau_g,
    )

    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = (p.nx, p.ny),
        bounds = ((p.x_lo, p.x_hi), (-p.y_half, p.y_half)),
        bcs = bcs,
        obstacles = obs,
        mhd = true,
        field_splitting = dip,
        tau_g = p.tau_g,
        compressible = true,
        compressible_scheme = :vectorial,
        boris_cA = p.boris_cA,
        tau_v = p.tau_v,
        mu_visc = 0.0,
        gamma = 5.0 / 3.0,
        glm = true,
        glm_alpha = p.glm_alpha,
        glm_ch = p.glm_ch,
        shock_sensor = true,
        units = units,
        refinement = ref,
    )

    init_fields!(
        sim;
        rho = x -> begin
            f = _sw_taper(Float64(x[1]), Float64(x[2]), p.R_mp_init, p.tanh_width)
            return p.rho_body_frac + (1.0 - p.rho_body_frac) * f
        end,
        u = x -> begin
            f = _sw_taper(Float64(x[1]), Float64(x[2]), p.R_mp_init, p.tanh_width)
            return (p.u_sw_lat * f, 0.0)
        end,
        p = x -> begin
            f = _sw_taper(Float64(x[1]), Float64(x[2]), p.R_mp_init, p.tanh_width)
            scale_p = p.rho_body_frac * p.t_body_frac + (1.0 - p.rho_body_frac * p.t_body_frac) * f
            return p_sw_lat * scale_p
        end,
        B = x -> begin
            dbx, dby, _ = _shielded_delta_B(
                Float64(x[1]), Float64(x[2]), 0.0,
                p.m_dip, p.B_imf_vec, p.r_shield_1, p.r_shield_2,
            )
            return (dbx * inv_c, dby * inv_c)
        end,
    )

    tag = "lbm_$(case_name)"
    csv_path = joinpath(p.out_dir, "timeseries_$(tag).csv")
    snap_path = joinpath(p.out_dir, "snapshot_$(tag).bin")
    frame_dir = p.snap_every_t > 0.0 ? joinpath(p.out_dir, "frames_$(tag)") : ""
    !isempty(frame_dir) && mkpath(frame_dir)

    io_csv = open(csv_path, "w")
    println(
        io_csv,
        "step,t,dt,max_ni_norm,rms_Epar_shell,max_Epar_shell,max_div_b,x_bs,x_mp,E_B,E_tot,floor_hits,wall_s",
    )

    step_times = Float64[]
    rows = NamedTuple[]
    last_diag = nothing
    failed_step = 0
    next_diag_t = p.diag_every_t
    next_snap_t = p.snap_every_t > 0.0 ? p.snap_every_t : Inf
    snap_idx = 0

    function _record!(wall_s::Float64)
        diag = _compute_lbm_diagnostics(sim, p)
        last_diag = diag
        divb = compute_divergence_B(sim)
        eb = Float64(compute_magnetic_energy(sim)) * c_lat * c_lat
        etot = Float64(compute_total_energy(sim)) * c_lat * c_lat
        fh = Int(sim.work.floor_hits[1])
        row = (
            step = sim.step,
            t = Float64(sim.t),
            dt = Float64(sim.dt),
            max_ni_norm = diag.max_ni_norm,
            rms_Epar_shell = diag.rms_Epar_shell,
            max_Epar_shell = diag.max_Epar_shell,
            max_div_b = Float64(divb.linf) * c_lat,
            x_bs = diag.x_bs,
            x_mp = diag.x_mp,
            E_B = eb,
            E_tot = etot,
            floor_hits = fh,
            wall_s = wall_s,
        )
        push!(rows, row)
        @printf(
            io_csv,
            "%d,%.6f,%.6e,%.8e,%.8e,%.8e,%.8e,%.4f,%.4f,%.8e,%.8e,%d,%.4f\n",
            row.step, row.t, row.dt, row.max_ni_norm, row.rms_Epar_shell,
            row.max_Epar_shell, row.max_div_b, row.x_bs, row.x_mp,
            row.E_B, row.E_tot, row.floor_hits, row.wall_s,
        )
        flush(io_csv)
        return row
    end

    r0 = _record!(0.0)
    if !isempty(frame_dir)
        _write_magnetosphere_snapshot_bin(
            joinpath(frame_dir, @sprintf("snap_%04d.bin", snap_idx)),
            last_diag.xr, last_diag.yr, last_diag.ni_norm, last_diag.ne_norm,
            last_diag.rhoq_norm, last_diag.epar_norm, last_diag.bx, last_diag.by,
            last_diag.bz, last_diag.ex, last_diag.ey, last_diag.ez,
            p.R_body, p.R_collar,
        )
        snap_idx += 1
    end
    @printf(
        "[%s] step %4d (t=%.3f): max_ni=%.2f rms_Ep=%.3e x_bs=%.2f x_mp=%.2f floor=%d\n",
        tag, r0.step, r0.t, r0.max_ni_norm, r0.rms_Epar_shell, r0.x_bs, r0.x_mp, r0.floor_hits,
    )
    flush(stdout)

    while sim.t < p.t_end - 1.0e-12 && (p.max_steps <= 0 || sim.step < p.max_steps)
        t0 = time()
        step!(sim)
        dt_wall = time() - t0
        push!(step_times, dt_wall)

        etot_chk = Float64(compute_total_energy(sim))
        if !isfinite(etot_chk)
            failed_step = sim.step
            @printf("[%s] ABORTED at step %d: non-finite state\n", tag, sim.step)
            break
        end

        at_end = sim.t >= p.t_end - 1.0e-12 || (p.max_steps > 0 && sim.step >= p.max_steps)
        do_diag = at_end || (sim.t >= next_diag_t - 1.0e-12)
        do_snap = !isempty(frame_dir) && (at_end || sim.t >= next_snap_t - 1.0e-12)

        if do_diag
            rk = _record!(dt_wall)
            while next_diag_t <= sim.t + 1.0e-12
                next_diag_t += p.diag_every_t
            end
            @printf(
                "[%s] step %4d (t=%.3f, dt=%.3e): max_ni=%.2f rms_Ep=%.3e x_bs=%.2f x_mp=%.2f floor=%d (%.3fs)\n",
                tag, rk.step, rk.t, rk.dt, rk.max_ni_norm, rk.rms_Epar_shell,
                rk.x_bs, rk.x_mp, rk.floor_hits, dt_wall,
            )
            flush(stdout)
        elseif do_snap
            last_diag = _compute_lbm_diagnostics(sim, p)
        end

        if do_snap
            _write_magnetosphere_snapshot_bin(
                joinpath(frame_dir, @sprintf("snap_%04d.bin", snap_idx)),
                last_diag.xr, last_diag.yr, last_diag.ni_norm, last_diag.ne_norm,
                last_diag.rhoq_norm, last_diag.epar_norm, last_diag.bx, last_diag.by,
                last_diag.bz, last_diag.ex, last_diag.ey, last_diag.ez,
                p.R_body, p.R_collar,
            )
            snap_idx += 1
            while next_snap_t <= sim.t + 1.0e-12
                next_snap_t += p.snap_every_t
            end
        end
    end

    close(io_csv)
    if last_diag !== nothing
        _write_magnetosphere_snapshot_bin(
            snap_path, last_diag.xr, last_diag.yr, last_diag.ni_norm, last_diag.ne_norm,
            last_diag.rhoq_norm, last_diag.epar_norm, last_diag.bx, last_diag.by,
            last_diag.bz, last_diag.ex, last_diag.ey, last_diag.ez,
            p.R_body, p.R_collar,
        )
    end

    steady_s = length(step_times) > 1 ?
        sum(@view step_times[2:end]) / (length(step_times) - 1) :
        (isempty(step_times) ? 0.0 : step_times[1])
    return (
        case = tag,
        steps = length(step_times),
        failed_step = failed_step,
        t_final = Float64(sim.t),
        steady_s = steady_s,
        total_s = sum(step_times),
        max_ni = rows[end].max_ni_norm,
        rms_Ep = rows[end].rms_Epar_shell,
        x_bs = rows[end].x_bs,
        x_mp = rows[end].x_mp,
        floor_hits = rows[end].floor_hits,
    )
end

function main()
    print_header("Scaled 2D Global Magnetosphere (Vectorial Compressible MHD LBM)")
    p = _load_lbm_params()
    cases_str = get(ENV, "CASES", "vectorial")
    cases = filter(!isempty, strip.(split(cases_str, ",")))

    @printf(
        "Grid %dx%d (dx=%.2f), R_mp=%.1f, R_body=%.1f, M_A=%.2f, beta_i=%.2f, beta_e=%.2f, u_lat=%.3f, c_lat=%.2f, cA=%.2f, t_end=%.2f, y_bc=%s\n",
        p.nx, p.ny, p.dx, p.R_mp_init, p.R_body, p.u_sw, p.beta_i, p.beta_e,
        p.u_sw_lat, p.c_lat, p.boris_cA, p.t_end, p.y_bc,
    )
    @printf("Output directory: %s\n\n", p.out_dir)

    summaries = NamedTuple[]
    for c in cases
        push!(summaries, run_lbm_case(String(c), p))
        GC.gc()
    end

    println("\n=== Vectorial LBM MHD Summary ===")
    @printf(
        "%-22s | %5s | %6s | %7s | %6s | %9s | %7s | %7s | %5s\n",
        "case", "steps", "t_end", "ms/step", "max_ni", "rms_Ep", "x_bs", "x_mp", "floor",
    )
    for s in summaries
        @printf(
            "%-22s | %5d | %6.2f | %7.2f | %6.2f | %9.3e | %7.2f | %7.2f | %5d\n",
            s.case, s.steps, s.t_final, 1.0e3 * s.steady_s, s.max_ni, s.rms_Ep,
            s.x_bs, s.x_mp, s.floor_hits,
        )
    end
    return nothing
end

main()
