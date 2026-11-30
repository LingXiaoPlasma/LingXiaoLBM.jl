using CairoMakie
using KernelAbstractions: CPU
using LingXiaoLBM
using Printf

include(joinpath(@__DIR__, "figure_manifest.jl"))

CairoMakie.activate!(; type = "png")
mkpath(FIGURES_DIR)

set_theme!(
    merge(
        theme_latexfonts(),
        Theme(;
            fontsize = 20,
            figure_padding = 18,
            Axis = (;
                titlefont = :regular,
                titlesize = 22,
                xlabelsize = 21,
                ylabelsize = 21,
                xticklabelsize = 18,
                yticklabelsize = 18,
                xgridvisible = true,
                ygridvisible = true,
                spinewidth = 1.2,
            ),
            Legend = (;
                labelsize = 17,
                patchsize = (24, 14),
                framecolor = (:black, 0.65),
            ),
            Colorbar = (;
                labelsize = 21,
                ticklabelsize = 18,
                width = 16,
                spinewidth = 1.1,
            ),
        ),
    ),
)

function _save_fig(fig, name::AbstractString)
    path = joinpath(FIGURES_DIR, name * ".png")
    save(path, fig; px_per_unit = 2)
    println("  saved ", relpath(path, REPO_ROOT))
    return path
end

# ------------------------------------------------------------------------------
# 1. Poiseuille & Hartmann Channel Flow
# ------------------------------------------------------------------------------
function generate_poiseuille_hartmann()
    # Poiseuille 2D1C
    Ny_p = 48
    G_p = 1.0e-5
    tau_p = 0.8
    lat_p = D2Q9()
    nu_p = lat_p.cs2 * (tau_p - 0.5)
    bcs_p = DomainBoundaries(
        2;
        faces = (
            PeriodicBoundary(),
            PeriodicBoundary(),
            BounceBackBoundary((0.0, 0.0)),
            BounceBackBoundary((0.0, 0.0)),
        ),
    )
    sim_p = Simulation(
        CPU();
        dim = 2,
        N = (4, Ny_p),
        lattice = lat_p,
        collision = TRTCollision(; tau = tau_p, magic = 3 / 16),
        forcing = ConstantBodyForce((G_p, 0.0)),
        forcing_scheme = GuoForcing(),
        bcs = bcs_p,
    )
    init_fields!(sim_p; rho = 1.0, u = (0.0, 0.0))
    run_simulation!(sim_p; nsteps = 12000)
    ir_p = interior_ranges(sim_p.grid)
    u_num_p = vec(sim_p.state.fields.u[sim_p.grid.halo + 1, ir_p[2], 1])
    y_norm_p = [(j - 0.5) / Ny_p for j in 1:Ny_p]
    u_ex_p = [G_p / (2 * nu_p) * y * (Ny_p - y) for y in (j - 0.5 for j in 1:Ny_p)]
    u_scale_p = maximum(u_ex_p)

    # Hartmann 1D2C (Ha = 1, 5, 15, insulating & conducting)
    Ny_h = 80
    L_half = Ny_h / 2
    tau_m = 1.4
    mu0 = 1.0
    rho0 = 1.0
    G_h = 1.0e-6
    lat_h = D1Q3()
    lat_mh = D1Q3_mag()
    nu_h = lat_h.cs2 * (tau_m - 0.5)
    eta_h = lat_mh.cs2 * (tau_m - 0.5)
    s_coord = [(j - 0.5 - L_half) / L_half for j in 1:Ny_h]

    fig = Figure(; size = (1160, 480))
    ax1 = Axis(
        fig[1, 1];
        title = "2D Poiseuille & 1D2C Insulating Hartmann",
        xlabel = L"Normalized channel position $s = y / L$",
        ylabel = L"Normalized $u_x / u_{\mathrm{max}}$",
    )
    ax2 = Axis(
        fig[1, 2];
        title = L"1D2C Conducting Wall Hartmann (Induced $B_y$)",
        xlabel = L"Normalized channel position $s = y / L$",
        ylabel = L"Normalized $B_y / (G L \sqrt{\mu_0 / \rho \eta \nu})$",
    )

    lines!(
        ax1,
        2 .* y_norm_p .- 1,
        u_ex_p ./ u_scale_p;
        color = :black,
        linestyle = :dash,
        linewidth = 2,
        label = L"Poiseuille exact ($\mathrm{Ha} = 0$)",
    )
    scatter!(
        ax1,
        (2 .* y_norm_p .- 1)[1:3:end],
        (u_num_p ./ u_scale_p)[1:3:end];
        color = :black,
        markersize = 7,
        label = "Poiseuille LBM",
    )

    colors = (:royalblue, :darkorange, :crimson)
    for (idx, Ha) in enumerate((1.0, 5.0, 12.0))
        B0 = Ha * sqrt(mu0 * rho0 * nu_h * eta_h) / L_half
        bg = UniformBackgroundField((B0, 0.0))
        forcing = ConstantBodyForce((0.0, G_h))

        # Insulating
        w_ins = InsulatingWallBoundary((0.0, 0.0); u_wall = (0.0, 0.0))
        sim_i = Simulation(
            CPU();
            dim = 1,
            n_comp = 2,
            N = Ny_h,
            lattice = lat_h,
            magnetic_lattice = lat_mh,
            collision = TRTCollision(; tau = tau_m, magic = 3 / 16),
            forcing = forcing,
            forcing_scheme = GuoForcing(),
            bcs = DomainBoundaries(1; faces = (w_ins, w_ins)),
            mhd = true,
            field_splitting = bg,
            tau_g = tau_m,
            mu0 = mu0,
        )
        init_fields!(sim_i; rho = rho0, u = 0.0, B = 0.0)
        run_simulation!(sim_i; nsteps = 30000)
        ir_i = interior_ranges(sim_i.grid)
        u_i = vec(sim_i.state.fields.u[ir_i[1], 2])
        u_ex_i = [(G_h * L_half^2 / (rho0 * nu_h * Ha * tanh(Ha))) * (1.0 - cosh(Ha * s) / cosh(Ha)) for s in s_coord]
        u0_ref = u_ex_i[Ny_h ÷ 2]
        lines!(ax1, s_coord, u_ex_i ./ u0_ref; color = colors[idx], linewidth = 2, label = L"$\mathrm{Ha} = %$(Int(Ha))$ exact")
        scatter!(ax1, s_coord[1:4:end], (u_i ./ u0_ref)[1:4:end]; color = colors[idx], markersize = 6)

        # Conducting induced B
        w_cond = ConductingWallBoundary((0.0, 0.0); Bn_wall = 0.0)
        sim_c = Simulation(
            CPU();
            dim = 1,
            n_comp = 2,
            N = Ny_h,
            lattice = lat_h,
            magnetic_lattice = lat_mh,
            collision = TRTCollision(; tau = tau_m, magic = 3 / 16),
            forcing = forcing,
            forcing_scheme = GuoForcing(),
            bcs = DomainBoundaries(1; faces = (w_cond, w_cond)),
            mhd = true,
            field_splitting = bg,
            tau_g = tau_m,
            mu0 = mu0,
        )
        init_fields!(sim_c; rho = rho0, u = 0.0, B = 0.0)
        run_simulation!(sim_c; nsteps = 30000)
        B_c = vec(sim_c.state.fields.B[ir_i[1], 2])
        b_scale = mu0 * G_h * L_half / B0
        B_ex_c = [b_scale * (sinh(Ha * s) / (Ha * cosh(Ha)) - s) for s in s_coord]
        b_norm = b_scale
        lines!(ax2, s_coord, B_ex_c ./ b_norm; color = colors[idx], linewidth = 2, label = L"$\mathrm{Ha} = %$(Int(Ha))$ exact")
        scatter!(ax2, s_coord[1:4:end], (B_c ./ b_norm)[1:4:end]; color = colors[idx], markersize = 6)
    end

    axislegend(ax1; position = :cb, labelsize = 16, nbanks = 1, backgroundcolor = (:white, 0.88))
    axislegend(ax2; position = :rt, labelsize = 17, backgroundcolor = (:white, 0.88))
    colgap!(fig.layout, 1, 28)
    _save_fig(fig, "fig_poiseuille_hartmann")
    GC.gc()
    return nothing
end

# ------------------------------------------------------------------------------
# 2. 1D3C Circularly Polarized Alfven Wave
# ------------------------------------------------------------------------------
function generate_alfven_dispersion()
    Nx = 64
    B0 = 0.05
    delta = 1.0e-4
    tau_val = 0.56
    lat = D1Q3()
    lat_m = D1Q3_mag()
    k_phys = 2 * pi

    sim = Simulation(
        CPU();
        dim = 1,
        n_comp = 3,
        N = Nx,
        bounds = ((0.0, 1.0),),
        lattice = lat,
        magnetic_lattice = lat_m,
        collision = BGKCollision(; tau = tau_val),
        mhd = true,
        field_splitting = UniformBackgroundField((B0, 0.0, 0.0)),
        tau_g = tau_val,
        mu0 = 1.0,
    )
    init_fields!(
        sim;
        rho = 1.0,
        u = x -> (0.0, -delta * cos(k_phys * x[1]), -delta * sin(k_phys * x[1])),
        B = x -> (0.0, delta * cos(k_phys * x[1]), delta * sin(k_phys * x[1])),
    )

    run_simulation!(sim; nsteps = 160)
    ir = interior_ranges(sim.grid)
    x = [cell_coord(sim.grid, 1, ix) for ix in 1:Nx]
    By_t1 = copy(vec(sim.state.fields.B[ir[1], 2]))
    Bz_t1 = copy(vec(sim.state.fields.B[ir[1], 3]))

    run_simulation!(sim; nsteps = 320)
    By_t2 = copy(vec(sim.state.fields.B[ir[1], 2]))
    Bz_t2 = copy(vec(sim.state.fields.B[ir[1], 3]))
    J_field = compute_current_density_field(sim)
    Jz_num = vec(J_field[:, 3])
    Jz_ex = [-k_phys * Bz_t2[j] for j in 1:Nx]

    fig = Figure(; size = (1140, 460))
    ax1 = Axis(fig[1, 1]; title = L"1D3C Alfvén Wave $B_1$ Propagation", xlabel = L"x", ylabel = L"B_1 / \delta")
    lines!(ax1, x, By_t1 ./ delta; color = :royalblue, linewidth = 2, label = L"$B_y$ ($t_1$)")
    lines!(ax1, x, Bz_t1 ./ delta; color = :royalblue, linestyle = :dash, linewidth = 2, label = L"$B_z$ ($t_1$)")
    lines!(ax1, x, By_t2 ./ delta; color = :crimson, linewidth = 2, label = L"$B_y$ ($t_2 = t_1 + T/4$)")
    lines!(ax1, x, Bz_t2 ./ delta; color = :crimson, linestyle = :dash, linewidth = 2, label = L"$B_z$ ($t_2 = t_1 + T/4$)")
    ylims!(ax1, -1.15, 1.48)
    axislegend(ax1; position = :rt, labelsize = 16, nbanks = 2, backgroundcolor = (:white, 0.85))

    ax2 = Axis(fig[1, 2]; title = L"Out-of-Plane Current $J_z = \partial_x B_y$", xlabel = L"x", ylabel = L"J_z")
    lines!(ax2, x, Jz_ex; color = :black, linewidth = 2, label = L"Analytic $\partial_x B_y$")
    scatter!(ax2, x[1:2:end], Jz_num[1:2:end]; color = :darkorange, markersize = 7, label = L"LBM diagnosed $J_z$")
    axislegend(ax2; position = :lb, labelsize = 17, backgroundcolor = (:white, 0.88))
    colgap!(fig.layout, 1, 28)

    _save_fig(fig, "fig_alfven_dispersion")
    GC.gc()
    return nothing
end

# ------------------------------------------------------------------------------
# 3. 1D Compressible Shocks: Sod & Brio-Wu
# ------------------------------------------------------------------------------
function _sod_pressure_f(p::Float64, rho_k::Float64, p_k::Float64, a_k::Float64, gamma::Float64)
    if p > p_k
        A = 2.0 / ((gamma + 1.0) * rho_k)
        B = (gamma - 1.0) / (gamma + 1.0) * p_k
        q = sqrt(A / (p + B))
        return (p - p_k) * q, q * (1.0 - 0.5 * (p - p_k) / (p + B))
    else
        pr = p / p_k
        f = (2.0 * a_k / (gamma - 1.0)) * (pr^((gamma - 1.0) / (2.0 * gamma)) - 1.0)
        df = (1.0 / (rho_k * a_k)) * pr^(-(gamma + 1.0) / (2.0 * gamma))
        return f, df
    end
end

function _exact_sod(x::AbstractVector{Float64}, t::Float64; gamma = 1.4)
    rhoL, uL, pL = 1.0, 0.0, 1.0
    rhoR, uR, pR = 0.125, 0.0, 0.1
    aL, aR = sqrt(gamma * pL / rhoL), sqrt(gamma * pR / rhoR)
    p_star = 0.5 * (pL + pR)
    for _ in 1:40
        fL, dfL = _sod_pressure_f(p_star, rhoL, pL, aL, gamma)
        fR, dfR = _sod_pressure_f(p_star, rhoR, pR, aR, gamma)
        p_next = max(1.0e-12, p_star - (fL + fR) / (dfL + dfR))
        abs(p_next - p_star) < 1.0e-12 && (p_star = p_next; break)
        p_star = p_next
    end
    fL, _ = _sod_pressure_f(p_star, rhoL, pL, aL, gamma)
    fR, _ = _sod_pressure_f(p_star, rhoR, pR, aR, gamma)
    u_star = 0.5 * (fR - fL)
    gp1, gm1, grat = gamma + 1.0, gamma - 1.0, (gamma - 1.0) / (gamma + 1.0)
    rho_ex, u_ex, p_ex = similar(x), similar(x), similar(x)
    for (i, xi_pos) in enumerate(x)
        xi = (xi_pos - 0.5) / t
        if xi <= u_star
            SHL = -aL
            STL = u_star - aL * (p_star / pL)^(gm1 / (2.0 * gamma))
            if xi <= SHL
                rho_ex[i], u_ex[i], p_ex[i] = rhoL, uL, pL
            elseif xi >= STL
                rho_ex[i], u_ex[i], p_ex[i] = rhoL * (p_star / pL)^(1.0 / gamma), u_star, p_star
            else
                u_ex[i] = (2.0 / gp1) * (aL + xi)
                a = (2.0 / gp1) * (aL - 0.5 * gm1 * xi)
                rho_ex[i] = rhoL * (a / aL)^(2.0 / gm1)
                p_ex[i] = pL * (a / aL)^(2.0 * gamma / gm1)
            end
        else
            SR = aR * sqrt((gp1 / (2.0 * gamma)) * (p_star / pR) + gm1 / (2.0 * gamma))
            if xi >= SR
                rho_ex[i], u_ex[i], p_ex[i] = rhoR, uR, pR
            else
                rho_ex[i] = rhoR * ((p_star / pR + grat) / (grat * p_star / pR + 1.0))
                u_ex[i] = u_star
                p_ex[i] = p_star
            end
        end
    end
    return rho_ex, u_ex, p_ex
end

function _bw_solve_linear(A::Matrix{Float64}, b::Vector{Float64})
    n = length(b)
    M = hcat(A, b)
    for k in 1:n
        piv = k
        for i in (k + 1):n
            abs(M[i, k]) > abs(M[piv, k]) && (piv = i)
        end
        if piv != k
            for j in k:(n + 1)
                M[k, j], M[piv, j] = M[piv, j], M[k, j]
            end
        end
        inv_d = 1.0 / M[k, k]
        for i in (k + 1):n
            fac = M[i, k] * inv_d
            for j in k:(n + 1)
                M[i, j] -= fac * M[k, j]
            end
        end
    end
    x = zeros(n)
    for i in n:-1:1
        s = M[i, n + 1]
        for j in (i + 1):n
            s -= M[i, j] * x[j]
        end
        x[i] = s / M[i, i]
    end
    return x
end

@inline function _bw_speeds(rho::Float64, p::Float64, By::Float64, gamma::Float64, Bx::Float64)
    a2 = gamma * p / rho
    cax2 = Bx * Bx / rho
    ca2 = (Bx * Bx + By * By) / rho
    disc = sqrt(max((a2 + ca2)^2 - 4.0 * a2 * cax2, 0.0))
    cf = sqrt(0.5 * (a2 + ca2 + disc))
    cs = sqrt(max(0.5 * (a2 + ca2 - disc), 0.0))
    return cf, cs
end

function _bw_integrate_raref(
        W0::NTuple{5, Float64}, rho_end::Float64;
        sigma::Float64, fast::Bool, gamma::Float64 = 2.0, Bx::Float64 = 0.75,
        nsub::Int = 400, record::Bool = false,
    )
    rho, ux, uy, p, By = W0
    K = p / rho^gamma
    drho = (rho_end - rho) / nsub
    xis = record ? Vector{Float64}(undef, nsub + 1) : Float64[]
    rhos = record ? Vector{Float64}(undef, nsub + 1) : Float64[]
    Bys = record ? Vector{Float64}(undef, nsub + 1) : Float64[]
    if record
        cf0, cs0 = _bw_speeds(rho, p, By, gamma, Bx)
        xis[1] = ux + sigma * (fast ? cf0 : cs0)
        rhos[1] = rho
        Bys[1] = By
    end
    for k in 1:nsub
        function rhs(r, by)
            pr = K * r^gamma
            cf, cs = _bw_speeds(r, pr, by, gamma, Bx)
            c = fast ? cf : cs
            dux = sigma * c / r
            cax2 = Bx * Bx / r
            dby = (c * c * by) / (r * (c * c - cax2))
            duy = -sigma * Bx * dby / (r * c)
            return dux, duy, dby
        end
        k1_ux, k1_uy, k1_by = rhs(rho, By)
        rm = rho + 0.5 * drho
        k2_ux, k2_uy, k2_by = rhs(rm, By + 0.5 * drho * k1_by)
        k3_ux, k3_uy, k3_by = rhs(rm, By + 0.5 * drho * k2_by)
        rn = rho + drho
        k4_ux, k4_uy, k4_by = rhs(rn, By + drho * k3_by)
        ux += (drho / 6.0) * (k1_ux + 2.0 * k2_ux + 2.0 * k3_ux + k4_ux)
        uy += (drho / 6.0) * (k1_uy + 2.0 * k2_uy + 2.0 * k3_uy + k4_uy)
        By += (drho / 6.0) * (k1_by + 2.0 * k2_by + 2.0 * k3_by + k4_by)
        rho = rn
        p = K * rho^gamma
        if record
            cfk, csk = _bw_speeds(rho, p, By, gamma, Bx)
            xis[k + 1] = ux + sigma * (fast ? cfk : csk)
            rhos[k + 1] = rho
            Bys[k + 1] = By
        end
    end
    return (rho, ux, uy, p, By), xis, rhos, Bys
end

function _bw_rh_jump(
        Wa::NTuple{5, Float64}, m::Float64, rho_b::Float64, gamma::Float64, Bx::Float64,
    )
    rho_a, uxa, uya, pa, Bya = Wa
    S = uxa - m / rho_a
    ta = 1.0 / rho_a
    tb = 1.0 / rho_b
    uxb = S + m * tb
    Byb = ((m * m * ta - Bx * Bx) / (m * m * tb - Bx * Bx)) * Bya
    uyb = uya + (m / Bx) * (tb * Byb - ta * Bya)
    pb = pa + m * m * (ta - tb) + 0.5 * (Bya * Bya - Byb * Byb)
    Wb = (rho_b, uxb, uyb, pb, Byb)
    Ea = pa / (gamma - 1.0) + 0.5 * rho_a * (uxa^2 + uya^2) + 0.5 * (Bx^2 + Bya^2)
    FEa = uxa * (Ea + pa + 0.5 * (Bx^2 + Bya^2)) - Bx * (uxa * Bx + uya * Bya)
    Eb = pb / (gamma - 1.0) + 0.5 * rho_b * (uxb^2 + uyb^2) + 0.5 * (Bx^2 + Byb^2)
    FEb = uxb * (Eb + pb + 0.5 * (Bx^2 + Byb^2)) - Bx * (uxb * Bx + uyb * Byb)
    return Wb, S, (FEb - FEa) - S * (Eb - Ea)
end

function _bw_sonic_ishock(W1::NTuple{5, Float64}, gamma::Float64, Bx::Float64)
    rho1 = W1[1]
    v = [0.35, 0.82]
    for _ in 1:40
        function f2(q)
            m = Bx * sqrt(rho1 + q[1] * (q[2] - rho1))
            Ws, Ss, resE = _bw_rh_jump(W1, m, q[2], gamma, Bx)
            _, cs_s = _bw_speeds(Ws[1], max(Ws[4], 1.0e-12), Ws[5], gamma, Bx)
            return [resE, (Ws[2] - Ss) - cs_s]
        end
        fv = f2(v)
        hypot(fv[1], fv[2]) < 1.0e-13 && break
        J = zeros(2, 2)
        for j in 1:2
            eps = 1.0e-8
            vp = copy(v)
            vp[j] += eps
            J[:, j] = (f2(vp) .- fv) ./ eps
        end
        dv = _bw_solve_linear(J, fv)
        v[1] = clamp(v[1] - dv[1], 0.01, 0.99)
        v[2] = max(rho1 + 0.01, v[2] - dv[2])
    end
    m = Bx * sqrt(rho1 + v[1] * (v[2] - rho1))
    Ws, Ss, _ = _bw_rh_jump(W1, m, v[2], gamma, Bx)
    return Ws, Ss
end

function _bw_right_slow_shock(W3::NTuple{5, Float64}, rho_2R::Float64, gamma::Float64, Bx::Float64)
    m = -0.22
    for _ in 1:40
        Wb, S, resE = _bw_rh_jump(W3, m, rho_2R, gamma, Bx)
        abs(resE) < 1.0e-13 && return Wb, S
        eps = 1.0e-8
        _, _, resEp = _bw_rh_jump(W3, m + eps, rho_2R, gamma, Bx)
        m -= resE / ((resEp - resE) / eps)
    end
    Wb, S, _ = _bw_rh_jump(W3, m, rho_2R, gamma, Bx)
    return Wb, S
end

function _interp_asc(xis::Vector{Float64}, vals::Vector{Float64}, xi::Float64)
    k = searchsortedlast(xis, xi)
    k <= 0 && return vals[1]
    k >= length(xis) && return vals[end]
    t = (xi - xis[k]) / (xis[k + 1] - xis[k])
    return vals[k] + t * (vals[k + 1] - vals[k])
end

function _exact_briowu(x::AbstractVector{Float64}, t::Float64; gamma = 2.0, Bx = 0.75)
    WL = (1.0, 0.0, 0.0, 1.0, 1.0)
    WR = (0.125, 0.0, 0.0, 0.1, -1.0)
    z = [0.676, 0.695, 0.117, 0.24]
    for _ in 1:40
        function res4(q)
            W1, _, _, _ = _bw_integrate_raref(WL, q[1]; sigma = -1.0, fast = true, gamma = gamma, Bx = Bx)
            Ws, _ = _bw_sonic_ishock(W1, gamma, Bx)
            W2L, _, _, _ = _bw_integrate_raref(Ws, q[2]; sigma = -1.0, fast = false, gamma = gamma, Bx = Bx)
            W3, _, _, _ = _bw_integrate_raref(WR, q[3]; sigma = 1.0, fast = true, gamma = gamma, Bx = Bx)
            W2R, _ = _bw_right_slow_shock(W3, q[4], gamma, Bx)
            return [W2L[2] - W2R[2], W2L[3] - W2R[3], W2L[4] - W2R[4], W2L[5] - W2R[5]]
        end
        r4 = res4(z)
        sqrt(sum(abs2, r4)) < 1.0e-12 && break
        J = zeros(4, 4)
        for j in 1:4
            eps = 1.0e-7
            zp = copy(z)
            zp[j] += eps
            J[:, j] = (res4(zp) .- r4) ./ eps
        end
        z .-= 0.8 .* _bw_solve_linear(J, r4)
    end

    W1, xi_fr1, r_fr1, b_fr1 = _bw_integrate_raref(
        WL, z[1]; sigma = -1.0, fast = true, gamma = gamma, Bx = Bx, nsub = 800, record = true,
    )
    Ws, S_is = _bw_sonic_ishock(W1, gamma, Bx)
    W2L, xi_sr2, r_sr2, b_sr2 = _bw_integrate_raref(
        Ws, z[2]; sigma = -1.0, fast = false, gamma = gamma, Bx = Bx, nsub = 800, record = true,
    )
    W3, xi_fr5, r_fr5, b_fr5 = _bw_integrate_raref(
        WR, z[3]; sigma = 1.0, fast = true, gamma = gamma, Bx = Bx, nsub = 400, record = true,
    )
    reverse!(xi_fr5)
    reverse!(r_fr5)
    reverse!(b_fr5)
    W2R, S_ss = _bw_right_slow_shock(W3, z[4], gamma, Bx)
    u_contact = W2L[2]

    rho_ex = similar(x)
    By_ex = similar(x)
    for (i, xp) in enumerate(x)
        xi = (xp - 0.5) / t
        if xi <= xi_fr1[1]
            rho_ex[i], By_ex[i] = WL[1], WL[5]
        elseif xi <= xi_fr1[end]
            rho_ex[i] = _interp_asc(xi_fr1, r_fr1, xi)
            By_ex[i] = _interp_asc(xi_fr1, b_fr1, xi)
        elseif xi < S_is
            rho_ex[i], By_ex[i] = W1[1], W1[5]
        elseif xi <= xi_sr2[end]
            rho_ex[i] = _interp_asc(xi_sr2, r_sr2, xi)
            By_ex[i] = _interp_asc(xi_sr2, b_sr2, xi)
        elseif xi < u_contact
            rho_ex[i], By_ex[i] = W2L[1], W2L[5]
        elseif xi < S_ss
            rho_ex[i], By_ex[i] = W2R[1], W2R[5]
        elseif xi < xi_fr5[1]
            rho_ex[i], By_ex[i] = W3[1], W3[5]
        elseif xi <= xi_fr5[end]
            rho_ex[i] = _interp_asc(xi_fr5, r_fr5, xi)
            By_ex[i] = _interp_asc(xi_fr5, b_fr5, xi)
        else
            rho_ex[i], By_ex[i] = WR[1], WR[5]
        end
    end
    return rho_ex, By_ex
end

function generate_sod_briowu_shocks()
    bcs = DomainBoundaries(1; faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary()))

    # Sod
    Nx_s = 240
    Su_s = 2.5
    t_s = 0.2
    sim_s = Simulation(
        CPU();
        dim = 1,
        N = Nx_s,
        bounds = ((0.0, 1.0),),
        collision = HRRCollision(; tau = 0.503, sigma = 0.98),
        bcs = bcs,
        compressible = true,
        gamma = 1.4,
        cubic_defect = true,
        shock_sensor = true,
    )
    init_fields!(sim_s; rho = x -> x[1] < 0.5 ? 1.0 : 0.125, u = 0.0, p = x -> (x[1] < 0.5 ? 1.0 : 0.1) / Su_s^2)
    run_simulation!(sim_s; nsteps = round(Int, Nx_s * Su_s * t_s))
    ir_s = interior_ranges(sim_s.grid)
    x_s = [cell_coord(sim_s.grid, 1, ix) for ix in 1:Nx_s]
    rho_s = vec(sim_s.state.fields.rho[ir_s...])
    u_s = vec(sim_s.state.fields.u[ir_s..., 1]) .* Su_s
    s_s = vec(sim_s.state.fields.shock_sensor[ir_s...])
    rho_ex, u_ex, _ = _exact_sod(x_s, t_s)

    # Brio-Wu
    Nx_bw = 400
    Su_bw = 8.0
    t_bw = 0.1
    sim_bw = Simulation(
        CPU();
        dim = 1,
        n_comp = 2,
        N = Nx_bw,
        bounds = ((0.0, 1.0),),
        collision = HRRCollision(; tau = 0.515, sigma = 0.98),
        bcs = bcs,
        mhd = true,
        tau_g = 0.515,
        compressible = true,
        gamma = 2.0,
        cubic_defect = true,
        shock_sensor = true,
    )
    init_fields!(
        sim_bw;
        rho = x -> x[1] < 0.5 ? 1.0 : 0.125,
        u = (0.0, 0.0),
        p = x -> (x[1] < 0.5 ? 1.0 : 0.1) / Su_bw^2,
        B = x -> (0.75 / Su_bw, (x[1] < 0.5 ? 1.0 : -1.0) / Su_bw),
    )
    run_simulation!(sim_bw; nsteps = round(Int, Nx_bw * Su_bw * t_bw))
    ir_bw = interior_ranges(sim_bw.grid)
    x_bw = [cell_coord(sim_bw.grid, 1, ix) for ix in 1:Nx_bw]
    rho_bw = vec(sim_bw.state.fields.rho[ir_bw...])
    By_bw = vec(sim_bw.state.fields.B[ir_bw..., 2]) .* Su_bw
    rho_bw_ex, By_bw_ex = _exact_briowu(x_bw, t_bw; gamma = 2.0, Bx = 0.75)

    fig = Figure(; size = (1240, 760))
    ax1 = Axis(fig[1, 1]; title = L"Sod Shock Tube ($t = 0.2$): Density $\rho$", xlabel = L"x", ylabel = L"\rho")
    lines!(ax1, x_s, rho_ex; color = :black, linestyle = :dash, linewidth = 2, label = "Exact Riemann")
    lines!(ax1, x_s, rho_s; color = :royalblue, linewidth = 2, label = L"LBM ($N_x = 240$)")
    axislegend(ax1; position = :rt, labelsize = 17, backgroundcolor = (:white, 0.85))

    ax2 = Axis(fig[1, 2]; title = "Sod Shock Tube: Velocity & Shock Sensor", xlabel = L"x", ylabel = L"u_x / s")
    lines!(ax2, x_s, u_ex; color = :black, linestyle = :dash, linewidth = 2, label = L"Exact $u_x$")
    lines!(ax2, x_s, u_s; color = :teal, linewidth = 2, label = L"LBM $u_x$")
    lines!(ax2, x_s, s_s; color = :crimson, linewidth = 1.5, label = "Shock sensor")
    ylims!(ax2, -0.04, 1.08)
    axislegend(ax2; position = :lt, labelsize = 16, backgroundcolor = (:white, 0.85))

    ax3 = Axis(fig[2, 1]; title = L"Brio-Wu MHD Shock Tube ($t = 0.1$): Density $\rho$", xlabel = L"x", ylabel = L"\rho")
    lines!(ax3, x_bw, rho_bw_ex; color = :black, linestyle = :dash, linewidth = 2, label = "Coplanar Riemann")
    lines!(ax3, x_bw, rho_bw; color = :royalblue, linewidth = 2, label = L"LBM ($N_x = 400,\; \gamma = 2$)")
    axislegend(ax3; position = :rt, labelsize = 17, backgroundcolor = (:white, 0.85))

    ax4 = Axis(fig[2, 2]; title = L"Brio-Wu MHD Shock Tube: Transverse Magnetic $B_y$", xlabel = L"x", ylabel = L"B_y")
    lines!(ax4, x_bw, By_bw_ex; color = :black, linestyle = :dash, linewidth = 2, label = "Coplanar Riemann")
    lines!(ax4, x_bw, By_bw; color = :darkorange, linewidth = 2, label = L"LBM $B_y$ ($N_x = 400$)")
    axislegend(ax4; position = :rt, labelsize = 17, backgroundcolor = (:white, 0.85))

    colgap!(fig.layout, 1, 28)
    rowgap!(fig.layout, 1, 24)
    _save_fig(fig, "fig_sod_briowu_shocks")
    GC.gc()
    return nothing
end

# ------------------------------------------------------------------------------
# 4. 2D2C Compressible Orszag-Tang MHD Vortex + GLM
# ------------------------------------------------------------------------------
function generate_orszag_tang_2d()
    Nx, Ny = 96, 96
    gamma = 5 / 3
    a0 = 0.25
    p0 = a0 * a0 / gamma
    u0 = 0.6 * a0
    B0 = 0.6 * u0
    nsteps = round(Int, 0.45 / (u0 / Nx))

    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = (Nx, Ny),
        bounds = ((0.0, 1.0), (0.0, 1.0)),
        collision = HRRCollision(; tau = 0.515, sigma = 0.98),
        mhd = true,
        tau_g = 0.515,
        compressible = true,
        gamma = gamma,
        cubic_defect = true,
        shock_sensor = true,
        glm = true,
        glm_alpha = 0.08,
    )
    init_fields!(
        sim;
        rho = 1.0,
        u = x -> (-u0 * sin(2 * pi * x[2]), u0 * sin(2 * pi * x[1])),
        p = p0,
        B = x -> (-B0 * sin(2 * pi * x[2]), B0 * sin(4 * pi * x[1])),
    )
    run_simulation!(sim; nsteps = nsteps)

    ir = interior_ranges(sim.grid)
    x = [cell_coord(sim.grid, 1, ix) for ix in 1:Nx]
    y = [cell_coord(sim.grid, 2, iy) for iy in 1:Ny]
    rho = Array(sim.state.fields.rho[ir...])
    Jz = Array(compute_current_density_field(sim)[:, :, 3])

    fig = Figure(; size = (1120, 480))
    ax1 = Axis(fig[1, 1]; title = L"Orszag-Tang ($96^2$, GLM): Density $\rho$", xlabel = L"x", ylabel = L"y", aspect = DataAspect())
    hm1 = heatmap!(ax1, x, y, rho; colormap = :viridis)
    Colorbar(fig[1, 2], hm1)

    ax2 = Axis(fig[1, 3]; title = L"Out-of-Plane Current Density $J_z$", xlabel = L"x", ylabel = L"y", aspect = DataAspect())
    j_lim = max(abs(minimum(Jz)), abs(maximum(Jz)))
    hm2 = heatmap!(ax2, x, y, Jz; colormap = :RdBu, colorrange = (-j_lim, j_lim))
    Colorbar(fig[1, 4], hm2)

    colsize!(fig.layout, 1, Aspect(1, 1.0))
    colsize!(fig.layout, 3, Aspect(1, 1.0))
    colgap!(fig.layout, 1, 8)
    colgap!(fig.layout, 2, 34)
    colgap!(fig.layout, 3, 8)
    resize_to_layout!(fig)

    _save_fig(fig, "fig_orszag_tang_2d")
    GC.gc()
    return nothing
end

# ------------------------------------------------------------------------------
# 5. 2D Cylinder Wake (Curved Bouzidi)
# ------------------------------------------------------------------------------
function generate_cylinder_wake()
    H = 0.41
    L = 2.2
    R = 0.05
    xc, yc = 0.2, 0.2
    N = (220, 41)
    dx = L / N[1]
    D_c_lat = 2.0 * R / dx
    U_mean = 0.025
    U_max = 1.5 * U_mean
    nu_lat = U_mean * D_c_lat / 20.0
    tau = 0.5 + 3.0 * nu_lat

    bcs = DomainBoundaries(
        2;
        faces = (
            RegularizedInflowBoundary(x -> (4.0 * U_max * x[2] * (H - x[2]) / (H * H), 0.0)),
            ExtrapolationOutflowBoundary(; sponge_width = 16, sigma_sponge = 0.15),
            BounceBackBoundary((0.0, 0.0)),
            BounceBackBoundary((0.0, 0.0)),
        ),
    )
    obs = CylinderObstacle((xc, yc), R)
    sim = Simulation(
        CPU();
        dim = 2,
        N = N,
        bounds = ((0.0, L), (0.0, H)),
        collision = TRTCollision(; tau = tau, magic = 3 / 16),
        bcs = bcs,
        obstacles = obs,
    )
    init_fields!(sim; rho = 1.0, u = (U_mean, 0.0))
    run_simulation!(sim; nsteps = 1800)

    ir = interior_ranges(sim.grid)
    x = [cell_coord(sim.grid, 1, ix) for ix in 1:N[1]]
    y = [cell_coord(sim.grid, 2, iy) for iy in 1:N[2]]
    ux = Array(sim.state.fields.u[ir..., 1])
    uy = Array(sim.state.fields.u[ir..., 2])
    speed = sqrt.(ux .^ 2 .+ uy .^ 2) ./ U_max
    mask = Array(sim.obstacles.solid_mask[ir...])
    speed_plot = [mask[i, j] ? NaN : speed[i, j] for i in 1:N[1], j in 1:N[2]]

    fig = Figure(; size = (1120, 500))
    ax1 = Axis(
        fig[1, 1];
        title = L"2D Channel Cylinder Flow ($\mathrm{Re} = 20$, Curved Bouzidi): $|\mathbf{u}| / U_{\mathrm{max}}$",
        ylabel = L"y",
    )
    hm = heatmap!(ax1, x, y, speed_plot; colormap = :plasma)
    theta = range(0, 2 * pi; length = 120)
    lines!(ax1, xc .+ R .* cos.(theta), yc .+ R .* sin.(theta); color = :white, linewidth = 2)
    ylims!(ax1, 0.0, H)
    Colorbar(fig[1, 2], hm)

    j_mid = cld(N[2], 2)
    ax2 = Axis(
        fig[2, 1];
        title = L"Centerline Streamwise Velocity Recovery ($y \approx 0.205$)",
        xlabel = L"x",
        ylabel = L"u_x / U_{\mathrm{max}}",
    )
    lines!(ax2, x, [mask[i, j_mid] ? NaN : ux[i, j_mid] / U_max for i in 1:N[1]]; color = :royalblue, linewidth = 2)
    hlines!(ax2, [0.0]; color = :black, linestyle = :dash, linewidth = 1)
    linkxaxes!(ax1, ax2)
    xlims!(ax2, 0.0, L)
    hidexdecorations!(ax1; grid = false, ticks = false)
    rowsize!(fig.layout, 1, Aspect(1, H / L))
    colgap!(fig.layout, 1, 12)
    rowgap!(fig.layout, 1, 16)

    _save_fig(fig, "fig_cylinder_wake")
    GC.gc()
    return nothing
end

# ------------------------------------------------------------------------------
# 6. 2D2C Resistive Harris Current Sheet Reconnection
# ------------------------------------------------------------------------------
function generate_harris_reconnection()
    Lx, Ly = 12.8, 6.4
    lam = 0.5
    B0 = 0.13
    T0 = 0.65
    rho_inf = 0.6
    R_gas = 1.0 / 3.0
    gamma = 5.0 / 3.0
    psi0 = 0.06 * B0 * lam
    kx, ky = 2.0 * pi / Lx, pi / Ly
    N = (96, 48)
    w_y = ConductingWallBoundary((0.0, 0.0); Bn_wall = 0.0)
    bcs = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w_y, w_y))

    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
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
    )
    rho_fn = x -> rho_inf + (B0 * B0 / (2.0 * R_gas * T0)) * sech(x[2] / lam)^2
    p_fn = x -> rho_fn(x) * R_gas * T0
    B_fn = x -> (
        B0 * tanh(x[2] / lam) - psi0 * ky * cos(kx * x[1]) * sin(ky * x[2]),
        psi0 * kx * sin(kx * x[1]) * cos(ky * x[2]),
    )
    init_fields!(sim; rho = rho_fn, u = (0.0, 0.0), p = p_fn, B = B_fn)

    ts = Float64[0.0]
    fluxes = Float64[Float64(compute_reconnection_rate(sim; x_point = (0.0, 0.0)).reconnected_flux)]
    for _ in 1:6
        run_simulation!(sim; nsteps = 100)
        push!(ts, Float64(sim.t))
        push!(fluxes, Float64(compute_reconnection_rate(sim; x_point = (0.0, 0.0)).reconnected_flux))
    end

    x = [cell_coord(sim.grid, 1, ix) for ix in 1:N[1]]
    y = [cell_coord(sim.grid, 2, iy) for iy in 1:N[2]]
    Jz = Array(compute_current_density_field(sim)[:, :, 3])

    fig = Figure(; size = (1280, 440))
    ax1 = Axis(
        fig[1, 1];
        title = L"Harris Sheet Reconnection ($96 \times 48$): Current $J_z$",
        xlabel = L"x",
        ylabel = L"y",
        aspect = DataAspect(),
    )
    j_lim = max(abs(minimum(Jz)), abs(maximum(Jz)))
    hm = heatmap!(ax1, x, y, Jz; colormap = :RdBu, colorrange = (-j_lim, j_lim))
    Colorbar(fig[1, 2], hm)

    ax2 = Axis(fig[1, 3]; title = L"Reconnected Magnetic Flux $\Phi(t)$", xlabel = "Time (lattice steps)", ylabel = L"\Phi")
    lines!(ax2, ts, fluxes; color = :royalblue, linewidth = 2)
    scatter!(ax2, ts, fluxes; color = :royalblue, markersize = 8)
    colsize!(fig.layout, 1, Aspect(1, Lx / Ly))
    colgap!(fig.layout, 1, 10)
    colgap!(fig.layout, 2, 34)

    _save_fig(fig, "fig_harris_reconnection")
    GC.gc()
    return nothing
end

# ------------------------------------------------------------------------------
# 7. Supersonic MHD Bow Shock Past Magnetized Dipole Cylinder
# ------------------------------------------------------------------------------
function generate_magnetized_bow_shock()
    N = (96, 72)
    bounds = ((-4.0, 4.0), (-3.0, 3.0))
    gamma = 5 / 3
    a_inf = 0.18
    M_inf = 1.55
    u_inf = M_inf * a_inf
    p_inf = a_inf^2 / gamma
    b_imf = 0.015
    R_obs = 0.25
    c_obs = (-0.6, 0.0)
    dx = (bounds[1][2] - bounds[1][1]) / N[1]
    D_lat = 2.0 * R_obs / dx
    mu_lat = u_inf * D_lat / 100.0
    tau_g = 0.5 + 3.0 * mu_lat

    b_surf = 0.25
    dip = LineDipole2D((0.0, -b_surf * R_obs^2), c_obs; r_min = 0.08)
    obs = CylinderObstacle(c_obs, R_obs; thermal_bc = :adiabatic, magnetic_bc = :insulating)
    bcs = DomainBoundaries(
        2;
        faces = (
            SupersonicInflowBoundary(1.0, (u_inf, 0.0), p_inf; B_in = (0.0, b_imf), dim = 2, n_comp = 2),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )
    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = N,
        bounds = bounds,
        collision = HRRCollision(; tau = 0.56, sigma = 0.98),
        bcs = bcs,
        mhd = true,
        tau_g = tau_g,
        compressible = true,
        gamma = gamma,
        constant_transport = true,
        mu_visc = mu_lat,
        tau_max = 3.0,
        glm = true,
        glm_alpha = 0.15,
        shock_sensor = true,
        cubic_defect = true,
        field_splitting = dip,
        obstacles = obs,
    )
    init_fields!(
        sim;
        rho = 1.0,
        u = x -> begin
            r2 = (x[1] - c_obs[1])^2 + (x[2] - c_obs[2])^2
            s = clamp(1.0 - R_obs^2 / max(r2, R_obs^2), 0.0, 1.0)
            return (u_inf * s, 0.0)
        end,
        p = p_inf,
        B = (0.0, b_imf),
    )
    run_simulation!(sim; nsteps = 500)

    ir = interior_ranges(sim.grid)
    x = [cell_coord(sim.grid, 1, ix) for ix in 1:N[1]]
    y = [cell_coord(sim.grid, 2, iy) for iy in 1:N[2]]
    mask = Array(sim.obstacles.solid_mask[ir...])
    rho = [mask[i, j] ? NaN : Float64(sim.state.fields.rho[ir[1][i], ir[2][j]]) for i in 1:N[1], j in 1:N[2]]
    Btot = Array(total_magnetic_field(sim))
    Bmag = [
        mask[i, j] ? NaN : hypot(Float64(Btot[ir[1][i], ir[2][j], 1]), Float64(Btot[ir[1][i], ir[2][j], 2])) for
            i in 1:N[1], j in 1:N[2]
    ]
    Bmag_clamped = clamp.(Bmag, 0.0, 0.15)

    fig = Figure(; size = (1180, 480))
    theta = range(0, 2 * pi; length = 120)
    ax1 = Axis(
        fig[1, 1];
        title = L"Magnetized Cylinder Bow Shock ($M_\infty = 1.55$): $\rho$",
        xlabel = L"x",
        ylabel = L"y",
        aspect = DataAspect(),
    )
    hm1 = heatmap!(ax1, x, y, rho; colormap = :inferno)
    lines!(ax1, c_obs[1] .+ R_obs .* cos.(theta), c_obs[2] .+ R_obs .* sin.(theta); color = :cyan, linewidth = 1.8)
    Colorbar(fig[1, 2], hm1)

    ax2 = Axis(
        fig[1, 3];
        title = L"Total Magnetic Field $|\mathbf{B}_0 + \mathbf{B}_1|$ (clamped $0.15$)",
        xlabel = L"x",
        ylabel = L"y",
        aspect = DataAspect(),
    )
    hm2 = heatmap!(ax2, x, y, Bmag_clamped; colormap = :viridis)
    lines!(ax2, c_obs[1] .+ R_obs .* cos.(theta), c_obs[2] .+ R_obs .* sin.(theta); color = :white, linewidth = 1.8)
    Colorbar(fig[1, 4], hm2)

    data_aspect = (bounds[1][2] - bounds[1][1]) / (bounds[2][2] - bounds[2][1])
    colsize!(fig.layout, 1, Aspect(1, data_aspect))
    colsize!(fig.layout, 3, Aspect(1, data_aspect))
    colgap!(fig.layout, 1, 10)
    colgap!(fig.layout, 2, 36)
    colgap!(fig.layout, 3, 10)
    resize_to_layout!(fig)

    _save_fig(fig, "fig_magnetized_bow_shock")
    GC.gc()
    return nothing
end

# ------------------------------------------------------------------------------
# 8. High-Mach Vectorial Boris-MHD Bow Shock (M_inf = 8.0, M_A = 8.0)
# ------------------------------------------------------------------------------
function generate_vectorial_high_mach_bow_shock()
    N = (140, 100)
    bounds = ((-2.0, 2.2), (-1.5, 1.5))
    rho_in = 1.0
    u_inf = 0.24
    c_s = 0.03
    gamma = 5 / 3
    p_in = rho_in * c_s^2 / gamma
    R_obs = 0.25
    c_obs = (0.0, 0.0)
    dx = (bounds[1][2] - bounds[1][1]) / N[1]
    D_lat = 2.0 * R_obs / dx
    mu_lat = u_inf * D_lat / 80.0
    tau_g = 0.5 + 3.0 * mu_lat

    function _run_case(use_dipole::Bool)
        b_imf = use_dipole ? 0.03 : 0.0
        bg = use_dipole ? LineDipole2D((0.0, -0.6 * R_obs^2), c_obs; r_min = 0.1) : NoBackgroundField()
        obs = CylinderObstacle(c_obs, R_obs; thermal_bc = :adiabatic, magnetic_bc = :insulating)
        bcs = DomainBoundaries(
            2;
            faces = (
                SupersonicInflowBoundary(
                    rho_in, (u_inf, 0.0), p_in; B_in = (0.0, b_imf), dim = 2, n_comp = 2
                ),
                ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1),
                ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1),
                ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.1),
            ),
        )
        sim = Simulation(
            CPU();
            dim = 2,
            n_comp = 2,
            N = N,
            bounds = bounds,
            bcs = bcs,
            obstacles = obs,
            mhd = true,
            field_splitting = bg,
            tau_g = tau_g,
            constant_transport = true,
            mu_visc = mu_lat,
            compressible = true,
            compressible_scheme = :vectorial,
            boris_cA = 0.35,
            tau_v = 0.505,
            gamma = gamma,
            glm = true,
            shock_sensor = true,
        )
        r_cav = use_dipole ? 0.65 : R_obs
        init_fields!(
            sim;
            rho = rho_in,
            u = x -> begin
                r = hypot(x[1] - c_obs[1], x[2] - c_obs[2])
                s = use_dipole ?
                    clamp((r - R_obs) / (r_cav - R_obs), 0.0, 1.0)^2 :
                    clamp(1.0 - R_obs^2 / max(r^2, R_obs^2), 0.0, 1.0)
                return (u_inf * s, 0.0)
            end,
            p = p_in,
            B = x -> begin
                r = hypot(x[1] - c_obs[1], x[2] - c_obs[2])
                s = use_dipole ? clamp((r - R_obs) / (r_cav - R_obs), 0.0, 1.0)^2 : 0.0
                return (0.0, b_imf * s)
            end,
        )
        run_simulation!(sim; nsteps = 360)
        return sim
    end

    sim_dip = _run_case(true)
    sim_unm = _run_case(false)

    ir = interior_ranges(sim_dip.grid)
    x = [cell_coord(sim_dip.grid, 1, ix) for ix in 1:N[1]]
    y = [cell_coord(sim_dip.grid, 2, iy) for iy in 1:N[2]]
    mask = Array(sim_dip.obstacles.solid_mask[ir...])
    rho_dip = [mask[i, j] ? NaN : Float64(sim_dip.state.fields.rho[ir[1][i], ir[2][j]]) for i in 1:N[1], j in 1:N[2]]
    rho_unm = [mask[i, j] ? NaN : Float64(sim_unm.state.fields.rho[ir[1][i], ir[2][j]]) for i in 1:N[1], j in 1:N[2]]

    j_mid = cld(N[2], 2)
    up_idx = [i for i in 1:N[1] if x[i] < -R_obs]

    fig = Figure(; size = (1220, 480))
    theta = range(0, 2 * pi; length = 120)
    ax1 = Axis(
        fig[1, 1];
        title = L"Vectorial Boris-MHD Dipole Bow Shock ($M_\infty = 8,\; M_A = 8$): $\rho$",
        xlabel = L"x",
        ylabel = L"y",
        aspect = DataAspect(),
    )
    hm1 = heatmap!(ax1, x, y, rho_dip; colormap = :inferno)
    lines!(ax1, c_obs[1] .+ R_obs .* cos.(theta), c_obs[2] .+ R_obs .* sin.(theta); color = :cyan, linewidth = 1.8)
    Colorbar(fig[1, 2], hm1)

    ax2 = Axis(
        fig[1, 3];
        title = L"Stagnation-Line Density ($y \approx 0$): Magnetic Standoff",
        xlabel = L"x",
        ylabel = L"\rho / \rho_\infty",
    )
    lines!(ax2, x[up_idx], rho_unm[up_idx, j_mid]; color = :slategray, linestyle = :dash, linewidth = 2.2, label = "Unmagnetized cylinder")
    lines!(ax2, x[up_idx], rho_dip[up_idx, j_mid]; color = :crimson, linewidth = 2.4, label = L"Dipole ($B_{\mathrm{surf}} = 0.6$, Boris $c_A = 0.35$)")
    vlines!(ax2, [-R_obs]; color = :black, linestyle = :dot, linewidth = 1.4, label = L"Obstacle edge ($x = -R$)")
    axislegend(ax2; position = :lt, labelsize = 15, backgroundcolor = (:white, 0.88))

    data_aspect = (bounds[1][2] - bounds[1][1]) / (bounds[2][2] - bounds[2][1])
    colsize!(fig.layout, 1, Aspect(1, data_aspect))
    colgap!(fig.layout, 1, 10)
    colgap!(fig.layout, 2, 34)
    resize_to_layout!(fig)

    _save_fig(fig, "fig_vectorial_high_mach_bow_shock")
    GC.gc()
    return nothing
end

# ------------------------------------------------------------------------------
# 8. Measured M19 Hardware Throughput & MS-MPI Scaling Summary
# ------------------------------------------------------------------------------
function generate_mpi_performance_summary()
    # Exact M19 measurements from benchmark/cpu_kernels.jl, gpu_kernels.jl, mpi_scaling.jl
    fig = Figure(; size = (1180, 490))

    labels = [
        "Iso Hydro\n(D3Q19)",
        "Iso MHD\n(+D3Q7×3)",
        "Comp MHD+GLM\n(D3Q27×2+Q7×4)",
    ]
    cpu_1t = [3.76, 2.08, 0.41]
    cpu_4t = [14.77, 10.2, 1.57]
    gpu_fp64 = [396.52, 254.8, 27.02]
    gpu_fp32 = [1732.43, 521.06, 151.86]

    ax1 = Axis(
        fig[1, 1];
        title = "3D3C Measured Throughput (CPU vs RTX 5070)",
        xticks = (1:3, labels),
        xticklabelsize = 16,
        ylabel = "MLUPS",
        yscale = log10,
        limits = (nothing, (0.2, 8000.0)),
    )
    xs = collect(1:3)
    w = 0.18
    barplot!(ax1, xs .- 1.5w, cpu_1t; fillto = 0.2, width = w, color = :slategray, label = "CPU 1T FP64")
    barplot!(ax1, xs .- 0.5w, cpu_4t; fillto = 0.2, width = w, color = :royalblue, label = "CPU 4T FP64")
    barplot!(ax1, xs .+ 0.5w, gpu_fp64; fillto = 0.2, width = w, color = :darkorange, label = "GPU FP64")
    barplot!(ax1, xs .+ 1.5w, gpu_fp32; fillto = 0.2, width = w, color = :crimson, label = "GPU FP32")
    axislegend(ax1; position = :rt, labelsize = 16, nbanks = 2, backgroundcolor = (:white, 0.88))

    ranks = [1, 2, 4]
    strong_2d = [100.0, 102.4, 93.6]
    strong_3d = [100.0, 94.0, 86.5]
    weak_2d = [100.0, 89.8, 89.8]
    weak_3d = [100.0, 93.2, 89.8]
    ax2 = Axis(
        fig[1, 2];
        title = "MS-MPI Parallel Efficiency (CompMHD+GLM)",
        xlabel = L"MPI Ranks ($n$)",
        ylabel = "Parallel Efficiency (%)",
        xticks = ranks,
        limits = (nothing, (68, 110)),
    )
    lines!(ax2, ranks, strong_2d; color = :royalblue, linewidth = 2, label = L"Strong 2D2C ($256^2$)")
    scatter!(ax2, ranks, strong_2d; color = :royalblue, markersize = 7)
    lines!(ax2, ranks, strong_3d; color = :darkorange, linewidth = 2, label = L"Strong 3D3C ($48 \times 32^2$)")
    scatter!(ax2, ranks, strong_3d; color = :darkorange, markersize = 7)
    lines!(ax2, ranks, weak_2d; color = :teal, linestyle = :dash, linewidth = 2, label = L"Weak 2D2C ($128^2$/rank)")
    scatter!(ax2, ranks, weak_2d; color = :teal, markersize = 7)
    lines!(ax2, ranks, weak_3d; color = :crimson, linestyle = :dash, linewidth = 2, label = L"Weak 3D3C ($24^3$/rank)")
    scatter!(ax2, ranks, weak_3d; color = :crimson, markersize = 7)
    axislegend(ax2; position = :lb, labelsize = 16, backgroundcolor = (:white, 0.88))
    colgap!(fig.layout, 1, 30)

    _save_fig(fig, "fig_mpi_performance_summary")
    GC.gc()
    return nothing
end

# ------------------------------------------------------------------------------
# 10. 2D3C Hall-GEM Harris Reconnection: Quadrupolar Hall B_z & Reconnection Rate
# ------------------------------------------------------------------------------
function generate_hall_reconnection()
    println("  [10/10] Hall-GEM 2D3C magnetic reconnection (quadrupolar B_z)...")
    Nx, Ny = 128, 64
    Lx, Ly = Float64(Nx), Float64(Ny)
    B0 = 0.1
    delta = 3.0
    p0 = 0.06
    psi_pert = 0.05 * B0 * Ly / (2.0 * pi)
    nsteps = 500
    sample_every = 20

    function run_case(d_i::Float64)
        w_y = ConductingWallBoundary((0.0, 0.0, 0.0); Bn_wall = 0.0)
        bcs = DomainBoundaries(2; faces = (PeriodicBoundary(), PeriodicBoundary(), w_y, w_y))
        sim = Simulation(
            CPU();
            dim = 2,
            n_comp = 3,
            N = (Nx, Ny),
            bounds = ((0.0, Lx), (0.0, Ly)),
            bcs = bcs,
            mhd = true,
            tau_g = 0.525,
            mu_visc = 0.0,
            tau_v = 0.525,
            hall_di = d_i,
            compressible = true,
            compressible_scheme = :vectorial,
            gamma = 5.0 / 3.0,
            glm = true,
            shock_sensor = false,
        )
        init_fields!(
            sim;
            rho = x -> begin
                y = x[2] - 0.5 * Ly
                1.0 + 0.5 * (B0^2 / p0) * sech(y / delta)^2
            end,
            u = (0.0, 0.0, 0.0),
            p = x -> begin
                y = x[2] - 0.5 * Ly
                p0 + 0.5 * B0^2 * sech(y / delta)^2
            end,
            B = x -> begin
                xc = x[1] - 0.5 * Lx
                yc = x[2] - 0.5 * Ly
                bx = B0 * tanh(yc / delta) - psi_pert * (pi / Ly) * cos(2.0 * pi * xc / Lx) * sin(pi * yc / Ly)
                by = psi_pert * (2.0 * pi / Lx) * sin(2.0 * pi * xc / Lx) * cos(pi * yc / Ly)
                return (bx, by, 0.0)
            end,
        )
        ir = interior_ranges(sim.grid)
        rec0 = compute_reconnection_rate(sim; x_point = (0.5 * Lx, 0.5 * Ly))
        flux0 = Float64(rec0.reconnected_flux)
        ts = Float64[0.0]
        dflux = Float64[0.0]
        max_bz = Float64[0.0]
        for s in sample_every:sample_every:nsteps
            run_simulation!(sim; nsteps = sample_every)
            rec = compute_reconnection_rate(sim; x_point = (0.5 * Lx, 0.5 * Ly))
            push!(ts, Float64(s))
            push!(dflux, Float64(rec.reconnected_flux) - flux0)
            push!(max_bz, maximum(abs, sim.state.fields.B[ir..., 3]) / B0)
        end
        return sim, ts, dflux, max_bz
    end

    sim_res, ts, dflux_res, _ = run_case(0.0)
    sim_hall, _, dflux_hall, bz_peak_hall = run_case(2.5)
    @assert sim_res.work.floor_hits[1] == 0 && sim_hall.work.floor_hits[1] == 0

    ir = interior_ranges(sim_hall.grid)
    Bx = Array(sim_hall.state.fields.B[ir..., 1])
    By = Array(sim_hall.state.fields.B[ir..., 2])
    Bz = Array(sim_hall.state.fields.B[ir..., 3]) ./ B0
    J = compute_current_density_field(sim_hall)
    Jz = J[:, :, 3]

    # Integrate in-plane magnetic flux function A_z (B_x = ∂_y A_z, B_y = -∂_x A_z)
    Az = zeros(Float64, Nx, Ny)
    for ix in 2:Nx
        Az[ix, 1] = Az[ix - 1, 1] - 0.5 * (By[ix - 1, 1] + By[ix, 1])
    end
    for iy in 2:Ny, ix in 1:Nx
        Az[ix, iy] = Az[ix, iy - 1] + 0.5 * (Bx[ix, iy - 1] + Bx[ix, iy])
    end

    xs = [cell_coord(sim_hall.grid, 1, ix) - 0.5 * Lx for ix in 1:Nx]
    ys = [cell_coord(sim_hall.grid, 2, iy) - 0.5 * Ly for iy in 1:Ny]

    fig = Figure(; size = (1560, 300), fontsize = 15)

    bz_lim = maximum(abs, Bz)
    ax1 = Axis(
        fig[1, 1];
        title = L"Hall Magnetic Field $B_z / B_0$ ($d_i = 2.5$)",
        titlesize = 15,
        xlabel = L"x - L_x/2",
        ylabel = L"y - L_y/2",
        aspect = DataAspect(),
    )
    hm1 = heatmap!(ax1, xs, ys, Bz; colormap = :RdBu, colorrange = (-bz_lim, bz_lim))
    contour!(ax1, xs, ys, Az; levels = 14, color = (:black, 0.55), linewidth = 1.0)
    Colorbar(fig[1, 2], hm1; label = L"B_z / B_0", width = 14)

    jz_lim = maximum(abs, Jz)
    ax2 = Axis(
        fig[1, 3];
        title = L"Current Density $J_z$ (Hall X-Point)",
        titlesize = 15,
        xlabel = L"x - L_x/2",
        ylabel = L"y - L_y/2",
        aspect = DataAspect(),
    )
    hm2 = heatmap!(ax2, xs, ys, Jz; colormap = :inferno, colorrange = (-jz_lim, 0.25 * jz_lim))
    contour!(ax2, xs, ys, Az; levels = 14, color = (:white, 0.45), linewidth = 0.9)
    Colorbar(fig[1, 4], hm2; label = L"J_z", width = 14)

    ax3 = Axis(
        fig[1, 5];
        title = "Hall vs Resistive Reconnection",
        titlesize = 15,
        xlabel = "Lattice Time Steps",
        ylabel = L"\Delta\Phi(t)\text{ / }\max|B_z|/B_0",
    )
    lines!(ax3, ts, dflux_hall; color = :crimson, linewidth = 2.5, label = L"\Delta\Phi\ (d_i = 2.5)")
    lines!(ax3, ts, dflux_res; color = :royalblue, linestyle = :dash, linewidth = 2.2, label = L"\Delta\Phi\ (d_i = 0)")
    lines!(ax3, ts, bz_peak_hall; color = :darkorange, linestyle = :dot, linewidth = 2.5, label = L"\max|B_z|/B_0\ (d_i = 2.5)")
    axislegend(ax3; position = :lt, labelsize = 13, backgroundcolor = (:white, 0.88))

    colsize!(fig.layout, 1, Aspect(1, 2.0))
    colsize!(fig.layout, 3, Aspect(1, 2.0))
    colgap!(fig.layout, 1, 8)
    colgap!(fig.layout, 2, 22)
    colgap!(fig.layout, 3, 8)
    colgap!(fig.layout, 4, 24)

    _save_fig(fig, "fig_hall_reconnection_2d")
    GC.gc()
    return nothing
end

function _bilinear_iono_phi(sol, th::Float64, ph::Float64)
    fi = clamp(th / sol.dtheta + 1.0, 1.0, Float64(sol.n_theta))
    i0 = clamp(floor(Int, fi), 1, sol.n_theta - 1)
    i1 = i0 + 1
    wt = fi - i0
    fj = mod(ph, 2 * pi) / sol.dphi + 1.0
    j0_raw = floor(Int, fj)
    wp = fj - j0_raw
    j0 = mod1(j0_raw, sol.n_phi)
    j1 = mod1(j0_raw + 1, sol.n_phi)
    P = sol.phi_solved
    return (1.0 - wt) * ((1.0 - wp) * P[i0, j0] + wp * P[i0, j1]) +
        wt * ((1.0 - wp) * P[i1, j0] + wp * P[i1, j1])
end

function generate_magnetosphere_mi_coupling_3d()
    r_sph = 0.25
    r_cav = 0.65
    rho_inf = 1.0
    u_inf = 0.15
    p_inf = 0.0009
    p_wall = 0.015
    Bz_imf = -0.018
    B_surf = 1.0

    dip = DipoleField((0.0, 0.0, -B_surf * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.08)
    obs = SphereObstacle(
        (0.0, 0.0, 0.0), r_sph;
        hydro_bc = :magnetosphere_inner,
        rho_wall = 1.0,
        p_wall = p_wall,
        magnetic_bc = :conducting,
    )
    iono = IonosphereConfig(
        ;
        r_iono = 0.125,
        r_fac = 0.4,
        r_ib = r_sph,
        n_theta_hem = 17,
        n_phi = 64,
        conductance = UniformConductance(5.0, 2.0),
        couple_every = 2,
        u_max = 0.08,
        low_lat_bc = :dirichlet,
        tol = 1.0e-11,
    )
    bcs = DomainBoundaries(
        3;
        faces = (
            SupersonicInflowBoundary(rho_inf, (u_inf, 0.0, 0.0), p_inf; dim = 3, B_in = (0.0, 0.0, Bz_imf)),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )

    N = (64, 48, 48)
    sim = Simulation(
        CPU();
        dim = 3,
        n_comp = 3,
        N = N,
        bounds = ((-1.6, 2.4), (-1.5, 1.5), (-1.5, 1.5)),
        bcs = bcs,
        mhd = true,
        tau_g = 0.54,
        mu_visc = 0.002,
        compressible = true,
        compressible_scheme = :vectorial,
        boris_cA = 0.22,
        tau_v = 0.535,
        gamma = 5.0 / 3.0,
        glm = true,
        shock_sensor = true,
        field_splitting = dip,
        obstacles = obs,
        ionosphere = iono,
    )

    init_fields!(
        sim;
        rho = rho_inf,
        u = x -> begin
            r = hypot(x[1], x[2], x[3])
            fac = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
            return (u_inf * fac, 0.0, 0.0)
        end,
        p = x -> begin
            r = hypot(x[1], x[2], x[3])
            fac = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
            return p_wall * (1.0 - fac) + p_inf * fac
        end,
        B = (0.0, 0.0, Bz_imf),
    )

    nsteps = 180
    ts = Int[]
    cpcp_n = Float64[]
    cpcp_s = Float64[]
    for k in 1:nsteps
        step!(sim)
        if k % 4 == 0
            cval = cross_polar_cap_potential(sim)
            push!(ts, k)
            push!(cpcp_n, Float64(cval.north))
            push!(cpcp_s, Float64(cval.south))
        end
    end

    ir = interior_ranges(sim.grid)
    Nx, Ny, Nz = N
    iy_mid = Ny ÷ 2
    xs = [cell_coord(sim.grid, 1, ix) for ix in 1:Nx]
    zs = [cell_coord(sim.grid, 3, iz) for iz in 1:Nz]
    dx = sim.grid.dx

    rho_xz = Matrix{Float64}(undef, Nx, Nz)
    Bx_xz = Matrix{Float64}(undef, Nx, Nz)
    Bz_xz = Matrix{Float64}(undef, Nx, Nz)
    for iz in 1:Nz, ix in 1:Nx
        r = hypot(xs[ix], zs[iz])
        if r < r_sph
            rho_xz[ix, iz] = NaN
            Bx_xz[ix, iz] = 0.0
            Bz_xz[ix, iz] = 0.0
        else
            rho_xz[ix, iz] = sim.state.fields.rho[ir[1][ix], ir[2][iy_mid], ir[3][iz]]
            Bx_xz[ix, iz] = sim.state.fields.B[ir[1][ix], ir[2][iy_mid], ir[3][iz], 1] +
                sim.state.fields.B0[ir[1][ix], ir[2][iy_mid], ir[3][iz], 1]
            Bz_xz[ix, iz] = sim.state.fields.B[ir[1][ix], ir[2][iy_mid], ir[3][iz], 3] +
                sim.state.fields.B0[ir[1][ix], ir[2][iy_mid], ir[3][iz], 3]
        end
    end

    # In-plane magnetic flux function Ay in meridional y=0 plane (dAy/dz = Bx, dAy/dx = -Bz)
    Ay_xz = zeros(Float64, Nx, Nz)
    for ix in 2:Nx
        Ay_xz[ix, 1] = Ay_xz[ix - 1, 1] - 0.5 * (Bz_xz[ix, 1] + Bz_xz[ix - 1, 1]) * dx
    end
    for iz in 2:Nz, ix in 1:Nx
        Ay_xz[ix, iz] = Ay_xz[ix, iz - 1] + 0.5 * (Bx_xz[ix, iz] + Bx_xz[ix, iz - 1]) * dx
    end
    for iz in 1:Nz, ix in 1:Nx
        if hypot(xs[ix], zs[iz]) < r_sph * 1.05
            Ay_xz[ix, iz] = NaN
        end
    end

    # Northern polar cap dial projection (colatitude theta <= 48 deg)
    # Noon (sunward -x, phi=pi) at top (+Y), Dawn (+y, phi=+pi/2) on right (+X), Dusk (-y, phi=-pi/2) on left (-X)
    c = sim.ionosphere
    rmax_deg = 48.0
    n_dial = 160
    xd = range(-rmax_deg, rmax_deg; length = n_dial)
    yd = range(-rmax_deg, rmax_deg; length = n_dial)
    phi_dial = fill(NaN, n_dial, n_dial)
    for j in 1:n_dial, i in 1:n_dial
        r_deg = hypot(xd[i], yd[j])
        if r_deg <= rmax_deg
            th = deg2rad(r_deg)
            ph = atan(xd[i], -yd[j])
            phi_dial[i, j] = _bilinear_iono_phi(c.solver, th, ph)
        end
    end
    phi_lim = max(maximum(abs, Iterators.filter(isfinite, phi_dial)), 1.0e-6)

    fig = Figure(; size = (1560, 380), fontsize = 13)

    # Panel 1: Meridional density + magnetic field lines
    ax1 = Axis(
        fig[1, 1];
        title = L"3D Meridional Slice ($y=0$, $M_\infty \approx 3.9$, $B_{z,\text{IMF}} < 0$)",
        titlesize = 14,
        xlabel = L"x",
        ylabel = L"z",
        aspect = DataAspect(),
    )
    hm1 = heatmap!(ax1, xs, zs, rho_xz; colormap = :inferno, colorrange = (0.6, max(2.2, maximum(Iterators.filter(isfinite, rho_xz)))))
    contour!(ax1, xs, zs, Ay_xz; levels = 18, color = (:white, 0.55), linewidth = 0.9)
    ang = range(0, 2pi; length = 120)
    poly!(ax1, Point2f.(r_sph .* cos.(ang), r_sph .* sin.(ang)); color = :gray15, strokecolor = :white, strokewidth = 1.4)
    lines!(ax1, 0.4 .* cos.(ang), 0.4 .* sin.(ang); color = (:cyan, 0.8), linestyle = :dash, linewidth = 1.1)
    Colorbar(fig[1, 2], hm1; label = L"\rho / \rho_\infty", width = 14)

    # Panel 2: Northern Polar Cap Ionospheric Potential Phi
    ax2 = Axis(
        fig[1, 3];
        title = L"Northern Ionosphere Potential $\Phi(\theta, \phi)$",
        titlesize = 14,
        aspect = DataAspect(),
        limits = ((-70, 70), (-60, 60)),
    )
    hidedecorations!(ax2)
    hidespines!(ax2)
    hm2 = heatmap!(ax2, xd, yd, phi_dial .* 1.0e3; colormap = Reverse(:RdBu), colorrange = (-phi_lim * 1.0e3, phi_lim * 1.0e3))
    contour!(ax2, xd, yd, phi_dial .* 1.0e3; levels = 10, color = (:black, 0.55), linewidth = 0.9)
    for rdeg in (15.0, 30.0, 45.0)
        lines!(ax2, rdeg .* cos.(ang), rdeg .* sin.(ang); color = (:gray30, 0.65), linestyle = :dot, linewidth = 0.9)
    end
    lines!(ax2, rmax_deg .* cos.(ang), rmax_deg .* sin.(ang); color = :black, linewidth = 1.2)
    text!(ax2, 0.0, 50.5; text = "Noon (12 MLT)", align = (:center, :bottom), fontsize = 11)
    text!(ax2, 0.0, -50.5; text = "Midnight (00)", align = (:center, :top), fontsize = 11)
    text!(ax2, 50.5, 0.0; text = "Dawn\n(06)", align = (:left, :center), fontsize = 10)
    text!(ax2, -50.5, 0.0; text = "Dusk\n(18)", align = (:right, :center), fontsize = 10)
    Colorbar(fig[1, 4], hm2; label = L"\Phi\ (\times 10^{-3})", width = 14)

    # Panel 3: Cross-Polar-Cap Potential history
    ax3 = Axis(
        fig[1, 5];
        title = "Cross-Polar-Cap Potential (CPCP)",
        titlesize = 14,
        xlabel = "Lattice Time Steps",
        ylabel = L"\Delta\Phi_{\text{CPCP}}\ (\times 10^{-3})",
    )
    lines!(ax3, ts, cpcp_n .* 1.0e3; color = :crimson, linewidth = 2.4, label = "Northern Polar Cap")
    lines!(ax3, ts, cpcp_s .* 1.0e3; color = :royalblue, linestyle = :dash, linewidth = 2.2, label = "Southern Polar Cap")
    axislegend(ax3; position = :rb, labelsize = 12, backgroundcolor = (:white, 0.88))

    colsize!(fig.layout, 1, Aspect(1, 4.0 / 3.0))
    colsize!(fig.layout, 3, Aspect(1, 70.0 / 60.0))
    colgap!(fig.layout, 1, 8)
    colgap!(fig.layout, 2, 18)
    colgap!(fig.layout, 3, 8)
    colgap!(fig.layout, 4, 22)

    _save_fig(fig, "fig_magnetosphere_mi_coupling_3d")
    GC.gc()
    return nothing
end

function _extract_meridional_slice(sim_lvl, r_sph::Float64)
    ir = interior_ranges(sim_lvl.grid)
    Nx, Ny, Nz = sim_lvl.grid.N
    iy_mid = Ny ÷ 2
    xs = [cell_coord(sim_lvl.grid, 1, ix) for ix in 1:Nx]
    zs = [cell_coord(sim_lvl.grid, 3, iz) for iz in 1:Nz]
    dx = sim_lvl.grid.dx
    rho_xz = Matrix{Float64}(undef, Nx, Nz)
    Bx_xz = Matrix{Float64}(undef, Nx, Nz)
    Bz_xz = Matrix{Float64}(undef, Nx, Nz)
    for iz in 1:Nz, ix in 1:Nx
        r = hypot(xs[ix], zs[iz])
        if r < r_sph
            rho_xz[ix, iz] = NaN
            Bx_xz[ix, iz] = 0.0
            Bz_xz[ix, iz] = 0.0
        else
            rho_xz[ix, iz] = sim_lvl.state.fields.rho[ir[1][ix], ir[2][iy_mid], ir[3][iz]]
            Bx_xz[ix, iz] = sim_lvl.state.fields.B[ir[1][ix], ir[2][iy_mid], ir[3][iz], 1] +
                sim_lvl.state.fields.B0[ir[1][ix], ir[2][iy_mid], ir[3][iz], 1]
            Bz_xz[ix, iz] = sim_lvl.state.fields.B[ir[1][ix], ir[2][iy_mid], ir[3][iz], 3] +
                sim_lvl.state.fields.B0[ir[1][ix], ir[2][iy_mid], ir[3][iz], 3]
        end
    end
    Ay_xz = zeros(Float64, Nx, Nz)
    for ix in 2:Nx
        Ay_xz[ix, 1] = Ay_xz[ix - 1, 1] - 0.5 * (Bz_xz[ix, 1] + Bz_xz[ix - 1, 1]) * dx
    end
    for iz in 2:Nz, ix in 1:Nx
        Ay_xz[ix, iz] = Ay_xz[ix, iz - 1] + 0.5 * (Bx_xz[ix, iz] + Bx_xz[ix, iz - 1]) * dx
    end
    for iz in 1:Nz, ix in 1:Nx
        if hypot(xs[ix], zs[iz]) < r_sph * 1.05
            Ay_xz[ix, iz] = NaN
        end
    end
    return xs, zs, rho_xz, Ay_xz
end

function generate_nested_magnetosphere_3d()
    r_sph = 0.25
    r_cav = 0.65
    rho_inf = 1.0
    u_inf = 0.15
    p_inf = 0.0009
    p_wall = 0.015
    Bz_imf = -0.018
    B_surf = 1.0

    dip = DipoleField((0.0, 0.0, -B_surf * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.08)
    obs = SphereObstacle(
        (0.0, 0.0, 0.0), r_sph;
        hydro_bc = :magnetosphere_inner,
        rho_wall = 1.0,
        p_wall = p_wall,
        magnetic_bc = :conducting,
    )
    iono = IonosphereConfig(
        ;
        r_iono = 0.125,
        r_fac = 0.4,
        r_ib = r_sph,
        n_theta_hem = 13,
        n_phi = 48,
        conductance = UniformConductance(5.0, 2.0),
        couple_every = 4,
        u_max = 0.08,
        low_lat_bc = :dirichlet,
        tol = 1.0e-11,
    )
    bcs = DomainBoundaries(
        3;
        faces = (
            SupersonicInflowBoundary(rho_inf, (u_inf, 0.0, 0.0), p_inf; dim = 3, B_in = (0.0, 0.0, Bz_imf)),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )
    ref = NestedRefinementConfig(
        NestedBox((5:24, 9:24, 9:24)),
        NestedBox((11:30, 9:24, 9:24)),
    )
    sim = Simulation(
        CPU();
        dim = 3,
        n_comp = 3,
        N = (40, 32, 32),
        bounds = ((-3.0, 7.0), (-4.0, 4.0), (-4.0, 4.0)),
        bcs = bcs,
        mhd = true,
        tau_g = 0.51,
        mu_visc = 0.0005,
        compressible = true,
        compressible_scheme = :vectorial,
        boris_cA = 0.22,
        tau_v = 0.535,
        gamma = 5.0 / 3.0,
        glm = true,
        shock_sensor = true,
        field_splitting = dip,
        obstacles = obs,
        ionosphere = iono,
        refinement = ref,
    )
    init_fields!(
        sim;
        rho = rho_inf,
        u = x -> begin
            r = hypot(x[1], x[2], x[3])
            fac = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
            return (u_inf * fac, 0.0, 0.0)
        end,
        p = x -> begin
            r = hypot(x[1], x[2], x[3])
            fac = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
            return p_wall * (1.0 - fac) + p_inf * fac
        end,
        B = (0.0, 0.0, Bz_imf),
    )
    run_simulation!(sim; nsteps = 45)

    l0 = level_sim(sim, 0)
    l1 = level_sim(sim, 1)
    l2 = level_sim(sim, 2)
    x0, z0, rho0, Ay0 = _extract_meridional_slice(l0, r_sph)
    x1, z1, rho1, _ = _extract_meridional_slice(l1, r_sph)
    x2, z2, rho2, Ay2 = _extract_meridional_slice(l2, r_sph)
    rho_hi = max(2.2, maximum(Iterators.filter(isfinite, rho2)))

    # Northern polar cap dial projection (colatitude <= 48 deg)
    c = l2.ionosphere
    rmax_deg = 48.0
    n_dial = 160
    xd = range(-rmax_deg, rmax_deg; length = n_dial)
    yd = range(-rmax_deg, rmax_deg; length = n_dial)
    phi_dial = fill(NaN, n_dial, n_dial)
    for j in 1:n_dial, i in 1:n_dial
        r_deg = hypot(xd[i], yd[j])
        if r_deg <= rmax_deg
            th = deg2rad(r_deg)
            ph = atan(xd[i], -yd[j])
            phi_dial[i, j] = _bilinear_iono_phi(c.solver, th, ph)
        end
    end
    phi_lim = max(maximum(abs, Iterators.filter(isfinite, phi_dial)), 1.0e-6)

    fig = Figure(; size = (1560, 380), fontsize = 13)
    ang = range(0, 2pi; length = 120)

    # Panel 1: Global 3-level composite meridional slice
    ax1 = Axis(
        fig[1, 1];
        title = L"Global 3-Level Composite ($4{:}1$, $21.3\times$ Cell Savings)",
        titlesize = 14,
        xlabel = L"x",
        ylabel = L"z",
        aspect = DataAspect(),
    )
    hm1 = heatmap!(ax1, x0, z0, rho0; colormap = :inferno, colorrange = (0.6, rho_hi))
    heatmap!(ax1, x1, z1, rho1; colormap = :inferno, colorrange = (0.6, rho_hi))
    heatmap!(ax1, x2, z2, rho2; colormap = :inferno, colorrange = (0.6, rho_hi))
    contour!(ax1, x0, z0, Ay0; levels = 18, color = (:white, 0.45), linewidth = 0.8)
    # Level 1 & Level 2 nesting boxes
    b1x, b1z = l1.grid.bounds[1], l1.grid.bounds[3]
    b2x, b2z = l2.grid.bounds[1], l2.grid.bounds[3]
    lines!(ax1, [b1x[1], b1x[2], b1x[2], b1x[1], b1x[1]], [b1z[1], b1z[1], b1z[2], b1z[2], b1z[1]]; color = :cyan, linestyle = :dash, linewidth = 1.5)
    lines!(ax1, [b2x[1], b2x[2], b2x[2], b2x[1], b2x[1]], [b2z[1], b2z[1], b2z[2], b2z[2], b2z[1]]; color = :lime, linewidth = 1.6)
    poly!(ax1, Point2f.(r_sph .* cos.(ang), r_sph .* sin.(ang)); color = :gray15, strokecolor = :white, strokewidth = 1.2)
    text!(ax1, b1x[2] - 0.15, b1z[2] - 0.18; text = "L1 (2×)", color = :cyan, align = (:right, :top), fontsize = 11)
    text!(ax1, b2x[2] - 0.1, b2z[2] - 0.12; text = "L2 (4×)", color = :lime, align = (:right, :top), fontsize = 11)
    Colorbar(fig[1, 2], hm1; label = L"\rho / \rho_\infty", width = 14)

    # Panel 2: Zoomed Level 2 inner magnetosphere + dipole field lines + FAC shell
    ax2 = Axis(
        fig[1, 3];
        title = L"Finest Level L2 ($\Delta x = 0.0625$, Bow Shock & Dipole)",
        titlesize = 14,
        xlabel = L"x",
        ylabel = L"z",
        aspect = DataAspect(),
    )
    hm2 = heatmap!(ax2, x2, z2, rho2; colormap = :inferno, colorrange = (0.6, rho_hi))
    contour!(ax2, x2, z2, Ay2; levels = 18, color = (:white, 0.55), linewidth = 0.9)
    poly!(ax2, Point2f.(r_sph .* cos.(ang), r_sph .* sin.(ang)); color = :gray15, strokecolor = :white, strokewidth = 1.4)
    lines!(ax2, 0.4 .* cos.(ang), 0.4 .* sin.(ang); color = (:cyan, 0.85), linestyle = :dash, linewidth = 1.2)
    Colorbar(fig[1, 4], hm2; label = L"\rho / \rho_\infty", width = 14)

    # Panel 3: Northern Polar Cap Ionospheric Potential Phi
    ax3 = Axis(
        fig[1, 5];
        title = L"Northern Ionosphere Potential $\Phi(\theta, \phi)$",
        titlesize = 14,
        aspect = DataAspect(),
        limits = ((-70, 70), (-60, 60)),
    )
    hidedecorations!(ax3)
    hidespines!(ax3)
    hm3 = heatmap!(ax3, xd, yd, phi_dial .* 1.0e3; colormap = Reverse(:RdBu), colorrange = (-phi_lim * 1.0e3, phi_lim * 1.0e3))
    contour!(ax3, xd, yd, phi_dial .* 1.0e3; levels = 10, color = (:black, 0.55), linewidth = 0.9)
    for rdeg in (15.0, 30.0, 45.0)
        lines!(ax3, rdeg .* cos.(ang), rdeg .* sin.(ang); color = (:gray30, 0.65), linestyle = :dot, linewidth = 0.9)
    end
    lines!(ax3, rmax_deg .* cos.(ang), rmax_deg .* sin.(ang); color = :black, linewidth = 1.2)
    text!(ax3, 0.0, 50.5; text = "Noon (12 MLT)", align = (:center, :bottom), fontsize = 11)
    text!(ax3, 0.0, -50.5; text = "Midnight (00)", align = (:center, :top), fontsize = 11)
    text!(ax3, 50.5, 0.0; text = "Dawn\n(06)", align = (:left, :center), fontsize = 10)
    text!(ax3, -50.5, 0.0; text = "Dusk\n(18)", align = (:right, :center), fontsize = 10)
    Colorbar(fig[1, 6], hm3; label = L"\Phi\ (\times 10^{-3})", width = 14)

    colsize!(fig.layout, 1, Aspect(1, 10.0 / 8.0))
    colsize!(fig.layout, 3, Aspect(1, 2.5 / 2.0))
    colsize!(fig.layout, 5, Aspect(1, 70.0 / 60.0))
    colgap!(fig.layout, 1, 8)
    colgap!(fig.layout, 2, 18)
    colgap!(fig.layout, 3, 8)
    colgap!(fig.layout, 4, 18)
    colgap!(fig.layout, 5, 8)

    _save_fig(fig, "fig_nested_magnetosphere_3d")
    GC.gc()
    return nothing
end

function main()
    println("Generating documentation figures into ", relpath(FIGURES_DIR, REPO_ROOT), " ...")
    figures = Dict{String, Any}()

    generate_poiseuille_hartmann()
    record_figure!(
        figures,
        "fig_poiseuille_hartmann",
        ["docs/generate_figures.jl", "examples/poiseuille_hartmann_channel.jl"],
        "generate_poiseuille_hartmann()",
    )

    generate_alfven_dispersion()
    record_figure!(
        figures,
        "fig_alfven_dispersion",
        ["docs/generate_figures.jl", "examples/alfven_wave_1d3c.jl"],
        "generate_alfven_dispersion()",
    )

    generate_sod_briowu_shocks()
    record_figure!(
        figures,
        "fig_sod_briowu_shocks",
        ["docs/generate_figures.jl", "examples/sod_and_briowu_shocks.jl"],
        "generate_sod_briowu_shocks()",
    )

    generate_orszag_tang_2d()
    record_figure!(
        figures,
        "fig_orszag_tang_2d",
        ["docs/generate_figures.jl", "examples/orszag_tang_2d_glm.jl"],
        "generate_orszag_tang_2d()",
    )

    generate_cylinder_wake()
    record_figure!(
        figures,
        "fig_cylinder_wake",
        ["docs/generate_figures.jl", "examples/cylinder_wake_bouzidi.jl"],
        "generate_cylinder_wake()",
    )

    generate_harris_reconnection()
    record_figure!(
        figures,
        "fig_harris_reconnection",
        ["docs/generate_figures.jl", "examples/harris_reconnection_2d.jl"],
        "generate_harris_reconnection()",
    )

    generate_magnetized_bow_shock()
    record_figure!(
        figures,
        "fig_magnetized_bow_shock",
        ["docs/generate_figures.jl", "examples/magnetized_obstacle_bow_shock.jl"],
        "generate_magnetized_bow_shock()",
    )

    generate_vectorial_high_mach_bow_shock()
    record_figure!(
        figures,
        "fig_vectorial_high_mach_bow_shock",
        ["docs/generate_figures.jl", "examples/vectorial_high_mach_bow_shock.jl"],
        "generate_vectorial_high_mach_bow_shock()",
    )

    generate_mpi_performance_summary()
    record_figure!(
        figures,
        "fig_mpi_performance_summary",
        [
            "docs/generate_figures.jl",
            "benchmark/cpu_kernels.jl",
            "benchmark/gpu_kernels.jl",
            "benchmark/mpi_scaling.jl",
        ],
        "generate_mpi_performance_summary()",
    )

    generate_hall_reconnection()
    record_figure!(
        figures,
        "fig_hall_reconnection_2d",
        ["docs/generate_figures.jl", "examples/hall_reconnection_2d.jl"],
        "generate_hall_reconnection()",
    )

    generate_magnetosphere_mi_coupling_3d()
    record_figure!(
        figures,
        "fig_magnetosphere_mi_coupling_3d",
        ["docs/generate_figures.jl", "examples/magnetosphere_mi_coupling_3d.jl"],
        "generate_magnetosphere_mi_coupling_3d()",
    )

    generate_nested_magnetosphere_3d()
    record_figure!(
        figures,
        "fig_nested_magnetosphere_3d",
        ["docs/generate_figures.jl", "examples/nested_magnetosphere_3d.jl"],
        "generate_nested_magnetosphere_3d()",
    )

    write_manifest!(figures; generated_by = "docs/generate_figures.jl")
    println("Done generating all 12 documentation figures.")
    return nothing
end

main()
