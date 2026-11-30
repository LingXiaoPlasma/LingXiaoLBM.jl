using Test
using KernelAbstractions
using StaticArrays
using LingXiaoLBM

const MPI_TEST_HAS_MPI = let
    ok = false
    try
        @eval using MPI
        if !MPI.Initialized()
            MPI.Init()
        end
        ok = true
    catch
        ok = false
    end
    ok
end
const MPI_TEST_COMM = MPI_TEST_HAS_MPI ? MPI.COMM_WORLD : nothing
const MPI_TEST_RANK = MPI_TEST_HAS_MPI ? MPI.Comm_rank(MPI_TEST_COMM) : 0
const MPI_TEST_NRANKS = MPI_TEST_HAS_MPI ? MPI.Comm_size(MPI_TEST_COMM) : 1

const MPI_TEST_HAS_CUDA = let
    ok = false
    if MPI_TEST_NRANKS == 1
        try
            @eval using CUDA
            ok = CUDA.functional()
            if ok
                CUDA.allowscalar(false)
            end
        catch
            ok = false
        end
    end
    ok
end

function _local_interior_slice(arr::AbstractArray{FT}, grid::UniformGrid{D}) where {D, FT}
    h_arr = Array(arr)
    ir = interior_ranges(grid)
    tail = ntuple(_ -> Colon(), ndims(h_arr) - D)
    return h_arr[ir..., tail...]
end

function _compare_local_vs_serial(sim_rank::Simulation{D, C, FT, HasMHD}, sim_ref::Simulation{D}, part::CartesianPartition{D}) where {D, C, FT, HasMHD}
    g = sim_rank.grid
    ref_g = sim_ref.grid
    ref_h = ref_g.halo
    ref_idx = ntuple(d -> (first(part.global_ranges[d]) + ref_h):(last(part.global_ranges[d]) + ref_h), Val(D))

    max_err = 0.0
    max_err = max(max_err, Float64(maximum(abs, _local_interior_slice(sim_rank.state.fields.rho, g) .- Array(sim_ref.state.fields.rho)[ref_idx...])))
    max_err = max(max_err, Float64(maximum(abs, _local_interior_slice(sim_rank.state.fields.u, g) .- Array(sim_ref.state.fields.u)[ref_idx..., :])))
    max_err = max(max_err, Float64(maximum(abs, _local_interior_slice(sim_rank.state.fields.p, g) .- Array(sim_ref.state.fields.p)[ref_idx...])))
    if sim_ref.comp_params !== nothing
        max_err = max(max_err, Float64(maximum(abs, _local_interior_slice(sim_rank.state.fields.T, g) .- Array(sim_ref.state.fields.T)[ref_idx...])))
        max_err = max(max_err, Float64(maximum(abs, _local_interior_slice(sim_rank.state.fields.E_tot, g) .- Array(sim_ref.state.fields.E_tot)[ref_idx...])))
    end
    if HasMHD
        max_err = max(max_err, Float64(maximum(abs, _local_interior_slice(sim_rank.state.fields.B, g) .- Array(sim_ref.state.fields.B)[ref_idx..., :])))
        if !isempty(sim_ref.state.fields.psi)
            max_err = max(max_err, Float64(maximum(abs, _local_interior_slice(sim_rank.state.fields.psi, g) .- Array(sim_ref.state.fields.psi)[ref_idx...])))
        end
    end
    if sim_ref.ionosphere !== nothing
        max_err = max(max_err, Float64(maximum(abs, sim_rank.ionosphere.solver.phi_solved .- sim_ref.ionosphere.solver.phi_solved)))
    end
    if sim_ref.fine !== nothing && hasproperty(sim_rank.fine, :sim)
        max_err = max(max_err, _compare_local_vs_serial(sim_rank.fine.sim, sim_ref.fine.sim, sim_rank.fine.sim.dist.partition))
    end
    return max_err
end

function _compare_ranks_vs_serial(sims::Vector, sim_ref::Simulation; tol::Float64 = 1.0e-14)
    for sim_r in sims
        part = sim_r.dist.partition
        @test _compare_local_vs_serial(sim_r, sim_ref, part) <= tol
    end
    has_obs = finest_level(sim_ref).obstacles !== nothing
    has_torque = has_obs && ndims(sim_ref.state.fields.rho) >= 2
    comms = SimulatedMPIComm[s.dist.comm for s in sims if s.dist.comm isa SimulatedMPIComm]
    d0 = if length(comms) == length(sims) && length(sims) > 1
        diags = run_simulated_ranks(comms) do c
            sim_loc = sims[c.rank + 1]
            (
                mass = compute_total_mass(sim_loc),
                mom = compute_total_momentum(sim_loc),
                ekin = compute_kinetic_energy(sim_loc),
                emag = compute_magnetic_energy(sim_loc),
                eint = compute_internal_energy(sim_loc),
                etot = compute_total_energy(sim_loc),
                divb = compute_divergence_B(sim_loc),
                force = has_obs ? compute_obstacle_force(sim_loc) : nothing,
                torque = has_torque ? compute_obstacle_torque(sim_loc) : nothing,
            )
        end
        for dr in diags
            @test dr.mass == diags[1].mass
            @test dr.etot == diags[1].etot
        end
        diags[1]
    else
        sr_single = sims[1]
        (
            mass = compute_total_mass(sr_single),
            mom = compute_total_momentum(sr_single),
            ekin = compute_kinetic_energy(sr_single),
            emag = compute_magnetic_energy(sr_single),
            eint = compute_internal_energy(sr_single),
            etot = compute_total_energy(sr_single),
            divb = compute_divergence_B(sr_single),
            force = has_obs ? compute_obstacle_force(sr_single) : nothing,
            torque = has_torque ? compute_obstacle_torque(sr_single) : nothing,
        )
    end
    m_ref = compute_total_mass(sim_ref)
    mom_ref = compute_total_momentum(sim_ref)
    ek_ref = compute_kinetic_energy(sim_ref)
    em_ref = compute_magnetic_energy(sim_ref)
    ei_ref = compute_internal_energy(sim_ref)
    et_ref = compute_total_energy(sim_ref)
    db_ref = compute_divergence_B(sim_ref)
    @test abs(d0.mass - m_ref) <= tol * max(1.0, abs(m_ref))
    @test maximum(abs, d0.mom .- mom_ref) <= tol * max(1.0, maximum(abs, mom_ref))
    @test abs(d0.ekin - ek_ref) <= tol * max(1.0, abs(ek_ref))
    @test abs(d0.emag - em_ref) <= tol * max(1.0, abs(em_ref))
    @test abs(d0.eint - ei_ref) <= tol * max(1.0, abs(ei_ref))
    @test abs(d0.etot - et_ref) <= tol * max(1.0, abs(et_ref))
    @test abs(d0.divb.linf - db_ref.linf) <= tol
    @test abs(d0.divb.l2 - db_ref.l2) <= tol
    if has_obs
        f_ref = compute_obstacle_force(sim_ref)
        @test maximum(abs, d0.force .- f_ref) <= tol * max(1.0, maximum(abs, f_ref))
        if has_torque
            t_ref = compute_obstacle_torque(sim_ref)
            @test maximum(abs, d0.torque .- t_ref) <= tol * max(1.0, maximum(abs, t_ref))
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Shared benchmark builders (identical across serial, SimulatedMPIComm, and MPI.COMM_WORLD)
# ------------------------------------------------------------------------------
function _run_case_1d_alfven(be, comm, procs, nsteps)
    s = Simulation(
        be;
        dim = 1,
        n_comp = 3,
        N = 32,
        bounds = ((0.0, 1.0),),
        collision = HRRCollision(; tau = 0.65),
        mhd = true,
        tau_g = 0.65,
        comm = comm,
        procs = procs,
    )
    init_fields!(
        s;
        rho = 1.0,
        u = x -> (0.0, 0.02 * sin(2 * pi * x[1]), 0.02 * cos(2 * pi * x[1])),
        B = x -> (0.12, -0.02 * sqrt(1.0) * sin(2 * pi * x[1]), -0.02 * sqrt(1.0) * cos(2 * pi * x[1])),
    )
    run_simulation!(s; nsteps = nsteps)
    return s
end

function _run_case_1d_brio_wu(be, comm, procs, nsteps)
    Su = 8.0
    bcs = DomainBoundaries(
        1;
        faces = (ExtrapolationOutflowBoundary(), ExtrapolationOutflowBoundary()),
    )
    s = Simulation(
        be;
        dim = 1,
        n_comp = 3,
        N = 48,
        bounds = ((0.0, 1.0),),
        collision = HRRCollision(; tau = 0.54, sigma = 0.98),
        bcs = bcs,
        mhd = true,
        tau_g = 0.54,
        compressible = true,
        gamma = 2.0,
        shock_sensor = true,
        cubic_defect = true,
        glm = true,
        comm = comm,
        procs = procs,
    )
    init_fields!(
        s;
        rho = x -> x[1] < 0.5 ? 1.0 : 0.125,
        u = (0.0, 0.0, 0.0),
        p = x -> (x[1] < 0.5 ? 1.0 : 0.1) / (Su * Su),
        B = x -> (
            0.75 / Su,
            (x[1] < 0.5 ? 0.8 : -0.8) / Su,
            (x[1] < 0.5 ? 0.6 : -0.6) / Su,
        ),
    )
    run_simulation!(s; nsteps = nsteps)
    return s
end

function _run_case_2d_orszag_comp(be, comm, procs, nsteps)
    s = Simulation(
        be;
        dim = 2,
        n_comp = 2,
        N = (24, 24),
        bounds = ((0.0, 2 * pi), (0.0, 2 * pi)),
        collision = HRRCollision(; tau = 0.55),
        mhd = true,
        tau_g = 0.55,
        compressible = true,
        gamma = 5 / 3,
        cubic_defect = true,
        shock_sensor = true,
        glm = true,
        comm = comm,
        procs = procs,
    )
    init_fields!(
        s;
        rho = 1.0,
        u = x -> (-0.12 * sin(x[2]), 0.12 * sin(x[1])),
        p = 0.25,
        B = x -> (-0.1 * sin(x[2]), 0.1 * sin(2 * x[1])),
    )
    run_simulation!(s; nsteps = nsteps)
    return s
end

function _run_case_2d_orszag_iso(be, comm, procs, nsteps)
    s = Simulation(
        be;
        dim = 2,
        n_comp = 2,
        N = (24, 24),
        bounds = ((0.0, 2 * pi), (0.0, 2 * pi)),
        collision = BGKCollision(; tau = 0.7),
        mhd = true,
        tau_g = 0.7,
        comm = comm,
        procs = procs,
    )
    init_fields!(
        s;
        rho = 1.0,
        u = x -> (-0.05 * sin(x[2]), 0.05 * sin(x[1])),
        B = x -> (-0.04 * sin(x[2]), 0.04 * sin(2 * x[1])),
    )
    run_simulation!(s; nsteps = nsteps)
    return s
end

function _run_case_2d_channel_obstacle(be, comm, procs, nsteps; obs_mode::Symbol = :bouzidi_linear)
    bcs = DomainBoundaries(
        2;
        faces = (
            RegularizedInflowBoundary(x -> (0.04 * 4 * (x[2] / 0.75) * (1.0 - x[2] / 0.75), 0.0, 0.0)),
            RegularizedOutflowBoundary(; rho_out = 1.0),
            BounceBackBoundary((0.0, 0.0, 0.0)),
            BounceBackBoundary((0.0, 0.0, 0.0)),
        ),
    )
    # Centered directly on (0.5, 0.375) so both Px=2 and Py=2 rank seams slice through the cylinder
    obs = CylinderObstacle((0.5, 0.375), 0.16; omega = 0.015, B_wall = (0.0, 0.02, 0.01))
    s = Simulation(
        be;
        dim = 2,
        n_comp = 3,
        N = (32, 24),
        bounds = ((0.0, 1.0), (0.0, 0.75)),
        collision = HRRCollision(; tau = 0.65),
        bcs = bcs,
        obstacles = obs,
        obstacle_mode = obs_mode,
        mhd = true,
        tau_g = 0.65,
        comm = comm,
        procs = procs,
    )
    init_fields!(s; rho = 1.0, u = (0.01, 0.0, 0.0), B = (0.0, 0.02, 0.0))
    run_simulation!(s; nsteps = nsteps)
    return s
end

function _run_case_3d_tgv(be, comm, procs, nsteps)
    s = Simulation(
        be;
        dim = 3,
        n_comp = 3,
        N = (12, 12, 12),
        bounds = ((0.0, 2 * pi), (0.0, 2 * pi), (0.0, 2 * pi)),
        collision = HRRCollision(; tau = 0.65),
        comm = comm,
        procs = procs,
    )
    init_fields!(
        s;
        rho = 1.0,
        u = x -> (
            0.02 * sin(x[1]) * cos(x[2]) * cos(x[3]),
            -0.02 * cos(x[1]) * sin(x[2]) * cos(x[3]),
            0.0,
        ),
    )
    run_simulation!(s; nsteps = nsteps)
    return s
end

function _run_case_3d_orszag_comp(be, comm, procs, nsteps)
    s = Simulation(
        be;
        dim = 3,
        n_comp = 3,
        N = (12, 12, 12),
        bounds = ((0.0, 2 * pi), (0.0, 2 * pi), (0.0, 2 * pi)),
        collision = HRRCollision(; tau = 0.56),
        mhd = true,
        tau_g = 0.56,
        compressible = true,
        gamma = 5 / 3,
        cubic_defect = true,
        shock_sensor = true,
        glm = true,
        comm = comm,
        procs = procs,
    )
    init_fields!(
        s;
        rho = 1.0,
        u = x -> (-0.1 * sin(x[2]), 0.1 * sin(x[1]), 0.04 * sin(x[3])),
        p = 0.25,
        B = x -> (-0.08 * sin(x[2]), 0.08 * sin(2 * x[1]), 0.04 * cos(x[3])),
    )
    run_simulation!(s; nsteps = nsteps)
    return s
end

function _run_case_3d_mag_sphere(be, comm, procs, nsteps)
    dip = DipoleField((0.0, 0.0, -0.18 * 0.28^3), (0.0, 0.0, 0.0); r_min = 0.08)
    obs = SphereObstacle((0.0, 0.0, 0.0), 0.28; thermal_bc = :adiabatic, magnetic_bc = :insulating)
    p_inf = 0.18^2 / (5 / 3)
    bcs = DomainBoundaries(
        3;
        faces = (
            SupersonicInflowBoundary(1.0, (0.27, 0.0, 0.0), p_inf; B_in = (0.0, 0.0, 0.015), dim = 3, n_comp = 3),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )
    s = Simulation(
        be;
        dim = 3,
        n_comp = 3,
        N = (16, 12, 12),
        bounds = ((-1.0, 1.0), (-0.75, 0.75), (-0.75, 0.75)),
        collision = HRRCollision(; tau = 0.56),
        bcs = bcs,
        mhd = true,
        tau_g = 0.58,
        compressible = true,
        gamma = 5 / 3,
        cubic_defect = true,
        shock_sensor = true,
        glm = true,
        field_splitting = dip,
        obstacles = obs,
        comm = comm,
        procs = procs,
    )
    @test s.comp_params.c_hyper == 0.25
    init_fields!(s; rho = 1.0, u = (0.27, 0.0, 0.0), p = p_inf, B = (0.0, 0.0, 0.015))
    run_simulation!(s; nsteps = nsteps)
    return s
end

function _run_case_3d_vec_boris_sphere(be, comm, procs, nsteps)
    r_sph = 0.25
    r_cav = 0.55
    c_sph = (-0.2, 0.0, 0.0)
    dip = DipoleField((0.0, 0.0, -0.3 * r_sph^3), c_sph; r_min = 0.08)
    obs = SphereObstacle(c_sph, r_sph; thermal_bc = :adiabatic, magnetic_bc = :insulating)
    p_inf = 0.002
    bcs = DomainBoundaries(
        3;
        faces = (
            SupersonicInflowBoundary(1.0, (0.18, 0.0, 0.0), p_inf; B_in = (0.0, 0.0, 0.02), dim = 3, n_comp = 3),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )
    s = Simulation(
        be;
        dim = 3,
        n_comp = 3,
        N = (16, 12, 12),
        bounds = ((-1.0, 1.0), (-0.75, 0.75), (-0.75, 0.75)),
        bcs = bcs,
        mhd = true,
        tau_g = 0.54,
        mu_visc = 0.002,
        compressible = true,
        compressible_scheme = :vectorial,
        boris_cA = 0.25,
        tau_v = 0.52,
        gamma = 5 / 3,
        shock_sensor = true,
        glm = true,
        field_splitting = dip,
        obstacles = obs,
        comm = comm,
        procs = procs,
    )
    init_fields!(
        s;
        rho = 1.0,
        u = x -> begin
            r = hypot(x[1] - c_sph[1], x[2] - c_sph[2], x[3] - c_sph[3])
            fac = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
            return (0.18 * fac, 0.0, 0.0)
        end,
        p = p_inf,
        B = (0.0, 0.0, 0.02),
    )
    run_simulation!(s; nsteps = nsteps)
    return s
end

function _run_case_2d_stage1_driven_reservoir(be, comm, procs, nsteps::Int)
    r_cyl = 0.22
    r_cav = 0.5
    c_cyl = (0.0, 0.0)
    p_inf = 0.002
    dip = LineDipole2D((0.0, -0.4 * r_cyl^2), c_cyl; r_min = 0.08)
    obs = CylinderObstacle(
        c_cyl, r_cyl;
        hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = p_inf,
        magnetic_bc = :conducting,
    )
    bcs = DomainBoundaries(
        2;
        faces = (
            SupersonicInflowBoundary(
                (x, t) -> begin
                    ramp = 0.5 * (1.0 + tanh((t - 3.0) / 2.0))
                    rho_t = 1.0 + 0.15 * ramp * (1.0 + 0.05 * sin(2.0 * pi * x[2]))
                    By_t = 0.02 * (1.0 - 2.0 * ramp)
                    return (rho = rho_t, u = (0.2, 0.0), p = p_inf, B = (0.0, By_t))
                end;
                dim = 2, n_comp = 2,
            ),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )
    s = Simulation(
        be;
        dim = 2,
        n_comp = 2,
        N = (24, 18),
        bounds = ((-1.0, 1.0), (-0.75, 0.75)),
        bcs = bcs,
        mhd = true,
        tau_g = 0.54,
        mu_visc = 0.002,
        compressible = true,
        compressible_scheme = :vectorial,
        boris_cA = 0.35,
        tau_v = 0.52,
        gamma = 5 / 3,
        shock_sensor = true,
        glm = true,
        field_splitting = dip,
        obstacles = obs,
        comm = comm,
        procs = procs,
    )
    init_fields!(
        s;
        rho = 1.0,
        u = x -> begin
            r = hypot(x[1] - c_cyl[1], x[2] - c_cyl[2])
            fac = clamp((r - r_cyl) / (r_cav - r_cyl), 0.0, 1.0)^2
            return (0.2 * fac, 0.0)
        end,
        p = p_inf,
        B = (0.0, 0.02),
    )
    run_simulation!(s; nsteps = nsteps)
    return s
end

function _run_case_2d_stage3a_hall_mhd(be, comm, procs, nsteps::Int)
    k = 2.0 * pi / 16.0
    s = Simulation(
        be;
        dim = 2,
        n_comp = 3,
        N = (16, 16),
        bounds = ((0.0, 16.0), (0.0, 16.0)),
        mhd = true,
        tau_g = 0.6,
        mu_visc = 0.002,
        tau_v = 0.6,
        hall_di = 1.5,
        compressible = true,
        compressible_scheme = :vectorial,
        gamma = 5 / 3,
        glm = true,
        shock_sensor = false,
        field_splitting = UniformBackgroundField((0.05, 0.02, -0.01)),
        comm = comm,
        procs = procs,
    )
    init_fields!(
        s;
        rho = x -> 1.0 + 0.04 * sin(k * x[1]) * cos(k * x[2]),
        u = x -> (0.02 * sin(k * x[2]), 0.02 * cos(k * x[1]), 0.015 * sin(k * x[1])),
        p = 0.2,
        B = x -> (0.02 * sin(k * x[2]), 0.02 * cos(k * x[1]), 0.01 * sin(k * x[1] + k * x[2])),
    )
    run_simulation!(s; nsteps = nsteps)
    return s
end

function _run_case_3d_stage3b_ionosphere_mi(be, comm, procs, nsteps::Int)
    r_sph = 0.25
    r_cav = 0.55
    p_inf = 0.004
    dip = DipoleField((0.0, 0.0, -0.35 * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.08)
    obs = SphereObstacle(
        (0.0, 0.0, 0.0), r_sph;
        hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = p_inf,
        magnetic_bc = :conducting,
    )
    iono = IonosphereConfig(;
        r_iono = 0.125, r_ib = r_sph, n_theta_hem = 9, n_phi = 32,
        conductance = UniformConductance(5.0, 1.5), couple_every = 2, u_max = 0.08, tol = 1.0e-10,
    )
    bcs = DomainBoundaries(
        3;
        faces = (
            SupersonicInflowBoundary(
                1.0, (0.16, 0.0, 0.0), p_inf;
                B_in = (0.0, 0.0, -0.025), dim = 3, n_comp = 3,
            ),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )
    s = Simulation(
        be;
        dim = 3, n_comp = 3, N = (16, 12, 12),
        bounds = ((-1.0, 1.0), (-0.75, 0.75), (-0.75, 0.75)),
        bcs = bcs, mhd = true, tau_g = 0.55, mu_visc = 0.002,
        compressible = true, compressible_scheme = :vectorial,
        boris_cA = 0.25, tau_v = 0.53, gamma = 5 / 3,
        glm = true, shock_sensor = true,
        field_splitting = dip, obstacles = obs, ionosphere = iono,
        comm = comm, procs = procs,
    )
    init_fields!(
        s;
        rho = 1.0,
        u = x -> begin
            r = hypot(x[1], x[2], x[3])
            fac = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
            return (0.16 * fac, 0.0, 0.0)
        end,
        p = p_inf,
        B = (0.0, 0.0, -0.025),
    )
    run_simulation!(s; nsteps = nsteps)
    return s
end

function _run_case_2d_stage4b_nested_tgv(be, comm, procs, nsteps::Int)
    L = 2.0 * pi
    s = Simulation(
        be;
        dim = 2, n_comp = 2, N = (24, 24),
        bounds = ((0.0, L), (0.0, L)),
        collision = HRRCollision(; tau = 0.8),
        refinement = NestedRefinementConfig(NestedBox((7:18, 7:18))),
        comm = comm, procs = procs,
    )
    init_fields!(
        s;
        rho = x -> 1.0 - 0.0004 * (cos(2 * x[1]) + cos(2 * x[2])) * 0.75,
        u = x -> (-0.02 * cos(x[1]) * sin(x[2]), 0.02 * sin(x[1]) * cos(x[2])),
    )
    run_simulation!(s; nsteps = nsteps)
    return s
end

function _run_case_3d_stage4b_nested_mi(be, comm, procs, nsteps::Int)
    r_sph = 0.25
    r_cav = 0.55
    p_inf = 0.004
    dip = DipoleField((0.0, 0.0, -0.35 * r_sph^3), (0.0, 0.0, 0.0); r_min = 0.08)
    obs = SphereObstacle(
        (0.0, 0.0, 0.0), r_sph;
        hydro_bc = :magnetosphere_inner, rho_wall = 1.0, p_wall = 0.008, magnetic_bc = :conducting,
    )
    iono = IonosphereConfig(
        ; r_iono = 0.125, r_fac = 0.42, r_ib = r_sph, n_theta_hem = 9, n_phi = 32,
        conductance = UniformConductance(5.0, 2.0),
        couple_every = 2, u_max = 0.08, low_lat_bc = :dirichlet, tol = 1.0e-11,
    )
    bcs = DomainBoundaries(
        3;
        faces = (
            SupersonicInflowBoundary(1.0, (0.15, 0.0, 0.0), p_inf; dim = 3, B_in = (0.0, 0.0, -0.02)),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
            ExtrapolationOutflowBoundary(),
        ),
    )
    s = Simulation(
        be;
        dim = 3, n_comp = 3, N = (16, 12, 12),
        bounds = ((-2.0, 2.0), (-1.5, 1.5), (-1.5, 1.5)),
        bcs = bcs, mhd = true, tau_g = 0.55, mu_visc = 0.002,
        compressible = true, compressible_scheme = :vectorial,
        boris_cA = 0.25, tau_v = 0.53, gamma = 5.0 / 3.0,
        glm = true, shock_sensor = true,
        field_splitting = dip, obstacles = obs, ionosphere = iono,
        refinement = NestedRefinementConfig(NestedBox((5:12, 4:9, 4:9))),
        comm = comm, procs = procs,
    )
    init_fields!(
        s;
        rho = 1.0,
        u = x -> begin
            r = hypot(x[1], x[2], x[3])
            fac = clamp((r - r_sph) / (r_cav - r_sph), 0.0, 1.0)^2
            return (0.15 * fac, 0.0, 0.0)
        end,
        p = p_inf,
        B = (0.0, 0.0, -0.02),
    )
    run_simulation!(s; nsteps = nsteps)
    return s
end

if !MPI_TEST_HAS_MPI || MPI_TEST_NRANKS == 1
    @testset "Distributed Domain & Plimpton Sweep" begin
        @testset "Process Topology & CartesianPartition" begin
            @test compute_process_dims(4, 1, (32,)) == (4,)
            @test compute_process_dims(2, 2, (24, 24)) == (2, 1)
            @test compute_process_dims(4, 2, (24, 24)) == (2, 2)
            @test compute_process_dims(6, 2, (24, 24)) == (3, 2)
            @test compute_process_dims(4, 3, (12, 12, 12)) == (2, 2, 1)
            @test compute_process_dims(8, 3, (16, 16, 16)) == (2, 2, 2)

            parts2d = [
                CartesianPartition(r, (2, 2), (25, 19); halo = 2, bounds = ((-1.0, 1.5), (0.0, 1.9))) for r in 0:3
            ]
            for p in parts2d
                @test p.local_grid.dx == 0.1
            end
            @test parts2d[1].global_ranges == (1:13, 1:10)
            @test parts2d[2].global_ranges == (14:25, 1:10)
            @test parts2d[3].global_ranges == (1:13, 11:19)
            @test parts2d[4].global_ranges == (14:25, 11:19)
            @test parts2d[1].neighbors == (1, 1, 2, 2, -1, -1)

            part_np = CartesianPartition(
                0, (2, 2), (16, 16); periodic = (false, true)
            )
            @test part_np.neighbors == (-1, 1, 2, 2, -1, -1)
        end

        @testset "Standalone Plimpton 2D & 3D Corner/Edge Halo Exactness" begin
            for (h_w, procs2d) in ((1, (2, 2)), (2, (2, 2)))
                N2 = (12, 10)
                global_arr = reshape([Float64(ix + 100 * iy + 10000 * q) for ix in 1:N2[1], iy in 1:N2[2], q in 1:9], N2..., 9)
                comms = make_simulated_comms(4)
                parts = [CartesianPartition(c.rank, procs2d, N2; halo = h_w, periodic = (true, true)) for c in comms]
                arrs = run_simulated_ranks(comms) do c
                    p = parts[c.rank + 1]
                    g = p.local_grid
                    arr = zeros(Float64, g.N_tot..., 9)
                    for q in 1:9, iy in 1:g.N[2], ix in 1:g.N[1]
                        gx = p.index_offset[1] + ix
                        gy = p.index_offset[2] + iy
                        arr[h_w + ix, h_w + iy, q] = global_arr[gx, gy, q]
                    end
                    ex = create_ghost_exchange(g, CPU(); max_comp = 9)
                    exchange_halos!(arr, ex, p, c, CPU())
                    arr
                end
                for r in 1:4
                    p = parts[r]
                    g = p.local_grid
                    arr = arrs[r]
                    max_e = 0.0
                    for q in 1:9, iy in 1:g.N_tot[2], ix in 1:g.N_tot[1]
                        gx = mod1(p.index_offset[1] + ix - h_w, N2[1])
                        gy = mod1(p.index_offset[2] + iy - h_w, N2[2])
                        max_e = max(max_e, abs(arr[ix, iy, q] - global_arr[gx, gy, q]))
                    end
                    @test max_e == 0.0
                end
            end

            # 3D Plimpton sweep verifying all 12 edge tubes & 8 corner cubes (halo = 2)
            N3 = (8, 8, 8)
            h_w = 2
            global_3d = reshape([Float64(ix + 20 * iy + 400 * iz + 10000 * k) for ix in 1:8, iy in 1:8, iz in 1:8, k in 1:7], 8, 8, 8, 7)
            for procs3d in ((2, 2, 1), (2, 1, 2), (2, 2, 2))
                nr = prod(procs3d)
                comms = make_simulated_comms(nr)
                parts = [CartesianPartition(c.rank, procs3d, N3; halo = h_w, periodic = (true, true, true)) for c in comms]
                arrs = run_simulated_ranks(comms) do c
                    p = parts[c.rank + 1]
                    g = p.local_grid
                    arr = zeros(Float64, g.N_tot..., 7)
                    for k in 1:7, iz in 1:g.N[3], iy in 1:g.N[2], ix in 1:g.N[1]
                        arr[h_w + ix, h_w + iy, h_w + iz, k] = global_3d[p.index_offset[1] + ix, p.index_offset[2] + iy, p.index_offset[3] + iz, k]
                    end
                    ex = create_ghost_exchange(g, CPU(); max_comp = 7)
                    exchange_halos!(arr, ex, p, c, CPU())
                    arr
                end
                for r in 1:nr
                    p = parts[r]
                    g = p.local_grid
                    arr = arrs[r]
                    max_e = 0.0
                    for k in 1:7, iz in 1:g.N_tot[3], iy in 1:g.N_tot[2], ix in 1:g.N_tot[1]
                        gx = mod1(p.index_offset[1] + ix - h_w, N3[1])
                        gy = mod1(p.index_offset[2] + iy - h_w, N3[2])
                        gz = mod1(p.index_offset[3] + iz - h_w, N3[3])
                        max_e = max(max_e, abs(arr[ix, iy, iz, k] - global_3d[gx, gy, gz, k]))
                    end
                    @test max_e == 0.0
                end
            end
        end

        @testset "SimulatedMPIComm 1-, 2- & 4-Rank Exact Parity (L∞ <= 1e-14)" begin
            be = CPU()

            # 1D3C Alfvén wave
            ref_1d_alf = _run_case_1d_alfven(be, nothing, nothing, 20)
            for nr in (1, 4)
                comms = make_simulated_comms(nr)
                sims = run_simulated_ranks(c -> _run_case_1d_alfven(be, c, nothing, 20), comms)
                _compare_ranks_vs_serial(sims, ref_1d_alf)
            end

            # 1D3C Compressible Brio-Wu shock tube
            ref_bw = _run_case_1d_brio_wu(be, nothing, nothing, 15)
            for nr in (4,)
                comms = make_simulated_comms(nr)
                sims = run_simulated_ranks(c -> _run_case_1d_brio_wu(be, c, nothing, 15), comms)
                _compare_ranks_vs_serial(sims, ref_bw)
            end

            # 2D2C Isothermal & Compressible Orszag-Tang + GLM
            ref_ot_iso = _run_case_2d_orszag_iso(be, nothing, nothing, 15)
            ref_ot_comp = _run_case_2d_orszag_comp(be, nothing, nothing, 15)
            for procs in ((1, 1), (2, 2))
                nr = prod(procs)
                sims_iso = run_simulated_ranks(c -> _run_case_2d_orszag_iso(be, c, procs, 15), make_simulated_comms(nr))
                _compare_ranks_vs_serial(sims_iso, ref_ot_iso)
                sims_comp = run_simulated_ranks(c -> _run_case_2d_orszag_comp(be, c, procs, 15), make_simulated_comms(nr))
                _compare_ranks_vs_serial(sims_comp, ref_ot_comp)
            end

            # 2D3C Rotating Magnetized Cylinder Straddling Rank Intersection (Linear & Quadratic Bouzidi)
            for mode in (:bouzidi_linear, :bouzidi_quadratic)
                ref_cyl = _run_case_2d_channel_obstacle(be, nothing, nothing, 12; obs_mode = mode)
                for procs in ((2, 2),)
                    nr = prod(procs)
                    sims_cyl = run_simulated_ranks(
                        c -> _run_case_2d_channel_obstacle(be, c, procs, 12; obs_mode = mode),
                        make_simulated_comms(nr),
                    )
                    _compare_ranks_vs_serial(sims_cyl, ref_cyl)
                end
            end

            # 3D3C Taylor-Green Vortex (HRR) & Compressible Orszag-Tang + GLM
            ref_3d_tgv = _run_case_3d_tgv(be, nothing, nothing, 10)
            ref_3d_ot = _run_case_3d_orszag_comp(be, nothing, nothing, 10)
            for procs in ((1, 1, 1), (2, 2, 1))
                nr = prod(procs)
                sims_tgv = run_simulated_ranks(c -> _run_case_3d_tgv(be, c, procs, 10), make_simulated_comms(nr))
                _compare_ranks_vs_serial(sims_tgv, ref_3d_tgv)
                sims_ot = run_simulated_ranks(c -> _run_case_3d_orszag_comp(be, c, procs, 10), make_simulated_comms(nr))
                _compare_ranks_vs_serial(sims_ot, ref_3d_ot)
            end

            # 3D3C Super-Alfvénic Magnetized Sphere (SplitB0 + c_hyper=0.25) Straddling Rank Seams
            ref_sph = _run_case_3d_mag_sphere(be, nothing, nothing, 10)
            ref_vsph = _run_case_3d_vec_boris_sphere(be, nothing, nothing, 8)
            for procs in ((2, 2, 1),)
                nr = prod(procs)
                sims_sph = run_simulated_ranks(c -> _run_case_3d_mag_sphere(be, c, procs, 10), make_simulated_comms(nr))
                _compare_ranks_vs_serial(sims_sph, ref_sph)
                sims_vsph = run_simulated_ranks(c -> _run_case_3d_vec_boris_sphere(be, c, procs, 8), make_simulated_comms(nr))
                _compare_ranks_vs_serial(sims_vsph, ref_vsph)
            end

            # 2D2C Stage 1: Time-Varying Inflow + :magnetosphere_inner Reservoir BC Straddling Rank Seams
            ref_s1 = _run_case_2d_stage1_driven_reservoir(be, nothing, nothing, 8)
            for procs in ((2, 2),)
                nr = prod(procs)
                sims_s1 = run_simulated_ranks(c -> _run_case_2d_stage1_driven_reservoir(be, c, procs, 8), make_simulated_comms(nr))
                _compare_ranks_vs_serial(sims_s1, ref_s1)
            end

            # 2D3C Stage 3a: Hall MHD (:vectorial + SplitB0 + GLM)
            ref_h = _run_case_2d_stage3a_hall_mhd(be, nothing, nothing, 8)
            for procs in ((2, 2),)
                nr = prod(procs)
                sims_h = run_simulated_ranks(c -> _run_case_2d_stage3a_hall_mhd(be, c, procs, 8), make_simulated_comms(nr))
                _compare_ranks_vs_serial(sims_h, ref_h)
            end

            # 3D3C Stage 3b: Ionosphere M-I Coupling Straddling Rank Seams
            ref_mi = _run_case_3d_stage3b_ionosphere_mi(be, nothing, nothing, 6)
            for procs in ((2, 2, 1),)
                nr = prod(procs)
                sims_mi = run_simulated_ranks(c -> _run_case_3d_stage3b_ionosphere_mi(be, c, procs, 6), make_simulated_comms(nr))
                _compare_ranks_vs_serial(sims_mi, ref_mi; tol = 1.0e-12)
            end

            # Stage 4b: Co-Located Multi-Rank MPI Across 2:1 Nested Levels
            ref_ntgv = _run_case_2d_stage4b_nested_tgv(be, nothing, nothing, 6)
            for procs in ((2, 2),)
                nr = prod(procs)
                sims_ntgv = run_simulated_ranks(c -> _run_case_2d_stage4b_nested_tgv(be, c, procs, 6), make_simulated_comms(nr))
                _compare_ranks_vs_serial(sims_ntgv, ref_ntgv; tol = 1.0e-13)
            end

            ref_nmi = _run_case_3d_stage4b_nested_mi(be, nothing, nothing, 4)
            for procs in ((2, 2, 1),)
                nr = prod(procs)
                sims_nmi = run_simulated_ranks(c -> _run_case_3d_stage4b_nested_mi(be, c, procs, 4), make_simulated_comms(nr))
                _compare_ranks_vs_serial(sims_nmi, ref_nmi; tol = 1.0e-12)
            end
        end

        if MPI_TEST_HAS_MPI
            @testset "LingXiaoLBMMPIExt 1-Rank Real MPI.COMM_WORLD Checks" begin
                @test Base.get_extension(LingXiaoLBM, :LingXiaoLBMMPIExt) !== nothing
                @test comm_rank(MPI_TEST_COMM) == 0
                @test comm_size(MPI_TEST_COMM) == 1
                mpi_barrier(MPI_TEST_COMM)
                @test global_reduce(3.5, +, MPI_TEST_COMM) == 3.5
                @test global_reduce(SVector(1.0, -2.0), +, MPI_TEST_COMM) == SVector(1.0, -2.0)

                ref = _run_case_2d_orszag_comp(CPU(), nothing, nothing, 8)
                s_mpi = _run_case_2d_orszag_comp(CPU(), MPI_TEST_COMM, (1, 1), 8)
                _compare_ranks_vs_serial([s_mpi], ref)
            end
        end

        if MPI_TEST_HAS_CUDA
            @testset "GPU (CUDABackend) + SimulatedMPIComm 2-Rank Host-Staging Parity" begin
                gpu = CUDABackend()
                ref_ot = _run_case_2d_orszag_comp(CPU(), nothing, nothing, 10)
                sims_gpu = run_simulated_ranks(
                    c -> _run_case_2d_orszag_comp(gpu, c, (2, 1), 10),
                    make_simulated_comms(2),
                )
                sync_backend(gpu)
                _compare_ranks_vs_serial(sims_gpu, ref_ot; tol = 1.0e-12)
            end
        end
    end
else
    # Real multi-process MPI test execution (mpirun / mpiexec -n 2, -n 4, ...)
    @testset "Real Multi-Process MPI ($(MPI_TEST_NRANKS) Ranks, Rank $(MPI_TEST_RANK))" begin
        @test Base.get_extension(LingXiaoLBM, :LingXiaoLBMMPIExt) !== nothing
        be = CPU()
        comm = MPI_TEST_COMM
        nr = MPI_TEST_NRANKS

        cases = (
            ("1D3C Alfven", 1, nothing, n -> _run_case_1d_alfven(be, n === nothing ? nothing : comm, nothing, 20)),
            ("1D3C Brio-Wu", 1, nothing, n -> _run_case_1d_brio_wu(be, n === nothing ? nothing : comm, nothing, 15)),
            ("2D2C Compressible Orszag-Tang", 2, compute_process_dims(nr, 2, (24, 24)), p -> _run_case_2d_orszag_comp(be, p === nothing ? nothing : comm, p, 15)),
            ("2D3C Rotating Cylinder Bouzidi", 2, compute_process_dims(nr, 2, (32, 24)), p -> _run_case_2d_channel_obstacle(be, p === nothing ? nothing : comm, p, 12)),
            ("3D3C Taylor-Green", 3, compute_process_dims(nr, 3, (12, 12, 12)), p -> _run_case_3d_tgv(be, p === nothing ? nothing : comm, p, 10)),
            ("3D3C Magnetized Sphere SplitB0", 3, compute_process_dims(nr, 3, (16, 12, 12)), p -> _run_case_3d_mag_sphere(be, p === nothing ? nothing : comm, p, 10)),
            ("3D3C Vectorial Boris Sphere SplitB0", 3, compute_process_dims(nr, 3, (16, 12, 12)), p -> _run_case_3d_vec_boris_sphere(be, p === nothing ? nothing : comm, p, 8)),
            ("2D2C Stage 1 Driven Inflow + Reservoir Shell", 2, compute_process_dims(nr, 2, (24, 18)), p -> _run_case_2d_stage1_driven_reservoir(be, p === nothing ? nothing : comm, p, 8)),
            ("2D3C Stage 3a Hall MHD", 2, compute_process_dims(nr, 2, (16, 16)), p -> _run_case_2d_stage3a_hall_mhd(be, p === nothing ? nothing : comm, p, 8)),
            ("3D3C Stage 3b Ionosphere M-I Coupling", 3, compute_process_dims(nr, 3, (16, 12, 12)), p -> _run_case_3d_stage3b_ionosphere_mi(be, p === nothing ? nothing : comm, p, 6)),
            ("2D2C Stage 4b Nested TGV", 2, compute_process_dims(nr, 2, (24, 24)), p -> _run_case_2d_stage4b_nested_tgv(be, p === nothing ? nothing : comm, p, 6)),
            ("3D3C Stage 4b Nested Ionosphere M-I Coupling", 3, nr == 4 ? (2, 2, 1) : compute_process_dims(nr, 3, (16, 12, 12)), p -> _run_case_3d_stage4b_nested_mi(be, p === nothing ? nothing : comm, p, 4)),
        )

        for (label, _dim, procs_dist, runner) in cases
            @testset "$label" begin
                s_ref = runner(nothing)
                s_mpi = runner(procs_dist === nothing ? :dist : procs_dist)
                loc_err = _compare_local_vs_serial(s_mpi, s_ref, s_mpi.dist.partition)
                glob_err = global_reduce(loc_err, max, comm)
                tol_case = finest_level(s_ref).ionosphere !== nothing ? 1.0e-12 : (s_ref.fine !== nothing ? 1.0e-13 : 1.0e-14)
                @test glob_err <= tol_case
                m_ref = compute_total_mass(s_ref)
                e_ref = compute_total_energy(s_ref)
                @test abs(compute_total_mass(s_mpi) - m_ref) <= 1.0e-14 * max(1.0, abs(m_ref))
                @test abs(compute_total_energy(s_mpi) - e_ref) <= 1.0e-14 * max(1.0, abs(e_ref))
                @test abs(compute_divergence_B(s_mpi).linf - compute_divergence_B(s_ref).linf) <= 1.0e-14
                if finest_level(s_ref).obstacles !== nothing
                    f_ref = compute_obstacle_force(s_ref)
                    t_ref = compute_obstacle_torque(s_ref)
                    @test maximum(abs, compute_obstacle_force(s_mpi) .- f_ref) <= 1.0e-14 * max(1.0, maximum(abs, f_ref))
                    @test maximum(abs, compute_obstacle_torque(s_mpi) .- t_ref) <= 1.0e-14 * max(1.0, maximum(abs, t_ref))
                end
            end
        end

        @testset "Real Multi-Process Parallel VTK (.pvtr) & Sharded JLD2 Restart" begin
            io_dir = joinpath(tempdir(), "lbm_real_mpi_io_$(nr)")
            if MPI_TEST_RANK == 0
                rm(io_dir; force = true, recursive = true)
                mkpath(io_dir)
            end
            mpi_barrier(comm)

            procs_2d = compute_process_dims(nr, 2, (24, 24))
            s_ref = _run_case_2d_stage4b_nested_tgv(be, nothing, nothing, 4)
            s_mpi = _run_case_2d_stage4b_nested_tgv(be, comm, procs_2d, 4)

            pvtr_base = joinpath(io_dir, "nested_tgv")
            write_vtk_fields(s_mpi, pvtr_base)
            if MPI_TEST_RANK == 0
                ser_files = write_vtk_fields(s_ref, joinpath(io_dir, "nested_tgv_ser"))
                d0_ser = load_vtk_fields(ser_files[1])
                d1_ser = load_vtk_fields(ser_files[2])
                d0_mpi = load_vtk_fields(pvtr_base * ".pvtr")
                d1_mpi = load_vtk_fields(pvtr_base * "_L1.pvtr")
                @test maximum(abs, d0_mpi.rho .- d0_ser.rho) <= 1.0e-13
                @test maximum(abs, d0_mpi.u .- d0_ser.u) <= 1.0e-13
                @test maximum(abs, d1_mpi.rho .- d1_ser.rho) <= 1.0e-13
                @test maximum(abs, d1_mpi.u .- d1_ser.u) <= 1.0e-13
            end

            ckpt_path = joinpath(io_dir, "nested_tgv_ckpt.jld2")
            save_checkpoint(s_mpi, ckpt_path)
            s_rl = load_checkpoint(ckpt_path, be; comm = comm)
            run_simulation!(s_mpi; nsteps = 2)
            run_simulation!(s_rl; nsteps = 2)
            @test maximum(abs, s_mpi.state.fields.rho .- s_rl.state.fields.rho) == 0.0
            @test maximum(abs, s_mpi.fine.sim.state.fields.u .- s_rl.fine.sim.state.fields.u) == 0.0

            mpi_barrier(comm)
            if MPI_TEST_RANK == 0
                rm(io_dir; force = true, recursive = true)
            end
        end

        @testset "CUDA-Aware MPI Flag, mpi_has_cuda & Direct Buffer Path" begin
            @test mpi_has_cuda(nothing) === false
            @test mpi_has_cuda(comm) === MPI.has_cuda()
            @test_throws ArgumentError Simulation(
                be; dim = 2, N = (16, 16), comm = comm, gpu_aware_mpi = :invalid,
            )
            s_auto = Simulation(
                be; dim = 2, N = (16, 16), comm = comm, gpu_aware_mpi = :auto,
            )
            @test s_auto.dist.exchange.gpu_aware == false
            # Directly exercise the gpu_aware=true buffer branch in LingXiaoLBMMPIExt on CPU
            part = s_auto.dist.partition
            ex_direct = create_ghost_exchange(part.local_grid, be; max_comp = 1, gpu_aware = true)
            @test ex_direct.gpu_aware == true
            arr = fill(Float64(comm_rank(comm) + 1), part.local_grid.N_tot...)
            exchange_halos!(arr, ex_direct, part, comm, be)
            h = part.local_grid.halo
            @test all(isfinite, arr)
            if part.neighbors[1] >= 0
                @test arr[h, h + 1] == Float64(part.neighbors[1] + 1)
            end
            if part.neighbors[2] >= 0
                @test arr[h + part.local_grid.N[1] + 1, h + 1] == Float64(part.neighbors[2] + 1)
            end
        end

        @testset "Real Multi-Process Repartitioned All-Ranks Nested MPI ($(nr) Ranks)" begin
            s_ref = Simulation(
                be;
                dim = 2, n_comp = 2, N = (24, 16), bounds = ((0.0, 1.5), (0.0, 1.0)),
                mhd = true, tau_g = 0.7, compressible = true, compressible_scheme = :vectorial,
                tau_v = 0.62, gamma = 5 / 3, shock_sensor = false,
                refinement = NestedRefinementConfig(NestedBox((7:18, 5:12)); reflux = true, repartition = false),
            )
            s_rep = Simulation(
                be;
                dim = 2, n_comp = 2, N = (24, 16), bounds = ((0.0, 1.5), (0.0, 1.0)),
                mhd = true, tau_g = 0.7, compressible = true, compressible_scheme = :vectorial,
                tau_v = 0.62, gamma = 5 / 3, shock_sensor = false,
                refinement = NestedRefinementConfig(NestedBox((7:18, 5:12)); reflux = true, repartition = true),
                comm = comm, procs = (nr, 1),
            )
            @test is_level_active(s_rep, 1)
            for s in (s_ref, s_rep)
                init_fields!(
                    s;
                    rho = x -> 1.0 + 0.15 * exp(-((x[1] - 0.5)^2 + (x[2] - 0.375)^2) / 0.02),
                    u = (0.05, -0.02),
                    p = 0.2,
                    B = x -> (0.01, 0.02 * sin(2 * pi * x[1])),
                )
                run_simulation!(s; nsteps = 4)
            end
            loc_err = _compare_local_vs_serial(s_rep, s_ref, s_rep.dist.partition)
            @test global_reduce(loc_err, max, comm) <= 1.0e-13
        end

        if nr >= 4
            @testset "Real Multi-Process Partial-Overlap Sub-Communicator Nested MPI ($(nr) Ranks)" begin
                s_ref = Simulation(
                    be;
                    dim = 2, n_comp = 2, N = (32, 24), bounds = ((0.0, 1.0), (0.0, 0.75)),
                    compressible = true, compressible_scheme = :vectorial,
                    tau_v = 0.56, gamma = 5 / 3, shock_sensor = false,
                    refinement = NestedRefinementConfig(NestedBox((10:23, 6:19)); reflux = true),
                )
                s_mpi = Simulation(
                    be;
                    dim = 2, n_comp = 2, N = (32, 24), bounds = ((0.0, 1.0), (0.0, 0.75)),
                    compressible = true, compressible_scheme = :vectorial,
                    tau_v = 0.56, gamma = 5 / 3, shock_sensor = false,
                    refinement = NestedRefinementConfig(NestedBox((10:23, 6:19)); reflux = true),
                    comm = comm, procs = (nr, 1),
                )
                for s in (s_ref, s_mpi)
                    init_fields!(
                        s;
                        rho = x -> 1.0 + 0.25 * exp(-((x[1] - 0.35)^2 + (x[2] - 0.375)^2) / 0.015),
                        u = (0.06, -0.03),
                        p = x -> 0.08 + 0.04 * exp(-((x[1] - 0.35)^2 + (x[2] - 0.375)^2) / 0.015),
                    )
                    run_simulation!(s; nsteps = 4)
                end
                @test num_levels(s_mpi) == 2
                loc_err = _compare_local_vs_serial(s_mpi, s_ref, s_mpi.dist.partition)
                @test global_reduce(loc_err, max, comm) <= 1.0e-13
            end
        end

        @testset "Real Multi-Process compute_reconnection_rate Parity ($(nr) Ranks)" begin
            s_ref = Simulation(
                be;
                dim = 2, n_comp = 2, N = (16, 16), bounds = ((-1.0, 1.0), (-1.0, 1.0)),
                collision = HRRCollision(; tau = 0.7), mhd = true, tau_g = 0.7,
            )
            s_mpi = Simulation(
                be;
                dim = 2, n_comp = 2, N = (16, 16), bounds = ((-1.0, 1.0), (-1.0, 1.0)),
                collision = HRRCollision(; tau = 0.7), mhd = true, tau_g = 0.7,
                comm = comm, procs = (nr, 1),
            )
            for s in (s_ref, s_mpi)
                init_fields!(
                    s;
                    rho = 1.0,
                    u = (0.0, 0.0),
                    B = x -> (tanh(x[2] / 0.25), 0.05 * cos(pi * x[1])),
                )
            end
            rec_ref = compute_reconnection_rate(s_ref; x_point = (0.0, 0.0))
            rec_mpi = compute_reconnection_rate(s_mpi; x_point = (0.0, 0.0))
            @test abs(rec_mpi.reconnected_flux - rec_ref.reconnected_flux) < 1.0e-13
            @test abs(rec_mpi.Jz_xpoint - rec_ref.Jz_xpoint) < 1.0e-13
            @test abs(rec_mpi.max_Jz - rec_ref.max_Jz) < 1.0e-13
            @test abs(rec_mpi.E_rec - rec_ref.E_rec) < 1.0e-13
        end
        mpi_barrier(comm)
    end
end
