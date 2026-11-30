using Adapt
using KernelAbstractions
using LingXiaoBase
using LingXiaoLBM
using StaticArrays
using Test

function _compare_sim_parity(sim_c, sim_g, tol)
    ir = interior_ranges(sim_c.grid)
    rho_c = Array(sim_c.state.fields.rho)[ir...]
    rho_g = Array(sim_g.state.fields.rho)[ir...]
    @test eltype(rho_g) === typeof(sim_g.t)
    @test maximum(abs, rho_c .- rho_g) <= tol

    u_c = Array(sim_c.state.fields.u)[ir..., :]
    u_g = Array(sim_g.state.fields.u)[ir..., :]
    @test maximum(abs, u_c .- u_g) <= tol

    if !isempty(sim_c.state.fields.B)
        B_c = Array(sim_c.state.fields.B)[ir..., :]
        B_g = Array(sim_g.state.fields.B)[ir..., :]
        @test maximum(abs, B_c .- B_g) <= tol
    end
    if !isempty(sim_c.state.fields.E_tot)
        E_c = Array(sim_c.state.fields.E_tot)[ir...]
        E_g = Array(sim_g.state.fields.E_tot)[ir...]
        @test maximum(abs, E_c .- E_g) <= tol
    end
    if !isempty(sim_c.state.fields.psi)
        psi_c = Array(sim_c.state.fields.psi)[ir...]
        psi_g = Array(sim_g.state.fields.psi)[ir...]
        @test maximum(abs, psi_c .- psi_g) <= tol
    end
    return nothing
end

function _cuda_available()
    Base.find_package("CUDA") === nothing && return false
    try
        Base.eval(@__MODULE__, :(import CUDA))
        cuda_mod = getfield(@__MODULE__, :CUDA)
        return Base.invokelatest(() -> cuda_mod.functional())
    catch err
        @warn "CUDA.jl is present but could not be loaded; skipping device tests" exception = err
        return false
    end
end

function _run_cuda_device_tests(cuda_mod)
    gpu = cuda_mod.CUDABackend()
    cpu = CPU()

    ext = Base.get_extension(LingXiaoBase, :LingXiaoBaseCUDAExt)
    @test ext !== nothing
    @test occursin("CUDA", device_kind(gpu))

    ws = device_workspace(gpu, Float64, 4, 4)
    @test ws isa cuda_mod.CuArray
    @test size(ws) == (4, 4)

    hb = pinned_buffer(gpu, Float32, 8)
    @test hb isa Vector{Float32}
    @test length(hb) == 8

    src_dev = cuda_mod.zeros(Float64, 4)
    dst_host = ones(Float64, 4)
    stage_to_host!(dst_host, src_dev)
    @test all(iszero, dst_host)
    @test sync_backend(gpu) === nothing

    cuda_mod.allowscalar(false)

    for (FT, tol) in ((Float64, 1.0e-12), (Float32, 1.0e-5))
        # 1. 1D3C Alfven Wave + UniformBackgroundField
        let
            build1(be) = begin
                bg = UniformBackgroundField((FT(0.1), FT(0), FT(0)); FT = FT)
                s = Simulation(
                    be;
                    dim = 1,
                    n_comp = 3,
                    N = 32,
                    bounds = ((FT(0), FT(1)),),
                    collision = TRTCollision(; tau = FT(0.6), FT = FT),
                    mhd = true,
                    tau_g = FT(0.6),
                    field_splitting = bg,
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(
                    s;
                    rho = FT(1),
                    u = x -> (
                        FT(0), FT(1.0e-3) * sin(FT(2 * pi) * x[1]), FT(1.0e-3) * cos(FT(2 * pi) * x[1]),
                    ),
                    B = x -> (
                        FT(0), -FT(1.0e-3) * sin(FT(2 * pi) * x[1]), -FT(1.0e-3) * cos(FT(2 * pi) * x[1]),
                    ),
                )
                s
            end
            sc = build1(cpu)
            sg = build1(gpu)
            run_simulation!(sc; nsteps = 15)
            run_simulation!(sg; nsteps = 15)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
            @test Adapt.adapt(Array, sg.state).f.a isa Array
            @test Adapt.adapt(Array, sg.work).grad_u isa Array
        end

        # 2. 1D3C Brio-Wu Compressible MHD + ShockSensor + GLM
        let
            Su = FT(8.0)
            build2(be) = begin
                bcs = DomainBoundaries(
                    1;
                    faces = (
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                    ),
                )
                s = Simulation(
                    be;
                    dim = 1,
                    n_comp = 3,
                    N = 64,
                    bounds = ((FT(0), FT(1)),),
                    collision = HRRCollision(; tau = FT(0.52), sigma = FT(0.98), FT = FT),
                    bcs = bcs,
                    mhd = true,
                    tau_g = FT(0.52),
                    compressible = true,
                    gamma = FT(2.0),
                    shock_sensor = true,
                    cubic_defect = true,
                    glm = true,
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(
                    s;
                    rho = x -> x[1] < FT(0.5) ? FT(1.0) : FT(0.125),
                    u = (FT(0), FT(0), FT(0)),
                    p = x -> (x[1] < FT(0.5) ? FT(1.0) : FT(0.1)) / (Su * Su),
                    B = x -> (
                        FT(0.75) / Su,
                        (x[1] < FT(0.5) ? FT(0.8) : -FT(0.8)) / Su,
                        (x[1] < FT(0.5) ? FT(0.6) : -FT(0.6)) / Su,
                    ),
                )
                s
            end
            sc = build2(cpu)
            sg = build2(gpu)
            run_simulation!(sc; nsteps = 15)
            run_simulation!(sg; nsteps = 15)
            sync_backend(gpu)
            @test sc.work.floor_hits[1] == 0
            @test Array(sg.work.floor_hits)[1] == 0
            _compare_sim_parity(sc, sg, tol)
            @test Adapt.adapt(Array, sg.state).f.a isa Array
            @test Adapt.adapt(Array, sg.work).grad_u isa Array
        end

        # 3a. 1D2C Non-Periodic ThermalWallBoundary (isothermal & adiabatic) Compressible MHD
        let
            build3a(be) = begin
                bcs = DomainBoundaries(
                    1;
                    faces = (
                        ThermalWallBoundary(:isothermal, FT(1.0); dim = 1, n_comp = 2, FT = FT),
                        ThermalWallBoundary(
                            :adiabatic; dim = 1, n_comp = 2, u_wall = (FT(0), FT(0.02)), FT = FT
                        ),
                    ),
                )
                s = Simulation(
                    be;
                    dim = 1,
                    n_comp = 2,
                    N = 24,
                    bounds = ((FT(0), FT(1)),),
                    collision = HRRCollision(; tau = FT(0.65), FT = FT),
                    bcs = bcs,
                    mhd = true,
                    tau_g = FT(0.65),
                    compressible = true,
                    gamma = FT(5 / 3),
                    shock_sensor = true,
                    cubic_defect = true,
                    glm = true,
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(s; rho = FT(1), u = (FT(0), FT(0.01)), T = FT(1), B = (FT(0.05), FT(0.02)))
                s
            end
            sc = build3a(cpu)
            sg = build3a(gpu)
            run_simulation!(sc; nsteps = 10)
            run_simulation!(sg; nsteps = 10)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
            @test Adapt.adapt(Array, sg.state).f.a isa Array
            @test Adapt.adapt(Array, sg.work).grad_u isa Array
        end

        # 3b. 1D2C RegularizedInflowBoundary + Sponge ExtrapolationOutflowBoundary Isothermal MHD
        let
            build3b(be) = begin
                bcs = DomainBoundaries(
                    1;
                    faces = (
                        RegularizedInflowBoundary((FT(0.02), FT(0.01)); FT = FT),
                        ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = FT(0.2), FT = FT),
                    ),
                )
                s = Simulation(
                    be;
                    dim = 1,
                    n_comp = 2,
                    N = 24,
                    bounds = ((FT(0), FT(1)),),
                    collision = TRTCollision(; tau = FT(0.7), FT = FT),
                    bcs = bcs,
                    mhd = true,
                    tau_g = FT(0.7),
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(s; rho = FT(1), u = (FT(0.02), FT(0.01)), B = (FT(0.03), FT(0.01)))
                s
            end
            sc = build3b(cpu)
            sg = build3b(gpu)
            run_simulation!(sc; nsteps = 10)
            run_simulation!(sg; nsteps = 10)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
            @test Adapt.adapt(Array, sg.state).f.a isa Array
            @test Adapt.adapt(Array, sg.work).grad_u isa Array
        end

        # 3c. 1D2C SupersonicInflowBoundary + ExtrapolationOutflowBoundary + SplitB0
        let
            build3c(be) = begin
                bcs = DomainBoundaries(
                    1;
                    faces = (
                        SupersonicInflowBoundary(
                            FT(1.0), (FT(0.25), FT(0.02)), FT(0.15);
                            B_in = (FT(0.1), FT(0.05)), dim = 1, n_comp = 2, FT = FT,
                        ),
                        ExtrapolationOutflowBoundary(; FT = FT),
                    ),
                )
                bg = UniformBackgroundField((FT(0.05), FT(0)); FT = FT)
                s = Simulation(
                    be;
                    dim = 1,
                    n_comp = 2,
                    N = 24,
                    bounds = ((FT(0), FT(1)),),
                    collision = HRRCollision(; tau = FT(0.6), FT = FT),
                    bcs = bcs,
                    mhd = true,
                    tau_g = FT(0.6),
                    compressible = true,
                    gamma = FT(5 / 3),
                    shock_sensor = true,
                    cubic_defect = true,
                    glm = true,
                    field_splitting = bg,
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(
                    s;
                    rho = FT(1.0),
                    u = (FT(0.25), FT(0.02)),
                    p = FT(0.15),
                    B = (FT(0.1), FT(0.05)),
                )
                s
            end
            sc = build3c(cpu)
            sg = build3c(gpu)
            run_simulation!(sc; nsteps = 10)
            run_simulation!(sg; nsteps = 10)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
            @test Adapt.adapt(Array, sg.state).f.a isa Array
            @test Adapt.adapt(Array, sg.work).grad_u isa Array
        end

        # 4. 2D2C Bouzidi Cylinder + Callable RegularizedInflowBoundary + Sponge Outflow
        let
            build4(be) = begin
                bcs = DomainBoundaries(
                    2;
                    faces = (
                        RegularizedInflowBoundary(x -> (FT(0.12) * x[2] * (FT(1) - x[2]), FT(0))),
                        ExtrapolationOutflowBoundary(; sponge_width = 6, sigma_sponge = FT(0.2), FT = FT),
                        BounceBackBoundary((FT(0), FT(0)); FT = FT),
                        BounceBackBoundary((FT(0), FT(0)); FT = FT),
                    ),
                )
                obs = CylinderObstacle((FT(0.5), FT(0.48)), FT(0.15); FT = FT)
                s = Simulation(
                    be;
                    dim = 2,
                    N = (32, 16),
                    bounds = ((FT(0), FT(2)), (FT(0), FT(1))),
                    collision = TRTCollision(; tau = FT(0.65), FT = FT),
                    bcs = bcs,
                    obstacles = obs,
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(s; rho = FT(1), u = (FT(0.02), FT(0)))
                s
            end
            sc = build4(cpu)
            sg = build4(gpu)
            run_simulation!(sc; nsteps = 15)
            run_simulation!(sg; nsteps = 15)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
            @test maximum(abs, compute_obstacle_force(sc) .- compute_obstacle_force(sg)) <= tol
            @test abs(compute_obstacle_torque(sc) - compute_obstacle_torque(sg)) <= tol
        end

        # 5. 2D2C Compressible Orszag-Tang + ShockSensor + GLM
        let
            build5(be) = begin
                s = Simulation(
                    be;
                    dim = 2,
                    n_comp = 2,
                    N = (24, 24),
                    bounds = ((FT(0), FT(2 * pi)), (FT(0), FT(2 * pi))),
                    collision = HRRCollision(; tau = FT(0.54), FT = FT),
                    mhd = true,
                    tau_g = FT(0.54),
                    compressible = true,
                    gamma = FT(5 / 3),
                    cubic_defect = true,
                    shock_sensor = true,
                    glm = true,
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(
                    s;
                    rho = FT(1),
                    u = x -> (-FT(0.15) * sin(x[2]), FT(0.15) * sin(x[1])),
                    p = FT(0.25),
                    B = x -> (-FT(0.12) * sin(x[2]), FT(0.12) * sin(FT(2) * x[1])),
                )
                s
            end
            sc = build5(cpu)
            sg = build5(gpu)
            run_simulation!(sc; nsteps = 15)
            run_simulation!(sg; nsteps = 15)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
            @test Adapt.adapt(Array, sg.state).f.a isa Array
            @test Adapt.adapt(Array, sg.work).grad_u isa Array
        end

        # 6. 3D3C Taylor-Green Vortex (HRRCollision)
        let
            build6(be) = begin
                s = Simulation(
                    be;
                    dim = 3,
                    n_comp = 3,
                    N = (12, 12, 12),
                    bounds = ((FT(0), FT(2 * pi)), (FT(0), FT(2 * pi)), (FT(0), FT(2 * pi))),
                    collision = HRRCollision(; tau = FT(0.65), FT = FT),
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(
                    s;
                    rho = FT(1),
                    u = x -> (
                        FT(0.02) * sin(x[1]) * cos(x[2]) * cos(x[3]),
                        -FT(0.02) * cos(x[1]) * sin(x[2]) * cos(x[3]),
                        FT(0),
                    ),
                )
                s
            end
            sc = build6(cpu)
            sg = build6(gpu)
            run_simulation!(sc; nsteps = 8)
            run_simulation!(sg; nsteps = 8)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
            @test Adapt.adapt(Array, sg.state).f.a isa Array
            @test Adapt.adapt(Array, sg.work).grad_u isa Array
        end

        # 7. 3D3C Compressible Orszag-Tang + GLM
        let
            build7(be) = begin
                s = Simulation(
                    be;
                    dim = 3,
                    n_comp = 3,
                    N = (12, 12, 12),
                    bounds = ((FT(0), FT(2 * pi)), (FT(0), FT(2 * pi)), (FT(0), FT(2 * pi))),
                    collision = HRRCollision(; tau = FT(0.56), FT = FT),
                    mhd = true,
                    tau_g = FT(0.56),
                    compressible = true,
                    gamma = FT(5 / 3),
                    cubic_defect = true,
                    shock_sensor = true,
                    glm = true,
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(
                    s;
                    rho = FT(1),
                    u = x -> (
                        -FT(0.1) * sin(x[2]), FT(0.1) * sin(x[1]), FT(0.05) * sin(x[3]),
                    ),
                    p = FT(0.25),
                    B = x -> (
                        -FT(0.1) * sin(x[2]), FT(0.1) * sin(FT(2) * x[1]), FT(0.04) * cos(x[3]),
                    ),
                )
                s
            end
            sc = build7(cpu)
            sg = build7(gpu)
            run_simulation!(sc; nsteps = 8)
            run_simulation!(sg; nsteps = 8)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
            @test Adapt.adapt(Array, sg.state).f.a isa Array
            @test Adapt.adapt(Array, sg.work).grad_u isa Array
        end

        # 8. 3D3C Supersonic Magnetized Sphere + DipoleField + Callbacks + JLD2/VTK I/O
        let
            build8(be) = begin
                dip = DipoleField(
                    (FT(0), FT(0), -FT(0.18) * FT(0.28)^3), (FT(-0.2), FT(0), FT(0));
                    r_min = FT(0.08), FT = FT,
                )
                obs = SphereObstacle(
                    (FT(-0.2), FT(0), FT(0)), FT(0.28);
                    thermal_bc = :adiabatic, magnetic_bc = :insulating, FT = FT,
                )
                p_inf = FT(0.18)^2 / FT(5 / 3)
                bcs = DomainBoundaries(
                    3;
                    faces = (
                        SupersonicInflowBoundary(
                            FT(1), (FT(0.27), FT(0), FT(0)), p_inf;
                            B_in = (FT(0), FT(0), FT(0.015)), dim = 3, n_comp = 3, FT = FT,
                        ),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                    ),
                )
                s = Simulation(
                    be;
                    dim = 3,
                    n_comp = 3,
                    N = (16, 12, 12),
                    bounds = ((FT(-1), FT(1)), (FT(-0.75), FT(0.75)), (FT(-0.75), FT(0.75))),
                    collision = HRRCollision(; tau = FT(0.56), FT = FT),
                    bcs = bcs,
                    mhd = true,
                    tau_g = FT(0.58),
                    compressible = true,
                    gamma = FT(5 / 3),
                    cubic_defect = true,
                    shock_sensor = true,
                    glm = true,
                    field_splitting = dip,
                    obstacles = obs,
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(
                    s; rho = FT(1), u = (FT(0.27), FT(0), FT(0)), p = p_inf, B = (FT(0), FT(0), FT(0.015)),
                )
                s
            end
            sc = build8(cpu)
            sg = build8(gpu)
            cb_cons = ConservationCallback(4)
            cb_sum = SummaryCallback(4; io = devnull)
            run_simulation!(sc; nsteps = 8)
            run_simulation!(sg; nsteps = 8, callbacks = (cb_cons, cb_sum))
            sync_backend(gpu)
            @test length(cb_cons.history) == 2
            _compare_sim_parity(sc, sg, tol)
            @test abs(compute_total_mass(sc) - compute_total_mass(sg)) <= tol
            @test abs(compute_total_energy(sc) - compute_total_energy(sg)) <= tol
            @test abs(compute_divergence_B(sc).l2 - compute_divergence_B(sg).l2) <= tol
            @test maximum(abs, compute_obstacle_force(sc) .- compute_obstacle_force(sg)) <= tol

            mktempdir() do d
                ckpt = save_checkpoint(sg, joinpath(d, "gpu_ckpt_$(FT).jld2"))
                sg_res = load_checkpoint(ckpt, gpu)
                run_simulation!(sg; nsteps = 3)
                run_simulation!(sg_res; nsteps = 3)
                sync_backend(gpu)
                @test maximum(abs, Array(sg.state.fields.rho) .- Array(sg_res.state.fields.rho)) == zero(FT)
                @test maximum(abs, Array(sg.state.fields.B) .- Array(sg_res.state.fields.B)) == zero(FT)

                vtk_files = write_vtk_fields(sg, joinpath(d, "gpu_field_$(FT)"))
                vtk_data = load_vtk_fields(vtk_files[1])
                ir = interior_ranges(sg.grid)
                @test eltype(vtk_data.rho) === Float64
                @test maximum(abs, vtk_data.rho .- Float64.(Array(sg.state.fields.rho)[ir...])) <=
                    Float64(eps(FT)) * 10.0
            end
        end

        # 9. 3D3C Vectorial High-Mach + Boris + DipoleField + SphereObstacle + Checkpoint
        let
            build9(be) = begin
                r_sph = FT(0.25)
                r_cav = FT(0.55)
                dip = DipoleField(
                    (FT(0), FT(0), -FT(0.3) * r_sph^3), (FT(0), FT(0), FT(0));
                    r_min = FT(0.1), FT = FT,
                )
                obs = SphereObstacle(
                    (FT(0), FT(0), FT(0)), r_sph;
                    thermal_bc = :adiabatic, magnetic_bc = :insulating, FT = FT,
                )
                p_inf = FT(0.002)
                bcs = DomainBoundaries(
                    3;
                    faces = (
                        SupersonicInflowBoundary(
                            FT(1), (FT(0.18), FT(0), FT(0)), p_inf;
                            B_in = (FT(0), FT(0), FT(0.02)), dim = 3, n_comp = 3, FT = FT,
                        ),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                    ),
                )
                s = Simulation(
                    be;
                    dim = 3,
                    n_comp = 3,
                    N = (16, 12, 12),
                    bounds = ((FT(-1), FT(1)), (FT(-0.75), FT(0.75)), (FT(-0.75), FT(0.75))),
                    bcs = bcs,
                    mhd = true,
                    tau_g = FT(0.54),
                    mu_visc = FT(0.002),
                    compressible = true,
                    compressible_scheme = :vectorial,
                    boris_cA = FT(0.25),
                    tau_v = FT(0.52),
                    gamma = FT(5 / 3),
                    shock_sensor = true,
                    glm = true,
                    field_splitting = dip,
                    obstacles = obs,
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(
                    s;
                    rho = FT(1),
                    u = x -> begin
                        r = hypot(x[1], x[2], x[3])
                        fac = clamp((r - r_sph) / (r_cav - r_sph), FT(0), FT(1))^2
                        return (FT(0.18) * fac, FT(0), FT(0))
                    end,
                    p = p_inf,
                    B = (FT(0), FT(0), FT(0.02)),
                )
                s
            end
            sc = build9(cpu)
            sg = build9(gpu)
            run_simulation!(sc; nsteps = 8)
            run_simulation!(sg; nsteps = 8)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
            @test maximum(abs, compute_obstacle_force(sc) .- compute_obstacle_force(sg)) <= tol
            @test maximum(abs, compute_obstacle_torque(sc) .- compute_obstacle_torque(sg)) <= tol

            mktempdir() do d
                ckpt = save_checkpoint(sg, joinpath(d, "gpu_vec_ckpt_$(FT).jld2"))
                sg_res = load_checkpoint(ckpt, gpu)
                run_simulation!(sg; nsteps = 3)
                run_simulation!(sg_res; nsteps = 3)
                sync_backend(gpu)
                @test maximum(abs, Array(sg.state.fields.rho) .- Array(sg_res.state.fields.rho)) == zero(FT)
                @test maximum(abs, Array(sg.state.fields.B) .- Array(sg_res.state.fields.B)) == zero(FT)
            end
        end

        # 10. 2D2C Stage 1: Time-Varying SupersonicInflowBoundary + :magnetosphere_inner Reservoir BC
        let
            build10(be) = begin
                r_cyl = FT(0.25)
                r_cav = FT(0.55)
                p_inf = FT(0.002)
                dip = LineDipole2D((FT(0), -FT(0.4) * r_cyl^2), (FT(-0.2), FT(0)); r_min = FT(0.08), FT = FT)
                obs = CylinderObstacle(
                    (FT(-0.2), FT(0)), r_cyl;
                    hydro_bc = :magnetosphere_inner, rho_wall = FT(1.0), p_wall = p_inf,
                    magnetic_bc = :conducting, FT = FT,
                )
                bcs = DomainBoundaries(
                    2;
                    faces = (
                        SupersonicInflowBoundary(
                            (x, t) -> begin
                                ramp = FT(0.5) * (FT(1) + tanh((FT(t) - FT(3)) / FT(2)))
                                rho_t = FT(1) + FT(0.2) * ramp * (FT(1) + FT(0.05) * sin(FT(2) * FT(pi) * FT(x[2])))
                                By_t = FT(0.02) * (FT(1) - FT(2) * ramp)
                                return (rho = rho_t, u = (FT(0.2), FT(0)), p = p_inf, B = (FT(0), By_t))
                            end;
                            dim = 2, n_comp = 2, FT = FT,
                        ),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                    ),
                )
                s = Simulation(
                    be;
                    dim = 2,
                    n_comp = 2,
                    N = (24, 18),
                    bounds = ((FT(-1), FT(1)), (FT(-0.75), FT(0.75))),
                    bcs = bcs,
                    mhd = true,
                    tau_g = FT(0.54),
                    mu_visc = FT(0.002),
                    compressible = true,
                    compressible_scheme = :vectorial,
                    boris_cA = FT(0.35),
                    tau_v = FT(0.52),
                    gamma = FT(5 / 3),
                    shock_sensor = true,
                    glm = true,
                    field_splitting = dip,
                    obstacles = obs,
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(
                    s;
                    rho = FT(1),
                    u = x -> begin
                        r = hypot(x[1] + FT(0.2), x[2])
                        fac = clamp((r - r_cyl) / (r_cav - r_cyl), FT(0), FT(1))^2
                        return (FT(0.2) * fac, FT(0))
                    end,
                    p = p_inf,
                    B = (FT(0), FT(0.02)),
                )
                s
            end
            sc = build10(cpu)
            sg = build10(gpu)
            run_simulation!(sc; nsteps = 8)
            run_simulation!(sg; nsteps = 8)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
            @test maximum(abs, compute_obstacle_force(sc) .- compute_obstacle_force(sg)) <= tol
        end

        # 11. 2D3C Stage 3a: Hall MHD (:vectorial + SplitB0 + GLM + Checkpoint)
        let
            build11(be) = begin
                s = Simulation(
                    be;
                    dim = 2,
                    n_comp = 3,
                    N = (16, 16),
                    bounds = ((FT(0), FT(16)), (FT(0), FT(16))),
                    mhd = true,
                    tau_g = FT(0.6),
                    mu_visc = FT(0.002),
                    tau_v = FT(0.6),
                    hall_di = FT(1.5),
                    compressible = true,
                    compressible_scheme = :vectorial,
                    gamma = FT(5 / 3),
                    glm = true,
                    shock_sensor = false,
                    field_splitting = UniformBackgroundField((FT(0.05), FT(0.02), FT(-0.01)); FT = FT),
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                k = FT(2 * pi / 16)
                init_fields!(
                    s;
                    rho = x -> FT(1) + FT(0.04) * sin(k * x[1]) * cos(k * x[2]),
                    u = x -> (FT(0.02) * sin(k * x[2]), FT(0.02) * cos(k * x[1]), FT(0.015) * sin(k * x[1])),
                    p = FT(0.2),
                    B = x -> (FT(0.02) * sin(k * x[2]), FT(0.02) * cos(k * x[1]), FT(0.01) * sin(k * x[1] + k * x[2])),
                )
                s
            end
            sc = build11(cpu)
            sg = build11(gpu)
            run_simulation!(sc; nsteps = 8)
            run_simulation!(sg; nsteps = 8)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)

            mktempdir() do d
                ckpt = save_checkpoint(sg, joinpath(d, "gpu_hall_ckpt_$(FT).jld2"))
                sg_res = load_checkpoint(ckpt, gpu)
                @test sg_res.hall_di == FT(1.5)
                run_simulation!(sg; nsteps = 3)
                run_simulation!(sg_res; nsteps = 3)
                sync_backend(gpu)
                @test maximum(abs, Array(sg.state.fields.B) .- Array(sg_res.state.fields.B)) == zero(FT)
            end
        end

        # 12. 3D3C Stage 3b: Ionosphere M-I Potential Solver + :magnetosphere_inner SphereObstacle
        let
            build12(be) = begin
                r_sph = FT(0.25)
                r_cav = FT(0.55)
                p_inf = FT(0.004)
                dip = DipoleField((FT(0), FT(0), -FT(0.35) * r_sph^3), (FT(0), FT(0), FT(0)); r_min = FT(0.08), FT = FT)
                obs = SphereObstacle(
                    (FT(0), FT(0), FT(0)), r_sph;
                    hydro_bc = :magnetosphere_inner, rho_wall = FT(1.0), p_wall = p_inf,
                    magnetic_bc = :conducting, FT = FT,
                )
                iono = IonosphereConfig(;
                    r_iono = 0.125, r_ib = r_sph, n_theta_hem = 9, n_phi = 32,
                    conductance = UniformConductance(5.0, 1.5), couple_every = 2, u_max = 0.08,
                    tol = FT === Float32 ? 1.0e-5 : 1.0e-10,
                )
                bcs = DomainBoundaries(
                    3;
                    faces = (
                        SupersonicInflowBoundary(
                            FT(1), (FT(0.16), FT(0), FT(0)), p_inf;
                            B_in = (FT(0), FT(0), -FT(0.025)), dim = 3, n_comp = 3, FT = FT,
                        ),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                    ),
                )
                s = Simulation(
                    be;
                    dim = 3, n_comp = 3, N = (16, 12, 12),
                    bounds = ((FT(-1), FT(1)), (FT(-0.75), FT(0.75)), (FT(-0.75), FT(0.75))),
                    bcs = bcs, mhd = true, tau_g = FT(0.55), mu_visc = FT(0.002),
                    compressible = true, compressible_scheme = :vectorial,
                    boris_cA = FT(0.25), tau_v = FT(0.53), gamma = FT(5 / 3),
                    glm = true, shock_sensor = true,
                    field_splitting = dip, obstacles = obs, ionosphere = iono,
                    use_ka_on_cpu = true, FT = FT,
                )
                init_fields!(
                    s;
                    rho = FT(1),
                    u = x -> begin
                        r = hypot(x[1], x[2], x[3])
                        fac = clamp((r - r_sph) / (r_cav - r_sph), FT(0), FT(1))^2
                        return (FT(0.16) * fac, FT(0), FT(0))
                    end,
                    p = p_inf,
                    B = (FT(0), FT(0), -FT(0.025)),
                )
                s
            end
            sc = build12(cpu)
            sg = build12(gpu)
            run_simulation!(sc; nsteps = 6)
            run_simulation!(sg; nsteps = 6)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
            @test maximum(abs, sc.ionosphere.solver.phi_solved .- sg.ionosphere.solver.phi_solved) <= tol
        end

        # 13. 2D2C & 3D3C Stage 4a: Static 2:1 Telescopic Nested Refinement
        let
            build13(be) = begin
                s = Simulation(
                    be;
                    dim = 2, n_comp = 2, N = (16, 16), bounds = ((FT(0), FT(1)), (FT(0), FT(1))),
                    collision = BGKCollision(; tau = FT(0.7), FT = FT),
                    refinement = NestedRefinementConfig(NestedBox((5:12, 5:12))),
                    use_ka_on_cpu = true, FT = FT,
                )
                init_fields!(
                    s;
                    rho = x -> FT(1) + FT(0.02) * sin(FT(2) * FT(pi) * x[1]) * cos(FT(2) * FT(pi) * x[2]),
                    u = (FT(0.02), FT(0.01)),
                )
                s
            end
            sc = build13(cpu)
            sg = build13(gpu)
            run_simulation!(sc; nsteps = 6)
            run_simulation!(sg; nsteps = 6)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
            _compare_sim_parity(finest_level(sc), finest_level(sg), tol)
        end

        # 14. Fused Isothermal HRR Hydro (2D2C & 3D3C)
        let
            build14_2d(be) = begin
                s = Simulation(
                    be;
                    dim = 2, n_comp = 2, N = (24, 16),
                    bounds = ((FT(0), FT(1.5)), (FT(0), FT(1))),
                    collision = HRRCollision(; tau = FT(0.58), sigma = FT(0.98), FT = FT),
                    use_ka_on_cpu = true, FT = FT,
                )
                init_fields!(
                    s;
                    rho = x -> FT(1) + FT(0.02) * sin(FT(2 * pi) * x[1]),
                    u = x -> (FT(0.03) * cos(FT(2 * pi) * x[2]), FT(-0.02) * sin(FT(2 * pi) * x[1])),
                )
                s
            end
            sc2 = build14_2d(cpu)
            sg2 = build14_2d(gpu)
            run_simulation!(sc2; nsteps = 8)
            run_simulation!(sg2; nsteps = 8)
            sync_backend(gpu)
            _compare_sim_parity(sc2, sg2, tol)

            build14_3d(be) = begin
                s = Simulation(
                    be;
                    dim = 3, n_comp = 3, N = (12, 12, 12),
                    bounds = ((FT(0), FT(1)), (FT(0), FT(1)), (FT(0), FT(1))),
                    collision = HRRCollision(; tau = FT(0.58), sigma = FT(0.98), FT = FT),
                    use_ka_on_cpu = true, FT = FT,
                )
                init_fields!(
                    s;
                    rho = x -> FT(1) + FT(0.01) * cos(FT(2 * pi) * x[1]),
                    u = x -> (FT(0.02), FT(-0.01) * sin(FT(2 * pi) * x[3]), FT(0.01) * cos(FT(2 * pi) * x[2])),
                )
                s
            end
            sc3 = build14_3d(cpu)
            sg3 = build14_3d(gpu)
            run_simulation!(sc3; nsteps = 6)
            run_simulation!(sg3; nsteps = 6)
            sync_backend(gpu)
            _compare_sim_parity(sc3, sg3, tol)
        end

        # 15. Fused Isothermal HRR MHD (2D3C)
        let
            build15(be) = begin
                s = Simulation(
                    be;
                    dim = 2, n_comp = 3, N = (24, 16),
                    bounds = ((FT(0), FT(1.5)), (FT(0), FT(1))),
                    collision = HRRCollision(; tau = FT(0.6), sigma = FT(0.98), FT = FT),
                    mhd = true, tau_g = FT(0.62), glm = true,
                    use_ka_on_cpu = true, FT = FT,
                )
                init_fields!(
                    s;
                    rho = FT(1),
                    u = x -> (FT(0.02) * sin(FT(2 * pi) * x[2]), FT(0.01) * cos(FT(2 * pi) * x[1]), FT(0.01)),
                    B = x -> (FT(0.03), FT(0.02) * sin(FT(2 * pi) * x[1]), FT(-0.01)),
                )
                s
            end
            sc = build15(cpu)
            sg = build15(gpu)
            run_simulation!(sc; nsteps = 6)
            run_simulation!(sg; nsteps = 6)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
        end

        # 16. 3D3C Iso MHD BGK (split Float64 / fused Float32 GPU paths)
        let
            build16(be) = begin
                s = Simulation(
                    be;
                    dim = 3, n_comp = 3, N = (12, 12, 12),
                    bounds = ((FT(0), FT(1)), (FT(0), FT(1)), (FT(0), FT(1))),
                    collision = BGKCollision(; tau = FT(0.7), FT = FT),
                    mhd = true, tau_g = FT(0.72), glm = true,
                    use_ka_on_cpu = true, FT = FT,
                )
                init_fields!(
                    s;
                    rho = FT(1),
                    u = x -> (FT(0.02), FT(-0.01) * sin(FT(2 * pi) * x[1]), FT(0.01) * cos(FT(2 * pi) * x[2])),
                    B = x -> (FT(0.03), FT(0.02) * cos(FT(2 * pi) * x[3]), FT(-0.01)),
                )
                s
            end
            sc = build16(cpu)
            sg = build16(gpu)
            run_simulation!(sc; nsteps = 6)
            run_simulation!(sg; nsteps = 6)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
        end

        # 17. 3D3C Comp MHD+GLM HRR with c_hyper > 0 (streaming pull + split collide)
        let
            build17(be) = begin
                s = Simulation(
                    be;
                    dim = 3, n_comp = 3, N = (12, 12, 12),
                    bounds = ((FT(0), FT(1)), (FT(0), FT(1)), (FT(0), FT(1))),
                    lattice = D3Q27(FT),
                    collision = HRRCollision(; tau = FT(0.56), FT = FT),
                    mhd = true, tau_g = FT(0.56),
                    compressible = true, gamma = FT(5 / 3),
                    cubic_defect = true, shock_sensor = true,
                    c_hyper = FT(0.05), glm = true,
                    use_ka_on_cpu = true, FT = FT,
                )
                init_fields!(
                    s;
                    rho = x -> FT(1) + FT(0.05) * sin(FT(2 * pi) * x[1]),
                    u = (FT(0.04), FT(-0.02), FT(0.01)),
                    p = FT(0.25),
                    B = (FT(0.04), FT(0.02), FT(-0.01)),
                )
                s
            end
            sc = build17(cpu)
            sg = build17(gpu)
            run_simulation!(sc; nsteps = 5)
            run_simulation!(sg; nsteps = 5)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
        end

        # 18. MRTCollision on GPU (2D2C)
        let
            build18(be) = begin
                s = Simulation(
                    be;
                    dim = 2, n_comp = 2, N = (20, 16),
                    bounds = ((FT(0), FT(1.25)), (FT(0), FT(1))),
                    collision = MRTCollision(; tau = FT(0.65), FT = FT),
                    use_ka_on_cpu = true, FT = FT,
                )
                init_fields!(
                    s;
                    rho = x -> FT(1) + FT(0.02) * cos(FT(2 * pi) * x[2]),
                    u = (FT(0.02), FT(-0.01)),
                )
                s
            end
            sc = build18(cpu)
            sg = build18(gpu)
            run_simulation!(sc; nsteps = 8)
            run_simulation!(sg; nsteps = 8)
            sync_backend(gpu)
            _compare_sim_parity(sc, sg, tol)
        end

        # 19. Adapt for ExosphereMassLoading
        let
            src = ExosphereMassLoading((density_scale = FT[1, 2, 3],), (:photo,); FT = FT)
            src_dev = Adapt.adapt(cuda_mod.CuArray, src)
            @test src_dev isa ExosphereMassLoading
            @test src_dev.model.density_scale isa cuda_mod.CuArray
            @test Array(src_dev.model.density_scale) == FT[1, 2, 3]
        end

        # 20. divergence_B_l2 on CuArray (1D, 2D, 3D)
        for D_div in 1:3
            N_div = D_div == 1 ? 16 : (D_div == 2 ? (12, 10) : (10, 8, 8))
            bnds_div = D_div == 1 ? ((FT(0), FT(1)),) : ntuple(d -> (FT(0), FT(N_div[d]) / FT(10)), Val(D_div))
            g_div = UniformGrid(N_div; bounds = bnds_div, halo = 1, FT = FT)
            B_h = zeros(FT, g_div.N_tot..., 3)
            for I in CartesianIndices(g_div.N_tot)
                B_h[I, 1] = FT(0.02) * sin(FT(0.3) * FT(I[1]))
                if D_div >= 2
                    B_h[I, 2] = FT(-0.015) * cos(FT(0.4) * FT(I[2]))
                end
                if D_div == 3
                    B_h[I, 3] = FT(0.01) * sin(FT(0.25) * FT(I[3]))
                end
            end
            B_g = cuda_mod.CuArray(B_h)
            res_c = divergence_B_l2(B_h, g_div)
            res_g = divergence_B_l2(B_g, g_div)
            @test res_g isa Tuple{FT, FT, FT}
            @test abs(res_c[1] - res_g[1]) <= tol
            @test abs(res_c[2] - res_g[2]) <= tol
            @test abs(res_c[3] - res_g[3]) <= tol
        end

        # 21. Bouzidi force & torque GPU parity (2D rotating cylinder & 3D magnetized sphere)
        let
            bcs_2d = DomainBoundaries(
                2;
                faces = (
                    RegularizedInflowBoundary((FT(0.04), FT(0)); FT = FT),
                    ExtrapolationOutflowBoundary(; FT = FT),
                    BounceBackBoundary((FT(0), FT(0)); FT = FT),
                    BounceBackBoundary((FT(0), FT(0)); FT = FT),
                ),
            )
            obs_2d = CylinderObstacle((FT(0.4), FT(0.5)), FT(0.14); omega = FT(0.05), FT = FT)
            build21_2d(be) = begin
                s = Simulation(
                    be;
                    dim = 2, n_comp = 2, N = (24, 16),
                    bounds = ((FT(0), FT(1.5)), (FT(0), FT(1))),
                    bcs = bcs_2d, obstacles = obs_2d,
                    use_ka_on_cpu = true, FT = FT,
                )
                init_fields!(s; rho = FT(1), u = (FT(0.04), FT(0)))
                s
            end
            sc2 = build21_2d(cpu)
            sg2 = build21_2d(gpu)
            run_simulation!(sc2; nsteps = 6)
            run_simulation!(sg2; nsteps = 6)
            sync_backend(gpu)
            @test maximum(abs, compute_obstacle_force(sc2) .- compute_obstacle_force(sg2)) <= tol
            @test abs(compute_obstacle_torque(sc2) - compute_obstacle_torque(sg2)) <= tol

            obs_3d = SphereObstacle(
                (FT(0.5), FT(0.5), FT(0.5)), FT(0.18);
                omega = (FT(0), FT(0), FT(0.04)), magnetic_bc = :insulating, FT = FT,
            )
            build21_3d(be) = begin
                s = Simulation(
                    be;
                    dim = 3, n_comp = 3, N = (12, 12, 12),
                    bounds = ((FT(0), FT(1)), (FT(0), FT(1)), (FT(0), FT(1))),
                    mhd = true, tau_g = FT(0.65),
                    obstacles = obs_3d, use_ka_on_cpu = true, FT = FT,
                )
                init_fields!(s; rho = FT(1), u = (FT(0.02), FT(0), FT(0)), B = (FT(0.03), FT(0.02), FT(-0.01)))
                s
            end
            sc3 = build21_3d(cpu)
            sg3 = build21_3d(gpu)
            run_simulation!(sc3; nsteps = 5)
            run_simulation!(sg3; nsteps = 5)
            sync_backend(gpu)
            for inc_m in (true, false)
                @test maximum(
                    abs, compute_obstacle_force(sc3; include_maxwell = inc_m) .-
                        compute_obstacle_force(sg3; include_maxwell = inc_m)
                ) <= tol
                @test maximum(
                    abs, compute_obstacle_torque(sc3; include_maxwell = inc_m) .-
                        compute_obstacle_torque(sg3; include_maxwell = inc_m)
                ) <= tol
            end
        end

        # 22. rescale_forcing_2to1 for FieldForcing on CuArray
        let
            F_c = reshape(FT.(1:(8 * 8 * 2)) ./ FT(100), 8, 8, 2)
            ff_c = FieldForcing(F_c; scale = FT(0.4))
            ff_g = FieldForcing(cuda_mod.CuArray(F_c); scale = FT(0.4))
            ref_c = LingXiaoLBM.NestedRefinement.rescale_forcing_2to1(ff_c, (3:6, 3:6), 1, 1, (8, 8))
            ref_g = LingXiaoLBM.NestedRefinement.rescale_forcing_2to1(ff_g, (3:6, 3:6), 1, 1, (8, 8))
            @test ref_g.F isa cuda_mod.CuArray
            @test ref_g.scale == ref_c.scale
            @test Array(ref_g.F) == ref_c.F
        end

        # 23. Diagnostics & Callbacks on GPU (with & without solid_mask)
        let
            obs_d = SphereObstacle((FT(0.5), FT(0.5), FT(0.5)), FT(0.18); FT = FT)
            build23(be) = begin
                s = Simulation(
                    be;
                    dim = 3, n_comp = 3, N = (12, 12, 12),
                    bounds = ((FT(0), FT(1)), (FT(0), FT(1)), (FT(0), FT(1))),
                    lattice = D3Q27(FT), collision = HRRCollision(; tau = FT(0.6), FT = FT),
                    mhd = true, tau_g = FT(0.6),
                    compressible = true, gamma = FT(5 / 3), glm = true,
                    obstacles = obs_d, use_ka_on_cpu = true, FT = FT,
                )
                init_fields!(
                    s;
                    rho = x -> FT(1) + FT(0.03) * sin(FT(2 * pi) * x[1]),
                    u = (FT(0.03), FT(-0.02), FT(0.01)),
                    p = FT(0.25),
                    B = (FT(0.03), FT(0.02), FT(-0.01)),
                )
                s
            end
            sc = build23(cpu)
            sg = build23(gpu)
            cb_cons = ConservationCallback(2)
            cb_sum = SummaryCallback(2; io = devnull)
            run_simulation!(sc; nsteps = 4)
            run_simulation!(sg; nsteps = 4, callbacks = (cb_cons, cb_sum))
            sync_backend(gpu)
            @test length(cb_cons.history) == 2
            @test abs(compute_total_mass(sc) - compute_total_mass(sg)) <= tol
            @test maximum(abs, compute_total_momentum(sc) .- compute_total_momentum(sg)) <= tol
            @test abs(compute_kinetic_energy(sc) - compute_kinetic_energy(sg)) <= tol
            @test abs(compute_magnetic_energy(sc) - compute_magnetic_energy(sg)) <= tol
            @test abs(compute_internal_energy(sc) - compute_internal_energy(sg)) <= tol
            @test abs(compute_total_energy(sc) - compute_total_energy(sg)) <= tol
        end

        # 24. EntropicCollision (:kbc) & D3Q19 TRTCollision + GuoForcing GPU parity
        let
            for coll in (
                    EntropicCollision(; tau = FT(0.7), mode = :kbc, FT = FT),
                    TRTCollision(; tau = FT(0.8), FT = FT),
                )
                frc = ConstantBodyForce((FT(1.0e-4), FT(-0.5e-4), FT(0)); FT = FT)
                build24(be) = begin
                    s = Simulation(
                        be;
                        dim = 3,
                        n_comp = 3,
                        N = (8, 8, 8),
                        bounds = ((FT(0), FT(8)), (FT(0), FT(8)), (FT(0), FT(8))),
                        lattice = D3Q19(FT),
                        collision = coll,
                        forcing = frc,
                        forcing_scheme = GuoForcing(),
                        use_ka_on_cpu = true,
                        FT = FT,
                    )
                    init_fields!(
                        s;
                        rho = x -> FT(1) + FT(0.02) * sin(FT(2 * pi / 8) * x[1]),
                        u = (FT(0.02), FT(-0.01), FT(0.01)),
                    )
                    s
                end
                sc = build24(cpu)
                sg = build24(gpu)
                run_simulation!(sc; nsteps = 6)
                run_simulation!(sg; nsteps = 6)
                sync_backend(gpu)
                _compare_sim_parity(sc, sg, tol)
            end
        end

        GC.gc(true)
        cuda_mod.reclaim()
    end
    return nothing
end

@testset "BackendServices, Adapt Structures & Float32 Host Parity" begin
    @testset "BackendServices CPU Defaults & isbits Adapt" begin
        ws = device_workspace(CPU(), Float64, 4, 4)
        @test ws isa Matrix{Float64}
        @test size(ws) == (4, 4)
        @test all(iszero, ws)

        pb1 = pinned_buffer(Float32, 8)
        pb2 = pinned_buffer(CPU(), Float32, 8)
        @test pb1 isa Vector{Float32}
        @test pb2 isa Vector{Float32}
        @test length(pb1) == 8 && length(pb2) == 8

        src = Float64[1.0, 2.0, 3.0, 4.0]
        dst = zeros(Float64, 4)
        stage_to_host!(dst, src)
        @test dst == src
        @test sync_backend(CPU()) === nothing
        @test device_kind(CPU()) isa String

        @test isbitstype(typeof(UniformGrid((8, 8))))
        @test isbitstype(typeof(D1Q3()))
        @test isbitstype(typeof(D2Q9()))
        @test isbitstype(typeof(D3Q19()))
        @test isbitstype(typeof(D3Q27()))
        @test isbitstype(typeof(D3Q7()))
        @test isbitstype(typeof(BGKCollision()))
        @test isbitstype(typeof(TRTCollision()))
        @test isbitstype(typeof(MRTCollision()))
        @test isbitstype(typeof(HRRCollision()))
        @test isbitstype(typeof(EntropicCollision(; mode = :kbc)))
        @test isbitstype(typeof(UniformBackgroundField((0.1, 0.0, 0.0))))
        @test isbitstype(typeof(LineDipole2D((0.0, -0.01))))
        @test isbitstype(typeof(DipoleField((0.0, 0.0, -0.01))))

        bcs = DomainBoundaries(
            2;
            faces = (
                RegularizedInflowBoundary(x -> (0.05 * x[2], 0.0, 0.0)),
                ExtrapolationOutflowBoundary(; sponge_width = 4, sigma_sponge = 0.2),
                BounceBackBoundary((0.0, 0.0, 0.0)),
                BounceBackBoundary((0.0, 0.0, 0.0)),
            ),
        )
        obs = CylinderObstacle((0.4, 0.5), 0.12)
        sim = Simulation(
            CPU();
            dim = 2,
            n_comp = 3,
            N = (16, 12),
            bounds = ((0.0, 1.0), (0.0, 0.75)),
            bcs = bcs,
            mhd = true,
            tau_g = 0.7,
            compressible = true,
            shock_sensor = true,
            glm = true,
            obstacles = obs,
        )
        @test isbitstype(typeof(sim.comp_params))
        @test Adapt.adapt(Array, sim.grid) === sim.grid
        @test Adapt.adapt(Array, sim.state) isa StateBundle
        @test Adapt.adapt(Array, sim.work) isa StepWorkspace
        @test Adapt.adapt(Array, sim.bcs) isa DomainBoundaries
        @test Adapt.adapt(Array, sim.obstacles) isa ObstacleBundle
        @test Adapt.adapt(Array, sim.obstacles.links_f) isa BoundaryLinkList
        @test Adapt.adapt(Array, sim.obstacles.links_t) isa BoundaryLinkList
        @test Adapt.adapt(Array, sim.obstacles.solid_bmap) isa SolidBoundaryMap

        sim_vec = Simulation(
            CPU();
            dim = 2,
            n_comp = 3,
            N = (16, 12),
            bounds = ((0.0, 1.0), (0.0, 0.75)),
            bcs = bcs,
            mhd = true,
            tau_g = 0.6,
            compressible = true,
            compressible_scheme = :vectorial,
            boris_cA = 0.35,
            shock_sensor = true,
            glm = true,
            obstacles = obs,
        )
        @test isbitstype(typeof(sim_vec.comp_params))
        @test Adapt.adapt(Array, sim_vec.state) isa StateBundle
        @test Adapt.adapt(Array, sim_vec.state).f isa LingXiaoLBM.Distributions.MagneticPopulationBuffer
    end

    @testset "Float32 vs Float64 Host KA Parity" begin
        # 1D3C Brio-Wu (exercising 1D KA boundary kernels in Float32 & Float64)
        let
            run_bw(FT) = begin
                Su = FT(8.0)
                bcs = DomainBoundaries(
                    1;
                    faces = (
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                    ),
                )
                s = Simulation(
                    CPU();
                    dim = 1,
                    n_comp = 3,
                    N = 64,
                    bounds = ((FT(0), FT(1)),),
                    collision = HRRCollision(; tau = FT(0.52), sigma = FT(0.98), FT = FT),
                    bcs = bcs,
                    mhd = true,
                    tau_g = FT(0.52),
                    compressible = true,
                    gamma = FT(2.0),
                    shock_sensor = true,
                    cubic_defect = true,
                    glm = true,
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(
                    s;
                    rho = x -> x[1] < FT(0.5) ? FT(1.0) : FT(0.125),
                    u = (FT(0), FT(0), FT(0)),
                    p = x -> (x[1] < FT(0.5) ? FT(1.0) : FT(0.1)) / (Su * Su),
                    B = x -> (
                        FT(0.75) / Su,
                        (x[1] < FT(0.5) ? FT(0.8) : -FT(0.8)) / Su,
                        (x[1] < FT(0.5) ? FT(0.6) : -FT(0.6)) / Su,
                    ),
                )
                run_simulation!(s; nsteps = 15)
                s
            end
            s64 = run_bw(Float64)
            s32 = run_bw(Float32)
            @test eltype(s32.state.fields.rho) === Float32
            @test s64.work.floor_hits[1] == 0
            @test s32.work.floor_hits[1] == 0
            ir = interior_ranges(s64.grid)
            @test maximum(abs, Float64.(s32.state.fields.rho[ir...]) .- s64.state.fields.rho[ir...]) < 1.0e-4
            @test maximum(abs, Float64.(s32.state.fields.B[ir..., :]) .- s64.state.fields.B[ir..., :]) < 1.0e-4
        end

        # 2D2C Bouzidi Cylinder (Float32 vs Float64)
        let
            run_cyl(FT) = begin
                bcs = DomainBoundaries(
                    2;
                    faces = (
                        RegularizedInflowBoundary(x -> (FT(0.12) * x[2] * (FT(1) - x[2]), FT(0))),
                        ExtrapolationOutflowBoundary(; sponge_width = 6, sigma_sponge = FT(0.2), FT = FT),
                        BounceBackBoundary((FT(0), FT(0)); FT = FT),
                        BounceBackBoundary((FT(0), FT(0)); FT = FT),
                    ),
                )
                obs = CylinderObstacle((FT(0.5), FT(0.48)), FT(0.15); FT = FT)
                s = Simulation(
                    CPU();
                    dim = 2,
                    N = (32, 16),
                    bounds = ((FT(0), FT(2)), (FT(0), FT(1))),
                    collision = TRTCollision(; tau = FT(0.65), FT = FT),
                    bcs = bcs,
                    obstacles = obs,
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(s; rho = FT(1), u = (FT(0.02), FT(0)))
                run_simulation!(s; nsteps = 10)
                s
            end
            s64 = run_cyl(Float64)
            s32 = run_cyl(Float32)
            @test eltype(s32.state.fields.rho) === Float32
            ir = interior_ranges(s64.grid)
            @test maximum(abs, Float64.(s32.state.fields.rho[ir...]) .- s64.state.fields.rho[ir...]) < 1.0e-4
            @test maximum(abs, Float64.(s32.state.fields.u[ir..., :]) .- s64.state.fields.u[ir..., :]) < 1.0e-4
        end

        # 2D3C Vectorial High-Mach + Boris + LineDipole2D + Cylinder (Float32 vs Float64)
        let
            run_vec_cyl(FT) = begin
                r_cyl = FT(0.16)
                r_cav = FT(0.38)
                p_inf = FT(0.002)
                dip = LineDipole2D((FT(0), -FT(0.4) * r_cyl^2), (FT(0.6), FT(0.5)); r_min = FT(0.06), FT = FT)
                obs = CylinderObstacle((FT(0.6), FT(0.5)), r_cyl; magnetic_bc = :insulating, thermal_bc = :adiabatic, FT = FT)
                bcs = DomainBoundaries(
                    2;
                    faces = (
                        SupersonicInflowBoundary(FT(1), (FT(0.18), FT(0), FT(0)), p_inf; B_in = (FT(0), FT(0.02), FT(0)), dim = 2, n_comp = 3, FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                        ExtrapolationOutflowBoundary(; FT = FT),
                    ),
                )
                s = Simulation(
                    CPU();
                    dim = 2,
                    n_comp = 3,
                    N = (24, 16),
                    bounds = ((FT(0), FT(1.5)), (FT(0), FT(1))),
                    bcs = bcs,
                    mhd = true,
                    tau_g = FT(0.54),
                    mu_visc = FT(0.002),
                    compressible = true,
                    compressible_scheme = :vectorial,
                    boris_cA = FT(0.35),
                    tau_v = FT(0.52),
                    gamma = FT(5 / 3),
                    glm = true,
                    shock_sensor = true,
                    field_splitting = dip,
                    obstacles = obs,
                    use_ka_on_cpu = true,
                    FT = FT,
                )
                init_fields!(
                    s;
                    rho = FT(1),
                    u = x -> begin
                        r = hypot(x[1] - FT(0.6), x[2] - FT(0.5))
                        fac = clamp((r - r_cyl) / (r_cav - r_cyl), FT(0), FT(1))^2
                        return (FT(0.18) * fac, FT(0), FT(0))
                    end,
                    p = p_inf,
                    B = (FT(0), FT(0.02), FT(0)),
                )
                run_simulation!(s; nsteps = 10)
                s
            end
            s64 = run_vec_cyl(Float64)
            s32 = run_vec_cyl(Float32)
            @test eltype(s32.state.fields.rho) === Float32
            @test s64.work.floor_hits[1] == 0
            @test s32.work.floor_hits[1] == 0
            ir = interior_ranges(s64.grid)
            @test maximum(abs, Float64.(s32.state.fields.rho[ir...]) .- s64.state.fields.rho[ir...]) < 2.0e-4
            @test maximum(abs, Float64.(s32.state.fields.u[ir..., :]) .- s64.state.fields.u[ir..., :]) < 2.0e-4
            @test maximum(abs, Float64.(s32.state.fields.B[ir..., :]) .- s64.state.fields.B[ir..., :]) < 2.0e-4
        end
    end
end

const _HAS_FUNCTIONAL_CUDA = _cuda_available()

@testset "LingXiaoBaseCUDAExt GPU Parity (FP64 & FP32, allowscalar=false)" begin
    if !_HAS_FUNCTIONAL_CUDA
        @test_skip "CUDA.jl unavailable or no functional device"
    else
        cuda_mod = getfield(@__MODULE__, :CUDA)
        Base.invokelatest(_run_cuda_device_tests, cuda_mod)
    end
end
