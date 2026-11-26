using KernelAbstractions: CPU
using PrecompileTools: @compile_workload, @setup_workload

@setup_workload begin
    backend = CPU()
    @compile_workload begin
        # 1. 1D1C Isothermal Hydro
        s1 = Simulation(backend; dim = 1, N = 4, collision = BGKCollision(; tau = 0.8))
        init_fields!(s1; rho = 1.0, u = 0.01)
        step!(s1)

        # 2. 2D2C HRR Hydro + CylinderObstacle + Regularized/Sponge BCs
        bcs2 = DomainBoundaries(
            2;
            faces = (
                RegularizedInflowBoundary((0.02, 0.0)),
                ExtrapolationOutflowBoundary(; sponge_width = 2, sigma_sponge = 0.1),
                BounceBackBoundary((0.0, 0.0)),
                BounceBackBoundary((0.0, 0.0)),
            ),
        )
        obs2 = CylinderObstacle((0.5, 0.5), 0.18)
        s2 = Simulation(
            backend;
            dim = 2,
            N = (6, 6),
            bounds = ((0.0, 1.0), (0.0, 1.0)),
            collision = HRRCollision(; tau = 0.75),
            bcs = bcs2,
            obstacles = obs2,
        )
        init_fields!(s2; rho = 1.0, u = (0.02, 0.0))
        step!(s2)

        # 3. 2D3C Compressible MHD + GLM (default flags & shock-sensor variant)
        s3_def = Simulation(
            backend;
            dim = 2,
            n_comp = 3,
            N = (6, 6),
            bounds = ((0.0, 1.0), (0.0, 1.0)),
            collision = HRRCollision(; tau = 0.7),
            mhd = true,
            tau_g = 0.7,
            compressible = true,
            gamma = 5 / 3,
            glm = true,
        )
        init_fields!(s3_def; rho = 1.0, u = (0.02, 0.0, 0.0), T = 1.0, B = (0.04, 0.02, 0.0))
        step!(s3_def)

        s3 = Simulation(
            backend;
            dim = 2,
            n_comp = 3,
            N = (6, 6),
            bounds = ((0.0, 1.0), (0.0, 1.0)),
            collision = HRRCollision(; tau = 0.65),
            mhd = true,
            tau_g = 0.65,
            compressible = true,
            gamma = 5 / 3,
            cubic_defect = true,
            shock_sensor = true,
            glm = true,
        )
        init_fields!(s3; rho = 1.0, u = (0.02, 0.0, 0.0), T = 1.0, B = (0.04, 0.02, 0.0))
        step!(s3)

        # 4. Default 2D2C Periodic Hydro
        s4 = Simulation(backend; dim = 2, N = (6, 6), bounds = ((0.0, 1.0), (0.0, 1.0)))
        init_fields!(s4; rho = 1.0, u = (0.02, 0.0))
        step!(s4)
    end
end
