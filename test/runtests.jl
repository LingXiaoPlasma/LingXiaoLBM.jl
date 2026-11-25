using Test
using LingXiaoLBM

@testset "LingXiaoLBM.jl Test Suite" begin
    @testset "Aqua.jl" begin
        include("test_aqua.jl")
    end

    @testset "ExplicitImports.jl" begin
        include("test_explicit_imports.jl")
    end

    @testset "Units & Normalization" begin
        include("test_units.jl")
    end

    @testset "Velocity Sets & Isotropy" begin
        include("test_lattices.jl")
    end

    @testset "Uniform Grids" begin
        include("test_grids.jl")
    end

    @testset "CPU Polyester vs KA Kernels" begin
        include("test_cpu_kernels.jl")
    end

    @testset "Zero-Allocation Scaling" begin
        include("test_alloc_scaling.jl")
    end

    @testset "Poiseuille, Couette & Domain BCs" begin
        include("test_poiseuille_couette.jl")
    end

    @testset "1D3C Alfvén Wave & MHD Field Splitting" begin
        include("test_alfven_wave.jl")
        include("test_field_splitting.jl")
    end

    @testset "Hartmann Channel Flow (1D2C & 2D2C)" begin
        include("test_hartmann.jl")
    end

    @testset "3D Taylor-Green Vortex Convergence" begin
        include("test_taylor_green_3d.jl")
    end

    @testset "Compressible Thermal Couette" begin
        include("test_thermal_couette.jl")
    end

    @testset "1D1C Sod Shock Tube" begin
        include("test_sod_shock_tube.jl")
    end

    @testset "1D2C & 1D3C Brio-Wu MHD Shock Tube" begin
        include("test_brio_wu.jl")
    end

    @testset "2D2C & 3D3C Compressible Orszag-Tang & Lattice-GLM" begin
        include("test_orszag_tang.jl")
    end

    @testset "Galilean Shift Ma = 2.5 Supersonic" begin
        include("test_galilean_supersonic.jl")
    end

    @testset "SDF Obstacles & Bouzidi Curved Walls" begin
        include("test_bouzidi_obstacles.jl")
    end

    @testset "Schäfer-Turek 2D Cylinder Wake" begin
        include("test_cylinder_wake.jl")
    end

    @testset "Diagnostics, I/O & Callbacks" begin
        include("test_io_callbacks.jl")
    end

    @testset "2D2C & 2D3C Harris Sheet Reconnection" begin
        include("test_harris_reconnection.jl")
    end

    @testset "2D & 3D Super-Alfvénic Magnetized Obstacle Bow Shock" begin
        include("test_magnetized_obstacle.jl")
    end

    @testset "Vectorial High-Mach & Boris-MHD" begin
        include("test_vectorial_high_mach.jl")
    end

    @testset "Stage 1: Time-Varying Inflow & Magnetosphere Inner Shell BC" begin
        include("test_stage1_magnetosphere_bcs.jl")
    end

    @testset "Stage 3a: Local Hall MHD Drift" begin
        include("test_hall_mhd.jl")
    end

    @testset "Stage 3b: 2D Spherical Ionospheric Potential Solver & M-I Coupling" begin
        include("test_ionosphere_mi.jl")
    end

    @testset "Stage 4a: Static 2:1 Telescopic Nested Mesh Refinement" begin
        include("test_nested_refinement.jl")
    end

    @testset "GPU Extension & Precision Parity" begin
        include("test_gpu_backend.jl")
    end

    @testset "Distributed MPI & Plimpton Halo Sweep" begin
        include("test_mpi_distributed.jl")
    end

    @testset "Reference Fingerprints" begin
        include("reference_fingerprints.jl")
    end

    @testset "Documentation Integrity" begin
        include("test_docs.jl")
    end
end
