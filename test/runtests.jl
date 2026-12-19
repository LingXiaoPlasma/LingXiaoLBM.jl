using Test
using IonosphereElectrodynamics
using JLD2
using ReadVTK
using WriteVTK
using LingXiaoTest: run_grouped_tests

const LBM_TEST_GROUPS = [
    "Core, QA, 1D, I/O & Docs" => [
        "test_aqua.jl",
        "test_explicit_imports.jl",
        "test_units.jl",
        "test_lattices.jl",
        "test_grids.jl",
        "test_cpu_kernels.jl",
        "test_field_splitting.jl",
        "test_sod_shock_tube.jl",
        "test_brio_wu.jl",
        "test_alfven_wave.jl",
        "test_io_callbacks.jl",
        "test_docs.jl",
    ],
    "2D Hydro, MHD & Obstacles" => [
        "test_poiseuille_couette.jl",
        "test_hartmann.jl",
        "test_thermal_couette.jl",
        "test_galilean_supersonic.jl",
        "test_bouzidi_obstacles.jl",
        "test_cylinder_wake.jl",
        "test_harris_reconnection.jl",
        "test_orszag_tang.jl",
    ],
    "3D MHD, Bow Shock & M-I" => [
        "test_taylor_green_3d.jl",
        "test_magnetized_obstacle.jl",
        "test_vectorial_high_mach.jl",
        "test_stage1_magnetosphere_bcs.jl",
        "test_hall_mhd.jl",
        "test_ionosphere_mi.jl",
        "test_gpu_backend.jl",
        "reference_fingerprints.jl",
    ],
    "Refinement, MPI & Alloc" => [
        "test_alloc_scaling.jl",
        "test_nested_refinement.jl",
        "test_mpi_distributed.jl",
        "test_phase3_m3f.jl",
    ],
]

@testset "LingXiaoLBM.jl Test Suite" begin
    run_grouped_tests(
        @__DIR__,
        LBM_TEST_GROUPS;
        pkg_name = "LingXiaoLBM",
        preload = ["test_preload.jl"],
        args = ARGS,
    )
end
