module SimulationModule

using KernelAbstractions: @index, @kernel, CPU
using LingXiaoBase: AbstractPlasmaSimulation
import LingXiaoBase: step!
using StaticArrays: SMatrix, SVector
using TimerOutputs: TimerOutputs, TimerOutput, reset_timer!, print_timer
using ..BackendServices: _launch_ka, _sync_cpu_ka!
using ..Boundaries:
    BounceBackBoundary,
    ConductingWallBoundary,
    DomainBoundaries,
    ExtrapolationOutflowBoundary,
    FreeSlipBoundary,
    InsulatingWallBoundary,
    InternalRankBoundary,
    PeriodicBoundary,
    SupersonicInflowBoundary,
    ThermalWallBoundary,
    _apply_periodic_mag_sweep!,
    _apply_periodic_scalar_sweep!,
    _apply_periodic_sweep!,
    _validate_periodic_pairs,
    apply_compressible_macro_bcs!,
    apply_compressible_population_bcs!,
    apply_energy_bcs!,
    apply_magnetic_bcs!,
    apply_magnetic_field_bcs!,
    apply_population_bcs!,
    apply_transverse_bcs!,
    apply_vectorial_hydro_bcs!,
    apply_velocity_bcs!,
    materialize_bcs,
    update_inflow_bcs!
using ..Bouzidi:
    apply_obstacle_energy_bcs!,
    apply_obstacle_macro_bcs!,
    apply_obstacle_magnetic_bcs!,
    apply_obstacle_pop_bcs!,
    apply_obstacle_transverse_bcs!,
    apply_obstacle_vectorial_bcs!,
    build_obstacle_bundle
using ..Collisions:
    AbstractCollisionModel, HRRCollision, collision_tau, needs_grad_u
using ..CompressibleConfig: CompressibleParams
using ..DistributedDomain:
    CartesianPartition,
    comm_rank,
    comm_size,
    comm_split,
    compute_process_dims,
    create_ghost_exchange,
    exchange_bool_halos!,
    exchange_halos!,
    global_reduce,
    mpi_has_cuda
using ..Distributions:
    active_dst, active_src, allocate_state_bundle
using ..Equilibrium:
    compute_energy_flux_and_tensor,
    compute_stress_deviator,
    compute_transverse_flux,
    equilibrium_energy,
    equilibrium_hydro,
    equilibrium_magnetic,
    equilibrium_transverse,
    equilibrium_vectorial,
    hermite3_compressible_equilibrium_term,
    vectorial_state_and_flux
using ..FieldSplitting:
    AbstractBackgroundField, DipoleField, NoBackgroundField, evaluate_B0, has_field_splitting, populate_B0!
using ..Ionosphere:
    Ionosphere,
    build_ionosphere_coupler,
    cross_polar_cap_potential,
    update_ionosphere!
using ..Obstacles: SphereObstacle
using ..Forcing:
    AbstractForcing,
    AbstractForcingScheme,
    AbstractSourceModel,
    FieldForcing,
    GuoForcing,
    NoForcing,
    NoSource,
    _cell_x,
    eval_source,
    has_source
using ..Grids: UniformGrid, interior_ranges
using ..LatticeGLM: equilibrium_magnetic_glm
using ..KernelsCompressible:
    compressible_collide_cpu!,
    compressible_collide_ka!,
    compressible_filter_cpu!,
    compressible_filter_ka!,
    compressible_pull_moments_cpu!,
    compressible_pull_moments_ka!,
    compressible_stabilize_cpu!,
    compressible_stabilize_ka!
using ..KernelsVectorial:
    vectorial_collide_cpu!,
    vectorial_collide_ka!,
    vectorial_mag_biharmonic_apply_cpu!,
    vectorial_mag_biharmonic_apply_ka!,
    vectorial_mag_laplacian_cpu!,
    vectorial_mag_laplacian_ka!,
    vectorial_pull_moments_cpu!,
    vectorial_pull_moments_ka!
using ..KernelsHydroCPU:
    _read_pop,
    _read_scalar,
    _read_vec,
    _write_pop!,
    _write_scalar!,
    _write_vec!,
    compute_grad_u_cpu!,
    hrr_collide_hydro_cpu!,
    hrr_pull_moments_hydro_cpu!,
    step_hydro_cpu!
using ..KernelsHydroKA:
    hrr_collide_hydro_ka!,
    hrr_pull_moments_hydro_ka!,
    step_hydro_ka!
using ..KernelsMHDCPU:
    _read_mag,
    _write_mag!,
    hrr_collide_mhd_cpu!,
    hrr_pull_moments_mhd_cpu!,
    step_mhd_cpu!
using ..KernelsMHDKA:
    hrr_collide_mhd_ka!,
    hrr_pull_moments_mhd_ka!,
    step_mhd_ka!
using ..Lattices: D1Q3, D1Q3_mag, D2Q5, D2Q9, D3Q7, D3Q19, VelocitySet, _gpu_lat
using ..NestedRefinement:
    CoarseStageSim,
    NestedInactiveLevel,
    NestedLevel,
    NestedPatchGroup,
    NestedRefinementConfig,
    _foreach_patch,
    _rank_coords,
    _split_1d,
    build_reflux_register,
    build_repartition_plan,
    finest_level,
    num_levels,
    prolongate_ghost_halo!,
    reflux_apply_coarse!,
    reflux_record_coarse!,
    reflux_record_fine!,
    repartition_gather_coarse!,
    repartition_scatter_coarse!,
    repartition_sync_stage_u!,
    rescale_collision_2to1,
    rescale_forcing_2to1,
    rescale_source_2to1,
    resolve_nested_ranges,
    restrict_to_coarse!,
    validate_sibling_ranges
using ..Obstacles: AbstractObstacle, UnionObstacle
using ..TimerUtils: @optional_timeit
using ..TurbulenceLES: AbstractTurbulenceModel, NoTurbulenceModel
using ..Units: LBMUnits
using ..Workspace: create_step_workspace

export DistributedSimContext,
    Simulation,
    init_fields!,
    step!,
    run_simulation!,
    total_magnetic_field,
    reset_timer!,
    print_timer

include("simulation/constructor.jl")
include("simulation/halo_sync.jl")
include("simulation/init_fields.jl")
include("simulation/step_compressible.jl")
include("simulation/step_driver.jl")

end # module SimulationModule
