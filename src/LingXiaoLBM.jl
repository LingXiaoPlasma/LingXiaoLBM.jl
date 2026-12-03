module LingXiaoLBM

include("core/TimerUtils.jl")
using .TimerUtils: @optional_timeit
export @optional_timeit

include("core/BackendServices.jl")
using .BackendServices:
    device_workspace, pinned_buffer, stage_to_host!, sync_backend, device_kind
export device_workspace, pinned_buffer, stage_to_host!, sync_backend, device_kind

include("core/Units.jl")
using .Units:
    LBMUnits,
    lbm_units_hydro,
    lbm_units_mhd,
    to_physical_velocity,
    to_lattice_velocity,
    to_physical_length,
    to_lattice_length,
    to_physical_time,
    to_lattice_time,
    to_physical_B,
    to_lattice_B,
    to_physical_pressure,
    to_lattice_pressure,
    relaxation_time_from_viscosity,
    viscosity_from_relaxation_time
export LBMUnits,
    lbm_units_hydro,
    lbm_units_mhd,
    to_physical_velocity,
    to_lattice_velocity,
    to_physical_length,
    to_lattice_length,
    to_physical_time,
    to_lattice_time,
    to_physical_B,
    to_lattice_B,
    to_physical_pressure,
    to_lattice_pressure,
    relaxation_time_from_viscosity,
    viscosity_from_relaxation_time

include("core/Lattices.jl")
using .Lattices:
    AbstractVelocitySet,
    VelocitySet,
    D1Q3,
    D1Q5,
    D2Q9,
    D3Q19,
    D3Q27,
    D1Q3_mag,
    D2Q5,
    D2Q9_mag,
    D3Q7,
    D3Q15,
    spatial_dim,
    n_velocities,
    halo_width,
    hermite2,
    hermite3
export AbstractVelocitySet,
    VelocitySet,
    D1Q3,
    D1Q5,
    D2Q9,
    D3Q19,
    D3Q27,
    D1Q3_mag,
    D2Q5,
    D2Q9_mag,
    D3Q7,
    D3Q15,
    spatial_dim,
    n_velocities,
    halo_width,
    hermite2,
    hermite3

include("core/Grids.jl")
using .Grids:
    AbstractLBMGrid,
    UniformGrid,
    interior_range,
    interior_ranges,
    cell_coord,
    cell_coords,
    total_size
export AbstractLBMGrid,
    UniformGrid,
    interior_range,
    interior_ranges,
    cell_coord,
    cell_coords,
    total_size

include("core/Distributions.jl")
using .Distributions:
    PopulationBuffer,
    MagneticPopulationBuffer,
    MacroscopicFields,
    StateBundle,
    active_src,
    active_dst,
    allocate_population_buffer,
    allocate_magnetic_buffer,
    allocate_macroscopic_fields,
    allocate_state_bundle
export PopulationBuffer,
    MagneticPopulationBuffer,
    MacroscopicFields,
    StateBundle,
    active_src,
    active_dst,
    allocate_population_buffer,
    allocate_magnetic_buffer,
    allocate_macroscopic_fields,
    allocate_state_bundle

include("core/Workspace.jl")
using .Workspace: StepWorkspace, create_step_workspace
export StepWorkspace, create_step_workspace

include("parallel/DistributedDomain.jl")
using .DistributedDomain:
    CartesianPartition,
    GhostExchange,
    SimulatedCluster,
    SimulatedMPIComm,
    SimulatedMPIRequest,
    compute_process_dims,
    create_ghost_exchange,
    make_simulated_comms,
    run_simulated_ranks,
    comm_rank,
    comm_size,
    local_comm_rank,
    local_comm_size,
    bind_local_gpu!,
    mpi_has_cuda,
    mpi_barrier,
    global_reduce,
    pack_halo_axis!,
    unpack_halo_axis!,
    exchange_halos!,
    exchange_bool_halos!,
    mpi_exchange_axis_begin!,
    mpi_exchange_axis_end!,
    mpi_waitall!
export CartesianPartition,
    GhostExchange,
    SimulatedCluster,
    SimulatedMPIComm,
    SimulatedMPIRequest,
    compute_process_dims,
    create_ghost_exchange,
    make_simulated_comms,
    run_simulated_ranks,
    comm_rank,
    comm_size,
    local_comm_rank,
    local_comm_size,
    bind_local_gpu!,
    mpi_has_cuda,
    mpi_barrier,
    global_reduce,
    pack_halo_axis!,
    unpack_halo_axis!,
    exchange_halos!,
    exchange_bool_halos!,
    mpi_exchange_axis_begin!,
    mpi_exchange_axis_end!,
    mpi_waitall!

include("numerics/Forcing.jl")
using .Forcing:
    AbstractForcing,
    NoForcing,
    ConstantBodyForce,
    AnalyticForcing,
    FieldForcing,
    AbstractForcingScheme,
    GuoForcing,
    EDMForcing,
    AbstractSourceModel,
    NoSource,
    AnalyticSource,
    ExosphereMassLoading,
    has_forcing,
    has_source,
    eval_body_force,
    eval_source,
    guo_raw_term
export AbstractForcing,
    NoForcing,
    ConstantBodyForce,
    AnalyticForcing,
    FieldForcing,
    AbstractForcingScheme,
    GuoForcing,
    EDMForcing,
    AbstractSourceModel,
    NoSource,
    AnalyticSource,
    ExosphereMassLoading,
    has_forcing,
    has_source,
    eval_body_force,
    eval_source,
    guo_raw_term

include("numerics/TurbulenceLES.jl")
using .TurbulenceLES: AbstractTurbulenceModel, NoTurbulenceModel, SmagorinskyLES, effective_tau
export AbstractTurbulenceModel, NoTurbulenceModel, SmagorinskyLES, effective_tau

include("numerics/CompressibleConfig.jl")
using .CompressibleConfig: CompressibleParams
export CompressibleParams

include("kernels/Equilibrium.jl")
using .Equilibrium:
    boris_momentum,
    boris_project,
    boris_velocity,
    compute_energy_flux_and_tensor,
    compute_stress_deviator,
    compute_transverse_flux,
    equilibrium_energy,
    equilibrium_hydro,
    equilibrium_magnetic,
    equilibrium_transverse,
    equilibrium_vectorial,
    hermite3_compressible_equilibrium_term,
    hermite3_equilibrium_term,
    hermite3_hrr_term,
    vectorial_state_and_flux,
    vectorial_total_energy
export boris_momentum,
    boris_project,
    boris_velocity,
    compute_energy_flux_and_tensor,
    compute_stress_deviator,
    compute_transverse_flux,
    equilibrium_energy,
    equilibrium_hydro,
    equilibrium_magnetic,
    equilibrium_transverse,
    equilibrium_vectorial,
    hermite3_compressible_equilibrium_term,
    hermite3_equilibrium_term,
    hermite3_hrr_term,
    vectorial_state_and_flux,
    vectorial_total_energy

include("kernels/Collisions.jl")
using .Collisions:
    AbstractCollisionModel,
    BGKCollision,
    TRTCollision,
    MRTCollision,
    HRRCollision,
    CumulantCollision,
    EntropicCollision,
    needs_grad_u,
    collision_tau,
    mrt_rates,
    collide_cell,
    collide_compressible_cell,
    collide_transverse,
    collide_compressible_transverse,
    collide_magnetic,
    collide_energy
export AbstractCollisionModel,
    BGKCollision,
    TRTCollision,
    MRTCollision,
    HRRCollision,
    CumulantCollision,
    EntropicCollision,
    needs_grad_u,
    collision_tau,
    mrt_rates,
    collide_cell,
    collide_compressible_cell,
    collide_transverse,
    collide_compressible_transverse,
    collide_magnetic,
    collide_energy

include("kernels/Moments.jl")
using .Moments:
    extract_hydro_moments,
    extract_compressible_hydro_moments,
    extract_transverse_moment,
    extract_magnetic_moment,
    extract_energy_moment,
    extract_compressible_primitives,
    diagnose_current_density
export extract_hydro_moments,
    extract_compressible_hydro_moments,
    extract_transverse_moment,
    extract_magnetic_moment,
    extract_energy_moment,
    extract_compressible_primitives,
    diagnose_current_density

include("numerics/NestedRefinement.jl")
using .NestedRefinement:
    NestedBox,
    NestedRefinementConfig,
    NestedLevel,
    NestedPatchGroup,
    num_levels,
    num_patches,
    level_sim,
    finest_level,
    is_level_active,
    rescale_source_2to1
export NestedBox,
    NestedRefinementConfig,
    NestedLevel,
    NestedPatchGroup,
    num_levels,
    num_patches,
    level_sim,
    finest_level,
    is_level_active,
    rescale_source_2to1

include("physics/FieldSplitting.jl")
using .FieldSplitting:
    AbstractBackgroundField,
    NoBackgroundField,
    UniformBackgroundField,
    LineDipole2D,
    DipoleField,
    has_field_splitting,
    evaluate_B0,
    populate_B0!
export AbstractBackgroundField,
    NoBackgroundField,
    UniformBackgroundField,
    LineDipole2D,
    DipoleField,
    has_field_splitting,
    evaluate_B0,
    populate_B0!

include("numerics/LatticeGLM.jl")
using .LatticeGLM:
    extract_magnetic_glm_moment,
    equilibrium_magnetic_glm,
    collide_magnetic_glm,
    divergence_B_l2
export extract_magnetic_glm_moment,
    equilibrium_magnetic_glm,
    collide_magnetic_glm,
    divergence_B_l2

include("physics/Boundaries.jl")
using .Boundaries:
    AbstractDomainBC,
    PeriodicBoundary,
    InternalRankBoundary,
    BounceBackBoundary,
    ThermalWallBoundary,
    FreeSlipBoundary,
    RegularizedInflowBoundary,
    RegularizedOutflowBoundary,
    SupersonicInflowBoundary,
    ExtrapolationOutflowBoundary,
    InsulatingWallBoundary,
    PrescribedBWallBoundary,
    ConductingWallBoundary,
    DomainBoundaries,
    materialize_bcs,
    update_inflow_bcs!,
    apply_population_bcs!,
    apply_compressible_population_bcs!,
    apply_transverse_bcs!,
    apply_magnetic_bcs!,
    apply_energy_bcs!,
    apply_velocity_bcs!,
    apply_compressible_macro_bcs!,
    apply_vectorial_hydro_bcs!
export AbstractDomainBC,
    PeriodicBoundary,
    InternalRankBoundary,
    BounceBackBoundary,
    ThermalWallBoundary,
    FreeSlipBoundary,
    RegularizedInflowBoundary,
    RegularizedOutflowBoundary,
    SupersonicInflowBoundary,
    ExtrapolationOutflowBoundary,
    InsulatingWallBoundary,
    PrescribedBWallBoundary,
    ConductingWallBoundary,
    DomainBoundaries,
    materialize_bcs,
    update_inflow_bcs!,
    apply_population_bcs!,
    apply_compressible_population_bcs!,
    apply_transverse_bcs!,
    apply_magnetic_bcs!,
    apply_energy_bcs!,
    apply_velocity_bcs!,
    apply_compressible_macro_bcs!,
    apply_vectorial_hydro_bcs!

include("physics/Obstacles.jl")
using .Obstacles:
    AbstractObstacle,
    BoxObstacle,
    CompositeObstacle,
    CustomSDFObstacle,
    CylinderObstacle,
    EllipsoidObstacle,
    MaskObstacle,
    SphereObstacle,
    UnionObstacle,
    is_solid,
    obstacle_hydro_bc,
    obstacle_magnetic_bc,
    obstacle_normal,
    obstacle_temperature,
    obstacle_velocity,
    signed_distance
export AbstractObstacle,
    BoxObstacle,
    CompositeObstacle,
    CustomSDFObstacle,
    CylinderObstacle,
    EllipsoidObstacle,
    MaskObstacle,
    SphereObstacle,
    UnionObstacle,
    is_solid,
    obstacle_hydro_bc,
    obstacle_magnetic_bc,
    obstacle_normal,
    obstacle_temperature,
    obstacle_velocity,
    signed_distance

include("physics/Bouzidi.jl")
using .Bouzidi:
    BoundaryLinkList,
    ObstacleBundle,
    SolidBoundaryMap,
    apply_obstacle_energy_bcs!,
    apply_obstacle_macro_bcs!,
    apply_obstacle_magnetic_bcs!,
    apply_obstacle_pop_bcs!,
    apply_obstacle_transverse_bcs!,
    apply_obstacle_vectorial_bcs!,
    build_boundary_links,
    build_obstacle_bundle,
    compute_obstacle_force,
    compute_obstacle_torque
export BoundaryLinkList,
    ObstacleBundle,
    SolidBoundaryMap,
    apply_obstacle_energy_bcs!,
    apply_obstacle_macro_bcs!,
    apply_obstacle_magnetic_bcs!,
    apply_obstacle_pop_bcs!,
    apply_obstacle_transverse_bcs!,
    apply_obstacle_vectorial_bcs!,
    build_boundary_links,
    build_obstacle_bundle,
    compute_obstacle_force,
    compute_obstacle_torque

include("physics/Ionosphere.jl")
using .Ionosphere:
    AbstractConductanceModel,
    UniformConductance,
    SolarEUVConductance,
    MoenBrekkeEUVConductance,
    AuroralConductance,
    CustomConductance,
    IonosphereConfig,
    IonosphereSolver,
    IonosphereCoupler,
    build_ionosphere_coupler,
    update_ionosphere!,
    solve_ionosphere!,
    reset_ionosphere!,
    ionosphere_field_view,
    eval_ionosphere_E,
    eval_ionosphere_u_exb,
    cross_polar_cap_potential
export AbstractConductanceModel,
    UniformConductance,
    SolarEUVConductance,
    MoenBrekkeEUVConductance,
    AuroralConductance,
    CustomConductance,
    IonosphereConfig,
    IonosphereSolver,
    IonosphereCoupler,
    build_ionosphere_coupler,
    update_ionosphere!,
    solve_ionosphere!,
    reset_ionosphere!,
    ionosphere_field_view,
    eval_ionosphere_E,
    eval_ionosphere_u_exb,
    cross_polar_cap_potential

include("numerics/CubicDefect.jl")
using .CubicDefect: delta_Q_diag, compute_cubic_defect_tensor
export delta_Q_diag, compute_cubic_defect_tensor

include("numerics/ShockSensor.jl")
using .ShockSensor: evaluate_shock_sensor, evaluate_filter_weight
export evaluate_shock_sensor, evaluate_filter_weight

include("kernels/KernelsHydroCPU.jl")
include("kernels/KernelsHydroKA.jl")
include("kernels/KernelsMHDCPU.jl")
include("kernels/KernelsMHDKA.jl")
include("kernels/KernelsCompressible.jl")
include("kernels/KernelsVectorial.jl")

include("simulation/Simulation.jl")
using .SimulationModule:
    DistributedSimContext,
    Simulation,
    init_fields!,
    step!,
    run_simulation!,
    total_magnetic_field,
    reset_timer!,
    print_timer
export DistributedSimContext,
    Simulation,
    init_fields!,
    step!,
    run_simulation!,
    total_magnetic_field,
    reset_timer!,
    print_timer

include("simulation/Diagnostics.jl")
using .Diagnostics:
    compute_total_mass,
    compute_total_momentum,
    compute_kinetic_energy,
    compute_magnetic_energy,
    compute_internal_energy,
    compute_total_energy,
    compute_divergence_B,
    compute_current_density_field,
    compute_reconnection_rate
export compute_total_mass,
    compute_total_momentum,
    compute_kinetic_energy,
    compute_magnetic_energy,
    compute_internal_energy,
    compute_total_energy,
    compute_divergence_B,
    compute_current_density_field,
    compute_reconnection_rate

include("simulation/IO.jl")
using .SimulationIO:
    VTKFieldData,
    save_checkpoint,
    load_checkpoint,
    write_vtk_fields,
    load_vtk_fields
export VTKFieldData,
    save_checkpoint,
    load_checkpoint,
    write_vtk_fields,
    load_vtk_fields

include("simulation/Callbacks.jl")
using .Callbacks:
    AbstractCallback,
    SummaryCallback,
    ConservationCallback,
    DivergenceBCallback,
    ObstacleForceCallback,
    VTKCallback,
    CheckpointCallback
export AbstractCallback,
    SummaryCallback,
    ConservationCallback,
    DivergenceBCallback,
    ObstacleForceCallback,
    VTKCallback,
    CheckpointCallback

include("simulation/PrecompileWorkload.jl")

end # module LingXiaoLBM
