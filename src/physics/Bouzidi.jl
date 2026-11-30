module Bouzidi

using Adapt: Adapt
using KernelAbstractions: KernelAbstractions, @Const, @index, @kernel
using StaticArrays: SVector
using ..BackendServices: _launch_ka, _sync_cpu_ka!
using ..CompressibleConfig: CompressibleParams
using ..DistributedDomain: exchange_halos!, global_reduce
using ..Distributions: StateBundle
using ..Equilibrium:
    compute_energy_flux_and_tensor,
    equilibrium_energy,
    equilibrium_vectorial,
    vectorial_state_and_flux,
    vectorial_total_energy
using ..FieldSplitting: AbstractBackgroundField, evaluate_B0, has_field_splitting
using ..Grids: UniformGrid, interior_ranges
using ..Lattices: VelocitySet, _gpu_lat
using ..Obstacles:
    AbstractObstacle,
    UnionObstacle,
    obstacle_hydro_bc,
    obstacle_magnetic_bc,
    obstacle_normal,
    obstacle_temperature,
    obstacle_velocity,
    signed_distance
using ..TimerUtils: @_cpu_batch, @_fma

export BoundaryLinkList,
    SolidBoundaryMap,
    ObstacleBundle,
    build_boundary_links,
    build_obstacle_bundle,
    apply_obstacle_pop_bcs!,
    apply_obstacle_transverse_bcs!,
    apply_obstacle_energy_bcs!,
    apply_obstacle_magnetic_bcs!,
    apply_obstacle_macro_bcs!,
    apply_obstacle_vectorial_bcs!,
    compute_obstacle_force,
    compute_obstacle_torque

include("bouzidi/types_and_build.jl")
include("bouzidi/pop_and_mhd_bcs.jl")
include("bouzidi/vectorial_and_macro_bcs.jl")
include("bouzidi/forces.jl")

end # module Bouzidi
