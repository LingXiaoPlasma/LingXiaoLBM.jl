module NestedRefinement

using Atomix: Atomix
using KernelAbstractions: @Const, @index, @kernel, CPU, KernelAbstractions, get_backend
using StaticArrays: SMatrix, SVector
using ..BackendServices: _launch_ka, _sync_cpu_ka!
using ..Collisions:
    BGKCollision,
    CumulantCollision,
    EntropicCollision,
    HRRCollision,
    MRTCollision,
    TRTCollision,
    collision_tau
using ..DistributedDomain: exchange_halos!, global_reduce!, mpi_p2p_exchange!
using ..Distributions:
    MacroscopicFields,
    PopulationBuffer,
    active_dst,
    active_src
using ..Equilibrium: boris_project, equilibrium_hydro
using ..Forcing:
    AnalyticForcing,
    AnalyticSource,
    ConstantBodyForce,
    ExosphereMassLoading,
    FieldForcing,
    NoForcing,
    NoSource,
    eval_body_force,
    guo_raw_term,
    has_forcing
using ..Grids: UniformGrid
using ..Lattices: VelocitySet, _gpu_lat
using ..TimerUtils: @_cpu_batch

export NestedBox,
    NestedRefinementConfig,
    NestedLevel,
    NestedPatchGroup,
    resolve_nested_ranges,
    validate_sibling_ranges,
    rescale_collision_2to1,
    rescale_forcing_2to1,
    rescale_source_2to1,
    prolongate_ghost_halo!,
    restrict_to_coarse!,
    num_levels,
    num_patches,
    level_sim,
    finest_level,
    is_level_active

include("nested_refinement/types.jl")
include("nested_refinement/prolongation.jl")
include("nested_refinement/restriction.jl")
include("nested_refinement/reflux.jl")
include("nested_refinement/repartition.jl")

end # module NestedRefinement
