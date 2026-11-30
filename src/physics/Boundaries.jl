module Boundaries

using Adapt: Adapt, @adapt_structure
using KernelAbstractions: @Const, @index, @kernel, CPU, KernelAbstractions
using StaticArrays: SMatrix, SVector
using ..BackendServices: _launch_ka, _launch_ka_wg, _sync_cpu_ka!
using ..CompressibleConfig: CompressibleParams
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
    vectorial_state_and_flux,
    vectorial_total_energy
using ..Grids: UniformGrid, cell_coord
using ..LatticeGLM: equilibrium_magnetic_glm
using ..Lattices: VelocitySet, _gpu_lat, hermite2
using ..TimerUtils: @_cpu_batch, @_fma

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
    apply_magnetic_field_bcs!,
    apply_compressible_macro_bcs!,
    apply_vectorial_hydro_bcs!

include("boundaries/types.jl")
include("boundaries/periodic.jl")
include("boundaries/isothermal_pop.jl")
include("boundaries/macro_fields.jl")
include("boundaries/transverse.jl")
include("boundaries/magnetic.jl")
include("boundaries/compressible.jl")
include("boundaries/supersonic_outflow.jl")
include("boundaries/vectorial.jl")
include("boundaries/time_varying_inflow.jl")

end # module Boundaries
