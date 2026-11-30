module KernelsCompressible

using Atomix: Atomix
using KernelAbstractions: @Const, @index, @kernel, CPU
using StaticArrays: SMatrix, SVector
using ..BackendServices: _launch_ka, _sync_cpu_ka!
using ..Collisions:
    AbstractCollisionModel,
    MRTCollision,
    _grad_u_trace,
    collide_compressible_cell,
    collide_compressible_transverse,
    collide_energy,
    collide_magnetic
using ..CompressibleConfig: CompressibleParams
using ..CubicDefect: _shift_axis_ci, compute_cubic_defect_tensor
using ..Equilibrium:
    compute_energy_flux_and_tensor,
    compute_hall_drift,
    compute_hall_poynting_flux,
    compute_stress_deviator,
    compute_transverse_flux,
    equilibrium_energy,
    equilibrium_hydro,
    hermite3_compressible_equilibrium_term,
    hermite3_hrr_term
using ..Forcing:
    AbstractForcing,
    _forcing_array,
    _forcing_proxy,
    _reconstruct_forcing,
    _resolve_force,
    guo_raw_term,
    has_forcing
using ..ShockSensor: evaluate_filter_weight, evaluate_shock_sensor
using ..Grids: UniformGrid, interior_range
using ..KernelsHydroCPU:
    _fd_grad_u,
    _read_at,
    _read_pop,
    _read_scalar,
    _read_vec,
    _write_pop!,
    _write_scalar!,
    _write_vec!
using ..KernelsMHDCPU:
    _read_mag,
    _write_mag!
using ..LatticeGLM: collide_magnetic_glm, extract_magnetic_glm_moment
using ..Lattices: VelocitySet, _gpu_lat
using ..Moments:
    extract_compressible_hydro_moments,
    extract_compressible_primitives,
    extract_energy_moment,
    extract_magnetic_moment,
    extract_transverse_moment
using ..TimerUtils: @_cpu_batch, @_fma, _fast_sqrt
using ..TurbulenceLES: AbstractTurbulenceModel, NoTurbulenceModel, SmagorinskyLES

export _pull_pop_shifted,
    _pull_mag_shifted,
    _fd_grad_scalar,
    compressible_pull_moments_cpu!,
    compressible_pull_moments_ka!,
    compressible_collide_cpu!,
    compressible_collide_ka!,
    compressible_stabilize_cpu!,
    compressible_stabilize_ka!,
    compressible_filter_cpu!,
    compressible_filter_ka!

include("compressible/cell_ops.jl")
include("compressible/cpu_drivers.jl")
include("compressible/stabilize_filter.jl")
include("compressible/ka_drivers.jl")

end # module KernelsCompressible
