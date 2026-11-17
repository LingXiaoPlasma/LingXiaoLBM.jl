module LBM

include("core/TimerUtils.jl")
using .TimerUtils: @optional_timeit
export @optional_timeit

include("core/BackendServices.jl")
using .BackendServices:
    device_workspace, pinned_buffer, stage_to_host!, device_synchronize, device_kind
export device_workspace, pinned_buffer, stage_to_host!, device_synchronize, device_kind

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

end # module LBM
