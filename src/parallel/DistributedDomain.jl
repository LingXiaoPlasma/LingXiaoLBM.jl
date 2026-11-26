module DistributedDomain

using LingXiaoCompute.DistributedDomain:
    CartesianPartition,
    SimulatedCluster,
    SimulatedMPIComm,
    SimulatedMPIRequest,
    SlabGhostExchange,
    comm_rank,
    comm_size,
    comm_split,
    compute_process_dims,
    create_ghost_exchange,
    exchange_bool_halos!,
    exchange_halos!,
    global_reduce,
    global_reduce!,
    make_simulated_comms,
    mpi_barrier,
    mpi_exchange_axis_begin!,
    mpi_exchange_axis_end!,
    mpi_has_cuda,
    mpi_p2p_exchange!,
    mpi_waitall!,
    pack_halo_axis!,
    run_simulated_ranks,
    unpack_halo_axis!

"""
    GhostExchange{D, FT, HostBuf, DevBuf, MReq}

Alias for [`LingXiaoCompute.DistributedDomain.SlabGhostExchange`](@ref) representing
slab ghost halo staging buffers for Plimpton coordinate-sweep exchanges.
"""
const GhostExchange = SlabGhostExchange
const _INTERNAL_REEXPORTS = (comm_split,)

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
    mpi_has_cuda,
    mpi_barrier,
    global_reduce,
    global_reduce!,
    pack_halo_axis!,
    unpack_halo_axis!,
    exchange_halos!,
    exchange_bool_halos!,
    mpi_exchange_axis_begin!,
    mpi_exchange_axis_end!,
    mpi_p2p_exchange!,
    mpi_waitall!

end # module DistributedDomain
