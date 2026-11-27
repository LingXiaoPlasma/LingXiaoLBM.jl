module LingXiaoLBMMPIExt

using MPI: MPI
using LingXiaoBase: mpi_waitall!
using LingXiaoLBM.DistributedDomain: CartesianPartition, GhostExchange
import LingXiaoLBM.DistributedDomain:
    mpi_exchange_axis_begin!,
    mpi_exchange_axis_end!

@inline function _get_mreqs(ex::GhostExchange)::MPI.MultiRequest
    r = ex.mpi_reqs[]
    if r isa MPI.MultiRequest
        return r
    end
    mr = MPI.MultiRequest(4)
    ex.mpi_reqs[] = mr
    return mr
end

function mpi_exchange_axis_begin!(
        ex::GhostExchange{D, FT},
        d::Int,
        n_elem::Int,
        partition::CartesianPartition{D},
        comm::MPI.Comm;
        tag_base::Int = 400,
    ) where {D, FT}
    mreqs = _get_mreqs(ex)
    lo_peer = partition.neighbors[2 * d - 1]
    hi_peer = partition.neighbors[2 * d]
    f_lo = 2 * d - 1
    f_hi = 2 * d
    dt = MPI.Datatype(FT)
    n_c = Cint(n_elem)

    if lo_peer >= 0
        r_lo = ex.gpu_aware ? ex.dev_recv_lo[d] : ex.recv_lo[d]
        s_lo = ex.gpu_aware ? ex.dev_send_lo[d] : ex.send_lo[d]
        MPI.Irecv!(MPI.Buffer(r_lo, n_c, dt), lo_peer, tag_base + f_hi, comm, mreqs[1])
        MPI.Isend(MPI.Buffer(s_lo, n_c, dt), lo_peer, tag_base + f_lo, comm, mreqs[2])
    end
    if hi_peer >= 0
        r_hi = ex.gpu_aware ? ex.dev_recv_hi[d] : ex.recv_hi[d]
        s_hi = ex.gpu_aware ? ex.dev_send_hi[d] : ex.send_hi[d]
        MPI.Irecv!(MPI.Buffer(r_hi, n_c, dt), hi_peer, tag_base + f_lo, comm, mreqs[3])
        MPI.Isend(MPI.Buffer(s_hi, n_c, dt), hi_peer, tag_base + f_hi, comm, mreqs[4])
    end
    return mreqs
end

function mpi_exchange_axis_end!(
        ::GhostExchange, ::Int, ::Int, ::MPI.Comm, requests::Union{MPI.MultiRequest, Vector{MPI.Request}}
    )
    mpi_waitall!(requests)
    return nothing
end

end # module LingXiaoLBMMPIExt
