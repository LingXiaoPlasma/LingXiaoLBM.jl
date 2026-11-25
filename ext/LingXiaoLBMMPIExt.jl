module LingXiaoLBMMPIExt

using MPI: MPI
using StaticArrays: SVector
using LingXiaoLBM.DistributedDomain: CartesianPartition, GhostExchange
import LingXiaoLBM.DistributedDomain:
    comm_rank,
    comm_size,
    comm_split,
    global_reduce,
    global_reduce!,
    mpi_barrier,
    mpi_exchange_axis_begin!,
    mpi_exchange_axis_end!,
    mpi_has_cuda,
    mpi_p2p_exchange!,
    mpi_waitall!

comm_rank(comm::MPI.Comm) = Int(MPI.Comm_rank(comm))
comm_size(comm::MPI.Comm) = Int(MPI.Comm_size(comm))
mpi_barrier(comm::MPI.Comm) = (MPI.Barrier(comm); nothing)
mpi_has_cuda(::MPI.Comm) = MPI.has_cuda()

function comm_split(comm::MPI.Comm, color::Int, key::Int)
    sub = MPI.Comm_split(comm, color < 0 ? nothing : Cint(color), Cint(key))
    return sub == MPI.COMM_NULL ? nothing : sub
end

global_reduce(value::Real, op, comm::MPI.Comm) = MPI.Allreduce(value, op, comm)

function global_reduce(value::SVector{C, FT}, op, comm::MPI.Comm) where {C, FT <: Real}
    buf = Vector{FT}(undef, C)
    @inbounds for c in 1:C
        buf[c] = value[c]
    end
    MPI.Allreduce!(buf, op, comm)
    return SVector{C, FT}(ntuple(c -> @inbounds(buf[c]), Val(C)))
end

function global_reduce!(buf::Array{FT}, op, comm::MPI.Comm) where {FT <: Real}
    MPI.Allreduce!(buf, op, comm)
    return buf
end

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
        rbuf = MPI.Buffer(r_lo, n_c, dt)
        sbuf = MPI.Buffer(s_lo, n_c, dt)
        MPI.Irecv!(rbuf, lo_peer, tag_base + f_hi, comm, mreqs[1])
        MPI.Isend(sbuf, lo_peer, tag_base + f_lo, comm, mreqs[2])
    end
    if hi_peer >= 0
        r_hi = ex.gpu_aware ? ex.dev_recv_hi[d] : ex.recv_hi[d]
        s_hi = ex.gpu_aware ? ex.dev_send_hi[d] : ex.send_hi[d]
        rbuf = MPI.Buffer(r_hi, n_c, dt)
        sbuf = MPI.Buffer(s_hi, n_c, dt)
        MPI.Irecv!(rbuf, hi_peer, tag_base + f_lo, comm, mreqs[3])
        MPI.Isend(sbuf, hi_peer, tag_base + f_hi, comm, mreqs[4])
    end
    return mreqs
end

function mpi_waitall!(mreqs::MPI.MultiRequest)
    MPI.Waitall(mreqs)
    return nothing
end

function mpi_waitall!(requests::Vector{MPI.Request})
    isempty(requests) || MPI.Waitall(requests)
    return nothing
end

function mpi_exchange_axis_end!(
        ::GhostExchange, ::Int, ::Int, ::MPI.Comm, requests::Union{MPI.MultiRequest, Vector{MPI.Request}}
    )
    mpi_waitall!(requests)
    return nothing
end

function mpi_p2p_exchange!(
        send_peers::Vector{Int},
        send_bufs::Vector{Vector{FT}},
        send_counts::Vector{Int},
        recv_peers::Vector{Int},
        recv_bufs::Vector{Vector{FT}},
        recv_counts::Vector{Int},
        comm::MPI.Comm;
        tag::Int = 700,
    ) where {FT <: AbstractFloat}
    my_r = comm_rank(comm)
    dt = MPI.Datatype(FT)
    n_rem = 0
    for i in eachindex(send_peers)
        (send_counts[i] > 0 && send_peers[i] != my_r) && (n_rem += 1)
    end
    for j in eachindex(recv_peers)
        (recv_counts[j] > 0 && recv_peers[j] != my_r) && (n_rem += 1)
    end
    mreqs = n_rem > 0 ? MPI.MultiRequest(n_rem) : nothing
    slot = 0
    for j in eachindex(recv_peers)
        p = recv_peers[j]
        n = recv_counts[j]
        (n == 0 || p == my_r) && continue
        slot += 1
        MPI.Irecv!(MPI.Buffer(recv_bufs[j], Cint(n), dt), p, tag, comm, mreqs[slot])
    end
    self_j = 0
    for i in eachindex(send_peers)
        p = send_peers[i]
        n = send_counts[i]
        n == 0 && continue
        if p == my_r
            while true
                self_j += 1
                if recv_peers[self_j] == my_r && recv_counts[self_j] > 0
                    copyto!(recv_bufs[self_j], 1, send_bufs[i], 1, n)
                    break
                end
            end
        else
            slot += 1
            MPI.Isend(MPI.Buffer(send_bufs[i], Cint(n), dt), p, tag, comm, mreqs[slot])
        end
    end
    mreqs !== nothing && MPI.Waitall(mreqs)
    return nothing
end

end # module LingXiaoLBMMPIExt
