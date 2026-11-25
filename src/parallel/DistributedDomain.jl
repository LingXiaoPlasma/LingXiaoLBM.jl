module DistributedDomain

using KernelAbstractions: @Const, @index, @kernel, CPU, KernelAbstractions, synchronize
using ..Grids: UniformGrid
using ..TimerUtils: @_cpu_batch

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

# ------------------------------------------------------------------------------
# Process grid factorization & Cartesian domain partition
# ------------------------------------------------------------------------------
function _split_range_1d(n_global::Int, p::Int, coord::Int)
    base = n_global ÷ p
    rem = n_global % p
    len = coord < rem ? (base + 1) : base
    start = coord < rem ? (coord * (base + 1) + 1) : (rem * (base + 1) + (coord - rem) * base + 1)
    return start:(start + len - 1)
end

"""
    compute_process_dims(n_ranks::Integer, dim::Integer, global_N = nothing) -> NTuple{D, Int}

Factor `n_ranks` into an automatic balanced Cartesian processor grid `Px × [Py × [Pz]]`
for spatial dimension `dim ∈ {1, 2, 3}`, minimizing inter-rank halo surface area (when
`global_N` is given) and aspect imbalance (`Px >= Py >= Pz`).
"""
function compute_process_dims(n_ranks::Integer, dim::Integer, global_N = nothing)
    nr = Int(n_ranks)
    D = Int(dim)
    nr >= 1 || throw(ArgumentError("n_ranks must be >= 1, got $n_ranks"))
    1 <= D <= 3 || throw(ArgumentError("dim must be 1, 2, or 3, got $dim"))
    if global_N !== nothing && length(global_N) != D
        throw(ArgumentError("global_N must have length $D, got $(length(global_N))"))
    end
    D == 1 && return (nr,)

    best_score = (typemax(Int), typemax(Int), typemax(Int), typemax(Int))
    best_dims = ntuple(d -> d == 1 ? nr : 1, D)

    if D == 2
        for px in 1:nr
            nr % px == 0 || continue
            py = nr ÷ px
            feas = global_N === nothing || (px <= Int(global_N[1]) && py <= Int(global_N[2])) ? 0 : 1
            surf = if global_N === nothing
                0
            else
                lx = Int(global_N[1]) ÷ px
                ly = Int(global_N[2]) ÷ py
                (px > 1 ? ly : 0) + (py > 1 ? lx : 0)
            end
            imbal = (px - py)^2
            order_pen = px >= py ? 0 : 1
            score = (feas, surf, imbal, order_pen)
            if score < best_score
                best_score = score
                best_dims = (px, py)
            end
        end
        return best_dims
    else
        for px in 1:nr
            nr % px == 0 || continue
            rem_yz = nr ÷ px
            for py in 1:rem_yz
                rem_yz % py == 0 || continue
                pz = rem_yz ÷ py
                feas = if global_N === nothing
                    0
                else
                    (px <= Int(global_N[1]) && py <= Int(global_N[2]) && pz <= Int(global_N[3])) ? 0 : 1
                end
                surf = if global_N === nothing
                    0
                else
                    lx = Int(global_N[1]) ÷ px
                    ly = Int(global_N[2]) ÷ py
                    lz = Int(global_N[3]) ÷ pz
                    (px > 1 ? ly * lz : 0) + (py > 1 ? lx * lz : 0) + (pz > 1 ? lx * ly : 0)
                end
                imbal = (px - py)^2 + (py - pz)^2 + (px - pz)^2
                order_pen = (px >= py ? 0 : 1) + (py >= pz ? 0 : 1)
                score = (feas, surf, imbal, order_pen)
                if score < best_score
                    best_score = score
                    best_dims = (px, py, pz)
                end
            end
        end
        return best_dims
    end
end

"""
    CartesianPartition{D, FT <: AbstractFloat}

Distributed Cartesian subdomain decomposition of a `D`-dimensional uniform LBM grid across
`procs::NTuple{D, Int}` ranks, with 6-slot `(x-, x+, y-, y+, z-, z+)` neighbor table
(`-1` for non-periodic physical boundaries) and an exact-`dx` local `UniformGrid{D, FT}`.
"""
struct CartesianPartition{D, FT <: AbstractFloat}
    rank::Int
    n_ranks::Int
    procs::NTuple{D, Int}
    coords::NTuple{D, Int}
    global_N::NTuple{D, Int}
    local_N::NTuple{D, Int}
    global_ranges::NTuple{D, UnitRange{Int}}
    index_offset::NTuple{D, Int}
    global_origin::NTuple{D, FT}
    global_bounds::NTuple{D, Tuple{FT, FT}}
    periodic::NTuple{D, Bool}
    neighbors::NTuple{6, Int}
    local_grid::UniformGrid{D, FT}
end

function CartesianPartition(
        rank::Integer,
        procs_or_nranks::Union{Integer, NTuple{D, Integer}},
        global_N::NTuple{D, Integer};
        halo::Integer = 1,
        origin::Union{Nothing, NTuple{D, Real}} = nothing,
        bounds::Union{Nothing, NTuple{D, Tuple{Real, Real}}} = nothing,
        dx::Union{Nothing, Real} = nothing,
        periodic::NTuple{D, Bool} = ntuple(_ -> true, Val(D)),
        local_ranges::Union{Nothing, NTuple{D, UnitRange{Int}}} = nothing,
        FT::Type{<:AbstractFloat} = Float64,
    ) where {D}
    1 <= D <= 3 || throw(ArgumentError("Spatial dimension D must be 1, 2, or 3, got $D"))
    procs = procs_or_nranks isa Integer ?
        NTuple{D, Int}(compute_process_dims(procs_or_nranks, D, global_N)) :
        NTuple{D, Int}(Int.(procs_or_nranks))
    all(>=(1), procs) || throw(ArgumentError("All process counts must be >= 1, got $procs"))
    nr = prod(procs)
    rk = Int(rank)
    0 <= rk < nr || throw(ArgumentError("rank=$rk out of valid range 0:$(nr - 1)"))

    gN = NTuple{D, Int}(Int.(global_N))
    h = Int(halo)
    g_grid = UniformGrid(gN; halo = h, origin = origin, bounds = bounds, dx = dx, FT = FT)

    coords = if D == 1
        (rk,)
    elseif D == 2
        (rk % procs[1], rk ÷ procs[1])
    else
        (rk % procs[1], (rk ÷ procs[1]) % procs[2], rk ÷ (procs[1] * procs[2]))
    end

    g_ranges = local_ranges === nothing ?
        ntuple(d -> _split_range_1d(gN[d], procs[d], coords[d]), Val(D)) :
        local_ranges
    locN = ntuple(d -> length(g_ranges[d]), Val(D))
    for d in 1:D
        r_d = g_ranges[d]
        (locN[d] >= 1 && first(r_d) >= 1 && last(r_d) <= gN[d]) || throw(
            ArgumentError(
                "local_ranges[$d]=$r_d must be non-empty and within 1:$(gN[d])",
            ),
        )
        if procs[d] > 1 && locN[d] < h
            throw(
                ArgumentError(
                    "Local subdomain size N_loc[$d]=$(locN[d]) along split axis $d must be >= halo=$h",
                ),
            )
        end
    end
    idx_off = ntuple(d -> first(g_ranges[d]) - 1, Val(D))

    loc_orig = ntuple(d -> g_grid.origin[d] + FT(idx_off[d]) * g_grid.dx, Val(D))
    loc_bnds = ntuple(d -> (loc_orig[d], loc_orig[d] + FT(locN[d]) * g_grid.dx), Val(D))
    loc_grid = UniformGrid(locN; halo = h, origin = loc_orig, bounds = loc_bnds, dx = g_grid.dx, FT = FT)

    rank_of = (c1, c2, c3) -> c1 + (D >= 2 ? procs[1] * c2 : 0) + (D == 3 ? procs[1] * procs[2] * c3 : 0)
    nbrs = ntuple(6) do f
        d = (f + 1) ÷ 2
        d <= D || return -1
        is_lo = isodd(f)
        cd = coords[d]
        pd = procs[d]
        nc = if is_lo
            cd == 0 ? (periodic[d] ? pd - 1 : -1) : (cd - 1)
        else
            cd == pd - 1 ? (periodic[d] ? 0 : -1) : (cd + 1)
        end
        nc < 0 && return -1
        c1 = d == 1 ? nc : coords[1]
        c2 = D >= 2 ? (d == 2 ? nc : coords[2]) : 0
        c3 = D == 3 ? (d == 3 ? nc : coords[3]) : 0
        rank_of(c1, c2, c3)
    end

    return CartesianPartition{D, FT}(
        rk,
        nr,
        procs,
        coords,
        gN,
        locN,
        g_ranges,
        idx_off,
        g_grid.origin,
        g_grid.bounds,
        periodic,
        nbrs,
        loc_grid,
    )
end

# ------------------------------------------------------------------------------
# Generic MPI communicator stubs & deterministic SimulatedMPIComm harness
# ------------------------------------------------------------------------------
"""
    comm_rank(comm) -> Int

Zero-based rank index within `comm` (`0` when `comm === nothing`).
"""
comm_rank(::Nothing) = 0

"""
    comm_size(comm) -> Int

Total rank count within `comm` (`1` when `comm === nothing`).
"""
comm_size(::Nothing) = 1

"""
    mpi_has_cuda(comm) -> Bool

Return `true` when `comm` is backed by a CUDA-aware MPI library (`MPI.has_cuda()` under
`LingXiaoLBMMPIExt`), and `false` for serial (`nothing`), `SimulatedMPIComm`, or host-only MPI.
"""
mpi_has_cuda(::Any) = false

"""
    mpi_barrier(comm)

Collectively synchronize all ranks in `comm` (no-op when `comm === nothing`).
"""
mpi_barrier(::Nothing) = nothing

"""
    global_reduce(value, [op = +, ] comm)

Reduce scalar or `SVector` diagnostic `value` across all ranks in `comm`.
Returns `value` unchanged when `comm === nothing` or single-rank.
"""
@inline global_reduce(value, ::Any, ::Nothing) = value
@inline global_reduce(value, comm) = global_reduce(value, +, comm)

"""
    global_reduce!(buf::Array{FT}, op, comm) -> buf

In-place elementwise global reduction across all MPI ranks (`MPI.Allreduce!` under
`LingXiaoLBMMPIExt`, deterministic in-process reduction under `SimulatedMPIComm`, and a zero-cost
no-op when `comm === nothing`).
"""
@inline global_reduce!(buf::Array, ::Any, ::Nothing) = buf
@inline global_reduce!(buf::Array, comm) = global_reduce!(buf, +, comm)

"""
    mpi_exchange_axis_begin!(ex, buf, n_comp::Int, axis::Int, comm)

Initiate asynchronous halo exchange along spatial `axis` for buffer `buf` with `n_comp`
vector/population components, returning an opaque waitable request handle. Executed inside
the Plimpton coordinate-sweep step via `LingXiaoLBMMPIExt` or `SimulatedMPIComm`.
"""
function mpi_exchange_axis_begin! end

"""
    mpi_exchange_axis_end!(ex, buf, n_comp::Int, axis::Int, comm, reqs)

Wait on `reqs` and unpack received ghost slices along spatial `axis` into buffer `buf`.
"""
function mpi_exchange_axis_end! end

"""
    mpi_waitall!(reqs, comm)

Wait until all communication handles in `reqs` complete on communicator `comm`.
"""
function mpi_waitall! end

"""
    mpi_p2p_exchange!(send_peers, send_bufs, send_counts, recv_peers, recv_bufs, recv_counts, comm; tag=700)

Execute a general non-blocking point-to-point vector exchange between arbitrary rank pairs
in `comm` (handling local self-transfers via direct `copyto!`). Used by repartitioned
coarse–fine nested load-balancing transfers.
"""
function mpi_p2p_exchange! end

"""
    comm_split(comm, color::Int, key::Int)

Split communicator `comm` into disjoint sub-communicators grouped by non-negative `color`
(ordered by `key`). Ranks passing `color < 0` receive `nothing` (mirroring `MPI_UNDEFINED`).
"""
function comm_split end

"""
    SimulatedCluster

Concretely typed in-process channel fabric backing `SimulatedMPIComm` across `n_ranks`
tasks for deterministic lockstep Plimpton halo exchanges, barriers, and reductions.
"""
struct SimulatedCluster
    n_ranks::Int
    p2p::Array{Channel{Vector{UInt8}}, 3}
    p2p_gen::Matrix{Channel{Vector{UInt8}}}
    reduce_in::Vector{Channel{Vector{UInt8}}}
    reduce_out::Vector{Channel{Vector{UInt8}}}
    barrier_in::Vector{Channel{Nothing}}
    barrier_out::Vector{Channel{Nothing}}
    split_in::Vector{Channel{Tuple{Int, Int, Int}}}
    split_out::Vector{Channel{Any}}
end

function SimulatedCluster(n_ranks::Integer)
    nr = Int(n_ranks)
    nr >= 1 || throw(ArgumentError("n_ranks must be >= 1, got $n_ranks"))
    p2p = [Channel{Vector{UInt8}}(64) for _ in 1:nr, _ in 1:nr, _ in 1:6]
    p2p_gen = [Channel{Vector{UInt8}}(64) for _ in 1:nr, _ in 1:nr]
    reduce_in = [Channel{Vector{UInt8}}(64) for _ in 1:nr]
    reduce_out = [Channel{Vector{UInt8}}(64) for _ in 1:nr]
    barrier_in = [Channel{Nothing}(64) for _ in 1:nr]
    barrier_out = [Channel{Nothing}(64) for _ in 1:nr]
    split_in = [Channel{Tuple{Int, Int, Int}}(64) for _ in 1:nr]
    split_out = [Channel{Any}(64) for _ in 1:nr]
    return SimulatedCluster(nr, p2p, p2p_gen, reduce_in, reduce_out, barrier_in, barrier_out, split_in, split_out)
end

"""
    SimulatedMPIComm(rank, size[, cluster])

In-process deterministic communicator supporting `exchange_halos!`, `global_reduce`, and
`mpi_barrier` inside single-process `Pkg.test()` runs without requiring `mpiexec`.
"""
struct SimulatedMPIComm
    rank::Int
    size::Int
    cluster::SimulatedCluster
end

function SimulatedMPIComm(rank::Integer, size::Integer)
    return SimulatedMPIComm(Int(rank), Int(size), SimulatedCluster(size))
end

"""
    make_simulated_comms(n_ranks::Integer) -> Vector{SimulatedMPIComm}

Create a coupled set of `n_ranks` `SimulatedMPIComm` handles sharing one `SimulatedCluster`.
"""
function make_simulated_comms(n_ranks::Integer)
    cluster = SimulatedCluster(n_ranks)
    nr = Int(n_ranks)
    return [SimulatedMPIComm(r - 1, nr, cluster) for r in 1:nr]
end

"""
    run_simulated_ranks(fn, comms::AbstractVector{SimulatedMPIComm}) -> Vector

Launch one cooperative coroutine (`@async`) per rank in `comms`, execute `fn(comm)` on
each rank concurrently, and return the rank-ordered vector of results.
"""
function run_simulated_ranks(fn, comms::AbstractVector{SimulatedMPIComm})
    isempty(comms) && throw(ArgumentError("comms must be non-empty"))
    tasks = Task[
        let c = comm
            @async fn(c)
        end for comm in comms
    ]
    return fetch.(tasks)
end

@inline comm_rank(comm::SimulatedMPIComm) = comm.rank
@inline comm_size(comm::SimulatedMPIComm) = comm.size

function mpi_barrier(comm::SimulatedMPIComm)
    comm.size == 1 && return nothing
    cl = comm.cluster
    put!(cl.barrier_in[comm.rank + 1], nothing)
    if comm.rank == 0
        for r in 1:(comm.size)
            take!(cl.barrier_in[r])
        end
        for r in 1:(comm.size)
            put!(cl.barrier_out[r], nothing)
        end
    end
    take!(cl.barrier_out[comm.rank + 1])
    return nothing
end

function _vec_to_bytes(v::Vector{FT}, n_elem::Int) where {FT <: AbstractFloat}
    n_bytes = n_elem * sizeof(FT)
    bytes = Vector{UInt8}(undef, n_bytes)
    GC.@preserve v bytes begin
        unsafe_copyto!(Ptr{UInt8}(pointer(bytes)), Ptr{UInt8}(pointer(v)), n_bytes)
    end
    return bytes
end

function _bytes_to_vec!(v::Vector{FT}, bytes::Vector{UInt8}, n_elem::Int) where {FT <: AbstractFloat}
    n_bytes = n_elem * sizeof(FT)
    length(bytes) >= n_bytes ||
        throw(ArgumentError("Received $(length(bytes)) bytes, expected $n_bytes bytes"))
    GC.@preserve v bytes begin
        unsafe_copyto!(Ptr{UInt8}(pointer(v)), Ptr{UInt8}(pointer(bytes)), n_bytes)
    end
    return nothing
end

function _val_to_bytes(val::T) where {T}
    isbitstype(T) || throw(ArgumentError("Expected isbits value for SimulatedMPIComm reduction, got $T"))
    n_bytes = sizeof(T)
    bytes = Vector{UInt8}(undef, n_bytes)
    ref = Ref{T}(val)
    GC.@preserve ref bytes begin
        p_src = Ptr{UInt8}(Base.unsafe_convert(Ptr{T}, ref))
        unsafe_copyto!(Ptr{UInt8}(pointer(bytes)), p_src, n_bytes)
    end
    return bytes
end

function _bytes_to_val(::Type{T}, bytes::Vector{UInt8}) where {T}
    isbitstype(T) || throw(ArgumentError("Expected isbits type for SimulatedMPIComm reduction, got $T"))
    n_bytes = sizeof(T)
    length(bytes) == n_bytes || throw(ArgumentError("Expected $n_bytes bytes for $T, got $(length(bytes))"))
    ref = Ref{T}()
    GC.@preserve ref bytes begin
        p_dst = Ptr{UInt8}(Base.unsafe_convert(Ptr{T}, ref))
        unsafe_copyto!(p_dst, Ptr{UInt8}(pointer(bytes)), n_bytes)
    end
    return ref[]
end

function global_reduce(value::T, op, comm::SimulatedMPIComm) where {T}
    comm.size == 1 && return value
    cl = comm.cluster
    put!(cl.reduce_in[comm.rank + 1], _val_to_bytes(value))
    if comm.rank == 0
        acc = _bytes_to_val(T, take!(cl.reduce_in[1]))
        for r in 2:(comm.size)
            acc = op(acc, _bytes_to_val(T, take!(cl.reduce_in[r])))
        end
        out_bytes = _val_to_bytes(acc)
        for r in 1:(comm.size)
            put!(cl.reduce_out[r], out_bytes)
        end
    end
    return _bytes_to_val(T, take!(cl.reduce_out[comm.rank + 1]))
end

function global_reduce!(buf::Array{FT}, op, comm::SimulatedMPIComm) where {FT <: Real}
    comm.size == 1 && return buf
    cl = comm.cluster
    n = length(buf)
    raw = Vector{UInt8}(undef, n * sizeof(FT))
    copyto!(reinterpret(FT, raw), vec(buf))
    put!(cl.reduce_in[comm.rank + 1], raw)
    if comm.rank == 0
        acc = copy(reinterpret(FT, take!(cl.reduce_in[1])))
        for r in 2:(comm.size)
            other = reinterpret(FT, take!(cl.reduce_in[r]))
            @inbounds for i in 1:n
                acc[i] = op(acc[i], other[i])
            end
        end
        out_raw = Vector{UInt8}(undef, n * sizeof(FT))
        copyto!(reinterpret(FT, out_raw), acc)
        for r in 1:(comm.size)
            put!(cl.reduce_out[r], out_raw)
        end
    end
    res_raw = take!(cl.reduce_out[comm.rank + 1])
    copyto!(vec(buf), reinterpret(FT, res_raw))
    return buf
end

function comm_split(comm::SimulatedMPIComm, color::Int, key::Int)
    if comm.size == 1
        return color < 0 ? nothing : SimulatedMPIComm(0, 1)
    end
    cl = comm.cluster
    put!(cl.split_in[comm.rank + 1], (comm.rank, color, key))
    if comm.rank == 0
        entries = Tuple{Int, Int, Int}[take!(cl.split_in[r]) for r in 1:(comm.size)]
        groups = Dict{Int, Vector{Tuple{Int, Int}}}()
        for (rk, col, ky) in entries
            col < 0 && continue
            push!(get!(groups, col, Tuple{Int, Int}[]), (ky, rk))
        end
        results = Vector{Any}(fill(nothing, comm.size))
        for (_col, members) in groups
            sort!(members)
            sub_cl = SimulatedCluster(length(members))
            for (idx, (_ky, orig_rk)) in enumerate(members)
                results[orig_rk + 1] = SimulatedMPIComm(idx - 1, length(members), sub_cl)
            end
        end
        for r in 1:(comm.size)
            put!(cl.split_out[r], results[r])
        end
    end
    res = take!(cl.split_out[comm.rank + 1])
    return res === nothing ? nothing : (res::SimulatedMPIComm)
end

"""
    SimulatedMPIRequest{FT}

Waitable communication handle returned by non-blocking [`SimulatedMPIComm`](@ref)
halo exchanges in `mpi_exchange_axis_begin!`.
"""
struct SimulatedMPIRequest{FT}
    recv_chan::Channel{Vector{UInt8}}
    dest_vec::Vector{FT}
    n_elem::Int
end

function mpi_waitall!(requests::Vector{SimulatedMPIRequest{FT}}) where {FT}
    for req in requests
        bytes = take!(req.recv_chan)
        _bytes_to_vec!(req.dest_vec, bytes, req.n_elem)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Plimpton sequential ghost-inclusive GhostExchange buffers & pack/unpack kernels
# ------------------------------------------------------------------------------
"""
    GhostExchange{D, FT, DevVec <: AbstractVector{FT}}

Preallocated host and device contiguous slab buffers supporting zero-allocation
Plimpton sequential ghost-inclusive halo exchanges along axes `1:D`.
"""
struct GhostExchange{D, FT <: AbstractFloat, DevVec <: AbstractVector{FT}}
    halo::Int
    max_comp::Int
    slab_cells::NTuple{D, Int}
    send_lo::NTuple{D, Vector{FT}}
    send_hi::NTuple{D, Vector{FT}}
    recv_lo::NTuple{D, Vector{FT}}
    recv_hi::NTuple{D, Vector{FT}}
    dev_send_lo::NTuple{D, DevVec}
    dev_send_hi::NTuple{D, DevVec}
    dev_recv_lo::NTuple{D, DevVec}
    dev_recv_hi::NTuple{D, DevVec}
    gpu_aware::Bool
    mpi_reqs::Base.RefValue{Any}
end

"""
    create_ghost_exchange(grid::UniformGrid{D, FT}, backend = CPU(); max_comp = 1, gpu_aware = false) -> GhostExchange

Allocate reusable Plimpton slab buffers sized for `grid` and up to `max_comp` trailing
components per cell (e.g. `Q`, `Qm * C_mag`, or `C`). Set `gpu_aware = true` to pass
device slab buffers directly to a CUDA-aware MPI library without host staging.
"""
function create_ghost_exchange(
        grid::UniformGrid{D, FT}, backend = CPU(); max_comp::Integer = 1, gpu_aware::Bool = false
    ) where {D, FT <: AbstractFloat}
    mc = Int(max_comp)
    mc >= 1 || throw(ArgumentError("max_comp must be >= 1, got $max_comp"))
    h = grid.halo
    slab_cells = ntuple(Val(D)) do d
        if d == 1
            h * (D >= 2 ? grid.N[2] : 1) * (D == 3 ? grid.N[3] : 1)
        elseif d == 2
            grid.N_tot[1] * h * (D == 3 ? grid.N[3] : 1)
        else
            grid.N_tot[1] * grid.N_tot[2] * h
        end
    end
    send_lo = ntuple(d -> zeros(FT, slab_cells[d] * mc), Val(D))
    send_hi = ntuple(d -> zeros(FT, slab_cells[d] * mc), Val(D))
    recv_lo = ntuple(d -> zeros(FT, slab_cells[d] * mc), Val(D))
    recv_hi = ntuple(d -> zeros(FT, slab_cells[d] * mc), Val(D))
    if backend isa CPU
        return GhostExchange{D, FT, Vector{FT}}(
            h, mc, slab_cells,
            send_lo, send_hi, recv_lo, recv_hi,
            send_lo, send_hi, recv_lo, recv_hi,
            gpu_aware,
            Ref{Any}(nothing),
        )
    else
        d_slo = ntuple(d -> KernelAbstractions.zeros(backend, FT, slab_cells[d] * mc), Val(D))
        d_shi = ntuple(d -> KernelAbstractions.zeros(backend, FT, slab_cells[d] * mc), Val(D))
        d_rlo = ntuple(d -> KernelAbstractions.zeros(backend, FT, slab_cells[d] * mc), Val(D))
        d_rhi = ntuple(d -> KernelAbstractions.zeros(backend, FT, slab_cells[d] * mc), Val(D))
        return GhostExchange{D, FT, typeof(d_slo[1])}(
            h, mc, slab_cells,
            send_lo, send_hi, recv_lo, recv_hi,
            d_slo, d_shi, d_rlo, d_rhi,
            gpu_aware,
            Ref{Any}(nothing),
        )
    end
end

@inline function _plimpton_spatial_lin(
        ::Val{1}, ::Int, c_idx::Int, off::Int, ::Int, ::Int, ::Int, ::Int
    )
    return off + c_idx
end

@inline function _plimpton_spatial_lin(
        ::Val{2}, ax::Int, c_idx::Int, off::Int, h::Int, N1::Int, ::Int, ::Int
    )
    if ax == 1
        gx = mod1(c_idx, h)
        iy = h + fld1(c_idx, h)
        return (off + gx) + (iy - 1) * N1
    else
        ix = mod1(c_idx, N1)
        gy = fld1(c_idx, N1)
        return ix + (off + gy - 1) * N1
    end
end

@inline function _plimpton_spatial_lin(
        ::Val{3}, ax::Int, c_idx::Int, off::Int, h::Int, N1::Int, N2::Int, ny_loc::Int
    )
    if ax == 1
        gx = mod1(c_idx, h)
        rem = fld1(c_idx, h)
        iy = h + mod1(rem, ny_loc)
        iz = h + fld1(rem, ny_loc)
        return (off + gx) + (iy - 1) * N1 + (iz - 1) * N1 * N2
    elseif ax == 2
        ix = mod1(c_idx, N1)
        rem = fld1(c_idx, N1)
        gy = mod1(rem, h)
        iz = h + fld1(rem, h)
        return ix + (off + gy - 1) * N1 + (iz - 1) * N1 * N2
    else
        ix = mod1(c_idx, N1)
        rem = fld1(c_idx, N1)
        iy = mod1(rem, N2)
        gz = fld1(rem, N2)
        return ix + (iy - 1) * N1 + (off + gz - 1) * N1 * N2
    end
end

@inline function _plimpton_geometry(grid::UniformGrid{D}, d::Int) where {D}
    N1 = grid.N_tot[1]
    N2 = D >= 2 ? grid.N_tot[2] : 1
    ny_loc = D >= 2 ? grid.N[2] : 1
    n_sp = prod(grid.N_tot)
    return (grid.halo, N1, N2, ny_loc, grid.N[d], n_sp)
end

function _pack_slab_cpu!(
        buf::Vector{FT}, arr::Array{FT}, cfg::NTuple{5, Int},
        n_slab::Int, n_sp::Int, K::Int, vd::Val{D}, ax::Int,
    ) where {FT, D}
    h, N1, N2, ny_loc, off = cfg
    args = (buf, arr)
    if D == 1
        @inbounds for k in 1:K
            k_off = (k - 1) * n_slab
            sp_off = (k - 1) * n_sp
            for c_idx in 1:n_slab
                lin_sp = _plimpton_spatial_lin(vd, ax, c_idx, off, h, N1, N2, ny_loc)
                buf[c_idx + k_off] = arr[lin_sp + sp_off]
            end
        end
    else
        @_cpu_batch for c_idx in 1:n_slab
            b, a = args
            lin_sp = _plimpton_spatial_lin(vd, ax, c_idx, off, h, N1, N2, ny_loc)
            @inbounds for k in 1:K
                b[c_idx + (k - 1) * n_slab] = a[lin_sp + (k - 1) * n_sp]
            end
        end
    end
    return nothing
end

function _unpack_slab_cpu!(
        arr::Array{FT}, buf::Vector{FT}, cfg::NTuple{5, Int},
        n_slab::Int, n_sp::Int, K::Int, vd::Val{D}, ax::Int,
    ) where {FT, D}
    h, N1, N2, ny_loc, off = cfg
    args = (arr, buf)
    if D == 1
        @inbounds for k in 1:K
            k_off = (k - 1) * n_slab
            sp_off = (k - 1) * n_sp
            for c_idx in 1:n_slab
                lin_sp = _plimpton_spatial_lin(vd, ax, c_idx, off, h, N1, N2, ny_loc)
                arr[lin_sp + sp_off] = buf[c_idx + k_off]
            end
        end
    else
        @_cpu_batch for c_idx in 1:n_slab
            a, b = args
            lin_sp = _plimpton_spatial_lin(vd, ax, c_idx, off, h, N1, N2, ny_loc)
            @inbounds for k in 1:K
                a[lin_sp + (k - 1) * n_sp] = b[c_idx + (k - 1) * n_slab]
            end
        end
    end
    return nothing
end

function _local_periodic_slab_cpu!(
        arr::Array{FT}, h::Int, N1::Int, N2::Int, ny_loc::Int, N_ax::Int,
        n_slab::Int, n_sp::Int, K::Int, vd::Val{D}, ax::Int,
    ) where {FT, D}
    off_lo_recv = 0
    off_hi_send = N_ax
    off_hi_recv = h + N_ax
    off_lo_send = h
    if D == 1
        @inbounds for k in 1:K
            sp_off = (k - 1) * n_sp
            for c_idx in 1:n_slab
                l_lr = _plimpton_spatial_lin(vd, ax, c_idx, off_lo_recv, h, N1, N2, ny_loc)
                l_hs = _plimpton_spatial_lin(vd, ax, c_idx, off_hi_send, h, N1, N2, ny_loc)
                l_hr = _plimpton_spatial_lin(vd, ax, c_idx, off_hi_recv, h, N1, N2, ny_loc)
                l_ls = _plimpton_spatial_lin(vd, ax, c_idx, off_lo_send, h, N1, N2, ny_loc)
                arr[l_lr + sp_off] = arr[l_hs + sp_off]
                arr[l_hr + sp_off] = arr[l_ls + sp_off]
            end
        end
    else
        @_cpu_batch for c_idx in 1:n_slab
            l_lr = _plimpton_spatial_lin(vd, ax, c_idx, off_lo_recv, h, N1, N2, ny_loc)
            l_hs = _plimpton_spatial_lin(vd, ax, c_idx, off_hi_send, h, N1, N2, ny_loc)
            l_hr = _plimpton_spatial_lin(vd, ax, c_idx, off_hi_recv, h, N1, N2, ny_loc)
            l_ls = _plimpton_spatial_lin(vd, ax, c_idx, off_lo_send, h, N1, N2, ny_loc)
            @inbounds for k in 1:K
                sp_off = (k - 1) * n_sp
                arr[l_lr + sp_off] = arr[l_hs + sp_off]
                arr[l_hr + sp_off] = arr[l_ls + sp_off]
            end
        end
    end
    return nothing
end

@kernel function _pack_slab_ka_kernel!(
        buf, @Const(arr), h::Int, N1::Int, N2::Int, ny_loc::Int, off::Int,
        n_slab::Int, n_sp::Int, vd::Val{D}, ax::Int,
    ) where {D}
    c_idx, k = @index(Global, NTuple)
    lin_sp = _plimpton_spatial_lin(vd, ax, c_idx, off, h, N1, N2, ny_loc)
    @inbounds buf[c_idx + (k - 1) * n_slab] = arr[lin_sp + (k - 1) * n_sp]
end

@kernel function _unpack_slab_ka_kernel!(
        arr, @Const(buf), h::Int, N1::Int, N2::Int, ny_loc::Int, off::Int,
        n_slab::Int, n_sp::Int, vd::Val{D}, ax::Int,
    ) where {D}
    c_idx, k = @index(Global, NTuple)
    lin_sp = _plimpton_spatial_lin(vd, ax, c_idx, off, h, N1, N2, ny_loc)
    @inbounds arr[lin_sp + (k - 1) * n_sp] = buf[c_idx + (k - 1) * n_slab]
end

@kernel function _local_periodic_slab_ka_kernel!(
        arr, h::Int, N1::Int, N2::Int, ny_loc::Int, N_ax::Int,
        n_sp::Int, vd::Val{D}, ax::Int,
    ) where {D}
    c_idx, k = @index(Global, NTuple)
    sp_off = (k - 1) * n_sp
    l_lr = _plimpton_spatial_lin(vd, ax, c_idx, 0, h, N1, N2, ny_loc)
    l_hs = _plimpton_spatial_lin(vd, ax, c_idx, N_ax, h, N1, N2, ny_loc)
    l_hr = _plimpton_spatial_lin(vd, ax, c_idx, h + N_ax, h, N1, N2, ny_loc)
    l_ls = _plimpton_spatial_lin(vd, ax, c_idx, h, h, N1, N2, ny_loc)
    @inbounds begin
        arr[l_lr + sp_off] = arr[l_hs + sp_off]
        arr[l_hr + sp_off] = arr[l_ls + sp_off]
    end
end

"""
    pack_halo_axis!(ex::GhostExchange{D, FT}, arr, partition::CartesianPartition{D}, d::Int,
                    backend = CPU(); use_ka = false)

Pack interior boundary slabs of `arr` along axis `d` into `ex.dev_send_lo[d]` and
`ex.dev_send_hi[d]` using Plimpton's halo-inclusive span on axes `< d`.
"""
function pack_halo_axis!(
        ex::GhostExchange{D, FT},
        arr::AbstractArray{FT},
        partition::CartesianPartition{D},
        d::Int,
        backend = CPU();
        use_ka::Bool = false,
    ) where {D, FT}
    h, N1, N2, ny_loc, N_ax, n_sp = _plimpton_geometry(partition.local_grid, d)
    n_slab = ex.slab_cells[d]
    K = div(length(arr), n_sp)
    K <= ex.max_comp || throw(ArgumentError("Array has K=$K components > GhostExchange max_comp=$(ex.max_comp)"))
    has_lo = partition.neighbors[2 * d - 1] >= 0
    has_hi = partition.neighbors[2 * d] >= 0
    (has_lo || has_hi) || return nothing

    vd = Val(D)
    if !use_ka && backend isa CPU && arr isa Array
        if has_lo
            _pack_slab_cpu!(ex.dev_send_lo[d], arr, (h, N1, N2, ny_loc, h), n_slab, n_sp, K, vd, d)
        end
        if has_hi
            _pack_slab_cpu!(ex.dev_send_hi[d], arr, (h, N1, N2, ny_loc, N_ax), n_slab, n_sp, K, vd, d)
        end
    else
        k = _pack_slab_ka_kernel!(backend)
        if has_lo
            k(ex.dev_send_lo[d], arr, h, N1, N2, ny_loc, h, n_slab, n_sp, vd, d; ndrange = (n_slab, K))
        end
        if has_hi
            k(ex.dev_send_hi[d], arr, h, N1, N2, ny_loc, N_ax, n_slab, n_sp, vd, d; ndrange = (n_slab, K))
        end
        synchronize(backend)
    end
    return nothing
end

"""
    unpack_halo_axis!(arr, ex::GhostExchange{D, FT}, partition::CartesianPartition{D}, d::Int,
                      backend = CPU(); use_ka = false)

Unpack received ghost slabs along axis `d` from `ex.dev_recv_lo[d]` and `ex.dev_recv_hi[d]`
into `arr` over Plimpton's halo-inclusive span on axes `< d`.
"""
function unpack_halo_axis!(
        arr::AbstractArray{FT},
        ex::GhostExchange{D, FT},
        partition::CartesianPartition{D},
        d::Int,
        backend = CPU();
        use_ka::Bool = false,
    ) where {D, FT}
    h, N1, N2, ny_loc, N_ax, n_sp = _plimpton_geometry(partition.local_grid, d)
    n_slab = ex.slab_cells[d]
    K = div(length(arr), n_sp)
    has_lo = partition.neighbors[2 * d - 1] >= 0
    has_hi = partition.neighbors[2 * d] >= 0
    (has_lo || has_hi) || return nothing

    vd = Val(D)
    if !use_ka && backend isa CPU && arr isa Array
        if has_lo
            _unpack_slab_cpu!(arr, ex.dev_recv_lo[d], (h, N1, N2, ny_loc, 0), n_slab, n_sp, K, vd, d)
        end
        if has_hi
            _unpack_slab_cpu!(arr, ex.dev_recv_hi[d], (h, N1, N2, ny_loc, h + N_ax), n_slab, n_sp, K, vd, d)
        end
    else
        k = _unpack_slab_ka_kernel!(backend)
        if has_lo
            k(arr, ex.dev_recv_lo[d], h, N1, N2, ny_loc, 0, n_slab, n_sp, vd, d; ndrange = (n_slab, K))
        end
        if has_hi
            k(arr, ex.dev_recv_hi[d], h, N1, N2, ny_loc, h + N_ax, n_slab, n_sp, vd, d; ndrange = (n_slab, K))
        end
        synchronize(backend)
    end
    return nothing
end

function _apply_local_periodic_axis!(
        arr::AbstractArray{FT},
        ex::GhostExchange{D, FT},
        partition::CartesianPartition{D},
        d::Int,
        backend,
        use_ka::Bool,
    ) where {D, FT}
    h, N1, N2, ny_loc, N_ax, n_sp = _plimpton_geometry(partition.local_grid, d)
    n_slab = ex.slab_cells[d]
    K = div(length(arr), n_sp)
    vd = Val(D)
    if !use_ka && backend isa CPU && arr isa Array
        _local_periodic_slab_cpu!(arr, h, N1, N2, ny_loc, N_ax, n_slab, n_sp, K, vd, d)
    else
        k = _local_periodic_slab_ka_kernel!(backend)
        k(arr, h, N1, N2, ny_loc, N_ax, n_sp, vd, d; ndrange = (n_slab, K))
        synchronize(backend)
    end
    return nothing
end

function mpi_exchange_axis_begin!(
        ex::GhostExchange{D, FT},
        d::Int,
        n_elem::Int,
        partition::CartesianPartition{D},
        comm::SimulatedMPIComm;
        tag_base::Int = 400,
    ) where {D, FT}
    _ = tag_base
    requests = SimulatedMPIRequest{FT}[]
    cl = comm.cluster
    my_r = partition.rank
    lo_peer = partition.neighbors[2 * d - 1]
    hi_peer = partition.neighbors[2 * d]
    f_lo = 2 * d - 1
    f_hi = 2 * d

    if lo_peer >= 0
        # Peer's high face (f_hi) streams into my low ghost; my low face (f_lo) feeds peer's high ghost
        put!(cl.p2p[my_r + 1, lo_peer + 1, f_lo], _vec_to_bytes(ex.send_lo[d], n_elem))
        push!(requests, SimulatedMPIRequest{FT}(cl.p2p[lo_peer + 1, my_r + 1, f_hi], ex.recv_lo[d], n_elem))
    end
    if hi_peer >= 0
        # Peer's low face (f_lo) streams into my high ghost; my high face (f_hi) feeds peer's low ghost
        put!(cl.p2p[my_r + 1, hi_peer + 1, f_hi], _vec_to_bytes(ex.send_hi[d], n_elem))
        push!(requests, SimulatedMPIRequest{FT}(cl.p2p[hi_peer + 1, my_r + 1, f_lo], ex.recv_hi[d], n_elem))
    end
    return requests
end

function mpi_exchange_axis_end!(
        ::GhostExchange, ::Int, ::Int, ::SimulatedMPIComm, requests::Vector{SimulatedMPIRequest{FT}}
    ) where {FT}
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
        comm::SimulatedMPIComm;
        tag::Int = 700,
    ) where {FT <: AbstractFloat}
    my_r = comm.rank
    cl = comm.cluster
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
            put!(cl.p2p_gen[my_r + 1, p + 1], _vec_to_bytes(send_bufs[i], n))
        end
    end
    for j in eachindex(recv_peers)
        p = recv_peers[j]
        n = recv_counts[j]
        (n == 0 || p == my_r) && continue
        bytes = take!(cl.p2p_gen[p + 1, my_r + 1])
        _bytes_to_vec!(recv_bufs[j], bytes, n)
    end
    return nothing
end

@inline function _stage_axis_to_host!(
        ex::GhostExchange{D, FT}, d::Int, n_elem::Int, has_lo::Bool, has_hi::Bool
    ) where {D, FT}
    if has_lo
        copyto!(ex.send_lo[d], 1, ex.dev_send_lo[d], 1, n_elem)
    end
    if has_hi
        copyto!(ex.send_hi[d], 1, ex.dev_send_hi[d], 1, n_elem)
    end
    return nothing
end

@inline function _stage_axis_to_device!(
        ex::GhostExchange{D, FT}, d::Int, n_elem::Int, has_lo::Bool, has_hi::Bool
    ) where {D, FT}
    if has_lo
        copyto!(ex.dev_recv_lo[d], 1, ex.recv_lo[d], 1, n_elem)
    end
    if has_hi
        copyto!(ex.dev_recv_hi[d], 1, ex.recv_hi[d], 1, n_elem)
    end
    return nothing
end

"""
    exchange_halos!(arr, ex::GhostExchange{D, FT}, partition::CartesianPartition{D}, comm,
                    backend = CPU(); use_ka = false, allow_local_periodic = true, tag_base = 400)

Execute Plimpton's sequential ghost-inclusive dimension sweep across axes `1:D` using `2D`
non-blocking messages so all edge and corner ghost blocks are populated accurately.
Automatically falls back to local periodic copy along axes with `procs[d] == 1` when
`allow_local_periodic && partition.periodic[d]`.
"""
function exchange_halos!(
        arr::AbstractArray{FT},
        ex::GhostExchange{D, FT},
        partition::CartesianPartition{D},
        comm,
        backend = CPU();
        use_ka::Bool = false,
        allow_local_periodic::Bool = true,
        tag_base::Int = 400,
    ) where {D, FT}
    isempty(arr) && return arr
    n_sp = prod(partition.local_grid.N_tot)
    K = div(length(arr), n_sp)
    is_dev = !(backend isa CPU) || !(arr isa Array)
    stage_host = is_dev && !(ex.gpu_aware && !(comm isa SimulatedMPIComm))

    for d in 1:D
        if partition.procs[d] > 1 && comm !== nothing
            has_lo = partition.neighbors[2 * d - 1] >= 0
            has_hi = partition.neighbors[2 * d] >= 0
            (has_lo || has_hi) || continue
            n_elem = ex.slab_cells[d] * K
            pack_halo_axis!(ex, arr, partition, d, backend; use_ka = use_ka)
            if stage_host
                _stage_axis_to_host!(ex, d, n_elem, has_lo, has_hi)
            end
            reqs = mpi_exchange_axis_begin!(ex, d, n_elem, partition, comm; tag_base = tag_base + 10 * d)
            mpi_exchange_axis_end!(ex, d, n_elem, comm, reqs)
            if stage_host
                _stage_axis_to_device!(ex, d, n_elem, has_lo, has_hi)
            end
            unpack_halo_axis!(arr, ex, partition, d, backend; use_ka = use_ka)
        elseif allow_local_periodic && partition.periodic[d]
            _apply_local_periodic_axis!(arr, ex, partition, d, backend, use_ka)
        end
    end
    return arr
end

"""
    exchange_bool_halos!(mask_host::Array{Bool, D}, partition::CartesianPartition{D, FT}, comm)

Synchronize ghost halos of a boolean solid mask across subdomains at setup time via Plimpton
exchange, ensuring obstacles or seams straddling rank boundaries match identically.
"""
function exchange_bool_halos!(
        mask_host::Array{Bool, D}, partition::CartesianPartition{D, FT}, comm
    ) where {D, FT}
    tmp = Vector{Float64}(undef, length(mask_host))
    arr_f = reshape(tmp, size(mask_host)...)
    @inbounds for i in eachindex(mask_host)
        arr_f[i] = mask_host[i] ? 1.0 : 0.0
    end
    ex = create_ghost_exchange(partition.local_grid, CPU(); max_comp = 1)
    # Build matching Float64 partition view if FT != Float64, or instantiate Float64 exchange matching FT
    if FT === Float64
        exchange_halos!(arr_f, ex, partition, comm, CPU())
    else
        arr_ft = Array{FT, D}(arr_f)
        exchange_halos!(arr_ft, ex, partition, comm, CPU())
        @inbounds for i in eachindex(mask_host)
            mask_host[i] = arr_ft[i] > FT(0.5)
        end
        return mask_host
    end
    @inbounds for i in eachindex(mask_host)
        mask_host[i] = arr_f[i] > 0.5
    end
    return mask_host
end

end # module DistributedDomain
