module DistributedDomain

using KernelAbstractions: @Const, @index, @kernel, CPU, KernelAbstractions, synchronize
using LingXiaoBase:
    SimulatedCluster,
    SimulatedMPIComm,
    SimulatedMPIRequest,
    _vec_to_bytes,
    bind_local_gpu!,
    comm_rank,
    comm_size,
    comm_split,
    compute_process_dims,
    global_reduce,
    global_reduce!,
    local_comm_rank,
    local_comm_size,
    make_simulated_comms,
    mpi_barrier,
    mpi_has_cuda,
    mpi_p2p_exchange!,
    mpi_waitall!,
    run_simulated_ranks
using ..BackendServices: _launch_ka_wg, _sync_cpu_ka!
using ..Grids: UniformGrid
using ..TimerUtils: @_cpu_batch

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
    local_comm_rank,
    local_comm_size,
    bind_local_gpu!,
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

function _split_range_1d(n_global::Int, p::Int, coord::Int)
    base = n_global ÷ p
    rem = n_global % p
    len = coord < rem ? (base + 1) : base
    start = coord < rem ? (coord * (base + 1) + 1) : (rem * (base + 1) + (coord - rem) * base + 1)
    return start:(start + len - 1)
end

"""
    CartesianPartition{D, FT <: AbstractFloat}

Distributed Cartesian subdomain decomposition of a `D`-dimensional `UniformGrid` across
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
        rk, nr, procs, coords, gN, locN, g_ranges, idx_off,
        g_grid.origin, g_grid.bounds, periodic, nbrs, loc_grid,
    )
end

"""
    GhostExchange{D, FT <: AbstractFloat, DevVec <: AbstractVector{FT}}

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
components per cell. Set `gpu_aware = true` to pass device buffers directly to CUDA-aware MPI.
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

@inline _plimpton_spatial_lin(::Val{1}, ::Int, c_idx::Int, off::Int, ::Int, ::Int, ::Int, ::Int) =
    off + c_idx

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
    if D == 1
        @inbounds for k in 1:K
            sp_off = (k - 1) * n_sp
            for c_idx in 1:n_slab
                l_lr = _plimpton_spatial_lin(vd, ax, c_idx, 0, h, N1, N2, ny_loc)
                l_hs = _plimpton_spatial_lin(vd, ax, c_idx, N_ax, h, N1, N2, ny_loc)
                l_hr = _plimpton_spatial_lin(vd, ax, c_idx, h + N_ax, h, N1, N2, ny_loc)
                l_ls = _plimpton_spatial_lin(vd, ax, c_idx, h, h, N1, N2, ny_loc)
                arr[l_lr + sp_off] = arr[l_hs + sp_off]
                arr[l_hr + sp_off] = arr[l_ls + sp_off]
            end
        end
    else
        @_cpu_batch for c_idx in 1:n_slab
            l_lr = _plimpton_spatial_lin(vd, ax, c_idx, 0, h, N1, N2, ny_loc)
            l_hs = _plimpton_spatial_lin(vd, ax, c_idx, N_ax, h, N1, N2, ny_loc)
            l_hr = _plimpton_spatial_lin(vd, ax, c_idx, h + N_ax, h, N1, N2, ny_loc)
            l_ls = _plimpton_spatial_lin(vd, ax, c_idx, h, h, N1, N2, ny_loc)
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
        has_lo && _pack_slab_cpu!(ex.dev_send_lo[d], arr, (h, N1, N2, ny_loc, h), n_slab, n_sp, K, vd, d)
        has_hi && _pack_slab_cpu!(ex.dev_send_hi[d], arr, (h, N1, N2, ny_loc, N_ax), n_slab, n_sp, K, vd, d)
    else
        k = _launch_ka_wg(_pack_slab_ka_kernel!, backend, (32, 8))
        has_lo && k(ex.dev_send_lo[d], arr, h, N1, N2, ny_loc, h, n_slab, n_sp, vd, d; ndrange = (n_slab, K))
        has_hi && k(ex.dev_send_hi[d], arr, h, N1, N2, ny_loc, N_ax, n_slab, n_sp, vd, d; ndrange = (n_slab, K))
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
        has_lo && _unpack_slab_cpu!(arr, ex.dev_recv_lo[d], (h, N1, N2, ny_loc, 0), n_slab, n_sp, K, vd, d)
        has_hi && _unpack_slab_cpu!(arr, ex.dev_recv_hi[d], (h, N1, N2, ny_loc, h + N_ax), n_slab, n_sp, K, vd, d)
    else
        k = _launch_ka_wg(_unpack_slab_ka_kernel!, backend, (32, 8))
        has_lo && k(arr, ex.dev_recv_lo[d], h, N1, N2, ny_loc, 0, n_slab, n_sp, vd, d; ndrange = (n_slab, K))
        has_hi && k(arr, ex.dev_recv_hi[d], h, N1, N2, ny_loc, h + N_ax, n_slab, n_sp, vd, d; ndrange = (n_slab, K))
        _sync_cpu_ka!(backend)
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
        k = _launch_ka_wg(_local_periodic_slab_ka_kernel!, backend, (32, 8))
        k(arr, h, N1, N2, ny_loc, N_ax, n_sp, vd, d; ndrange = (n_slab, K))
        _sync_cpu_ka!(backend)
    end
    return nothing
end

"""
    mpi_exchange_axis_begin!(ex::GhostExchange, d::Int, n_elem::Int, partition::CartesianPartition, comm; tag_base = 400)

Initiate asynchronous halo exchange along spatial axis `d` for [`GhostExchange`](@ref) `ex`,
returning a waitable request handle.
"""
function mpi_exchange_axis_begin! end

"""
    mpi_exchange_axis_end!(ex::GhostExchange, d::Int, n_elem::Int, comm, reqs)

Wait on `reqs` returned by [`mpi_exchange_axis_begin!`](@ref).
"""
function mpi_exchange_axis_end! end

function mpi_exchange_axis_begin!(
        ex::GhostExchange{D, FT},
        d::Int,
        n_elem::Int,
        partition::CartesianPartition{D},
        comm::SimulatedMPIComm;
        tag_base::Int = 400,
    ) where {D, FT}
    _ = tag_base
    requests = SimulatedMPIRequest{FT, Vector{FT}}[]
    cl = comm.cluster
    my_r = partition.rank
    lo_peer = partition.neighbors[2 * d - 1]
    hi_peer = partition.neighbors[2 * d]
    f_lo = 2 * d - 1
    f_hi = 2 * d

    if lo_peer >= 0
        put!(cl.p2p[my_r + 1, lo_peer + 1, f_lo], _vec_to_bytes(ex.send_lo[d], n_elem))
        push!(requests, SimulatedMPIRequest{FT, Vector{FT}}(cl.p2p[lo_peer + 1, my_r + 1, f_hi], ex.recv_lo[d], n_elem))
    end
    if hi_peer >= 0
        put!(cl.p2p[my_r + 1, hi_peer + 1, f_hi], _vec_to_bytes(ex.send_hi[d], n_elem))
        push!(requests, SimulatedMPIRequest{FT, Vector{FT}}(cl.p2p[hi_peer + 1, my_r + 1, f_lo], ex.recv_hi[d], n_elem))
    end
    return requests
end

function mpi_exchange_axis_end!(
        ::GhostExchange, ::Int, ::Int, ::SimulatedMPIComm, requests::Vector{<:SimulatedMPIRequest}
    )
    mpi_waitall!(requests)
    return nothing
end

@inline function _stage_axis_to_host!(
        ex::GhostExchange{D, FT}, d::Int, n_elem::Int, has_lo::Bool, has_hi::Bool
    ) where {D, FT}
    has_lo && copyto!(ex.send_lo[d], 1, ex.dev_send_lo[d], 1, n_elem)
    has_hi && copyto!(ex.send_hi[d], 1, ex.dev_send_hi[d], 1, n_elem)
    return nothing
end

@inline function _stage_axis_to_device!(
        ex::GhostExchange{D, FT}, d::Int, n_elem::Int, has_lo::Bool, has_hi::Bool
    ) where {D, FT}
    has_lo && copyto!(ex.dev_recv_lo[d], 1, ex.recv_lo[d], 1, n_elem)
    has_hi && copyto!(ex.dev_recv_hi[d], 1, ex.recv_hi[d], 1, n_elem)
    return nothing
end

"""
    exchange_halos!(arr, ex::GhostExchange{D, FT}, partition::CartesianPartition{D}, comm,
                    backend = CPU(); use_ka = false, allow_local_periodic = true, tag_base = 400)

Execute Plimpton's sequential ghost-inclusive dimension sweep across axes `1:D` using `2D`
non-blocking messages so all edge and corner ghost blocks are populated accurately.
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
            stage_host && _stage_axis_to_host!(ex, d, n_elem, has_lo, has_hi)
            reqs = mpi_exchange_axis_begin!(ex, d, n_elem, partition, comm; tag_base = tag_base + 10 * d)
            mpi_exchange_axis_end!(ex, d, n_elem, comm, reqs)
            stage_host && _stage_axis_to_device!(ex, d, n_elem, has_lo, has_hi)
            unpack_halo_axis!(arr, ex, partition, d, backend; use_ka = use_ka)
        elseif allow_local_periodic && partition.periodic[d]
            _apply_local_periodic_axis!(arr, ex, partition, d, backend, use_ka)
        end
    end
    return arr
end

"""
    exchange_bool_halos!(mask_host::Array{Bool, D}, partition::CartesianPartition{D, FT}, comm)

Synchronize ghost halos of a boolean mask across subdomains via Plimpton exchange.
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
