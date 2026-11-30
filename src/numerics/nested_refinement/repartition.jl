# ------------------------------------------------------------------------------
# Repartitioned Fine-Level MPI Load Balancing (All-Ranks Fine Decomposition)
# ------------------------------------------------------------------------------
struct BoxTransfer{D}
    peer::Int
    ranges::NTuple{D, UnitRange{Int}}
    n_cells::Int
end

mutable struct CoarseStageSim{GridT, LatT, LatTrT, LatMT, StateT, CollT, ForceT, CompT, FT, BeT, WorkT}
    grid::GridT
    lattice::LatT
    transverse_lattice::LatTrT
    magnetic_lattice::LatMT
    state::StateT
    collision::CollT
    forcing::ForceT
    comp_params::CompT
    inv_mu0::FT
    backend::BeT
    work::WorkT
    dist::Nothing
    obstacles::Nothing
    use_ka_on_cpu::Bool
    parity::Bool
end

"""
    RepartitionPlan{D, FT, StageT}

Precomputed inter-rank coarse ↔ fine transfer plan enabling all-ranks load-balanced
repartitioning of a `2:1` nested fine patch (`repartition = true` in
[`NestedRefinementConfig`](@ref)).
"""
struct RepartitionPlan{D, FT <: AbstractFloat, StageT}
    stage::StageT
    global_p_ranges::NTuple{D, UnitRange{Int}}
    c_own_global::NTuple{D, UnitRange{Int}}
    gather_sends::Vector{BoxTransfer{D}}
    gather_recvs::Vector{BoxTransfer{D}}
    scatter_sends::Vector{BoxTransfer{D}}
    scatter_recvs::Vector{BoxTransfer{D}}
    reflux_sends::Vector{BoxTransfer{D}}
    reflux_recvs::Vector{BoxTransfer{D}}
    g_send_peers::Vector{Int}
    g_send_bufs::Vector{Vector{FT}}
    g_send_counts::Vector{Int}
    g_recv_peers::Vector{Int}
    g_recv_bufs::Vector{Vector{FT}}
    g_recv_counts::Vector{Int}
    s_send_peers::Vector{Int}
    s_send_bufs::Vector{Vector{FT}}
    s_send_counts::Vector{Int}
    s_recv_peers::Vector{Int}
    s_recv_bufs::Vector{Vector{FT}}
    s_recv_counts::Vector{Int}
    r_send_peers::Vector{Int}
    r_send_bufs::Vector{Vector{FT}}
    r_send_counts::Vector{Int}
    r_recv_peers::Vector{Int}
    r_recv_bufs::Vector{Vector{FT}}
    r_recv_counts::Vector{Int}
end

@inline function _rank_coords(r::Int, procs::NTuple{1, Int})
    return (r,)
end

@inline function _rank_coords(r::Int, procs::NTuple{2, Int})
    return (r % procs[1], r ÷ procs[1])
end

@inline function _rank_coords(r::Int, procs::NTuple{3, Int})
    return (r % procs[1], (r ÷ procs[1]) % procs[2], r ÷ (procs[1] * procs[2]))
end

@inline function _split_1d(n::Int, p::Int, coord::Int)
    base = n ÷ p
    rem = n % p
    len = coord < rem ? (base + 1) : base
    start = coord * base + min(coord, rem) + 1
    return start:(start + len - 1)
end

function _intersect_boxes(
        a::NTuple{D, UnitRange{Int}}, b::NTuple{D, UnitRange{Int}}
    ) where {D}
    ov = ntuple(Val(D)) do d
        lo = max(first(a[d]), first(b[d]))
        hi = min(last(a[d]), last(b[d]))
        lo:hi
    end
    for d in 1:D
        isempty(ov[d]) && return nothing
    end
    return ov
end

function _build_transfer_list(
        my_box::NTuple{D, UnitRange{Int}},
        my_offset::NTuple{D, Int},
        my_halo::Int,
        peer_boxes::Vector{NTuple{D, UnitRange{Int}}},
        peer_ranks::Vector{Int},
    ) where {D}
    list = BoxTransfer{D}[]
    for (p_box, p_rk) in zip(peer_boxes, peer_ranks)
        ov = _intersect_boxes(my_box, p_box)
        ov === nothing && continue
        loc_r = ntuple(d -> (my_halo + first(ov[d]) - my_offset[d]):(my_halo + last(ov[d]) - my_offset[d]), Val(D))
        nc = prod(length, loc_r)
        push!(list, BoxTransfer{D}(p_rk, loc_r, nc))
    end
    return list
end

function _alloc_transfer_buffers(list::Vector{BoxTransfer{D}}, max_comp::Int, ::Type{FT}) where {D, FT}
    peers = [t.peer for t in list]
    bufs = [Vector{FT}(undef, t.n_cells * max_comp) for t in list]
    counts = zeros(Int, length(list))
    return peers, bufs, counts
end

function build_repartition_plan(
        coarse_part,
        comm,
        fine_procs::NTuple{D, Int},
        global_p_ranges::NTuple{D, UnitRange{Int}},
        stage_sim::CoarseStageSim,
        has_reflux::Bool,
        max_comp::Int,
        ::Type{FT},
    ) where {D, FT <: AbstractFloat}
    nr = coarse_part.n_ranks
    my_r = coarse_part.rank
    h_c = coarse_part.local_grid.halo
    span_c = ntuple(d -> length(global_p_ranges[d]), Val(D))

    # Gather each rank's actual coarse global_ranges (handles non-uniform / 3-level local_ranges)
    ext_mat = zeros(Int, 2 * D, nr)
    for d in 1:D
        ext_mat[2 * d - 1, my_r + 1] = first(coarse_part.global_ranges[d])
        ext_mat[2 * d, my_r + 1] = last(coarse_part.global_ranges[d])
    end
    global_reduce!(ext_mat, +, comm)
    c_boxes = Vector{NTuple{D, UnitRange{Int}}}(undef, nr)
    c_ranks = collect(0:(nr - 1))
    for r_c in 0:(nr - 1)
        c_boxes[r_c + 1] = ntuple(d -> ext_mat[2 * d - 1, r_c + 1]:ext_mat[2 * d, r_c + 1], Val(D))
    end

    # Global coarse footprint c_own and halo-expanded c_need for each fine rank r_f
    f_own_boxes = Vector{NTuple{D, UnitRange{Int}}}(undef, nr)
    f_need_boxes = Vector{NTuple{D, UnitRange{Int}}}(undef, nr)
    for r_f in 0:(nr - 1)
        fc = _rank_coords(r_f, fine_procs)
        own_r = ntuple(Val(D)) do d
            sr = _split_1d(span_c[d], fine_procs[d], fc[d])
            g0 = first(global_p_ranges[d]) - 1
            (g0 + first(sr)):(g0 + last(sr))
        end
        f_own_boxes[r_f + 1] = own_r
        f_need_boxes[r_f + 1] = ntuple(d -> (first(own_r[d]) - h_c):(last(own_r[d]) + h_c), Val(D))
    end

    my_c_box = c_boxes[my_r + 1]
    my_c_off = coarse_part.index_offset
    my_f_own = f_own_boxes[my_r + 1]
    my_f_need = f_need_boxes[my_r + 1]
    my_stage_off = ntuple(d -> first(my_f_own[d]) - 1, Val(D))

    # Gather (coarse -> stage)
    gather_sends = _build_transfer_list(my_c_box, my_c_off, h_c, f_need_boxes, c_ranks)
    gather_recvs = _build_transfer_list(my_f_need, my_stage_off, h_c, c_boxes, c_ranks)

    # Scatter (stage interior c_own -> coarse)
    scatter_sends = _build_transfer_list(my_f_own, my_stage_off, h_c, c_boxes, c_ranks)
    scatter_recvs = _build_transfer_list(my_c_box, my_c_off, h_c, f_own_boxes, c_ranks)

    # Reflux exterior face scatter (stage c_ext on cf_mask faces -> coarse)
    reflux_sends = BoxTransfer{D}[]
    reflux_recvs = BoxTransfer{D}[]
    if has_reflux
        my_fc = _rank_coords(my_r, fine_procs)
        for f_id in 1:(2 * D)
            d = (f_id + 1) ÷ 2
            is_lo = isodd(f_id)
            if (is_lo && my_fc[d] == 0) || (!is_lo && my_fc[d] == fine_procs[d] - 1)
                face_box = ntuple(Val(D)) do ax
                    if ax == d
                        idx_ext = is_lo ? (first(my_f_own[d]) - 1) : (last(my_f_own[d]) + 1)
                        idx_ext:idx_ext
                    else
                        my_f_own[ax]
                    end
                end
                append!(reflux_sends, _build_transfer_list(face_box, my_stage_off, h_c, c_boxes, c_ranks))
            end
        end
        for r_f in 0:(nr - 1)
            fc = _rank_coords(r_f, fine_procs)
            f_own_r = f_own_boxes[r_f + 1]
            for f_id in 1:(2 * D)
                d = (f_id + 1) ÷ 2
                is_lo = isodd(f_id)
                if (is_lo && fc[d] == 0) || (!is_lo && fc[d] == fine_procs[d] - 1)
                    face_box = ntuple(Val(D)) do ax
                        if ax == d
                            idx_ext = is_lo ? (first(f_own_r[d]) - 1) : (last(f_own_r[d]) + 1)
                            idx_ext:idx_ext
                        else
                            f_own_r[ax]
                        end
                    end
                    ov = _intersect_boxes(my_c_box, face_box)
                    ov === nothing && continue
                    loc_r = ntuple(ax -> (h_c + first(ov[ax]) - my_c_off[ax]):(h_c + last(ov[ax]) - my_c_off[ax]), Val(D))
                    push!(reflux_recvs, BoxTransfer{D}(r_f, loc_r, prod(length, loc_r)))
                end
            end
        end
    end

    g_sp, g_sb, g_sc = _alloc_transfer_buffers(gather_sends, max_comp, FT)
    g_rp, g_rb, g_rc = _alloc_transfer_buffers(gather_recvs, max_comp, FT)
    s_sp, s_sb, s_sc = _alloc_transfer_buffers(scatter_sends, max_comp, FT)
    s_rp, s_rb, s_rc = _alloc_transfer_buffers(scatter_recvs, max_comp, FT)
    r_sp, r_sb, r_sc = _alloc_transfer_buffers(reflux_sends, max_comp, FT)
    r_rp, r_rb, r_rc = _alloc_transfer_buffers(reflux_recvs, max_comp, FT)

    return RepartitionPlan{D, FT, typeof(stage_sim)}(
        stage_sim, global_p_ranges, my_f_own,
        gather_sends, gather_recvs, scatter_sends, scatter_recvs, reflux_sends, reflux_recvs,
        g_sp, g_sb, g_sc, g_rp, g_rb, g_rc,
        s_sp, s_sb, s_sc, s_rp, s_rb, s_rc,
        r_sp, r_sb, r_sc, r_rp, r_rb, r_rc,
    )
end

function _pack_box!(buf::Vector{FT}, arr::Array{FT}, ranges::NTuple{D, UnitRange{Int}}, K::Int) where {D, FT}
    sz = size(arr)
    n_sp = prod(d -> sz[d], 1:D)
    flat = reshape(arr, n_sp, K)
    pos = 0
    if D == 1
        @inbounds for k in 1:K, ix in ranges[1]
            pos += 1
            buf[pos] = flat[ix, k]
        end
    elseif D == 2
        N1 = sz[1]
        @inbounds for k in 1:K, iy in ranges[2], ix in ranges[1]
            pos += 1
            buf[pos] = flat[ix + (iy - 1) * N1, k]
        end
    else
        N1 = sz[1]
        N12 = N1 * sz[2]
        @inbounds for k in 1:K, iz in ranges[3], iy in ranges[2], ix in ranges[1]
            pos += 1
            buf[pos] = flat[ix + (iy - 1) * N1 + (iz - 1) * N12, k]
        end
    end
    return pos
end

function _unpack_box!(arr::Array{FT}, buf::Vector{FT}, ranges::NTuple{D, UnitRange{Int}}, K::Int) where {D, FT}
    sz = size(arr)
    n_sp = prod(d -> sz[d], 1:D)
    flat = reshape(arr, n_sp, K)
    pos = 0
    if D == 1
        @inbounds for k in 1:K, ix in ranges[1]
            pos += 1
            flat[ix, k] = buf[pos]
        end
    elseif D == 2
        N1 = sz[1]
        @inbounds for k in 1:K, iy in ranges[2], ix in ranges[1]
            pos += 1
            flat[ix + (iy - 1) * N1, k] = buf[pos]
        end
    else
        N1 = sz[1]
        N12 = N1 * sz[2]
        @inbounds for k in 1:K, iz in ranges[3], iy in ranges[2], ix in ranges[1]
            pos += 1
            flat[ix + (iy - 1) * N1 + (iz - 1) * N12, k] = buf[pos]
        end
    end
    return nothing
end

function _transfer_array!(
        src_arr::AbstractArray{FT},
        dst_arr::AbstractArray{FT},
        sends::Vector{BoxTransfer{D}},
        recvs::Vector{BoxTransfer{D}},
        s_peers::Vector{Int}, s_bufs::Vector{Vector{FT}}, s_counts::Vector{Int},
        r_peers::Vector{Int}, r_bufs::Vector{Vector{FT}}, r_counts::Vector{Int},
        comm,
        tag::Int,
    ) where {D, FT}
    isempty(src_arr) && return nothing
    n_sp_s = prod(d -> size(src_arr, d), 1:D)
    K = div(length(src_arr), n_sp_s)
    if src_arr isa Array && dst_arr isa Array
        for i in eachindex(sends)
            s_counts[i] = _pack_box!(s_bufs[i], src_arr, sends[i].ranges, K)
        end
        for j in eachindex(recvs)
            r_counts[j] = recvs[j].n_cells * K
        end
        mpi_p2p_exchange!(s_peers, s_bufs, s_counts, r_peers, r_bufs, r_counts, comm; tag = tag)
        for j in eachindex(recvs)
            _unpack_box!(dst_arr, r_bufs[j], recvs[j].ranges, K)
        end
    else
        src_r = reshape(src_arr, ntuple(d -> size(src_arr, d), Val(D))..., K)
        dst_r = reshape(dst_arr, ntuple(d -> size(dst_arr, d), Val(D))..., K)
        for i in eachindex(sends)
            rng = sends[i].ranges
            n_copy = sends[i].n_cells * K
            if src_arr isa Array
                s_counts[i] = _pack_box!(s_bufs[i], src_arr, rng, K)
            else
                sub_h = Array(@view(src_r[rng..., :]))
                copyto!(s_bufs[i], 1, vec(sub_h), 1, n_copy)
                s_counts[i] = n_copy
            end
        end
        for j in eachindex(recvs)
            r_counts[j] = recvs[j].n_cells * K
        end
        mpi_p2p_exchange!(s_peers, s_bufs, s_counts, r_peers, r_bufs, r_counts, comm; tag = tag)
        for j in eachindex(recvs)
            rng = recvs[j].ranges
            if dst_arr isa Array
                _unpack_box!(dst_arr, r_bufs[j], rng, K)
            else
                sub_sz = (ntuple(d -> length(rng[d]), Val(D))..., K)
                n_copy = recvs[j].n_cells * K
                tmp_d = similar(dst_arr, FT, sub_sz)
                copyto!(tmp_d, reshape(@view(r_bufs[j][1:n_copy]), sub_sz))
                @view(dst_r[rng..., :]) .= tmp_d
            end
        end
    end
    return nothing
end

function _transfer_state!(
        src_state, src_par::Bool, dst_state, dst_par::Bool,
        sends, recvs, sp, sb, sc, rp, rb, rc, comm, tag_base::Int;
        include_b0::Bool = false,
    )
    _transfer_array!(active_src(src_state.f, src_par), active_src(dst_state.f, dst_par), sends, recvs, sp, sb, sc, rp, rb, rc, comm, tag_base + 1)
    if src_state.phi !== nothing && dst_state.phi !== nothing
        for k in eachindex(src_state.phi)
            _transfer_array!(active_src(src_state.phi[k], src_par), active_src(dst_state.phi[k], dst_par), sends, recvs, sp, sb, sc, rp, rb, rc, comm, tag_base + 1 + k)
        end
    end
    if src_state.h !== nothing && dst_state.h !== nothing
        _transfer_array!(active_src(src_state.h, src_par), active_src(dst_state.h, dst_par), sends, recvs, sp, sb, sc, rp, rb, rc, comm, tag_base + 4)
    end
    if src_state.g !== nothing && dst_state.g !== nothing
        _transfer_array!(active_src(src_state.g, src_par), active_src(dst_state.g, dst_par), sends, recvs, sp, sb, sc, rp, rb, rc, comm, tag_base + 5)
    end
    sf = src_state.fields
    df = dst_state.fields
    _transfer_array!(sf.rho, df.rho, sends, recvs, sp, sb, sc, rp, rb, rc, comm, tag_base + 6)
    _transfer_array!(sf.u, df.u, sends, recvs, sp, sb, sc, rp, rb, rc, comm, tag_base + 7)
    _transfer_array!(sf.p, df.p, sends, recvs, sp, sb, sc, rp, rb, rc, comm, tag_base + 8)
    !isempty(sf.T) && _transfer_array!(sf.T, df.T, sends, recvs, sp, sb, sc, rp, rb, rc, comm, tag_base + 9)
    !isempty(sf.E_tot) && _transfer_array!(sf.E_tot, df.E_tot, sends, recvs, sp, sb, sc, rp, rb, rc, comm, tag_base + 10)
    !isempty(sf.B) && _transfer_array!(sf.B, df.B, sends, recvs, sp, sb, sc, rp, rb, rc, comm, tag_base + 11)
    include_b0 && !isempty(sf.B0) && _transfer_array!(sf.B0, df.B0, sends, recvs, sp, sb, sc, rp, rb, rc, comm, tag_base + 12)
    !isempty(sf.psi) && _transfer_array!(sf.psi, df.psi, sends, recvs, sp, sb, sc, rp, rb, rc, comm, tag_base + 13)
    return nothing
end

function repartition_gather_coarse!(plan::RepartitionPlan, coarse_sim; include_b0::Bool = false)
    plan.stage.parity = coarse_sim.parity
    comm = coarse_sim.dist.comm
    _transfer_state!(
        coarse_sim.state, coarse_sim.parity, plan.stage.state, plan.stage.parity,
        plan.gather_sends, plan.gather_recvs,
        plan.g_send_peers, plan.g_send_bufs, plan.g_send_counts,
        plan.g_recv_peers, plan.g_recv_bufs, plan.g_recv_counts,
        comm, 700; include_b0 = include_b0,
    )
    return nothing
end

function repartition_scatter_coarse!(plan::RepartitionPlan, coarse_sim; include_reflux::Bool = false)
    comm = coarse_sim.dist.comm
    _transfer_state!(
        plan.stage.state, plan.stage.parity, coarse_sim.state, coarse_sim.parity,
        plan.scatter_sends, plan.scatter_recvs,
        plan.s_send_peers, plan.s_send_bufs, plan.s_send_counts,
        plan.s_recv_peers, plan.s_recv_bufs, plan.s_recv_counts,
        comm, 730,
    )
    if include_reflux && (!isempty(plan.reflux_sends) || !isempty(plan.reflux_recvs))
        _transfer_state!(
            plan.stage.state, plan.stage.parity, coarse_sim.state, coarse_sim.parity,
            plan.reflux_sends, plan.reflux_recvs,
            plan.r_send_peers, plan.r_send_bufs, plan.r_send_counts,
            plan.r_recv_peers, plan.r_recv_bufs, plan.r_recv_counts,
            comm, 760,
        )
    end
    return nothing
end

function repartition_sync_stage_u!(plan::RepartitionPlan, coarse_sim)
    comm = coarse_sim.dist.comm
    _transfer_array!(
        plan.stage.state.fields.u, coarse_sim.state.fields.u,
        plan.scatter_sends, plan.scatter_recvs,
        plan.s_send_peers, plan.s_send_bufs, plan.s_send_counts,
        plan.s_recv_peers, plan.s_recv_bufs, plan.s_recv_counts,
        comm, 790,
    )
    _transfer_array!(
        coarse_sim.state.fields.u, plan.stage.state.fields.u,
        plan.gather_sends, plan.gather_recvs,
        plan.g_send_peers, plan.g_send_bufs, plan.g_send_counts,
        plan.g_recv_peers, plan.g_recv_bufs, plan.g_recv_counts,
        comm, 791,
    )
    return nothing
end
