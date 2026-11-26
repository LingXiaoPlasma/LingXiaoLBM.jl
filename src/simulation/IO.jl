module SimulationIO

using Adapt: Adapt
using JLD2: jldopen
using KernelAbstractions: CPU, KernelAbstractions
using LingXiaoIO: LingXiaoIO
using ReadVTK: VTKFile, get_coordinates, get_data, get_point_data
using TimerOutputs: TimerOutput
using WriteVTK: pvtk_grid, vtk_grid, vtk_save
using ..Diagnostics: compute_current_density_field
using ..DistributedDomain:
    CartesianPartition,
    comm_rank,
    comm_size,
    comm_split,
    create_ghost_exchange,
    exchange_halos!,
    global_reduce,
    global_reduce!,
    mpi_barrier,
    mpi_has_cuda
using ..Distributions:
    MacroscopicFields,
    MagneticPopulationBuffer,
    PopulationBuffer,
    StateBundle,
    allocate_state_bundle
using ..FieldSplitting: populate_B0!
using ..Grids: UniformGrid, cell_coords, interior_ranges
using ..Ionosphere: IonosphereCoupler
using ..NestedRefinement:
    CoarseStageSim,
    NestedInactiveLevel,
    NestedLevel,
    NestedPatchGroup,
    build_reflux_register,
    build_repartition_plan
using ..SimulationModule: DistributedSimContext, Simulation, _is_vectorial
using ..Workspace: StepWorkspace

export VTKFieldData,
    save_checkpoint,
    load_checkpoint,
    write_vtk_fields,
    load_vtk_fields

const _IO_PKG = LingXiaoIO

@inline _as_host(a::Array) = a
@inline _as_host(a::AbstractArray) = Array(a)

function _to_backend_array(backend, host_arr::AbstractArray)
    if backend isa CPU
        return copy(host_arr)
    end
    dev = KernelAbstractions.allocate(backend, eltype(host_arr), size(host_arr)...)
    copyto!(dev, host_arr)
    return dev
end

function _iono_to_host(c::IonosphereCoupler{FT}) where {FT}
    h_d_Jr = _as_host(c.d_Jr)
    return IonosphereCoupler{FT, typeof(h_d_Jr)}(
        c.n_theta, c.n_phi, c.dtheta, c.dphi,
        c.r_iono, c.r_inner, c.r_sample, c.center,
        c.R_dip, c.dip_sign, c.omega_corot,
        c.couple_every, c.u_max, c.use_dip_factor, c.dirichlet_equator, c.tol, c.max_iter, c.sigma_ref,
        c.aurora_P, c.aurora_H, c.aurora_J0,
        copy(c.sin_th), copy(c.cos_th), copy(c.sin_th_face), copy(c.area_weight), c.total_area,
        copy(c.active),
        copy(c.s_tt_th_base), copy(c.s_tp_th_base), copy(c.s_tp_ph_base), copy(c.s_pp_ph_base),
        copy(c.s_tt_th), copy(c.s_tp_th), copy(c.s_tp_ph), copy(c.s_pp_ph),
        copy(c.inv_diag),
        copy(c.h_Jr), copy(h_d_Jr), copy(c.Phi), copy(c.E_theta), copy(c.E_phi),
        copy(c.rhs_v), copy(c.x_v), copy(c.r_v), copy(c.r0_v), copy(c.p_v),
        copy(c.v_v), copy(c.s_v), copy(c.t_v), copy(c.y_v), copy(c.z_v),
        copy(c.h_links_wall_u), copy(c.h_smap_wall_u),
        copy(c.h_links_hydro_kind), copy(c.h_links_cut_pos),
        copy(c.h_smap_hydro_kind), copy(c.h_smap_pos),
        c.last_iters, c.last_rel_res,
    )
end

function _iono_to_backend(c::IonosphereCoupler{FT}, obs, backend) where {FT}
    d_Jr = _to_backend_array(backend, c.h_Jr)
    h_links_wall_u = (obs !== nothing && backend isa CPU) ? (obs.links_f.wall_u::Matrix{FT}) : copy(c.h_links_wall_u)
    h_smap_wall_u = (obs !== nothing && backend isa CPU) ? (obs.solid_bmap.wall_u::Matrix{FT}) : copy(c.h_smap_wall_u)
    return IonosphereCoupler{FT, typeof(d_Jr)}(
        c.n_theta, c.n_phi, c.dtheta, c.dphi,
        c.r_iono, c.r_inner, c.r_sample, c.center,
        c.R_dip, c.dip_sign, c.omega_corot,
        c.couple_every, c.u_max, c.use_dip_factor, c.dirichlet_equator, c.tol, c.max_iter, c.sigma_ref,
        c.aurora_P, c.aurora_H, c.aurora_J0,
        copy(c.sin_th), copy(c.cos_th), copy(c.sin_th_face), copy(c.area_weight), c.total_area,
        copy(c.active),
        copy(c.s_tt_th_base), copy(c.s_tp_th_base), copy(c.s_tp_ph_base), copy(c.s_pp_ph_base),
        copy(c.s_tt_th), copy(c.s_tp_th), copy(c.s_tp_ph), copy(c.s_pp_ph),
        copy(c.inv_diag),
        copy(c.h_Jr), d_Jr, copy(c.Phi), copy(c.E_theta), copy(c.E_phi),
        copy(c.rhs_v), copy(c.x_v), copy(c.r_v), copy(c.r0_v), copy(c.p_v),
        copy(c.v_v), copy(c.s_v), copy(c.t_v), copy(c.y_v), copy(c.z_v),
        h_links_wall_u, h_smap_wall_u,
        copy(c.h_links_hydro_kind), copy(c.h_links_cut_pos),
        copy(c.h_smap_hydro_kind), copy(c.h_smap_pos),
        c.last_iters, c.last_rel_res,
    )
end

function _pack_sim_dict(
        sim::Simulation{D, C, FT, HasMHD, SplitB0};
        metadata::Union{Nothing, AbstractDict} = nothing,
    ) where {D, C, FT, HasMHD, SplitB0}
    f_a = _as_host(sim.state.f.a)
    f_b = _as_host(sim.state.f.b)
    phi_pairs = sim.state.phi === nothing ? nothing :
        Tuple((_as_host(p.a), _as_host(p.b)) for p in sim.state.phi)
    h_pair = sim.state.h === nothing ? nothing : (_as_host(sim.state.h.a), _as_host(sim.state.h.b))
    g_pair = sim.state.g === nothing ? nothing : (_as_host(sim.state.g.a), _as_host(sim.state.g.b))

    fld = sim.state.fields
    fields_host = Dict{String, Any}(
        "rho" => _as_host(fld.rho),
        "u" => _as_host(fld.u),
        "p" => _as_host(fld.p),
        "T" => _as_host(fld.T),
        "E_tot" => _as_host(fld.E_tot),
        "B" => _as_host(fld.B),
        "B0" => _as_host(fld.B0),
        "psi" => _as_host(fld.psi),
        "shock_sensor" => _as_host(fld.shock_sensor),
    )

    grad_u_h = _as_host(sim.work.grad_u)
    floor_hits_h = _as_host(sim.work.floor_hits)
    bcs_host = Adapt.adapt(Array, sim.bcs)
    obs_host = sim.obstacles === nothing ? nothing : Adapt.adapt(Array, sim.obstacles)

    qm_val = sim.state.g === nothing ? 0 : size(g_pair[1], D + 1)
    cm_val = sim.state.g === nothing ? 0 : size(g_pair[1], D + 2)

    meta_dict = metadata === nothing ? copy(sim.metadata) : Dict{String, Any}(metadata)

    params = Dict{String, Any}(
        "D" => D,
        "C" => C,
        "FT" => FT,
        "HasMHD" => HasMHD,
        "SplitB0" => SplitB0,
        "use_ka_on_cpu" => sim.use_ka_on_cpu,
        "parity" => sim.parity,
        "t" => sim.t,
        "step" => sim.step,
        "dt" => sim.dt,
        "tau_g" => sim.tau_g,
        "inv_mu0" => sim.inv_mu0,
        "hall_di" => sim.hall_di,
        "tau_psi" => sim.tau_psi,
        "glm_ch2" => sim.glm_ch2,
        "glm_damping" => sim.glm_damping,
        "enable_timer" => sim.timer !== nothing,
        "gpu_aware_mpi" => sim.dist === nothing ? false : sim.dist.exchange.gpu_aware,
        "qm_val" => qm_val,
        "cm_val" => cm_val,
    )

    iono_host = sim.ionosphere === nothing ? nothing : _iono_to_host(sim.ionosphere)
    function _pack_one_fine(lvl)
        if lvl isa NestedInactiveLevel
            return Dict{String, Any}(
                "inactive" => true,
                "n_sub_levels" => lvl.n_sub_levels,
                "n_finest_patches" => lvl.n_finest_patches,
            )
        else
            return Dict{String, Any}(
                "inactive" => false,
                "sim" => _pack_sim_dict(lvl.sim),
                "parent_ranges" => lvl.parent_ranges,
                "tau_ratio" => lvl.tau_ratio,
                "inv_tau_ratio" => lvl.inv_tau_ratio,
                "cf_mask" => lvl.cf_mask,
                "has_reflux" => lvl.reflux !== nothing,
                "has_repartition" => lvl.repartition !== nothing,
                "rep_global_p_ranges" => lvl.repartition === nothing ? nothing : lvl.repartition.global_p_ranges,
                "rep_c_own_global" => lvl.repartition === nothing ? nothing : lvl.repartition.c_own_global,
            )
        end
    end
    fine_ckpt = if sim.fine === nothing
        nothing
    elseif sim.fine isa NestedPatchGroup
        Dict{String, Any}(
            "patch_group" => true,
            "patches" => [_pack_one_fine(p) for p in sim.fine.patches],
        )
    else
        _pack_one_fine(sim.fine)
    end

    return Dict{String, Any}(
        "params" => params,
        "grid" => sim.grid,
        "lattice" => sim.lattice,
        "transverse_lattice" => sim.transverse_lattice,
        "magnetic_lattice" => sim.magnetic_lattice,
        "collision" => sim.collision,
        "forcing" => sim.forcing,
        "forcing_scheme" => sim.forcing_scheme,
        "les" => sim.les,
        "bcs_host" => bcs_host,
        "obs_host" => obs_host,
        "field_splitting" => sim.field_splitting,
        "comp_params" => sim.comp_params,
        "units" => sim.units,
        "iono_host" => iono_host,
        "fine_ckpt" => fine_ckpt,
        "partition" => sim.dist === nothing ? nothing : sim.dist.partition,
        "f_a" => f_a,
        "f_b" => f_b,
        "phi_pairs" => phi_pairs,
        "h_pair" => h_pair,
        "g_pair" => g_pair,
        "fields_host" => fields_host,
        "grad_u_h" => grad_u_h,
        "floor_hits_h" => floor_hits_h,
        "meta_dict" => meta_dict,
    )
end

"""
    save_checkpoint(sim::Simulation, filepath::AbstractString; metadata=nothing) -> String
    save_checkpoint(filepath::AbstractString, sim::Simulation; metadata=nothing) -> String

Serialize complete `Simulation` state (all double-buffered populations, macroscopic fields,
workspace, boundaries, obstacles, ionosphere, nested refinement levels, units, and step
counters) to a lossless `JLD2` file. For distributed MPI simulations (`sim.dist !== nothing`),
each rank writes a shard `<stem>_rank<rrrr>.jld2` and rank 0 writes a lightweight manifest at
`filepath.jld2`.
"""
function save_checkpoint(
        sim::Simulation{D, C, FT, HasMHD, SplitB0},
        filepath::AbstractString;
        metadata::Union{Nothing, AbstractDict} = nothing,
    ) where {D, C, FT, HasMHD, SplitB0}
    out_path = endswith(filepath, ".jld2") ? String(filepath) : String(filepath) * ".jld2"
    if sim.dist === nothing
        d = _pack_sim_dict(sim; metadata = metadata)
        jldopen(out_path, "w") do f
            for (k, v) in d
                f[k] = v
            end
        end
        return out_path
    end

    part = sim.dist.partition
    comm = sim.dist.comm
    rk = part.rank
    nr = part.n_ranks
    parent_dir = dirname(out_path)
    if rk == 0 && !isempty(parent_dir)
        mkpath(parent_dir)
    end
    comm !== nothing && mpi_barrier(comm)

    stem = out_path[1:(end - 5)]
    shard_path = "$(stem)_rank$(lpad(rk, 4, '0')).jld2"
    d = _pack_sim_dict(sim; metadata = metadata)
    jldopen(shard_path, "w") do f
        for (k, v) in d
            f[k] = v
        end
    end

    if rk == 0
        meta_dict = metadata === nothing ? copy(sim.metadata) : Dict{String, Any}(metadata)
        jldopen(out_path, "w") do f
            f["is_distributed"] = true
            f["n_ranks"] = nr
            f["procs"] = part.procs
            f["global_N"] = part.global_N
            f["t"] = sim.t
            f["step"] = sim.step
            f["meta_dict"] = meta_dict
        end
    end
    comm !== nothing && mpi_barrier(comm)
    return out_path
end

function save_checkpoint(
        filepath::AbstractString,
        sim::Simulation;
        metadata::Union{Nothing, AbstractDict} = nothing,
    )
    return save_checkpoint(sim, filepath; metadata = metadata)
end

"""
    load_checkpoint(filepath::AbstractString, backend=CPU(); comm=nothing, use_ka_on_cpu=nothing) -> Simulation

Restore a complete `Simulation` saved by `save_checkpoint` onto `backend`, preserving exact
binary population states (`L∞ == 0.0` restart parity). For distributed MPI checkpoints, pass
the active communicator via `comm` with `comm_size(comm)` matching the saved rank count.
"""
function load_checkpoint(
        filepath::AbstractString,
        backend = CPU();
        comm = nothing,
        use_ka_on_cpu::Union{Nothing, Bool} = nothing,
    )
    in_path = isfile(filepath) ? String(filepath) :
        (isfile(String(filepath) * ".jld2") ? String(filepath) * ".jld2" : String(filepath))
    !isfile(in_path) && Base.systemerror(:open, true; extrainfo = "Checkpoint file not found: $in_path")

    data = jldopen(in_path, "r") do f
        Dict{String, Any}(k => f[k] for k in keys(f))
    end
    is_dist_ckpt = get(data, "is_distributed", false)::Bool
    if !is_dist_ckpt
        if comm !== nothing && comm_size(comm) > 1
            throw(
                ArgumentError(
                    "Checkpoint '$in_path' is a single-rank checkpoint and cannot be loaded onto $(comm_size(comm)) MPI ranks.",
                ),
            )
        end
        return _unpack_sim_dict(data, backend; comm = nothing, use_ka_on_cpu = use_ka_on_cpu)
    end

    comm !== nothing || throw(
        ArgumentError(
            "Checkpoint '$in_path' is a distributed ($(data["n_ranks"])-rank) checkpoint; pass `comm` to `load_checkpoint`.",
        ),
    )
    nr_saved = data["n_ranks"]::Int
    nr_cur = comm_size(comm)
    nr_cur == nr_saved || throw(
        ArgumentError(
            "Checkpoint '$in_path' was saved with $nr_saved ranks, but comm has $nr_cur ranks.",
        ),
    )
    stem = endswith(in_path, ".jld2") ? in_path[1:(end - 5)] : in_path
    rk = comm_rank(comm)
    shard_path = "$(stem)_rank$(lpad(rk, 4, '0')).jld2"
    !isfile(shard_path) &&
        Base.systemerror(:open, true; extrainfo = "Distributed checkpoint shard not found: $shard_path")
    shard_data = jldopen(shard_path, "r") do f
        Dict{String, Any}(k => f[k] for k in keys(f))
    end
    return _unpack_sim_dict(shard_data, backend; comm = comm, use_ka_on_cpu = use_ka_on_cpu)
end

function _unpack_sim_dict(
        data::Dict{String, Any},
        backend = CPU();
        comm = nothing,
        use_ka_on_cpu::Union{Nothing, Bool} = nothing,
    )

    params = data["params"]
    D = params["D"]::Int
    C = params["C"]::Int
    FT = params["FT"]::DataType
    HasMHD = params["HasMHD"]::Bool
    SplitB0 = params["SplitB0"]::Bool
    use_ka = use_ka_on_cpu === nothing ? (params["use_ka_on_cpu"]::Bool) : use_ka_on_cpu

    grid = data["grid"]
    lat = data["lattice"]
    lat_t = data["transverse_lattice"]
    lat_m = data["magnetic_lattice"]
    coll = data["collision"]
    forcing = data["forcing"]
    forcing_scheme = data["forcing_scheme"]
    les = data["les"]
    bcs_host = data["bcs_host"]
    obs_host = data["obs_host"]
    field_splitting = data["field_splitting"]
    cparams = data["comp_params"]
    units = data["units"]

    bcs = Adapt.adapt(backend, bcs_host)
    obs = obs_host === nothing ? nothing : Adapt.adapt(backend, obs_host)

    f_a_dev = _to_backend_array(backend, data["f_a"])
    f_b_dev = _to_backend_array(backend, data["f_b"])
    Qf = length(lat.w)
    f_buf = if ndims(f_a_dev) == D + 2
        Mf = size(f_a_dev, D + 2)
        MagneticPopulationBuffer{D, Qf, Mf, FT, typeof(f_a_dev)}(f_a_dev, f_b_dev)
    else
        PopulationBuffer{D, Qf, FT, typeof(f_a_dev)}(f_a_dev, f_b_dev)
    end

    phi_pairs = data["phi_pairs"]
    phi_buf = if phi_pairs === nothing
        nothing
    else
        Qt = length(lat_t.w)
        ntuple(length(phi_pairs)) do m
            pa, pb = phi_pairs[m]
            pa_d = _to_backend_array(backend, pa)
            pb_d = _to_backend_array(backend, pb)
            PopulationBuffer{D, Qt, FT, typeof(pa_d)}(pa_d, pb_d)
        end
    end

    h_pair = data["h_pair"]
    h_buf = if h_pair === nothing
        nothing
    else
        ha_d = _to_backend_array(backend, h_pair[1])
        hb_d = _to_backend_array(backend, h_pair[2])
        PopulationBuffer{D, Qf, FT, typeof(ha_d)}(ha_d, hb_d)
    end

    g_pair = data["g_pair"]
    g_buf = if g_pair === nothing
        nothing
    else
        Qm = params["qm_val"]::Int
        Cm = params["cm_val"]::Int
        ga_d = _to_backend_array(backend, g_pair[1])
        gb_d = _to_backend_array(backend, g_pair[2])
        MagneticPopulationBuffer{D, Qm, Cm, FT, typeof(ga_d)}(ga_d, gb_d)
    end

    fh = data["fields_host"]
    rho_d = _to_backend_array(backend, fh["rho"])
    u_d = _to_backend_array(backend, fh["u"])
    p_d = _to_backend_array(backend, fh["p"])
    T_d = _to_backend_array(backend, fh["T"])
    Etot_d = _to_backend_array(backend, fh["E_tot"])
    B_d = _to_backend_array(backend, fh["B"])
    B0_d = _to_backend_array(backend, fh["B0"])
    psi_d = _to_backend_array(backend, fh["psi"])
    sensor_d = _to_backend_array(backend, fh["shock_sensor"])

    fields = MacroscopicFields{D, C, FT, typeof(rho_d), typeof(u_d)}(
        rho_d, u_d, p_d, T_d, Etot_d, B_d, B0_d, psi_d, sensor_d,
    )
    state = StateBundle{
        D,
        C,
        FT,
        typeof(f_buf),
        typeof(phi_buf),
        typeof(h_buf),
        typeof(g_buf),
        typeof(fields),
    }(
        f_buf, phi_buf, h_buf, g_buf, fields,
    )

    grad_u_d = _to_backend_array(backend, data["grad_u_h"])
    need_fw = cparams !== nothing && cparams.c_filter > zero(FT)
    filt_w_d = KernelAbstractions.zeros(backend, FT, (need_fw ? grid.N_tot : ntuple(_ -> 0, D))...)
    floor_hits_d = _to_backend_array(backend, data["floor_hits_h"])
    work = StepWorkspace{D, C, FT, typeof(grad_u_d), typeof(filt_w_d), typeof(floor_hits_d)}(
        grad_u_d, filt_w_d, floor_hits_d,
    )

    timer = (params["enable_timer"]::Bool) ? TimerOutput() : nothing
    part = get(data, "partition", nothing)
    dist_ctx = if part !== nothing && comm !== nothing
        part_t = part::CartesianPartition{D, FT}
        is_vec = cparams !== nothing && _is_vectorial(cparams)
        use_glm = HasMHD && !isempty(fields.psi)
        max_comp = max(
            is_vec ? length(lat.w) * (C + 2) : length(lat.w),
            (C > D && !is_vec) ? length(lat_t.w) : 1,
            HasMHD ? length(lat_m.w) * (use_glm ? C + 1 : C) : 1,
            C,
        )
        req_gpu_mpi = get(params, "gpu_aware_mpi", false)::Bool
        use_gpu_mpi = req_gpu_mpi && !(backend isa CPU) && mpi_has_cuda(comm)
        ex = create_ghost_exchange(grid, backend; max_comp = max_comp, gpu_aware = use_gpu_mpi)
        h_grid = grid.halo
        stab_bounds = ntuple(Val(D)) do d
            lo_d = first(part_t.global_ranges[d]) > 1 ? h_grid : (h_grid + 1)
            hi_d = last(part_t.global_ranges[d]) < part_t.global_N[d] ? (h_grid + grid.N[d] + 1) : (h_grid + grid.N[d])
            (lo_d, hi_d)
        end
        DistributedSimContext{D, FT, typeof(part_t), typeof(ex), typeof(comm)}(
            part_t, ex, comm, stab_bounds,
        )
    else
        nothing
    end
    iono_host = get(data, "iono_host", nothing)
    iono = iono_host === nothing ? nothing : _iono_to_backend(iono_host, obs, backend)
    function _unpack_one_fine(fc)
        is_inactive = get(fc, "inactive", false)::Bool
        child_comm = if comm !== nothing
            n_act = global_reduce(is_inactive ? 0 : 1, +, comm)
            if n_act < comm_size(comm)
                sub_rk = is_inactive ? 0 : (fc["sim"]["partition"]::CartesianPartition).rank
                comm_split(comm, is_inactive ? -1 : 1, sub_rk)
            else
                comm
            end
        else
            nothing
        end
        if is_inactive
            return NestedInactiveLevel{D}(
                fc["n_sub_levels"]::Int, get(fc, "n_finest_patches", 1)::Int,
            )
        end
        f_sim = _unpack_sim_dict(fc["sim"], backend; comm = child_comm, use_ka_on_cpu = use_ka_on_cpu)
        p_ranges_f = fc["parent_ranges"]::NTuple{D, UnitRange{Int}}
        cf_mask = get(fc, "cf_mask", ntuple(_ -> true, Val(6)))::NTuple{6, Bool}
        has_reflux = get(fc, "has_reflux", false)::Bool
        reflux_reg = has_reflux ?
            build_reflux_register(p_ranges_f, lat, lat_m, C + 2, C, HasMHD, backend, FT) : nothing
        has_rep = get(fc, "has_repartition", false)::Bool
        rep_plan = if has_rep && dist_ctx !== nothing
            g_pr = fc["rep_global_p_ranges"]::NTuple{D, UnitRange{Int}}
            c_own_g = fc["rep_c_own_global"]::NTuple{D, UnitRange{Int}}
            part_p = dist_ctx.partition
            fine_procs_r = f_sim.dist.partition.procs
            stage_N = ntuple(d -> length(c_own_g[d]), Val(D))
            stage_orig = ntuple(d -> part_p.global_origin[d] + FT(first(c_own_g[d]) - 1) * grid.dx, Val(D))
            stage_bnds = ntuple(d -> (stage_orig[d], stage_orig[d] + FT(stage_N[d]) * grid.dx), Val(D))
            stage_grid = UniformGrid(stage_N; halo = grid.halo, origin = stage_orig, bounds = stage_bnds, dx = grid.dx, FT = FT)
            is_vec_r = cparams !== nothing && _is_vectorial(cparams)
            use_glm_r = HasMHD && !isempty(fields.psi)
            stage_state = allocate_state_bundle(
                backend, stage_grid, lat, Val(C);
                lat_trans = (C > D && !is_vec_r) ? lat_t : nothing,
                lat_m = HasMHD ? lat_m : nothing,
                compressible = cparams !== nothing,
                mhd = HasMHD,
                field_splitting = SplitB0,
                glm = use_glm_r,
                shock_sensor = false,
                vectorial = is_vec_r,
            )
            if HasMHD && SplitB0
                populate_B0!(
                    stage_state.fields.B0, stage_grid, field_splitting, Val(C);
                    global_origin = part_p.global_origin,
                    index_offset = ntuple(d -> first(c_own_g[d]) - 1, Val(D)),
                )
            end
            stage_sim = CoarseStageSim(
                stage_grid, lat, lat_t, lat_m, stage_state, coll, forcing, cparams,
                params["inv_mu0"]::FT, backend, work, nothing, nothing, use_ka, params["parity"]::Bool,
            )
            max_comp_r = max(
                is_vec_r ? length(lat.w) * (C + 2) : length(lat.w),
                (C > D && !is_vec_r) ? length(lat_t.w) : 1,
                HasMHD ? length(lat_m.w) * (use_glm_r ? C + 1 : C) : 1,
                C,
            )
            build_repartition_plan(part_p, comm, fine_procs_r, g_pr, stage_sim, has_reflux, max_comp_r, FT)
        else
            nothing
        end
        return NestedLevel{D, typeof(f_sim), FT}(
            f_sim,
            p_ranges_f,
            fc["tau_ratio"]::FT,
            fc["inv_tau_ratio"]::FT,
            cf_mask,
            reflux_reg,
            rep_plan,
        )
    end
    fine_ckpt = get(data, "fine_ckpt", nothing)
    fine_lvl = if fine_ckpt === nothing
        nothing
    elseif get(fine_ckpt, "patch_group", false)::Bool
        p_tup = Tuple(_unpack_one_fine(fc) for fc in fine_ckpt["patches"])
        NestedPatchGroup{D, typeof(p_tup)}(p_tup)
    else
        _unpack_one_fine(fine_ckpt)
    end

    return Simulation{
        D,
        C,
        FT,
        HasMHD,
        SplitB0,
        typeof(grid),
        typeof(lat),
        typeof(lat_t),
        typeof(lat_m),
        typeof(state),
        typeof(coll),
        typeof(forcing),
        typeof(forcing_scheme),
        typeof(les),
        typeof(bcs),
        typeof(obs),
        typeof(field_splitting),
        typeof(units),
        typeof(backend),
        typeof(work),
        typeof(cparams),
        typeof(dist_ctx),
        typeof(iono),
        typeof(fine_lvl),
    }(
        grid,
        lat,
        lat_t,
        lat_m,
        state,
        coll,
        forcing,
        forcing_scheme,
        les,
        bcs,
        obs,
        field_splitting,
        params["tau_g"]::FT,
        params["inv_mu0"]::FT,
        get(params, "hall_di", zero(FT))::FT,
        get(params, "tau_psi", params["tau_g"])::FT,
        get(params, "glm_ch2", cparams !== nothing ? cparams.glm_ch2 : lat_m.cs2)::FT,
        get(params, "glm_damping", cparams !== nothing ? cparams.glm_damping : one(FT))::FT,
        cparams,
        units,
        backend,
        work,
        dist_ctx,
        iono,
        fine_lvl,
        use_ka,
        params["parity"]::Bool,
        params["t"]::FT,
        params["step"]::Int,
        params["dt"]::FT,
        timer,
        data["meta_dict"]::Dict{String, Any},
    )
end

@inline function _pack_vtk_scalar(arr::AbstractArray, ir::Tuple, dims3::NTuple{3, Int})
    sl = _as_host(arr)[ir...]
    return reshape(Float64.(sl), dims3)
end

function _pack_vtk_vec3(
        arr::AbstractArray, ir::Tuple, dims3::NTuple{3, Int}, D::Int, C::Int
    )
    h_arr = _as_host(arr)
    Nx, Ny, Nz = dims3
    out = zeros(Float64, 3, Nx, Ny, Nz)
    cmax = min(C, 3)
    if D == 1
        @inbounds for ix in 1:Nx, c in 1:cmax
            out[c, ix, 1, 1] = Float64(h_arr[ir[1][ix], c])
        end
    elseif D == 2
        @inbounds for iy in 1:Ny, ix in 1:Nx, c in 1:cmax
            out[c, ix, iy, 1] = Float64(h_arr[ir[1][ix], ir[2][iy], c])
        end
    else
        @inbounds for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, c in 1:cmax
            out[c, ix, iy, iz] = Float64(h_arr[ir[1][ix], ir[2][iy], ir[3][iz], c])
        end
    end
    return out
end

function _pack_vtk_vec3_sum(
        arr1::AbstractArray, arr2::AbstractArray, ir::Tuple, dims3::NTuple{3, Int}, D::Int, C::Int
    )
    h1 = _as_host(arr1)
    h2 = _as_host(arr2)
    Nx, Ny, Nz = dims3
    out = zeros(Float64, 3, Nx, Ny, Nz)
    cmax = min(C, 3)
    if D == 1
        @inbounds for ix in 1:Nx, c in 1:cmax
            out[c, ix, 1, 1] = Float64(h1[ir[1][ix], c] + h2[ir[1][ix], c])
        end
    elseif D == 2
        @inbounds for iy in 1:Ny, ix in 1:Nx, c in 1:cmax
            out[c, ix, iy, 1] = Float64(h1[ir[1][ix], ir[2][iy], c] + h2[ir[1][ix], ir[2][iy], c])
        end
    else
        @inbounds for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, c in 1:cmax
            out[c, ix, iy, iz] = Float64(h1[ir[1][ix], ir[2][iy], ir[3][iz], c] + h2[ir[1][ix], ir[2][iy], ir[3][iz], c])
        end
    end
    return out
end

function _pack_vtk_int_vec3(arr::Array{FT}, dims3::NTuple{3, Int}, D::Int) where {FT}
    Nx, Ny, Nz = dims3
    out = zeros(Float64, 3, Nx, Ny, Nz)
    if D == 1
        @inbounds for ix in 1:Nx, c in 1:3
            out[c, ix, 1, 1] = Float64(arr[ix, c])
        end
    elseif D == 2
        @inbounds for iy in 1:Ny, ix in 1:Nx, c in 1:3
            out[c, ix, iy, 1] = Float64(arr[ix, iy, c])
        end
    else
        @inbounds for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, c in 1:3
            out[c, ix, iy, iz] = Float64(arr[ix, iy, iz, c])
        end
    end
    return out
end

function _write_vtk_single_level(
        sim::Simulation{D, C, FT, HasMHD, SplitB0}, clean_path::AbstractString
    ) where {D, C, FT, HasMHD, SplitB0}
    fld = sim.state.fields
    if sim.dist === nothing
        cc = cell_coords(sim.grid)
        x_pts = collect(Float64, cc[1])
        y_pts = D >= 2 ? collect(Float64, cc[2]) : [0.0]
        z_pts = D == 3 ? collect(Float64, cc[3]) : [0.0]
        dims3 = (length(x_pts), length(y_pts), length(z_pts))
        ir = interior_ranges(sim.grid)

        vtk = vtk_grid(clean_path, x_pts, y_pts, z_pts)
        vtk["rho"] = _pack_vtk_scalar(fld.rho, ir, dims3)
        vtk["p"] = _pack_vtk_scalar(fld.p, ir, dims3)
        vtk["u"] = _pack_vtk_vec3(fld.u, ir, dims3, D, C)

        if sim.comp_params !== nothing
            vtk["T"] = _pack_vtk_scalar(fld.T, ir, dims3)
            vtk["E_tot"] = _pack_vtk_scalar(fld.E_tot, ir, dims3)
        end
        if HasMHD
            vtk["B"] = _pack_vtk_vec3(fld.B, ir, dims3, D, C)
            J_arr = compute_current_density_field(sim)
            vtk["J"] = _pack_vtk_int_vec3(J_arr, dims3, D)
            if SplitB0
                vtk["B0"] = _pack_vtk_vec3(fld.B0, ir, dims3, D, C)
                vtk["B_tot"] = _pack_vtk_vec3_sum(fld.B, fld.B0, ir, dims3, D, C)
            end
        end
        if !isempty(fld.psi)
            vtk["psi"] = _pack_vtk_scalar(fld.psi, ir, dims3)
        end
        if !isempty(fld.shock_sensor)
            vtk["shock_sensor"] = _pack_vtk_scalar(fld.shock_sensor, ir, dims3)
        end
        if sim.obstacles !== nothing
            vtk["solid_mask"] = _pack_vtk_scalar(sim.obstacles.solid_mask, ir, dims3)
        end
        vtk["time"] = Float64(sim.t)
        vtk["step"] = Float64(sim.step)
        return vtk_save(vtk)
    end

    part = sim.dist.partition
    ex = sim.dist.exchange
    comm = sim.dist.comm
    rk = part.rank
    nr = part.n_ranks
    use_ka = sim.use_ka_on_cpu

    # Sync macroscopic halos so the +1 overlap layer on internal rank seams is exact
    if comm !== nothing
        exchange_halos!(fld.rho, ex, part, comm, sim.backend; use_ka = use_ka, tag_base = 810)
        exchange_halos!(fld.p, ex, part, comm, sim.backend; use_ka = use_ka, tag_base = 820)
        exchange_halos!(fld.u, ex, part, comm, sim.backend; use_ka = use_ka, tag_base = 830)
        if sim.comp_params !== nothing
            exchange_halos!(fld.T, ex, part, comm, sim.backend; use_ka = use_ka, tag_base = 840)
            !isempty(fld.E_tot) &&
                exchange_halos!(fld.E_tot, ex, part, comm, sim.backend; use_ka = use_ka, tag_base = 850)
        end
        if HasMHD
            exchange_halos!(fld.B, ex, part, comm, sim.backend; use_ka = use_ka, tag_base = 860)
        end
        !isempty(fld.psi) &&
            exchange_halos!(fld.psi, ex, part, comm, sim.backend; use_ka = use_ka, tag_base = 870)
        !isempty(fld.shock_sensor) &&
            exchange_halos!(fld.shock_sensor, ex, part, comm, sim.backend; use_ka = use_ka, tag_base = 880)
    end

    h = sim.grid.halo
    ext_d = ntuple(Val(D)) do d
        lo_g = first(part.global_ranges[d])
        hi_g = last(part.global_ranges[d])
        has_hi = hi_g < part.global_N[d]
        lo_g:(has_hi ? hi_g + 1 : hi_g)
    end
    loc_ir = ntuple(d -> (h + 1):(h + length(ext_d[d])), Val(D))
    ext_3 = (ext_d[1], D >= 2 ? ext_d[2] : (1:1), D == 3 ? ext_d[3] : (1:1))

    ext_mat = zeros(Int, 6, nr)
    ext_mat[1, rk + 1] = first(ext_3[1])
    ext_mat[2, rk + 1] = last(ext_3[1])
    ext_mat[3, rk + 1] = first(ext_3[2])
    ext_mat[4, rk + 1] = last(ext_3[2])
    ext_mat[5, rk + 1] = first(ext_3[3])
    ext_mat[6, rk + 1] = last(ext_3[3])
    comm !== nothing && global_reduce!(ext_mat, +, comm)
    extents = NTuple{3, UnitRange{Int}}[
        (ext_mat[1, r]:ext_mat[2, r], ext_mat[3, r]:ext_mat[4, r], ext_mat[5, r]:ext_mat[6, r]) for r in 1:nr
    ]

    dx = Float64(sim.grid.dx)
    x_pts = [Float64(part.global_origin[1]) + (Float64(i) - 0.5) * dx for i in ext_d[1]]
    y_pts = D >= 2 ? [Float64(part.global_origin[2]) + (Float64(j) - 0.5) * dx for j in ext_d[2]] : [0.0]
    z_pts = D == 3 ? [Float64(part.global_origin[3]) + (Float64(k) - 0.5) * dx for k in ext_d[3]] : [0.0]
    dims3 = (length(x_pts), length(y_pts), length(z_pts))

    if rk == 0
        mkpath(clean_path)
    end
    comm !== nothing && mpi_barrier(comm)

    vtk = pvtk_grid(clean_path, x_pts, y_pts, z_pts; part = rk + 1, extents = extents, ismain = (rk == 0))
    vtk["rho"] = _pack_vtk_scalar(fld.rho, loc_ir, dims3)
    vtk["p"] = _pack_vtk_scalar(fld.p, loc_ir, dims3)
    vtk["u"] = _pack_vtk_vec3(fld.u, loc_ir, dims3, D, C)

    if sim.comp_params !== nothing
        vtk["T"] = _pack_vtk_scalar(fld.T, loc_ir, dims3)
        vtk["E_tot"] = _pack_vtk_scalar(fld.E_tot, loc_ir, dims3)
    end
    if HasMHD
        vtk["B"] = _pack_vtk_vec3(fld.B, loc_ir, dims3, D, C)
        J_int = compute_current_density_field(sim)
        J_pad = zeros(FT, sim.grid.N_tot..., 3)
        ir_base = interior_ranges(sim.grid)
        J_pad[ir_base..., :] .= J_int
        if comm !== nothing
            if sim.backend isa CPU
                exchange_halos!(J_pad, ex, part, comm, sim.backend; use_ka = use_ka, tag_base = 890)
            else
                J_dev = _to_backend_array(sim.backend, J_pad)
                exchange_halos!(J_dev, ex, part, comm, sim.backend; use_ka = use_ka, tag_base = 890)
                copyto!(J_pad, _as_host(J_dev))
            end
        end
        vtk["J"] = _pack_vtk_vec3(J_pad, loc_ir, dims3, D, 3)
        if SplitB0
            vtk["B0"] = _pack_vtk_vec3(fld.B0, loc_ir, dims3, D, C)
            vtk["B_tot"] = _pack_vtk_vec3_sum(fld.B, fld.B0, loc_ir, dims3, D, C)
        end
    end
    if !isempty(fld.psi)
        vtk["psi"] = _pack_vtk_scalar(fld.psi, loc_ir, dims3)
    end
    if !isempty(fld.shock_sensor)
        vtk["shock_sensor"] = _pack_vtk_scalar(fld.shock_sensor, loc_ir, dims3)
    end
    if sim.obstacles !== nothing
        vtk["solid_mask"] = _pack_vtk_scalar(sim.obstacles.solid_mask, loc_ir, dims3)
    end
    vtk["time"] = Float64(sim.t)
    vtk["step"] = Float64(sim.step)
    written = vtk_save(vtk)
    comm !== nothing && mpi_barrier(comm)
    return written
end

"""
    write_vtk_fields(sim::Simulation, filepath::AbstractString) -> Vector{String}
    write_vtk_fields(filepath::AbstractString, sim::Simulation) -> Vector{String}

Export interior macroscopic fields (`rho`, `p`, `u`, plus active `T`, `E_tot`, `B`, `B0`,
`B_tot`, `J`, `psi`, `shock_sensor`, `solid_mask`) in `Float64` to `.vtr` (serial) or
parallel `.pvtr` + per-rank `.vtr` (distributed MPI) VTK rectilinear grid file(s) and return
the written filename(s). For multi-level nested simulations (`sim.fine !== nothing`), exports
level 0 to `filepath.{vtr,pvtr}` and each refined level `l >= 1` to `<filepath>_L<l>.{vtr,pvtr}`.
"""
function write_vtk_fields(
        sim::Simulation, filepath::AbstractString
    )
    clean_path = if endswith(filepath, ".pvtr")
        filepath[1:(end - 5)]
    elseif endswith(filepath, ".vtr")
        filepath[1:(end - 4)]
    else
        String(filepath)
    end
    out = _write_vtk_single_level(sim, clean_path)
    cur = sim.fine
    lvl = 1
    while cur !== nothing && !(cur isa NestedInactiveLevel)
        if cur isa NestedPatchGroup
            for (p_idx, patch) in enumerate(cur.patches)
                patch isa NestedInactiveLevel && continue
                append!(out, _write_vtk_single_level(patch.sim, "$(clean_path)_L$(lvl)_P$(p_idx)"))
            end
            break
        end
        append!(out, _write_vtk_single_level(cur.sim, "$(clean_path)_L$(lvl)"))
        cur = cur.sim.fine
        lvl += 1
    end
    if sim.dist !== nothing && sim.dist.comm !== nothing && sim.fine !== nothing
        mpi_barrier(sim.dist.comm)
    end
    return out
end

function write_vtk_fields(filepath::AbstractString, sim::Simulation)
    return write_vtk_fields(sim, filepath)
end

"""
    VTKFieldData

Container returned by `load_vtk_fields` exposing grid coordinates (`coords.x`, `coords.y`,
`coords.z` or `data.x`, etc.) and loaded field arrays (`data.rho`, `data["rho"]`, `data[:u]`).
"""
struct VTKFieldData
    coords::NamedTuple{(:x, :y, :z), Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}}}
    fields::Dict{String, Array{Float64}}
end

function Base.getproperty(d::VTKFieldData, s::Symbol)
    if s === :coords
        return getfield(d, :coords)
    elseif s === :fields
        return getfield(d, :fields)
    elseif s in (:x, :y, :z)
        return getproperty(getfield(d, :coords), s)
    elseif haskey(getfield(d, :fields), string(s))
        return getfield(d, :fields)[string(s)]
    else
        return getfield(d, s)
    end
end

function Base.getindex(d::VTKFieldData, key::Symbol)
    if key in (:x, :y, :z)
        return getproperty(getfield(d, :coords), key)
    elseif haskey(getfield(d, :fields), string(key))
        return getfield(d, :fields)[string(key)]
    else
        throw(KeyError(key))
    end
end

function Base.getindex(d::VTKFieldData, key::AbstractString)
    if key in ("x", "y", "z")
        return getproperty(getfield(d, :coords), Symbol(key))
    elseif haskey(getfield(d, :fields), key)
        return getfield(d, :fields)[key]
    else
        throw(KeyError(key))
    end
end

Base.haskey(d::VTKFieldData, key::Symbol) =
    key in (:x, :y, :z) || haskey(getfield(d, :fields), string(key))
Base.haskey(d::VTKFieldData, key::AbstractString) =
    key in ("x", "y", "z") || haskey(getfield(d, :fields), key)
Base.keys(d::VTKFieldData) = [keys(getfield(d, :fields))...; "x"; "y"; "z"]

function _add_vec_component_aliases!(fields::Dict{String, Array{Float64}}, n_spatial_dims::Int)
    for vec_name in ("u", "B", "B0", "B_tot", "J")
        if haskey(fields, vec_name)
            arr = fields[vec_name]
            if ndims(arr) == n_spatial_dims + 1 && size(arr, n_spatial_dims + 1) == 3
                if n_spatial_dims == 1
                    fields["$(vec_name)_x"] = arr[:, 1]
                    fields["$(vec_name)_y"] = arr[:, 2]
                    fields["$(vec_name)_z"] = arr[:, 3]
                elseif n_spatial_dims == 2
                    fields["$(vec_name)_x"] = arr[:, :, 1]
                    fields["$(vec_name)_y"] = arr[:, :, 2]
                    fields["$(vec_name)_z"] = arr[:, :, 3]
                else
                    fields["$(vec_name)_x"] = arr[:, :, :, 1]
                    fields["$(vec_name)_y"] = arr[:, :, :, 2]
                    fields["$(vec_name)_z"] = arr[:, :, :, 3]
                end
            end
        end
    end
    return fields
end

function _load_pvtr_fields(pvtr_path::String)
    xml = read(pvtr_path, String)
    m_whole = match(r"WholeExtent=\"([^\"]+)\"", xml)
    whole_cap = m_whole === nothing ? nothing : m_whole.captures[1]
    whole_cap === nothing && throw(ArgumentError("Invalid .pvtr file (missing WholeExtent): $pvtr_path"))
    we = parse.(Int, split(strip(whole_cap)))
    length(we) == 6 || throw(ArgumentError("Invalid WholeExtent in $pvtr_path"))
    dims = (we[2] - we[1] + 1, we[4] - we[3] + 1, we[6] - we[5] + 1)
    n_spatial_dims = dims[3] > 1 ? 3 : (dims[2] > 1 ? 2 : 1)
    spatial_shape = dims[1:n_spatial_dims]

    x_glob = zeros(Float64, dims[1])
    y_glob = zeros(Float64, dims[2])
    z_glob = zeros(Float64, dims[3])
    fields = Dict{String, Array{Float64}}()
    base_dir = dirname(pvtr_path)

    for m_piece in eachmatch(r"<Piece\b([^>]*)/>", xml)
        attrs = m_piece.captures[1]
        attrs === nothing && continue
        m_src = match(r"Source=\"([^\"]+)\"", attrs)
        m_ext = match(r"Extent=\"([^\"]+)\"", attrs)
        src_cap = m_src === nothing ? nothing : m_src.captures[1]
        ext_cap = m_ext === nothing ? nothing : m_ext.captures[1]
        (src_cap === nothing || ext_cap === nothing) && continue
        pe = parse.(Int, split(strip(ext_cap)))
        rx = (pe[1] - we[1] + 1):(pe[2] - we[1] + 1)
        ry = (pe[3] - we[3] + 1):(pe[4] - we[3] + 1)
        rz = (pe[5] - we[5] + 1):(pe[6] - we[5] + 1)
        p_ranges = (rx, ry, rz)[1:n_spatial_dims]

        rel_src = replace(String(src_cap), '\\' => '/')
        piece_path = isabspath(rel_src) ? rel_src : joinpath(base_dir, rel_src)
        vtk = VTKFile(piece_path)
        rc = get_coordinates(vtk)
        x_glob[rx] .= Float64.(rc[1])
        y_glob[ry] .= Float64.(rc[2])
        z_glob[rz] .= Float64.(rc[3])

        p_dims = (length(rx), length(ry), length(rz))
        p_shape = p_dims[1:n_spatial_dims]
        n_pts = prod(p_dims)
        pd = get_point_data(vtk)
        for name in keys(pd)
            raw = Float64.(get_data(pd[name]))
            if length(raw) == n_pts
                arr = get!(fields, name) do
                    zeros(Float64, spatial_shape...)
                end
                arr[p_ranges...] .= reshape(raw, p_shape...)
            elseif length(raw) == 3 * n_pts
                arr = get!(fields, name) do
                    zeros(Float64, spatial_shape..., 3)
                end
                v3 = reshape(raw, 3, p_shape...)
                perm = (ntuple(d -> d + 1, n_spatial_dims)..., 1)
                arr[p_ranges..., :] .= permutedims(v3, perm)
            end
        end
    end

    _add_vec_component_aliases!(fields, n_spatial_dims)
    return VTKFieldData((x = x_glob, y = y_glob, z = z_glob), fields)
end

"""
    load_vtk_fields(filepath::AbstractString) -> VTKFieldData

Load macroscopic fields and spatial coordinates from a `.vtr` or parallel `.pvtr` rectilinear
VTK file exported by `write_vtk_fields`.
"""
function load_vtk_fields(filepath::AbstractString)
    if endswith(filepath, ".pvtr")
        !isfile(filepath) && Base.systemerror(:open, true; extrainfo = "VTK file not found: $filepath")
        return _load_pvtr_fields(String(filepath))
    end
    if !isfile(filepath) && !isfile(String(filepath) * ".vtr") && isfile(String(filepath) * ".pvtr")
        return _load_pvtr_fields(String(filepath) * ".pvtr")
    end
    clean_path = endswith(filepath, ".vtr") ? String(filepath) : String(filepath) * ".vtr"
    !isfile(clean_path) && Base.systemerror(:open, true; extrainfo = "VTK file not found: $clean_path")

    vtk = VTKFile(clean_path)
    raw_coords = get_coordinates(vtk)
    x = Float64.(raw_coords[1])
    y = Float64.(raw_coords[2])
    z = Float64.(raw_coords[3])
    dims = (length(x), length(y), length(z))
    n_spatial_dims = dims[3] > 1 ? 3 : (dims[2] > 1 ? 2 : 1)
    spatial_shape = dims[1:n_spatial_dims]
    n_pts = prod(dims)

    pd = get_point_data(vtk)
    fields = Dict{String, Array{Float64}}()
    for name in keys(pd)
        raw = Float64.(get_data(pd[name]))
        if length(raw) == n_pts
            fields[name] = reshape(raw, spatial_shape...)
        elseif length(raw) == 3 * n_pts
            v3 = reshape(raw, 3, spatial_shape...)
            perm = (ntuple(d -> d + 1, n_spatial_dims)..., 1)
            fields[name] = permutedims(v3, perm)
        else
            fields[name] = raw
        end
    end

    _add_vec_component_aliases!(fields, n_spatial_dims)
    return VTKFieldData((x = x, y = y, z = z), fields)
end

end # module SimulationIO
