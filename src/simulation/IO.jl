module SimulationIO

using Adapt: Adapt
using JLD2: jldopen
using KernelAbstractions: CPU, KernelAbstractions
using ReadVTK: VTKFile, get_coordinates, get_data, get_point_data
using TimerOutputs: TimerOutput
using WriteVTK: vtk_grid, vtk_save
using ..Diagnostics: compute_current_density_field
using ..Distributions:
    MacroscopicFields,
    MagneticPopulationBuffer,
    PopulationBuffer,
    StateBundle
using ..Grids: cell_coords, interior_ranges
using ..Ionosphere: IonosphereCoupler
using ..NestedRefinement: NestedLevel
using ..SimulationModule: Simulation
using ..Workspace: StepWorkspace

export VTKFieldData,
    save_checkpoint,
    load_checkpoint,
    write_vtk_fields,
    load_vtk_fields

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
        c.couple_every, c.u_max, c.dirichlet_equator, c.tol, c.max_iter, c.sigma_ref,
        copy(c.sin_th), copy(c.cos_th), copy(c.sin_th_face), copy(c.area_weight), c.total_area,
        copy(c.active), copy(c.s_tt_th), copy(c.s_tp_th), copy(c.s_tp_ph), copy(c.s_pp_ph),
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
        c.couple_every, c.u_max, c.dirichlet_equator, c.tol, c.max_iter, c.sigma_ref,
        copy(c.sin_th), copy(c.cos_th), copy(c.sin_th_face), copy(c.area_weight), c.total_area,
        copy(c.active), copy(c.s_tt_th), copy(c.s_tp_th), copy(c.s_tp_ph), copy(c.s_pp_ph),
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
        "enable_timer" => sim.timer !== nothing,
        "qm_val" => qm_val,
        "cm_val" => cm_val,
    )

    iono_host = sim.ionosphere === nothing ? nothing : _iono_to_host(sim.ionosphere)
    fine_ckpt = sim.fine === nothing ? nothing : Dict{String, Any}(
            "sim" => _pack_sim_dict(sim.fine.sim),
            "parent_ranges" => sim.fine.parent_ranges,
            "tau_ratio" => sim.fine.tau_ratio,
            "inv_tau_ratio" => sim.fine.inv_tau_ratio,
            "cf_mask" => sim.fine.cf_mask,
        )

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
counters) to a lossless `JLD2` file.
"""
function save_checkpoint(
        sim::Simulation{D, C, FT, HasMHD, SplitB0},
        filepath::AbstractString;
        metadata::Union{Nothing, AbstractDict} = nothing,
    ) where {D, C, FT, HasMHD, SplitB0}
    out_path = endswith(filepath, ".jld2") ? String(filepath) : String(filepath) * ".jld2"
    d = _pack_sim_dict(sim; metadata = metadata)
    jldopen(out_path, "w") do f
        for (k, v) in d
            f[k] = v
        end
    end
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
    load_checkpoint(filepath::AbstractString, backend=CPU(); use_ka_on_cpu=nothing) -> Simulation

Restore a complete `Simulation` saved by `save_checkpoint` onto `backend`, preserving exact
binary population states (`L∞ == 0.0` restart parity).
"""
function load_checkpoint(
        filepath::AbstractString,
        backend = CPU();
        use_ka_on_cpu::Union{Nothing, Bool} = nothing,
    )
    in_path = isfile(filepath) ? String(filepath) :
        (isfile(String(filepath) * ".jld2") ? String(filepath) * ".jld2" : String(filepath))
    !isfile(in_path) && Base.systemerror(:open, true; extrainfo = "Checkpoint file not found: $in_path")

    data = jldopen(in_path, "r") do f
        Dict{String, Any}(k => f[k] for k in keys(f))
    end
    return _unpack_sim_dict(data, backend; use_ka_on_cpu = use_ka_on_cpu)
end

function _unpack_sim_dict(
        data::Dict{String, Any},
        backend = CPU();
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
    iono_host = get(data, "iono_host", nothing)
    iono = iono_host === nothing ? nothing : _iono_to_backend(iono_host, obs, backend)
    fine_ckpt = get(data, "fine_ckpt", nothing)
    fine_lvl = if fine_ckpt !== nothing
        f_sim = _unpack_sim_dict(fine_ckpt["sim"], backend; use_ka_on_cpu = use_ka_on_cpu)
        cf_mask = get(fine_ckpt, "cf_mask", ntuple(_ -> true, Val(6)))::NTuple{6, Bool}
        NestedLevel{D, typeof(f_sim), FT}(
            f_sim,
            fine_ckpt["parent_ranges"]::NTuple{D, UnitRange{Int}},
            fine_ckpt["tau_ratio"]::FT,
            fine_ckpt["inv_tau_ratio"]::FT,
            cf_mask,
        )
    else
        nothing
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
        Nothing,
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
        cparams,
        units,
        backend,
        work,
        nothing,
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
    cc = cell_coords(sim.grid)
    x_pts = collect(Float64, cc[1])
    y_pts = D >= 2 ? collect(Float64, cc[2]) : [0.0]
    z_pts = D == 3 ? collect(Float64, cc[3]) : [0.0]
    dims3 = (length(x_pts), length(y_pts), length(z_pts))
    ir = interior_ranges(sim.grid)
    fld = sim.state.fields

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

"""
    write_vtk_fields(sim::Simulation, filepath::AbstractString) -> Vector{String}
    write_vtk_fields(filepath::AbstractString, sim::Simulation) -> Vector{String}

Export interior macroscopic fields (`rho`, `p`, `u`, plus active `T`, `E_tot`, `B`, `B0`,
`B_tot`, `J`, `psi`, `shock_sensor`, `solid_mask`) in `Float64` to `.vtr` VTK rectilinear
grid file(s) and return the written filename(s). For multi-level nested simulations
(`sim.fine !== nothing`), exports level 0 to `filepath.vtr` and each refined level `l >= 1`
to `<filepath>_L<l>.vtr`.
"""
function write_vtk_fields(
        sim::Simulation, filepath::AbstractString
    )
    clean_path = endswith(filepath, ".vtr") ? filepath[1:(end - 4)] : String(filepath)
    out = _write_vtk_single_level(sim, clean_path)
    cur = sim.fine
    lvl = 1
    while cur !== nothing
        append!(out, _write_vtk_single_level(cur.sim, "$(clean_path)_L$(lvl)"))
        cur = cur.sim.fine
        lvl += 1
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

"""
    load_vtk_fields(filepath::AbstractString) -> VTKFieldData

Load macroscopic fields and spatial coordinates from a `.vtr` rectilinear VTK file exported
by `write_vtk_fields`.
"""
function load_vtk_fields(filepath::AbstractString)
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

    return VTKFieldData((x = x, y = y, z = z), fields)
end

end # module SimulationIO
