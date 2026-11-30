module Callbacks

using LingXiaoBase: AbstractCallback
using ..Bouzidi: compute_obstacle_force
using ..DistributedDomain: global_reduce, mpi_barrier
using ..Diagnostics:
    compute_divergence_B,
    compute_kinetic_energy,
    compute_magnetic_energy,
    compute_total_energy,
    compute_total_mass,
    compute_total_momentum
using ..SimulationIO: save_checkpoint, write_vtk_fields
using ..SimulationModule: Simulation

export AbstractCallback,
    SummaryCallback,
    ConservationCallback,
    DivergenceBCallback,
    ObstacleForceCallback,
    VTKCallback,
    CheckpointCallback

"""
    SummaryCallback(every=100; io=stdout)

Print periodic step, time, mass, total energy, and floor-hit status to `io`.
"""
struct SummaryCallback{IOType <: Base.IO} <: AbstractCallback
    every::Int
    io::IOType
end

function SummaryCallback(every::Integer = 100; io::Base.IO = stdout)
    every >= 1 || throw(ArgumentError("every must be >= 1, got $every"))
    return SummaryCallback{typeof(io)}(Int(every), io)
end

function (cb::SummaryCallback)(sim::Simulation)
    sim.step % cb.every == 0 || return nothing
    m = compute_total_mass(sim)
    etot = compute_total_energy(sim)
    hits_loc = Int(Array(sim.work.floor_hits)[1])
    hits = sim.dist === nothing ? hits_loc : global_reduce(hits_loc, +, sim.dist.comm)
    t_str = round(Float64(sim.t); sigdigits = 6)
    m_str = round(Float64(m); sigdigits = 8)
    e_str = round(Float64(etot); sigdigits = 8)
    if sim.dist === nothing || sim.dist.partition.rank == 0
        println(cb.io, "step=$(sim.step) t=$t_str mass=$m_str E_tot=$e_str floor_hits=$hits")
    end
    return nothing
end

"""
    ConservationCallback(every=10)

Record global conservation diagnostics `(step, t, mass, momentum, kinetic_energy,
magnetic_energy, total_energy, floor_hits)` in `cb.history`.
"""
struct ConservationCallback <: AbstractCallback
    every::Int
    history::Vector{NamedTuple}
end

function ConservationCallback(every::Integer = 10)
    every >= 1 || throw(ArgumentError("every must be >= 1, got $every"))
    return ConservationCallback(Int(every), NamedTuple[])
end

function (cb::ConservationCallback)(sim::Simulation)
    sim.step % cb.every == 0 || return nothing
    hits_loc = Int(Array(sim.work.floor_hits)[1])
    hits = sim.dist === nothing ? hits_loc : global_reduce(hits_loc, +, sim.dist.comm)
    push!(
        cb.history,
        (
            step = sim.step,
            t = Float64(sim.t),
            mass = Float64(compute_total_mass(sim)),
            momentum = Float64.(compute_total_momentum(sim)),
            kinetic_energy = Float64(compute_kinetic_energy(sim)),
            magnetic_energy = Float64(compute_magnetic_energy(sim)),
            total_energy = Float64(compute_total_energy(sim)),
            floor_hits = hits,
        ),
    )
    return nothing
end

"""
    DivergenceBCallback(every=10; total_field=false)

Record `∇ ⋅ B` metrics `(step, t, l2, linf, rel_l2)` in `cb.history`.
"""
struct DivergenceBCallback <: AbstractCallback
    every::Int
    total_field::Bool
    history::Vector{NamedTuple}
end

function DivergenceBCallback(every::Integer = 10; total_field::Bool = false)
    every >= 1 || throw(ArgumentError("every must be >= 1, got $every"))
    return DivergenceBCallback(Int(every), total_field, NamedTuple[])
end

function (cb::DivergenceBCallback)(sim::Simulation)
    sim.step % cb.every == 0 || return nothing
    d = compute_divergence_B(sim; total_field = cb.total_field)
    push!(
        cb.history,
        (
            step = sim.step,
            t = Float64(sim.t),
            l2 = Float64(d.l2),
            linf = Float64(d.linf),
            rel_l2 = Float64(d.rel_l2),
        ),
    )
    return nothing
end

"""
    ObstacleForceCallback(every=10; obstacle_id=nothing, include_maxwell=true, scale=:grid)

Record surface hydrodynamic + Maxwell-stress force `(step, t, force)` in `cb.history`.
"""
struct ObstacleForceCallback <: AbstractCallback
    every::Int
    obstacle_id::Union{Nothing, Int}
    include_maxwell::Bool
    scale::Symbol
    history::Vector{NamedTuple}
end

function ObstacleForceCallback(
        every::Integer = 10;
        obstacle_id::Union{Nothing, Integer} = nothing,
        include_maxwell::Bool = true,
        scale::Symbol = :grid,
    )
    every >= 1 || throw(ArgumentError("every must be >= 1, got $every"))
    oid = obstacle_id === nothing ? nothing : Int(obstacle_id)
    return ObstacleForceCallback(Int(every), oid, include_maxwell, scale, NamedTuple[])
end

function (cb::ObstacleForceCallback)(sim::Simulation)
    sim.step % cb.every == 0 || return nothing
    F = compute_obstacle_force(
        sim;
        obstacle_id = cb.obstacle_id,
        include_maxwell = cb.include_maxwell,
        scale = cb.scale,
    )
    push!(cb.history, (step = sim.step, t = Float64(sim.t), force = Float64.(F)))
    return nothing
end

function _write_pvd(pvd_path::String, frames::Vector{Tuple{Float64, String}})
    open(pvd_path, "w") do io
        println(io, """<?xml version="1.0" encoding="utf-8"?>""")
        println(io, """<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">""")
        println(io, "  <Collection>")
        for (ts, relfile) in frames
            println(io, """    <DataSet timestep="$ts" group="" part="0" file="$relfile"/>""")
        end
        println(io, "  </Collection>")
        println(io, "</VTKFile>")
    end
    return nothing
end

"""
    VTKCallback(every, dir="vtk_out", prefix="lbm")

Write `.vtr` spatial snapshots every `every` steps into `dir` and update a ParaView
`\$(prefix).pvd` collection file (closing file handles immediately after each frame).
"""
struct VTKCallback <: AbstractCallback
    every::Int
    dir::String
    prefix::String
    frames::Vector{Tuple{Float64, String}}
end

function VTKCallback(
        every::Integer,
        dir::AbstractString = "vtk_out",
        prefix::AbstractString = "lbm",
    )
    every >= 1 || throw(ArgumentError("every must be >= 1, got $every"))
    return VTKCallback(Int(every), String(dir), String(prefix), Tuple{Float64, String}[])
end

function (cb::VTKCallback)(sim::Simulation)
    sim.step % cb.every == 0 || return nothing
    is_root = sim.dist === nothing || sim.dist.partition.rank == 0
    if is_root
        mkpath(cb.dir)
    end
    if sim.dist !== nothing && sim.dist.comm !== nothing
        mpi_barrier(sim.dist.comm)
    end
    stem = "$(cb.prefix)_$(lpad(sim.step, 6, '0'))"
    basepath = joinpath(cb.dir, stem)
    written = write_vtk_fields(sim, basepath)
    if is_root
        default_name = sim.dist === nothing ? "$(stem).vtr" : "$(stem).pvtr"
        vtk_name = isempty(written) ? default_name : basename(written[1])
        push!(cb.frames, (Float64(sim.t), vtk_name))
        _write_pvd(joinpath(cb.dir, "$(cb.prefix).pvd"), cb.frames)
    end
    return nothing
end

"""
    CheckpointCallback(every=100, dir="checkpoints", prefix="ckpt"; keep_last=nothing, metadata=nothing)

Save a full restart checkpoint via `save_checkpoint` every `every` steps into `dir`.
When `keep_last !== nothing`, older checkpoint files (and distributed rank shards) beyond the
latest `keep_last` entries are removed on rank 0.
"""
struct CheckpointCallback <: AbstractCallback
    every::Int
    dir::String
    prefix::String
    keep_last::Union{Nothing, Int}
    metadata::Union{Nothing, Dict{String, Any}}
    paths::Vector{String}
end

function CheckpointCallback(
        every::Integer = 100,
        dir::AbstractString = "checkpoints",
        prefix::AbstractString = "ckpt";
        keep_last::Union{Nothing, Integer} = nothing,
        metadata::Union{Nothing, AbstractDict} = nothing,
    )
    every >= 1 || throw(ArgumentError("every must be >= 1, got $every"))
    kl = if keep_last === nothing
        nothing
    else
        keep_last >= 1 || throw(ArgumentError("keep_last must be >= 1, got $keep_last"))
        Int(keep_last)
    end
    meta = metadata === nothing ? nothing : Dict{String, Any}(metadata)
    return CheckpointCallback(Int(every), String(dir), String(prefix), kl, meta, String[])
end

function (cb::CheckpointCallback)(sim::Simulation)
    sim.step % cb.every == 0 || return nothing
    is_root = sim.dist === nothing || sim.dist.partition.rank == 0
    if is_root
        mkpath(cb.dir)
    end
    if sim.dist !== nothing && sim.dist.comm !== nothing
        mpi_barrier(sim.dist.comm)
    end
    stem = "$(cb.prefix)_$(lpad(sim.step, 6, '0'))"
    filepath = joinpath(cb.dir, "$(stem).jld2")
    save_checkpoint(sim, filepath; metadata = cb.metadata)
    if is_root
        push!(cb.paths, filepath)
        if cb.keep_last !== nothing
            while length(cb.paths) > cb.keep_last
                old_path = popfirst!(cb.paths)
                rm(old_path; force = true)
                if sim.dist !== nothing
                    old_stem = old_path[1:(end - 5)]
                    for rk in 0:(sim.dist.partition.n_ranks - 1)
                        rm("$(old_stem)_rank$(lpad(rk, 4, '0')).jld2"; force = true)
                    end
                end
            end
        end
    end
    if sim.dist !== nothing && sim.dist.comm !== nothing
        mpi_barrier(sim.dist.comm)
    end
    return nothing
end

end # module Callbacks
