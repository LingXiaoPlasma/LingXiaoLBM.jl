# Visualization, VTK Export & JLD2 Checkpoints

`LingXiaoLBM.jl` decouples compute kernels from visualization, writing standard VTK Rectilinear Grid (`.vtr`) and ParaView Time Series (`.pvd`) files via `WriteVTK.jl` alongside `JLD2.jl` binary restart checkpoints.

## 1. ParaView `.vtr`, Parallel `.pvtr` & `.pvd` Output (`VTKCallback` & `write_vtk_fields`)

All macroscopic quantities — `rho`, `velocity`, `p`, and (when active) `T`, `E_tot`, `B`, `B0`, `B_tot`, `psi`, `shock_sensor`, and `solid_mask` — are exported on cell centers covering the interior grid [`interior_ranges`](@ref). On GPU runs, [`stage_to_host!`](@ref) transfers arrays safely before disk writes:

- **Static `2:1` Nested Levels:** `write_vtk_fields` and `VTKCallback` export each active refinement level (`level0`, `level1`, …) with its exact physical coordinates.
- **Multi-Rank Parallel VTK (`.pvtr` + `.pvd`):** Under MPI (`nr > 1`), each active rank writes its local `.vtr` piece with `+1` seam-node overlap along shared rank boundaries for seamless ParaView contouring/slicing, while rank 0 writes the parallel `.pvtr` descriptor and time-series `.pvd` manifest.

```julia
using KernelAbstractions: CPU
using LingXiaoLBM

mktempdir() do outdir
    sim = Simulation(
        CPU();
        dim = 2,
        n_comp = 2,
        N = (32, 32),
        bounds = ((0.0, 1.0), (0.0, 1.0)),
        mhd = true,
        compressible = true,
        glm = true,
    )
    init_fields!(sim; rho = 1.0, u = (0.05, 0.0), p = 0.1, B = (0.0, 0.02))

    vtk_cb = VTKCallback(10, outdir, "orszag_tang")
    run_simulation!(sim; nsteps = 20, callbacks = (vtk_cb,))

    files = write_vtk_fields(sim, joinpath(outdir, "final_snapshot"))
    println("Wrote VTK files: ", files)
end
```

## 2. Restart Checkpointing (`save_checkpoint` & `load_checkpoint!`)

Exact population buffers (`f`, `phi`, `h`, `g`), macroscopic arrays, step index, parity flag, simulation time `t`, nested refinement levels, and full `IonosphereCoupler` / `IonosphereSolver` state (including dipole tilt frame, corotation `omega_corot`, and conductance models) serialize to HDF5-backed `.jld2` archives. On multi-rank MPI runs (including partial-overlap nested MPI), `save_checkpoint` and `load_checkpoint!` automatically write and restore sharded per-rank `.jld2` files with bitwise restart parity:

```julia
using KernelAbstractions: CPU
using LingXiaoLBM

mktempdir() do tmp
    ckpt = joinpath(tmp, "restart.jld2")
    sim = Simulation(CPU(); dim = 2, N = (16, 16))
    init_fields!(sim; rho = 1.0, u = (0.02, 0.0))
    run_simulation!(sim; nsteps = 5)
    save_checkpoint(ckpt, sim)

    sim2 = Simulation(CPU(); dim = 2, N = (16, 16))
    load_checkpoint!(sim2, ckpt)
    @assert sim2.step == 5
end
```

## 3. Reading `.vtr` Back into Julia (`ReadVTK` + `CairoMakie`)

Using `ReadVTK.jl`, saved snapshots load directly into `CairoMakie` for post-processing without requiring external GUI tools:

```julia
using CairoMakie
using ReadVTK

function plot_vtr_density(vtr_path::AbstractString)
    vtk = VTKFile(vtr_path)
    coords = get_coordinates(vtk)
    rho = Array(get_data(get_point_data(vtk)["rho"]))
    fig = Figure(; size = (640, 480))
    ax = Axis(fig[1, 1]; title = "Density ρ", xlabel = "x", ylabel = "y", aspect = DataAspect())
    hm = heatmap!(ax, coords[1], coords[2], rho; colormap = :viridis)
    Colorbar(fig[1, 2], hm)
    return fig
end
```
