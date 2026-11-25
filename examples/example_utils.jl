using LingXiaoLBM
using Printf

"""
    smoke_mode() -> Bool

Return `true` when `LBM_EXAMPLE_STEPS` is set in the environment (CI/test smoke mode).
"""
smoke_mode() = haskey(ENV, "LBM_EXAMPLE_STEPS")

"""
    example_steps(default::Integer) -> Int

Return the step count override `parse(Int, ENV["LBM_EXAMPLE_STEPS"])` when `LBM_EXAMPLE_STEPS`
is set, or `Int(default)` otherwise.
"""
function example_steps(default::Integer)
    raw = get(ENV, "LBM_EXAMPLE_STEPS", "")
    isempty(strip(raw)) && return Int(default)
    steps = parse(Int, strip(raw))
    steps >= 0 || throw(ArgumentError("LBM_EXAMPLE_STEPS must be >= 0, got $steps"))
    return steps
end

"""
    example_grid(full_N::NTuple{D, Int}, smoke_N::NTuple{D, Int}) where {D} -> NTuple{D, Int}

Use compact `smoke_N` dimensions in smoke mode so CI/doc verification finishes rapidly, and
full `full_N` dimensions during interactive runs.
"""
function example_grid(full_N::NTuple{D, Int}, smoke_N::NTuple{D, Int}) where {D}
    return smoke_mode() ? smoke_N : full_N
end

function print_header(title::AbstractString)
    println("="^72)
    println("LingXiaoLBM.jl Example: ", title)
    if smoke_mode()
        println("[smoke mode: LBM_EXAMPLE_STEPS=", ENV["LBM_EXAMPLE_STEPS"], "]")
    end
    println("="^72)
    return nothing
end

function print_summary(sim::Simulation; title::AbstractString = "Final State")
    m = compute_total_mass(sim)
    ek = compute_kinetic_energy(sim)
    em = compute_magnetic_energy(sim)
    etot = compute_total_energy(sim)
    divb = compute_divergence_B(sim)
    println(
        title,
        @sprintf(
            " | step=%d mass=%.8g E_k=%.6e E_m=%.6e E_tot=%.6e linf|divB|=%.3e l2|divB|=%.3e",
            sim.step,
            Float64(m),
            Float64(ek),
            Float64(em),
            Float64(etot),
            Float64(divb.linf),
            Float64(divb.l2),
        )
    )
    return nothing
end
