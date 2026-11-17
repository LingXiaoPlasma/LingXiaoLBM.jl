module Workspace

using Adapt: @adapt_structure
using KernelAbstractions: KernelAbstractions
using ..Grids: UniformGrid

export StepWorkspace, create_step_workspace

"""
    StepWorkspace{D, C, FT<:AbstractFloat, GradArr, IntArr}

Preallocated scratch storage owned by `Simulation` so steady-state `step!` allocates zero
heap memory on CPU. `grad_u` has shape `(N_tot..., D, C)` when HRR or compressible
gradients are needed, and zero size otherwise.
"""
struct StepWorkspace{D, C, FT <: AbstractFloat, GradArr <: AbstractArray{FT}, IntArr <: AbstractArray{Int}}
    grad_u::GradArr
    floor_hits::IntArr
end

@adapt_structure StepWorkspace

function create_step_workspace(
        backend,
        grid::UniformGrid{D, FT},
        ::Val{C};
        need_grad_u::Bool = false,
    ) where {D, C, FT}
    grad_u = if need_grad_u
        KernelAbstractions.zeros(backend, FT, grid.N_tot..., D, C)
    else
        KernelAbstractions.zeros(backend, FT, ntuple(_ -> 0, D)..., D, C)
    end
    floor_hits = KernelAbstractions.zeros(backend, Int, 1)
    return StepWorkspace{D, C, FT, typeof(grad_u), typeof(floor_hits)}(grad_u, floor_hits)
end

end # module Workspace
