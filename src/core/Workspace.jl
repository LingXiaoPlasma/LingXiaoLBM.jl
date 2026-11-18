module Workspace

using Adapt: Adapt
using KernelAbstractions: KernelAbstractions
using ..Grids: UniformGrid

export StepWorkspace, create_step_workspace

"""
    StepWorkspace{D, C, FT<:AbstractFloat, GradArr, SArr, IntArr}

Preallocated scratch storage owned by `Simulation` so steady-state `step!` allocates zero
heap memory on CPU. `grad_u` has shape `(N_tot..., D, C)` when HRR or compressible
gradients are needed, `filt_weight` has shape `(N_tot...)` when `c_filter > 0`, and
zero size otherwise.
"""
struct StepWorkspace{
        D,
        C,
        FT <: AbstractFloat,
        GradArr <: AbstractArray{FT},
        SArr <: AbstractArray{FT},
        IntArr <: AbstractArray{Int},
    }
    grad_u::GradArr
    filt_weight::SArr
    floor_hits::IntArr
end

function Adapt.adapt_structure(to, ws::StepWorkspace{D, C, FT}) where {D, C, FT}
    grad_u = Adapt.adapt(to, ws.grad_u)
    filt_weight = Adapt.adapt(to, ws.filt_weight)
    floor_hits = Adapt.adapt(to, ws.floor_hits)
    return StepWorkspace{D, C, FT, typeof(grad_u), typeof(filt_weight), typeof(floor_hits)}(
        grad_u, filt_weight, floor_hits,
    )
end

"""
    create_step_workspace(backend, grid::UniformGrid{D, FT}, ::Val{C}; need_grad_u=false, need_filt_weight=false)

Allocate a [`StepWorkspace`](@ref) for `backend`, allocating the `grad_u` buffer only when
`need_grad_u=true` (HRR or compressible models), `filt_weight` when `need_filt_weight=true`,
and an atomic `floor_hits` counter.
"""
function create_step_workspace(
        backend,
        grid::UniformGrid{D, FT},
        ::Val{C};
        need_grad_u::Bool = false,
        need_filt_weight::Bool = false,
    ) where {D, C, FT}
    grad_u = if need_grad_u
        KernelAbstractions.zeros(backend, FT, grid.N_tot..., D, C)
    else
        KernelAbstractions.zeros(backend, FT, ntuple(_ -> 0, D)..., D, C)
    end
    filt_weight = if need_filt_weight
        KernelAbstractions.zeros(backend, FT, grid.N_tot...)
    else
        KernelAbstractions.zeros(backend, FT, ntuple(_ -> 0, D)...)
    end
    floor_hits = KernelAbstractions.zeros(backend, Int, 1)
    return StepWorkspace{D, C, FT, typeof(grad_u), typeof(filt_weight), typeof(floor_hits)}(
        grad_u, filt_weight, floor_hits,
    )
end

end # module Workspace
