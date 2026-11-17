module BackendServices

using KernelAbstractions: CPU, synchronize

export device_workspace, pinned_buffer, stage_to_host!, device_synchronize, device_kind

"""
    device_workspace(backend, ::Type{T}, dims...) -> AbstractArray

Allocate a reusable workspace array on `backend`. Uses `zeros` on `CPU()` and is
extended by device extensions (such as `LBMCUDAExt`) for GPU allocations.
"""
device_workspace(::CPU, ::Type{T}, dims::Integer...) where {T} = zeros(T, dims...)

function device_workspace(backend, ::Type{T}, dims::Integer...) where {T}
    arr = allocate_backend(backend, T, dims...)
    fill!(arr, zero(T))
    return arr
end

@inline function allocate_backend(backend, ::Type{T}, dims::Integer...) where {T}
    return KernelAbstractions_allocate(backend, T, dims...)
end

import KernelAbstractions
@inline KernelAbstractions_allocate(backend, ::Type{T}, dims::Integer...) where {T} =
    KernelAbstractions.allocate(backend, T, dims...)

"""
    pinned_buffer(::Type{T}, dims...) -> AbstractArray
    pinned_buffer(backend, ::Type{T}, dims...) -> AbstractArray

Allocate a host staging buffer. Returns a standard `Array` on `CPU()`; GPU extensions
override this with page-locked host memory for asynchronous transfers.
"""
pinned_buffer(::Type{T}, dims::Integer...) where {T} = pinned_buffer(CPU(), T, dims...)
pinned_buffer(::Any, ::Type{T}, dims::Integer...) where {T} = zeros(T, dims...)

"""
    stage_to_host!(dst, src)

Copy `src` (possibly device-resident) into the host buffer `dst` and block until
completion on asynchronous backends.
"""
function stage_to_host!(dst::AbstractArray, src::AbstractArray)
    copyto!(dst, src)
    return dst
end

"""
    device_synchronize(backend)

Block until all queued operations on `backend` have finished.
"""
device_synchronize(backend) = synchronize(backend)

"""
    device_kind(backend) -> String

Return a human-readable identifier for `backend`.
"""
device_kind(backend) = string(typeof(backend))

end # module BackendServices
