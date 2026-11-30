module BackendServices

using KernelAbstractions: CPU, synchronize
using LingXiaoBase:
    device_kind,
    device_workspace,
    pinned_buffer,
    stage_to_host!,
    sync_backend

export device_workspace, pinned_buffer, stage_to_host!, sync_backend, device_kind

@inline _sync_cpu_ka!(backend::CPU) = synchronize(backend)
@inline _sync_cpu_ka!(backend) = nothing

@inline _ka_workgroup(backend, ::Val{D}) where {D} =
    backend isa CPU ? nothing : (D == 1 ? (256,) : (D == 2 ? (32, 8) : (32, 4, 1)))

@inline _launch_ka(kernel_fn, backend::CPU, ::Val) = kernel_fn(backend)
@inline _launch_ka(kernel_fn, backend, vd::Val) = kernel_fn(backend, _ka_workgroup(backend, vd))
@inline _launch_ka_wg(kernel_fn, backend::CPU, wg) = kernel_fn(backend)
@inline _launch_ka_wg(kernel_fn, backend, wg) = kernel_fn(backend, wg)

end # module BackendServices
