module BackendServices

using LingXiaoBase:
    device_kind,
    device_workspace,
    pinned_buffer,
    stage_to_host!,
    sync_backend

export device_workspace, pinned_buffer, stage_to_host!, sync_backend, device_kind

end # module BackendServices
