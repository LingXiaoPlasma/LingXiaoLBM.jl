module BackendServices

using LingXiaoCompute.BackendServices:
    device_kind,
    device_synchronize,
    device_workspace,
    pinned_buffer,
    stage_to_host!

export device_workspace, pinned_buffer, stage_to_host!, device_synchronize, device_kind

end # module BackendServices
