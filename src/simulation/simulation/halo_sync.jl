@inline _sync_pop_halos!(::Nothing, backend, use_ka::Bool, f_src, phi1_src, phi2_src, h_src, g_src) = nothing

@inline function _sync_pop_halos!(
        dist::DistributedSimContext, backend, use_ka::Bool, f_src, phi1_src, phi2_src, h_src, g_src
    )
    ex = dist.exchange
    part = dist.partition
    comm = dist.comm
    f_src !== nothing && exchange_halos!(f_src, ex, part, comm, backend; use_ka = use_ka, tag_base = 410)
    phi1_src !== nothing && exchange_halos!(phi1_src, ex, part, comm, backend; use_ka = use_ka, tag_base = 420)
    phi2_src !== nothing && exchange_halos!(phi2_src, ex, part, comm, backend; use_ka = use_ka, tag_base = 430)
    h_src !== nothing && exchange_halos!(h_src, ex, part, comm, backend; use_ka = use_ka, tag_base = 440)
    g_src !== nothing && exchange_halos!(g_src, ex, part, comm, backend; use_ka = use_ka, tag_base = 450)
    return nothing
end

@inline _sync_macro_halos!(::Nothing, backend, use_ka::Bool, rho, u, p, T, E_tot, B, psi, ::Val, ::Val) = nothing

@inline function _sync_macro_halos!(
        dist::DistributedSimContext, backend, use_ka::Bool,
        rho, u, p, T, E_tot, B, psi, ::Val{IsComp}, ::Val{HasMHD}
    ) where {IsComp, HasMHD}
    ex = dist.exchange
    part = dist.partition
    comm = dist.comm
    exchange_halos!(u, ex, part, comm, backend; use_ka = use_ka, tag_base = 510)
    if IsComp
        exchange_halos!(rho, ex, part, comm, backend; use_ka = use_ka, tag_base = 520)
        exchange_halos!(p, ex, part, comm, backend; use_ka = use_ka, tag_base = 530)
        exchange_halos!(T, ex, part, comm, backend; use_ka = use_ka, tag_base = 540)
        !isempty(E_tot) && exchange_halos!(E_tot, ex, part, comm, backend; use_ka = use_ka, tag_base = 550)
        HasMHD && !isempty(B) && exchange_halos!(B, ex, part, comm, backend; use_ka = use_ka, tag_base = 560)
        !isempty(psi) && exchange_halos!(psi, ex, part, comm, backend; use_ka = use_ka, tag_base = 570)
    else
        !isempty(rho) && exchange_halos!(rho, ex, part, comm, backend; use_ka = use_ka, tag_base = 520)
        !isempty(p) && exchange_halos!(p, ex, part, comm, backend; use_ka = use_ka, tag_base = 530)
        HasMHD && !isempty(B) && exchange_halos!(B, ex, part, comm, backend; use_ka = use_ka, tag_base = 560)
        HasMHD && !isempty(psi) && exchange_halos!(psi, ex, part, comm, backend; use_ka = use_ka, tag_base = 570)
    end
    return nothing
end

@inline _sync_vel_only_halos!(::Nothing, backend, use_ka::Bool, u) = nothing

@inline function _sync_vel_only_halos!(
        dist::DistributedSimContext, backend, use_ka::Bool, u
    )
    exchange_halos!(u, dist.exchange, dist.partition, dist.comm, backend; use_ka = use_ka, tag_base = 580)
    return nothing
end

@inline _sync_stabilize_halos!(::Nothing, backend, use_ka::Bool, f_buf, h_buf, sensor_arr) = nothing

@inline function _sync_stabilize_halos!(
        dist::DistributedSimContext, backend, use_ka::Bool, f_buf, h_buf, sensor_arr
    )
    ex = dist.exchange
    part = dist.partition
    comm = dist.comm
    exchange_halos!(f_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = false, tag_base = 610)
    exchange_halos!(h_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = false, tag_base = 620)
    !isempty(sensor_arr) && exchange_halos!(
        sensor_arr, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = false, tag_base = 630,
    )
    return nothing
end

@inline _nq(::VelocitySet{D, Q}) where {D, Q} = Val(Q)
@inline _glm_flag(::CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM}) where {D, C, FT, HasMHD, SplitB0, HasGLM} =
    HasGLM
@inline _is_vectorial(
    ::CompressibleParams{D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor, IsVectorial}
) where {D, C, FT, HasMHD, SplitB0, HasGLM, HasSensor, IsVectorial} = IsVectorial

@inline _sync_filter_halos!(::Nothing, backend, use_ka::Bool, f_buf, phi1_buf, phi2_buf, h_buf, g_buf, filt_arr) =
    nothing

@inline function _sync_filter_halos!(
        dist::DistributedSimContext{D}, backend, use_ka::Bool,
        f_buf, phi1_buf, phi2_buf, h_buf, g_buf, filt_arr,
    ) where {D}
    ex = dist.exchange
    part = dist.partition
    comm = dist.comm
    exchange_halos!(f_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = true, tag_base = 710)
    phi1_buf !== nothing && exchange_halos!(
        phi1_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = true, tag_base = 720,
    )
    phi2_buf !== nothing && exchange_halos!(
        phi2_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = true, tag_base = 730,
    )
    exchange_halos!(h_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = true, tag_base = 740)
    if D == 1 && g_buf !== nothing
        exchange_halos!(g_buf, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = true, tag_base = 750)
    end
    exchange_halos!(filt_arr, ex, part, comm, backend; use_ka = use_ka, allow_local_periodic = true, tag_base = 760)
    return nothing
end

@inline function _wrap_periodic_filter_halos!(
        grid::UniformGrid{1, FT}, bcs, backend, use_ka::Bool,
        f_buf, phi1_buf, phi2_buf, h_buf, g_buf, filt_arr,
        ::Val{Q}, ::Val{Qt}, ::Val{Qm}, ::Val{C_mag},
    ) where {FT, Q, Qt, Qm, C_mag}
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_sweep!(f_buf, grid, Q, backend, use_ka)
        phi1_buf !== nothing && _apply_periodic_sweep!(phi1_buf, grid, Qt, backend, use_ka)
        phi2_buf !== nothing && _apply_periodic_sweep!(phi2_buf, grid, Qt, backend, use_ka)
        _apply_periodic_sweep!(h_buf, grid, Q, backend, use_ka)
        g_buf !== nothing && _apply_periodic_mag_sweep!(g_buf, grid, Qm, C_mag, backend, use_ka)
        _apply_periodic_scalar_sweep!(filt_arr, grid, backend, use_ka)
        _sync_cpu_ka!(backend)
    end
    return nothing
end

@inline function _wrap_periodic_filter_halos!(
        grid::UniformGrid{2, FT}, bcs, backend, use_ka::Bool,
        f_buf, phi1_buf, phi2_buf, h_buf, g_buf, filt_arr,
        ::Val{Q}, ::Val{Qt}, ::Val{Qm}, ::Val{C_mag},
    ) where {FT, Q, Qt, Qm, C_mag}
    px = bcs.faces[1] isa PeriodicBoundary
    py = bcs.faces[3] isa PeriodicBoundary
    if px || py
        _apply_periodic_sweep!(f_buf, grid, Q, backend, use_ka; per_x = px, per_y = py)
        phi1_buf !== nothing && _apply_periodic_sweep!(phi1_buf, grid, Qt, backend, use_ka; per_x = px, per_y = py)
        phi2_buf !== nothing && _apply_periodic_sweep!(phi2_buf, grid, Qt, backend, use_ka; per_x = px, per_y = py)
        _apply_periodic_sweep!(h_buf, grid, Q, backend, use_ka; per_x = px, per_y = py)
        _apply_periodic_scalar_sweep!(filt_arr, grid, backend, use_ka; per_x = px, per_y = py)
        _sync_cpu_ka!(backend)
    end
    return nothing
end

@inline function _wrap_periodic_filter_halos!(
        grid::UniformGrid{3, FT}, bcs, backend, use_ka::Bool,
        f_buf, phi1_buf, phi2_buf, h_buf, g_buf, filt_arr,
        ::Val{Q}, ::Val{Qt}, ::Val{Qm}, ::Val{C_mag},
    ) where {FT, Q, Qt, Qm, C_mag}
    px = bcs.faces[1] isa PeriodicBoundary
    py = bcs.faces[3] isa PeriodicBoundary
    pz = bcs.faces[5] isa PeriodicBoundary
    if px || py || pz
        _apply_periodic_sweep!(f_buf, grid, Q, backend, use_ka; per_x = px, per_y = py, per_z = pz)
        _apply_periodic_sweep!(h_buf, grid, Q, backend, use_ka; per_x = px, per_y = py, per_z = pz)
        _apply_periodic_scalar_sweep!(filt_arr, grid, backend, use_ka; per_x = px, per_y = py, per_z = pz)
        _sync_cpu_ka!(backend)
    end
    return nothing
end

@inline function _sync_or_wrap_mag_halo!(
        dist::DistributedSimContext, grid, bcs, backend, use_ka::Bool,
        g_buf, ::Val{Qm}, ::Val{C_mag}, tag_base::Int,
    ) where {Qm, C_mag}
    exchange_halos!(
        g_buf, dist.exchange, dist.partition, dist.comm, backend;
        use_ka = use_ka, allow_local_periodic = true, tag_base = tag_base,
    )
    return nothing
end

@inline function _sync_or_wrap_mag_halo!(
        ::Nothing, grid::UniformGrid{1, FT}, bcs, backend, use_ka::Bool,
        g_buf, ::Val{Qm}, ::Val{C_mag}, ::Int,
    ) where {FT, Qm, C_mag}
    if bcs.faces[1] isa PeriodicBoundary
        _apply_periodic_mag_sweep!(g_buf, grid, Qm, C_mag, backend, use_ka)
        _sync_cpu_ka!(backend)
    end
    return nothing
end

@inline function _sync_or_wrap_mag_halo!(
        ::Nothing, grid::UniformGrid{2, FT}, bcs, backend, use_ka::Bool,
        g_buf, ::Val{Qm}, ::Val{C_mag}, ::Int,
    ) where {FT, Qm, C_mag}
    px = bcs.faces[1] isa PeriodicBoundary
    py = bcs.faces[3] isa PeriodicBoundary
    if px || py
        _apply_periodic_mag_sweep!(g_buf, grid, Qm, C_mag, backend, use_ka; per_x = px, per_y = py)
        _sync_cpu_ka!(backend)
    end
    return nothing
end

@inline function _sync_or_wrap_mag_halo!(
        ::Nothing, grid::UniformGrid{3, FT}, bcs, backend, use_ka::Bool,
        g_buf, ::Val{Qm}, ::Val{C_mag}, ::Int,
    ) where {FT, Qm, C_mag}
    px = bcs.faces[1] isa PeriodicBoundary
    py = bcs.faces[3] isa PeriodicBoundary
    pz = bcs.faces[5] isa PeriodicBoundary
    if px || py || pz
        _apply_periodic_mag_sweep!(g_buf, grid, Qm, C_mag, backend, use_ka; per_x = px, per_y = py, per_z = pz)
        _sync_cpu_ka!(backend)
    end
    return nothing
end
