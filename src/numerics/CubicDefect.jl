module CubicDefect

using StaticArrays: SMatrix, SVector
using ..Collisions: _grad_u_trace
using ..TimerUtils: @_fma

export delta_Q_diag, compute_cubic_defect_tensor

"""
    delta_Q_diag(rho, u_tilde_a, p, cs2)

Diagonal third-order moment defect `ΔQ_{ααα} = ρ ũ_α^3 + 3 (p - ρ cs^2) ũ_α`
on a standard 1-hop velocity set (`c_{iα}^3 ≡ c_{iα}`).
"""
@inline function delta_Q_diag(rho::FT, u_tilde_a::FT, p::FT, cs2::FT) where {FT <: AbstractFloat}
    return @_fma(rho * u_tilde_a, u_tilde_a * u_tilde_a, FT(3) * (p - rho * cs2) * u_tilde_a)
end

@inline _shift_axis_ci(I::CartesianIndex{1}, ::Int, s::Int) = @inbounds CartesianIndex(I[1] + s)
@inline _shift_axis_ci(I::CartesianIndex{2}, α::Int, s::Int) =
    @inbounds(α == 1 ? CartesianIndex(I[1] + s, I[2]) : CartesianIndex(I[1], I[2] + s))
@inline function _shift_axis_ci(I::CartesianIndex{3}, α::Int, s::Int)
    @inbounds if α == 1
        return CartesianIndex(I[1] + s, I[2], I[3])
    elseif α == 2
        return CartesianIndex(I[1], I[2] + s, I[3])
    else
        return CartesianIndex(I[1], I[2], I[3] + s)
    end
end

@inline function _axis_cubic_div(
        rho_arr, u_arr, p_arr, I::CartesianIndex{1}, α::Int, cs2::FT, u0_α::FT
    ) where {FT}
    ix = I[1]
    return @inbounds begin
        dq_p = delta_Q_diag(rho_arr[ix + 1], u_arr[ix + 1, 1] - u0_α, p_arr[ix + 1], cs2)
        dq_m = delta_Q_diag(rho_arr[ix - 1], u_arr[ix - 1, 1] - u0_α, p_arr[ix - 1], cs2)
        FT(0.5) * (dq_p - dq_m)
    end
end

@inline function _axis_cubic_div(
        rho_arr, u_arr, p_arr, I::CartesianIndex{2}, α::Int, cs2::FT, u0_α::FT
    ) where {FT}
    Ip = _shift_axis_ci(I, α, 1)
    Im = _shift_axis_ci(I, α, -1)
    return @inbounds begin
        dq_p = delta_Q_diag(rho_arr[Ip[1], Ip[2]], u_arr[Ip[1], Ip[2], α] - u0_α, p_arr[Ip[1], Ip[2]], cs2)
        dq_m = delta_Q_diag(rho_arr[Im[1], Im[2]], u_arr[Im[1], Im[2], α] - u0_α, p_arr[Im[1], Im[2]], cs2)
        FT(0.5) * (dq_p - dq_m)
    end
end

@inline function _axis_cubic_div(
        rho_arr, u_arr, p_arr, I::CartesianIndex{3}, α::Int, cs2::FT, u0_α::FT
    ) where {FT}
    Ip = _shift_axis_ci(I, α, 1)
    Im = _shift_axis_ci(I, α, -1)
    return @inbounds begin
        dq_p = delta_Q_diag(
            rho_arr[Ip[1], Ip[2], Ip[3]],
            u_arr[Ip[1], Ip[2], Ip[3], α] - u0_α,
            p_arr[Ip[1], Ip[2], Ip[3]],
            cs2,
        )
        dq_m = delta_Q_diag(
            rho_arr[Im[1], Im[2], Im[3]],
            u_arr[Im[1], Im[2], Im[3], α] - u0_α,
            p_arr[Im[1], Im[2], Im[3]],
            cs2,
        )
        FT(0.5) * (dq_p - dq_m)
    end
end

"""
    compute_cubic_defect_tensor(rho_arr, u_arr, p_arr, grad_u, p_center, I,
                                cs2, gamma, U0_ft, ::Val{D}) -> SMatrix{D, D, FT}

Evaluate the compact centered-FD cubic-moment divergence correction `∂_α ΔQ_{ααα}` plus
the Stokes bulk-trace term `p (γ - 5/3) (∇ ⋅ u)` on diagonal entries.
"""
@inline function compute_cubic_defect_tensor(
        rho_arr,
        u_arr,
        p_arr,
        grad_u::SMatrix{D, C, FT},
        p_center::FT,
        I::CartesianIndex{D},
        cs2::FT,
        gamma::FT,
        U0_ft::SVector{C, FT},
        ::Val{D},
    ) where {D, C, FT <: AbstractFloat}
    div_u = _grad_u_trace(grad_u)
    bulk_adj = p_center * (gamma - FT(5) / FT(3)) * div_u
    return SMatrix{D, D, FT, D * D}(
        ntuple(
            (
                @inline function (idx)

                    α = mod1(idx, D)
                    β = fld1(idx, D)
                    return if α == β
                        @inbounds _axis_cubic_div(rho_arr, u_arr, p_arr, I, α, cs2, U0_ft[α]) + bulk_adj
                    else
                        zero(FT)
                    end

                end
            ), Val(D * D)
        ),
    )
end

end # module CubicDefect
