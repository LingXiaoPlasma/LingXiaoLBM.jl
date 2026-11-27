using Test
using LinearAlgebra
using LingXiaoLBM

function _check_isotropy_order4(
        D::Int, Q::Int, c::Matrix{Int}, w::Vector{FT}, opp::Vector{Int}, cs2::FT,
        M::Matrix{FT}, M_inv::Matrix{FT}
    ) where {FT}
    tol = 10 * eps(FT)

    # 0th order
    @test abs(sum(w) - one(FT)) <= tol

    # 1st and 3rd order (odd moments vanish)
    for α in 1:D
        m1 = sum(i -> w[i] * FT(c[α, i]), 1:Q)
        @test abs(m1) <= tol
        for β in 1:D, γ in 1:D
            m3 = sum(i -> w[i] * FT(c[α, i] * c[β, i] * c[γ, i]), 1:Q)
            @test abs(m3) <= tol
        end
    end

    # 2nd order
    for α in 1:D, β in 1:D
        m2 = sum(i -> w[i] * FT(c[α, i] * c[β, i]), 1:Q)
        expected = α == β ? cs2 : zero(FT)
        @test abs(m2 - expected) <= tol
    end

    # 4th order
    for α in 1:D, β in 1:D, γ in 1:D, δ in 1:D
        m4 = sum(i -> w[i] * FT(c[α, i] * c[β, i] * c[γ, i] * c[δ, i]), 1:Q)
        kron = (α == β && γ == δ ? 1 : 0) + (α == γ && β == δ ? 1 : 0) + (α == δ && β == γ ? 1 : 0)
        expected = (cs2 * cs2) * FT(kron)
        @test abs(m4 - expected) <= tol
    end

    # Opposite map & MRT invertibility
    for i in 1:Q
        @test c[:, opp[i]] == -c[:, i]
    end
    return @test maximum(abs, M * M_inv - I) <= 10 * eps(FT)
end

function _check_isotropy_order2(
        D::Int, Q::Int, c::Matrix{Int}, w::Vector{FT}, opp::Vector{Int}, cs2::FT,
        M::Matrix{FT}, M_inv::Matrix{FT}
    ) where {FT}
    tol = 10 * eps(FT)
    @test abs(sum(w) - one(FT)) <= tol
    for α in 1:D
        @test abs(sum(i -> w[i] * FT(c[α, i]), 1:Q)) <= tol
        for β in 1:D
            m2 = sum(i -> w[i] * FT(c[α, i] * c[β, i]), 1:Q)
            @test abs(m2 - (α == β ? cs2 : zero(FT))) <= tol
        end
    end
    for i in 1:Q
        @test c[:, opp[i]] == -c[:, i]
    end
    return @test maximum(abs, M * M_inv - I) <= 10 * eps(FT)
end

@testset "Hydro & Magnetic Lattices" begin
    for FT in (Float64, Float32)
        for ctor in (D1Q3, D1Q5, D2Q9, D3Q19, D3Q27, D3Q15)
            lat = ctor(FT)
            _check_isotropy_order4(
                spatial_dim(lat), n_velocities(lat),
                Matrix{Int}(lat.c), Vector{FT}(lat.w), Vector{Int}(lat.opp),
                lat.cs2, Matrix{FT}(lat.M), Matrix{FT}(lat.M_inv)
            )
        end

        for ctor in (D1Q3_mag, D2Q5, D2Q9_mag, D3Q7)
            lat = ctor(FT)
            _check_isotropy_order2(
                spatial_dim(lat), n_velocities(lat),
                Matrix{Int}(lat.c), Vector{FT}(lat.w), Vector{Int}(lat.opp),
                lat.cs2, Matrix{FT}(lat.M), Matrix{FT}(lat.M_inv)
            )
        end

        lat27 = D3Q27(FT)
        m6 = sum(i -> lat27.w[i] * FT((lat27.c[1, i]^2) * (lat27.c[2, i]^2) * (lat27.c[3, i]^2)), 1:27)
        @test abs(m6 - lat27.cs2^3) <= 10 * eps(FT)

        lat5 = D1Q5(FT)
        @test spatial_dim(lat5) == 1
        @test n_velocities(lat5) == 5
        @test halo_width(lat5) == 2

        lat9 = D2Q9(FT)
        # Verify hermite2 and hermite3 orthogonality under w
        for α in 1:2, β in 1:2
            @test abs(sum(i -> lat9.w[i] * hermite2(lat9, i, α, β), 1:9)) <= 10 * eps(FT)
        end
        @test abs(sum(i -> lat9.w[i] * hermite3(lat9, i, 1, 1, 2) * FT(lat9.c[2, i]), 1:9)) <= 10 * eps(FT)
    end
end
