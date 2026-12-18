# ClimaSeaIce's incremental remapping stores its Gauss-Legendre rule as a tuple of (node, weight) pairs, which Reactant
# compiles to `stablehlo.reshape (tensor<6xf64>) -> tensor<12x1xf64>` and fails ("number of output elements (12)
# doesn't match expected number of elements (6)"). Same constants, stored as two flat tuples of nodes and weights.

@eval ClimaSeaIce begin

    @inline quadrature_points(FT, ::Val{1})  = (FT(1/2),)
    @inline quadrature_weights(FT, ::Val{1}) = (FT(1),)

    @inline quadrature_points(FT, ::Val{2})  = (FT(1/2) - FT(0.28867513459481287),
                                                FT(1/2) + FT(0.28867513459481287))
    @inline quadrature_weights(FT, ::Val{2}) = (FT(1/2), FT(1/2))

    @inline quadrature_points(FT, ::Val{3})  = (FT(1/2) - FT(0.3872983346207417),
                                                FT(1/2),
                                                FT(1/2) + FT(0.3872983346207417))
    @inline quadrature_weights(FT, ::Val{3}) = (FT(5/18), FT(8/18), FT(5/18))

    @inline quadrature_points(FT, ::Val{4})  = (FT(1/2) - FT(0.43056815579702629),
                                                FT(1/2) - FT(0.16999052179242816),
                                                FT(1/2) + FT(0.16999052179242816),
                                                FT(1/2) + FT(0.43056815579702629))
    @inline quadrature_weights(FT, ::Val{4}) = (FT(0.17392742256872693), FT(0.32607257743127307),
                                                FT(0.32607257743127307), FT(0.17392742256872693))

    @inline function x_face_transport(i, j, k, grid, ::Val{N}, Δt, u, v, ℵ, h, hs, r) where N
        FT = eltype(grid)

        Δy = Δyᶠᶜᶜ(i, j, k, grid)
        xᶜ = Δxᶜᶜᶜ(i, j, k, grid) / 2

        u₁ = ℑyᵃᶠᵃ(i, j,   k, grid, u)
        v₁ = ℑxᶠᵃᵃ(i, j,   k, grid, v)
        u₂ = ℑyᵃᶠᵃ(i, j+1, k, grid, u)
        v₂ = ℑxᶠᵃᵃ(i, j+1, k, grid, v)

        δu = u₂ - u₁
        δv = v₂ - v₁

        𝔉ℵ = zero(FT)
        𝔉𝓋 = zero(FT)
        𝔉𝓈 = zero(FT)

        # AD: was a loop over (node, weight) pairs
    qpts = quadrature_points(FT, Val(N))
    qwts = quadrature_weights(FT, Val(N))

    for a in 1:N, b in 1:N
        η  = qpts[a]
        wη = qwts[a]
        s  = qpts[b]
        ws = qwts[b]
            uη = u₁ + η * δu
            vη = v₁ + η * δv

            x = - s * Δt * uη
            y = - Δy/2 + η * Δy - s * Δt * vη

            𝒥 = Δt * uη * Δy + s * Δt^2 * (δu * vη - uη * δv)

            ℵ̃, h̃, h̃s = reconstruct(i, j, k, grid, x - xᶜ, y, ℵ, h, hs, r)

            w = wη * ws * 𝒥
            𝔉ℵ += w * ℵ̃
            𝔉𝓋 += w * ℵ̃ * h̃
            𝔉𝓈 += w * ℵ̃ * h̃s
        end

        return 𝔉ℵ, 𝔉𝓋, 𝔉𝓈
    end

    @inline function y_face_transport(i, j, k, grid, ::Val{N}, Δt, u, v, ℵ, h, hs, r) where N
        FT = eltype(grid)

        Δx = Δxᶜᶠᶜ(i, j, k, grid)
        yᶜ = Δyᶜᶜᶜ(i, j, k, grid) / 2

        u₁ = ℑyᵃᶠᵃ(i,   j, k, grid, u)
        v₁ = ℑxᶠᵃᵃ(i,   j, k, grid, v)
        u₂ = ℑyᵃᶠᵃ(i+1, j, k, grid, u)
        v₂ = ℑxᶠᵃᵃ(i+1, j, k, grid, v)

        δu = u₂ - u₁
        δv = v₂ - v₁

        𝔉ℵ = zero(FT)
        𝔉𝓋 = zero(FT)
        𝔉𝓈 = zero(FT)

        # AD: was a loop over (node, weight) pairs
    qpts = quadrature_points(FT, Val(N))
    qwts = quadrature_weights(FT, Val(N))

    for a in 1:N, b in 1:N
        ξ  = qpts[a]
        wξ = qwts[a]
        s  = qpts[b]
        ws = qwts[b]
            uξ = u₁ + ξ * δu
            vξ = v₁ + ξ * δv

            x = - Δx/2 + ξ * Δx - s * Δt * uξ
            y = - s * Δt * vξ

            𝒥 = Δt * vξ * Δx + s * Δt^2 * (δv * uξ - vξ * δu)

            ℵ̃, h̃, h̃s = reconstruct(i, j, k, grid, x, y - yᶜ, ℵ, h, hs, r)

            w = wξ * ws * 𝒥
            𝔉ℵ += w * ℵ̃
            𝔉𝓋 += w * ℵ̃ * h̃
            𝔉𝓈 += w * ℵ̃ * h̃s
        end

        return 𝔉ℵ, 𝔉𝓋, 𝔉𝓈
    end
end
