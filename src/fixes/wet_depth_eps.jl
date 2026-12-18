# `eps(H)` of a traced value has no adjoint (Reactant raises it to bitcast_convert, which Enzyme cannot differentiate).
# NumericalEarth's nested open boundaries use `max(H, eps(H))` in three places; `eps(typeof(H))` gives the same forward
# values. Otherwise NumericalEarth h5fTp verbatim (ocean_boundary_relaxation.jl, ocean_open_boundaries.jl,
# ocean_boundary_bands.jl).

@eval NumericalEarth.NestedModels begin
    @inline function column_means(i, j, grid, loc, ψ, r, time)
        iᵇ, jᵇ = nearest_band_indices(r, i, j)
        H = zero(grid)
        ψ̄ = zero(grid)
        ψ̄ᵖ = zero(grid)
        for k in 1:size(grid, 3)
            w = ifelse(peripheral_node(i, j, k, grid, loc...), zero(grid), Δz(i, j, k, grid, loc...))
            H += w
            ψ̄ += w * @inbounds ψ[i, j, k]
            ψ̄ᵖ += w * band_value(r.band, iᵇ, jᵇ, k, time)
        end
        H = max(H, eps(typeof(H)))   # AD: was eps(H)
        return ψ̄ / H, ψ̄ᵖ / H
    end

    @inline function BoundaryConditions.getbc(b::ConsistentBoundaryVelocity{Dim}, s::Integer, k::Integer, grid::AbstractGrid,
                                              clock=nothing, args...) where Dim
        t = boundary_time(clock)
        sᵇ = clamp(s, b.along...)
        u = band_value_at(Val(Dim), b.series, b.index, sᵇ, k, t)
        Σ, H = wet_column_integral(Val(Dim), b.series, b.index, b.cell, s, sᵇ, grid, t)
        ū = band_value_at(Val(Dim), b.depth_mean, b.index, sᵇ, 1, t)
        correction = (ū * H - Σ) / max(H, eps(typeof(H)))   # AD: was eps(H)
        return u + ifelse(H > 0, correction, zero(correction))
    end

    @kernel function _sample_parent_depth_mean!(field, grid, loc, bounds, source, source_grid, source_loc, floor, time)
        i, j = @index(Global, NTuple)
        i′ = clamp(i, bounds[1]...)
        j′ = clamp(j, bounds[2]...)
        λ = λnode(i′, j′, 1, grid, loc[1], loc[2], Center())
        φ = φnode(i′, j′, 1, grid, loc[1], loc[2], Center())
        zᵇ = @inbounds floor[i′, j′, 1]

        U = zero(grid)
        H = zero(grid)
        levels_grid = parent_levels_grid(source_grid)
        for k in 1:size(levels_grid, 3)
            z = rnode(1, 1, k, levels_grid, Center(), Center(), Center())
            Δzᵏ = Δz(1, 1, k, levels_grid, Center(), Center(), Center())
            u = parent_value(source, (λ, φ, z), source_loc, source_grid, time, i′, j′, grid, loc[1], loc[2])
            wet = z > zᵇ
            U += ifelse(wet, u * Δzᵏ, zero(U))
            H += ifelse(wet, Δzᵏ, zero(H))
        end

        @inbounds field[i, j, 1] = ifelse(H > 0, U / max(H, eps(typeof(H))), zero(U))   # AD: was eps(H)
    end
end
