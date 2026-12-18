# `hypot` on scalars in a kernel segfaults Reactant's compiler (lower-enzymexla-math -> stablehlo::AbsOp::build).
# NumericalEarth's face_sincos uses it to rotate the parent velocities onto our curvilinear child grid. |s|, |c| <= 2, so
# sqrt is exact here. Otherwise ocean_boundary_bands.jl:141-149 verbatim.

@eval NumericalEarth.NestedModels begin
    @inline function face_sincos(i, j, grid, ℓx, ℓy)
        Hx, Hy, _ = halo_size(grid)
        θ₁ = rotation_angle(max(i - (ℓx isa Face), 1 - Hx), max(j - (ℓy isa Face), 1 - Hy), grid, Center(), Center())
        θ₂ = rotation_angle(i, j, grid, Center(), Center())
        s = sin(θ₁) + sin(θ₂)
        c = cos(θ₁) + cos(θ₂)
        r = sqrt(s * s + c * c)   # AD: was hypot(s, c)
        return s / r, c / r
    end
end
