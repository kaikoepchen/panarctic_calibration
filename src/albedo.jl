#     α(Tₛ) = α_melt + ½ [1 + tanh((T_c − Tₛ) / σ)] (α_cold − α_melt)

using Adapt

struct TanhAlbedo{FT, P, T}
    cold_albedo            :: FT   # α_cold
    melting_albedo         :: P    # α_melt, a 2D field
    transition_temperature :: P    # T_c (°C), a 2D field
    transition_width       :: FT   # σ (°C)
    surface_temperature    :: T    # Tₛ (°C)
end

function TanhAlbedo(surface_temperature; cold_albedo = 0.81, melting_albedo = 0.64,
                    transition_temperature = -2.0, transition_width = 2.0)
    grid = surface_temperature.grid
    FT = eltype(grid)
    parameter_field(value) = (f = Field{Center, Center, Nothing}(grid); set!(f, value); f)
    return TanhAlbedo(convert(FT, cold_albedo), parameter_field(melting_albedo),
                      parameter_field(transition_temperature), convert(FT, transition_width), surface_temperature)
end

Adapt.@adapt_structure TanhAlbedo

Base.summary(α::TanhAlbedo) = string("TanhAlbedo(", α.cold_albedo, " → α_melt field, T_c field, σ = ", α.transition_width, " °C)")
Base.show(io::IO, α::TanhAlbedo) = print(io, summary(α))

@inline function tanh_albedo(α, i, j, Tₛ)
    α_melt = @inbounds α.melting_albedo[i, j, 1]
    T_c    = @inbounds α.transition_temperature[i, j, 1]
    return α_melt + (1 + tanh((T_c - Tₛ) / α.transition_width)) / 2 * (α.cold_albedo - α_melt)
end

# NumericalEarth evaluates the albedo of a SurfaceRadiationProperties at each surface point through stateindex
@inline NumericalEarth.stateindex(α::TanhAlbedo, i, j, k, grid, time, loc, args...) =
    @inbounds tanh_albedo(α, i, j, α.surface_temperature[i, j, 1])
