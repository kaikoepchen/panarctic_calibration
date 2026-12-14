#     α(Tₛ) = α_melt + ½ [1 + tanh((T_c − Tₛ) / σ)] (α_cold − α_melt)

using Adapt

struct TanhAlbedo{FT, T}
    cold_albedo            :: FT   # α_cold
    melting_albedo         :: FT   # α_melt
    transition_temperature :: FT   # T_c (°C)
    transition_width       :: FT   # σ (°C)
    surface_temperature    :: T    # Tₛ (°C)
end

function TanhAlbedo(surface_temperature; cold_albedo = 0.81, melting_albedo = 0.64,
                    transition_temperature = -2.0, transition_width = 2.0)
    FT = eltype(surface_temperature.grid)
    return TanhAlbedo(convert(FT, cold_albedo), convert(FT, melting_albedo),
                      convert(FT, transition_temperature), convert(FT, transition_width), surface_temperature)
end

Adapt.@adapt_structure TanhAlbedo

Base.summary(α::TanhAlbedo) = string("TanhAlbedo(", α.cold_albedo, " → ", α.melting_albedo,
                                     ", T_c = ", α.transition_temperature, " °C, σ = ", α.transition_width, " °C)")
Base.show(io::IO, α::TanhAlbedo) = print(io, summary(α))

@inline tanh_albedo(α, Tₛ) = α.melting_albedo +
    (1 + tanh((α.transition_temperature - Tₛ) / α.transition_width)) / 2 * (α.cold_albedo - α.melting_albedo)

# NumericalEarth evaluates the albedo of a SurfaceRadiationProperties at each surface point through stateindex
@inline NumericalEarth.stateindex(α::TanhAlbedo, i, j, k, grid, time, loc, args...) =
    @inbounds tanh_albedo(α, α.surface_temperature[i, j, 1])
