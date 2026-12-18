# NumericalEarth's `maybe_initialize_land_surface!` branches on `clock.iteration == 0`, which is traced under Reactant.
# A no-op is safe for us: our PrescribedLand has nothing to initialize, and the coupled time_step! recomputes the land
# fluxes before any component is stepped.
@eval NumericalEarth.EarthSystemModels begin
    maybe_initialize_land_surface!(coupled_model::$(Oceananigans.AbstractModel){<:Any, <:$(ReactantState)}) = nothing
end
