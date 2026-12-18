# ClimaSeaIce's forward-Euler step starts with `model.clock.iteration == 0 && update_state!(model)`, which cannot branch
# on a traced iteration. Dropping it is safe: the step ends with update_state!, and run! updates the state before the
# first step. Otherwise src/sea_ice_fe_step.jl of ClimaSeaIce 1u7zA verbatim.
import ClimaSeaIce

@eval ClimaSeaIce begin
    function Oceananigans.TimeSteppers.time_step!(model::FESeaIceModel, Δt; kwargs...)

        # Compute advective tendencies and update advected tracers
        compute_tendencies!(model, Δt)

        # This is an implicit (or split-explicit) step to advance momentum.
        time_step_momentum!(model, model.dynamics, Δt)

        # Dynamic step for tracers
        dynamic_time_step!(model, Δt)

        # Perform the thermodynamic step
        thermodynamic_time_step!(model, model.ice_thermodynamics, model.snow_thermodynamics, Δt)

        tick!(model.clock, Δt)
        update_state!(model)

        return nothing
    end
end
