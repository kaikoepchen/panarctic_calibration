# Traces the EVP substep loop instead of unrolling it (forward compile on a 20x20 grid with 10 substeps: 1201 s unrolled,
# 170 s traced). The loop is unrolled by two so that its body has no branch on the traced substep counter.
# Otherwise split_explicit_momentum_equations.jl:120-215 of ClimaSeaIce 1u7zA verbatim.

import Reactant.ReactantCore

# ClimaSeaIce does not depend on Reactant, so bind ReactantCore as a const
isdefined(ClimaSeaIce.SeaIceDynamics, :ReactantCore) ||
    @eval ClimaSeaIce.SeaIceDynamics const ReactantCore = $(Reactant.ReactantCore)

@eval ClimaSeaIce.SeaIceDynamics begin
    function time_step_momentum!(model, dynamics::SplitExplicitMomentumEquation, Δt)

        grid = model.velocities.u.grid
        arch = architecture(grid)

        # Unwrap variables
        rheology      = dynamics.rheology
        u, v          = model.velocities
        free_drift    = dynamics.free_drift
        clock         = model.clock
        coriolis      = dynamics.coriolis
        massmin       = dynamics.minimum_mass
        ℵmin          = dynamics.minimum_concentration
        u_forcing     = model.forcing.u
        v_forcing     = model.forcing.v
        Gu            = model.timestepper.Gⁿ.u
        Gv            = model.timestepper.Gⁿ.v
        u_immersed_bc = u.boundary_conditions.immersed
        v_immersed_bc = v.boundary_conditions.immersed
        top_stress    = dynamics.external_momentum_stresses.top
        basal_stress  = dynamics.basal_stress
        bottom_stress = dynamics.external_momentum_stresses.bottom
        model_fields  = merge(dynamics.auxiliaries.fields, model.velocities,
                           (; h = model.ice_thickness,
                              ℵ = model.ice_concentration,
                              ρ = model.sea_ice_density,
                              free_surface = dynamics.free_surface))

        reset_velocities!(u, v, model.timestepper)
        initialize_rheology!(model, dynamics.rheology)

        # Refresh the externally-provided stresses / velocities and fill their (extended) halos once per time step.
        update_external_stress!(top_stress, grid)
        update_external_stress!(bottom_stress, grid)
        update_free_surface!(dynamics.free_surface)

        params = dynamics.solver.kernel_parameters

        u_velocity_kernel!, _ = configure_kernel(arch, grid, params, _u_velocity_step!)
        v_velocity_kernel!, _ = configure_kernel(arch, grid, params, _v_velocity_step!)

        substeps = dynamics.solver.substeps

        u_args = (u, grid, Δt, substeps, rheology, model_fields, free_drift, clock, coriolis, massmin, ℵmin, u_immersed_bc, top_stress, bottom_stress, basal_stress, u_forcing)
        v_args = (v, grid, Δt, substeps, rheology, model_fields, free_drift, clock, coriolis, massmin, ℵmin, v_immersed_bc, top_stress, bottom_stress, basal_stress, v_forcing)

        u_fill_halo_args = fill_halo_arguments(u, grid, clock, fields(model))
        v_fill_halo_args = fill_halo_arguments(v, grid, clock, fields(model))
        stresses_args    = (model_fields, grid, rheology, Δt, u_immersed_bc, v_immersed_bc)

        GC.@preserve v_args u_args u_fill_halo_args v_fill_halo_args stresses_args begin
            # We need to timestep ~150 substeps, which means
            # launching ~1000 very small kernels: we are limited by
            # latency of argument conversion to GPU-compatible values.
            # To alleviate this penalty we convert first and then we substep!
            converted_u_args = convert_to_device(arch, u_args)
            converted_v_args = convert_to_device(arch, v_args)

            # Do not convert args for fill halo regions if we are in a distributed scenario
            # (We need to know that we are passing a `DistributedGrid`)
            if arch isa Distributed
                converted_u_halo = u_fill_halo_args
                converted_v_halo = v_fill_halo_args
            else
                converted_u_halo = convert_to_device(arch, u_fill_halo_args)
                converted_v_halo = convert_to_device(arch, v_fill_halo_args)
            end

            converted_stresses_args = convert_to_device(arch, stresses_args)

            fill_halo_regions!(converted_u_halo...; only_local_halos = true)
            fill_halo_regions!(converted_v_halo...; only_local_halos = true)

        ReactantCore.@trace track_numbers = false for _ in 1 : (substeps ÷ 2)
            # Odd substep: v first.
            compute_stresses!(dynamics, converted_stresses_args...)
            v_velocity_kernel!(converted_v_args...)
            fill_halo_regions!(converted_v_halo...; only_local_halos = true)
            u_velocity_kernel!(converted_u_args...)
            fill_halo_regions!(converted_u_halo...; only_local_halos = true)

            # Even substep: u first.
            compute_stresses!(dynamics, converted_stresses_args...)
            u_velocity_kernel!(converted_u_args...)
            fill_halo_regions!(converted_u_halo...; only_local_halos = true)
            v_velocity_kernel!(converted_v_args...)
            fill_halo_regions!(converted_v_halo...; only_local_halos = true)
        end

        if isodd(substeps)
            compute_stresses!(dynamics, converted_stresses_args...)
            v_velocity_kernel!(converted_v_args...)
            fill_halo_regions!(converted_v_halo...; only_local_halos = true)
            u_velocity_kernel!(converted_u_args...)
            fill_halo_regions!(converted_u_halo...; only_local_halos = true)
        end
        end

        finalize_rheology!(model_fields, rheology)

        return nothing
    end

end
