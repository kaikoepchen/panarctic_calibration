# Pan-Arctic coupled ocean–sea ice simulation (test configuration).
# Settings are read from a TOML file: `julia +1.13 --project=. panarctic.jl [config.toml]`. See README.
# The sea-ice albedo (src/albedo.jl) and the calibrated sea-ice parameters are set in the config file.
# With architecture = "Reactant" the model is only built here; gradient.jl runs it.

include("src/setup.jl")
include("src/fixes/jra55_read_fix.jl")
# The atmospheric pressure on the nested ocean ([atmosphere] pressure, off by default; see config.toml). NumericalEarth
# applies it to a nested ocean by itself, so switching it off needs nested_pressure_off.jl
get(atmosphere_config, "pressure", false) || include("src/fixes/nested_pressure_off.jl")
arch isa ReactantState && include("src/fixes/nested_hypot.jl")
arch isa ReactantState && include("src/fixes/wet_depth_eps.jl")
arch isa ReactantState && include("src/fixes/land_routing.jl")
arch isa ReactantState && include("src/fixes/sea_ice_zero_guard.jl")
arch isa ReactantState && include("src/fixes/land_init_guard.jl")
arch isa ReactantState && include("src/fixes/evp_trace.jl")
arch isa ReactantState && include("src/fixes/remapping_quadrature.jl")
include("src/volume_control.jl")
include("src/albedo.jl")

# Keep the config and folders of this run with its output (replacing those of an earlier run of the same experiment)
isfile(run_config_file) && samefile(config_file, run_config_file) || cp(config_file, run_config_file; force = true)
isfile(run_paths_file) && samefile(paths_file, run_paths_file) || cp(paths_file, run_paths_file; force = true)
@info "Experiment \"$experiment\": output in $output_dir, config and folders copied to $output_dir"

using Oceananigans.BoundaryConditions: ObliqueRadiation, TracerReservoir
using Printf
import ClimaSeaIce
using ClimaSeaIce: IncrementalRemapping, snow_slab_thermodynamics, PrescribedTemperature
using ClimaSeaIce.Rheologies: ElastoViscoPlasticRheology
using ClimaSeaIce.SeaIceDynamics: SplitExplicitSolver
using NumericalEarth.SeaIces: sea_ice_dynamics
using NumericalEarth.Radiations: SeaIceAlbedo, SurfaceRadiationProperties
using Oceananigans.Models.HydrostaticFreeSurfaceModels.SplitExplicitFreeSurfaces: FixedTimeStepSize
using NumericalEarth.DataWrangling: matching_bathymetry

# ## Ocean, nested in GLORYS
#
# nested_ocean_simulation (NumericalEarth.jl#676) reads GLORYS on strips along the open sides, the Atlantic
# (j = 1) and Pacific (j = Ny) edges, and starts the ocean from GLORYS on start_date. On the open sides:
# velocities: oblique radiation (Raymond & Kuo 1984), nudged toward GLORYS on inflow, on both the normal and
# the tangential component. Tracers: reservoirs (as in MOM6) that relax toward GLORYS over a length scale on
# inflow. Barotropic transport: Flather. Near the open sides, the bathymetry is blended toward GLORYS's
# seafloor, and T, S and the baroclinic velocities can relax toward GLORYS in a band (relaxation_hours).
# The net inflow through the two open sides together is pinned (volume_control.jl): with follow_glorys_volume = true
# (config.toml) it follows GLORYS's domain-mean η.
# The child grid is a copy of `grid` with Open sides and the blended bathymetry: use child.grid below.

bc = config["boundaries"]

# AD: a compiled run cannot read files, so all forcing records of the run are held in memory
differentiable = arch isa ReactantState
run_days = ceil(Int, (end_date - start_date) / Day(1))
glorys_memory = differentiable ? (; parent_time_indices_in_memory = run_days + 2) : (;)
ice_memory    = differentiable ? (; time_indices_in_memory = run_days + 2) : (;)
jra55_memory  = differentiable ? (; time_indices_in_memory = 8 * (run_days + 1) + 1) : (;)

sea_ice_settings = get(config, "sea_ice", Dict{String, Any}())
closure = CATKEVerticalDiffusivity()   # vertical mixing

Δt = config["time"]["dt_minutes"] * minutes
# AD: the adaptive discretization keeps its time step in a Ref, which cannot be traced
time_discretization = differentiable ? ExplicitTimeDiscretization() :
                                       AdaptiveVerticallyImplicitDiscretization(cfl=0.5)
net_inflow = net_inflow_setting(bc)
net_inflow_depth_exponent = get(bc, "net_inflow_depth_exponent", 0)
@info "Open boundaries: net inflow $(net_inflow isa Ref ? "follows GLORYS's volume" : isnothing(net_inflow) ? "free (Flather only)" : "$net_inflow m³/s"), pin ∝ H^$net_inflow_depth_exponent"

# AD: the barotropic substep count is computed on a CPU copy of the grid
free_surface_kw = if differentiable
    barotropic = FixedTimeStepSize(on_architecture(CPU(), grid); cfl = 0.7)
    substeps = ceil(Int, 2 * Δt / barotropic.Δt_barotropic)
    @info "Barotropic substepping pinned for Reactant" substeps Δt_barotropic = barotropic.Δt_barotropic
    (; substeps)
else
    (; cfl = 0.7, fixed_Δt = Δt)
end

# AD: the parent seafloor is computed on a CPU copy of the grid (regrid_bathymetry reduces on the host)
differentiable_ocean_kw = if differentiable
    host_grid = on_architecture(CPU(), grid).underlying_grid
    region = BoundingBox(host_grid; padding = default_horizontal_padding(dataset))
    metadatum = something(matching_bathymetry(dataset; region, dir_kw...),
                          Metadatum(:temperature; dataset, date = start_date, region, dir_kw...))
    # AD: the inverse barometer branches on a traced value; with pressure off its response is zero anyway
    (; parent_bottom_height = regrid_bathymetry(host_grid, metadatum; major_basins = Inf),
       parent_includes_inverse_barometer = true,
       stop_time = nothing)   # AD: stop_time = Inf cannot become a step count under Reactant
else
    (;)
end

ocean = nested_ocean_simulation(grid, dataset;
                                differentiable_ocean_kw...,
                                dates = (start_date, end_date),
                                dir_kw...,
                                Δt,
                                open_sides = (:south, :north),
                                normal_velocity_scheme = ObliqueRadiation(inflow_timescale = bc["velocity_inflow_days"] * days),
                                tracer_scheme = TracerReservoir(inflow_length_scale = bc["tracer_inflow_km"] * kilometers),
                                relaxation_rate = bc["relaxation_hours"] > 0 ? 1 / (bc["relaxation_hours"] * hours) : nothing,
                                net_inflow, net_inflow_depth_exponent, glorys_memory...,
                                free_surface = SplitExplicitFreeSurface(grid; free_surface_kw...),
                                momentum_advection = WENOVectorInvariant(; order=5, time_discretization),
                                tracer_advection = WENO(; order=7, time_discretization, minimum_buffer_upwind_order=1),
                                closure)

child = ocean.model.child   # the regional ocean model; ocean.model also holds the GLORYS parent

# ## Sea ice
#
# Ice enters and leaves through the open sides, with GLORYS thickness and concentration on inflow, and starts
# from GLORYS on start_date.
# EVP dynamics (default). Incremental remapping (Lipscomb & Hunke 2004) transports ice area and volume together, so
# the thickness h = volume / area stays bounded where the concentration is small; it needs forward-Euler steps
# (the NumericalEarth default) and an ice Courant number below one. WENO advected h and ℵ separately and inflated
# h to hundreds of metres in nearly ice-free cells (PanArcticShenanigans #29).
#
# [sea_ice] settings, each with NumericalEarth's or ClimaSeaIce's value as the default (GLORYS12's LIM2, ORCA-LIM, in
# brackets where it differs; GLORYS12's own values are not published, these are LIM2's reference values):
#   ice_salinity = 4                    salinity of sea ice, g/kg (6)
#   ice_ocean_drag_coefficient = 5.5e-3 ice–ocean drag (5e-3)
#   ice_compressive_strength = 27500    P*, N/m² (20 000)
#   minimum_plastic_stress = 2e-9       the EVP's minimum deformation rate Δ, s⁻¹ (LIM2's creep limit 1e-8)
#   evp_substeps = 150                  EVP substeps per time step
#   ice_conductivity = 2                W m⁻¹ K⁻¹ (2.034)
#   snow_conductivity = 0.31            W m⁻¹ K⁻¹ (0.22)
#   itd_shape = 0                       shape s of a gamma ice thickness distribution around the cell mean (Toppaladoddi &
#                                       Wettlaufer 2015, s = q + 1): conduction through the ice × s/(s − 1); 0 = none
#   emissivity = 1                      of the snow and ice surface
#   albedo = "constant"                 0.7, or "ccsm3": NumericalEarth's SeaIceAlbedo (Briegleb et al. 2004), lower for
#                                       melting ice and snow and for thin ice, closer to LIM2's state-dependent albedo,
#                                       or "tanh": the smooth function of surface temperature of albedo.jl, with its
#                                       parameters in [albedo]
ice_salinity               = get(sea_ice_settings, "ice_salinity", 4)
ice_ocean_drag_coefficient = get(sea_ice_settings, "ice_ocean_drag_coefficient", 5.5e-3)
ice_compressive_strength   = get(sea_ice_settings, "ice_compressive_strength", 27500)
minimum_plastic_stress     = get(sea_ice_settings, "minimum_plastic_stress", 2e-9)
evp_substeps               = get(sea_ice_settings, "evp_substeps", 150)
ice_conductivity           = get(sea_ice_settings, "ice_conductivity", 2)
snow_conductivity          = get(sea_ice_settings, "snow_conductivity", nothing)   # nothing: NumericalEarth's snow (0.31)
itd_shape                  = get(sea_ice_settings, "itd_shape", 0)
emissivity                 = get(sea_ice_settings, "emissivity", 1.0)
albedo                     = get(sea_ice_settings, "albedo", "constant")
albedo in ("constant", "ccsm3", "tanh") || error("[sea_ice] albedo must be \"constant\", \"ccsm3\" or \"tanh\", not \"$albedo\"")
itd_shape == 0 || itd_shape > 1 || error("[sea_ice] itd_shape must be 0 (none) or > 1, not $itd_shape")

dynamics = sea_ice_dynamics(child.grid, ocean; sea_ice_ocean_drag_coefficient = ice_ocean_drag_coefficient,
                            rheology = ElastoViscoPlasticRheology(; ice_compressive_strength, minimum_plastic_stress),
                            solver = SplitExplicitSolver(child.grid; substeps = evp_substeps))

# NumericalEarth's default snow (sea_ice_simulation.jl), with another conductivity
snow_kw = isnothing(snow_conductivity) ? (;) :
    (; snow_thermodynamics = snow_slab_thermodynamics(child.grid; conductivity = Float64(snow_conductivity),
             top_heat_boundary_condition = PrescribedTemperature(Field{Center, Center, Nothing}(child.grid).data)))

@info "Sea ice: salinity $ice_salinity, ice–ocean drag $ice_ocean_drag_coefficient, P* $ice_compressive_strength N/m², " *
      "minimum Δ $minimum_plastic_stress s⁻¹, EVP substeps $evp_substeps, conductivity $ice_conductivity W/m/K (ice), " *
      "$(something(snow_conductivity, 0.31)) W/m/K (snow), thickness distribution shape $itd_shape, emissivity $emissivity, albedo $albedo"

# The gamma ice thickness distribution changes only the conduction through the ice (ClimaSeaIce's ConductiveFlux)
FT = eltype(child.grid)
thickness_distribution = itd_shape == 0 ? nothing :
    ClimaSeaIce.GammaThicknessDistribution(FT; minimum_shape = itd_shape, maximum_shape = itd_shape)
internal_heat_flux = ClimaSeaIce.ConductiveFlux(FT; conductivity = ice_conductivity, itd_shape = thickness_distribution)

sea_ice = nested_sea_ice_simulation(ocean, dataset; dates = (start_date, end_date), dir_kw...,
                                    advection = IncrementalRemapping(), timestepper = :ForwardEuler,
                                    ice_salinity, dynamics, internal_heat_flux, snow_kw..., ice_memory...)

# ## Atmosphere and coupled model

# The atmosphere ([atmosphere] forcing, config.jl), for the run's own dates, so the winds match the GLORYS initial and
# boundary data. Its time, like the model's, counts from start_date; one extra day at the end covers the last time step.

jra55 = (; dataset = MultiYearJRA55(), start_date, end_date = end_date + Day(1), jra55_memory...)   # atmosphere_forcing == "jra55"

atmosphere    = JRA55PrescribedAtmosphere(arch; jra55..., dir_kw...)
# The CCSM3 albedo needs the exposed surface temperature: the snow's top surface (also the ice's where there is no snow).
# With snow, the ice's top_surface_temperature is the snow–ice interface (as in NumericalEarth's one_degree_simulation).
exposed_surface_temperature = isnothing(sea_ice.model.snow_thermodynamics) ?
    sea_ice.model.ice_thermodynamics.top_surface_temperature : sea_ice.model.snow_thermodynamics.top_surface_temperature
sea_ice_albedo = albedo == "constant" ? 0.7 :
                 albedo == "ccsm3"    ? SeaIceAlbedo(sea_ice.model.ice_thickness, sea_ice.model.snow_thickness, exposed_surface_temperature) :
                 TanhAlbedo(exposed_surface_temperature; (Symbol(k) => v for (k, v) in config["albedo"])...)
albedo == "tanh" && @info "Sea-ice albedo: $sea_ice_albedo"
radiation_kw  = albedo == "constant" && emissivity == 1 ? (;) :
    (; sea_ice_surface = SurfaceRadiationProperties(sea_ice_albedo, emissivity))
radiation     = JRA55PrescribedRadiation(arch; jra55..., dir_kw..., radiation_kw...)
land          = JRA55PrescribedLand(child.grid; jra55..., dir_kw...)

# Turbulent air–sea and air–ice fluxes: NumericalEarth's defaults (Monin–Obukhov similarity theory)
# AD: a fixed number of flux iterations, since a convergence loop cannot be traced
differentiable_flux_kw = if differentiable
    FT = eltype(grid)
    sea_ice_stability = NumericalEarth.EarthSystemModels.InterfaceComputations.atmosphere_sea_ice_stability_functions(FT)
    (; atmosphere_ocean_fluxes   = SimilarityTheoryFluxes(FT; solver_stop_criteria = FixedIterations(8)),
       atmosphere_sea_ice_fluxes = SimilarityTheoryFluxes(FT; stability_functions = sea_ice_stability,
                                                              solver_stop_criteria = FixedIterations(8)))
else
    (;)
end

coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, land, radiation, differentiable_flux_kw...)

# ## Simulation

simulation = differentiable ? Simulation(coupled_model; Δt, stop_time, verbose = false) :
                              Simulation(coupled_model; Δt, stop_time)

# Callbacks, output and run! (GPU and CPU runs only)
if !differentiable

wall_time = Ref(time_ns())

function progress(sim)
    T = child.tracers.T
    S = child.tracers.S
    u, v, w = child.velocities
    h = sea_ice.model.ice_thickness
    msg = @sprintf("time: %s, iter: %d, extrema(T, S): (%.1f, %.1f) °C (%.1f, %.1f) psu, max |u|, |v|, |w| (%.2e, %.2e, %.2e) m/s max(h): %.2f m, wall: %s",
                   prettytime(sim), iteration(sim),
                   extrema(T)..., extrema(S)..., maximum(abs, u), maximum(abs, v), maximum(abs, w), maximum(h),
                   prettytime(1e-9 * (time_ns() - wall_time[])))
    @info msg
    wall_time[] = time_ns()
    return nothing
end

add_callback!(simulation, progress, TimeInterval(1hours))

function ice_progress(sim)
    uᵢ, vᵢ = sim.model.sea_ice.model.velocities
    @info @sprintf("    ice: max |u| = %.2f m/s, max |v| = %.2f m/s", maximum(abs, uᵢ), maximum(abs, vᵢ))
    return nothing
end
add_callback!(simulation, ice_progress, TimeInterval(1hours))

# The net inflow follows GLORYS's domain-mean η: set before every time step (volume_control.jl), from GLORYS's free
# surface over the whole domain (2D, small; the run itself holds GLORYS only on strips along the open sides)
if net_inflow isa Ref
    parent_η = parent_free_surface(grid, dataset, (start_date, end_date + Day(1)); dir_kw...)
    add_glorys_volume_target!(simulation, net_inflow, child, parent_η, bc["volume_relaxation_days"] * days;
                              tendency = get(bc, "follow_glorys_tendency", false))
end

# ## Output: time averages and checkpoints
#
# Averages over `average_hours` (daily by default) of the 3D ocean state, the free surface and the sea ice,
# in single precision. Checkpoints of the full model state every `checkpoint_days`, for restarts.

output  = config["output"]
restart = output["restart"]

(; u, v) = child.velocities
η = child.free_surface.displacement
ocean_outputs   = (; T = child.tracers.T, S = child.tracers.S, u, v, η)
# The sea-ice albedo as a field (for the albedo targets of observations.jl)
@inline surface_albedo(i, j, k, grid, α) = NumericalEarth.stateindex(α, i, j, k, grid, nothing, (Center, Center, Center))
α = KernelFunctionOperation{Center, Center, Nothing}(surface_albedo, child.grid, sea_ice_albedo)

sea_ice_outputs = (; h = sea_ice.model.ice_thickness, ℵ = sea_ice.model.ice_concentration,
                     hs = sea_ice.model.snow_thickness, α,
                     uᵢ = sea_ice.model.velocities.u, vᵢ = sea_ice.model.velocities.v)

# Attached to the coupled simulation, whose run loop accumulates the averages every time step.
# On a restart, append to the existing files instead of overwriting them.
simulation.output_writers[:ocean] = JLD2Writer(child, ocean_outputs;
                                         filename = ocean_output_file,
                                         schedule = AveragedTimeInterval(output["average_hours"] * hours),
                                         overwrite_files = !restart)

simulation.output_writers[:sea_ice] = JLD2Writer(sea_ice.model, sea_ice_outputs;
                                                 filename = sea_ice_output_file,
                                                 schedule = AveragedTimeInterval(output["average_hours"] * hours),
                                                 overwrite_files = !restart)

# The free surface alone, averaged over `free_surface_hours` (e.g. hourly, for tide gauges: storm surges last hours to
# days, which daily means smooth out). One 2D field, so cheap: ~0.8 MB per output at 15 km. Off (0) by default.
free_surface_hours = get(output, "free_surface_hours", 0)
if free_surface_hours > 0
    simulation.output_writers[:free_surface] = JLD2Writer(child, (; η);
                                                          filename = free_surface_output_file,
                                                          schedule = AveragedTimeInterval(free_surface_hours * hours),
                                                          overwrite_files = !restart)
end

simulation.output_writers[:checkpointer] = Checkpointer(coupled_model;
                                                        schedule = TimeInterval(output["checkpoint_days"] * days),
                                                        dir = output_dir,
                                                        prefix = checkpoint_prefix)

# Continue from the latest checkpoint: it replaces the initial conditions and sets all clocks.
# @allowscalar: Oceananigans restores the open-boundary radiation buffers with an element-wise copy into
# GPU arrays (small boundary rows, so this is cheap).
restart && CUDA.@allowscalar set!(simulation; checkpoint = :latest)

run!(simulation)
end
