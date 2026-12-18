# Gradient of the box-mean ice volume with respect to the melting albedo, checked against finite differences.
# Needs a config with architecture = "Reactant": `julia --project=. gradient.jl config_diff_min.toml`

using Reactant, Enzyme
include("panarctic.jl")
include("calibration/observations.jl")
include("src/fixes/compile_options.jl")

differentiable || error("set architecture = \"Reactant\" in the config")

# The box mean as one weight per model cell, J = Σ W hℵ
function box_mean_weights(grid)
    cpu_grid  = on_architecture(CPU(), grid)
    regridder = Regridder(GO.Spherical(), box_corners(), to_sphere.(cell_corners(cpu_grid)))
    I   = regridder.intersections
    wet = Float64.(ocean_cells(cpu_grid))
    ocean_area = I * wet
    box    = BOX_INDEX[(ocean_area ./ regridder.dst_areas)[BOX_INDEX] .>= 0.5]
    u      = zeros(size(I, 1))
    u[box] .= 1 ./ (length(box) .* ocean_area[box])
    Nx, Ny = size(cpu_grid)[1:2]
    return reshape((transpose(I) * u) .* wet, Nx, Ny)
end

W = Reactant.to_rarray(box_mean_weights(child.grid))

function loss(simulation, α_melt, W)
    albedo = simulation.model.radiation.surface_properties.sea_ice.albedo
    set!(albedo.melting_albedo, α_melt)
    run!(simulation)
    ice = simulation.model.sea_ice.model
    return sum(W .* interior(ice.ice_thickness, :, :, 1) .* interior(ice.ice_concentration, :, :, 1))
end

function gradient(simulation, dsimulation, α_melt, dα_melt, W)
    parent(dα_melt) .= 0
    _, J = Enzyme.autodiff(Enzyme.set_strong_zero(Enzyme.ReverseWithPrimal), loss, Enzyme.Active,
                           Enzyme.Duplicated(simulation, dsimulation),
                           Enzyme.Duplicated(α_melt, dα_melt),
                           Enzyme.Const(W))
    return dα_melt, J
end

α₀ = config["albedo"]["melting_albedo"]
α_melt  = Field{Center, Center, Nothing}(child.grid); set!(α_melt, α₀)
dα_melt = Field{Center, Center, Nothing}(child.grid)
initial = deepcopy(simulation)

@info "Compiling the gradient ($(simulation.stop_iteration) steps)..."
t = time(); compiled_gradient = Reactant.@compile compile_options=AD_COMPILE_OPTIONS gradient(
    deepcopy(initial), Enzyme.make_zero(initial), α_melt, dα_melt, W)
@info "  compiled in $(round(time() - t, digits = 1)) s"

# The finite differences use the J of the gradient program: a separately compiled forward run was slower per call
function evaluate(α)
    set!(α_melt, α)
    sim = deepcopy(initial)
    t = time(); dJ, J = compiled_gradient(sim, Enzyme.make_zero(initial), α_melt, dα_melt, W)
    J = Reactant.to_number(J); dJ = Array(interior(dJ, :, :, 1))
    @info "  α_melt = $α: J = $J m, Enzyme dJ/dα_melt = $(sum(dJ)) m, nonzero in $(count(!iszero, dJ)) cells ($(round(time() - t, digits = 1)) s)"
    return J, dJ
end

J₀, dJ₀ = evaluate(α₀)
write("dJ_$(get(ENV, "SLURM_JOB_ID", "manual")).bin", dJ₀)
J₀_again, _ = evaluate(α₀)
@info "  noise, the same run twice: ΔJ = $((J₀_again - J₀) / eps(J₀)) round-offs"

enzyme_gradient = sum(dJ₀)
for ε in parse.(Float64, split(get(ENV, "EPSILONS", "1e-1,1e-2,1e-3"), ","))
    J₊, _ = evaluate(α₀ + ε)
    J₋, _ = evaluate(α₀ - ε)
    fd = (J₊ - J₋) / 2ε
    @info "  finite difference (ε = $ε): $fd m (Enzyme: $enzyme_gradient m, relative difference " *
          "$(abs(enzyme_gradient - fd) / abs(fd)), ΔJ = $(round((J₊ - J₋) / eps(J₀), digits = 1)) round-offs); " *
          "above $((J₊ - J₀) / ε), below $((J₀ - J₋) / ε)"
end
