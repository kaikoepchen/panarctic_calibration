# River routing searches the target grid for outlet cells on the host, which fails on a ReactantState grid
# ("Scalar indexing is disallowed"). Routing is switched off under Reactant, so river and iceberg freshwater is not
# routed to the outlets: a physics difference from the production model.
@eval NumericalEarth.Lands begin
    routable_grid(grid) =
        !(Oceananigans.Architectures.child_architecture(grid) isa Oceananigans.Architectures.ReactantState) &&
        !(topology(grid, 1) === Flat && topology(grid, 2) === Flat)
end
