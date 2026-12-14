# The model domain: its map projection and extent, which do not depend on the grid spacing or the config. Included by
# setup.jl (the model grid).

# Polar stereographic (ConformalConicGrid, λ₀ = −40°). Open boundaries on the Atlantic (south) and Pacific (north) edges.
const domain_projection = (central_longitude  = -40,   # λ₀: mid-Atlantic
                           standard_parallel  = 90,
                           latitude_of_origin = 90)
const domain_x = (-3280e3, 3616e3)   # west–east projected extent (m)
const domain_y = (-4100e3, 2700e3)   # south–north projected extent (m)

