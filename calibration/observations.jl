using Oceananigans, Dates, Statistics, DelimitedFiles, TOML, JLD2
using Oceananigans.ImmersedBoundaries: immersed_inactive_node
using ConservativeRegridding: Regridder, regrid!
import GeometryOps as GO

function read_targets(file = joinpath(@__DIR__, "targets.csv"))
    rows = readdlm(file, ','; header = true)[1]
    return String.(rows[:, 1]), Float64.(rows[:, 2]), Float64.(rows[:, 3])
end

# For each target: the days the satellite observed (`days`) and, per day, which box cells had valid data (`masks`,
# box cells × days); `box_cells` lists the box cells as (column, row) on the EASE2 north 25 km grid
const SAMPLING = load(joinpath(@__DIR__, "targets_sampling.jld2"), "sampling")
const BOX_CELLS = SAMPLING["box_cells"]

# EASE2 north: Lambert azimuthal equal-area on the WGS84 ellipsoid, 25 km cells; x, y in m → latitude, longitude
# (the same as Proj.jl's Proj.Transformation("EPSG:6931", "EPSG:4326"))
const A, E² = 6378137.0, 0.00669437999014
const E = sqrt(E²)
q(φ) = (1 - E²) * (sind(φ) / (1 - E² * sind(φ)^2) - log((1 - E * sind(φ)) / (1 + E * sind(φ))) / 2E)
const QP = q(90.0)

function ease2_latlon(x, y)
    qx = QP - (x^2 + y^2) / A^2
    φ = asind(clamp(qx / 2, -1, 1))
    for _ in 1:10
        s = sind(φ)
        φ += rad2deg((1 - E² * s^2)^2 / (2cosd(φ)) * (qx / (1 - E²) - s / (1 - E² * s^2) + log((1 - E * s) / (1 + E * s)) / 2E))
    end
    return φ, atand(x, -y)
end

ease2_x(i) = (-5400 + 25 * (i - 1)) * 1e3   # west edge of column i
ease2_y(j) = ( 5400 - 25 * (j - 1)) * 1e3   # north edge of row j

# Longitude and latitude of the cell corners of the model grid, (Nx + 1) × (Ny + 1), and which cells are ocean
function cell_corners(grid)
    g = Oceananigans.ImmersedBoundaries.underlying_grid(Oceananigans.Architectures.on_architecture(CPU(), grid))
    Nx, Ny = size(g)[1:2]
    return [(Oceananigans.Grids.λnode(i, j, 1, g, Face(), Face(), Center()), Oceananigans.Grids.φnode(i, j, 1, g, Face(), Face(), Center()))
            for i in 1:Nx + 1, j in 1:Ny + 1]
end

function ocean_cells(grid)
    Nx, Ny, Nz = size(grid)
    return vec([!immersed_inactive_node(i, j, Nz, grid, Center(), Center(), Center()) for i in 1:Nx, j in 1:Ny])
end

# Corners of the rectangle of EASE2 cells around the box as points on the unit sphere, ordered west → east and
# south → north like the model grid (EASE2 rows run north → south), and the position of each box cell in the rectangle
const COLUMNS   = minimum(first, BOX_CELLS):maximum(first, BOX_CELLS)
const ROWS      = minimum(last,  BOX_CELLS):maximum(last,  BOX_CELLS)
const to_sphere = GO.UnitSphereFromGeographic()
box_corners() = [to_sphere(reverse(ease2_latlon(ease2_x(i), ease2_y(j))))
                 for i in first(COLUMNS):last(COLUMNS) + 1, j in last(ROWS) + 1:-1:first(ROWS)]
const BOX_INDEX = [LinearIndices((length(COLUMNS), length(ROWS)))[i - first(COLUMNS) + 1, last(ROWS) - j + 1] for (i, j) in BOX_CELLS]

# Conservative map from the model grid to the box cells (ConservativeRegridding.jl, on the sphere), averaging over the
# ocean part of each box cell only; box cells less than half covered by model ocean are left out (NaN).
# Returns f -> values on the box cells, for a model field f (Nx × Ny matrix).
function box_regridder(model_corners::AbstractMatrix, ocean::AbstractVector)
    regridder = Regridder(GO.Spherical(), box_corners(), to_sphere.(model_corners))
    N = size(regridder, 1)
    wet = Float64.(ocean)
    ocean_fraction = regrid!(zeros(N), regridder, wet)
    usable = ocean_fraction[BOX_INDEX] .>= 0.5
    return function (f)
        g = regrid!(zeros(N), regridder, vec(f) .* wet) ./ ocean_fraction
        return ifelse.(usable, g[BOX_INDEX], NaN)
    end
end

box_regridder(grid) = box_regridder(cell_corners(grid), ocean_cells(grid))

nanmean(x) = (v = filter(isfinite, x); isempty(v) ? NaN : mean(v))

"""
    observe(output_dir, names)

The model's values of the targets `names` (targets.csv) from the run in `output_dir`: the daily mean sea-ice fields
are mapped conservatively onto the 25 km EASE2 cells of the calibration box and averaged over the same days and cells as
the satellite products (`targets_sampling.jld2`).

    conc    ice concentration ℵ                                                    (OSI SAF, daily)
    thick   ice thickness per ice area, Σ hℵ / Σ ℵ, on cells with ℵ > 0.15           (CS2SMOS, weekly: the centre day)
    albedo  albedo of the whole cell, ℵ α + (1 − ℵ) 0.05, on cells with ℵ > 0.5, mean over the 5 days of each
            CLARA-A3 period
"""
function observe(output_dir, names)
    file = joinpath(output_dir, "arctic_sea_ice.jld2")
    h, ℵ, α = (FieldTimeSeries(file, name; backend = OnDisk()) for name in ("h", "ℵ", "α"))
    regrid = box_regridder(h.grid)

    config = TOML.parsefile(joinpath(output_dir, "config.toml"))
    start, stop = DateTime(config["time"]["start_date"]), DateTime(config["time"]["end_date"])
    config["output"]["average_hours"] == 24 || error("observe needs daily means (average_hours = 24) in $output_dir")
    h.times[end] ≥ Dates.value(Millisecond(stop - start)) / 1000 - 1 || error("the run in $output_dir did not reach end_date")
    record = Dict(Date(start + Millisecond(round(Int, 1000t)) - Hour(12)) => n for (n, t) in enumerate(h.times))   # mean of that day

    cache = Dict{Date, Any}()
    function on_box(day)
        haskey(record, day) || return nothing
        get!(cache, day) do
            n = record[day]
            hn, ℵn, αn = (Array(interior(f[n]))[:, :, 1] for f in (h, ℵ, α))
            c = regrid(ℵn)
            (; conc = c, thick = regrid(hn .* ℵn) ./ max.(c, 1e-3), albedo = regrid(ℵn .* αn .+ (1 .- ℵn) .* 0.05))
        end
    end

    return map(names) do name
        quantity = first(split(name, "_"))
        (; days, masks) = SAMPLING[name]
        per_day = map(enumerate(days)) do (d, day)
            valid = masks[:, d]
            if quantity == "albedo"
                fields = filter(!isnothing, [on_box(day + Day(k)) for k in 0:4])
                isempty(fields) && return NaN
                cell = [nanmean([f.conc[c] > 0.5 ? f.albedo[c] : NaN for f in fields]) for c in eachindex(valid)]
                nanmean(cell[valid])
            else
                f = on_box(day)
                isnothing(f) && return NaN
                quantity == "conc" ? nanmean(f.conc[valid]) : nanmean(f.thick[valid .& (f.conc .> 0.15)])
            end
        end
        nanmean(per_day)
    end
end
