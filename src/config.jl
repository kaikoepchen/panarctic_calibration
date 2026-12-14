# Reads the config file (first command-line argument; default config.toml) and the folders (paths.toml), and sets the
# paths. Output goes to a folder named after the experiment, inside output_dir.
# Included by setup.jl.

using TOML

config_file = isempty(ARGS) ? joinpath(dirname(@__DIR__), "config.toml") : ARGS[1]
config = TOML.parsefile(config_file)
@info "Settings from $config_file" config

include("paths.jl")   # paths (paths.toml or paths_local.toml), data_dir, dir_kw

# The atmosphere forcing the run, for its own dates: "jra55" (MultiYearJRA55). "era5" is still to add.
atmosphere_config = get(config, "atmosphere", Dict{String, Any}())
atmosphere_forcing = lowercase(get(atmosphere_config, "forcing", "jra55"))
atmosphere_forcing in ("jra55",) || error("Unknown [atmosphere] forcing \"$atmosphere_forcing\" in $config_file; use \"jra55\"")

experiment = get(config, "experiment", "")   # "" (or no setting): directly in output_dir
output_dir = mkpath(joinpath(paths["output_dir"], experiment))   # model output
run_config_file = joinpath(output_dir, "config.toml")   # copy of the config of the latest run, written by panarctic.jl
run_paths_file  = joinpath(output_dir, "paths.toml")    # and of its folders

# Output files, written by panarctic.jl; the sea ice is read by observations.jl
ocean_output_file   = joinpath(output_dir, "arctic_ocean.jld2")
sea_ice_output_file = joinpath(output_dir, "arctic_sea_ice.jld2")
free_surface_output_file = joinpath(output_dir, "arctic_free_surface.jld2")   # [output] free_surface_hours
checkpoint_prefix   = "arctic_checkpoint"   # checkpoints in output_dir, written by panarctic.jl

