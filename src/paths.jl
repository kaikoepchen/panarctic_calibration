# The data and output folders, the same for every config file: your own in paths_local.toml (a copy of paths.toml, not in
# the repo), otherwise the defaults in paths.toml. Included by config.jl and calibrate.jl.

using TOML

repo_dir = dirname(@__DIR__)
paths_file = joinpath(repo_dir, isfile(joinpath(repo_dir, "paths_local.toml")) ? "paths_local.toml" : "paths.toml")
paths = TOML.parsefile(paths_file)["paths"]
paths["output_dir"] = abspath(repo_dir, paths["output_dir"])   # a relative output_dir is inside the repo
@info "Folders from $paths_file" paths

data_dir = paths["data_dir"]
dir_kw   = isempty(data_dir) ? (;) : (; dir = data_dir)
