# Copy to env.sh and adapt. The sbatch scripts source env.sh if it exists.
export JULIA_DEPOT_PATH=/path/to/a/julia_depot   # a depot with room for Reactant (several GB)
export JULIA_NUM_PRECOMPILE_TASKS=4
export OPENBLAS_NUM_THREADS=1
# GLORYS downloads need Copernicus Marine credentials (your own account), e.g. via `copernicusmarine login`.
