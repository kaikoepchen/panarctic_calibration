# Pan-Arctic ocean–sea ice model

Regional Arctic ocean–sea ice model built on
[NumericalEarth.jl](https://github.com/NumericalEarth/NumericalEarth.jl),
[Oceananigans.jl](https://github.com/CliMA/Oceananigans.jl) and
[ClimaSeaIce.jl](https://github.com/CliMA/ClimaSeaIce.jl), with four sea-ice parameters calibrated by ensemble Kalman
inversion. The ocean setup is from [PanArcticShenanigans](https://github.com/NoraLoose/PanArcticShenanigans) at
commit [9b47316](https://github.com/NoraLoose/PanArcticShenanigans/commit/9b473167594c66cba63c3d364866623b4d53319a).

## Model

- 30 km polar stereographic grid, 20 levels, GEBCO bathymetry; open boundaries at the Atlantic and Bering Strait edges.
- Ocean: Oceananigans with CATKE and WENO, nested in GLORYS12 (initial state and open boundaries).
- Sea ice: ClimaSeaIce slab ice and snow, EVP rheology, gamma thickness distribution of shape `s` for conduction.
- Albedo (`src/albedo.jl`): `α(Tₛ) = α_melt + ½ [1 + tanh((T_c − Tₛ) / σ)] (α_cold − α_melt)`.
- Atmosphere: JRA55-do with river runoff.

## Calibration

`calibrate.jl` calibrates `melting_albedo`, `transition_temperature`, `snow_conductivity` and `itd_shape` (16
members) against 208 targets in a central Arctic box, Oct 2010 – Sep 2015: concentration (OSI SAF), thickness
(CS2SMOS) and albedo (CLARA-A3). `calibration/observations.jl` maps the model output onto the 25 km EASE2 cells of
the box and averages it like the satellite data. `config.toml` holds the calibrated values.

## Running

Julia 1.13.

```bash
julia +1.13 --project=. -e 'using Pkg; Pkg.instantiate()'
julia +1.13 --project=. panarctic.jl            # or: panarctic.jl my_config.toml
sbatch -c 2 --mem=16G -t 7-00:00:00 --wrap "julia +1.13 --project=. calibrate.jl"
```

Data are downloaded on the first run (folders in `paths.toml`). GLORYS12 needs a
[Copernicus Marine](https://marine.copernicus.eu) account (`COPERNICUSMARINE_SERVICE_USERNAME`,
`COPERNICUSMARINE_SERVICE_PASSWORD`). The first bathymetry regridding needs ~55 GB of memory. Each calibration
iteration submits the members as a Slurm array (`calibration/run_member.sbatch`); a restarted calibration continues
from `ekp.jld2`.

NumericalEarth is from the branch `fjp/net-inflow-glorys` (NumericalEarth.jl #676 and #938).

## Gradients

`gradient.jl` differentiates the box-mean ice volume with respect to `melting_albedo` with
[Reactant.jl](https://github.com/EnzymeAD/Reactant.jl) and [Enzyme.jl](https://github.com/EnzymeAD/Enzyme.jl), and
checks it against central finite differences. It needs a config with `architecture = "Reactant"`, for which
`panarctic.jl` only builds the model and loads the patches in `src/fixes/` (each says what it fixes).

```bash
sbatch gradient.sbatch config_diff_min.toml      # 2 steps of 10 min, 4 EVP substeps
sbatch gradient.sbatch config_diff_min150.toml   # the same with 150 EVP substeps
```

`EPSILONS=1e-1,1e-2` sets the finite-difference steps and `UPSTREAM_PASSES=true` excludes the six compiler passes
Oceananigans excludes since CliMA/Oceananigans.jl#6625. Building the model takes ~40 min, compiling the gradient
1.5–2 h and each gradient call 45–80 min.
