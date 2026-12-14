using EnsembleKalmanProcesses, EnsembleKalmanProcesses.ParameterDistributions, EnsembleKalmanProcesses.Localizers
using LinearAlgebra, Random, Statistics, Printf, TOML, JLD2
include("src/paths.jl")
include("calibration/observations.jl")

const BASE_CONFIG    = joinpath(@__DIR__, "config.toml")
const ROOT           = mkpath(joinpath(paths["output_dir"], "calibration"))
const STATE          = joinpath(ROOT, "ekp.jld2")
const DONE           = joinpath(ROOT, "done")
const MEMBERS        = 16
const MAX_ITERATIONS = 10
const SEED           = 2026

prior = combine_distributions([constrained_gaussian("melting_albedo",          0.58, 0.08, 0.40, 0.80),
                               constrained_gaussian("transition_temperature", -3.5,  1.5, -8.0,  0.0),
                               constrained_gaussian("snow_conductivity",       0.30, 0.08, 0.14, 0.55),
                               constrained_gaussian("itd_shape",               2.85, 0.75, 1.3,  6.0)])

const SECTION = Dict("melting_albedo"         => "albedo",
                     "transition_temperature" => "albedo",
                     "snow_conductivity"      => "sea_ice",
                     "itd_shape"              => "sea_ice")

iteration_dir(k) = joinpath(ROOT, @sprintf("iteration_%02d", k))
member_name(k, m) = joinpath("calibration", @sprintf("iteration_%02d", k), @sprintf("member_%02d", m))

function write_members(ϕ, k)
    for m in axes(ϕ, 2)
        config = TOML.parsefile(BASE_CONFIG)
        for (n, name) in enumerate(get_name(prior))
            config[SECTION[name]][name] = ϕ[n, m]
        end
        config["experiment"] = member_name(k, m)
        dir = mkpath(joinpath(paths["output_dir"], member_name(k, m)))
        open(io -> TOML.print(io, config), joinpath(dir, "config.toml"), "w")
    end
    open(joinpath(iteration_dir(k), "parameters.txt"), "w") do io
        println(io, join(get_name(prior), " "))
        foreach(m -> println(io, join((@sprintf("%.4f", x) for x in ϕ[:, m]), " ")), axes(ϕ, 2))
    end
end

function run_members(k)
    run(ignorestatus(`sbatch --wait --array=1-$MEMBERS --chdir=$(@__DIR__) --output=$(iteration_dir(k))/member_%a.out
                      calibration/run_member.sbatch $(iteration_dir(k))`))
    G = fill(NaN, length(y), MEMBERS)
    for m in 1:MEMBERS
        try
            G[:, m] = observe(joinpath(paths["output_dir"], member_name(k, m)), target_names)
        catch e
            @warn "Member $m of iteration $k has no usable output; counted as failed" exception = e
        end
    end
    return G
end

target_names, y, σ = read_targets()

ekp = if isfile(STATE)
    load(STATE, "ekp")
else
    initial_ensemble = construct_initial_ensemble(MersenneTwister(SEED), prior, MEMBERS)
    EnsembleKalmanProcess(initial_ensemble, y, Diagonal(σ .^ 2), Inversion();
                          rng = MersenneTwister(SEED),
                          scheduler = DataMisfitController(terminate_at = 1),
                          localization_method = Localizers.NoLocalization(),
                          accelerator = DefaultAccelerator(),
                          failure_handler_method = SampleSuccGauss())
end

isfile(STATE) || rm(DONE; force = true)
iterations = isfile(DONE) ? (1:0) : (get_N_iterations(ekp):MAX_ITERATIONS - 1)
for k in iterations
    ϕ = get_ϕ_final(prior, ekp)
    write_members(ϕ, k)
    @info "Iteration $k: running $MEMBERS members"

    G = run_members(k)
    misfit = [nanmean(((G[:, m] .- y) ./ σ) .^ 2) for m in 1:MEMBERS]
    jldsave(joinpath(iteration_dir(k), "G.jld2"); ϕ, G, misfit)
    any(isfinite, misfit) || error("Iteration $k: no member gave usable output; see the member logs in $(iteration_dir(k))")
    @info @sprintf("Iteration %d: %d members finished, misfit per target: mean %.2f, best %.2f", k,
                   count(isfinite, misfit), mean(filter(isfinite, misfit)), minimum(filter(isfinite, misfit)))

    update_ensemble!(ekp, G)
    jldsave(STATE; ekp)
    @info "Updated ensemble means: " *
          join((@sprintf("%s %.4f", n, x) for (n, x) in zip(get_name(prior), mean(get_ϕ_final(prior, ekp); dims = 2))), ", ")
    sum(get_Δt(ekp)) >= 1 && (touch(DONE); break)
end

@info "Calibrated parameters (ensemble mean): " *
      join((@sprintf("%s = %.4f", n, x) for (n, x) in zip(get_name(prior), mean(get_ϕ_final(prior, ekp); dims = 2))), ", ")
