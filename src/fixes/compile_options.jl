# Compile options for Reactant.@compile. UPSTREAM_PASSES=true excludes the six passes Oceananigans excludes since
# CliMA/Oceananigans.jl#6625 (newer than our pin).
const UPSTREAM_PASSES = get(ENV, "UPSTREAM_PASSES", "false") == "true"
const AD_COMPILE_OPTIONS = Reactant.CompileOptions(; raise = true, raise_first = true, sync = true,
    excluded_passes = UPSTREAM_PASSES ? ["remove_loop_carried_dependencies_from_while_load_operations",
                                         "while_is_copy_simplify", "loop_unswitch",
                                         "while_elementwise_reduction_to_reduce",
                                         "greedy_while_loop_batch_fission", "zero_extent_tensor_canon"] : String[])
UPSTREAM_PASSES && @info "Reactant: excluding Oceananigans' six slow passes"
