#!/bin/bash
# Coupled gradient and finite-difference check (gradient.jl): sbatch gradient.sbatch config_diff_min.toml
#SBATCH --job-name=panarctic-gradient
#SBATCH --partition=pi_raffaele
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out

cd "$SLURM_SUBMIT_DIR"
[ -f env.sh ] && source env.sh
export TMPDIR=${REACTANT_TMPDIR:-$SLURM_SUBMIT_DIR/reactant_tmp}/job_$SLURM_JOB_ID; mkdir -p "$TMPDIR"
julia --project=. gradient.jl "${1:-config_diff_min.toml}"
