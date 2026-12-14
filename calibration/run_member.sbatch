#!/bin/bash
# One ensemble member of the calibration: started by calibrate.jl as an array job (task m = member m), with the
# iteration folder as the argument. Adapt the partition, GPU type and time to your cluster; `julia` must be 1.13.
#SBATCH --job-name=panarctic-member
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00

member=$(printf "member_%02d" "$SLURM_ARRAY_TASK_ID")
julia --project=. panarctic.jl "$1/$member/config.toml"
