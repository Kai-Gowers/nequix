#!/bin/bash
#SBATCH --job-name=eval_gamma_interlayer_modes
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=m5370
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
# Perlmutter wrapper (2026-11-30): shared GPU QOS, 1x A100. Submit from nequix/ with --job-name=<experiment>.
# Runs the UNCHANGED Andromeda body sbatch/eval_gamma_interlayer_modes.sbatch (its #SBATCH lines are ignored when exec'd by bash);
# same positional args and env vars (pass env vars via --export=ALL,VAR=...).
cd "$SLURM_SUBMIT_DIR"
export UV_NO_SYNC=1   # use the existing .venv as-is; never resolve/sync on a compute node
export UV_CACHE_DIR="$SCRATCH/.cache/uv"   # $HOME (DVS) refuses flock on compute nodes -> "failed to lock ~/.cache/uv/.lock: os error 524" (jobs 62325610/23)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec bash sbatch/eval_gamma_interlayer_modes.sbatch "$@"
