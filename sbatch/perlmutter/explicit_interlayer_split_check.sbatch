#!/bin/bash
#SBATCH --job-name=explicit_interlayer_split_check
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=m5370
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
# 2026-12-03: no-retrain split check (Nequix per layer + E_inter + D3). Submit from nequix/.
#   sbatch sbatch/perlmutter/explicit_interlayer_split_check.sbatch [split_check.py args]
cd "$SLURM_SUBMIT_DIR"
export UV_NO_SYNC=1
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run python explicit_interlayer/split_check.py "$@"
