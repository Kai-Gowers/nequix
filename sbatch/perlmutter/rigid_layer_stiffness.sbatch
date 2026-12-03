#!/bin/bash
#SBATCH --job-name=rigid_layer_stiffness
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=m5370
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
# Step-1 diagnostic (2026-12-01): rigid-layer shear/breathing stiffness, labels vs models. Submit from nequix/.
cd "$SLURM_SUBMIT_DIR"
export UV_NO_SYNC=1
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run python scripts/rigid_layer_stiffness.py "$@"
