#!/bin/bash
#SBATCH --job-name=bulk_layered_phonons
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=m5370
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
# 2026-12-01: bulk 2H TMD phonons, pretrained vs fine-tuned. Submit from nequix/.
cd "$SLURM_SUBMIT_DIR"
export UV_NO_SYNC=1
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run python scripts/bulk_layered_phonons.py "$@"
