#!/bin/bash
#SBATCH --job-name=explicit_interlayer_learned
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=m5370
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
# 2026-12-03: train the learned interlayer correction + untwisted validation. Submit from nequix/.
#   sbatch sbatch/perlmutter/explicit_interlayer_learned.sbatch <out dir> [train_learned.py args]
cd "$SLURM_SUBMIT_DIR"
export UV_NO_SYNC=1
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
OUT=$1; shift
PAIR=explicit_interlayer/fits/v2_ew050
uv run python explicit_interlayer/train_learned.py --pair $PAIR --out "$OUT" "$@" && \
  uv run python explicit_interlayer/evaluate_learned.py --pair $PAIR --model "$OUT/best.eqx"
