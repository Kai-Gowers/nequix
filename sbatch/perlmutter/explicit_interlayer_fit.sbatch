#!/bin/bash
#SBATCH --job-name=explicit_interlayer_fit
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=m5370
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
# 2026-12-03: fit + untwisted validation of the explicit interlayer potential. Submit from nequix/.
#   sbatch sbatch/perlmutter/explicit_interlayer_fit.sbatch explicit_interlayer/fits/<name> [fit.py args]
cd "$SLURM_SUBMIT_DIR"
export UV_NO_SYNC=1
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
OUT=$1; shift
uv run python explicit_interlayer/fit.py --out "$OUT" "$@" && uv run python explicit_interlayer/evaluate.py "$OUT"
