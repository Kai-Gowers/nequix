#!/bin/bash
#SBATCH --job-name=eint_eval
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=m5370
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
# 2026-12-03: evaluate learned interlayer models only. Submit from nequix/.
#   sbatch sbatch/perlmutter/explicit_interlayer_learned_eval.sbatch <model.eqx> [<model.eqx> ...] [-- --test]
cd "$SLURM_SUBMIT_DIR"
export UV_NO_SYNC=1
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
PAIR=explicit_interlayer/fits/v2_ew050
MODELS=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do MODELS+=("$1"); shift; done; [ "$1" = "--" ] && shift
for M in "${MODELS[@]}"; do
  echo "=== $M"; uv run python explicit_interlayer/evaluate_learned.py --pair $PAIR --model "$M" "$@"
done
