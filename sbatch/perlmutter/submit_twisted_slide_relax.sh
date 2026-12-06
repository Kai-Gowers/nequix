#!/bin/bash
# 2026-12-04: phonons at the model's OWN minimum. All earlier relaxpos evals used --max-follow 0, so the symmetric
# as-built cell (a sliding saddle for the model) was never left. Here: same args as submit_cotrain_slide.sh relaxpos,
# but mode following ON (kick along the softest Gamma mode + re-relax at fmax 2e-4, up to 3 rounds), with and without
# a 0.01 A rattle first. Registry-scan-only model, no omat-1 baseline. Read layer_slide / energy gain / band changes.
set -euo pipefail
cd "$(dirname "$0")/../.."   # nequix/
P=sbatch/perlmutter
TAG=v7_cotrain_regonly_mae
CKPT=checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-cotrain-registry-only-maeextra-omat-baresub-e20.nqx
TW_COMMON="--add-d3 finetuned --dft-results ../workflow/FINAL_RESULTS_TWISTED --relax positions --max-follow 3"
declare -A K=([MoS2_twist_m1_near0]=2 [MoS2_WS2_twist_m1_near0]=2 [MoS2_twist_m2_near0]=1
              [MoS2_WS2_twist_m2_near0]=1 [MoS2_twist_m3_near0]=1)
for cell in MoS2_twist_m1_near0 MoS2_WS2_twist_m1_near0 MoS2_twist_m2_near0 MoS2_WS2_twist_m2_near0 MoS2_twist_m3_near0; do
  for v in follow rattle01follow; do
    extra=""; [ $v = rattle01follow ] && extra="--rattle 0.01"
    id=$(sbatch --parsable --job-name=twisted_${cell}_relax${v}_${TAG} \
      --export=ALL,TWISTED_EXTRA_ARGS="$TW_COMMON --supercell-k ${K[$cell]} $extra" \
      $P/eval_twisted_phonons.sbatch "$CKPT" phonon_comparisons/twisted/$cell/relax${v}_${TAG} \
      ../workflow/twisted/structures/$cell)
    echo "$cell $v $id"
  done
done
