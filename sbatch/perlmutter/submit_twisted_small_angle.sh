#!/bin/bash
# 2026-12-06: production recipe on smaller twist angles with NO DFT reference (extrapolation test).
# MoS2 near0 m4 7.34 deg (366 at), m5 6.01 (546), m6 5.09 (762), m7 4.41 (1014); k = 1 (Gamma-exact).
# Same eval args as submit_twisted_slide_relax.sh (mode following, +/- 0.01 A rattle), then invariance
# projection per cell (afterok) with geoms fixed / relaxfollow / relaxrattle01follow.
set -euo pipefail
cd "$(dirname "$0")/../.."   # nequix/
P=sbatch/perlmutter
TAG=v7_cotrain_regonly_mae
CKPT=checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-cotrain-registry-only-maeextra-omat-baresub-e20.nqx
TW_COMMON="--add-d3 finetuned --relax positions --max-follow 3 --supercell-k 1"
declare -A T=([MoS2_twist_m4_near0]=02:00:00 [MoS2_twist_m5_near0]=03:00:00
              [MoS2_twist_m6_near0]=06:00:00 [MoS2_twist_m7_near0]=10:00:00)
for cell in MoS2_twist_m4_near0 MoS2_twist_m5_near0 MoS2_twist_m6_near0 MoS2_twist_m7_near0; do
  ids=()
  for v in follow rattle01follow; do
    extra=""; [ $v = rattle01follow ] && extra="--rattle 0.01"
    id=$(sbatch --parsable --time=${T[$cell]} --job-name=twisted_${cell}_relax${v}_${TAG} \
      --export=ALL,TWISTED_EXTRA_ARGS="$TW_COMMON $extra" \
      $P/eval_twisted_phonons.sbatch "$CKPT" phonon_comparisons/twisted/$cell/relax${v}_${TAG} \
      ../workflow/twisted/structures/$cell)
    ids+=($id); echo "$cell eval $v $id"
  done
  pid=$(sbatch --parsable --time=${T[$cell]} --dependency=afterok:${ids[0]}:${ids[1]} \
    $P/project_model_twisted_fcs.sbatch --models $TAG --cells $cell --k 1 \
    --geoms fixed relaxfollow relaxrattle01follow \
    --out phonon_comparisons/twisted_fc_projection_2026-12-06_small_angle/$cell)
  echo "$cell projection $pid"
done
