#!/bin/bash
# 2026-12-06: tighter relaxation for the small-angle cells left with a tiny Γ shear negative after the
# production recipe (m4 -0.015, m6 -0.014 THz). Those modes sat above the default follow threshold
# (-0.02 THz), so mode-following never acted on them (m6: 0 rounds, m4: stopped after 1).
# Here: fmax 1e-4 eV/A (follow rounds 2e-5), follow threshold 0.005 THz, up to 5 follow rounds.
# Output geom prefix relaxtightfollow; projection (afterok) -> twisted_fc_projection_2026-12-06_small_angle_tight/<cell>.
set -euo pipefail
cd "$(dirname "$0")/../.."   # nequix/
P=sbatch/perlmutter
TAG=v7_cotrain_regonly_mae
CKPT=checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-cotrain-registry-only-maeextra-omat-baresub-e20.nqx
ARGS="--add-d3 finetuned --relax positions --supercell-k 1 --fmax 1e-4 --max-steps 5000 \
--max-follow 5 --follow-threshold 0.005 --follow-fmax-factor 0.2"
declare -A T=([MoS2_twist_m4_near0]=04:00:00 [MoS2_twist_m6_near0]=10:00:00)
for cell in MoS2_twist_m4_near0 MoS2_twist_m6_near0; do
  id=$(sbatch --parsable --time=${T[$cell]} --job-name=twisted_${cell}_relaxtightfollow_${TAG} \
    --export=ALL,TWISTED_EXTRA_ARGS="$ARGS" \
    $P/eval_twisted_phonons.sbatch "$CKPT" phonon_comparisons/twisted/$cell/relaxtightfollow_${TAG} \
    ../workflow/twisted/structures/$cell)
  echo "$cell eval $id"
  pid=$(sbatch --parsable --time=${T[$cell]} --dependency=afterok:$id \
    $P/project_model_twisted_fcs.sbatch --models $TAG --cells $cell --k 1 --geoms relaxtightfollow \
    --out phonon_comparisons/twisted_fc_projection_2026-12-06_small_angle_tight/$cell)
  echo "$cell projection $pid"
done
