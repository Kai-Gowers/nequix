#!/bin/bash
# Co-training run (2026-12-02): twm1 + E/F/stress co-training on the registry scan + twisted MoS2 m1 rigid slide.
# EXPERIMENTS.md row "twm1 + slide/registry co-train". Same eval args as submit_v7_ablations.sh (twm1 block), plus the
# 5th twisted ref MoS2_WS2_twist_m2_near0 and the Gamma interlayer eval. Run from nequix/:
#   bash sbatch/perlmutter/submit_cotrain_slide.sh
set -euo pipefail
cd "$(dirname "$0")/../.."   # nequix/

P=sbatch/perlmutter
# Variants: NAME=<config basename> TAG=<eval tag> bash ...  (2026-12-02: maeextra = NAME=...-cotrain-slide-registry-maeextra-omat-baresub-e20 TAG=v7_twm1_cotrain_maeextra)
NAME=${NAME:-nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-cotrain-slide-registry-omat-baresub-e20}
V7=checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-omat-baresub-e20.nqx
CT=checkpoints/$NAME.nqx
TAG=${TAG:-v7_twm1_cotrain}
TW_COMMON="--add-d3 finetuned --baseline-model models/nequix-omat-1.nqx --dft-results ../workflow/FINAL_RESULTS_TWISTED"
declare -A K=([MoS2_twist_m1_near0]=2 [MoS2_WS2_twist_m1_near0]=2 [MoS2_twist_m2_near0]=1 [MoS2_twist_m3_near0]=1 [MoS2_WS2_twist_m2_near0]=1)
CELLS=(MoS2_twist_m1_near0 MoS2_WS2_twist_m1_near0 MoS2_twist_m2_near0 MoS2_twist_m3_near0 MoS2_WS2_twist_m2_near0)

sub() { sbatch --parsable "$@"; }
twisted() { # dep mode(fixed|relaxpos) cell
  local dep=$1 mode=$2 cell=$3 relax src
  if [ "$mode" = fixed ]; then relax="--relax none"; src=../workflow/FINAL_RESULTS_TWISTED/$cell
  else relax="--relax positions --max-follow 0"; src=../workflow/twisted/structures/$cell; fi
  sub --dependency=afterok:$dep --job-name=twisted_${cell}_${mode}_${TAG} \
    --export=ALL,TWISTED_EXTRA_ARGS="$TW_COMMON --supercell-k ${K[$cell]} $relax" \
    $P/eval_twisted_phonons.sbatch "$CT" phonon_comparisons/twisted/$cell/${mode}_${TAG} "$src"
}

T=$(sub --job-name=nequix_pft_${TAG} $P/train_pft.sbatch configs/$NAME.yml)
echo "train $T"
echo "  fixed48 $(sub --dependency=afterok:$T --job-name=${TAG}_fixedgeom_eval $P/eval_healthy2d_finetune.sbatch \
  $CT v7_tmd_lrealf $V7 phonon_comparisons/${TAG}_fixed48_eval none '' both)"
echo "  gamma   $(sub --dependency=afterok:$T --job-name=gamma_${TAG} \
  --export=ALL,GAMMA_EXTRA_ARGS="--add-d3 both --all-bilayers",GAMMA_BASELINE=$V7 \
  $P/eval_gamma_interlayer_modes.sbatch $CT v7_tmd_lrealf phonon_comparisons/${TAG}_gamma_interlayer_d3)"
for c in "${CELLS[@]}"; do for m in fixed relaxpos; do echo "  $c $m $(twisted $T $m $c)"; done; done
