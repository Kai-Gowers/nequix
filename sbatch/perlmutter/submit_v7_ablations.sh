#!/bin/bash
# Perlmutter resubmission (2026-11-30) of the two v7 ablations cancelled on Andromeda
# (EXPERIMENTS.md rows "v7 relative-Hessian ablation" and "v7 + one twisted cell ablation").
# Each ablation = v7 split recipe with exactly one change. Run from nequix/:  bash sbatch/perlmutter/submit_v7_ablations.sh
# Same eval args as the v7 runs (logs 3579702/3579705/3579790-97): fixed-48 vs the v7 split model with --add-d3 both;
# twisted evals vs omat-1 with --add-d3 finetuned, k=2 for m1 cells, 1 for m2/m3, relaxpos --max-follow 0.
set -euo pipefail
cd "$(dirname "$0")/../.."   # nequix/

P=sbatch/perlmutter
V7=checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-omat-baresub-e20.nqx
RELHESS=checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-relhess-omat-baresub-e20.nqx
TWM1=checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-omat-baresub-e20.nqx
TW_COMMON="--add-d3 finetuned --baseline-model models/nequix-omat-1.nqx --dft-results ../workflow/FINAL_RESULTS_TWISTED"
declare -A K=([MoS2_twist_m1_near0]=2 [MoS2_WS2_twist_m1_near0]=2 [MoS2_twist_m2_near0]=1 [MoS2_twist_m3_near0]=1)
CELLS=(MoS2_twist_m1_near0 MoS2_WS2_twist_m1_near0 MoS2_twist_m2_near0 MoS2_twist_m3_near0)

sub() { sbatch --parsable "$@"; }
# EVALS_ONLY=1: skip both trainings (checkpoints already exist) and submit evals with no dependency.
# Used 2026-11-30 after evals 62326126-47 failed: Perlmutter .venv lacked the pft/dispersion extras (phonopy, dftd3).
dep() { [ "${EVALS_ONLY:-0}" = 1 ] && echo "--dependency=singleton" || echo "--dependency=afterok:$1"; }
twisted() { # dep tag mode(fixed|relaxpos) model cell
  local dep=$1 tag=$2 mode=$3 model=$4 cell=$5 relax src
  if [ "$mode" = fixed ]; then relax="--relax none"; src=../workflow/FINAL_RESULTS_TWISTED/$cell
  else relax="--relax positions --max-follow 0"; src=../workflow/twisted/structures/$cell; fi
  sub $(dep $dep) --job-name=twisted_${cell}_${mode}_${tag} \
    --export=ALL,TWISTED_EXTRA_ARGS="$TW_COMMON --supercell-k ${K[$cell]} $relax" \
    $P/eval_twisted_phonons.sbatch "$model" phonon_comparisons/twisted/$cell/${mode}_${tag} "$src"
}

# ---- 1. relative-Hessian ablation
if [ "${EVALS_ONLY:-0}" = 1 ]; then T1=skipped; else T1=$(sub --job-name=nequix_pft_v7_tmd_lrealf_relhess_omat_baresub_e20 $P/train_pft.sbatch \
  configs/nequix-healthy-2d-pft-v7-tmd-lrealf-relhess-omat-baresub-e20.yml); fi
echo "relhess train $T1"
echo "  fixed48 $(sub $(dep $T1) --job-name=v7_relhess_fixedgeom_eval $P/eval_healthy2d_finetune.sbatch \
  $RELHESS v7_tmd_lrealf $V7 phonon_comparisons/v7_tmd_lrealf_relhess_omat_baresub_e20_eval none '' both)"
echo "  gamma   $(sub $(dep $T1) --job-name=gamma_v7_relhess \
  --export=ALL,GAMMA_EXTRA_ARGS="--add-d3 both --all-bilayers",GAMMA_BASELINE=$V7 \
  $P/eval_gamma_interlayer_modes.sbatch $RELHESS v7_tmd_lrealf phonon_comparisons/v7_tmd_lrealf_relhess_gamma_interlayer_d3)"
for c in "${CELLS[@]}"; do echo "  $c relaxpos $(twisted $T1 v7_relhess relaxpos $RELHESS $c)"; done

# ---- 2. one twisted cell (MoS2 m1) in training
if [ "${EVALS_ONLY:-0}" = 1 ]; then T2=skipped; else T2=$(sub --job-name=nequix_pft_v7_tmd_lrealf_plus_twm1_omat_baresub_e20 $P/train_pft.sbatch \
  configs/nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-omat-baresub-e20.yml); fi
echo "twm1 train $T2"
echo "  fixed48 $(sub $(dep $T2) --job-name=v7_twm1_fixedgeom_eval $P/eval_healthy2d_finetune.sbatch \
  $TWM1 v7_tmd_lrealf $V7 phonon_comparisons/v7_tmd_lrealf_plus_twm1_omat_baresub_e20_eval none '' both)"
for c in "${CELLS[@]}"; do for m in fixed relaxpos; do
  echo "  $c $m $(twisted $T2 v7_twm1 $m $TWM1 $c)"; done; done
