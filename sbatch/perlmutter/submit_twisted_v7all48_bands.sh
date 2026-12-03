#!/bin/bash
# 2026-12-01: re-run the v7 all-48 twisted evals of the 4 Andromeda-era cells on Perlmutter, where eval_twisted_phonons.py
# also saves bands/<cell>_vs_dft.npz (needed for the Γ-zoom plot). Same args as the originals (submit_v7_ablations.sh twisted()).
# Output goes to <mode>_v7_lrealf_all48_pm/ so the original Andromeda results stay untouched.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=sbatch/perlmutter
MODEL=checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-all48-omat-baresub-e20.nqx
TW_COMMON="--add-d3 finetuned --baseline-model models/nequix-omat-1.nqx --dft-results ../workflow/FINAL_RESULTS_TWISTED"
declare -A K=([MoS2_twist_m1_near0]=2 [MoS2_WS2_twist_m1_near0]=2 [MoS2_twist_m2_near0]=1 [MoS2_twist_m3_near0]=1)
for cell in MoS2_twist_m1_near0 MoS2_WS2_twist_m1_near0 MoS2_twist_m2_near0 MoS2_twist_m3_near0; do
  for mode in fixed relaxpos; do
    if [ $mode = fixed ]; then relax="--relax none"; src=../workflow/FINAL_RESULTS_TWISTED/$cell
    else relax="--relax positions --max-follow 0"; src=../workflow/twisted/structures/$cell; fi
    echo "$cell $mode $(sbatch --parsable --job-name=twisted_${cell}_${mode}_v7all48pm \
      --export=ALL,TWISTED_EXTRA_ARGS="$TW_COMMON --supercell-k ${K[$cell]} $relax" \
      $P/eval_twisted_phonons.sbatch $MODEL phonon_comparisons/twisted/$cell/${mode}_v7_lrealf_all48_pm "$src")"
  done
done
