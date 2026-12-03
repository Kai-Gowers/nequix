#!/bin/bash
# 2026-12-01: MoS2_WS2_twist_m2_near0 (promoted to FINAL_RESULTS_TWISTED 2026-10-29, c3253af) was never in the twisted eval
# list. Same args as submit_v7_ablations.sh twisted(): vs omat-1, --add-d3 finetuned, k=1, relaxpos --max-follow 0.
# Models: v7 split, v7 all-48 (default), twm1. Then the model-FC invariance projection check on it (afterok).
set -euo pipefail
cd "$(dirname "$0")/../.."   # nequix/
P=sbatch/perlmutter
CELL=MoS2_WS2_twist_m2_near0
TW_COMMON="--add-d3 finetuned --baseline-model models/nequix-omat-1.nqx --dft-results ../workflow/FINAL_RESULTS_TWISTED --supercell-k 1"
declare -A M=([v7_lrealf]=checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-omat-baresub-e20.nqx
              [v7_lrealf_all48]=checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-all48-omat-baresub-e20.nqx
              [v7_twm1]=checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-omat-baresub-e20.nqx)
ids=()
for tag in v7_lrealf v7_lrealf_all48 v7_twm1; do
  for mode in fixed relaxpos; do
    if [ $mode = fixed ]; then relax="--relax none"; src=../workflow/FINAL_RESULTS_TWISTED/$CELL
    else relax="--relax positions --max-follow 0"; src=../workflow/twisted/structures/$CELL; fi
    id=$(sbatch --parsable --job-name=twisted_${CELL}_${mode}_${tag} \
      --export=ALL,TWISTED_EXTRA_ARGS="$TW_COMMON $relax" \
      $P/eval_twisted_phonons.sbatch "${M[$tag]}" phonon_comparisons/twisted/$CELL/${mode}_${tag} "$src")
    echo "$tag $mode $id"; ids+=($id)
  done
done
dep=$(IFS=:; echo "${ids[*]}")
echo "projection $(sbatch --parsable --dependency=afterok:$dep $P/project_model_twisted_fcs.sbatch \
  --cells $CELL --out phonon_comparisons/twisted_fc_projection_2026-12-01/$CELL)"
