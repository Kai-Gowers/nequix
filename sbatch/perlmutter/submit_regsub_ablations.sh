#!/bin/bash
# 2026-12-06: "minimum scan dataset" ablations of the production model v7_cotrain_regonly_mae (user request).
# Each variant = regonly config with ONLY extra_train_path changed to a subset of the registry x gap scan
# (built by explicit_dispersion/build_slide_registry_cotrain_dataset.py --registries/--dz/--bilayer-stride; val = all 801 rows),
# plus rep1 = the full scan again with shuffle_seed 1 (run-to-run noise floor). Same evals as regonly:
#   fixed-48 vs v7 (regression guard), Γ interlayer modes (all bilayers), 5 twisted DFT refs relaxed + mode-following
#   (--max-follow 3, same args as submit_twisted_slide_relax.sh), then invariance projection at fixed + relaxfollow geometries.
# Run from nequix/:  bash sbatch/perlmutter/submit_regsub_ablations.sh [variant ...]   (default: all 7)
set -euo pipefail
cd "$(dirname "$0")/../.."   # nequix/
P=sbatch/perlmutter
V7=checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-omat-baresub-e20.nqx
TW_COMMON="--add-d3 finetuned --dft-results ../workflow/FINAL_RESULTS_TWISTED --relax positions --max-follow 3"
declare -A K=([MoS2_twist_m1_near0]=2 [MoS2_WS2_twist_m1_near0]=2 [MoS2_twist_m2_near0]=1
              [MoS2_WS2_twist_m2_near0]=1 [MoS2_twist_m3_near0]=1)
CELLS=(MoS2_twist_m1_near0 MoS2_WS2_twist_m1_near0 MoS2_twist_m2_near0 MoS2_WS2_twist_m2_near0 MoS2_twist_m3_near0)
if [ $# -gt 0 ]; then VARIANTS=("$@"); else VARIANTS=(highsym grid3 dz0 dz3 stride3 minimal rep1); fi
sub() { sbatch --parsable "$@"; }
for v in "${VARIANTS[@]}"; do
  NAME=nequix-healthy-2d-pft-v7-tmd-lrealf-cotrain-regsub-$v-maeextra-omat-baresub-e20
  CT=checkpoints/$NAME.nqx; TAG=v7_regsub_${v}_mae
  [ -f configs/$NAME.yml ] || { echo "missing configs/$NAME.yml"; exit 1; }
  T=$(sub --job-name=nequix_pft_${TAG} $P/train_pft.sbatch configs/$NAME.yml)
  echo "$v train $T"
  echo "  fixed48 $(sub --dependency=afterok:$T --job-name=${TAG}_fixedgeom_eval $P/eval_healthy2d_finetune.sbatch \
    $CT v7_tmd_lrealf $V7 phonon_comparisons/${TAG}_fixed48_eval none '' both)"
  echo "  gamma   $(sub --dependency=afterok:$T --job-name=gamma_${TAG} \
    --export=ALL,GAMMA_EXTRA_ARGS="--add-d3 both --all-bilayers",GAMMA_BASELINE=$V7 \
    $P/eval_gamma_interlayer_modes.sbatch $CT v7_tmd_lrealf phonon_comparisons/${TAG}_gamma_interlayer_d3)"
  ids=()
  for c in "${CELLS[@]}"; do
    id=$(sub --dependency=afterok:$T --job-name=twisted_${c}_relaxfollow_${TAG} \
      --export=ALL,TWISTED_EXTRA_ARGS="$TW_COMMON --supercell-k ${K[$c]}" \
      $P/eval_twisted_phonons.sbatch "$CT" phonon_comparisons/twisted/$c/relaxfollow_${TAG} ../workflow/twisted/structures/$c)
    ids+=($id); echo "  $c relaxfollow $id"
  done
  echo "  projection $(sub --dependency=afterok:$(IFS=:; echo "${ids[*]}") --time=01:30:00 \
    $P/project_model_twisted_fcs.sbatch --models $TAG --geoms fixed relaxfollow \
    --out phonon_comparisons/twisted_fc_projection_2026-12-06_regsub/$v)"
done
