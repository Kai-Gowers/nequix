#!/bin/bash
#SBATCH --job-name=dft_twisted_gamma_precision
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=m5370
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --cpus-per-task=64
#SBATCH --time=10:00:00
# 2026-12-04: precision of the DFT twisted Γ shear pair (FC-construction method, force noise, INCAR settings).
# Read-only on workflow/FINAL_RESULTS_TWISTED*. Needs phonopy>=4 (conda phonon-env). Submit from nequix/.
cd "$SLURM_SUBMIT_DIR"
source /global/common/software/nersc/pe/conda/26.1.0/Miniforge3-25.11.0-1/etc/profile.d/conda.sh
conda activate phonon-env
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u scripts/dft_twisted_gamma_precision.py "$@"
