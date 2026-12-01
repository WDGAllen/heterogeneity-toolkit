#!/usr/bin/env bash
#SBATCH --job-name=cryodrgn_prep
#SBATCH --output=cryodrgn_prep_%A_%a.log
#SBATCH --error=cryodrgn_prep_%A_%a.err
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --array=0-0

# Cluster template: update the Slurm array range to match FILES below.
# For one dataset use --array=0; for four datasets use --array=0-3.
set -euo pipefail

# --- Edit paths and values for your cluster/project ---
PROJECT_DIR="/path/to/cryosparc_project"
CONDA_PROFILE="/path/to/miniconda/etc/profile.d/conda.sh"
PARSE_ENV="/path/to/cryodrgn_parse_environment"
DOWNSAMPLE_ENV="/path/to/cryodrgn_downsample_environment"
FILES=("J6856")
CONSENSUS_BOX_SIZE=360
CONSENSUS_APIX=0.85
DOWNSAMPLED_BOX_SIZE=256
MAX_THREADS=16
CHUNK_SIZE=50000

if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= ${#FILES[@]} )); then
  echo "ERROR: array task ${SLURM_ARRAY_TASK_ID} has no matching entry in FILES" >&2
  exit 1
fi

cd "${PROJECT_DIR}"
source "${CONDA_PROFILE}"
export PYTHONUNBUFFERED=1
ID="${FILES[SLURM_ARRAY_TASK_ID]}"

printf '%s\n' '----------------------------------------------------' \
  "DATE: $(date)" \
  "ARRAY INDEX: ${SLURM_ARRAY_TASK_ID}" \
  "PROCESSING FILE: ${ID}" \
  '----------------------------------------------------'

# Convert the consensus-refinement STAR metadata to cryoDRGN pose and CTF files.
conda activate "${PARSE_ENV}"
cryodrgn parse_star "${ID}_particles.star" \
  -D "${CONSENSUS_BOX_SIZE}" \
  --Apix "${CONSENSUS_APIX}" \
  --ctf "${ID}_ctf.pkl" \
  --poses "${ID}_pose.pkl"

# Downsample particle images for the planned cryoDRGN training run.
conda activate "${DOWNSAMPLE_ENV}"
cryodrgn downsample "${ID}_particles.star" \
  -D "${DOWNSAMPLED_BOX_SIZE}" \
  -o "${ID}particles_${DOWNSAMPLED_BOX_SIZE}.mrcs" \
  --chunk "${CHUNK_SIZE}" \
  --max-threads "${MAX_THREADS}"

printf '%s\n' '----------------------------------------------------' \
  "COMPLETED ALL STEPS FOR: ${ID} at $(date)" \
  '----------------------------------------------------'
