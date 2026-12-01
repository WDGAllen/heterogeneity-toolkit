#!/usr/bin/env bash
#SBATCH --job-name=cryojax_reweight
#SBATCH --partition=gpu
#SBATCH --constraint=CSrefine
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=140G
#SBATCH --output=cryojax_reweight_%j.out
#SBATCH --error=cryojax_reweight_%j.err

set -euo pipefail

# Edit these site- and dataset-specific paths before submission.
STAR_FILE="/path/to/particles.star"
STRUCTURES=(
  "/path/to/model_1.mrc"
  "/path/to/model_2.mrc"
  "/path/to/model_3.mrc"
  "/path/to/model_4.mrc"
)
OUTPUT_DIR="/path/to/cryojax_output"
RELION_PROJECT="/path/to/relion_project"
CRYOJAX_ROOT="/path/to/cryojax_installation"

# Match these options to your data and CryoJAX installation.
DATA_SIGN="dark-on-light"
ATOM_SELECTION="all"
LOADS_B_FACTORS="false"
MAX_VOLUME_REPR_RESOLUTION="5.0"
N_IMAGES_IN_PARALLEL=256
MAX_ITER=500
TOL="1e-4"
ESTIMATES_POSES="false"

SETUP_SCRIPT="${CRYOJAX_ROOT}/setup_cryojax.sh"
CRYOJAX_RUN="${CRYOJAX_ROOT}/cryojax_run"
CONFIG_FILE="${OUTPUT_DIR}/submitted_config.yaml"

if [[ ! -f "${STAR_FILE}" ]]; then
  echo "ERROR: STAR file not found: ${STAR_FILE}" >&2
  exit 1
fi
for structure in "${STRUCTURES[@]}"; do
  if [[ ! -f "${structure}" ]]; then
    echo "ERROR: candidate structure not found: ${structure}" >&2
    exit 1
  fi
done
if [[ ! -f "${SETUP_SCRIPT}" || ! -x "${CRYOJAX_RUN}" ]]; then
  echo "ERROR: check CRYOJAX_ROOT; setup script or cryojax_run is missing" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}" "${RELION_PROJECT}"
source "${SETUP_SCRIPT}"

{
  echo "data_params:"
  echo "  path_to_starfile: ${STAR_FILE}"
  echo "  path_to_relion_project: ${RELION_PROJECT}"
  echo "  data_sign: \"${DATA_SIGN}\""
  echo
  echo "path_to_structural_files:"
  for structure in "${STRUCTURES[@]}"; do
    echo "  - ${structure}"
  done
  echo
  echo "path_to_output_dir: ${OUTPUT_DIR}"
  echo
  echo "atom_selection: \"${ATOM_SELECTION}\""
  echo "loads_b_factors: ${LOADS_B_FACTORS}"
  echo "max_volume_repr_resolution: ${MAX_VOLUME_REPR_RESOLUTION}"
  echo
  echo "n_images_in_parallel: ${N_IMAGES_IN_PARALLEL}"
  echo
  echo "max_iter: ${MAX_ITER}"
  echo "tol: ${TOL}"
  echo
  echo "estimates_poses: ${ESTIMATES_POSES}"
} > "${CONFIG_FILE}"

echo "Running CryoJAX with configuration: ${CONFIG_FILE}"
cat "${CONFIG_FILE}"
nvidia-smi
"${CRYOJAX_RUN}" --config "${CONFIG_FILE}"
echo "CryoJAX reweighting complete. Results: ${OUTPUT_DIR}"
