#!/bin/bash
#SBATCH --error=cryodrgn_master_%j.err
#SBATCH --output=cryodrgn_master_%j.log
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -J cryodrgn
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --constraint=CSrefine
#SBATCH --mem=64GB

################################################################################
# PART 0: USER CONFIGURATION
################################################################################

PROJECT_DIR="/path/to/cryodrgn_project"
CONDA_PROFILE="/path/to/miniconda/etc/profile.d/conda.sh"
CRYODRGN_ENV="/path/to/cryodrgn_environment"
CACHE_ROOT="/scratch"

JOB_ID="J6793"
RUN_NUM="1"
DATA_DESCRIPTION="J6793"
BOX_SIZE="160"

DOWNSAMPLED_APIX="1.9125"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLOT_SCRIPT="${SCRIPT_DIR}/cryodrgn_custom_plots.py"

# --- Training & Analysis Schedule ---
NUM_EPOCHS="14"

EPOCHS_TO_ANALYZE=(0 6 7 8 9 10 11 12)

# --- Local SSD copy settings ---
# Particle stacks are <=50,000 particles each.
# 12 concurrent copies is a sensible starting point for the local SSD.
SSD_COPY_WORKERS="12"

################################################################################
# PART 0.1: AUTO-DERIVED PATHS
################################################################################

# CryoDRGN is zero-indexed:
# 50 epochs -> final epoch index 49
FINAL_EPOCH=$((NUM_EPOCHS - 1))

# Permanent particle data on BeeGFS
SOURCE_DIR="${PROJECT_DIR}/${JOB_ID}particles_${BOX_SIZE}"

ORIGINAL_PARTICLE_PATH="${SOURCE_DIR}/${JOB_ID}particles_${BOX_SIZE}.txt"

# CryoDRGN output directory
OUTPUT_DIR="${PROJECT_DIR}/${RUN_NUM}_${JOB_ID}_${DATA_DESCRIPTION}"

# Pose and CTF files
POSE_FILE="${PROJECT_DIR}/${JOB_ID}_pose.pkl"
CTF_FILE="${PROJECT_DIR}/${JOB_ID}_ctf.pkl"

################################################################################
# PART 1: BASIC VALIDATION
################################################################################

cd "$SLURM_SUBMIT_DIR" || exit 1

echo "============================================================"
echo "CryoDRGN production training"
echo "============================================================"
echo "SLURM job ID:       $SLURM_JOB_ID"
echo "Host:               $(hostname)"
echo "Project directory: $PROJECT_DIR"
echo "Particle source:    $ORIGINAL_PARTICLE_PATH"
echo "Output directory:   $OUTPUT_DIR"
echo "Pose file:          $POSE_FILE"
echo "CTF file:           $CTF_FILE"
echo "Box size:           $BOX_SIZE"
echo "Epochs:             $NUM_EPOCHS"
echo "Final epoch:        $FINAL_EPOCH"
echo "Batch size:         8"
echo "Latent dimensions:  8"
echo "Lazy loading:       YES"
echo "SSD copy workers:   $SSD_COPY_WORKERS"
echo "============================================================"
echo

if [ ! -f "$ORIGINAL_PARTICLE_PATH" ]; then
    echo "ERROR: Particle list does not exist:"
    echo "  $ORIGINAL_PARTICLE_PATH"
    exit 1
fi

if [ ! -f "$POSE_FILE" ]; then
    echo "ERROR: Pose file does not exist:"
    echo "  $POSE_FILE"
    exit 1
fi

if [ ! -f "$CTF_FILE" ]; then
    echo "ERROR: CTF file does not exist:"
    echo "  $CTF_FILE"
    exit 1
fi

# Create output directory before starting CryoDRGN.
mkdir -p "$OUTPUT_DIR" || {
    echo "ERROR: Could not create output directory:"
    echo "  $OUTPUT_DIR"
    exit 1
}

################################################################################
# PART 2: ENVIRONMENT
################################################################################

source "${CONDA_PROFILE}"

conda activate "${CRYODRGN_ENV}" || {
    echo "ERROR: Failed to activate CryoDRGN environment."
    exit 1
}

export CONDA_PKGS_DIRS="$SLURM_SUBMIT_DIR/conda_cache"
mkdir -p "$CONDA_PKGS_DIRS"

echo
echo "CryoDRGN executable:"
which cryodrgn

echo
echo "CryoDRGN version:"
cryodrgn --version 2>/dev/null || true

echo
echo "GPU:"
nvidia-smi --query-gpu=index,name,memory.total,driver_version \
    --format=csv

echo
echo "System memory:"
free -h

echo
echo "SLURM allocation:"
echo "  SLURM_JOB_ID=$SLURM_JOB_ID"
echo "  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST"
echo "  SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not_set}"

################################################################################
# PART 3: LOCAL SSD CACHE
################################################################################

# Each job gets a unique cache directory on the node-local SSD.
CACHE_DIR="${CACHE_ROOT}/cryodrgn_${SLURM_JOB_ID}_particles"

echo
echo "============================================================"
echo "Creating local SSD particle cache"
echo "============================================================"
echo "Cache directory:"
echo "  $CACHE_DIR"

mkdir -p "$CACHE_DIR" || {
    echo "ERROR: Could not create local SSD cache:"
    echo "  $CACHE_DIR"
    exit 1
}

# --------------------------------------------------------------------------
# Cleanup
#
# The cache is deleted automatically when this master script exits normally,
# after CryoDRGN failure, or after a normal SLURM termination/cancellation
# that allows the shell to execute its EXIT trap.
#
# A hard node failure/power loss can leave an abandoned directory because
# the shell itself cannot run its EXIT trap in that situation.
# --------------------------------------------------------------------------

cleanup() {
    EXIT_STATUS=$?

    echo
    echo "============================================================"
    echo "Cleaning up local SSD cache"
    echo "============================================================"
    echo "Cache: $CACHE_DIR"

    if [ -d "$CACHE_DIR" ]; then
        rm -rf "$CACHE_DIR"

        if [ -d "$CACHE_DIR" ]; then
            echo "WARNING: Cache directory could not be fully removed."
        else
            echo "Local SSD cache removed successfully."
        fi
    else
        echo "Cache directory already absent."
    fi

    exit "$EXIT_STATUS"
}

trap cleanup EXIT

echo
echo "Local SSD filesystem:"
df -h "$CACHE_DIR"

echo
echo "Local SSD filesystem type:"
df -T "$CACHE_DIR"

################################################################################
# PART 4: COPY PARTICLE DATA TO LOCAL SSD
################################################################################

echo
echo "============================================================"
echo "Copying particle data to local SSD"
echo "============================================================"

CACHE_START=$(date +%s)

# --------------------------------------------------------------------------
# Copy the CryoDRGN particle list.
# --------------------------------------------------------------------------

cp "$ORIGINAL_PARTICLE_PATH" "$CACHE_DIR/" || {
    echo "ERROR: Failed to copy particle list."
    exit 1
}

# --------------------------------------------------------------------------
# Build an authoritative list of particle stacks from the .txt file.
#
# The supplied particle .txt contains filenames such as:
#   J5458particles_128.0.mrcs
#   J5459particles_128.0.mrcs
#
# These are interpreted relative to SOURCE_DIR.
# --------------------------------------------------------------------------

STACK_LIST="$CACHE_DIR/.stack_paths.txt"

while IFS= read -r stack; do

    # Ignore empty lines
    [ -z "$stack" ] && continue

    # Ignore comment lines
    case "$stack" in
        \#*) continue ;;
    esac

    SOURCE_STACK="$SOURCE_DIR/$stack"

    if [ ! -f "$SOURCE_STACK" ]; then
        echo "ERROR: Particle stack referenced by .txt does not exist:"
        echo "  $SOURCE_STACK"
        exit 1
    fi

    printf '%s\n' "$SOURCE_STACK"

done < "$ORIGINAL_PARTICLE_PATH" > "$STACK_LIST"

N_STACKS=$(wc -l < "$STACK_LIST")

echo
echo "Particle stacks to copy: $N_STACKS"
echo "Parallel copy workers:   $SSD_COPY_WORKERS"

# --------------------------------------------------------------------------
# Parallel copy.
#
# The particle stacks are relatively large (up to 50,000 particles each),
# so 12 concurrent cp processes should provide useful parallelism without
# spawning an excessive number of filesystem operations.
# --------------------------------------------------------------------------

echo
echo "Starting parallel stack copy..."

xargs -P "$SSD_COPY_WORKERS" -I {} cp "{}" "$CACHE_DIR/" < "$STACK_LIST"

COPY_STATUS=$?

rm -f "$STACK_LIST"

if [ "$COPY_STATUS" -ne 0 ]; then
    echo "ERROR: One or more particle stack copies failed."
    exit "$COPY_STATUS"
fi

CACHE_END=$(date +%s)
CACHE_SECONDS=$((CACHE_END - CACHE_START))

echo
echo "============================================================"
echo "Particle caching complete"
echo "============================================================"
echo "Caching time: ${CACHE_SECONDS} seconds"

echo
echo "Cached data:"
du -sh "$CACHE_DIR"

echo
echo "Number of cached files:"
find "$CACHE_DIR" -maxdepth 1 -type f | wc -l

################################################################################
# PART 5: LOCAL PARTICLE PATH
################################################################################

LOCAL_PARTICLE_TXT="$CACHE_DIR/${JOB_ID}particles_${BOX_SIZE}.txt"

if [ ! -f "$LOCAL_PARTICLE_TXT" ]; then
    echo "ERROR: Cached particle list was not found:"
    echo "  $LOCAL_PARTICLE_TXT"
    exit 1
fi

################################################################################
# PART 6: START CRYODRGN TRAINING
################################################################################

echo
echo "============================================================"
echo "Starting CryoDRGN training"
echo "============================================================"
echo "Particle list: $LOCAL_PARTICLE_TXT"
echo "Pose file:     $POSE_FILE"
echo "CTF file:      $CTF_FILE"
echo "Latent dim:    8"
echo "Epochs:        $NUM_EPOCHS"
echo "Batch size:    8"
echo "Lazy loading:  YES"
echo

TRAIN_START=$(date +%s)

cryodrgn train_vae "$LOCAL_PARTICLE_TXT" \
    --poses "$POSE_FILE" \
    --ctf "$CTF_FILE" \
    --zdim 8 \
    -n "$NUM_EPOCHS" \
    -b 8 \
    --lazy \
    --seed 42 \
    --shuffle-seed 42 \
    -o "$OUTPUT_DIR/" >&1 &

TRAIN_PID=$!

################################################################################
# PART 7: WATCHER LOOP
################################################################################

echo
echo "Watcher active."
echo "Monitoring epochs: ${EPOCHS_TO_ANALYZE[*]}"
echo

while kill -0 "$TRAIN_PID" 2>/dev/null; do

    for i in "${!EPOCHS_TO_ANALYZE[@]}"; do

        EPOCH=${EPOCHS_TO_ANALYZE[$i]}

        if [ -f "$OUTPUT_DIR/weights.$EPOCH.pkl" ]; then

            echo
            echo "============================================================"
            echo "Epoch $EPOCH weights found"
            echo "Submitting intermediate analysis job"
            echo "============================================================"

            sbatch <<EOT
#!/bin/bash
#SBATCH --job-name=anlyz_${JOB_ID}_$EPOCH
#SBATCH --output=$OUTPUT_DIR/analyze_epoch_$EPOCH.log
#SBATCH --error=$OUTPUT_DIR/analyze_epoch_$EPOCH.err
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --mem=64GB
#SBATCH --cpus-per-task=8

source "${CONDA_PROFILE}"
conda activate "${CRYODRGN_ENV}"

cd "$OUTPUT_DIR"

cryodrgn analyze . "$EPOCH" \
    --Apix "$DOWNSAMPLED_APIX"

python "$PLOT_SCRIPT" \
    --workdir . \
    --epoch $EPOCH \
    --apix $DOWNSAMPLED_APIX || true
EOT

            unset 'EPOCHS_TO_ANALYZE[$i]'

        fi

    done

    sleep 300
done

################################################################################
# PART 8: CHECK TRAINING EXIT STATUS
################################################################################

wait "$TRAIN_PID"
TRAIN_STATUS=$?

TRAIN_END=$(date +%s)
TRAIN_SECONDS=$((TRAIN_END - TRAIN_START))

echo
echo "============================================================"
echo "CryoDRGN training process finished"
echo "============================================================"
echo "Exit status:   $TRAIN_STATUS"
echo "Training time: $TRAIN_SECONDS seconds"
echo

if [ "$TRAIN_STATUS" -ne 0 ]; then
    echo "ERROR: CryoDRGN training failed."
    exit "$TRAIN_STATUS"
fi

################################################################################
# PART 9: FINAL CONFIG EDIT
################################################################################

echo "Training completed successfully."
echo
echo "Re-linking temporary SSD particle path in config.yaml..."

CONFIG_FILE="$OUTPUT_DIR/config.yaml"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: config.yaml not found:"
    echo "  $CONFIG_FILE"
    exit 1
fi

# Preserve the first successful configuration as a backup.
if [ ! -f "$CONFIG_FILE.backup" ]; then
    cp "$CONFIG_FILE" "$CONFIG_FILE.backup"
fi

# Replace the temporary SSD particle-list path with the permanent BeeGFS
# particle-list path. This leaves the saved CryoDRGN run portable after the
# temporary SSD cache is deleted.
sed -i \
    "s|$LOCAL_PARTICLE_TXT|${ORIGINAL_PARTICLE_PATH}|g" \
    "$CONFIG_FILE"

echo
echo "Particle path in final config:"
grep -n "particles" "$CONFIG_FILE" || true

################################################################################
# PART 10: FINAL ANALYSIS
################################################################################

cd "$OUTPUT_DIR" || exit 1

echo
echo "============================================================"
echo "Running final CryoDRGN analysis"
echo "Epoch: $FINAL_EPOCH"
echo "============================================================"

cryodrgn analyze . "$FINAL_EPOCH" \
    --Apix "$DOWNSAMPLED_APIX"

python "$PLOT_SCRIPT" \
    --workdir . \
    --epoch "$FINAL_EPOCH" \
    --apix "$DOWNSAMPLED_APIX" || true

echo
echo "============================================================"
echo "Master job finished successfully"
echo "============================================================"