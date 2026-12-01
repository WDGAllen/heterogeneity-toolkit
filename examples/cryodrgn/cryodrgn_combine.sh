#!/bin/bash
set -e

###############################################################################
# cryodrgn_combine.sh
#
# Combine cryoDRGN particle stacks, pose.pkl files, and ctf.pkl files from
# multiple Particle Sets outputs into one ordered dataset.
#
# Usage (run from the target J####particles_<box-size> directory):
#   ./cryodrgn_combine.sh J5551 J5552 J5553 J5554 J5555 J5556 J5557
#
# The order on the command line is the order used for EVERYTHING:
#   1. Master particle .txt file
#   2. Combined pose.pkl
#   3. Combined ctf.pkl
#   4. Particle index ranges
#
# Output names are inferred from the current directory, e.g.:
#   J5547particles_<box-size>/
#
# produces:
#   J5547particles_<box-size>.txt
#   J5547_pose.pkl
#   J5547_ctf.pkl
#   J5547_particle_index_ranges.txt
#
# The input dataset-specific files are expected to be in the current directory:
#   J####particles_<box-size>.txt
#   J####_pose.pkl
#   J####_ctf.pkl
###############################################################################

if [ "$#" -lt 1 ]; then
    echo "ERROR: No dataset IDs supplied."
    echo
    echo "Usage:"
    echo "  ./cryodrgn_combine.sh J5551 J5552 J5553 J5554 ..."
    exit 1
fi

# -----------------------------------------------------------------------------
# Infer the homogeneous-refinement ID from the current directory name.
# Example: J5547particles_256 -> J5547
# -----------------------------------------------------------------------------
CURRENT_DIR="$(basename "$PWD")"

if [[ "$CURRENT_DIR" =~ ^(J[0-9]+)particles_([0-9]+)$ ]]; then
    MASTER_ID="${BASH_REMATCH[1]}"
    BOX_SIZE="${BASH_REMATCH[2]}"
else
    echo "ERROR: Current directory name does not match J####particles_<box-size>"
    echo "       Current directory: $CURRENT_DIR"
    echo
    echo "Run this script from the target directory, e.g.:"
    echo "  /path/to/J5547particles_<box-size>/"
    exit 1
fi

MASTER_TXT="${MASTER_ID}particles_${BOX_SIZE}.txt"
MASTER_POSE="${MASTER_ID}_pose.pkl"
MASTER_CTF="${MASTER_ID}_ctf.pkl"
MASTER_RANGES="${MASTER_ID}_particle_index_ranges.txt"

PY_SCRIPT="$(mktemp)"
trap 'rm -f "$PY_SCRIPT"' EXIT

cat > "$PY_SCRIPT" <<'PYTHON'
import os
import pickle
import sys
import numpy as np


def fail(message):
    print(f"\nERROR: {message}", file=sys.stderr)
    sys.exit(1)


def load_pickle(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as exc:
        fail(f"Could not load {path}: {exc}")


def pose_count(pose, path):
    # Normal cryoDRGN pose.pkl format:
    #   (rotations, translations)
    # where rotations.shape[0] == translations.shape[0] == N
    if isinstance(pose, tuple) and len(pose) == 2:
        rotations, translations = pose
        try:
            n_rot = len(rotations)
            n_trans = len(translations)
        except TypeError:
            fail(f"Unexpected pose format in {path}")

        if n_rot != n_trans:
            fail(
                f"Pose particle count mismatch inside {path}: "
                f"rotations={n_rot:,}, translations={n_trans:,}"
            )
        return n_rot

    try:
        return len(pose)
    except TypeError:
        fail(f"Unexpected pose format in {path}")


def ctf_count(ctf, path):
    try:
        return len(ctf)
    except TypeError:
        fail(f"Unexpected CTF format in {path}")


args = sys.argv[1:]
master_id = os.environ["MASTER_ID"]
master_txt = os.environ["MASTER_TXT"]
master_pose = os.environ["MASTER_POSE"]
master_ctf = os.environ["MASTER_CTF"]
master_ranges = os.environ["MASTER_RANGES"]

print("=" * 78)
print("CRYODRGN COMBINE")
print("=" * 78)
print(f"Output dataset: {master_id}")
print(f"Input order:    {' '.join(args)}")
print(f"Working dir:    {os.getcwd()}")

# -----------------------------------------------------------------------------
# Refuse to overwrite existing combined outputs.
# -----------------------------------------------------------------------------
outputs = [master_txt, master_pose, master_ctf, master_ranges]
existing = [p for p in outputs if os.path.exists(p)]
if existing:
    fail(
        "Output file(s) already exist. Refusing to overwrite:\n  "
        + "\n  ".join(existing)
        + "\n\nRemove or rename these files before rerunning."
    )

# -----------------------------------------------------------------------------
# Load and validate each dataset.
# -----------------------------------------------------------------------------
pose_list = []
ctf_list = []
counts = []
master_txt_lines = []

for i, ds in enumerate(args, start=1):
    box_size = os.environ["BOX_SIZE"]
    txt_path = f"{ds}particles_{box_size}.txt"
    pose_path = f"{ds}_pose.pkl"
    ctf_path = f"{ds}_ctf.pkl"

    print(f"\n[{i}/{len(args)}] {ds}")
    print(f"  particle list: {txt_path}")
    print(f"  pose file:     {pose_path}")
    print(f"  CTF file:      {ctf_path}")

    for path in (txt_path, pose_path, ctf_path):
        if not os.path.isfile(path):
            fail(f"Required file not found: {path}")

    # Read stack list exactly as supplied by the particle preprocessing job.
    with open(txt_path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    if not lines:
        fail(f"Particle list is empty: {txt_path}")

    # Validate every listed MRC stack exists, while preserving its exact order.
    for line_no, stack in enumerate(lines, start=1):
        stack_path = os.path.join(os.path.dirname(txt_path), stack)
        if not os.path.isfile(stack_path):
            fail(
                f"Stack listed in {txt_path} does not exist:\n"
                f"  line {line_no}: {stack}"
            )
        master_txt_lines.append(stack)

    pose = load_pickle(pose_path)
    ctf = load_pickle(ctf_path)

    n_pose = pose_count(pose, pose_path)
    n_ctf = ctf_count(ctf, ctf_path)

    print(f"  stacks listed: {len(lines):,}")
    print(f"  pose particles: {n_pose:,}")
    print(f"  CTF particles:  {n_ctf:,}")

    if n_pose != n_ctf:
        fail(
            f"Particle count mismatch for {ds}: "
            f"pose={n_pose:,}, CTF={n_ctf:,}"
        )

    pose_list.append(pose)
    ctf_list.append(ctf)
    counts.append(n_pose)

# -----------------------------------------------------------------------------
# Build combined pose.
# -----------------------------------------------------------------------------
print("\n" + "-" * 78)
print("COMBINING POSE")
print("-" * 78)

first_pose = pose_list[0]

if isinstance(first_pose, tuple) and len(first_pose) == 2:
    # All datasets must use the same tuple-style representation.
    if not all(isinstance(p, tuple) and len(p) == 2 for p in pose_list):
        fail("Pose files use inconsistent formats (tuple vs non-tuple).")

    rotations = np.concatenate([p[0] for p in pose_list], axis=0)
    translations = np.concatenate([p[1] for p in pose_list], axis=0)
    combined_pose = (rotations, translations)

    print(f"Combined rotations:    {rotations.shape}")
    print(f"Combined translations: {translations.shape}")
else:
    if any(isinstance(p, tuple) and len(p) == 2 for p in pose_list):
        fail("Pose files use inconsistent formats (tuple vs non-tuple).")

    combined_pose = np.concatenate(pose_list, axis=0)
    print(f"Combined poses: {combined_pose.shape}")

# -----------------------------------------------------------------------------
# Build combined CTF.
# -----------------------------------------------------------------------------
print("\n" + "-" * 78)
print("COMBINING CTF")
print("-" * 78)

combined_ctf = np.concatenate(ctf_list, axis=0)
print(f"Combined CTF shape: {combined_ctf.shape}")

# Final global consistency check.
total_particles = sum(counts)
combined_pose_n = pose_count(combined_pose, "combined pose")
combined_ctf_n = ctf_count(combined_ctf, "combined CTF")

if combined_pose_n != total_particles:
    fail(
        f"Combined pose count mismatch: "
        f"expected {total_particles:,}, got {combined_pose_n:,}"
    )

if combined_ctf_n != total_particles:
    fail(
        f"Combined CTF count mismatch: "
        f"expected {total_particles:,}, got {combined_ctf_n:,}"
    )

# -----------------------------------------------------------------------------
# Calculate global particle index ranges.
# -----------------------------------------------------------------------------
index_ranges = []
cumulative = 0

for ds, count in zip(args, counts):
    start = cumulative
    end = cumulative + count - 1
    index_ranges.append((start, end, ds, count))
    cumulative += count

assert cumulative == total_particles

# -----------------------------------------------------------------------------
# Write the master particle txt file.
# -----------------------------------------------------------------------------
print("\n" + "-" * 78)
print("WRITING MASTER PARTICLE LIST")
print("-" * 78)

with open(master_txt, "w") as f:
    for stack in master_txt_lines:
        f.write(stack + "\n")

print(f"Wrote: {master_txt}")
print(f"Stack files listed: {len(master_txt_lines):,}")

# -----------------------------------------------------------------------------
# Write combined pose/CTF files.
# -----------------------------------------------------------------------------
with open(master_pose, "wb") as f:
    pickle.dump(combined_pose, f)

with open(master_ctf, "wb") as f:
    pickle.dump(combined_ctf, f)

print(f"Wrote: {master_pose}")
print(f"Wrote: {master_ctf}")

# -----------------------------------------------------------------------------
# Write human-readable index ranges.
# -----------------------------------------------------------------------------
with open(master_ranges, "w") as f:
    f.write("=" * 78 + "\n")
    f.write("PARTICLE INDEX RANGES\n")
    f.write("=" * 78 + "\n\n")
    f.write(f"Homogeneous refinement: {master_id}\n")
    f.write(f"Total particles: {total_particles:,}\n")
    f.write(f"Total stacks: {len(master_txt_lines):,}\n\n")

    f.write("DATASET RANGES\n")
    f.write("-" * 78 + "\n")

    for ds, start, end, count in [
        (x[2], x[0], x[1], x[3]) for x in index_ranges
    ]:
        f.write(f"{ds}:\n")
        f.write(f"  Start index: {start:,}\n")
        f.write(f"  End index:   {end:,}\n")
        f.write(f"  Count:       {count:,}\n\n")

    f.write("COPY/PASTE FORMAT\n")
    f.write("=" * 78 + "\n\n")
    f.write("INDEX_RANGES = [\n")
    for start, end, ds, count in index_ranges:
        f.write(f'    ({start}, {end}, "{ds}"),\n')
    f.write("]\n")

print(f"Wrote: {master_ranges}")

# -----------------------------------------------------------------------------
# Final summary.
# -----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("COMPLETE")
print("=" * 78)
print(f"Total particles: {total_particles:,}")
print(f"Total stacks:    {len(master_txt_lines):,}")
print()
print("Dataset index ranges:")
for start, end, ds, count in index_ranges:
    print(f"  {ds}: {start:,} - {end:,}  ({count:,} particles)")
print()
print("Outputs:")
for path in outputs:
    print(f"  {path}")
print("=" * 78)
PYTHON

export MASTER_ID MASTER_TXT MASTER_POSE MASTER_CTF MASTER_RANGES BOX_SIZE
MASTER_ID="$MASTER_ID" MASTER_TXT="$MASTER_TXT" MASTER_POSE="$MASTER_POSE" MASTER_CTF="$MASTER_CTF" MASTER_RANGES="$MASTER_RANGES" BOX_SIZE="$BOX_SIZE" python3 "$PY_SCRIPT" "$@"
