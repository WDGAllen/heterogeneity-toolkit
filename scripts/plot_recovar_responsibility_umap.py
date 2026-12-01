#!/usr/bin/env python3
"""Plot median maximum CryoJAX responsibility on RECOVAR UMAP coordinates.

For every manifest row, this writes one PNG containing UMAP hexbins for:
  1. all particles in that subset, colored by the median per-particle maximum
     responsibility in each bin, regardless of which structure won; and
  2. one panel per structure, using only particles whose highest responsibility
     belongs to that structure, colored by the same per-particle maximum value.

The RECOVAR UMAP pickle must contain one 2D coordinate per row of the
particle-dataset identity TSV. The TSV is checked for consecutive particle
indices and for manifest ranges that align with complete dataset blocks.
Manifest ranges may overlap. This is intentional for aggregate sets such as a
full concatenation and a concatenated subset: each row is plotted
independently using its particle_index array to select UMAP coordinates.

Example:
  python plot_recovar_responsibility_umap.py \\
    --umap recovar/2_261019_J6845/umap_embedding.pkl \\
    --identity-tsv recovar/2_261019_J6845/custom_dataset_plots/particle_dataset_identity.tsv \\
    --manifest cryojax_likelihoods/6_5mrc/cryojax_likelihood_manifest.csv \\
    --responsibility-dir cryojax_particle_responsibilities/6_39_3_a9_5mrc \\
    --outdir recovar/2_261019_J6845/responsibility_plots/6_5mrc_median
"""

import argparse
import csv
import os
import pickle
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_BINS = 100
COLORBAR_LEFT_SHIFT_PX = 128
OUTPUT_DPI = 220


def hexbin_grid_for_bins(requested_bins):
    """Return a snapped (nx, ny) grid that preserves near-square map panels."""
    nx = requested_bins
    ny = max(1, int(round(nx / np.sqrt(3.0))))
    return nx, ny


def load_array(path):
    if path.lower().endswith(".npy"):
        return np.load(path, allow_pickle=False)
    with open(path, "rb") as f:
        return pickle.load(f)


def read_manifest(path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"dataset", "start", "end"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Manifest must contain dataset,start,end columns")
        for row in reader:
            if not row or not row["dataset"].strip():
                continue
            item = {"dataset": row["dataset"].strip(),
                    "start": int(row["start"]), "end": int(row["end"])}
            if item["start"] < 0 or item["end"] < item["start"]:
                raise ValueError(f"Invalid inclusive range for {item['dataset']}: {item}")
            rows.append(item)
    if not rows:
        raise ValueError("Manifest contains no dataset rows")
    ids = [row["dataset"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Manifest contains duplicate dataset IDs; output PNG names would collide")
    return rows


def read_particle_identity(path, expected_count):
    """Read and validate RECOVAR's row-to-dataset index table."""
    datasets = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"particle_index", "dataset"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Identity TSV must contain particle_index and dataset columns")
        for expected_index, row in enumerate(reader):
            try:
                index = int(row["particle_index"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid particle_index at identity row {expected_index + 2}") from exc
            dataset = (row["dataset"] or "").strip()
            if index != expected_index:
                raise ValueError(
                    f"Identity TSV particle_index must be consecutive from 0; "
                    f"row {expected_index + 2} contains {index}")
            if not dataset:
                raise ValueError(f"Missing dataset at identity row {expected_index + 2}")
            datasets.append(dataset)
    if len(datasets) != expected_count:
        raise ValueError(
            f"Identity TSV has {len(datasets):,} particles, but RECOVAR UMAP has "
            f"{expected_count:,} coordinates")
    return datasets


def validate_manifest_against_identity(manifest, datasets):
    """Ensure each manifest range covers complete RECOVAR dataset blocks."""
    blocks = []
    for index, dataset in enumerate(datasets):
        if index == 0 or datasets[index - 1] != dataset:
            blocks.append({"dataset": dataset, "start": index, "end": index})
        else:
            blocks[-1]["end"] = index
    for row in manifest:
        span = (row["start"], row["end"])
        if row["start"] < 0 or row["end"] >= len(datasets):
            raise ValueError(
                f"{row['dataset']} manifest range {span} exceeds identity TSV length "
                f"{len(datasets):,}")
        included = [block for block in blocks
                    if block["start"] >= row["start"] and block["end"] <= row["end"]]
        if not included or included[0]["start"] != row["start"] or included[-1]["end"] != row["end"]:
            raise ValueError(
                f"{row['dataset']} manifest range {span} cuts through a RECOVAR "
                "dataset block; check the manifest/particle ordering")
        if len(included) == 1 and included[0]["dataset"] != row["dataset"]:
            raise ValueError(
                f"{row['dataset']} manifest range {span} maps to identity dataset "
                f"{included[0]['dataset']}")


def load_subset_responsibilities(row, responsibility_dir, expected_names=None):
    path = os.path.join(responsibility_dir,
                        f"{row['dataset']}_particle_responsibilities.npz")
    with np.load(path, allow_pickle=False) as data:
        if "particle_index" not in data.files:
            raise ValueError(f"Missing particle_index in {path}")
        names = [key[len("responsibility_"):] for key in data.files
                 if key.startswith("responsibility_")]
        if not names:
            raise ValueError(f"No responsibility arrays in {path}")
        if expected_names is not None and names != expected_names:
            raise ValueError(f"Structure names/order mismatch in {path}: {names}; expected {expected_names}")
        indices = np.asarray(data["particle_index"], dtype=np.int64)
        expected_indices = np.arange(row["start"], row["end"] + 1, dtype=np.int64)
        if not np.array_equal(indices, expected_indices):
            raise ValueError(
                f"{path} particle_index does not match manifest range "
                f"{row['start']}–{row['end']}; confirm that the manifest matches this run")
        responsibilities = np.column_stack([
            np.asarray(data[f"responsibility_{name}"], dtype=np.float64)
            for name in names
        ])
    if responsibilities.shape != (len(indices), len(names)):
        raise ValueError(f"Responsibility array dimensions are inconsistent in {path}")
    if not np.isfinite(responsibilities).all():
        raise ValueError(f"Non-finite responsibilities in {path}")
    if np.any(responsibilities < -1e-6) or np.any(responsibilities > 1 + 1e-6):
        raise ValueError(f"Responsibilities outside [0,1] in {path}")
    if not np.allclose(responsibilities.sum(axis=1), 1.0, atol=2e-5):
        raise ValueError(f"Per-particle responsibilities do not sum to 1 in {path}")
    return names, indices, responsibilities


def umap_extent(coords):
    xr = np.ptp(coords[:, 0])
    yr = np.ptp(coords[:, 1])
    return [coords[:, 0].min() - .1 * xr, coords[:, 0].max() + .1 * xr,
            coords[:, 1].min() - .1 * yr, coords[:, 1].max() + .1 * yr]


def safe_filename(dataset):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset)


def fit_axes_to_hexbin_grid(ax, grid):
    """Size the plotting box so Matplotlib's hexagons are regular on screen."""
    nx, ny = grid
    physical_height_per_width = np.sqrt(3.0) * ny / nx
    # Axes positions use figure fractions, whose x and y units have different
    # physical sizes in this extra-wide multi-panel figure.
    target_height_per_width = (physical_height_per_width
                               * ax.figure.get_figwidth()
                               / ax.figure.get_figheight())
    cell = ax.get_position(original=True)
    width = min(cell.width, cell.height / target_height_per_width)
    height = width * target_height_per_width
    x0 = cell.x0 + (cell.width - width) / 2
    y0 = cell.y0 + (cell.height - height) / 2
    ax.set_aspect("auto")
    ax.set_position([x0, y0, width, height], which="both")


def hexbin_density_fractions(coords, extent, gridsize):
    """Return CryoDRGN-style particle fractions for each hexagon."""
    fig, ax = plt.subplots()
    hb = ax.hexbin(coords[:, 0], coords[:, 1], gridsize=gridsize,
                   extent=extent, mincnt=0)
    values = np.asarray(hb.get_array(), dtype=np.float64) / len(coords)
    plt.close(fig)
    return values


def robust_density_vmax(density_arrays):
    positive = [values[values > 0] for values in density_arrays
                if np.any(values > 0)]
    if not positive:
        return 1.0
    vmax = float(np.percentile(np.concatenate(positive), 99))
    return vmax if vmax > 0 else 1.0


def plot_subset(coords, responsibilities, names, extent, density_vmax, dataset,
                output_path, min_bin_particles, gridsize):
    winners = np.argmax(responsibilities, axis=1)
    max_resp = np.max(responsibilities, axis=1)
    n_structures = len(names)
    # Reserve dedicated columns for both scales so neither colorbar intrudes
    # into an adjacent UMAP. Reading order is density, density scale, all-
    # particle responsibility, responsibility scale, then structure winners.
    width_ratios = [1.0, 0.065, 1.0, 0.065] + [1.0] * n_structures
    fig, axes_2d = plt.subplots(
        1, n_structures + 4,
        figsize=(5.8 * (n_structures + 2.2), 6.2),
        squeeze=False,
        gridspec_kw={"width_ratios": width_ratios})
    axes = axes_2d[0]
    vmin = 1.0 / len(names)

    # Leftmost panel follows the attached CryoDRGN custom plotting script:
    # fraction of this subset in each hexagon, with no per-panel normalization.
    density_ax = axes[0]
    density_hb = density_ax.hexbin(
        coords[:, 0], coords[:, 1], gridsize=gridsize, extent=extent,
        cmap="Blues", mincnt=0, linewidths=0.0, edgecolors="none")
    counts = np.asarray(density_hb.get_array(), dtype=np.float64)
    density_hb.set_array(counts / len(coords))
    # Keep empty hexagons and unoccupied background white. With mincnt=0,
    # Matplotlib includes zero-count cells in the collection; give zero the
    # white endpoint explicitly and mask those cells so they render as white.
    density_hb.cmap.set_under("white")
    density_hb.set_array(np.ma.masked_equal(density_hb.get_array(), 0.0))
    density_hb.set_clim(0, density_vmax)
    density_ax.set_title(f"{dataset}\n(n={len(coords):,})",
                         fontsize=14, fontweight="bold")
    density_ax.set_xlabel("UMAP1", fontsize=9, labelpad=2)
    density_ax.set_ylabel("UMAP2", fontsize=9, labelpad=2)

    panels = [("All particles\n(max responsibility, any structure)",
               np.ones(len(coords), dtype=bool))]
    panels.extend((f"Max responsibility: {name}", winners == k)
                  for k, name in enumerate(names))
    resp_axes = [axes[2]] + list(axes[4:])
    last_hex = None
    for ax, (panel_title, mask) in zip(resp_axes, panels):
        n = int(mask.sum())
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_xlabel("UMAP1", fontsize=9, labelpad=2)
        ax.set_ylabel("UMAP2", fontsize=9, labelpad=2)
        if n == 0:
            ax.set_title(f"{panel_title}\n(n=0; no particles)")
            continue
        last_hex = ax.hexbin(
            coords[mask, 0], coords[mask, 1], C=max_resp[mask],
            reduce_C_function=np.median, gridsize=gridsize, extent=extent,
            cmap="viridis", vmin=vmin, vmax=1.0,
            mincnt=min_bin_particles, linewidths=0.0, edgecolors="none")
        ax.set_title(f"{panel_title}\n(n={n:,})",
                     fontsize=14, fontweight="bold")

    # Match the MT-orientation plotting method: the UMAP axes box is sized for
    # the requested (nx, ny) hex grid so each rendered cell is regular.
    fig.subplots_adjust(wspace=0.24, bottom=0.12, top=0.94)
    fig.canvas.draw()
    map_axes = [density_ax] + resp_axes
    for ax in map_axes:
        fit_axes_to_hexbin_grid(ax, gridsize)
    fig.canvas.draw()
    colorbar_shift = COLORBAR_LEFT_SHIFT_PX / (OUTPUT_DPI * fig.get_figwidth())
    for cax, reference_ax in ((axes[1], density_ax), (axes[3], resp_axes[0])):
        bar_cell = cax.get_position(original=True)
        plot_box = reference_ax.get_position()
        cax.set_position([bar_cell.x0 - colorbar_shift, plot_box.y0,
                          bar_cell.width, plot_box.height])
    cb_density = fig.colorbar(density_hb, cax=axes[1])
    cb_density.set_label("Fraction of subset per hexagon", fontsize=9, labelpad=6)
    cb_density.ax.tick_params(labelsize=8)
    if last_hex is not None:
        cb_resp = fig.colorbar(last_hex, cax=axes[3])
        cb_resp.set_label("Median max responsibility", fontsize=9, labelpad=6)
        cb_resp.ax.tick_params(labelsize=8)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=OUTPUT_DPI)
    plt.close(fig)
    return winners, max_resp


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--umap", required=True,
                        help="RECOVAR UMAP coordinates in .pkl or .npy (N x 2)")
    parser.add_argument("--manifest", required=True,
                        help="CSV with dataset,start,end; rows may overlap")
    parser.add_argument("--identity-tsv", required=True,
                        help="RECOVAR particle_dataset_identity.tsv used to verify coordinate order")
    parser.add_argument("--responsibility-dir", required=True,
                        help="Directory containing {dataset}_particle_responsibilities.npz")
    parser.add_argument("--outdir", required=True,
                        help="Directory for one multi-panel PNG per manifest row")
    parser.add_argument("--min-bin-particles", type=int, default=3,
                        help="Hide hexagons with fewer particles; default: 3")
    parser.add_argument("--bins", type=int, default=DEFAULT_BINS,
                        help=("Approximate number of hexbin columns across UMAP1; "
                              f"default: {DEFAULT_BINS}. The row count is derived "
                              "and rounded to preserve regular, shared-edge hexagons."))
    args = parser.parse_args()

    coords = np.asarray(load_array(args.umap), dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2 or not np.isfinite(coords).all():
        raise ValueError(f"UMAP must be finite N x 2 coordinates; got {coords.shape}")
    if args.min_bin_particles < 1:
        raise ValueError("--min-bin-particles must be at least 1")
    if args.bins < 1:
        raise ValueError("--bins must be at least 1")
    gridsize = hexbin_grid_for_bins(args.bins)
    manifest = read_manifest(args.manifest)
    identity = read_particle_identity(args.identity_tsv, len(coords))
    validate_manifest_against_identity(manifest, identity)
    extent = umap_extent(coords)

    names = None
    subsets = []
    for row in manifest:
        row_names, indices, resp = load_subset_responsibilities(
            row, args.responsibility_dir, expected_names=names)
        if names is None:
            names = row_names
        if indices.min() < 0 or indices.max() >= len(coords):
            raise ValueError(f"{row['dataset']} particle indices exceed UMAP length {len(coords)}")
        subset_coords = coords[indices]
        subsets.append((row, subset_coords, resp, indices))

    # Match cryodrgn_custom_plots_39_3_51-52.py: determine one robust 99th
    # percentile blue density limit across every populated subset, then use it
    # consistently for all leftmost maps.
    density_arrays = [hexbin_density_fractions(subset_coords, extent, gridsize)
                      for _, subset_coords, _, _ in subsets]
    density_vmax = robust_density_vmax(density_arrays)

    for row, subset_coords, resp, indices in subsets:
        out_path = os.path.join(args.outdir, f"{safe_filename(row['dataset'])}.png")
        winners, max_resp = plot_subset(
            subset_coords, resp, names, extent, density_vmax,
            row["dataset"], out_path, args.min_bin_particles, gridsize)
        print(f"Saved {out_path}; n={len(indices):,}; max-responsibility "
              f"median={np.median(max_resp):.4f}; min={max_resp.min():.4f}")
        for k, name in enumerate(names):
            count = int(np.count_nonzero(winners == k))
            print(f"  {name} wins {count:,} particles ({count / len(indices):.2%})")

    print(f"Structures ({len(names)}): {', '.join(names)}")
    print(f"Hexbin grid: {gridsize[0]} × {gridsize[1]} "
          f"(requested --bins {args.bins}); plot boxes sized for regular hexagons.")
    print(f"Each hexbin shows median max responsibility; color range {1/len(names):.4f}–1.0000.")
    print(f"Blue subset-density scale uses a shared 99th-percentile limit: {density_vmax:.8g}.")
    print(f"Hexagons with fewer than {args.min_bin_particles} particles are hidden.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
