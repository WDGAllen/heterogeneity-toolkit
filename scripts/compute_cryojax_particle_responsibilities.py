#!/usr/bin/env python3
"""Compute per-particle CryoJAX ensemble responsibilities.

For particle i and candidate structure k, this computes

    r[i,k] = w[k] * exp(logL[i,k]) / sum_j(w[j] * exp(logL[i,j]))

where w is the dataset's optimized ensemble weight and logL is the saved
particle-by-model log-likelihood. Calculations are done stably in log space.
The result is the mixture-model responsibility for each candidate, conditional
on the supplied finite ensemble and fitted weights. It is not a probability
that the candidate is the biologically true conformation.

Example:
  python compute_cryojax_particle_responsibilities.py \
    --manifest cryojax_likelihood_manifest.csv \
    --weights-dir cryojax \
    --outdir cryojax_particle_responsibilities
"""

import argparse
import csv
import os
import sys

import numpy as np


def read_manifest(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["dataset"] = row["dataset"].strip()
        row["start"] = int(row["start"])
        row["end"] = int(row["end"])
        row["npz"] = row["npz"].strip()
    if not rows:
        raise ValueError("Manifest contains no dataset rows")
    return rows


def read_flat_yaml(path):
    """Read the flat model-key: numeric-value YAML used for optimized weights."""
    result = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if ":" not in line:
                raise ValueError(f"Unexpected YAML line in {path}: {line}")
            key, value = line.split(":", 1)
            result[key.strip()] = float(value.strip())
    return result


def responsibilities(log_likelihood, weights):
    """Stable row-wise softmax of log likelihood plus log mixture weight."""
    ll = np.asarray(log_likelihood, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if ll.ndim != 2 or w.ndim != 1 or ll.shape[1] != len(w):
        raise ValueError(f"Shape mismatch: log-likelihood {ll.shape}, weights {w.shape}")
    if not np.isfinite(ll).all():
        raise ValueError("Log-likelihood array contains non-finite values")
    if not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1.0, atol=1e-4):
        raise ValueError(f"Optimized weights must be finite, nonnegative and sum to 1; got {w}")
    log_w = np.full_like(w, -np.inf)
    positive = w > 0
    log_w[positive] = np.log(w[positive])
    log_joint = ll + log_w[None, :]
    row_max = np.max(log_joint, axis=1, keepdims=True)
    unnormalized = np.exp(log_joint - row_max)
    result = unnormalized / unnormalized.sum(axis=1, keepdims=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True,
                        help="CSV columns: dataset,start,end,npz; range bounds are inclusive")
    parser.add_argument("--weights-dir", required=True,
                        help="Directory containing {dataset}_optimized_weights.yaml")
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    summary_rows = []
    reference_names = None
    for row in read_manifest(args.manifest):
        dataset = row["dataset"]
        ll_path = row["npz"]
        weight_path = os.path.join(args.weights_dir, f"{dataset}_optimized_weights.yaml")
        weights_by_name = read_flat_yaml(weight_path)
        with np.load(ll_path, allow_pickle=False) as stored:
            model_names = list(stored.files)
            if reference_names is None:
                reference_names = model_names
            elif model_names != reference_names:
                raise ValueError(f"Model key/order mismatch for {dataset}: {model_names}; expected {reference_names}")
            if set(weights_by_name) != set(model_names):
                raise ValueError(f"Model keys differ between {ll_path} and {weight_path}")
            weights = np.array([weights_by_name[k] for k in model_names], dtype=np.float64)
            ll_arrays = [np.asarray(stored[k]) for k in model_names]
            ll = np.column_stack(ll_arrays)

        count = row["end"] - row["start"] + 1
        if len(ll) != count:
            raise ValueError(f"{dataset}: likelihood rows {len(ll):,} != manifest count {count:,}")
        resp = responsibilities(ll, weights)
        particle_indices = np.arange(row["start"], row["end"] + 1, dtype=np.int64)
        out_path = os.path.join(args.outdir, f"{dataset}_particle_responsibilities.npz")
        np.savez_compressed(
            out_path,
            particle_index=particle_indices,
            **{f"responsibility_{name}": resp[:, k].astype(np.float32)
               for k, name in enumerate(model_names)},
        )

        means = resp.mean(axis=0)
        max_row_sum_error = float(np.max(np.abs(resp.sum(axis=1) - 1.0)))
        for k, name in enumerate(model_names):
            summary_rows.append({
                "dataset": dataset,
                "particle_count": count,
                "model": name,
                "optimized_weight": weights[k],
                "mean_particle_responsibility": means[k],
                "mean_minus_optimized_weight": means[k] - weights[k],
            })
        print(f"{dataset}: saved {count:,} particles; max row-sum error {max_row_sum_error:.2g}")
        for k, name in enumerate(model_names):
            print(f"  {name}: optimized={weights[k]:.4f}, mean responsibility={means[k]:.4f}")

    summary_path = os.path.join(args.outdir, "responsibility_summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "particle_count", "model", "optimized_weight",
            "mean_particle_responsibility", "mean_minus_optimized_weight",
        ])
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Wrote per-particle responsibilities and summary to {args.outdir}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
