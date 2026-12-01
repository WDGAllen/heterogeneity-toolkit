# CryoJAX heterogeneity workflow

Scripts for running CryoJAX ensemble reweighting on particles prepared by cryoDRGN, converting CryoJAX per-particle likelihoods and fitted weights into mixture responsibilities, and displaying those responsibilities on cryoDRGN or RECOVAR UMAP embeddings.

The workflow keeps particle poses fixed during reweighting. The supplied STAR file contains the particle images, CTF parameters, and poses; the CryoJAX configuration sets `estimates_poses: false` so CryoJAX uses those poses instead of re-estimating them.

![CryoJAX ensemble reweighting and particle responsibility overview](images/cryojax_responsibility_overview.png)

*Overview of the CryoJAX reweighting and responsibility-plotting stages described here. CryoDRGN preparation and RECOVAR-specific workflows will be documented separately.*

## Workflow overview

```text
cryoDRGN-preprocessed particle stacks + CTF/pose metadata
  └─ (if needed) cryodrgn_utils write_star
       └─ RELION STAR with image paths, CTFs and poses
            └─ CryoJAX ensemble reweighting (fixed poses)
                 ├─ optimized weights per dataset
                 └─ particle-by-model log-likelihood arrays
                      └─ compute_cryojax_particle_responsibilities.py
                           ├─ per-particle responsibility arrays
                           └─ responsibility_summary.csv
                                ├─ plot_cryojax_responsibility_umap.py
                                └─ plot_recovar_responsibility_umap.py
```

## 1. Prepare a STAR file when needed

CryoJAX reads particle image references and metadata from a RELION STAR file. If your cryoDRGN preprocessing already produced a compatible STAR file with the correct image paths, CTF values, and poses, use it directly. Otherwise, convert the cryoDRGN particle list and metadata in the cryoDRGN environment. For example:

```bash
conda activate cryodrgn
cryodrgn_utils write_star J6850particles_256.txt \
  --ctf J6850_ctf.pkl \
  --poses J6850_pose.pkl \
  --full-path \
  -o J6850particles_256.star
```

`--full-path` writes full paths to the particle images. Confirm that those paths are accessible on the compute node and point to the intended preprocessed stacks. Check that the STAR particle order agrees with the order used by downstream likelihood files and UMAP embeddings; particle index alignment is essential for the plots.

## 2. Run CryoJAX ensemble reweighting

Edit [`examples/run_cryojax_reweight.slurm.sh`](examples/run_cryojax_reweight.slurm.sh) for your cluster and dataset. Set the STAR file, candidate structure files, output directory, CryoJAX installation, and resource requests. Submit the job with `sbatch examples/run_cryojax_reweight.slurm.sh` after configuring the required paths in the script.

The example writes `submitted_config.yaml` alongside CryoJAX outputs so the input settings are recorded with each run. It sets `estimates_poses: false`, which holds the supplied STAR poses fixed. It does not modify or re-estimate particle orientations and translations. Confirm that the candidate models, image contrast convention (`data_sign`), atom selection, volume resolution, GPU batch size, iteration count, and tolerance are appropriate for your CryoJAX version and data.

The example's Slurm partition, GPU constraint, and resource requests are copied from the supplied cluster job notes. They are site-specific; edit the `#SBATCH` directives for your cluster. CryoJAX installation paths and input/output paths are placeholders.

## 3. Build the dataset manifest

Create a CSV with these columns:

```csv
dataset,start,end,npz
set_A,0,1000,cryojax/set_A_log_likelihood_matrix.npz
set_B,1001,2500,cryojax/set_B_log_likelihood_matrix.npz
```

- `dataset` is a unique identifier. It must match the prefix in `{dataset}_optimized_weights.yaml`.
- `start` and `end` are **inclusive, zero-based global particle indices** in the concatenated particle/UMAP order.
- `npz` points to the dataset's CryoJAX log-likelihood file. Paths are resolved from the directory where the command is run.
- Each likelihood NPZ contains one one-dimensional particle likelihood array per model. Model keys and ordering must be the same for every manifest row and match the optimized weight YAML keys.
- The number of rows in each likelihood array must equal `end - start + 1`.

Manifest ranges can overlap when the same particles are intentionally summarized as separate aggregate and subset groups. Each row is calculated and plotted independently. Check dataset names, likelihood filenames, and index ranges against the STAR/UMAP particle order before running the scripts.

## 4. Calculate per-particle responsibilities

Run this step in a Python environment with NumPy installed. The weights directory must contain one `{dataset}_optimized_weights.yaml` file for every manifest row. For example:

```bash
python scripts/compute_cryojax_particle_responsibilities.py \
  --manifest cryojax_likelihoods/6_5mrc/cryojax_likelihood_manifest.csv \
  --weights-dir cryojax_likelihoods/6_5mrc \
  --outdir cryojax_particle_responsibilities/6_39_3_a9_5mrc
```

The script combines each particle's model log-likelihoods with the optimized mixture weights using a numerically stable softmax:

```text
responsibility(i, model k) ∝ optimized_weight(k) × exp(log_likelihood(i, k))
```

It writes `{dataset}_particle_responsibilities.npz` with global `particle_index` values and one `responsibility_{model}` array per model, plus a `responsibility_summary.csv` comparing mean particle responsibility with the optimized ensemble weight. Responsibilities sum to one across the supplied candidate models. They describe assignment within this fitted finite ensemble; they are not probabilities that a model is biologically true.

## 5. Plot responsibility on cryoDRGN UMAP coordinates

```bash
python scripts/plot_cryojax_responsibility_umap.py \
  --umap cryodrgn/39_3_a9/umap.pkl \
  --manifest cryojax_likelihoods/6_5mrc/cryojax_likelihood_manifest.csv \
  --responsibility-dir cryojax_particle_responsibilities/6_39_3_a9_5mrc \
  --outdir cryojax_likelihood_umap/responsibility_groups/6_5mrc_median \
  --min-bin-particles 1
```

The UMAP file must contain an `N × 2` coordinate array in the same global particle order used by the manifest. Supported inputs are `.pkl` and `.npy`. For each manifest row, the script saves one multi-panel PNG: subset density, median maximum responsibility across all particles in each hexbin, and the same statistic restricted to particles whose winning model is each candidate. The default `--min-bin-particles` is 3; setting it to 1 shows bins with a single particle and increases coverage.

## 6. Plot responsibility on RECOVAR UMAP coordinates

```bash
python scripts/plot_recovar_responsibility_umap.py \
  --umap recovar/2_261019_J6845/umap_embedding.pkl \
  --identity-tsv recovar/2_261019_J6845/custom_dataset_plots/particle_dataset_identity.tsv \
  --manifest cryojax_likelihoods/6_5mrc/cryojax_likelihood_manifest.csv \
  --responsibility-dir cryojax_particle_responsibilities/6_39_3_a9_5mrc \
  --outdir recovar/2_261019_J6845/responsibility_plots/6_5mrc_median \
  --min-bin-particles 1
```

RECOVAR plotting also requires its `particle_dataset_identity.tsv`, containing consecutive `particle_index` values and dataset labels. The script verifies that manifest ranges align with complete dataset blocks in this identity table before selecting UMAP coordinates.

## Reading the plots

Each responsibility hexbin is colored by the **median of each particle's maximum model responsibility** within that bin. The left density panel shows the fraction of the plotted subset in each hexbin. The remaining panels show all particles and then particles grouped by which model attained the maximum responsibility. A particle is assigned to exactly one winning model for those grouped panels; ties follow NumPy's first-maximum behavior and therefore the model order stored in the NPZ.

The maximum responsibility measures how strongly the best-fitting candidate dominates the other candidates for a particle, conditional on the fitted weights and candidate set. It is useful for interpreting where particles are decisive or ambiguous on the embedding, but should be read alongside the candidate structures, optimized weights, and likelihood/model assumptions.

## Python dependencies

- Responsibility calculation: `numpy`
- Plotting: `numpy` and `matplotlib`
- CryoJAX, cryoDRGN, and RECOVAR are separate installations; use their documented environments for the stages that need them.

The UMAP readers load pickle files. Only use pickle files from trusted cryoDRGN/RECOVAR processing outputs.
