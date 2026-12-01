# Heterogeneity toolkit

## Contents

- [CryoDRGN processing](#cryodrgn-processing)
  - [Overview and workflow](#cryodrgn-overview-and-workflow)
  - [Scripts and notebook cells](#cryodrgn-scripts-and-notebook-cells)
  - [Particle indexing and interpretation](#particle-indexing-and-interpretation)
- [CryoJAX workflow](#cryojax-workflow)
  - [CryoJAX workflow overview](#cryojax-workflow-overview)
  - [STAR preparation and ensemble reweighting](#prepare-a-star-file-when-needed)
  - [Responsibilities and UMAP plotting](#calculate-per-particle-responsibilities)

## CryoDRGN processing

A collection of example scripts and custom Jupyter notebook cells for analysing and comparing conformational landscapes across multiple cryo-EM datasets using cryoDRGN. Particle datasets from different experimental conditions are combined before training one model, so their conformational distributions can be compared in a shared latent space. Additional cells for cryoDRGN analysis notebooks support condition-specific PCA and UMAP exploration, interactive conformational cluster selection, particle-index mapping, and generation of representative volumes along paths through the latent space. Together, these tools support interactive exploration of structural heterogeneity and comparison of conformational populations between conditions.

![CryoDRGN shared-space processing overview](images/cryodrgn_processing_overview.png)

*Overview of consensus refinement, combined cryoDRGN training, and comparison of input datasets within the shared UMAP embedding.*

The processing flow follows the [cryoDRGN EMPIAR-10076 tutorial](https://app.notion.com/p/cryodrgn/cryoDRGN-EMPIAR-10076-tutorial-c8728dcc88e744c8827447c3ff094d19), adapted for combining multiple datasets before training. The [official cryoDRGN analysis guide](https://github.com/ml-struct-bio/cryodrgn#6-analysis-of-results) describes the standard PCA, UMAP, trajectory, and notebook outputs.

### CryoDRGN overview and workflow

1. **Obtain common starting poses.** Run a consensus homogeneous refinement using a mask broad enough to cover all conformations you intend to compare. A shared reference helps put the input conditions into a consistent pose frame before their particles are combined.
2. **Split particles by condition.** Use CryoSPARC Particle Sets tools to produce a particle set for each experimental condition.
3. **Export each set to STAR.** Use PyEM's `csparc2star.py` to write one STAR file per particle set. In this workflow, the conversion step does not need the older extra particle-depth input. Confirm that particle images and metadata in each STAR are in the intended order.
4. **Parse metadata and downsample.** Configure [`cryodrgn_preprocess_array.sh`](examples/cryodrgn/cryodrgn_preprocess_array.sh) with the CryoSPARC project, environments, dataset IDs, consensus box size and pixel size, and target downsampled box size. Its Slurm array runs `cryodrgn parse_star` to produce each dataset's pose and CTF pickle files, then downsamples the particle images.
5. **Combine datasets in a recorded order.** Put each dataset's particle-list `.txt`, `_pose.pkl`, and `_ctf.pkl` files in the combined target directory. Run [`cryodrgn_combine.sh`](examples/cryodrgn/cryodrgn_combine.sh) from a directory named `J####particles_<box-size>` and pass dataset IDs in the desired concatenation order. The script concatenates particle-list rows, poses, and CTF arrays in that same order and writes `*_particle_index_ranges.txt` with inclusive, zero-based global particle ranges. It validates file availability and particle counts, and refuses to overwrite existing combined outputs.
6. **Train one model and analyse it.** Edit and submit [`run_cryodrgn.sh`](examples/cryodrgn/run_cryodrgn.sh). It runs one cryoDRGN model over the combined particle list, can submit intermediate analysis jobs, then analyses the final epoch. Update cluster resources, paths, box size, pixel size, epoch schedule, and dataset ranges for your run.
7. **Compare conditions in the shared embedding.** Use [`cryodrgn_custom_plots.py`](examples/cryodrgn/cryodrgn_custom_plots.py) and the paste-in cells below to inspect the combined and condition-specific PCA/UMAP densities, compare normalized density maps, explore defocus/orientation/translation patterns, select regions, and plan paths through the latent landscape. CryoDRGN's standard analysis also produces PCA and UMAP views.

The example preprocessing and training scripts contain Slurm directives and editable cluster-specific paths. Check the requested resources, environment names, input naming, and CryoDRGN command options against the software and cluster versions you use. The supplied preprocessing example downsamples to 256 pixels; the training example includes a separate 160-pixel setting. Keep the target box size and particle-list names consistent across the preparation, combining, and training steps.

The custom plotting script requires the cryoDRGN environment plus NumPy, pandas, Matplotlib, Seaborn, Plotly, and SciPy. Interactive notebook cells also require Jupyter and `ipywidgets`.

### CryoDRGN scripts and notebook cells

The code and notebook snippets are grouped under [`examples/cryodrgn/`](examples/cryodrgn/):

- `cryodrgn_preprocess_array.sh` — Slurm array for parsing each STAR file into poses/CTFs and downsampling particles.
- `cryodrgn_combine.sh` — concatenates multiple particle lists and matching metadata, and records dataset index ranges.
- `run_cryodrgn.sh` — trains on the combined data, stages stacks on node-local storage, schedules intermediate/final analysis, and runs custom plots.
- `cryodrgn_custom_plots.py` — combined and dataset-specific PCA/UMAP density maps, pairwise normalized-density differences, and UMAP plots colored by defocus, Euler angles, and translations.
- [`notebook_cells.md`](examples/cryodrgn/notebook_cells.md) — dataset range labels, interactive cluster-coordinate selection, polygon-to-particle index extraction, path-to-particle index selection, and global or dataset-specific PNG frames for trajectory visualization.

The cluster selector exports polygon vertices as `raw_clusters`; a following cell maps each polygon to its contained global particle indices and reports counts per condition. The path selector interpolates between clicked embedding locations and maps each point to its nearest observed particle index; use the resulting indices in the volume-generation workflow, then render the saved UMAP frames alongside the structure trajectory if desired.

### Particle indexing and interpretation

All index ranges and notebook labels depend on concatenation order. The command-line order passed to `cryodrgn_combine.sh` determines the rows of the combined particle list and the corresponding pose/CTF arrays. The generated range file is the source of truth for condition boundaries. The custom plotting script's `INDEX_RANGES` must match that file exactly; the notebook example's two-condition ranges are illustrative only.

Condition-specific density maps use the same UMAP coordinate extent and grid, making their relative occupancy easier to compare. Pairwise difference plots subtract one normalized condition density from another. These describe the sampled particle distributions in the trained model's shared embedding; they do not by themselves establish a biological mechanism or quantify uncertainty in the reconstruction.

## CryoJAX workflow

Scripts for running CryoJAX ensemble reweighting on cryoDRGN-prepared particles, converting per-particle likelihoods and fitted weights into mixture responsibilities, and plotting those responsibilities on cryoDRGN or RECOVAR UMAP embeddings.

The CryoJAX stage keeps particle poses fixed: its STAR input contains particle images, CTF parameters, and poses, and the configuration sets `estimates_poses: false` so CryoJAX uses the supplied poses.

![CryoJAX ensemble reweighting and particle responsibility overview](images/cryojax_responsibility_overview.png)

*Overview of the CryoJAX reweighting and responsibility-plotting stages described here. Dataset preparation and RECOVAR-specific mapping are documented separately.*

### CryoJAX workflow overview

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

### Prepare a STAR file when needed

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

### Run CryoJAX ensemble reweighting

Edit [`examples/run_cryojax_reweight.slurm.sh`](examples/run_cryojax_reweight.slurm.sh) for your cluster and dataset. Set the STAR file, candidate structure files, output directory, CryoJAX installation, and resource requests. Submit the job with `sbatch examples/run_cryojax_reweight.slurm.sh` after configuring the required paths in the script.

The example writes `submitted_config.yaml` alongside CryoJAX outputs so the input settings are recorded with each run. It sets `estimates_poses: false`, which holds the supplied STAR poses fixed. It does not modify or re-estimate particle orientations and translations. Confirm that the candidate models, image contrast convention (`data_sign`), atom selection, volume resolution, GPU batch size, iteration count, and tolerance are appropriate for your CryoJAX version and data.

The example's Slurm partition, GPU constraint, and resource requests are copied from the supplied cluster job notes. They are site-specific; edit the `#SBATCH` directives for your cluster. CryoJAX installation paths and input/output paths are placeholders.

### Build the dataset manifest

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

### Calculate per-particle responsibilities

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

### Plot responsibility on cryoDRGN UMAP coordinates

```bash
python scripts/plot_cryojax_responsibility_umap.py \
  --umap cryodrgn/39_3_a9/umap.pkl \
  --manifest cryojax_likelihoods/6_5mrc/cryojax_likelihood_manifest.csv \
  --responsibility-dir cryojax_particle_responsibilities/6_39_3_a9_5mrc \
  --outdir cryojax_likelihood_umap/responsibility_groups/6_5mrc_median \
  --min-bin-particles 1
```

The UMAP file must contain an `N × 2` coordinate array in the same global particle order used by the manifest. Supported inputs are `.pkl` and `.npy`. For each manifest row, the script saves one multi-panel PNG: subset density, median maximum responsibility across all particles in each hexbin, and the same statistic restricted to particles whose winning model is each candidate. The default `--min-bin-particles` is 3; setting it to 1 shows bins with a single particle and increases coverage.

### Plot responsibility on RECOVAR UMAP coordinates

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

### Reading the plots

Each responsibility hexbin is colored by the **median of each particle's maximum model responsibility** within that bin. The left density panel shows the fraction of the plotted subset in each hexbin. The remaining panels show all particles and then particles grouped by which model attained the maximum responsibility. A particle is assigned to exactly one winning model for those grouped panels; ties follow NumPy's first-maximum behavior and therefore the model order stored in the NPZ.

The maximum responsibility measures how strongly the best-fitting candidate dominates the other candidates for a particle, conditional on the fitted weights and candidate set. It is useful for interpreting where particles are decisive or ambiguous on the embedding, but should be read alongside the candidate structures, optimized weights, and likelihood/model assumptions.

### Python dependencies

- Responsibility calculation: `numpy`
- Plotting: `numpy` and `matplotlib`
- CryoJAX, cryoDRGN, and RECOVAR are separate installations; use their documented environments for the stages that need them.

The UMAP readers load pickle files. Only use pickle files from trusted cryoDRGN/RECOVAR processing outputs.
