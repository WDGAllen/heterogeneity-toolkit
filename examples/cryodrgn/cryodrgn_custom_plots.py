import os
import sys
import pickle
import argparse
import pandas as pd
import numpy as np
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib_cache'

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from itertools import combinations
from scipy.spatial.transform import Rotation as RR

# CryoDRGN imports
from cryodrgn import utils, analysis
import cryodrgn.config


# ==========================================================
# CONFIGURATION: EDIT YOUR INDEX RANGES HERE
# ==========================================================
INDEX_RANGES = [
    (0, 507711, "ATP"),
    (507712, 562364, "MT-ATP"),
    (562365, 685794, "MT-Apo")
]
# ==========================================================

def get_norm_counts(data, extent, gridsize):
    """Restored helper from your 3-dataset cell"""
    fig_t, ax_t = plt.subplots()
    hb = ax_t.hexbin(data[:, 0], data[:, 1], gridsize=gridsize, extent=extent, mincnt=0)
    counts = hb.get_array()
    plt.close(fig_t)
    return counts / counts.max() if counts.max() > 0 else counts

def run_plotting(workdir, epoch, apix):
    outdir = os.path.join(workdir, f"analyze.{epoch}", "custom_plots")
    os.makedirs(outdir, exist_ok=True)
    
    # 1. Load Core Data
    z = pickle.load(open(os.path.join(workdir, f"z.{epoch}.pkl"), 'rb'))
    umap_coords = utils.load_pkl(os.path.join(workdir, f"analyze.{epoch}", "umap.pkl"))
    config = cryodrgn.config.load(os.path.join(workdir, "config.yaml"))
    
    pose_pkl = os.path.join(workdir, f"pose.{epoch}.pkl") if config['dataset_args']['do_pose_sgd'] else config['dataset_args']['poses']
    rot, trans = utils.load_pkl(pose_pkl)
    ctf_params = utils.load_pkl(config['dataset_args']['ctf'])
    
    ind_orig = config['dataset_args']['ind']
    if ind_orig is not None:
        ind_orig = utils.load_pkl(ind_orig)
        rot, trans, ctf_params = rot[ind_orig], trans[ind_orig], ctf_params[ind_orig]

    euler = RR.from_matrix(rot).as_euler('zyz', degrees=True)
    pc, _ = analysis.run_pca(z)

    # 2. Build Dataframe
    df = analysis.load_dataframe(z=z, pc=pc, umap=umap_coords,
                                 df1=ctf_params[:,2], df2=ctf_params[:,3], 
                                 dfang=ctf_params[:,4], phase=ctf_params[:,8])
    df['theta'], df['phi'], df['psi'] = euler[:, 0], euler[:, 1], euler[:, 2]
    df['tx'], df['ty'] = trans[:, 0], trans[:, 1]

    # 3. Census Validation
    df['dataset_id'] = -1
    for i, (start, end, label) in enumerate(INDEX_RANGES):
        mask = (df.index >= start) & (df.index <= end)
        df.loc[mask, 'dataset_id'] = i

    # 4. Plotly Stats (Restored Marker Size 1)
    stats = ['theta', 'phi', 'psi', 'df1', 'df2', 'tx', 'ty']
    for stat in stats:
        fig = px.scatter(df, x='UMAP1', y='UMAP2', color=stat, color_continuous_scale='hsv',
                         title=f"UMAP: {stat}", width=1000, height=1000, template="plotly_white")
        fig.update_traces(marker=dict(size=1))
        fig.write_image(os.path.join(outdir, f"umap_{stat}.png"))

    # 5. Hexbin Setup (Restored exact padding logic)
    gridsize = 100
    umap = df[['UMAP1', 'UMAP2']].values
    x_range, y_range = umap[:, 0].max() - umap[:, 0].min(), umap[:, 1].max() - umap[:, 1].min()
    x_p, y_p = x_range * 0.1, y_range * 0.1
    xlim, ylim = (umap[:, 0].min() - x_p, umap[:, 0].max() + x_p), (umap[:, 1].min() - y_p, umap[:, 1].max() + y_p)
    extent = [xlim[0], xlim[1], ylim[0], ylim[1]]

    # Extract condition-specific coordinates and UMAP densities.
    densities, active_labels, active_counts, active_umap, active_pca = [], [], [], [], []
    pca = np.asarray(pc)[:, :2]
    for i in range(len(INDEX_RANGES)):
        mask = df['dataset_id'] == i
        if mask.any():
            u_sub = umap[mask]
            densities.append(get_norm_counts(u_sub, extent, gridsize))
            active_labels.append(INDEX_RANGES[i][2])
            active_counts.append(len(u_sub))
            active_umap.append(u_sub)
            active_pca.append(pca[mask])

    # FIGURE 1: DENSITIES (Restored exact layouts)
    num_p = len(densities) + 1
    fig1, axes1 = plt.subplots(1, num_p, figsize=(7*num_p, 7))
    if num_p == 1: axes1 = [axes1]

    # Combined Panel
    hex0 = axes1[0].hexbin(umap[:, 0], umap[:, 1], gridsize=gridsize, extent=extent, cmap='Blues', mincnt=0)
    axes1[0].set_title(f'Combined\n(n={len(umap):,})', fontsize=14, fontweight='bold')
    plt.colorbar(hex0, ax=axes1[0], label='Raw Counts', fraction=0.023 if num_p < 5 else 0.046, pad=0.02 if num_p < 5 else 0.04)

    # Individual Panels (Normalized)
    for i in range(len(densities)):
        ax = axes1[i+1]
        hb = ax.hexbin(active_umap[i][:, 0], active_umap[i][:, 1], gridsize=gridsize, extent=extent, cmap='Blues', mincnt=0)
        hb.set_array(densities[i])
        hb.set_clim(0, 1)
        ax.set_title(f'{active_labels[i]}\n(n={active_counts[i]:,})', fontsize=14, fontweight='bold')
        plt.colorbar(hb, ax=ax, label='Normalized Density', fraction=0.023 if num_p < 5 else 0.046, pad=0.02 if num_p < 5 else 0.04)

    for ax in axes1:
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect('equal'); ax.set_xlabel('UMAP1'); ax.set_ylabel('UMAP2')
    
    fig1.tight_layout()
    fig1.savefig(os.path.join(outdir, "hexbin_densities.png"))
    plt.close(fig1)

    # PCA comparison using the same combined and condition-specific layout.
    pca_x_range = pca[:, 0].max() - pca[:, 0].min()
    pca_y_range = pca[:, 1].max() - pca[:, 1].min()
    pca_xlim = (pca[:, 0].min() - 0.1 * pca_x_range,
                pca[:, 0].max() + 0.1 * pca_x_range)
    pca_ylim = (pca[:, 1].min() - 0.1 * pca_y_range,
                pca[:, 1].max() + 0.1 * pca_y_range)
    pca_extent = [pca_xlim[0], pca_xlim[1], pca_ylim[0], pca_ylim[1]]
    pca_densities = [get_norm_counts(coords, pca_extent, gridsize)
                     for coords in active_pca]

    fig_pca, axes_pca = plt.subplots(1, len(pca_densities) + 1,
                                    figsize=(7 * (len(pca_densities) + 1), 7),
                                    squeeze=False)
    axes_pca = axes_pca[0]
    combined_pca = axes_pca[0].hexbin(
        pca[:, 0], pca[:, 1], gridsize=gridsize, extent=pca_extent,
        cmap='Blues', mincnt=0)
    axes_pca[0].set_title(f'Combined PCA\n(n={len(pca):,})',
                          fontsize=14, fontweight='bold')
    plt.colorbar(combined_pca, ax=axes_pca[0], label='Raw Counts')
    for i, coords in enumerate(active_pca):
        hb = axes_pca[i + 1].hexbin(
            coords[:, 0], coords[:, 1], gridsize=gridsize,
            extent=pca_extent, cmap='Blues', mincnt=0)
        hb.set_array(pca_densities[i])
        hb.set_clim(0, 1)
        axes_pca[i + 1].set_title(
            f'{active_labels[i]} PCA\n(n={active_counts[i]:,})',
            fontsize=14, fontweight='bold')
        plt.colorbar(hb, ax=axes_pca[i + 1], label='Normalized Density')
    for ax in axes_pca:
        ax.set_xlim(pca_xlim)
        ax.set_ylim(pca_ylim)
        ax.set_aspect('equal')
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
    fig_pca.tight_layout()
    fig_pca.savefig(os.path.join(outdir, "pca_densities.png"))
    plt.close(fig_pca)

    # FIGURE 2: DIFFERENCES (Restored exact difference logic)
    pairs = list(combinations(range(len(densities)), 2))
    if pairs:
        cols = 3 if len(pairs) > 3 else len(pairs)
        rows = (len(pairs) + cols - 1) // cols
        fig2, axes2 = plt.subplots(rows, cols, figsize=(7*cols, 7*rows), squeeze=False)
        axes_f = axes2.flatten()
        for idx, (i, j) in enumerate(pairs):
            ax = axes_f[idx]
            diff = densities[j] - densities[i]
            # Use the "j" dataset coordinates as geometry base per your MTs-ATP − ATP cell
            hb_diff = ax.hexbin(active_umap[j][:, 0], active_umap[j][:, 1], gridsize=gridsize, extent=extent, cmap='PuOr', mincnt=0)
            hb_diff.set_array(diff)
            vmax = max(abs(diff.min()), abs(diff.max()))
            hb_diff.set_clim(-vmax, vmax)
            ax.set_title(f'Difference Map\n({active_labels[j]} − {active_labels[i]})', fontsize=14, fontweight='bold')
            cbar = plt.colorbar(hb_diff, ax=ax, label='Relative Density Difference', fraction=0.023, pad=0.02)
            cbar.ax.axhline(0, color='black', linewidth=1.5, linestyle='--')
            ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect('equal'); ax.set_xlabel('UMAP1'); ax.set_ylabel('UMAP2')
        for k in range(idx + 1, len(axes_f)): axes_f[k].axis('off')
        fig2.tight_layout()
        fig2.savefig(os.path.join(outdir, "hexbin_differences.png"))
        plt.close(fig2)

        # Pairwise normalized density differences in the PCA projection.
        fig_pca_diff, axes_pca_diff = plt.subplots(
            rows, cols, figsize=(7 * cols, 7 * rows), squeeze=False)
        axes_pca_flat = axes_pca_diff.flatten()
        for idx, (i, j) in enumerate(pairs):
            ax = axes_pca_flat[idx]
            diff = pca_densities[j] - pca_densities[i]
            hb_diff = ax.hexbin(
                active_pca[j][:, 0], active_pca[j][:, 1],
                gridsize=gridsize, extent=pca_extent, cmap='PuOr', mincnt=0)
            hb_diff.set_array(diff)
            vmax = max(abs(diff.min()), abs(diff.max()))
            hb_diff.set_clim(-vmax, vmax)
            ax.set_title(
                f'PCA density difference\n({active_labels[j]} − {active_labels[i]})',
                fontsize=14, fontweight='bold')
            colorbar = plt.colorbar(hb_diff, ax=ax, label='Relative Density Difference')
            colorbar.ax.axhline(0, color='black', linewidth=1.5, linestyle='--')
            ax.set_xlim(pca_xlim)
            ax.set_ylim(pca_ylim)
            ax.set_aspect('equal')
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')
        for k in range(idx + 1, len(axes_pca_flat)):
            axes_pca_flat[k].axis('off')
        fig_pca_diff.tight_layout()
        fig_pca_diff.savefig(os.path.join(outdir, "pca_differences.png"))
        plt.close(fig_pca_diff)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=str, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--apix", type=float, default=1.9125)
    args = parser.parse_args()
    run_plotting(args.workdir, args.epoch, args.apix)
