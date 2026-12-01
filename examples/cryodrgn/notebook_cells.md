# cryoDRGN notebook cells for shared-space analysis

These paste-in cells complement the command-line examples in this folder. Run them in a cryoDRGN analysis notebook after loading a dataframe `df` with `UMAP1` and `UMAP2` columns. Keep `df.index` aligned to the zero-based particle order used when the combined input was built. The interactive widgets require Jupyter, Plotly FigureWidget support, and `ipywidgets`.

## 1. Label particles by input dataset

Update the inclusive ranges to match the generated `*_particle_index_ranges.txt`. For two equal-sized example datasets:

```python
# Run after loading the combined analysis dataframe into df.
index_ranges = [
    (0, 155482, 'ATP', 0),
    (155483, 310965, 'MTs-apo', 1),
]

def get_dataset_code(idx):
    for start, end, label, code in index_ranges:
        if start <= idx <= end:
            return code
    return -1

def get_dataset_label(idx):
    for start, end, label, code in index_ranges:
        if start <= idx <= end:
            return label
    return 'unknown'

df['dataset'] = df.index.map(get_dataset_code)
df['dataset_label'] = df.index.map(get_dataset_label)
```

The ranges are inclusive and should cover each combined particle index exactly once. Update them for every combined model; do not reuse the example counts without checking the range file.

## 2. Select conformational clusters interactively

The following cell creates a density heatmap, lets you draw polygon clusters, and snaps later clusters to already selected vertices. It prints a `raw_clusters` coordinate dictionary. Set custom axis bounds and density clipping in the configuration near the top of the cell, before running it.

```python
### Interactive UMAP cluster selection with persistent vertex snapping
###
### Workflow:
###   1. Click points to define Cluster 1.
###   2. "Remove Last Point" / "Clear Current Cluster" as needed.
###   3. Click "Complete Cluster".
###   4. Cluster is stored and shaded.
###   5. Its vertices become permanent snap points.
###   6. Continue clicking to define Cluster 2, etc.
###   7. Final `raw_clusters` dictionary is automatically generated and
###      can be used directly in the downstream cluster-processing cell.

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio

from ipywidgets import VBox, HBox, Button, Output
from IPython.display import display

pio.renderers.default = "notebook_connected"


# ==========================================================
# CONFIGURATION
# ==========================================================

GRID_RES = 300

# Maximum distance from an existing stored vertex for snapping.
# This is expressed as a fraction of the smaller UMAP axis range.
SNAP_DISTANCE_FRACTION = 0.015

FIG_WIDTH = 1000
FIG_HEIGHT = 1000


# ==========================================================
# USER-DEFINED BOUNDS & DENSITY CLIPPING
# ==========================================================

CUSTOM_X_MIN = None
CUSTOM_X_MAX = None
CUSTOM_Y_MIN = None
CUSTOM_Y_MAX = None

# Custom density cap to prevent high-density spikes from flattening the color scale
CUSTOM_Z_MAX = None 
COLOR_PERCENTILE_CLIP = 98.0  # Clips the color scale at this percentile if CUSTOM_Z_MAX is None


# ==========================================================
# 1. GET UMAP COORDINATES & SET BOUNDS
# ==========================================================

umap_coords = df[['UMAP1', 'UMAP2']].values.astype(float)

# Determine X Bounds
if CUSTOM_X_MIN is not None and CUSTOM_X_MAX is not None:
    x_min, x_max = float(CUSTOM_X_MIN), float(CUSTOM_X_MAX)
else:
    x_range = umap_coords[:, 0].max() - umap_coords[:, 0].min()
    x_padding = x_range * 0.10
    x_min = umap_coords[:, 0].min() - x_padding
    x_max = umap_coords[:, 0].max() + x_padding

# Determine Y Bounds
if CUSTOM_Y_MIN is not None and CUSTOM_Y_MAX is not None:
    y_min, y_max = float(CUSTOM_Y_MIN), float(CUSTOM_Y_MAX)
else:
    y_range = umap_coords[:, 1].max() - umap_coords[:, 1].min()
    y_padding = y_range * 0.10
    y_min = umap_coords[:, 1].min() - y_padding
    y_max = umap_coords[:, 1].max() + y_padding

snap_distance = (
    min(x_max - x_min, y_max - y_min)
    * SNAP_DISTANCE_FRACTION
)


# ==========================================================
# 2. DUMMY GRID
# ==========================================================

grid_x, grid_y = np.meshgrid(
    np.linspace(x_min, x_max, GRID_RES),
    np.linspace(y_min, y_max, GRID_RES)
)

grid_x_flat = grid_x.ravel()
grid_y_flat = grid_y.ravel()


# ==========================================================
# 3. DENSITY BACKGROUND (HEXBIN / HISTOGRAM PREPARATION)
# ==========================================================

hist, xedges, yedges = np.histogram2d(
    umap_coords[:, 0],
    umap_coords[:, 1],
    bins=[
        np.linspace(x_min, x_max, 301),
        np.linspace(y_min, y_max, 301)
    ]
)

xcenters = 0.5 * (xedges[:-1] + xedges[1:])
ycenters = 0.5 * (yedges[:-1] + yedges[1:])

# Determine dynamic saturated color upper bound (zmax)
if CUSTOM_Z_MAX is not None:
    z_max_val = float(CUSTOM_Z_MAX)
elif COLOR_PERCENTILE_CLIP is not None:
    z_max_val = float(np.percentile(hist, COLOR_PERCENTILE_CLIP))
else:
    z_max_val = float(hist.max())


# ==========================================================
# 4. TRACES
# ==========================================================

heatmap = go.Heatmap(
    x=xcenters,
    y=ycenters,
    z=hist.T,
    colorscale='Blues',
    zmin=0,
    zmax=z_max_val,  # Values above this will saturate at dark blue
    showscale=True,
    opacity=1.0,
    hoverinfo='skip',
    name='Density'
)


# Invisible grid used for clicking
dummy_scatter = go.Scattergl(
    x=grid_x_flat,
    y=grid_y_flat,
    mode='markers',
    marker=dict(
        size=5,
        opacity=0
    ),
    hoverinfo='none',
    name='Snapping Grid'
)


# Current, unfinished polygon
path_trace = go.Scatter(
    x=[],
    y=[],
    mode='lines+markers',
    line=dict(
        color='yellow',
        width=3
    ),
    marker=dict(
        size=8,
        color='orange'
    ),
    hoverinfo='none',
    name='Current Cluster'
)


# ==========================================================
# 5. FIGURE
# ==========================================================

figw = go.FigureWidget(
    data=[
        heatmap,
        dummy_scatter,
        path_trace
    ],
    layout=go.Layout(
        width=FIG_WIDTH,
        height=FIG_HEIGHT,

        xaxis=dict(
            title='UMAP1',
            range=[x_min, x_max]
        ),

        yaxis=dict(
            title='UMAP2',
            range=[y_min, y_max],
            scaleanchor='x',
            scaleratio=1
        ),

        hovermode='closest',

        title=(
            'Cluster 1: click to define vertices '
            '(snaps to completed-cluster vertices)'
        )
    )
)


# ==========================================================
# 6. STATE
# ==========================================================

verts = []
stored_clusters = {}
stored_vertices = []

palette = [
    '#e41a1c',
    '#377eb8',
    '#4daf4a',
    '#984ea3',
    '#ff7f00',
    '#a65628',
    '#f781bf',
    '#17becf',
    '#bcbd22',
    '#7f7f7f',
    '#1f77b4',
    '#2ca02c'
]


# ==========================================================
# 7. RAW_CLUSTERS OUTPUT
# ==========================================================

raw_clusters = {}


# ==========================================================
# 8. HELPER FUNCTIONS
# ==========================================================

def cluster_colour(cluster_number):
    hex_colour = palette[
        (cluster_number - 1) % len(palette)
    ].lstrip('#')

    r = int(hex_colour[0:2], 16)
    g = int(hex_colour[2:4], 16)
    b = int(hex_colour[4:6], 16)

    return f'rgba({r},{g},{b},0.28)'


def cluster_line_colour(cluster_number):
    return palette[
        (cluster_number - 1) % len(palette)
    ]


def update_path_display():
    with figw.batch_update():
        figw.data[2].x = [v[0] for v in verts]
        figw.data[2].y = [v[1] for v in verts]


def snap_to_stored_vertex(x, y):
    if not stored_vertices:
        return x, y, False

    stored_array = np.asarray(stored_vertices, dtype=float)

    distances = np.sqrt(
        (stored_array[:, 0] - x) ** 2
        + (stored_array[:, 1] - y) ** 2
    )

    nearest_index = np.argmin(distances)
    nearest_distance = distances[nearest_index]

    if nearest_distance <= snap_distance:
        snapped_vertex = stored_array[nearest_index]
        return (
            float(snapped_vertex[0]),
            float(snapped_vertex[1]),
            True
        )

    return x, y, False


def add_cluster_shape(cluster_number, vertices):
    colour = cluster_colour(cluster_number)
    line_colour = cluster_line_colour(cluster_number)

    path_string = (
        f'M {vertices[0,0]},{vertices[0,1]} '
        + ' '.join(
            f'L {x},{y}'
            for x, y in vertices[1:]
        )
        + ' Z'
    )

    new_shape = dict(
        type='path',
        path=path_string,
        fillcolor=colour,
        line=dict(
            color=line_colour,
            width=2
        ),
        layer='above'
    )

    existing_shapes = list(figw.layout.shapes)
    existing_shapes.append(new_shape)
    figw.layout.shapes = tuple(existing_shapes)


def update_title():
    next_cluster = len(stored_clusters) + 1
    figw.layout.title = (
        f'Cluster {next_cluster}: '
        f'click to define vertices '
        f'(snap distance = {snap_distance:.3f})'
    )


def print_current_status():
    with out:
        out.clear_output(wait=True)

        print("=" * 72)
        print("UMAP CLUSTER SELECTOR")
        print("=" * 72)

        print(f"\nCompleted clusters: {len(stored_clusters)}")
        print(f"Stored shared vertices: {len(stored_vertices)}")
        print(f"Snap distance: {snap_distance:.4f} UMAP units")
        print(f"Color scale max threshold (zmax): {z_max_val:.2f}")

        print(
            f"\nCurrent cluster "
            f"(Cluster {len(stored_clusters) + 1}): "
            f"{len(verts)} vertices"
        )

        if verts:
            print("\nCurrent vertices:")
            for i, (x, y) in enumerate(verts, start=1):
                print(f"   {i:3d}: [{x:.4f}, {y:.4f}]")

        print("\n" + "-" * 72)

        if stored_clusters:
            print("COMPLETED CLUSTERS:")
            for name, coordinates in stored_clusters.items():
                n_vertices = len(coordinates) - 1
                print(f"   {name}: {n_vertices} vertices")

        print("=" * 72)


def print_raw_clusters_code():
    print("\n")
    print("# ==========================================================")
    print("# SELECTED CLUSTER COORDINATES")
    print("# ==========================================================")
    print()
    print("raw_clusters = {")

    for name, coords in raw_clusters.items():
        print(f'    "{name}": np.array([')
        for x, y in coords:
            print(f"        [{x:.4f}, {y:.4f}],")
        print("    ]),")

    print("}")


# ==========================================================
# 9. CLICK HANDLER
# ==========================================================

def handle_click(trace, points, selector):
    global verts

    if not points.point_inds:
        return

    i = points.point_inds[0]
    clicked_x = float(trace.x[i])
    clicked_y = float(trace.y[i])

    snapped_x, snapped_y, snapped = snap_to_stored_vertex(
        clicked_x,
        clicked_y
    )

    new_vertex = [snapped_x, snapped_y]

    if verts:
        last_vertex = np.asarray(verts[-1], dtype=float)
        if np.allclose(last_vertex, new_vertex, atol=1e-10):
            return

    verts.append(new_vertex)

    if snapped:
        with out:
            out.clear_output(wait=True)
            print(
                f"SNAPPED to existing vertex: "
                f"[{snapped_x:.4f}, {snapped_y:.4f}]"
            )
        print_current_status()

    update_path_display()


# ==========================================================
# 10. REMOVE LAST POINT
# ==========================================================

def remove_last_vertex(b):
    global verts

    if verts:
        removed = verts.pop()
        print(f"Removed vertex: [{removed[0]:.4f}, {removed[1]:.4f}]")
    else:
        print("No current vertices to remove.")

    update_path_display()
    print_current_status()


# ==========================================================
# 11. CLEAR CURRENT CLUSTER
# ==========================================================

def clear_current_cluster(b):
    global verts
    verts = []
    update_path_display()
    print_current_status()


# ==========================================================
# 12. COMPLETE CURRENT CLUSTER
# ==========================================================

def complete_cluster(b):
    global verts
    global stored_clusters
    global stored_vertices
    global raw_clusters

    if len(verts) < 3:
        with out:
            out.clear_output(wait=True)
            print(
                "Cannot complete cluster: "
                "at least 3 vertices are required."
            )
        return

    cluster_number = len(stored_clusters) + 1
    cluster_name = f"cluster{cluster_number}"

    closed_vertices = np.asarray(verts + [verts[0]], dtype=float)

    stored_clusters[cluster_name] = closed_vertices.copy()

    for vertex in closed_vertices[:-1]:
        vertex_tuple = (float(vertex[0]), float(vertex[1]))
        already_present = any(
            np.allclose(
                np.asarray(vertex_tuple),
                np.asarray(existing),
                atol=1e-10
            )
            for existing in stored_vertices
        )
        if not already_present:
            stored_vertices.append(vertex_tuple)

    raw_clusters[cluster_name] = closed_vertices.copy()

    add_cluster_shape(cluster_number, closed_vertices)

    verts = []

    update_path_display()
    update_title()

    with out:
        out.clear_output(wait=True)
        print(
            f"Completed {cluster_name} "
            f"with {len(closed_vertices) - 1} vertices."
        )
        print(
            f"{len(stored_vertices)} total unique "
            f"stored vertices are now available for snapping."
        )
        print(f"\nNext cluster: Cluster {len(stored_clusters) + 1}")
        print("\n" + "-" * 72)
        print_raw_clusters_code()


# ==========================================================
# 13. BUTTONS
# ==========================================================

clear_button = Button(
    description='Clear Current Cluster',
    button_style='warning'
)

undo_button = Button(
    description='Remove Last Point',
    button_style='danger'
)

complete_button = Button(
    description='Complete Cluster',
    button_style='success'
)


# ==========================================================
# 14. BIND EVENTS & DISPLAY
# ==========================================================

figw.data[1].on_click(handle_click)
clear_button.on_click(clear_current_cluster)
undo_button.on_click(remove_last_vertex)
complete_button.on_click(complete_cluster)

out = Output()
print_current_status()

display(
    VBox([
        figw,
        HBox([
            undo_button,
            clear_button,
            complete_button
        ]),
        out
    ])
)


# Set CUSTOM_X_MIN/MAX, CUSTOM_Y_MIN/MAX, CUSTOM_Z_MAX, and
# COLOR_PERCENTILE_CLIP in the configuration section above before running.
```

## 3. Convert selected polygons into particle indices

Run this cell after the cluster selector has created `raw_clusters`. It maps each polygon to the combined particle indices inside that region and reports counts by condition when `dataset_label` is available.

```python
from matplotlib.path import Path

umap_xy = df[['UMAP1', 'UMAP2']].to_numpy(dtype=float)
combined_indices = df.index.to_numpy(dtype=int)
cluster_indices = {}

for cluster_name, polygon in raw_clusters.items():
    inside = Path(np.asarray(polygon, dtype=float)).contains_points(umap_xy)
    selected = combined_indices[inside]
    cluster_indices[cluster_name] = selected.tolist()
    print(f'{cluster_name}: {len(selected):,} particles')

    if 'dataset_label' in df.columns:
        counts = df.loc[inside, 'dataset_label'].value_counts().sort_index()
        print(counts.to_string())

# Example: use the selected global particle indices in downstream analysis.
cluster1_indices = cluster_indices.get('cluster1', [])
```

These are global, zero-based particle indices in the combined input order. A point exactly on a polygon edge can be treated as inside or outside depending on Matplotlib's point-in-polygon boundary rules.

## 4. Select a path through the UMAP and generate particle indices

Click at least two points in sequence, set the number of intermediate points, then click **Compute Path Indices**. The generated indices identify the nearest observed particles along the path and can be transferred to the notebook's volume-generation cell (`vol_ind`).

```python
### Interactive path selection with path trace visualization (FIXED) ###

import numpy as np
import plotly.graph_objects as go
from ipywidgets import IntText, BoundedIntText, HBox, VBox, Button, Output, Layout, Label
from IPython.display import display

# --- Data Setup ---
umap_coords = df[['UMAP1', 'UMAP2']].values
all_indices = df.index.values
current_click_count = 0

# --- UI Components ---
n_inputs = 500
idx_widgets = [
    IntText(value=-1, layout=Layout(width='100px', margin='0 4px 0 0'))
    for _ in range(n_inputs)
]

nsteps_widget = BoundedIntText(
    description='Intermediates:', value=100, min=0, max=1000,
    layout=Layout(width='180px', margin='0 18px 0 0')
)

run_button = Button(description='Compute Path Indices', button_style='success', layout=Layout(width='200px'))
reset_button = Button(description='Clear Path', button_style='warning', layout=Layout(width='120px'))
toggle_path_button = Button(description='Toggle Path', button_style='info', layout=Layout(width='120px'))
out = Output()

# --- Density background with 10% padding ---
nbins_x = 200
nbins_y = 200

x = umap_coords[:, 0]
y = umap_coords[:, 1]

# Calculate 10% padding
x_range = x.max() - x.min()
y_range = y.max() - y.min()
x_padding = x_range * 0.1
y_padding = y_range * 0.1

x_min_pad = x.min() - x_padding
x_max_pad = x.max() + x_padding
y_min_pad = y.min() - y_padding
y_max_pad = y.max() + y_padding

# Compute 2D histogram
hist, xedges, yedges = np.histogram2d(
    x, y, 
    bins=[np.linspace(x_min_pad, x_max_pad, nbins_x + 1), 
          np.linspace(y_min_pad, y_max_pad, nbins_y + 1)]
)

xcenters = 0.5 * (xedges[:-1] + xedges[1:])
ycenters = 0.5 * (yedges[:-1] + yedges[1:])

# Create traces
heatmap = go.Heatmap(
    x=xcenters, y=ycenters, z=hist.T,
    colorscale='Blues', 
    colorbar=dict(title='Count'),
    showscale=True, 
    opacity=1.0, 
    hoverinfo='skip'
)

scatter = go.Scattergl(
    x=x, y=y,
    mode="markers",
    marker=dict(size=1, opacity=0.01, color='red'),
    hoverinfo='text',
    text=[f"Index: {i}" for i in all_indices],
    name='Particles'
)

# Path trace (index 2)
path_trace = go.Scatter(
    x=[], y=[], 
    mode='lines+markers',
    line=dict(color='yellow', width=2),
    marker=dict(size=5, color='orange'),
    name='Path',
    hoverinfo='text+name'
)

# --- Figure ---
figw = go.FigureWidget(
    data=[heatmap, scatter, path_trace],
    layout=go.Layout(
        width=1000, height=800,
        xaxis=dict(title="UMAP1", range=[x_min_pad, x_max_pad]),
        yaxis=dict(title="UMAP2", range=[y_min_pad, y_max_pad], scaleanchor="x", scaleratio=1),
        hovermode="closest",
        title="Click points to build path (yellow line shows current path)"
    )
)

# --- Path visualization state ---
show_path = True

def update_path_display():
    """Update path trace based on current widget values - FIXED VERSION"""
    input_values = [int(w.value) for w in idx_widgets if int(w.value) >= 0]
    if len(input_values) < 2:
        figw.data[2].x = []
        figw.data[2].y = []
    else:
        path_x = []
        path_y = []
        for idx in input_values:
            coords = get_umap_for_index(idx)
            path_x.append(coords[0])
            path_y.append(coords[1])
        figw.data[2].x = path_x
        figw.data[2].y = path_y
    # Force display update
    figw.layout = figw.layout

def handle_click(trace, points, selector):
    global current_click_count
    if not points.point_inds:
        return
    
    idx_clicked = int(all_indices[points.point_inds[0]])
    
    if current_click_count < n_inputs:
        idx_widgets[current_click_count].value = idx_clicked
        current_click_count += 1
        update_path_display()  # This now works
    else:
        with out:
            print("Max 500 points reached. Use 'Clear Path' to start over.")

def toggle_path(b):
    """Toggle path visibility"""
    global show_path
    show_path = not show_path
    figw.data[2].visible = show_path
    b.description = 'Hide Path' if show_path else 'Show Path'

def get_umap_for_index(idx):
    row_pos = np.where(all_indices == idx)[0][0]
    return umap_coords[row_pos]

def find_closest_index(target_xy):
    d2 = np.sum((umap_coords - target_xy)**2, axis=1)
    pos = np.argmin(d2)
    return int(all_indices[pos])

def on_run_clicked(b):
    with out:
        out.clear_output()
        input_values = [int(w.value) for w in idx_widgets if int(w.value) >= 0]
        if len(input_values) < 2:
            print("Please click at least two points on the plot first.")
            return
        
        n_intermediate = int(nsteps_widget.value)
        path_points = np.array([get_umap_for_index(idx) for idx in input_values])
        
        seg_vecs = path_points[1:] - path_points[:-1]
        seg_lens = np.linalg.norm(seg_vecs, axis=1)
        total_len = float(seg_lens.sum())
        
        t_values = np.linspace(0, total_len, n_intermediate + len(input_values))
        cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        
        unique_indices = []
        seen = set()
        
        for ti in t_values:
            seg_idx = np.searchsorted(cum, ti) - 1
            seg_idx = max(0, min(seg_idx, len(seg_vecs)-1))
            alpha = 0.0 if seg_lens[seg_idx] == 0 else (ti - cum[seg_idx]) / seg_lens[seg_idx]
            pt = path_points[seg_idx] + alpha * seg_vecs[seg_idx]
            
            idx = find_closest_index(pt)
            if idx not in seen:
                seen.add(idx)
                unique_indices.append(idx)
        
        print("Generated indices (copy/paste into vol_ind):")
        print(",".join(str(i) for i in unique_indices))

def on_reset_clicked(b):
    global current_click_count
    current_click_count = 0
    for w in idx_widgets:
        w.value = -1
    out.clear_output()
    update_path_display()  # Clear path visualization

# --- Event Binding ---
figw.data[1].on_click(handle_click)  # scatter is index 1
run_button.on_click(on_run_clicked)
reset_button.on_click(on_reset_clicked)
toggle_path_button.on_click(toggle_path)

# --- Display ---
display(
    VBox([
        figw,
        Label("Indices Selected via Click:"),
        HBox(idx_widgets, layout=Layout(flex_flow='row wrap', padding="0 0 10px 0")),
        HBox([nsteps_widget, run_button, reset_button, toggle_path_button]),
        out
    ])
)
```

## 5. Save a sequence of global-index UMAP frames

Replace the sample `vol_ind` list with the indices from the previous cell. This version plots the full combined embedding as a density background and writes one PNG per selected particle.

```python
### UMAP trajectory .png frames with hexbin density background (selected indices) ###

import os
import warnings
import matplotlib.pyplot as plt
import numpy as np

# Add your selected indices here
vol_ind = [
    326329, 241704, 98114, 48943, 59841, 111578, 171576, 86353, 101094,
    68966, 74279, 92353, 31157, 67485, 23649, 30012, 5245, 42239, 41042,
    41728, 202603, 6004, 308740, 330175, 160721, 143542, 188441, 252275,
    250376, 230044, 309693, 317103, 318609, 174721, 174766, 161462,
    209027, 322310, 178412, 125844, 160303, 228300, 207814, 222736,
    247288, 277532, 80842, 238409, 194663, 45489, 252049, 233833, 90663,
    22707
]
print(vol_ind)

# Check that the required columns exist
required_cols = {"UMAP1", "UMAP2"}
missing_cols = required_cols - set(df.columns)
if missing_cols:
    raise ValueError(f"df is missing required columns: {sorted(missing_cols)}")

# Reindex in the exact order given by vol_ind, while preserving only valid rows
path_df = df.reindex(vol_ind)[["UMAP1", "UMAP2"]].dropna()
if len(path_df) < len(vol_ind):
    missing = [i for i in vol_ind if i not in df.index]
    warnings.warn(f"{len(missing)} indices were not found in df and were skipped: {missing[:10]}")

path_coords = path_df.values

# All selected coordinates as black dots
all_selected_coords = path_coords.copy()

# Background UMAP coordinates for hexbin and axis limits
umap = df[["UMAP1", "UMAP2"]].dropna().values
x_range = umap[:, 0].max() - umap[:, 0].min()
y_range = umap[:, 1].max() - umap[:, 1].min()
x_padding = x_range * 0.1 if x_range > 0 else 1.0
y_padding = y_range * 0.1 if y_range > 0 else 1.0
xlim = (umap[:, 0].min() - x_padding, umap[:, 0].max() + x_padding)
ylim = (umap[:, 1].min() - y_padding, umap[:, 1].max() + y_padding)

# Output folder
output_dir = "hexbin_umap_frames_selected_indices"
os.makedirs(output_dir, exist_ok=True)

# Build a single base figure and update it for each frame
fig, ax = plt.subplots(figsize=(8, 8), dpi=100)

hexbin = ax.hexbin(
    df["UMAP1"],
    df["UMAP2"],
    gridsize=100,
    cmap="Blues",
    mincnt=1,
    alpha=0.8,
    zorder=1,
)
plt.colorbar(hexbin, ax=ax, label="Count", fraction=0.023, pad=0.02)

ax.scatter(
    all_selected_coords[:, 0],
    all_selected_coords[:, 1],
    c="black",
    s=7,
    zorder=3,
    label="Selected Indices",
    edgecolors="white",
    linewidth=0.5,
)

ax.set_xlabel("UMAP1")
ax.set_ylabel("UMAP2")
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.set_aspect("equal")

highlight, = ax.plot(
    [], [],
    "ro",
    markersize=15,
    markeredgecolor="red",
    markeredgewidth=2,
    zorder=5,
)

# Save each frame as a PNG
for i, (x, y) in enumerate(path_coords):
    highlight.set_data([x], [y])

    frame_path = os.path.join(output_dir, f"frame_{i:04d}.png")
    fig.savefig(frame_path, dpi=150, bbox_inches="tight")

plt.close(fig)

print(f"Saved {len(path_coords)} PNG frames to: {output_dir}")
```

## 6. Plot frames within one dataset

Select a dataset and create a local, zero-based dataframe before converting combined indices to dataset-local indices:

```python
# Select a dataset by the numeric code in index_ranges.
selected_dataset_code = 1
start, end, selected_dataset_label, _ = next(
    row for row in index_ranges if row[3] == selected_dataset_code
)

# Preserve the combined index in a column, then use a local zero-based row index.
df_ds = df.loc[(df.index >= start) & (df.index <= end)].copy()
df_ds.insert(0, 'global_particle_index', df_ds.index.to_numpy())
df_ds.reset_index(drop=True, inplace=True)

global_to_local = {
    int(global_idx): local_idx
    for local_idx, global_idx in enumerate(df_ds['global_particle_index'])
}
# `vol_ind` contains global combined indices from path selection.
vol_ind_ds = [global_to_local[idx] for idx in vol_ind if idx in global_to_local]
print(f'{selected_dataset_label}: {len(vol_ind_ds)} selected particles in range {start}–{end}')
```

The next cell uses the dataset-specific frame approach. It expects the selection and conversion cell above to have run. The resulting PNG sequence can be assembled into an animation and paired with a ChimeraX volume-series trajectory.

```python
### UMAP trajectory .png frames with hexbin density background (dataset-specific) ###

import os
import matplotlib.pyplot as plt
import numpy as np

# If you want this cell self-contained, repeat the same selection here:
# selected_dataset_code = 1
# start, end, selected_dataset_label, _ = next(r for r in index_ranges if r[3] == selected_dataset_code)
# df_ds = df.loc[(df.index >= start) & (df.index <= end), ['UMAP1', 'UMAP2']].copy()

# 1. One-way path only (no out-and-back)
path_coords = df_ds.loc[vol_ind_ds, ['UMAP1', 'UMAP2']].values

# Get coordinates for all selected indices (to plot as black dots)
all_selected_coords = df_ds.loc[vol_ind_ds, ['UMAP1', 'UMAP2']].values

# 2. Calculate padding (10% like your hexbin plots)
umap = df_ds[['UMAP1', 'UMAP2']].values
x_range = umap[:, 0].max() - umap[:, 0].min()
y_range = umap[:, 1].max() - umap[:, 1].min()
x_padding = x_range * 0.1
y_padding = y_range * 0.1
xlim = (umap[:, 0].min() - x_padding, umap[:, 0].max() + x_padding)
ylim = (umap[:, 1].min() - y_padding, umap[:, 1].max() + y_padding)

# 3. Output folder
output_dir = f"hexbin_umap_frames_{selected_dataset_label}"
os.makedirs(output_dir, exist_ok=True)

# 4. Build a single base figure and update it for each frame
fig, ax = plt.subplots(figsize=(8, 8), dpi=100)

hexbin = ax.hexbin(
    df_ds['UMAP1'], df_ds['UMAP2'],
    gridsize=100, cmap='Blues',
    mincnt=1, alpha=0.8, zorder=1
)
plt.colorbar(hexbin, ax=ax, label='Count', fraction=0.023, pad=0.02)

ax.scatter(
    all_selected_coords[:, 0], all_selected_coords[:, 1],
    c='black', s=7, zorder=3, label='Selected Indices',
    edgecolors='white', linewidth=0.5
)

ax.set_xlabel("UMAP1")
ax.set_ylabel("UMAP2")
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.set_aspect('equal')

highlight, = ax.plot(
    [], [], 'ro', markersize=15,
    markeredgecolor='red', markeredgewidth=2, zorder=5
)

# 5. Save each frame as a PNG
for i, (x, y) in enumerate(path_coords):
    highlight.set_data([x], [y])

    frame_path = os.path.join(output_dir, f"frame_{i:04d}.png")
    fig.savefig(frame_path, dpi=150, bbox_inches='tight')

plt.close(fig)

print(f"Saved {len(path_coords)} PNG frames to: {output_dir}")
```
