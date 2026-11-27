from enigma_sleep_cognition.paths import PROJECT_ROOT
import os
import sys

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

import matplotlib as mpl
if '--show' not in sys.argv:
    mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch
from matplotlib.lines import Line2D
import seaborn as sns

import warnings
# Ignore FutureWarning in the whole script
warnings.filterwarnings("ignore", category=FutureWarning)

sns.set_context("paper")
# Tell Matplotlib: “Whenever I ask for sans-serif, try Arial first”
mpl.rcParams['font.family']      = 'sans-serif'
mpl.rcParams['font.sans-serif']  = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
mpl.rcParams['svg.fonttype']     = 'none'   # keep text editable in the svg files

# %%
# Argument parsing
parser = argparse.ArgumentParser(description='Publication panels of the SHIP_Trend surrogate SHAP-IQ networks (Stroop and Memory) with shared legends drawn separately.')
parser.add_argument('--show', action='store_true', help='Display figures as well as saving them.')
args = parser.parse_args()
targets = ['Stroop', 'Memory']
print("\nStarting publication panels of the SHIP_Trend surrogate SHAP-IQ networks (Sleep_Cov_Brain).\n")

# %%
code_path = Path(PROJECT_ROOT + '/Code/Out-of-sample_validation')
ship_paths = {t: code_path / f'models/AutoGluon_no_DK/{t}/Sleep_Cov_Brain/SHAP-IQ_surrogate_new' for t in targets}
output_path = code_path / 'models/AutoGluon_no_DK/SHAP-IQ_surrogate_publication_SHIP'
legend_path = output_path / 'shared_legends'
for path in [legend_path] + [output_path / t for t in targets]:
    path.mkdir(parents=True, exist_ok=True)

# %%
"""
Display groups (same order as the saved tables), label names and colours
"""
Sleep = ['PSG_Sleep_Dur', 'PSG_Sleep_Eff', 'Self_Sleep_Dur', 'Self_Sleep_Eff', 'Depression_score']
Cov = ['Age_at_Scan', 'SEX', 'BMI']
networks = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']
bilateral_structures = [
    'Lateral-Ventricle', 'Inf-Lat-Vent', 'Cerebellum-White-Matter',
    'Cerebellum-Cortex', 'Thalamus', 'Caudate', 'Putamen', 'Pallidum',
    'Hippocampus', 'Amygdala', 'Accumbens-area', 'VentralDC', 'vessel'
]
midline_structures = ['3rd-Ventricle', '4th-Ventricle', 'Brain-Stem', 'CSF', '5th-Ventricle']
group_names = (Sleep + Cov + [f'{net}_thickness' for net in networks] + [f'{net}_area' for net in networks]
               + bilateral_structures + ['Corpus-callosum'] + midline_structures)
block_of_group = (['Sleep'] * 4 + ['Demographics & depression'] * 4 + ['Brain: CT'] * 7 + ['Brain: SA'] * 7
                  + ['Brain: Subcortical'] * 19)
n_groups = len(group_names)

CMAP = mpl.colormaps["RdBu_r"]                    # blue → white → red
NORM = mpl.colors.Normalize(vmin=-1, vmax=1)      # consistency is always in [-1, 1]

# label colours: sleep and demographics (+ depressive score) separately; brain parts in one colour family (purples)
BLOCK_COLORS = {'Sleep': '#1B7837', 'Demographics & depression': '#B35806',
                'Brain: CT': '#3F007D', 'Brain: SA': '#6A51A3', 'Brain: Subcortical': '#9E7BC4'}

TOP_N_EDGES = None if n_groups <= 30 else 20   # keep large feature sets readable (as in the Sleep_Cov script)

def display_label(name):
    """Feature names as in the SHAP summary figures; full Yeo-7 network names; (vol) for ASEG volumes."""
    labels = {
        'PSG_Sleep_Dur': 'PSG Sleep Duration', 'PSG_Sleep_Eff': 'PSG Sleep Efficiency',
        'Self_Sleep_Dur': 'Self Sleep Duration', 'Self_Sleep_Eff': 'Self Sleep Efficiency',
        'Depression_score': 'Depressive score', 'Age_at_Scan': 'Age', 'SEX': 'SEX', 'BMI': 'BMI'
    }
    network_names = {
        'Vis': 'Visual network', 'SomMot': 'Somatomotor network', 'DorsAttn': 'Dorsal attention network',
        'SalVentAttn': 'Salience/ventral attention network', 'Limbic': 'Limbic network',
        'Cont': 'Control network', 'Default': 'Default mode network'
    }
    volume_names = {
        'Cerebellum-White-Matter': 'Cerebellum white matter', 'Cerebellum-Cortex': 'Cerebellum cortex',
        'Inf-Lat-Vent': 'Inferior lateral ventricle', 'Lateral-Ventricle': 'Lateral ventricle',
        'Accumbens-area': 'Accumbens', 'Corpus-callosum': 'Corpus callosum', 'vessel': 'Vessel',
        'VentralDC': 'Ventral DC', 'Brain-Stem': 'Brain stem',
        '3rd-Ventricle': '3rd ventricle', '4th-Ventricle': '4th ventricle', '5th-Ventricle': '5th ventricle'
    }
    if name in labels:
        return labels[name]
    for measure, tag in [('_thickness', 'CT'), ('_area', 'SA')]:
        if name.endswith(measure):
            return f"{network_names[name[:-len(measure)]]} ({tag})"
    return f"{volume_names.get(name, name)} (vol)"

labels_41 = [display_label(name) for name in group_names]

# %%
"""
Fixed panel geometry: every panel has the same canvas and data scale, so panels line up when assembled
and the separate node-size legend matches the drawn nodes at the same print scale
"""
PANEL_SIZE = 10.0                        # inches (square canvas, no tight cropping)
AX_RECT = [0.02, 0.02, 0.96, 0.90]       # axes position in the panel (left, bottom, width, height); title above
FONT_SIZE = 11                           # one font size for feature labels and all legends
TITLE_SIZE = FONT_SIZE + 2               # panel titles slightly larger
R0, R_SCALE = 0.025, 0.08                # node radius = R0 + R_SCALE * strength / node_max (largest nodes do not overlap)
EDGE_MIN_WIDTH, EDGE_MAX_WIDTH = 2.0, 16
LABEL_RADIUS = 1.15                      # labels start just outside the largest nodes

angles = np.pi / 2 - 2 * np.pi * np.arange(n_groups) / n_groups
xy = np.column_stack([np.cos(angles), np.sin(angles)])

def add_labels(ax):
    """Feature labels just outside the circle, rotated along the radius and coloured by feature block."""
    texts = []
    for k, name in enumerate(labels_41):
        left = xy[k, 0] < -1e-8
        texts.append(ax.text(*(LABEL_RADIUS * xy[k]), name, rotation=np.degrees(angles[k]) + (180 if left else 0),
                             rotation_mode="anchor", ha="right" if left else "left", va="center",
                             fontsize=FONT_SIZE, color=BLOCK_COLORS[block_of_group[k]]))
    return texts

def fit_limits(n_iter=8, margin=0.01):
    """Axis limits that let circle + labels fill the axes (same for every panel, so all scales stay comparable)."""
    ax_w, ax_h = AX_RECT[2] * PANEL_SIZE, AX_RECT[3] * PANEL_SIZE
    limits = (-2.6, 2.6, -2.6 * ax_h / ax_w, 2.6 * ax_h / ax_w)
    reach = 1 + R0 + R_SCALE                                   # outermost node edge
    for _ in range(n_iter):
        fig = plt.figure(figsize=(PANEL_SIZE, PANEL_SIZE))
        ax = fig.add_axes(AX_RECT)
        ax.set_xlim(*limits[:2]); ax.set_ylim(*limits[2:]); ax.axis("off")
        texts = add_labels(ax)
        fig.canvas.draw()
        to_data = ax.transData.inverted()
        corners = np.vstack([to_data.transform(t.get_window_extent().get_points()) for t in texts]
                            + [np.array([[-reach, -reach], [reach, reach]])])
        plt.close(fig)
        x0, y0 = corners.min(axis=0)
        x1, y1 = corners.max(axis=0)
        width = max(x1 - x0, (y1 - y0) * ax_w / ax_h) * (1 + 2 * margin)   # keep the axes aspect (equal data scale)
        height = width * ax_h / ax_w
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        limits = (cx - width / 2, cx + width / 2, cy - height / 2, cy + height / 2)
    return limits

LIMITS = fit_limits()
# points per data unit inside a panel (equal data scale in x and y)
pts_per_unit = AX_RECT[2] * PANEL_SIZE * 72 / (LIMITS[1] - LIMITS[0])
print(f"Fitted panel limits: x {LIMITS[0]:.2f}..{LIMITS[1]:.2f}, y {LIMITS[2]:.2f}..{LIMITS[3]:.2f} "
      f"({pts_per_unit / 72:.2f} inch per unit radius)")

def save_figure(fig, out):
    """png + svg with the same canvas (no tight bounding box, so all panels keep their size)."""
    fig.savefig(out, dpi=300)
    fig.savefig(os.path.splitext(str(out))[0] + ".svg")
    plt.show() if args.show else None
    plt.close(fig)
    print(f"saved {out} (+ .svg)")

def save_legend(fig, out):
    """Legends are cropped tightly; they carry no geometry other than marker sizes in points."""
    fig.savefig(out, dpi=300, bbox_inches="tight", transparent=True)
    fig.savefig(os.path.splitext(str(out))[0] + ".svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"saved {out} (+ .svg)")

# %%
"""
Load the saved node / edge tables of both targets
"""
def load_summary(folder):
    """Node and edge strength / consistency per participant set from the saved tables."""
    nodes = pd.read_csv(folder / 'network_values_nodes.csv', dtype={'group': str})
    edges = pd.read_csv(folder / 'network_values_edges.csv', dtype={'group': str})
    index = {name: i for i, name in enumerate(group_names)}
    summary = {}
    for grp, n_grp in nodes.groupby('group', sort=False):
        if n_grp['player'].tolist() != group_names:
            raise ValueError(f'{folder}: node order differs from the display groups.')
        e_grp = edges[edges['group'] == grp]
        s2, r2 = np.zeros((n_groups, n_groups)), np.zeros((n_groups, n_groups))
        i, j = e_grp['player_i'].map(index).to_numpy(), e_grp['player_j'].map(index).to_numpy()
        s2[i, j] = s2[j, i] = e_grp['strength'].to_numpy()
        r2[i, j] = r2[j, i] = e_grp['consistency'].to_numpy()
        summary[grp] = dict(s1=n_grp['strength'].to_numpy(), r1=n_grp['consistency'].to_numpy(),
                            s2=s2, r2=r2, n=int(n_grp['n'].iloc[0]))
    return summary

summaries = {t: load_summary(ship_paths[t]) for t in targets}
fidelity = {}
for t in targets:
    with open(ship_paths[t] / 'fidelity.json') as f:
        fidelity[t] = json.load(f)

def top_edges(s2, top_n):
    pairs = sorted([p for p in zip(*np.triu_indices(len(s2), k=1)) if s2[p] > 0], key=lambda p: s2[p])
    return pairs if top_n is None else pairs[-top_n:]

# one node scale and one edge scale per target (all participants + clusters) → panels of a target are comparable
# and their node-size / edge-width legends are shared within the target figure
scales = {}
for t in targets:
    drawn = [v["s2"][p] for v in summaries[t].values() for p in top_edges(v["s2"], TOP_N_EDGES)]
    scales[t] = {'node_max': max(np.max(v["s1"]) for v in summaries[t].values()),
                 'edge_min': min(drawn), 'edge_max': max(drawn)}
    print(f"{t}: node_max = {scales[t]['node_max']:.4g} | edge width from {scales[t]['edge_min']:.3g} to {scales[t]['edge_max']:.3g}")

# %%
"""
Panels: network, title and the panel-specific edge-width legend
"""
def edge_width(value, scale):
    # linear between the target's weakest and strongest drawn edge (all its panels), so differences stay visible
    frac = (value - scale['edge_min']) / (scale['edge_max'] - scale['edge_min']) if scale['edge_max'] > scale['edge_min'] else 1.0
    return EDGE_MIN_WIDTH + (EDGE_MAX_WIDTH - EDGE_MIN_WIDTH) * np.clip(frac, 0, 1)

def plot_panel(s1, r1, s2, r2, scale, title, out, top_n_edges=None):
    """
    Circular interaction network for one participant set (legends are drawn separately).
    Nodes : radius ∝ mean(|main effect|) on the target's node scale, colour = consistency of main effect.
    Edges : width  ∝ mean(|interaction|) on the target's edge scale, colour = consistency of interaction.
    """
    drawn = top_edges(s2, top_n_edges)
    fig = plt.figure(figsize=(PANEL_SIZE, PANEL_SIZE))
    ax = fig.add_axes(AX_RECT)

    # ── edges (weakest first, so strong edges are on top) ─────────────
    for i, j in drawn:
        ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=CMAP(NORM(r2[i, j])),
                linewidth=edge_width(s2[i, j], scale), solid_capstyle="round", zorder=1)

    # ── nodes ─────────────────────────────────────────────────────────
    for k in range(n_groups):
        radius = R0 + R_SCALE * s1[k] / scale['node_max']
        ax.add_patch(Circle(xy[k], radius=radius, facecolor=CMAP(NORM(r1[k])),
                            edgecolor="#666666", linewidth=0.6, zorder=2))

    # ── labels just outside the circle, coloured by feature block ─────
    add_labels(ax)

    ax.set_xlim(*LIMITS[:2]); ax.set_ylim(*LIMITS[2:])
    ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle(title, fontsize=TITLE_SIZE, y=0.975)

    # every label must stay inside the fixed canvas (no tight cropping)
    fig.canvas.draw()
    canvas = fig.bbox
    for text in ax.texts:
        box = text.get_window_extent()
        if box.x0 < canvas.x0 or box.y0 < canvas.y0 or box.x1 > canvas.x1 or box.y1 > canvas.y1:
            raise ValueError(f'Label "{text.get_text()}" is clipped; check fit_limits().')

    save_figure(fig, out)
    return {'edge_min': float(min(s2[p] for p in drawn)), 'edge_max': float(max(s2[p] for p in drawn)), 'n_edges': len(drawn)}

panel_info = {}
for t in targets:
    for grp, v in summaries[t].items():
        if grp == "all":
            title, name = f"All participants (n={v['n']})", "network_all_participants.png"
        else:
            title, name = f"Cluster {grp} (n={v['n']})", f"network_cluster_{grp}.png"
        panel_info[(t, grp)] = plot_panel(v["s1"], v["r1"], v["s2"], v["r2"], scales[t], title,
                                          output_path / t / name, top_n_edges=TOP_N_EDGES)

# %%
"""
Legends: shared by both targets (direction-consistency colour bar, label colours) and
per target (node size, edge width; one scale per target)
"""
# colour bar (nodes and edges share the fixed [-1, 1] consistency scale)
fig = plt.figure(figsize=(5.0, 1.1))
cax = fig.add_axes([0.1, 0.55, 0.8, 0.15])
cbar = fig.colorbar(mpl.cm.ScalarMappable(cmap=CMAP, norm=NORM), cax=cax, orientation="horizontal")
cbar.set_ticks([-1, 0, 1])
cbar.set_ticklabels(["−1\nconsistently negative", "0\nmixed", "+1\nconsistently positive"])
cbar.set_label("Direction consistency  mean(φ) / mean(|φ|)", fontsize=FONT_SIZE)
cbar.ax.tick_params(labelsize=FONT_SIZE)
cbar.ax.xaxis.set_label_position("top")
save_legend(fig, legend_path / "legend_direction_consistency.png")

for t in targets:
    # node size (marker diameter in points = node diameter in a panel at the same print scale)
    fig = plt.figure(figsize=(1.6, 1.8))
    node_handles = [Line2D([], [], marker="o", linestyle="None", color="#bbbbbb", markeredgecolor="#666666",
                           markersize=2 * (R0 + R_SCALE * f) * pts_per_unit, label=f"{scales[t]['node_max'] * f:.3g}")
                    for f in [0.25, 0.5, 1.0]]
    fig.legend(handles=node_handles, title="Node: mean |main effect|", loc="center", frameon=False,
               fontsize=FONT_SIZE, title_fontsize=FONT_SIZE, labelspacing=2.2, borderpad=1.2, handletextpad=1.8)
    save_legend(fig, output_path / t / "legend_node_size.png")

    # edge width (line width in points, identical to the panels at the same print scale)
    fig = plt.figure(figsize=(1.6, 1.2))
    edge_handles = [Line2D([], [], color="#bbbbbb", linewidth=edge_width(value, scales[t]), label=f"{value:.3g}")
                    for value in np.linspace(scales[t]['edge_min'], scales[t]['edge_max'], 3)]
    fig.legend(handles=edge_handles, title="Edge: mean |interaction|", loc="center", frameon=False,
               fontsize=FONT_SIZE, title_fontsize=FONT_SIZE, handlelength=3)
    save_legend(fig, output_path / t / "legend_edge_width.png")

# label colours (feature blocks)
fig = plt.figure(figsize=(2.2, 1.4))
fig.legend(handles=[Patch(facecolor=c, label=b) for b, c in BLOCK_COLORS.items()],
           title="Label colour", loc="center", frameon=False, fontsize=FONT_SIZE, title_fontsize=FONT_SIZE)
save_legend(fig, legend_path / "legend_label_colour.png")

# %%
"""
Caption notes (the information previously printed under each figure)
"""
for t in targets:
    lines = [f"{t} – SHIP_Trend surrogate SHAP-IQ networks (Sleep_Cov_Brain, 41 display groups)", "",
             f"Exact TreeSHAP interaction values of an XGBoost surrogate distilled from AutoGluon "
             f"(out-of-fold R² = {fidelity[t]['oof_r2']:.2f}; in-sample R² = {fidelity[t]['in_sample_r2']:.2f}; "
             f"SHAP importance Spearman ρ = {fidelity[t]['shap_importance_spearman']:.2f}).",
             "Node size: mean |main effect| (main effect + interactions within the group), one scale for all panels of "
             f"this target (largest = {scales[t]['node_max']:.3g}).",
             "Colour: direction consistency mean(φ) / mean(|φ|), fixed scale −1 to +1, for nodes and edges.",
             f"Edges: top {TOP_N_EDGES} group pairs by mean |interaction| per panel; one width scale for all panels of this "
             f"target, linear from {scales[t]['edge_min']:.3g} (thinnest) to {scales[t]['edge_max']:.3g} (thickest). "
             "Drawn range per panel:"]
    for (target, grp), info in panel_info.items():
        if target == t:
            lines.append(f"  {'All participants' if grp == 'all' else 'Cluster ' + grp}: "
                         f"{info['edge_min']:.3g} to {info['edge_max']:.3g}")
    lines.append("Brain groups: values summed over parcels (Yeo-7 network × cortical thickness (CT) / surface area (SA); "
                 "ASEG structures (vol)).")
    lines.append("Clusters: Spectral clustering of ordinary SHAP values (spectral_umap_844_20260924).")
    notes = output_path / t / "caption_notes.txt"
    notes.write_text("\n".join(lines) + "\n")
    print(f"saved {notes}")

print("\nDone! Publication panels and shared legends.")
print("Current date and time: ", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
