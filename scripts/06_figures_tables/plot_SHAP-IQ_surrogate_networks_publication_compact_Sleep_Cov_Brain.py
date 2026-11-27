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
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
mpl.rcParams['svg.fonttype'] = 'none'   # keep text editable in the svg files
mpl.rcParams['pdf.fonttype'] = 42       # keep text editable in the pdf files

# %%
# Argument parsing
parser = argparse.ArgumentParser(description='''Compact publication panels of the surrogate SHAP-IQ networks (Sleep_Cov_Brain):
    Greifswald (SHIP_Trend) and the external cohorts with validated predictions. Font sizes are the same as in the earlier
    panels; the network (circle, nodes, edge widths) is drawn smaller, so the text is larger relative to the panel.
    Only the saved node / edge tables are read, nothing is recomputed.''')
parser.add_argument('--radius-per-pt', type=float, default=1 / 11, help='''Circle radius in inches per point of label font size
    (default 1/11: 1.00 inch at 11 pt, 0.73 inch at 8 pt). The earlier panels had 2.23 inch (Greifswald) and 2.00 inch (external).''')
parser.add_argument('--output-path', type=str, default=None, help='Output folder (default: models/AutoGluon_no_DK/SHAP-IQ_surrogate_publication_compact).')
parser.add_argument('--show', action='store_true', help='Display figures as well as saving them.')
args = parser.parse_args()
targets = ['Stroop', 'Memory']
print("\nStarting compact publication panels of the surrogate SHAP-IQ networks (Sleep_Cov_Brain).\n")

# %%
code_path = Path(PROJECT_ROOT + '/Code/Out-of-sample_validation')
ship_paths = {t: code_path / f'models/AutoGluon_no_DK/{t}/Sleep_Cov_Brain/SHAP-IQ_surrogate_new' for t in targets}
# external cohorts with validated predictions: folder name → (cohort name in the paper, name in file names)
external_sites = {'Stroop': {'EMC': ('Rotterdam', 'Rotterdam'), 'VETSA': ('San Diego', 'SanDiego'), 'Liege': ('Liège', 'Liege')},
                  'Memory': {'KI': ('Stockholm', 'Stockholm')}}
site_paths = {(t, site): code_path / f'Results/OOCV_SHAP_clustering/{t}/Sleep_Cov_Brain_no_DK/SHAP-IQ_surrogate_new_raw_rules/{site}'
              for t in targets for site in external_sites[t]}
output_path = Path(args.output_path) if args.output_path else code_path / 'models/AutoGluon_no_DK/SHAP-IQ_surrogate_publication_compact'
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
Compact panel geometry.
Text keeps its size in points (as in the earlier panels). Every length of the network is a fraction of the circle
radius, so the whole network shrinks with RADIUS_PER_PT and looks the same as before, only smaller.
Both panel families use the same fractions (those of the earlier Greifswald panels).
"""
FONT_SIZES = {'Greifswald': {'label': 11, 'title': 13},      # earlier Greifswald panels: 11 pt on a 10 inch canvas
              'external':   {'label': 8,  'title': 13}}      # earlier external panels: 8 pt on an 11 inch canvas
R0, R_SCALE = 0.025, 0.08                # node radius = R0 + R_SCALE * strength / node_max (in units of the circle radius)
EDGE_MIN_REL, EDGE_MAX_REL = 0.0125, 0.0997   # edge width / circle radius (2 and 16 pt on the earlier 2.23 inch radius)
NODE_OUTLINE = 0.4                       # pt
LABEL_RADIUS = 1.15                      # labels start just outside the largest nodes
MARGIN_PT = 4                            # white margin around the outermost label
MIN_LABEL_GAP_PT = 1.0                   # neighbouring labels must stay at least this far apart
MIN_LEGEND_GAP_PT = 3.0                  # legends inside a panel must stay at least this far from every label

angles = np.pi / 2 - 2 * np.pi * np.arange(n_groups) / n_groups
xy = np.column_stack([np.cos(angles), np.sin(angles)])

def add_labels(ax, font_size):
    """Feature labels just outside the circle, rotated along the radius and coloured by feature block."""
    texts = []
    for k, name in enumerate(labels_41):
        left = xy[k, 0] < -1e-8
        texts.append(ax.text(*(LABEL_RADIUS * xy[k]), name, rotation=np.degrees(angles[k]) + (180 if left else 0),
                             rotation_mode="anchor", ha="right" if left else "left", va="center",
                             fontsize=font_size, color=BLOCK_COLORS[block_of_group[k]]))
    return texts

def label_polygon(text, renderer):
    """Corners (display pixels) of a rotated label: its unrotated box turned about the anchor point."""
    rotation = text.get_rotation()
    text.set_rotation(0)
    box = text.get_window_extent(renderer)
    text.set_rotation(rotation)
    anchor = text.get_transform().transform(text.get_position())
    corners = np.array([[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]]) - anchor
    a = np.radians(rotation)
    return corners @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + anchor

def polygon_gap(a, b):
    """Separation of two convex polygons along their best separating axis (negative when they overlap)."""
    gap = -np.inf
    for poly in (a, b):
        edges = np.roll(poly, -1, axis=0) - poly
        normals = np.column_stack([edges[:, 1], -edges[:, 0]])
        normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
        pa, pb = a @ normals.T, b @ normals.T
        gap = max(gap, np.max(np.maximum(pb.min(axis=0) - pa.max(axis=0), pa.min(axis=0) - pb.max(axis=0))))
    return gap

def box_polygon(box):
    return np.array([[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]])

def build_geometry(family):
    """
    Canvas of a panel family. The scale is fixed by the font size (radius = RADIUS_PER_PT * label font size), the
    canvas is the box around circle + labels plus a title band, so every panel of a family has the same canvas and
    the same data scale and the panels line up when assembled.
    """
    font, title = FONT_SIZES[family]['label'], FONT_SIZES[family]['title']
    radius = args.radius_per_pt * font                 # inches per unit radius
    half = 10.0                                        # large temporary canvas at the final scale
    fig = plt.figure(figsize=(2 * half, 2 * half))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-half / radius, half / radius); ax.set_ylim(-half / radius, half / radius); ax.axis("off")
    texts = add_labels(ax, font)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    polygons = [label_polygon(t, renderer) / fig.dpi - half for t in texts]          # inches around the circle centre
    plt.close(fig)

    label_gap = min(polygon_gap(polygons[i], polygons[j]) for i in range(n_groups) for j in range(i)) * 72
    if label_gap < MIN_LABEL_GAP_PT:
        raise ValueError(f'{family}: neighbouring labels are {label_gap:.2f} pt apart (< {MIN_LABEL_GAP_PT} pt); increase --radius-per-pt.')
    reach = (1 + R0 + R_SCALE) * radius                # outermost node edge
    corners = np.vstack(polygons + [np.array([[-reach, -reach], [reach, reach]])])
    margin = MARGIN_PT / 72
    left, bottom = -corners.min(axis=0) + margin
    right, top = corners.max(axis=0) + margin
    title_band = 1.9 * title / 72
    geometry = dict(family=family, font=font, title=title, radius=radius, pts_per_unit=radius * 72,
                    left=left, right=right, bottom=bottom, top=top, title_band=title_band,
                    width=left + right, height=bottom + top + title_band, label_gap=label_gap,
                    edge_min_width=EDGE_MIN_REL * radius * 72, edge_max_width=EDGE_MAX_REL * radius * 72)
    print(f"{family}: {font} pt labels, circle radius {radius:.2f} inch, panel {geometry['width']:.2f} x {geometry['height']:.2f} inch; "
          f"closest neighbouring labels {label_gap:.1f} pt apart; node radius {R0 * radius * 72:.1f} to {(R0 + R_SCALE) * radius * 72:.1f} pt; "
          f"edge width {geometry['edge_min_width']:.2f} to {geometry['edge_max_width']:.2f} pt")
    return geometry

GEOMETRY = {family: build_geometry(family) for family in FONT_SIZES}

def save_figure(fig, out):
    """png + svg + pdf with the same canvas (no tight bounding box, so all panels keep their size)."""
    fig.savefig(out, dpi=300)
    for ext in [".svg", ".pdf"]:
        fig.savefig(os.path.splitext(str(out))[0] + ext)
    plt.show() if args.show else None
    plt.close(fig)
    print(f"saved {out} (+ .svg, .pdf)")

def save_legend(fig, out):
    """Legends are cropped tightly; they carry no geometry other than marker sizes and line widths in points."""
    fig.savefig(out, dpi=300, bbox_inches="tight", transparent=True)
    for ext in [".svg", ".pdf"]:
        fig.savefig(os.path.splitext(str(out))[0] + ext, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"saved {out} (+ .svg, .pdf)")

# %%
"""
Load the saved node / edge tables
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

ship_summaries = {t: load_summary(ship_paths[t]) for t in targets}
site_summaries = {key: load_summary(path) for key, path in site_paths.items()}

def top_edges(s2, top_n):
    pairs = sorted([p for p in zip(*np.triu_indices(len(s2), k=1)) if s2[p] > 0], key=lambda p: s2[p])
    return pairs if top_n is None else pairs[-top_n:]

def edge_range(panels):
    drawn = [v["s2"][p] for v in panels for p in top_edges(v["s2"], TOP_N_EDGES)]
    return min(drawn), max(drawn)

# Greifswald: one node scale and one edge scale per target (all participants + clusters) → panels of a target are
# comparable and share their node-size / edge-width legends.
# External cohorts (as in the earlier panels): one node scale per cohort, edge width scaled within each network.
ship_scales = {}
for t in targets:
    edge_min, edge_max = edge_range(ship_summaries[t].values())
    ship_scales[t] = {'node_max': max(np.max(v["s1"]) for v in ship_summaries[t].values()), 'edge_min': edge_min, 'edge_max': edge_max}
    print(f"Greifswald {t}: node_max = {ship_scales[t]['node_max']:.4g} | edge width from {edge_min:.3g} to {edge_max:.3g}")
site_node_max = {key: max(np.max(v["s1"]) for v in summary.values()) for key, summary in site_summaries.items()}

def site_scale(t, site, v):
    """Scales of an external panel: node size on the cohort scale, edge width within this network."""
    edge_min, edge_max = edge_range([v])
    return {'node_max': site_node_max[(t, site)], 'edge_min': edge_min, 'edge_max': edge_max}

# %%
"""
Panels: network and title; external panels also carry their own node-size and edge-width legends
"""
def edge_width(value, scale, geometry):
    # linear between the weakest and strongest drawn edge of the scale, so differences stay visible
    frac = (value - scale['edge_min']) / (scale['edge_max'] - scale['edge_min']) if scale['edge_max'] > scale['edge_min'] else 1.0
    return geometry['edge_min_width'] + (geometry['edge_max_width'] - geometry['edge_min_width']) * np.clip(frac, 0, 1)

def node_handles(scale, geometry):
    # marker diameter in points = node diameter in a panel at the same print scale
    return [Line2D([], [], marker="o", linestyle="None", color="#bbbbbb", markeredgecolor="#666666", markeredgewidth=NODE_OUTLINE,
                   markersize=2 * (R0 + R_SCALE * f) * geometry['pts_per_unit'], label=f"{scale['node_max'] * f:.3g}")
            for f in [0.25, 0.5, 1.0]]

def edge_handles(scale, geometry):
    # line width in points, identical to the panels at the same print scale
    return [Line2D([], [], color="#bbbbbb", linewidth=edge_width(value, scale, geometry), label=f"{value:.3g}")
            for value in np.linspace(scale['edge_min'], scale['edge_max'], 3)]

def draw_network(ax, v, scale, g):
    """
    Circular interaction network of one participant set on an axes that covers the panel canvas of a family.
    Nodes : radius ∝ mean(|main effect|) on the node scale, colour = consistency of main effect.
    Edges : width  ∝ mean(|interaction|) on the edge scale, colour = consistency of interaction.
    """
    s1, r1, s2, r2 = v["s1"], v["r1"], v["s2"], v["r2"]
    drawn = top_edges(s2, TOP_N_EDGES)

    # ── edges (weakest first, so strong edges are on top) ─────────────
    for i, j in drawn:
        ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=CMAP(NORM(r2[i, j])),
                linewidth=edge_width(s2[i, j], scale, g), solid_capstyle="round", zorder=1)

    # ── nodes ─────────────────────────────────────────────────────────
    for k in range(n_groups):
        radius = R0 + R_SCALE * s1[k] / scale['node_max']
        ax.add_patch(Circle(xy[k], radius=radius, facecolor=CMAP(NORM(r1[k])),
                            edgecolor="#666666", linewidth=NODE_OUTLINE, zorder=2))

    # ── labels just outside the circle, coloured by feature block ─────
    texts = add_labels(ax, g['font'])

    ax.set_xlim(-g['left'] / g['radius'], g['right'] / g['radius'])
    ax.set_ylim(-g['bottom'] / g['radius'], g['top'] / g['radius'])
    ax.axis("off")
    return texts, drawn

def add_own_legends(fig, scale, g, x_right, y_top, y_bottom):
    """Edge-width and node-size legends of one panel in its two right corners (positions as figure fractions)."""
    style = dict(frameon=False, fontsize=g['font'], title_fontsize=g['font'], borderpad=0, borderaxespad=0)
    return [fig.legend(handles=edge_handles(scale, g), title="Edge: mean |interaction|", loc="upper right",
                       bbox_to_anchor=(x_right, y_top), handlelength=2.2, **style),
            fig.legend(handles=node_handles(scale, g), title="Node: mean |main effect|", loc="lower right",
                       bbox_to_anchor=(x_right, y_bottom), labelspacing=0.9, handletextpad=0.9, **style)]

def plot_panel(v, scale, geometry, title, out, own_legends=False):
    """
    One panel: network and title.
    own_legends : draw the node-size and edge-width legends of this panel in its two right corners.
    """
    s2 = v["s2"]
    g = geometry
    fig = plt.figure(figsize=(g['width'], g['height']))
    ax = fig.add_axes([0, 0, 1, (g['bottom'] + g['top']) / g['height']])
    texts, drawn = draw_network(ax, v, scale, g)
    fig.text(0.5, 1 - 0.5 * g['title_band'] / g['height'], title, ha="center", va="center", fontsize=g['title'])

    legends = add_own_legends(fig, scale, g, 1 - MARGIN_PT / 72 / g['width'], 1 - g['title_band'] / g['height'],
                              MARGIN_PT / 72 / g['height']) if own_legends else []

    # every label must stay inside the fixed canvas (no tight cropping) and clear of the legends
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    polygons = [label_polygon(t, renderer) for t in texts]
    for text, polygon in zip(texts, polygons):
        if (polygon[:, 0].min() < canvas.x0 or polygon[:, 1].min() < canvas.y0
                or polygon[:, 0].max() > canvas.x1 or polygon[:, 1].max() > canvas.y1):
            raise ValueError(f'Label "{text.get_text()}" is clipped; check build_geometry().')
    for legend in legends:
        box = legend.get_window_extent(renderer)
        gap = min(polygon_gap(box_polygon(box), polygon) for polygon in polygons) * 72 / fig.dpi
        if gap < MIN_LEGEND_GAP_PT or box.x0 < canvas.x0 or box.y0 < canvas.y0 or box.x1 > canvas.x1 or box.y1 > canvas.y1:
            raise ValueError(f'{title}: legend "{legend.get_title().get_text()}" is {gap:.1f} pt from a label or outside the panel.')

    save_figure(fig, out)
    return {'edge_min': float(min(s2[p] for p in drawn)), 'edge_max': float(max(s2[p] for p in drawn)), 'n_edges': len(drawn)}

panel_info = {}
for t in targets:
    # Greifswald
    for grp, v in ship_summaries[t].items():
        if grp == "all":
            title, name = f"All participants (n={v['n']})", "network_all_participants.png"
        else:
            title, name = f"Cluster {grp} (n={v['n']})", f"network_cluster_{grp}.png"
        panel_info[(t, 'Greifswald', grp)] = plot_panel(v, ship_scales[t], GEOMETRY['Greifswald'], title, output_path / t / name)
    # external cohorts
    for site, (cohort, tag) in external_sites[t].items():
        for grp, v in site_summaries[(t, site)].items():
            if grp == "all":
                title, name = f"{cohort} – all participants (n={v['n']})", f"network_{tag}_all_participants.png"
            else:
                title, name = f"{cohort} – cluster {grp} (n={v['n']})", f"network_{tag}_cluster_{grp}.png"
            panel_info[(t, cohort, grp)] = plot_panel(v, site_scale(t, site, v), GEOMETRY['external'], title, output_path / t / name, own_legends=True)

# %%
"""
Legends: shared by all panels of a family (direction-consistency colour bar, label colours) and
per target for Greifswald (node size, edge width; one scale per target).
The external panels carry their node-size and edge-width legends themselves.
"""
def add_colourbar(fig, cax, font):
    """Direction-consistency colour bar (nodes and edges share the fixed [-1, 1] consistency scale)."""
    cbar = fig.colorbar(mpl.cm.ScalarMappable(cmap=CMAP, norm=NORM), cax=cax, orientation="horizontal")
    cbar.set_ticks([-1, 0, 1])
    cbar.set_ticklabels(["−1\nconsistently negative", "0\nmixed", "+1\nconsistently positive"])
    cbar.set_label("Direction consistency  mean(φ) / mean(|φ|)", fontsize=font)
    cbar.ax.tick_params(labelsize=font)
    cbar.ax.xaxis.set_label_position("top")
    return cbar

CBAR_SIZE = (3.36, 0.165)                # colour bar width and height in inches at 11 pt (scaled with the font size)

for family, suffix in [('Greifswald', ''), ('external', '_external')]:
    font = FONT_SIZES[family]['label']
    k = font / 11
    fig = plt.figure(figsize=(4.2 * k, 1.1 * k))
    cax = fig.add_axes([0.1, 0.55, 0.8, 0.15])
    add_colourbar(fig, cax, font)
    save_legend(fig, legend_path / f"legend_direction_consistency{suffix}.png")

    # label colours (feature blocks)
    fig = plt.figure(figsize=(2.2 * k, 1.4 * k))
    fig.legend(handles=[Patch(facecolor=c, label=b) for b, c in BLOCK_COLORS.items()],
               title="Label colour", loc="center", frameon=False, fontsize=font, title_fontsize=font)
    save_legend(fig, legend_path / f"legend_label_colour{suffix}.png")

for t in targets:
    g, font = GEOMETRY['Greifswald'], FONT_SIZES['Greifswald']['label']
    fig = plt.figure(figsize=(1.6, 1.2))
    fig.legend(handles=node_handles(ship_scales[t], g), title="Node: mean |main effect|", loc="center", frameon=False,
               fontsize=font, title_fontsize=font, labelspacing=0.9, handletextpad=0.9)
    save_legend(fig, output_path / t / "legend_node_size.png")

    fig = plt.figure(figsize=(1.6, 1.2))
    fig.legend(handles=edge_handles(ship_scales[t], g), title="Edge: mean |interaction|", loc="center", frameon=False,
               fontsize=font, title_fontsize=font, handlelength=2.2)
    save_legend(fig, output_path / t / "legend_edge_width.png")

# %%
"""
Assembled figures (previews): panels in a grid with the legends.
Main figures: the Greifswald cluster panels of a target (Stroop: one row of three, Memory: 2 x 2) with node size
(top left), edge width (top right), label colours (bottom left) and direction consistency (bottom centre).
Supplementary figures: the external cohort panels, each with its own node-size and edge-width legend (Stroop:
Rotterdam and San Diego in the left column, Liège in the right column, as in the earlier figure; Memory: Stockholm,
2 x 2), with label colours (bottom left) and direction consistency (bottom centre).
Every panel has the same canvas and data scale as its single-panel file. The shared legends are moved outwards until
they are clear of every label, title and panel legend, which makes the figure taller but not wider.
"""
preview_path = output_path / 'previews'
preview_path.mkdir(parents=True, exist_ok=True)
SHARED_LEGEND_GAP_PT = 6                 # shared legends stay at least this far from labels, titles and panel legends

assembled = {}
for t in targets:
    clusters = [grp for grp in ship_summaries[t] if grp != "all"]
    n_cols = {'Stroop': 3, 'Memory': 2}[t]
    assembled[f"{'row' if n_cols == len(clusters) else 'grid'}_layout_Greifswald_{t}"] = dict(
        family='Greifswald', n_cols=n_cols, shared_scale=ship_scales[t],
        panels=[dict(row=i // n_cols, col=i % n_cols, v=ship_summaries[t][grp], scale=ship_scales[t],
                     title=f"Cluster {grp} (n={ship_summaries[t][grp]['n']})") for i, grp in enumerate(clusters)])

def external_panel(t, site, grp, row, col, letter=None):
    v = site_summaries[(t, site)][grp]
    return dict(row=row, col=col, v=v, scale=site_scale(t, site, v), letter=letter,
                title=f"{external_sites[t][site][0]} – cluster {grp} (n={v['n']})")

# Stroop: Rotterdam (a) and San Diego (b) in the left column, Liège (c) in the right column.
# The single Rotterdam participant matched to cluster 2 is not shown (as in the earlier figure).
assembled['grid_layout_external_Stroop'] = dict(family='external', n_cols=2, shared_scale=None, panels=[
    external_panel('Stroop', 'EMC', '1', 0, 0, 'a'), external_panel('Stroop', 'EMC', '3', 1, 0),
    external_panel('Stroop', 'VETSA', '1', 2, 0, 'b'),
    external_panel('Stroop', 'Liege', '1', 0, 1, 'c'), external_panel('Stroop', 'Liege', '2', 1, 1),
    external_panel('Stroop', 'Liege', '3', 2, 1)])
# Memory: the four Stockholm clusters, 2 x 2
assembled['grid_layout_external_Memory'] = dict(family='external', n_cols=2, shared_scale=None, panels=[
    external_panel('Memory', 'KI', grp, i // 2, i % 2)
    for i, grp in enumerate(grp for grp in site_summaries[('Memory', 'KI')] if grp != "all")])

def colourbar_drop(font):
    """Distance (inches) from the bottom of the colour bar to the bottom of its tick labels; fixed by the font size."""
    k = font / 11
    fig = plt.figure(figsize=(6, 2))
    cax = fig.add_axes([0.2, 0.6, k * CBAR_SIZE[0] / 6, k * CBAR_SIZE[1] / 2])
    add_colourbar(fig, cax, font)
    fig.canvas.draw()
    drop = (cax.get_window_extent().y0 - cax.get_tightbbox(fig.canvas.get_renderer()).y0) / fig.dpi
    plt.close(fig)
    return drop

CBAR_DROP = {family: colourbar_drop(sizes['label']) for family, sizes in FONT_SIZES.items()}

def draw_assembled(spec, top_extra=0.0, bottom_extra=0.0):
    """Panels of an assembled figure in their grid cells plus the shared legends; the extra bands are in inches."""
    g = GEOMETRY[spec['family']]
    n_cols, n_rows = spec['n_cols'], 1 + max(p['row'] for p in spec['panels'])
    panel_height = g['bottom'] + g['top']
    cell_height = panel_height + g['title_band']               # one panel with its title, as in the single-panel files
    width, height = n_cols * g['width'], bottom_extra + n_rows * cell_height + top_extra
    margin = MARGIN_PT / 72
    fig = plt.figure(figsize=(width, height))
    axes, texts, fixed = [], [], []          # fixed: titles, panel letters and panel legends (obstacles besides the labels)
    for p in spec['panels']:
        x0, y0 = p['col'] * g['width'], bottom_extra + (n_rows - 1 - p['row']) * cell_height
        ax = fig.add_axes([x0 / width, y0 / height, g['width'] / width, panel_height / height])
        texts += draw_network(ax, p['v'], p['scale'], g)[0]
        y_title = (y0 + panel_height + 0.5 * g['title_band']) / height
        fixed.append(fig.text((x0 + 0.5 * g['width']) / width, y_title, p['title'], ha="center", va="center", fontsize=g['title']))
        if p.get('letter'):
            fixed.append(fig.text((x0 + margin) / width, y_title, p['letter'], ha="left", va="center",
                                  fontsize=g['title'], fontweight="bold"))
        if spec['shared_scale'] is None:     # every panel has its own node and edge scale
            fixed += add_own_legends(fig, p['scale'], g, (x0 + g['width'] - margin) / width,
                                     (y0 + panel_height) / height, (y0 + margin) / height)
        axes.append(ax)

    mx, my = margin / width, margin / height
    style = dict(frameon=False, fontsize=g['font'], title_fontsize=g['font'], borderpad=0, borderaxespad=0)
    top, bottom = {}, {}
    if spec['shared_scale'] is not None:     # one node and one edge scale for all panels
        top['node size'] = fig.legend(handles=node_handles(spec['shared_scale'], g), title="Node: mean |main effect|", loc="upper left",
                                      bbox_to_anchor=(mx, 1 - my), labelspacing=0.9, handletextpad=0.9, **style)
        top['edge width'] = fig.legend(handles=edge_handles(spec['shared_scale'], g), title="Edge: mean |interaction|", loc="upper right",
                                       bbox_to_anchor=(1 - mx, 1 - my), handlelength=2.2, **style)
    bottom['label colour'] = fig.legend(handles=[Patch(facecolor=c, label=b) for b, c in BLOCK_COLORS.items()],
                                        title="Label colour", loc="lower left", bbox_to_anchor=(mx, my), **style)
    # colour bar centred under the panels; its tick labels reach CBAR_DROP below the bar
    k = g['font'] / 11
    cax = fig.add_axes([0.5 - k * CBAR_SIZE[0] / 2 / width, my + CBAR_DROP[spec['family']] / height,
                        k * CBAR_SIZE[0] / width, k * CBAR_SIZE[1] / height])
    add_colourbar(fig, cax, g['font'])

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = {'top': {name: legend.get_window_extent(renderer) for name, legend in top.items()},
             'bottom': {name: legend.get_window_extent(renderer) for name, legend in bottom.items()}}
    boxes['bottom']['direction consistency'] = cax.get_tightbbox(renderer)
    obstacles = [label_polygon(text, renderer) for text in texts] + [box_polygon(item.get_window_extent(renderer)) for item in fixed]
    return fig, axes, boxes, obstacles

def outward_shift(box, obstacles, direction, dpi):
    """Smallest shift (inches) of a legend box up (+1) or down (-1) that keeps it SHARED_LEGEND_GAP_PT clear of all obstacles."""
    polygon, gap, step = box_polygon(box), SHARED_LEGEND_GAP_PT / 72 * dpi, 0.01 * dpi
    for k in range(600):
        if min(polygon_gap(polygon + [0, direction * k * step], obstacle) for obstacle in obstacles) >= gap:
            return k * step / dpi
    raise ValueError('No clear position for a legend within 6 inches.')

assembled_layout = {}
for name, spec in assembled.items():
    # first pass without extra bands: how far must the shared legends move away from the panels?
    fig, axes, boxes, obstacles = draw_assembled(spec)
    top_extra = max([outward_shift(box, obstacles, +1, fig.dpi) for box in boxes['top'].values()], default=0.0)
    bottom_extra = max(outward_shift(box, obstacles, -1, fig.dpi) for box in boxes['bottom'].values())
    plt.close(fig)

    fig, axes, boxes, obstacles = draw_assembled(spec, top_extra, bottom_extra)
    canvas = fig.bbox
    for legend, box in {**boxes['top'], **boxes['bottom']}.items():
        gap = min(polygon_gap(box_polygon(box), obstacle) for obstacle in obstacles) * 72 / fig.dpi
        if gap < SHARED_LEGEND_GAP_PT - 0.01 or box.x0 < canvas.x0 or box.y0 < canvas.y0 or box.x1 > canvas.x1 or box.y1 > canvas.y1:
            raise ValueError(f'{name}: the {legend} legend is {gap:.1f} pt from a label, title or panel legend, or outside the figure.')
    width, height = fig.get_size_inches()
    assembled_layout[name] = {'n_cols': spec['n_cols'], 'figure_inch': [float(width), float(height)],
                              'top_extra_inch': float(top_extra), 'bottom_extra_inch': float(bottom_extra),
                              'panels': [{'title': p['title'], 'row': p['row'], 'col': p['col'],
                                          'box_inch': [float(b.x0 * width), float(b.y0 * height), float(b.x1 * width), float(b.y1 * height)]}
                                         for p, b in zip(spec['panels'], (ax.get_position() for ax in axes))]}
    out = preview_path / f"{name}.png"
    fig.savefig(out, dpi=300)
    fig.savefig(os.path.splitext(str(out))[0] + ".svg")
    plt.show() if args.show else None
    plt.close(fig)
    print(f"saved {out} (+ .svg): {len(axes)} panels in {spec['n_cols']} columns, {width:.2f} x {height:.2f} inch")

# %%
"""
Caption notes and panel geometry
"""
for t in targets:
    g = GEOMETRY['Greifswald']
    lines = [f"{t} – compact surrogate SHAP-IQ networks (Sleep_Cov_Brain, 41 display groups)", "",
             "Same values and encodings as the earlier publication panels; only the network is drawn smaller.",
             f"Greifswald panels: {g['font']} pt labels, circle radius {g['radius']:.2f} inch, canvas {g['width']:.2f} x {g['height']:.2f} inch.",
             f"External panels: {GEOMETRY['external']['font']} pt labels, circle radius {GEOMETRY['external']['radius']:.2f} inch, "
             f"canvas {GEOMETRY['external']['width']:.2f} x {GEOMETRY['external']['height']:.2f} inch.",
             "Colour: direction consistency mean(φ) / mean(|φ|), fixed scale −1 to +1, for nodes and edges.",
             f"Edges: top {TOP_N_EDGES} group pairs by mean |interaction| per panel.", "",
             f"Greifswald: node size on one scale for all panels of this target (largest = {ship_scales[t]['node_max']:.3g}); "
             f"one edge-width scale for all panels, linear from {ship_scales[t]['edge_min']:.3g} (thinnest) to "
             f"{ship_scales[t]['edge_max']:.3g} (thickest). Drawn range per panel:"]
    for (target, cohort, grp), info in panel_info.items():
        if target == t and cohort == 'Greifswald':
            lines.append(f"  {'All participants' if grp == 'all' else 'Cluster ' + grp}: {info['edge_min']:.3g} to {info['edge_max']:.3g}")
    for site, (cohort, tag) in external_sites[t].items():
        lines += ["", f"{cohort}: node size on one scale for all panels of this cohort (largest = {site_node_max[(t, site)]:.3g}); "
                      "edge width scaled within each network. Drawn range per panel:"]
        for grp, v in site_summaries[(t, site)].items():
            info = panel_info[(t, cohort, grp)]
            lines.append(f"  {'All participants' if grp == 'all' else 'Cluster ' + grp} (n={v['n']}): {info['edge_min']:.3g} to {info['edge_max']:.3g}")
    notes = output_path / t / "caption_notes.txt"
    notes.write_text("\n".join(lines) + "\n")
    print(f"saved {notes}")

with open(output_path / 'panel_geometry.json', 'w') as f:
    geometry = {family: {key: (float(value) if isinstance(value, (float, np.floating)) else value) for key, value in g.items()}
                for family, g in GEOMETRY.items()}
    json.dump({**geometry, 'assembled_Greifswald': assembled_layout}, f, indent=2)
print(f"saved {output_path / 'panel_geometry.json'}")

print("\nDone! Compact publication panels and legends.")
print("Current date and time: ", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
