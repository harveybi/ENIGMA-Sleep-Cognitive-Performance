from enigma_sleep_cognition.paths import PROJECT_ROOT, TRAINING_LIB
import os
import sys

# SkopeRules uses sets; keep rule extraction reproducible.
if __name__ == '__main__' and os.environ.get('PYTHONHASHSEED') != '42':
    os.environ['PYTHONHASHSEED'] = '42'
    os.execv(sys.executable, [sys.executable] + sys.argv)

import argparse
import collections
import collections.abc
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# Skope-Rules 1.0.1 still imports collections.Iterable and sklearn.externals.six
import six
collections.Iterable = collections.abc.Iterable
sys.modules['sklearn.externals.six'] = six
from skrules import SkopeRules
from sklearn.cluster import SpectralClustering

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
parser = argparse.ArgumentParser(description='Publication panels of the Sleep_Cov SHAP-IQ networks (Greifswald subgroups and '
                                             'the subgroups transferred to the external cohorts), drawn like the Sleep_Cov_Brain panels.')
parser.add_argument('--show', action='store_true', help='Display figures as well as saving them.')
args = parser.parse_args()
targets = ['Stroop', 'Memory']
feature_comb = 'Sleep_Cov'
print("\nStarting publication panels of the Sleep_Cov SHAP-IQ networks.\n")

# %%
code_path = Path(PROJECT_ROOT + '/Code/Out-of-sample_validation')
data_path = code_path.parents[1] / 'Data'
model_paths = {t: code_path / f'models/AutoGluon/{t}/{feature_comb}' for t in targets}
output_path = code_path / 'models/AutoGluon/SHAP-IQ_publication_Sleep_Cov'
legend_path = output_path / 'shared_legends'
for path in [legend_path] + [output_path / t for t in targets]:
    path.mkdir(parents=True, exist_ok=True)

sys.path.append(TRAINING_LIB)
import utils

# Greifswald subgroups: spectral clustering of the SHAP values, as in new_OOCV_SHAP-cluster_rules_AutoGluon.py
N_CLUSTERS = {'Stroop': 4, 'Memory': 6}
# published cluster sizes and primary rules (Supplementary Tables 5 and 6), numbered from 1 here
SHIP_CLUSTER_SIZES = {'Stroop': [167, 289, 154, 235], 'Memory': [240, 213, 168, 117, 58, 49]}
SHIP_RULES = {
    'Stroop': {
        1: 'Age_at_Scan > 58.136985778808594 and SEX > 1.5',
        2: 'Age_at_Scan <= 57.61029243469238 and SEX <= 1.5',
        3: 'Age_at_Scan > 57.63220977783203 and SEX <= 1.5',
        4: 'Age_at_Scan <= 57.71095848083496 and Age_at_Scan > 25.77534294128418 and SEX > 1.5'},
    'Memory': {
        1: 'Age_at_Scan <= 67.46438598632812 and Age_at_Scan > 47.8821907043457 and SEX > 1.5',
        2: 'Age_at_Scan <= 67.35683059692383 and Age_at_Scan > 47.898630142211914 and SEX <= 1.5',
        3: 'PSG_Sleep_Eff > 0.6085000038146973 and Depression_score <= 39.541587829589844 and Age_at_Scan <= 47.89725875854492 and SEX <= 1.5',
        4: 'PSG_Sleep_Eff > 0.6769999861717224 and Depression_score <= 20.0191593170166 and Age_at_Scan <= 47.846574783325195 and SEX > 1.5',
        5: 'PSG_Sleep_Dur > 3.270833373069763 and Age_at_Scan > 67.41096115112305 and SEX <= 1.5',
        6: 'PSG_Sleep_Dur > 5.150000095367432 and Depression_score <= 11.86975908279419 and Age_at_Scan > 67.40822219848633 and SEX > 1.5'},
}

# external cohorts with satisfactory validation (Methods): SHAP-IQ was only interpreted there
SITES = {'Stroop': ['Liege', 'VETSA'], 'Memory': ['KI']}
SITE_LABEL = {'SHIP': 'Greifswald', 'Liege': 'Liège', 'VETSA': 'San Diego', 'KI': 'Stockholm'}
site_files = {
    'SHIP': {'filename': 'SHIP_Trend_dataset_renamed.csv', 'dropna': ['Stroop_Test', 'Memory_Test'],
             'shap': 'explanation_train_set_train.pkl', 'ivs': 'ivs_SHIP_SHIP.pkl'},
    'Liege': {'filename': 'Liege_dataset_renamed_target_cleaned.csv', 'dropna': ['Stroop_Test', 'Memory_Test'],
              'shap': 'explanation_train_set_test_Liege.pkl', 'ivs': 'ivs_SHIP_Liege.pkl'},
    'VETSA': {'filename': 'VETSA_dataset_renamed_target_cleaned.csv',
              'dropna': ['Stroop_Test', 'Memory_Digit_Test', 'Memory_Letter_Test'], 'no_PSG': True,
              'shap': 'explanation_train_set_test_VETSA.pkl', 'ivs': 'ivs_SHIP_VETSA.pkl'},
    'KI': {'filename': 'KI_dataset_renamed_target_cleaned.csv', 'dropna': ['Memory_Test'],
           'shap': 'explanation_train_set_test_KI.pkl', 'ivs': 'ivs_SHIP_KI.pkl'},
}

# %%
"""
Display groups (one feature each), label names and colours (same as the Sleep_Cov_Brain panels)
"""
with open(code_path / 'feature_lists.pkl', 'rb') as f:
    feature_lists = pickle.load(f)
Sleep, Cov = feature_lists[0], feature_lists[1]
X = Sleep + Cov
group_names = X
block_of_group = ['Sleep'] * 4 + ['Demographics & depression'] * 4
n_groups = len(group_names)
if group_names[4] != 'Depression_score' or n_groups != 8:
    raise ValueError('Expected the 4 sleep features, the depressive score and 3 demographic features.')

CMAP = mpl.colormaps["RdBu_r"]                    # blue → white → red
NORM = mpl.colors.Normalize(vmin=-1, vmax=1)      # consistency is always in [-1, 1]

# label colours: sleep and demographics (+ depressive score), as in the Sleep_Cov_Brain panels
BLOCK_COLORS = {'Sleep': '#1B7837', 'Demographics & depression': '#B35806'}

TOP_N_EDGES = None if n_groups <= 30 else 20   # 8 features: all 28 pairs are drawn

def display_label(name):
    """Feature names as in the SHAP summary figures."""
    labels = {
        'PSG_Sleep_Dur': 'PSG Sleep Duration', 'PSG_Sleep_Eff': 'PSG Sleep Efficiency',
        'Self_Sleep_Dur': 'Self Sleep Duration', 'Self_Sleep_Eff': 'Self Sleep Efficiency',
        'Depression_score': 'Depressive score', 'Age_at_Scan': 'Age', 'SEX': 'SEX', 'BMI': 'BMI'
    }
    return labels[name]

labels_8 = [display_label(name) for name in group_names]

# %%
"""
Fixed panel geometry (same values as the Sleep_Cov_Brain panels): every panel has the same canvas and data scale,
so panels line up when assembled and the separate node-size legend matches the drawn nodes at the same print scale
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
    for k, name in enumerate(labels_8):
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
Data, SHAP and SHAP-IQ of each cohort (same filtering and unit conversion as the Sleep_Cov model input)
"""
def load_cohort(target, site):
    config = site_files[site]
    df = pd.read_csv(data_path / config['filename']).dropna(subset=config['dropna']).reset_index(drop=True)
    if config.get('no_PSG'):
        df['PSG_Sleep_Dur'] = float('nan')
        df['PSG_Sleep_Eff'] = float('nan')
    df = utils.convert_units(df, ['PSG_Sleep_Dur', 'Self_Sleep_Dur'], ['PSG_Sleep_Eff', 'Self_Sleep_Eff'])
    values = df[X].astype('float64')                 # SEX keeps its coding (1 = male, 2 = female) for the rules
    with open(model_paths[target] / 'SHAP' / config['shap'], 'rb') as f:
        explanation = pickle.load(f)
    with open(model_paths[target] / 'shapiq' / config['ivs'], 'rb') as f:
        ivs = pickle.load(f)
    if list(explanation.feature_names) != X or not np.allclose(np.asarray(explanation.data, dtype=float),
                                                               values.to_numpy(), equal_nan=True):
        raise ValueError(f'{target} {site}: input differs from the data stored in the SHAP explanation.')
    if len(ivs) != len(values) or any(iv.index != 'k-SII' or iv.max_order != 2 or iv.n_players != n_groups for iv in ivs):
        raise ValueError(f'{target} {site}: SHAP-IQ values are not order-2 k-SII for every participant.')

    # first-order (main effect) and pairwise k-SII values per participant
    node = np.array([iv.get_n_order_values(1) for iv in ivs])
    edge = np.array([iv.get_n_order_values(2) for iv in ivs])
    iu = np.triu_indices(n_groups, k=1)
    total = np.array([iv.baseline_value for iv in ivs]) + node.sum(axis=1) + edge[:, iu[0], iu[1]].sum(axis=1)
    prediction = np.asarray(explanation.base_values, dtype=float).ravel() + explanation.values.sum(axis=1)
    if np.abs(total - prediction).max() > 1e-3:
        raise ValueError(f'{target} {site}: SHAP-IQ values do not add up to the predictions of the SHAP explanation '
                         '(participant order differs).')
    print(f"{target} {SITE_LABEL[site]}: {len(values)} participants; SHAP-IQ checked against the SHAP predictions "
          f"(max difference {np.abs(total - prediction).max():.1e}).")
    sub_id = df['Sub_ID'].astype(str).to_numpy() if 'Sub_ID' in df.columns else np.arange(len(df)).astype(str)
    return {'values': values, 'shap': explanation.values, 'node': node, 'edge': edge, 'Sub_ID': sub_id}

# %%
"""
Greifswald subgroups and their primary rules (reproduced and checked against Supplementary Tables 5 and 6),
then rule transfer: a participant belongs to subgroup k if exactly one primary rule matches
"""
def ship_subgroups(target, ship):
    spec = SpectralClustering(n_clusters=N_CLUSTERS[target], affinity="nearest_neighbors", n_neighbors=15,
                              assign_labels="kmeans", random_state=42)
    labels = spec.fit(ship['shap']).labels_ + 1      # clusters numbered from 1 (were 0..k-1 in the earlier version)
    sizes = np.bincount(labels, minlength=N_CLUSTERS[target] + 1)[1:].tolist()
    if sizes != SHIP_CLUSTER_SIZES[target]:
        raise ValueError(f'{target}: Greifswald cluster sizes {sizes} differ from the published {SHIP_CLUSTER_SIZES[target]}.')
    rules = {}
    for cl in range(1, N_CLUSTERS[target] + 1):
        sr = SkopeRules(feature_names=X, n_estimators=30, recall_min=0.30, max_depth=4, max_depth_duplication=6,
                        max_samples=0.80, max_features=None, random_state=42).fit(ship['values'], (labels == cl).astype(int))
        rules[cl] = sr.rules_[0][0]
    if rules != SHIP_RULES[target]:
        raise ValueError(f'{target}: re-learned rules differ from the published rules:\n{rules}')
    print(f"{target}: Greifswald clusters {sizes} and primary rules reproduced.")
    return labels, rules

def assign_rules(cohort, rules):
    hits = np.column_stack([cohort['values'].eval(rule.replace(' and ', ' & ')).to_numpy() for rule in rules.values()])
    n_matched = hits.sum(axis=1)
    clusters = np.array(list(rules))
    assigned = np.where(n_matched == 1, clusters[hits.argmax(axis=1)], 0)
    status = np.where(n_matched == 0, 'unassigned', np.where(n_matched == 1, 'unique', 'ambiguous'))
    members = pd.DataFrame({'Sub_ID': cohort['Sub_ID'], 'row_index': np.arange(len(assigned)), 'n_rules_matched': n_matched,
                            'assignment_status': status, 'assigned_cluster': assigned})
    for c, cl in enumerate(clusters):
        members[f'cluster_{cl}_rule_match'] = hits[:, c]
    return members

# %%
"""
Node and edge summaries per participant set: strength = mean |φ|, consistency = mean(φ) / mean(|φ|)
"""
def strength_consistency(values):
    strength = np.abs(values).mean(axis=0)
    signed   = values.mean(axis=0)
    consistency = np.divide(signed, strength,
                            out=np.zeros_like(signed), where=strength > 0)
    return strength, signed, consistency

summaries, counts = {}, []
for t in targets:
    ship = load_cohort(t, 'SHIP')
    labels, rules = ship_subgroups(t, ship)
    pd.DataFrame({'Sub_ID': ship['Sub_ID'], 'row_index': np.arange(len(labels)), 'cluster': labels}).to_csv(
        output_path / t / 'members_SHIP.csv', index=False)
    sets = {('SHIP', 'all'): np.arange(len(labels))}
    sets.update({('SHIP', str(cl)): np.where(labels == cl)[0] for cl in rules})
    cohorts = {'SHIP': ship}
    for site in SITES[t]:
        cohorts[site] = load_cohort(t, site)
        members = assign_rules(cohorts[site], rules)
        members.to_csv(output_path / t / f'members_{site}.csv', index=False)
        for cl in rules:
            idx = np.where(members['assigned_cluster'] == cl)[0]
            if len(idx):
                sets[(site, str(cl))] = idx
        status = members['assignment_status'].value_counts()
        counts += [{'target': t, 'cohort': SITE_LABEL[site], 'group': f'cluster_{cl}', 'rule': rule,
                    'n': int((members['assigned_cluster'] == cl).sum())} for cl, rule in rules.items()]
        counts += [{'target': t, 'cohort': SITE_LABEL[site], 'group': s, 'n': int(status.get(s, 0))}
                   for s in ['unassigned', 'ambiguous']]
        print(f"{t} {SITE_LABEL[site]}: " + ", ".join(f"C{cl} n={int((members['assigned_cluster'] == cl).sum())}" for cl in rules)
              + f", unassigned n={int(status.get('unassigned', 0))}, ambiguous n={int(status.get('ambiguous', 0))}")
    counts += [{'target': t, 'cohort': 'Greifswald', 'group': f'cluster_{cl}', 'rule': rule,
                'n': int((labels == cl).sum())} for cl, rule in rules.items()]

    summaries[t] = {}
    rows_1, rows_2 = [], []
    iu = np.triu_indices(n_groups, k=1)
    for (site, grp), idx in sets.items():
        s1, m1, r1 = strength_consistency(cohorts[site]['node'][idx])
        s2, m2, r2 = strength_consistency(cohorts[site]['edge'][idx])
        summaries[t][(site, grp)] = dict(s1=s1, r1=r1, s2=s2, r2=r2, n=len(idx))
        for i, name in enumerate(group_names):
            rows_1.append(dict(cohort=SITE_LABEL[site], group=grp, n=len(idx), player=name, block=block_of_group[i],
                               strength=s1[i], signed_mean=m1[i], consistency=r1[i]))
        for i, j in zip(*iu):
            rows_2.append(dict(cohort=SITE_LABEL[site], group=grp, n=len(idx), player_i=group_names[i], player_j=group_names[j],
                               strength=s2[i, j], signed_mean=m2[i, j], consistency=r2[i, j]))
    pd.DataFrame(rows_1).to_csv(output_path / t / 'network_values_nodes.csv', index=False)
    pd.DataFrame(rows_2).to_csv(output_path / t / 'network_values_edges.csv', index=False)
    print(f"saved {output_path / t / 'network_values_nodes.csv'} (+ edges)")
pd.DataFrame(counts).to_csv(output_path / 'subgroup_counts.csv', index=False)
print(f"saved {output_path / 'subgroup_counts.csv'}")

def top_edges(s2, top_n):
    pairs = sorted([p for p in zip(*np.triu_indices(len(s2), k=1)) if s2[p] > 0], key=lambda p: s2[p])
    return pairs if top_n is None else pairs[-top_n:]

# one node scale and one edge scale per target (Greifswald and external panels) → all panels of a target are
# comparable and their node-size / edge-width legends are shared within the target figure
scales = {}
for t in targets:
    drawn = [v["s2"][p] for v in summaries[t].values() for p in top_edges(v["s2"], TOP_N_EDGES)]
    scales[t] = {'node_max': max(np.max(v["s1"]) for v in summaries[t].values()),
                 'edge_min': min(drawn), 'edge_max': max(drawn)}
    print(f"{t}: node_max = {scales[t]['node_max']:.4g} | edge width from {scales[t]['edge_min']:.3g} to {scales[t]['edge_max']:.3g}")

# %%
"""
Panels: network and title (legends are drawn separately)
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
    for (site, grp), v in summaries[t].items():
        if site == 'SHIP':
            title = f"All participants (n={v['n']})" if grp == "all" else f"Cluster {grp} (n={v['n']})"
            name = "network_all_participants.png" if grp == "all" else f"network_cluster_{grp}.png"
        else:
            title = f"{SITE_LABEL[site]} – Cluster {grp} (n={v['n']})"
            name = f"network_{SITE_LABEL[site].replace('è', 'e').replace(' ', '')}_cluster_{grp}.png"
        panel_info[(t, site, grp)] = plot_panel(v["s1"], v["r1"], v["s2"], v["r2"], scales[t], title,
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
fig = plt.figure(figsize=(2.2, 1.0))
fig.legend(handles=[Patch(facecolor=c, label=b) for b, c in BLOCK_COLORS.items()],
           title="Label colour", loc="center", frameon=False, fontsize=FONT_SIZE, title_fontsize=FONT_SIZE)
save_legend(fig, legend_path / "legend_label_colour.png")

# %%
"""
Caption notes
"""
counts_table = pd.DataFrame(counts)
for t in targets:
    lines = [f"{t} – SHAP-IQ networks of the AutoGluon model trained with sleep and demographic features (Sleep_Cov)", "",
             "Exact pairwise Shapley interactions (k-SII, order 2) of the AutoGluon model; background = full Greifswald cohort.",
             "Node size: mean |main effect| (first-order k-SII), one scale for all panels of this target "
             f"(largest = {scales[t]['node_max']:.3g}).",
             "Colour: direction consistency mean(φ) / mean(|φ|), fixed scale −1 to +1, for nodes and edges.",
             f"Edges: all {n_groups * (n_groups - 1) // 2} feature pairs; one width scale for all panels of this target, "
             f"linear from {scales[t]['edge_min']:.3g} (thinnest) to {scales[t]['edge_max']:.3g} (thickest). Drawn range per panel:"]
    for (target, site, grp), info in panel_info.items():
        if target == t:
            name = 'All participants' if grp == 'all' else f'Cluster {grp}'
            lines.append(f"  {SITE_LABEL[site]} – {name} (n={summaries[t][(site, grp)]['n']}): "
                         f"{info['edge_min']:.3g} to {info['edge_max']:.3g}")
    lines.append(f"Clusters: spectral clustering of the Greifswald SHAP values (k = {N_CLUSTERS[t]}), numbered 1–{N_CLUSTERS[t]} "
                 f"(0–{N_CLUSTERS[t] - 1} in the earlier version).")
    for site in SITES[t]:
        c = counts_table[(counts_table['target'] == t) & (counts_table['cohort'] == SITE_LABEL[site])].set_index('group')['n']
        lines.append(f"{SITE_LABEL[site]}: participants assigned when exactly one Greifswald primary rule matched "
                     f"(unassigned n = {c['unassigned']}, ambiguous n = {c['ambiguous']}); clusters without participants are not drawn.")
    notes = output_path / t / "caption_notes.txt"
    notes.write_text("\n".join(lines) + "\n")
    print(f"saved {notes}")

print("\nDone! Publication panels and shared legends (Sleep_Cov).")
print("Current date and time: ", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
