from enigma_sleep_cognition.paths import PROJECT_ROOT
import os
import sys

import argparse
import json
import re
import time
import numpy as np
import pandas as pd
import pickle
import xgboost as xgb
from pathlib import Path
from datetime import datetime
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
from autogluon.tabular import TabularPredictor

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
parser = argparse.ArgumentParser(description='Apply the SHIP XGBoost surrogate of AutoGluon (Sleep_Cov_Brain) to the external sites.')
parser.add_argument('target', type=str, choices=['Stroop', 'Memory'], help='''Name of the target to be predicted.
    Available targets are:
    - Stroop: Stroop_Test
    - Memory: Memory_Test
''')
parser.add_argument('--stage', choices=['fidelity', 'interactions'], default='fidelity', help='''
    - fidelity: all sites of the target; surrogate vs AutoGluon predictions and SHAP (cheap, run locally).
    - interactions: one site (--site); exact TreeSHAP interaction values, grouped networks (HTCondor).
''')
parser.add_argument('--site', type=str, default=None, help='Site for --stage interactions.')
parser.add_argument('--rule-space', choices=['raw', 'shap'], default='raw', help='''
    - raw: subgroups from the SHIP rules on the original input features (spectral_umap_844_20260924_raw_rules).
    - shap: subgroups from the SHAP-contribution rules (spectral_umap_844_20260924).
''')
parser.add_argument('--n-cpus', type=int, default=2, help='CPUs to use (set to request_cpus on HTCondor; the login node allows 2).')
parser.add_argument('--show', action='store_true', help='Display figures as well as saving them.')

args = parser.parse_args()
target = args.target
feature_comb = 'Sleep_Cov_Brain'
print(f"\nStarting SHIP surrogate on external sites for {target} prediction with feature combination {feature_comb}, stage {args.stage}.\n")

# %%
code_path = Path(PROJECT_ROOT + '/Code/Out-of-sample_validation')
data_path = code_path.parents[1] / 'Data'
model_path = code_path / f'models/AutoGluon_no_DK/{target}/{feature_comb}'
surrogate_path = model_path / 'SHAP-IQ_surrogate_new'
suffix = '' if args.rule_space == 'shap' else '_raw_rules'
rules_path = code_path / f'Results/OOCV_SHAP_clustering/{target}/{feature_comb}_no_DK/spectral_umap_844_20260924{suffix}'
output_path = code_path / f'Results/OOCV_SHAP_clustering/{target}/{feature_comb}_no_DK/SHAP-IQ_surrogate_new{suffix}'
output_path.mkdir(parents=True, exist_ok=True)
# grouped interaction values per participant do not depend on the subgroup rules: reuse them if already computed
reuse_path = code_path / f'Results/OOCV_SHAP_clustering/{target}/{feature_comb}_no_DK/SHAP-IQ_surrogate_new'

# same site definitions as new_OOCV_SHAP-cluster_rules_Sleep_Cov_Brain_no_DK.py
sites = {
    'Liege': {'filename': 'Liege_dataset_renamed_target_cleaned.csv',
              'dropna': ['Stroop_Test', 'Memory_Test'], 'suffix': 'Liege'},
    'VETSA': {'filename': 'VETSA_dataset_renamed_target_cleaned.csv',
              'dropna': ['Stroop_Test', 'Memory_Digit_Test', 'Memory_Letter_Test'], 'suffix': 'VETSA'},
    'Pitts': {'filename': 'Pitts_dataset_renamed_target_cleaned.csv',
              'dropna': ['Executive_Functioning_Test', 'Memory_Letter_Test', 'Memory_Spatial_Test'], 'suffix': 'Pitts'},
    'KI': {'filename': 'KI_dataset_renamed_target_cleaned.csv',
           'dropna': ['Memory_Test'], 'suffix': 'KI'},
    'Juelich_sess-1': {'filename': 'Juelich_1_all_renamed_target_cleaned.csv',
                       'dropna': ['Letter_Sensitivity_Test', 'Spatial_Sensitivity_Test'],
                       'suffix': 'Juelich_sess-1', 'index_col': 0},
    'Juelich_sess-2': {'filename': 'Juelich_2_all_renamed_target_cleaned.csv',
                       'dropna': ['Letter_Sensitivity_Test', 'Spatial_Sensitivity_Test'],
                       'suffix': 'Juelich_sess-2', 'index_col': 0},
    'Juelich_sess-SD': {'filename': 'Juelich_SD_all_renamed_target_cleaned.csv',
                        'dropna': ['Letter_Sensitivity_Test', 'Spatial_Sensitivity_Test'],
                        'suffix': 'Juelich_sess-SD', 'index_col': 0},
}
target_sites = ['Liege', 'VETSA', 'Pitts'] + (
    ['KI', 'Juelich_sess-1', 'Juelich_sess-2', 'Juelich_sess-SD'] if target == 'Memory' else [])
if args.stage == 'interactions' and args.site not in target_sites:
    parser.error(f'--stage interactions needs --site, one of {target_sites}')

# %%
"""
Features (model order) and the 41 display groups
"""
X = pd.read_csv(code_path / 'Sleep_Cov_Brain_no_DK_feature_list.csv')['feature'].tolist()
Sleep = ['PSG_Sleep_Dur', 'PSG_Sleep_Eff', 'Self_Sleep_Dur', 'Self_Sleep_Eff']
Cov = ['Depression_score', 'Age_at_Scan', 'SEX', 'BMI']
if X[:8] != Sleep + Cov or len(X) != 844:
    raise ValueError('Unexpected Sleep_Cov_Brain feature list.')
thickness_cols = [f for f in X[8:] if f.endswith('_thickness')]
area_cols = [f for f in X[8:] if f.endswith('_area')]
volume_cols = [f for f in X[8:] if not f.endswith(('_thickness', '_area'))]

networks = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']
bilateral_structures = [
    'Lateral-Ventricle', 'Inf-Lat-Vent', 'Cerebellum-White-Matter',
    'Cerebellum-Cortex', 'Thalamus', 'Caudate', 'Putamen', 'Pallidum',
    'Hippocampus', 'Amygdala', 'Accumbens-area', 'VentralDC', 'vessel'
]
midline_structures = ['3rd-Ventricle', '4th-Ventricle', 'Brain-Stem', 'CSF', '5th-Ventricle']
callosal_segments = ['CC_Posterior', 'CC_Mid_Posterior', 'CC_Central', 'CC_Mid_Anterior', 'CC_Anterior']

group_names = (Sleep + Cov + [f'{net}_thickness' for net in networks] + [f'{net}_area' for net in networks]
               + bilateral_structures + ['Corpus-callosum'] + midline_structures)
block_of_group = (['Sleep'] * 4 + ['Demographics & depression'] * 4 + ['Brain: CT'] * 7 + ['Brain: SA'] * 7
                  + ['Brain: Subcortical'] * 19)

def feature_group(feature):
    if feature in Sleep + Cov:
        return feature
    match = re.fullmatch(r'(LH|RH)_(' + '|'.join(networks) + r')_.+_(thickness|area)', feature)
    if match:
        return f'{match.group(2)}_{match.group(3)}'
    if feature in callosal_segments:
        return 'Corpus-callosum'
    if feature in midline_structures:
        return feature
    side = re.fullmatch(r'(Left|Right)-(.+)', feature)
    if side and side.group(2) in bilateral_structures:
        return side.group(2)
    raise ValueError(f'Feature {feature} has no display group.')

group_index = np.array([group_names.index(feature_group(feature)) for feature in X])
n_groups = len(group_names)
if n_groups != 41 or (np.bincount(group_index, minlength=n_groups) == 0).any():
    raise ValueError('Expected 844 features mapped once into 41 non-empty display groups.')
onehot = np.zeros((len(X), n_groups))
onehot[np.arange(len(X)), group_index] = 1

# %%
"""
Models: the SHIP-trained AutoGluon predictor and its SHIP XGBoost surrogate (reused as is)
"""
predictor = TabularPredictor.load(str(model_path / 'autogluon/'))
with open(surrogate_path / 'fidelity.json') as f:
    ship_fidelity = json.load(f)
n_trees = ship_fidelity['surrogate']['n_trees']
booster = xgb.Booster(model_file=str(surrogate_path / 'surrogate_xgb.json'))
n_cpus = min(args.n_cpus, len(os.sched_getaffinity(0)))
booster.set_param({'nthread': n_cpus})
print(f"Surrogate: {n_trees} trees, SHIP out-of-fold R² = {ship_fidelity['oof_r2']:.3f}; using {n_cpus} CPUs.")

ship = pd.read_csv(data_path / 'SHIP_Trend_dataset_renamed.csv', dtype={'Sub_ID': str})
sex_categories = ship.dropna(subset=['Stroop_Test', 'Memory_Test'])['SEX'].astype('category').cat.categories

# %%
"""
Site data: same filtering and no-DK preprocessing as the OOCV rule-transfer script,
checked against the data stored in the site's saved AutoGluon SHAP explanation
"""
def load_site(site):
    config = sites[site]
    df = pd.read_csv(data_path / config['filename'], dtype={'Sub_ID': str}, index_col=config.get('index_col'))
    df = df.dropna(subset=config['dropna']).copy()
    if site == 'VETSA':
        df['PSG_Sleep_Dur'] = np.nan
        df['PSG_Sleep_Eff'] = np.nan
    if df.empty or df['Sub_ID'].isna().any() or not df['Sub_ID'].is_unique:
        raise ValueError(f'{site}: empty site or missing/duplicate Sub_ID.')
    for column in ['PSG_Sleep_Dur', 'Self_Sleep_Dur']:
        if df[column].max() > 24:
            df[column] = df[column] / 60
    for column in ['PSG_Sleep_Eff', 'Self_Sleep_Eff']:
        if df[column].max() > 2:
            df[column] = df[column] / 100
    for cols in [thickness_cols, area_cols]:
        df[cols] = df[cols].div(df[cols].sum(axis=1), axis=0)
    df[volume_cols] = df[volume_cols].div(df['EstimatedTotalIntraCranialVol'], axis=0)

    with open(model_path / 'SHAP' / f'explanation_train_set_test_{config["suffix"]}.pkl', 'rb') as f:
        explanation = pickle.load(f)
    values = df[X].to_numpy(dtype=float)
    if (list(explanation.feature_names) != X or explanation.values.shape != values.shape
            or not np.allclose(np.asarray(explanation.data, dtype=float), values, rtol=1e-7, atol=1e-10, equal_nan=True)):
        raise ValueError(f'{site}: reconstructed input differs from the saved SHAP explanation data.')
    frame = df[X].copy()
    frame['SEX'] = pd.Categorical(frame['SEX'], categories=sex_categories)
    return {'values': values, 'frame': frame, 'Sub_ID': df['Sub_ID'].to_numpy(),
            'shap': np.asarray(explanation.values, dtype=float)}

def site_members(site, sub_ids):
    members = pd.read_csv(rules_path / site / 'members.csv', dtype={'Sub_ID': str})
    if members['Sub_ID'].tolist() != list(sub_ids):
        raise ValueError(f'{site}: members.csv and the site rows differ.')
    return members

# %%
"""
Stage 1: fidelity of the SHIP surrogate on every external site
"""
if args.stage == 'fidelity':
    rows = [{'site': 'SHIP (out-of-fold)', 'n': ship_fidelity['n_real'], 'r2': ship_fidelity['oof_r2'],
             'pearson_r': ship_fidelity['oof_pearson_r'], 'shap_importance_spearman': ship_fidelity['shap_importance_spearman'],
             'shap_top10_overlap': ship_fidelity['shap_top10_overlap'],
             'age_rank_autogluon_shap': ship_fidelity['age_rank_autogluon_shap'],
             'age_rank_surrogate_shap': ship_fidelity['age_rank_surrogate_shap']}]
    age = X.index('Age_at_Scan')
    for site in target_sites:
        started = time.time()
        data = load_site(site)
        f_AG = predictor.predict(data['frame']).to_numpy(dtype=float)
        dmatrix = xgb.DMatrix(data['values'])
        f_sur = booster.predict(dmatrix, iteration_range=(0, n_trees))
        contribs = booster.predict(dmatrix, pred_contribs=True, iteration_range=(0, n_trees))[:, :len(X)]
        ag_importance = np.abs(data['shap']).mean(axis=0)
        sur_importance = np.abs(contribs).mean(axis=0)
        rows.append({
            'site': site, 'n': len(f_AG), 'r2': float(r2_score(f_AG, f_sur)),
            'pearson_r': float(pearsonr(f_AG, f_sur)[0]),
            'shap_importance_spearman': float(spearmanr(ag_importance, sur_importance)[0]),
            'shap_top10_overlap': int(len(set(np.argsort(-ag_importance)[:10]) & set(np.argsort(-sur_importance)[:10]))),
            'age_rank_autogluon_shap': int((ag_importance > ag_importance[age]).sum() + 1),
            'age_rank_surrogate_shap': int((sur_importance > sur_importance[age]).sum() + 1),
            'nonfinite_inputs': int((~np.isfinite(data['values'])).sum())})
        print(f"  {site:16s} n={len(f_AG):4d}  R² = {rows[-1]['r2']:6.3f}  r = {rows[-1]['pearson_r']:.3f}  "
              f"SHAP ρ = {rows[-1]['shap_importance_spearman']:.3f}  ({time.time() - started:.0f} s)")
    table = pd.DataFrame(rows)
    table.to_csv(output_path / 'fidelity_sites.csv', index=False)
    print(f"saved {output_path / 'fidelity_sites.csv'}")

# %%
"""
Stage 2: exact TreeSHAP interaction values of the surrogate for one site, grouped into 41 display groups
"""
def strength_consistency(values):
    """
    Parameters
    ----------
    values : ndarray (n_subjects, ...)
        Per-subject interaction values of one order.
    Returns
    -------
    strength    : mean(|φ|) over subjects
    signed      : mean(φ)   over subjects
    consistency : signed / strength, 0 where strength == 0
    """
    strength = np.abs(values).mean(axis=0)
    signed   = values.mean(axis=0)
    consistency = np.divide(signed, strength,
                            out=np.zeros_like(signed), where=strength > 0)
    return strength, signed, consistency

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

def top_edges(s2, top_n):
    pairs = sorted([p for p in zip(*np.triu_indices(len(s2), k=1)) if s2[p] > 0], key=lambda p: s2[p])
    return pairs if top_n is None else pairs[-top_n:]

def plot_interaction_network(s1, r1, s2, r2, feature_names, blocks, node_max, title, out, footnote, top_n_edges=None):
    """
    Circular interaction network.
    Nodes : radius ∝ mean(|main effect|), colour = consistency of main effect.
    Edges : width  ∝ mean(|interaction|) (stretched within this figure), colour = consistency of interaction.
    """
    n_feat = len(feature_names)
    R0, R_SCALE, EDGE_MIN_WIDTH, EDGE_MAX_WIDTH = 0.015, 0.07, 1.0, 12
    drawn = top_edges(s2, top_n_edges)
    edge_min = min(s2[p] for p in drawn)    # this figure's weakest drawn edge → thinnest
    edge_max = max(s2[p] for p in drawn)    # this figure's strongest drawn edge → thickest

    def edge_width(value):
        # linear between the weakest and strongest drawn edge, so differences stay visible
        frac = (value - edge_min) / (edge_max - edge_min) if edge_max > edge_min else 1.0
        return EDGE_MIN_WIDTH + (EDGE_MAX_WIDTH - EDGE_MIN_WIDTH) * np.clip(frac, 0, 1)

    angles = np.pi / 2 - 2 * np.pi * np.arange(n_feat) / n_feat
    xy = np.column_stack([np.cos(angles), np.sin(angles)])
    fig, ax = plt.subplots(figsize=(11, 11))

    # ── edges (weakest first, so strong edges are on top) ─────────────
    for i, j in drawn:
        ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=CMAP(NORM(r2[i, j])),
                linewidth=edge_width(s2[i, j]), solid_capstyle="round", zorder=1)

    # ── nodes ─────────────────────────────────────────────────────────
    for k in range(n_feat):
        radius = R0 + R_SCALE * s1[k] / node_max
        ax.add_patch(Circle(xy[k], radius=radius, facecolor=CMAP(NORM(r1[k])),
                            edgecolor="#666666", linewidth=0.6, zorder=2))

    # ── labels just outside the circle, coloured by feature block ─────
    for k, name in enumerate(feature_names):
        left = xy[k, 0] < -1e-8
        ax.text(*(1.13 * xy[k]), name, rotation=np.degrees(angles[k]) + (180 if left else 0),
                rotation_mode="anchor", ha="right" if left else "left", va="center", fontsize=8,
                color=BLOCK_COLORS[blocks[k]])

    ax.set_xlim(-2.0, 2.0); ax.set_ylim(-2.0, 2.0)      # room for the full network / structure names
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=13, pad=10)

    # ── colour bar: direction consistency ─────────────────────────────
    sm = mpl.cm.ScalarMappable(cmap=CMAP, norm=NORM)
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.035, pad=0.02, shrink=0.6)
    cbar.set_ticks([-1, 0, 1])
    cbar.set_ticklabels(["−1\nconsistently negative", "0\nmixed", "+1\nconsistently positive"])
    cbar.set_label("Direction consistency  mean(φ) / mean(|φ|)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    # ── size legends: node strength & edge strength ───────────────────
    # marker size is in points: convert node radius (data units) → points
    fig.canvas.draw()
    pts_per_unit = (ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]) * 72 / fig.dpi
    node_handles = [Line2D([], [], marker="o", linestyle="None", color="#bbbbbb", markeredgecolor="#666666",
                           markersize=2 * (R0 + R_SCALE * f) * pts_per_unit, label=f"{node_max * f:.3g}")
                    for f in [0.25, 0.5, 1.0]]
    edge_handles = [Line2D([], [], color="#bbbbbb", linewidth=edge_width(value), label=f"{value:.3g}")
                    for value in np.linspace(edge_min, edge_max, 3)]
    leg1 = ax.legend(handles=node_handles, title="Node: mean |main effect|", loc="upper left",
                     bbox_to_anchor=(-0.02, 1.0), frameon=False, fontsize=8, title_fontsize=8,
                     labelspacing=2.2, borderpad=1.2, handletextpad=1.8)
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=edge_handles, title="Edge: mean |interaction|", loc="upper right",
                     bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8, title_fontsize=8, handlelength=3)
    ax.add_artist(leg2)
    ax.legend(handles=[Patch(facecolor=c, label=b) for b, c in BLOCK_COLORS.items()],
              title="Label colour", loc="lower left", bbox_to_anchor=(-0.02, -0.02),
              frameon=False, fontsize=8, title_fontsize=8)
    edge_note = (f"top {top_n_edges} by mean |interaction|" if top_n_edges is not None else "all pairs") + \
        f"; width scaled from {edge_min:.3g} (thinnest) to {edge_max:.3g} (thickest)"
    fig.text(0.5, 0.02, f"{footnote}\nEdges: {edge_note}. Brain groups: values summed over parcels "
             "(Yeo-7 network × CT/SA, ASEG structures).", ha="center", fontsize=8)

    plt.savefig(out, dpi=300, bbox_inches="tight")
    out_svg = os.path.splitext(str(out))[0] + ".svg"      # vector copy with editable text
    plt.savefig(out_svg, bbox_inches="tight")
    plt.show(); plt.close()
    print(f"saved {out} (+ .svg)")

if args.stage == 'interactions':
    site = args.site
    started = time.time()
    site_path = output_path / site
    net_dir = site_path / "cluster_networks"
    net_dir.mkdir(parents=True, exist_ok=True)
    fidelity_table = pd.read_csv(output_path / 'fidelity_sites.csv').set_index('site')
    if site not in fidelity_table.index:
        raise ValueError('Run --stage fidelity first.')
    site_fidelity = fidelity_table.loc[site]

    data = load_site(site)
    members = site_members(site, data['Sub_ID'])
    dmatrix = xgb.DMatrix(data['values'])
    f_sur = booster.predict(dmatrix, output_margin=True, iteration_range=(0, n_trees))
    M = len(X)
    iu = np.triu_indices(n_groups, k=1)
    reuse_file = reuse_path / site / 'grouped_values.npz'
    if output_path != reuse_path and reuse_file.exists():
        # our own earlier output; its Sub_ID was saved as an object array
        with np.load(reuse_file, allow_pickle=True) as saved:
            if (saved['Sub_ID'].tolist() != list(data['Sub_ID']) or saved['group_names'].tolist() != list(group_names)
                    or not np.allclose(saved['surrogate_prediction'], f_sur, rtol=1e-6, atol=1e-6)):
                raise ValueError(f'{site}: saved grouped values belong to other participants or another surrogate.')
            node_all, edge_all, bias = saved['node'], saved['edge'], saved['bias']
        sum_error = json.loads((reuse_path / site / 'run_report.json').read_text())['max_interaction_sum_error']
        print(f"{site}: reused grouped interaction values of {reuse_file} ({time.time() - started:.0f} s).")
    else:
        interactions = booster.predict(dmatrix, pred_interactions=True, iteration_range=(0, n_trees))   # (n, M+1, M+1)
        sum_error = np.abs(interactions.sum(axis=(1, 2)) - f_sur).max()
        if sum_error > 1e-3:
            raise ValueError(f'Interaction values do not sum to the surrogate prediction (max error {sum_error:.2e}).')
        print(f"{site}: exact interaction values {interactions.shape}, max sum error {sum_error:.1e} ({time.time() - started:.0f} s).")

        # diagonal = node (main effects + pairs inside the group); edge = sum of phi_ij over i in G, j in H (both halves)
        phi = interactions[:, :M, :M]
        bias = interactions[:, M, M].astype(float)
        grouped = np.einsum('ig,nij,jh->ngh', onehot, phi, onehot, optimize=True)
        node_all = np.diagonal(grouped, axis1=1, axis2=2).copy()
        edge_all = grouped + grouped.transpose(0, 2, 1)
        edge_all[:, np.arange(n_groups), np.arange(n_groups)] = 0
        del interactions, phi
    group_sum_error = np.abs(node_all.sum(axis=1) + edge_all[:, iu[0], iu[1]].sum(axis=1) + bias - f_sur).max()
    if group_sum_error > 1e-3:
        raise ValueError(f'Grouped values do not sum to the surrogate prediction (max error {group_sum_error:.2e}).')
    np.savez_compressed(site_path / 'grouped_values.npz', node=node_all, edge=edge_all, bias=bias,
                        surrogate_prediction=f_sur, group_names=np.asarray(group_names), Sub_ID=data['Sub_ID'].astype(str))

    # all rule-matched participants of this site and each uniquely assigned SHIP cluster
    groups = {"all": np.arange(len(f_sur))}
    for cl in sorted(members.loc[members['assignment_status'] == 'unique', 'assigned_cluster'].unique()):
        groups[str(int(cl))] = np.where((members['assignment_status'] == 'unique') & (members['assigned_cluster'] == cl))[0]
    summary = {}
    for grp, idx in groups.items():
        s1, m1, r1 = strength_consistency(node_all[idx])
        s2, m2, r2 = strength_consistency(edge_all[idx])
        summary[grp] = dict(s1=s1, m1=m1, r1=r1, s2=s2, m2=m2, r2=r2, n=len(idx))
    node_max = max(np.max(v["s1"]) for v in summary.values())

    rows_1, rows_2 = [], []
    for grp, v in summary.items():
        for i, name in enumerate(group_names):
            rows_1.append(dict(group=grp, n=v["n"], player=name, block=block_of_group[i],
                               strength=v["s1"][i], signed_mean=v["m1"][i], consistency=v["r1"][i]))
        for i, j in zip(*iu):
            rows_2.append(dict(group=grp, n=v["n"], player_i=group_names[i], player_j=group_names[j],
                               strength=v["s2"][i, j], signed_mean=v["m2"][i, j], consistency=v["r2"][i, j]))
    pd.DataFrame(rows_1).to_csv(site_path / "network_values_nodes.csv", index=False)
    pd.DataFrame(rows_2).to_csv(site_path / "network_values_edges.csv", index=False)
    print(f"saved {site_path / 'network_values_nodes.csv'}")
    print(f"saved {site_path / 'network_values_edges.csv'}")

    footnote = (f"Exact TreeSHAP interaction values of the SHIP XGBoost surrogate of AutoGluon applied to {site} "
                f"(surrogate vs AutoGluon R² = {site_fidelity['r2']:.2f} here; SHIP out-of-fold R² = {ship_fidelity['oof_r2']:.2f}).")
    labels_41 = [display_label(name) for name in group_names]
    for grp, v in summary.items():
        small = " | small subgroup" if v["n"] < 10 else ""
        if grp == "all":
            title, out = f"{site} – all participants – surrogate SHAP-IQ (n={v['n']})", site_path / "network_all_subjects.png"
        else:
            title, out = f"{site} – SHIP rule cluster {grp} – surrogate SHAP-IQ (n={v['n']}){small}", net_dir / f"cluster_{grp}_network.png"
        plot_interaction_network(v["s1"], v["r1"], v["s2"], v["r2"], labels_41, block_of_group, node_max,
                                 title, out, footnote, top_n_edges=TOP_N_EDGES)

    with open(site_path / 'run_report.json', 'w') as f:
        json.dump({'target': target, 'site': site, 'rule_space': args.rule_space, 'rules': str(rules_path),
                   'n': int(len(f_sur)), 'n_trees': int(n_trees),
                   'site_fidelity_r2': float(site_fidelity['r2']), 'ship_oof_r2': ship_fidelity['oof_r2'],
                   'max_interaction_sum_error': float(sum_error), 'max_grouped_sum_error': float(group_sum_error),
                   'subgroups': {grp: int(v['n']) for grp, v in summary.items()},
                   'elapsed_seconds': time.time() - started}, f, indent=2)

print(f"\nDone! SHIP surrogate on external sites ({args.stage}) for {target} prediction by {feature_comb}.")
print("Current date and time: ", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
