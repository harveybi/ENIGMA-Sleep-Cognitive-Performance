import os
import sys

import argparse
import json
import pickle
import re
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path
from datetime import datetime
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score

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
warnings.filterwarnings('ignore', category=pd.errors.SettingWithCopyWarning)

sns.set_context("paper")
# Tell Matplotlib: “Whenever I ask for sans-serif, try Arial first”
mpl.rcParams['font.family']      = 'sans-serif'
mpl.rcParams['font.sans-serif']  = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
mpl.rcParams['svg.fonttype']     = 'none'   # keep text editable in the svg files

# %%
"""
SHIP surrogate SHAP-IQ for the EMC cohort (Sleep_Cov_Brain, AutoGluon no_DK model)

What this script does (no SHIP participant data is needed):
  1. checks the supplied SHIP surrogate (XGBoost) and loads the EMC data, the AutoGluon model and the EMC SHAP values
     (the EMC input is checked against the data stored in the EMC SHAP explanation);
  2. fidelity: surrogate vs AutoGluon predictions on EMC, and surrogate vs AutoGluon SHAP importance;
  3. subgroups: applies the three primary SHIP subgroup rules to the EMC input features (age and brain measures,
     same preprocessing as the model input) and summarises the ordinary SHAP values of each subgroup;
  4. exact TreeSHAP interaction values of the surrogate for every EMC participant (in batches, with checkpoints),
     summed into 41 display groups;
  5. interaction networks (all participants and each SHIP subgroup) and summary tables.

Results to send back are written to <output_dir>/share_back/ (figures and aggregate tables only).
Participant-level files stay in <output_dir>/local_only/ and should not be shared.
"""
parser = argparse.ArgumentParser(description='SHIP surrogate SHAP-IQ and subgroup validation for EMC (Sleep_Cov_Brain).')
parser.add_argument('target', type=str, nargs='?', default='Stroop', choices=['Stroop'],
                    help='Prediction target (EMC: Stroop).')
parser.add_argument('--project_root', type=str, default='/home/hnguyen/ENIGMA-Sleep',
                    help='Folder that contains lib/, feature_lists.pkl, the EMC data file and models/.')
parser.add_argument('--data_file', type=str, default=None,
                    help='EMC data csv (default: <project_root>/EMC_dataset_renamed_2910.csv).')
parser.add_argument('--model_dir', type=str, default=None,
                    help='Model folder with autogluon/ and SHAP/ (default: <project_root>/models/AutoGluon/<target>/Sleep_Cov_Brain).')
parser.add_argument('--shap_file', type=str, default=None,
                    help='EMC SHAP explanation (default: <model_dir>/SHAP/explanation_train_set_test_EMC.pkl).')
parser.add_argument('--package_dir', type=str, default=None,
                    help='Folder with the SHIP files of this package (default: ship_files/<target> next to this script).')
parser.add_argument('--output_dir', type=str, default=None,
                    help='Output folder (default: <project_root>/results/SHAP-IQ_surrogate_EMC/<target>).')
parser.add_argument('--n_cpus', type=int, default=int(os.environ.get('NSLOTS', 8)),
                    help='CPU threads for XGBoost (default: $NSLOTS from SGE, else 8).')
parser.add_argument('--batch_size', type=int, default=50, help='Participants per interaction batch (checkpoint after each).')
parser.add_argument('--show', action='store_true', help='Display figures as well as saving them.')
args = parser.parse_args()

target = args.target
feature_comb = 'Sleep_Cov_Brain'
site = 'EMC'
project_root = Path(args.project_root)
data_file = Path(args.data_file) if args.data_file else project_root / 'EMC_dataset_renamed_2910.csv'
model_dir = Path(args.model_dir) if args.model_dir else project_root / f'models/AutoGluon/{target}/{feature_comb}'
shap_file = Path(args.shap_file) if args.shap_file else model_dir / 'SHAP/explanation_train_set_test_EMC.pkl'
package_dir = Path(args.package_dir) if args.package_dir else Path(__file__).resolve().parent / 'ship_files' / target
output_dir = Path(args.output_dir) if args.output_dir else project_root / f'results/SHAP-IQ_surrogate_EMC/{target}'
share_dir = output_dir / 'share_back'
local_dir = output_dir / 'local_only'
for path in [share_dir / 'cluster_networks', local_dir]:
    path.mkdir(parents=True, exist_ok=True)

print(f"\nStarting SHIP surrogate SHAP-IQ for {site}, {target}, {feature_comb} ({datetime.now().strftime('%d-%m-%Y %H:%M:%S')}).")
for name, path in [('data', data_file), ('model', model_dir), ('SHAP', shap_file), ('package', package_dir), ('output', output_dir)]:
    print(f"  {name:8s}: {path}")
started = time.time()

# %%
"""
1a. SHIP package: surrogate model, rules and feature order; check that the surrogate loads correctly
"""
with open(package_dir / 'surrogate_info.json') as f:
    surrogate_info = json.load(f)
with open(package_dir / 'ship_subgroup_rules.json') as f:
    rule_set = json.load(f)
X = pd.read_csv(package_dir / 'Sleep_Cov_Brain_no_DK_feature_list.csv')['feature'].tolist()
if len(X) != 844:
    raise ValueError('The package feature list must contain the 844 Sleep_Cov_Brain (no_DK) features.')

n_cpus = max(1, args.n_cpus)
booster = xgb.Booster(model_file=str(package_dir / 'surrogate_xgb.json'))
booster.set_param({'nthread': n_cpus})
n_trees = surrogate_info['surrogate']['n_trees']
probe = np.random.default_rng(33).uniform(0, 1, size=(3, len(X)))
probe[:, 6] = 1.0
probe_dm = xgb.DMatrix(probe)
probe_pred = booster.predict(probe_dm, iteration_range=(0, n_trees))
probe_contribs = np.abs(booster.predict(probe_dm, pred_contribs=True, iteration_range=(0, n_trees))).sum(axis=1)
tolerance = surrogate_info['probe_check']['tolerance']
if (np.abs(probe_pred - surrogate_info['probe_check']['expected_prediction']).max() > tolerance
        or np.abs(probe_contribs - surrogate_info['probe_check']['expected_contribs_abs_sum']).max() > tolerance):
    raise ValueError(f'The surrogate does not reproduce the reference values (xgboost {xgb.__version__}); '
                     'please report this together with your xgboost version.')
print(f"Surrogate check passed: {n_trees} trees, xgboost {xgb.__version__}, {n_cpus} threads.")

# %%
"""
1b. EMC data: same filtering and preprocessing as the EMC SHAP script
"""
sys.path.append(str(project_root / 'lib'))
import utils
from autogluon.tabular import TabularPredictor

with open(project_root / 'feature_lists.pkl', 'rb') as f:
    feature_lists = pickle.load(f)
Sleep, Cov = feature_lists[0], feature_lists[1]
Thickness_DK, Thickness_Schaefer = feature_lists[4], feature_lists[5]
Area_DK, Area_Schaefer, Subcortical = feature_lists[6], feature_lists[7], feature_lists[8]
X_model = Sleep + Cov + Thickness_Schaefer + Area_Schaefer + Subcortical
if X_model != X:
    raise ValueError('feature_lists.pkl does not give the 844 Sleep_Cov_Brain features in the package order.')

df_EMC = pd.read_csv(data_file)
df_EMC = df_EMC.dropna(subset=[f'{target}_Test']).reset_index(drop=True)
df_EMC_ml = utils.convert_units(df_EMC, ['PSG_Sleep_Dur', 'Self_Sleep_Dur'], ['PSG_Sleep_Eff', 'Self_Sleep_Eff'])
# Brain correction by brain size using internal data normalisation
df_EMC_ml[Thickness_Schaefer] = df_EMC_ml[Thickness_Schaefer].div(df_EMC_ml[Thickness_Schaefer].sum(axis=1), axis=0)
df_EMC_ml[Area_Schaefer] = df_EMC_ml[Area_Schaefer].div(df_EMC_ml[Area_Schaefer].sum(axis=1), axis=0)
df_EMC_ml[Subcortical] = df_EMC_ml[Subcortical].div(df_EMC_ml['EstimatedTotalIntraCranialVol'], axis=0)
values = df_EMC_ml[X].astype('float64').to_numpy()

with open(shap_file, 'rb') as f:
    explanation = pickle.load(f)
shap_values = np.asarray(explanation.values, dtype=float)
if list(explanation.feature_names) != X or shap_values.shape != values.shape:
    raise ValueError(f'SHAP explanation ({shap_values.shape}) does not match the EMC input ({values.shape}) or feature order.')
if not np.allclose(np.asarray(explanation.data, dtype=float), values, rtol=1e-7, atol=1e-10, equal_nan=True):
    raise ValueError('The preprocessed EMC input differs from the data stored in the SHAP explanation '
                     '(different rows, filtering or preprocessing).')
n = len(values)
print(f"EMC input checked against the SHAP explanation: {n} participants, {len(X)} features, "
      f"{int((~np.isfinite(values)).sum())} missing values.")

predictor = TabularPredictor.load(str(model_dir / 'autogluon/'))
if list(predictor.features()) != X:
    raise ValueError('The AutoGluon model does not use the 844 Sleep_Cov_Brain (no_DK) features in the package order.')
frame = pd.DataFrame(values, columns=X)
frame['SEX'] = pd.Categorical(frame['SEX'], categories=surrogate_info['sex_categories'])

# %%
"""
The 41 display groups (same definition as for the other validation cohorts)
"""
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
Summary statistics and network figure (same drawing as for the other validation cohorts)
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



# %%
"""
2. Fidelity: surrogate vs AutoGluon on EMC (predictions and SHAP importance)
"""
dmatrix = xgb.DMatrix(values)
f_AG = predictor.predict(frame).to_numpy(dtype=float)
f_sur = booster.predict(dmatrix, iteration_range=(0, n_trees))
contribs = booster.predict(dmatrix, pred_contribs=True, iteration_range=(0, n_trees))[:, :len(X)]
ag_importance = np.abs(shap_values).mean(axis=0)
sur_importance = np.abs(contribs).mean(axis=0)
age = X.index('Age_at_Scan')
fidelity = {
    'site': site, 'n': int(n), 'r2': float(r2_score(f_AG, f_sur)), 'pearson_r': float(pearsonr(f_AG, f_sur)[0]),
    'shap_importance_spearman': float(spearmanr(ag_importance, sur_importance)[0]),
    'shap_top10_overlap': int(len(set(np.argsort(-ag_importance)[:10]) & set(np.argsort(-sur_importance)[:10]))),
    'age_rank_autogluon_shap': int((ag_importance > ag_importance[age]).sum() + 1),
    'age_rank_surrogate_shap': int((sur_importance > sur_importance[age]).sum() + 1),
    'nonfinite_inputs': int((~np.isfinite(values)).sum()),
}
pd.DataFrame([fidelity]).to_csv(share_dir / 'fidelity_EMC.csv', index=False)
print(f"Fidelity on EMC: R² = {fidelity['r2']:.3f}, r = {fidelity['pearson_r']:.3f}, "
      f"SHAP ρ = {fidelity['shap_importance_spearman']:.3f} (SHIP out-of-fold R² = {surrogate_info['ship_fidelity']['oof_r2']:.3f})")

# %%
"""
3. Subgroups: primary SHIP rules applied to the EMC input features (exactly one match = assigned;
   a missing feature value does not match a rule term)
"""
positions = {name: i for i, name in enumerate(X)}
operators = {'>': np.greater, '>=': np.greater_equal, '<': np.less, '<=': np.less_equal, '==': np.equal}
hits = np.zeros((n, len(rule_set['rules'])), dtype=bool)
for c, rule in enumerate(rule_set['rules']):
    mask = np.ones(n, dtype=bool)
    for part in rule['conditions']:
        if part['internal_name'] != f"F{positions[part['feature']]:03d}":
            raise ValueError('Rule feature name and column position disagree.')
        mask &= operators[part['operator']](values[:, positions[part['feature']]], float(part['threshold']))
    hits[:, c] = mask
n_matched = hits.sum(axis=1)
assigned = np.where(n_matched == 1, np.array([r['cluster'] for r in rule_set['rules']])[hits.argmax(axis=1)], 0)
status = np.where(n_matched == 0, 'unassigned', np.where(n_matched == 1, 'unique', 'ambiguous'))
members = pd.DataFrame({'row_index': np.arange(n), 'n_rules_matched': n_matched,
                        'assignment_status': status, 'assigned_cluster': assigned})
for c, rule in enumerate(rule_set['rules']):
    members[f"cluster_{rule['cluster']:02d}_rule_match"] = hits[:, c]
members.to_csv(local_dir / 'members_EMC.csv', index=False)

counts = [{'group': f"cluster_{r['cluster']:02d}", 'n': int((assigned == r['cluster']).sum()),
           'rule_hits': int(hits[:, c].sum()), 'ship_cluster_size': r['ship_cluster_size'], 'rule': r['display_rule']}
          for c, r in enumerate(rule_set['rules'])]
counts += [{'group': s, 'n': int((status == s).sum())} for s in ['unassigned', 'ambiguous']]
pd.DataFrame(counts).to_csv(share_dir / 'subgroup_counts_EMC.csv', index=False)
print("Subgroups: " + ", ".join(f"{row['group']} n={row['n']}" for row in counts))

# ordinary SHAP of each subgroup (same tables and top-20 figure as for the other validation cohorts)
masks = {'all_participants': np.ones(n, dtype=bool)}
masks.update({f"cluster_{r['cluster']:02d}": assigned == r['cluster'] for r in rule_set['rules']})
group_counts = onehot.sum(axis=0)
group_shap = shap_values @ onehot
group_abs = np.abs(shap_values) @ onehot
feature_names = np.asarray(X)
for label, mask in masks.items():
    if not mask.any():
        continue
    folder = share_dir / 'subgroup_shap' / label
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'group_index': np.arange(n_groups), 'group': group_names, 'n_features': group_counts.astype(int),
                  'n_participants': int(mask.sum()), 'signed_mean': group_shap[mask].mean(axis=0),
                  'mean_abs_grouped_shap': np.abs(group_shap[mask]).mean(axis=0),
                  'mean_sum_abs_feature_shap': group_abs[mask].mean(axis=0),
                  'mean_abs_per_feature': group_abs[mask].mean(axis=0) / group_counts}).to_csv(
        folder / 'grouped_shap_importance.csv', index=False)
    magnitude = np.abs(shap_values[mask]).mean(axis=0)
    ranked = np.lexsort((np.arange(len(X)), -magnitude))[:20]
    pd.DataFrame({'rank': np.arange(1, 21), 'feature': feature_names[ranked], 'mean_abs_shap': magnitude[ranked],
                  'signed_mean_shap': shap_values[mask][:, ranked].mean(axis=0)}).to_csv(
        folder / 'ordinary_shap_top20.csv', index=False)
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh(np.arange(len(ranked)), magnitude[ranked][::-1], color='#4477AA')
    ax.set_yticks(np.arange(len(ranked)), feature_names[ranked][::-1], fontsize=8)
    ax.set_xlabel('Mean |ordinary feature SHAP| (predicted score units)')
    ax.set_title(f'SHIP-trained {target} model | {site} | {label} (n={mask.sum()})')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / 'ordinary_shap_top20.svg', bbox_inches='tight')
    fig.savefig(folder / 'ordinary_shap_top20.png', dpi=300, bbox_inches='tight')
    plt.show(); plt.close()
print(f"saved {share_dir / 'subgroup_shap'}")

# %%
"""
4. Exact TreeSHAP interaction values of the surrogate, summed into the 41 display groups
   (batches with a checkpoint after each, so an interrupted job can resume)
"""
checkpoint = local_dir / 'checkpoint_grouped_values.npz'
node_all = np.zeros((n, n_groups))
edge_all = np.zeros((n, n_groups, n_groups), dtype=np.float32)
bias = np.zeros(n)
done = 0
if checkpoint.exists():
    saved = np.load(checkpoint)
    if int(saved['n']) == n and int(saved['n_trees']) == n_trees:
        done = int(saved['done'])
        node_all[:done], edge_all[:done], bias[:done] = saved['node'][:done], saved['edge'][:done], saved['bias'][:done]
        print(f"Resuming from checkpoint: {done}/{n} participants done.")
M = len(X)
max_sum_error = 0.0
# The interaction values do not depend on the subgroup rules: reuse those of an earlier complete run
previous = local_dir / 'grouped_values_EMC.npz'
if done == 0 and previous.exists():
    saved = np.load(previous)
    if (saved['node'].shape == node_all.shape and saved['group_names'].tolist() == list(group_names)
            and np.allclose(saved['surrogate_prediction'], f_sur, rtol=1e-6, atol=1e-6)):
        node_all, edge_all, bias = saved['node'], saved['edge'], saved['bias']
        done = n
        previous_report = share_dir / 'run_report_EMC.json'
        if previous_report.exists():
            max_sum_error = json.loads(previous_report.read_text()).get('max_interaction_sum_error', max_sum_error)
        print(f"Reusing the interaction values of the earlier complete run ({previous}).")
iu = np.triu_indices(n_groups, k=1)
for start in range(done, n, args.batch_size):
    stop = min(start + args.batch_size, n)
    batch_started = time.time()
    batch_dm = xgb.DMatrix(values[start:stop])
    interactions = booster.predict(batch_dm, pred_interactions=True, iteration_range=(0, n_trees))   # (b, M+1, M+1)
    sum_error = np.abs(interactions.sum(axis=(1, 2)) - booster.predict(batch_dm, output_margin=True,
                                                                        iteration_range=(0, n_trees))).max()
    if sum_error > 1e-3:
        raise ValueError(f'Interaction values do not sum to the surrogate prediction (max error {sum_error:.2e}).')
    max_sum_error = max(max_sum_error, float(sum_error))
    # diagonal = node (main effects + pairs inside the group); edge = sum of phi_ij over i in G, j in H (both halves)
    grouped = np.einsum('ig,nij,jh->ngh', onehot, interactions[:, :M, :M], onehot, optimize=True)
    node_all[start:stop] = np.diagonal(grouped, axis1=1, axis2=2)
    edges = grouped + grouped.transpose(0, 2, 1)
    edges[:, np.arange(n_groups), np.arange(n_groups)] = 0
    edge_all[start:stop] = edges
    bias[start:stop] = interactions[:, M, M]
    del interactions, grouped, edges
    np.savez_compressed(str(checkpoint) + '.tmp.npz', node=node_all, edge=edge_all, bias=bias,
                        done=stop, n=n, n_trees=n_trees)
    os.replace(str(checkpoint) + '.tmp.npz', checkpoint)
    print(f"  interactions {stop}/{n} participants ({time.time() - batch_started:.0f} s for this batch, "
          f"{(time.time() - started) / 60:.1f} min total)", flush=True)

group_sum_error = np.abs(node_all.sum(axis=1) + edge_all[:, iu[0], iu[1]].sum(axis=1) + bias - f_sur).max()
if group_sum_error > 1e-2:
    raise ValueError(f'Grouped values do not sum to the surrogate prediction (max error {group_sum_error:.2e}).')
np.savez_compressed(local_dir / 'grouped_values_EMC.npz', node=node_all, edge=edge_all, bias=bias,
                    surrogate_prediction=f_sur, autogluon_prediction=f_AG, assigned_cluster=assigned,
                    group_names=np.asarray(group_names))

# %%
"""
5. Summaries (all participants and each SHIP subgroup), tables and interaction networks
"""
groups = {"all": np.arange(n)}
for r in rule_set['rules']:
    idx = np.where(assigned == r['cluster'])[0]
    if len(idx):
        groups[str(r['cluster'])] = idx
summary = {}
for grp, idx in groups.items():
    s1, m1, r1 = strength_consistency(node_all[idx])
    s2, m2, r2 = strength_consistency(edge_all[idx].astype(float))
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
pd.DataFrame(rows_1).to_csv(share_dir / 'network_values_nodes.csv', index=False)
pd.DataFrame(rows_2).to_csv(share_dir / 'network_values_edges.csv', index=False)
print(f"saved {share_dir / 'network_values_nodes.csv'}")
print(f"saved {share_dir / 'network_values_edges.csv'}")

footnote = (f"Exact TreeSHAP interaction values of the SHIP XGBoost surrogate of AutoGluon applied to {site} "
            f"(surrogate vs AutoGluon R² = {fidelity['r2']:.2f} here; SHIP out-of-fold R² = {surrogate_info['ship_fidelity']['oof_r2']:.2f}).")
labels_41 = [display_label(name) for name in group_names]
for grp, v in summary.items():
    small = " | small subgroup" if v["n"] < 10 else ""
    if grp == "all":
        title, out = f"{site} – all participants – surrogate SHAP-IQ (n={v['n']})", share_dir / "network_all_subjects.png"
    else:
        title, out = (f"{site} – SHIP rule cluster {grp} – surrogate SHAP-IQ (n={v['n']}){small}",
                      share_dir / "cluster_networks" / f"cluster_{grp}_network.png")
    plot_interaction_network(v["s1"], v["r1"], v["s2"], v["r2"], labels_41, block_of_group, node_max,
                             title, out, footnote, top_n_edges=TOP_N_EDGES)

report = {
    'site': site, 'target': target, 'feature_comb': feature_comb, 'n': int(n), 'n_trees': int(n_trees),
    'fidelity': fidelity, 'ship_fidelity': surrogate_info['ship_fidelity'],
    'subgroups': {grp: int(v['n']) for grp, v in summary.items()},
    'max_interaction_sum_error': max_sum_error, 'max_grouped_sum_error': float(group_sum_error),
    'versions': {'xgboost': xgb.__version__, 'pandas': pd.__version__, 'numpy': np.__version__},
    'elapsed_minutes': (time.time() - started) / 60,
    'completed': datetime.now().strftime('%d-%m-%Y %H:%M:%S'),
    'share_back': sorted(str(p.relative_to(share_dir)) for p in share_dir.rglob('*') if p.is_file()) + ['run_report_EMC.json'],
}
with open(share_dir / 'run_report_EMC.json', 'w') as f:
    json.dump(report, f, indent=2)
if checkpoint.exists():
    checkpoint.unlink()

print(f"\nDone! Please send back the folder {share_dir} (figures and aggregate tables only).")
print(f"Participant-level files are in {local_dir} and should stay at EMC.")
print("Current date and time: ", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
