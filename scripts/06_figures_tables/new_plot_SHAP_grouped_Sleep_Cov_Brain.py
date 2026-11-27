from enigma_sleep_cognition.paths import PROJECT_ROOT
import os
import sys
import json
import pickle
import argparse
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd

import shap
import matplotlib as mpl
if '--show' not in sys.argv:
    mpl.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import transforms
from matplotlib.colors import PowerNorm
from matplotlib.patches import Rectangle

# -------------------------------
# Style
# -------------------------------
sns.set_context("paper")
mpl.rcParams['font.family']      = 'sans-serif'
mpl.rcParams['font.sans-serif']  = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
sns.set_theme(style="ticks", rc={"axes.spines.right": False, "axes.spines.top": False})
mpl.rcParams['svg.fonttype']     = 'none'   # keep text editable in the svg files

import warnings
# Ignore FutureWarning in the whole script
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings('ignore', category=pd.errors.SettingWithCopyWarning)

# %%
# -------------------------------
# Arguments (defaults = local paths; EMC sets --site, --shap_file, --mapping_file and --output_dir)
# -------------------------------
parser = argparse.ArgumentParser(description='Grouped SHAP (41 display groups) of the Sleep_Cov_Brain model: '
                                             'beeswarm + importance per cohort, and the cross-cohort heatmap.')
parser.add_argument('target', type=str, nargs='?', default='Stroop', choices=['Stroop', 'Memory'],
                    help='Prediction target. Default: Stroop')
parser.add_argument('--feature_comb', type=str, default='Sleep_Cov_Brain', choices=['Sleep_Cov_Brain', 'Sleep_Cov'],
                    help='Feature combination. Sleep_Cov: 8 features, each feature is its own group. Default: Sleep_Cov_Brain')
parser.add_argument('--site', type=str, default=None,
                    help='Run one cohort only (e.g. EMC). Default: all validated cohorts of the target.')
parser.add_argument('--shap_file', type=str, default=None,
                    help='SHAP explanation pickle (default: the local AutoGluon_no_DK explanation of the cohort).')
parser.add_argument('--mapping_file', type=str, default=None,
                    help='844-feature to 41-group mapping (default: shapiq/grouped_SHIP_v2/feature_group_mapping.csv).')
parser.add_argument('--output_dir', type=str, default=None,
                    help='Output folder (default: <model>/SHAP/plots_grouped_41).')
parser.add_argument('--heatmap', action='store_true',
                    help='Draw the cross-cohort heatmap from the saved grouped tables of both targets.')
parser.add_argument('--show', action='store_true', help='Display figures as well as saving them.')
args = parser.parse_args()

# %%
# -------------------------------
# Config
# -------------------------------
MODEL_DIR = Path(PROJECT_ROOT + "/Code/Out-of-sample_validation/models")
OOCV_RESULTS_DIR = MODEL_DIR.parent / "Results" / "OOCV_SHAP_clustering"
TARGET = args.target              # 'Stroop' or 'Memory'
FEATURE_COMB = args.feature_comb  # 'Sleep_Cov_Brain' or 'Sleep_Cov'
MODEL  = "AutoGluon_no_DK" if FEATURE_COMB == "Sleep_Cov_Brain" else "AutoGluon"
RUN_ID = "spectral_umap_844_20260924"   # external rule transfer used for Fig 6/7

# Cohorts per target: only cohorts where the Sleep_Cov_Brain model validated (EMC runs at EMC);
# Sleep_Cov uses the same cohorts so that the SI figures pair with Fig 5
COHORTS_BY_TARGET = {
    "Stroop": ['train', 'VETSA', 'Liege'],
    "Memory": ['train', 'KI'],
}
HEATMAP_COLUMNS = {
    "Stroop": ['train', 'EMC', 'VETSA', 'Liege'],
    "Memory": ['train', 'KI'],
}

SITE_LABEL = {
    'train': 'Greifswald',
    'EMC': 'Rotterdam',
    'VETSA': 'San Diego',
    'Liege': 'Liège',
    'KI': 'Stockholm',
    'Pitts': 'Pittsburgh',
    'Juelich': 'Jülich',
}

TARGETS_BY_SITE = {
    'VETSA':   ['Stroop', 'Memory_Digit', 'Memory_Letter', 'Stroop_rgo_age',
                'Memory_Digit_rgo_age', 'Memory_Letter_rgo_age'],
    'EMC':     ['Stroop', 'Stroop_rgo_age'],
    'Liege':   ['Stroop', 'Memory', 'Stroop_rgo_age', 'Memory_rgo_age'],
    'KI':      ['Memory', 'Memory_rgo_age'],
    'Pitts':   ['Executive', 'Memory_Letter', 'Memory_Spatial', 'Executive_rgo_age',
                'Memory_Letter_rgo_age', 'Memory_Spatial_rgo_age'],
    'Juelich': ['Memory_Letter', 'Memory_Spatial', 'Memory_Letter_rgo_age', 'Memory_Spatial_rgo_age'],
}

PLOT_DIR = "plots_grouped_41" if FEATURE_COMB == "Sleep_Cov_Brain" else "plots_grouped_8"
OUT_DIR = Path(args.output_dir) if args.output_dir else MODEL_DIR / MODEL / TARGET / FEATURE_COMB / "SHAP" / PLOT_DIR
MAPPING_FILE = (Path(args.mapping_file) if args.mapping_file
                else MODEL_DIR / MODEL / TARGET / FEATURE_COMB / "shapiq" / "grouped_SHIP_v2" / "feature_group_mapping.csv")
HEATMAP_DIR = MODEL_DIR / MODEL / "SHAP_grouped_publication"

# Plot settings
MAX_DISPLAY = 20  # rows in the main-text beeswarm
PLOT_ALL_GROUPS = True  # also save a version with all 41 groups (suffix "_all41"; Sleep_Cov always shows all 8)
SHAP_NAME = "grouped SHAP" if FEATURE_COMB == "Sleep_Cov_Brain" else "SHAP"   # axis / colorbar labels
TITLE_TAG = "Sleep, Cov, Brain; 41 groups" if FEATURE_COMB == "Sleep_Cov_Brain" else "Sleep, Cov"
SAVE_PNG = True  # True or False
SAVE_SVG = True  # True or False
SHOW_FIG = args.show
DPI = 600

# %%
"""
Display groups (same order, labels and colours as the Fig 6/7 SHAP-IQ networks)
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
if FEATURE_COMB == "Sleep_Cov":   # no brain features: the first 8 groups, one feature each
    group_names, block_of_group = group_names[:8], block_of_group[:8]
N_GROUPS = len(group_names)
BLOCK_OF = dict(zip(group_names, block_of_group))

# label colours: sleep and demographics (+ depressive score) separately; brain parts in one colour family (purples)
BLOCK_COLORS = {'Sleep': '#1B7837', 'Demographics & depression': '#B35806',
                'Brain: CT': '#3F007D', 'Brain: SA': '#6A51A3', 'Brain: Subcortical': '#9E7BC4'}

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

# %%
# -------------------------------
# Utils
# -------------------------------
def shap_dir_for(model: str, target: str, feature_comb: str) -> Path:
    return MODEL_DIR / model / target / feature_comb / "SHAP"

def shap_pickle_path(cohort: str) -> Path:
    if args.shap_file:
        return Path(args.shap_file)
    base = shap_dir_for(MODEL, TARGET, FEATURE_COMB)
    if cohort == "train":
        return base / "explanation_train_set_train.pkl"
    return base / f"explanation_train_set_test_{cohort}.pkl"

def load_explanation(pkl_path: Path) -> shap.Explanation:
    with open(pkl_path, "rb") as f:
        exp = pickle.load(f)
    if not isinstance(exp, shap.Explanation):
        raise TypeError(f"Pickle at {pkl_path} is not a shap.Explanation (got {type(exp)})")
    return exp

def mean_abs_shap_by_feature(exp: shap.Explanation) -> pd.Series:
    vals = np.asarray(exp.values)
    if vals.ndim != 2:
        vals = np.abs(vals).sum(axis=-1)
    mas = np.abs(vals).mean(axis=0)
    return pd.Series(mas, index=list(exp.feature_names))

def reindex_explanation(exp: shap.Explanation,
                        feature_order: Optional[List[str]]) -> shap.Explanation:
    if not feature_order:
        return exp
    idx_map = {n: i for i, n in enumerate(exp.feature_names)}
    cols = [idx_map[n] for n in feature_order if n in idx_map]
    if not cols or len(cols) == len(exp.feature_names) and all(i == cols[i] for i in range(len(cols))):
        return exp
    new_vals = np.asarray(exp.values)[:, cols]
    new_data = None
    if exp.data is not None and hasattr(exp.data, "shape"):
        try:
            new_data = np.asarray(exp.data)[:, cols]
        except Exception:
            new_data = exp.data
    return shap.Explanation(
        values=new_vals, base_values=exp.base_values,
        data=new_data, feature_names=[exp.feature_names[i] for i in cols]
    )

def pretty_target_label(t: str) -> str:
    if t.endswith('_rgo_age'):
        base = t[:-8].replace('_', ' ')
        return f"{base} (regress out age)"
    return t.replace('_', ' ')

def concrete_target_for_site(site: str, target_type: str) -> str:
    if site == 'train':
        return target_type
    options = TARGETS_BY_SITE.get(site, [])
    if target_type == 'Stroop':
        prefix = 'Executive' if site == 'Pitts' else 'Stroop'
        choices = [t for t in options if t.startswith(prefix) and not t.endswith('_rgo_age')]
    else:
        choices = [t for t in options if ('Memory' in t) and not t.endswith('_rgo_age')]
    return choices[0] if choices else target_type

def load_mapping(mapping_file: Path, feature_names: List[str]) -> pd.DataFrame:
    """844 original features -> 41 display groups (Sleep_Cov: 8 features -> 8 groups), checked against the SHAP feature order."""
    if FEATURE_COMB == "Sleep_Cov":
        mapping = pd.DataFrame({'feature': group_names, 'group_index': range(N_GROUPS), 'group': group_names})
    else:
        mapping = pd.read_csv(mapping_file, keep_default_na=False)
    if mapping['feature'].tolist() != list(feature_names):
        raise ValueError(f'SHAP feature names/order differ from the {FEATURE_COMB} group mapping.')
    groups = mapping[['group_index', 'group']].drop_duplicates().sort_values('group_index')
    if groups['group_index'].tolist() != list(range(N_GROUPS)) or groups['group'].tolist() != group_names:
        raise ValueError(f'The mapping does not contain the {N_GROUPS} display groups in the Fig 6/7 order.')
    return mapping

def group_explanation(exp: shap.Explanation, mapping: pd.DataFrame) -> shap.Explanation:
    """
    One column per display group:
    - values: signed SHAP summed within each group per participant (same aggregation as SHAP-IQ / Fig 6/7)
    - data  : within-cohort z-score of every feature, averaged within the group (beeswarm colour only)
    """
    values = np.asarray(exp.values, dtype=float)
    data = np.asarray(exp.data, dtype=float)
    if values.ndim != 2 or values.shape != data.shape or not np.isfinite(values).all():
        raise ValueError('Expected a finite participant x feature SHAP matrix with matching feature data.')
    group_index = mapping['group_index'].to_numpy()
    grouped_values = np.column_stack([values[:, group_index == g].sum(axis=1) for g in range(N_GROUPS)])
    if not np.allclose(grouped_values.sum(axis=1), values.sum(axis=1), rtol=1e-8, atol=1e-8):
        raise ValueError('Grouping did not conserve the participant SHAP totals.')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)   # all-NaN columns (e.g. PSG in San Diego)
        sd = np.nanstd(data, axis=0)
        z = (data - np.nanmean(data, axis=0)) / np.where(sd > 0, sd, np.nan)
        grouped_data = np.column_stack([np.nanmean(z[:, group_index == g], axis=1) for g in range(N_GROUPS)])
    return shap.Explanation(values=grouped_values, base_values=exp.base_values,
                            data=grouped_data, feature_names=list(group_names))

def grouped_table(gexp: shap.Explanation, mapping: pd.DataFrame) -> pd.DataFrame:
    """Group-level summary only (no participant values), sorted by importance."""
    vals = np.asarray(gexp.values)
    counts = mapping.groupby('group_index').size().reindex(range(N_GROUPS)).to_numpy()
    mas = np.abs(vals).mean(axis=0)
    df = pd.DataFrame({
        'group_index': np.arange(N_GROUPS), 'group': group_names,
        'label': [display_label(g) for g in group_names], 'block': block_of_group,
        'n_features': counts, 'n_participants': len(vals),
        'mean_abs_grouped_shap': mas, 'signed_mean_grouped_shap': vals.mean(axis=0),
        'percent_of_total': 100.0 * mas / mas.sum(),
    })
    df = df.sort_values(['mean_abs_grouped_shap', 'group_index'], ascending=[False, True]).reset_index(drop=True)
    df.insert(0, 'rank', np.arange(1, N_GROUPS + 1))
    if not np.isclose(df['percent_of_total'].sum(), 100.0):
        raise ValueError('Group percentages do not add up to 100.')
    return df

def check_against_saved(table: pd.DataFrame, cohort: str) -> None:
    """Local cohorts: the grouped importance must equal the tables behind the grouped barplot / Fig 6/7 subgroups."""
    if cohort == 'train':
        saved_file = shap_dir_for(MODEL, TARGET, FEATURE_COMB) / "grouped_SHIP_barplot" / "grouped_shap_bar_sorted.csv"
        column = 'mean_abs_aggregated_shap'
    else:
        saved_file = (OOCV_RESULTS_DIR / TARGET / f"{FEATURE_COMB}_no_DK" / RUN_ID / cohort
                      / "all_participants" / "grouped_shap_importance.csv")
        column = 'mean_abs_grouped_shap'
    saved = pd.read_csv(saved_file).set_index('group')
    expected = saved[column].reindex(table['group']).to_numpy()
    error = np.abs(expected - table['mean_abs_grouped_shap'].to_numpy())
    if (np.isnan(expected).any() or not np.allclose(expected, table['mean_abs_grouped_shap'], rtol=1e-8, atol=1e-10)
            or not (saved['n_participants'] == table['n_participants'].iloc[0]).all()):
        raise ValueError(f'{cohort}: grouped importance differs from {saved_file}')
    print(f"[check] {cohort}: matches {saved_file.name} (max error {error.max():.1e}) PASS")

def spearman_vs_shapiq(table: pd.DataFrame) -> float:
    """Fig 5 (AutoGluon SHAP) vs Fig 6/7 node size (surrogate SHAP-IQ, all participants), over the 41 groups."""
    shapiq_dir = MODEL_DIR / MODEL / TARGET / FEATURE_COMB / "SHAP-IQ_surrogate_new"
    nodes = pd.read_csv(shapiq_dir / "network_values_nodes.csv", dtype={'group': str})
    nodes = nodes[nodes['group'] == 'all'].set_index('player')['strength']
    if nodes.index.tolist() != group_names:
        raise ValueError('SHAP-IQ node order differs from the display groups.')
    importance = table.set_index('group')['mean_abs_grouped_shap'].reindex(group_names)
    rho = importance.corr(nodes, method='spearman')
    with open(shapiq_dir / "fidelity.json") as f:
        fidelity = json.load(f)
    result = {'target': TARGET, 'n_groups': N_GROUPS,
              'spearman_grouped_shap_vs_shapiq_node_strength': rho,
              'grouped_shap': 'mean |sum of signed AutoGluon SHAP within group| (SHIP, all participants)',
              'shapiq_node_strength': 'mean |main effect| of the XGBoost surrogate (network_values_nodes.csv, group == all)',
              'surrogate_fidelity': fidelity}
    with open(OUT_DIR / "fig5_vs_shapiq_spearman.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"[check] {TARGET}: Spearman rho (grouped SHAP vs SHAP-IQ node strength) = {rho:.3f}")
    return rho

# %%
# -------------------------------
# Plot: beeswarm + top-importance bar (grouped)
# -------------------------------
def plot_combined(exp: shap.Explanation,
                  title: str,
                  out_stem: Path,
                  feature_order: Optional[List[str]],
                  fig_size: Optional[Tuple[float, float]] = None,
                  max_display: int = 20) -> None:
    FS_TICK  = 12
    FS_LABEL = 14
    FS_TITLE = 14

    exp_ord = reindex_explanation(exp, feature_order)
    pretty_names = [display_label(n) for n in exp_ord.feature_names]
    label_block = {display_label(n): BLOCK_OF[n] for n in exp_ord.feature_names}

    imp = mean_abs_shap_by_feature(exp_ord).reindex(exp_ord.feature_names)
    imp_max = float(imp.max()) if imp.size else 1.0
    imp_map_raw = dict(zip(pretty_names, imp.values))
    denom = float(imp.sum()) if imp.size else 1.0  # all groups, not only the displayed ones

    sort_flag = False if feature_order else True

    shap.summary_plot(
        exp_ord,
        features=exp_ord.data,
        feature_names=pretty_names,
        plot_type="dot",
        sort=sort_flag,
        show=False,
        plot_size=(fig_size or (8, 10)),
        max_display=max_display,
    )
    ax1 = plt.gca()
    fig = ax1.figure
    fig.canvas.draw()

    yt = [t.get_text() for t in ax1.get_yticklabels()]
    pretty_shown = yt if any(yt) else pretty_names
    ax1.set_yticklabels(pretty_shown, fontsize=FS_TICK)
    ax1.tick_params(axis='x', labelsize=FS_TICK)
    ax1.set_xlabel("SHAP value (impact on model output)", fontsize=FS_LABEL)
    ax1.axvline(0.0, color='0.5', lw=0.8, alpha=0.6)
    for col in ax1.collections:
        col.set_zorder(3)

    ax2 = ax1.twiny()
    shap.summary_plot(
        exp_ord,
        features=exp_ord.data,
        feature_names=pretty_names,
        plot_type="bar",
        sort=sort_flag,
        show=False,
        plot_size=(fig_size or (8, 10)),
        max_display=max_display,
    )
    # bars coloured by feature block (matched to the row by y position)
    yticks = ax1.get_yticks()
    for b in ax2.patches:
        i = int(np.argmin(np.abs(yticks - (b.get_y() + b.get_height() / 2))))
        b.set_facecolor(BLOCK_COLORS[label_block[pretty_shown[i]]])
        b.set_alpha(0.22)
        b.set_zorder(0)

    ax2.set_xlim(0, imp_max * 1.05)
    ax2.set_xlabel(f"Mean |{SHAP_NAME} value| (feature importance)", fontsize=FS_LABEL)
    ax2.xaxis.set_label_position('top')
    ax2.xaxis.tick_top()
    ax2.tick_params(axis='x', labelsize=FS_TICK)
    ax2.set_ylim(ax1.get_ylim())
    yhi = ax2.get_ylim()[1]
    ax2.axhline(y=yhi, color='gray', linestyle='-', linewidth=0.8, alpha=0.6)

    cbar_ax = None
    for a in fig.axes:
        if a is ax1 or a is ax2:
            continue
        ylabel = (a.get_ylabel() or "").strip().lower()
        if ylabel.startswith("feature value"):
            cbar_ax = a
            break
    if cbar_ax is not None:
        cbar_ax.tick_params(labelsize=FS_TICK)
        cbar_ax.set_ylabel("Feature value (within-group mean z)" if FEATURE_COMB == "Sleep_Cov_Brain" else "Feature value",
                           fontsize=FS_LABEL)

    NUM_COL_FRAC   = 0.06  # 0.08
    GAP_FRAC       = 0.04  # 0.02
    VALUE_FMT      = "{:.2f}"  # "{:.2f}"
    PCT_FMT        = "{:.1f}%"  # "{:.2f}%"
    COLOR_VALUE    = "#2B6CB0"
    COLOR_PCT      = "#C53030"

    ax1_bb = ax1.get_position()
    ax1_x0, ax1_y0, ax1_w, ax1_h = ax1_bb.x0, ax1_bb.y0, ax1_bb.width, ax1_bb.height
    num_w = ax1_w * NUM_COL_FRAC
    gap_w = ax1_w * GAP_FRAC

    if cbar_ax is not None:
        cbar_bb = cbar_ax.get_position()
        gap = cbar_bb.x0 - (ax1_x0 + ax1_w)
        needed = num_w + gap_w
        if gap < needed:
            shrink = needed - gap
            new_w = max(ax1_w - shrink, 0.05)
            ax1.set_position([ax1_x0, ax1_y0, new_w, ax1_h])
            ax2.set_position(ax1.get_position())
            ax1_bb = ax1.get_position()
            ax1_x0, ax1_y0, ax1_w, ax1_h = ax1_bb.x0, ax1_bb.y0, ax1_bb.width, ax1_bb.height
        num_left = cbar_ax.get_position().x0 - (num_w + gap_w)
    else:
        num_left = ax1_x0 + ax1_w + gap_w

    ax_num = fig.add_axes([num_left, ax1_y0, num_w, ax1_h])
    ax_num.patch.set_alpha(0.0)
    ax_num.set_xlim(0, 1)
    ax_num.set_ylim(ax1.get_ylim())
    ax_num.yaxis.set_visible(False)
    ax_num.xaxis.set_visible(False)
    for sp in ax_num.spines.values():
        sp.set_visible(False)

    txt_tr = transforms.blended_transform_factory(ax_num.transAxes, ax1.transData)
    n_rows = min(len(pretty_shown), len(yticks))
    row_step = abs(yticks[1] - yticks[0]) if n_rows >= 2 else 1.0
    dy = 0.18 * row_step

    pcts = [(100.0 * float(imp_map_raw.get(pretty_shown[i], 0.0)) / denom) if denom > 0 else 0.0
            for i in range(n_rows)]

    x_left = 0.02
    for i in range(n_rows):
        label = pretty_shown[i]
        y = yticks[i]
        val = float(imp_map_raw.get(label, 0.0))
        ax_num.text(x_left, y + dy, VALUE_FMT.format(val),
                    transform=txt_tr, ha="left", va="center",
                    fontsize=FS_TICK-3, color=COLOR_VALUE)
        ax_num.text(x_left, y - dy, PCT_FMT.format(pcts[i]),
                    transform=txt_tr, ha="left", va="center",
                    fontsize=FS_TICK-3, color=COLOR_PCT)

    n_other = len(exp_ord.feature_names) - n_rows
    if n_other > 0:
        ax1.text(0.0, -0.11, f"Other {n_other} groups: {100.0 - float(np.sum(pcts)):.1f}% of total",
                 transform=ax1.transAxes, ha="left", va="top", fontsize=FS_TICK-1, color=COLOR_PCT)

    # y labels coloured by feature block (after both summary plots have set the shared ticks)
    fig.canvas.draw()
    for t in ax1.get_yticklabels():
        t.set_color(BLOCK_COLORS[label_block[t.get_text()]])

    plt.suptitle(title, fontsize=FS_TITLE)
    plt.tight_layout()

    if SAVE_PNG:
        plt.savefig(str(out_stem) + ".png", dpi=DPI, bbox_inches="tight")
    if SAVE_SVG:
        plt.savefig(str(out_stem) + ".svg", format="svg", bbox_inches="tight")
    if SHOW_FIG:
        plt.show()
    plt.close()

# %%
# -------------------------------
# Plot: cross-cohort heatmap (% of total grouped SHAP)
# -------------------------------
def plot_heatmap(tables: dict, out_stem: Path) -> pd.DataFrame:
    FS_TICK  = 9
    FS_LABEL = 11

    columns = []
    for t, cohorts in HEATMAP_COLUMNS.items():
        if columns:
            columns.append(None)   # gap between targets
        columns += [(t, c) for c in cohorts if (t, c) in tables]

    M = np.full((N_GROUPS, len(columns)), np.nan)
    headers, records = [], []
    for j, key in enumerate(columns):
        if key is None:
            headers.append("")
            continue
        t, cohort = key
        tab = tables[key].set_index('group').reindex(group_names)
        M[:, j] = tab['percent_of_total'].to_numpy()
        n = int(tab['n_participants'].iloc[0])
        rho = np.nan
        if cohort != 'train' and (t, 'train') in tables:
            ref = tables[(t, 'train')].set_index('group')['percent_of_total'].reindex(group_names)
            rho = tab['percent_of_total'].corr(ref, method='spearman')
        headers.append(f"{SITE_LABEL.get(cohort, cohort)}\nn = {n}" + (f"\nρ = {rho:.2f}" if np.isfinite(rho) else ""))
        for g, row in tab.iterrows():
            records.append({'target': t, 'cohort': cohort, 'site': SITE_LABEL.get(cohort, cohort), 'n_participants': n,
                            'group': g, 'label': row['label'], 'block': row['block'],
                            'mean_abs_grouped_shap': row['mean_abs_grouped_shap'],
                            'percent_of_total': row['percent_of_total'], 'spearman_vs_greifswald': rho})

    fig, ax = plt.subplots(figsize=(0.9 * len(columns) + 3.4, max(0.25 * N_GROUPS + 1.25, 4.5)))  # 11.5 for 41 groups
    cmap = mpl.colormaps['Reds'].copy()
    cmap.set_bad('white')
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=float(np.nanmax(M)))
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect='auto')
    for i in range(N_GROUPS):
        for j in range(len(columns)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha='center', va='center', fontsize=FS_TICK - 1,
                        color='white' if norm(M[i, j]) > 0.6 else 'black')

    ax.set_xticks(range(len(columns)), headers, fontsize=FS_TICK)
    ax.xaxis.tick_top()
    ax.tick_params(axis='x', length=0)
    ax.set_yticks(range(N_GROUPS), [display_label(g) for g in group_names], fontsize=FS_TICK)
    for tick, block in zip(ax.get_yticklabels(), block_of_group):
        tick.set_color(BLOCK_COLORS[block])
    ax.tick_params(axis='y', length=0, pad=14)
    # block colour strip left of the heatmap (between labels and cells), white lines between blocks
    for i, block in enumerate(block_of_group):
        ax.add_patch(Rectangle((-0.5 - 0.13, i - 0.5), 0.10, 1.0, facecolor=BLOCK_COLORS[block],
                               edgecolor='none', clip_on=False))
    for boundary in np.flatnonzero(np.array(block_of_group[1:]) != np.array(block_of_group[:-1])):
        ax.axhline(boundary + 0.5, color='white', linewidth=2)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # target names above the column headers
    tr = transforms.offset_copy(transforms.blended_transform_factory(ax.transData, ax.transAxes),
                                fig=fig, y=46, units='points')   # just above the 3-line column headers
    for t in HEATMAP_COLUMNS:
        js = [j for j, key in enumerate(columns) if key is not None and key[0] == t]
        if js:
            ax.text(np.mean(js), 1.0, t, transform=tr, ha='center', va='bottom',
                    fontsize=FS_LABEL, fontweight='bold')

    cbar = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.025 * 11.5 / fig.get_figheight(),
                        pad=0.02 * 11.5 / fig.get_figheight(), aspect=25)
    cbar.set_ticks([t for t in [0, 1, 2.5, 5, 10, 15, 20, 30, 40, 60, 80] if t <= norm.vmax])
    cbar.set_label(f"% of total mean |{SHAP_NAME}|", fontsize=FS_LABEL)
    cbar.ax.tick_params(labelsize=FS_TICK)

    if SAVE_PNG:
        fig.savefig(str(out_stem) + ".png", dpi=DPI, bbox_inches="tight")
    if SAVE_SVG:
        fig.savefig(str(out_stem) + ".svg", format="svg", bbox_inches="tight")
    if SHOW_FIG:
        plt.show()
    plt.close(fig)
    return pd.DataFrame(records)

# %%
"""
run of plot_combined (one figure + one group-level csv per cohort)
"""
if not args.heatmap:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = [args.site] if args.site else COHORTS_BY_TARGET[TARGET]
    for cohort in cohorts:
        pkl_path = shap_pickle_path(cohort)
        if not pkl_path.exists():
            print(f"[skip] Missing SHAP for {cohort}: {pkl_path}")
            continue

        exp = load_explanation(pkl_path)
        mapping = load_mapping(MAPPING_FILE, list(exp.feature_names))
        gexp = group_explanation(exp, mapping)
        table = grouped_table(gexp, mapping)
        if args.shap_file is None and FEATURE_COMB == "Sleep_Cov_Brain":   # saved grouped tables / SHAP-IQ exist only for Sleep_Cov_Brain
            check_against_saved(table, cohort)
            if cohort == 'train':
                spearman_vs_shapiq(table)

        pretty_site = SITE_LABEL.get(cohort, cohort)
        concrete_t = concrete_target_for_site(cohort, TARGET)
        title = f"{pretty_site} – {pretty_target_label(concrete_t)} ({TITLE_TAG})"
        out_stem = OUT_DIR / f"{MODEL}_{TARGET}_{FEATURE_COMB}_SHAP_grouped_{cohort}"
        table.to_csv(str(out_stem) + ".csv", index=False)
        displays = {"": MAX_DISPLAY}
        if PLOT_ALL_GROUPS and N_GROUPS > MAX_DISPLAY:
            displays[f"_all{N_GROUPS}"] = N_GROUPS
        for suffix, max_display in displays.items():
            n_rows = min(max_display, N_GROUPS)
            plot_combined(gexp, title, out_stem.with_name(out_stem.name + suffix), feature_order=None,
                          fig_size=(9, 0.3 * n_rows + 2.5), max_display=max_display)
            print(f"[ok] {out_stem}{suffix}.png")

# %%
"""
run of plot_heatmap (reads the saved csv files of both targets; EMC csv goes to plots_grouped_41/EMC/)
"""
if args.heatmap:
    tables = {}
    for t, cohorts in HEATMAP_COLUMNS.items():
        for cohort in cohorts:
            csv_dir = shap_dir_for(MODEL, t, FEATURE_COMB) / PLOT_DIR / ('EMC' if cohort == 'EMC' else '')
            csv_path = csv_dir / f"{MODEL}_{t}_{FEATURE_COMB}_SHAP_grouped_{cohort}.csv"
            if not csv_path.exists():
                print(f"[warning] {t} {cohort}: no grouped table yet, column skipped ({csv_path})")
                continue
            tables[(t, cohort)] = pd.read_csv(csv_path)
    HEATMAP_DIR.mkdir(parents=True, exist_ok=True)
    out_stem = HEATMAP_DIR / f"{MODEL}_{FEATURE_COMB}_SHAP_grouped_percent_heatmap"
    summary = plot_heatmap(tables, out_stem)
    summary.to_csv(str(out_stem) + ".csv", index=False)
    print(f"[ok] {out_stem}.png")
