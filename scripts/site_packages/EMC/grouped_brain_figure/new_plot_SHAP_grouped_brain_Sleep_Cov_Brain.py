from enigma_sleep_cognition.paths import PROJECT_ROOT
import os
import sys
import pickle
import argparse
import contextlib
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
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize

from pyvirtualdisplay import Display

# --- surfplot/brainspace stack (same as new_plot_SHAP_brain_no_DK.py) ---
from neuromaps.datasets import fetch_fslr
from brainspace.datasets import load_parcellation
from surfplot import Plot
from brainspace.utils.parcellation import map_to_labels
from brainspace.mesh.mesh_io import read_surface as _bs_read_surface
from brainspace.plotting.surface_plotting import plot_surf as _bs_plot_surf
from nilearn.datasets import fetch_atlas_schaefer_2018
import enigmatoolbox

# -------------------------------
# Headless display helper (safe no-op if DISPLAY is present)
# -------------------------------
@contextlib.contextmanager
def _virtual_display(size=(1600, 1200)):
    disp = None
    need_vdisplay = (os.environ.get("DISPLAY") in (None, "", ":0") or os.environ.get("CI") == "true")
    if need_vdisplay:
        disp = Display(visible=0, size=size)  # requires Xvfb on the server
        disp.start()
    try:
        yield
    finally:
        if disp is not None:
            disp.stop()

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
# Arguments
# -------------------------------
parser = argparse.ArgumentParser(description='Grouped SHAP of the Sleep_Cov_Brain model in one figure: beeswarm + importance '
                                             'of the non-brain and off-mesh subcortical groups (top), '
                                             'cortical networks and subcortical structures on brain maps (bottom).')
parser.add_argument('target', type=str, nargs='?', default='Stroop', choices=['Stroop', 'Memory'],
                    help='Prediction target. Default: Stroop')
parser.add_argument('--site', type=str, default=None,
                    help='Run one cohort only (e.g. EMC). Default: all validated cohorts of the target.')
parser.add_argument('--shap_file', type=str, default=None,
                    help='SHAP explanation pickle (default: the local AutoGluon_no_DK explanation of the cohort).')
parser.add_argument('--mapping_file', type=str, default=None,
                    help='844-feature to 41-group mapping (default: shapiq/grouped_SHIP_v2/feature_group_mapping.csv).')
parser.add_argument('--output_dir', type=str, default=None,
                    help='Output folder (default: <model>/SHAP/plots_grouped_brain).')
parser.add_argument('--show', action='store_true', help='Display figures as well as saving them.')
args = parser.parse_args()
if args.shap_file and not args.site:
    parser.error('--shap_file needs --site (e.g. --site EMC).')

# %%
# -------------------------------
# Config
# -------------------------------
MODEL_DIR = Path(PROJECT_ROOT + "/Code/Out-of-sample_validation/models")
MODEL  = "AutoGluon_no_DK"
TARGET = args.target              # 'Stroop' or 'Memory'
FEATURE_COMB = "Sleep_Cov_Brain"

# Cohorts per target: only cohorts where the Sleep_Cov_Brain model validated
COHORTS_BY_TARGET = {
    "Stroop": ['train', 'VETSA', 'Liege'],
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

MAPPING_FILE = (Path(args.mapping_file) if args.mapping_file
                else MODEL_DIR / MODEL / TARGET / FEATURE_COMB / "shapiq" / "grouped_SHIP_v2" / "feature_group_mapping.csv")
GROUPED_DIR = MODEL_DIR / MODEL / TARGET / FEATURE_COMB / "SHAP" / "plots_grouped_41"   # tables of new_plot_SHAP_grouped_Sleep_Cov_Brain.py
OUT_DIR = Path(args.output_dir) if args.output_dir else MODEL_DIR / MODEL / TARGET / FEATURE_COMB / "SHAP" / "plots_grouped_brain"
SURF_DIR = OUT_DIR / "surfaces"

# ---- ENIGMA subcortex meshes of the installed enigmatoolbox (same files as new_plot_SHAP_brain_no_DK.py) ----
SCTX_DIR = Path(enigmatoolbox.__file__).parent / "datasets" / "surfaces"
SCTX_LH = SCTX_DIR / "sctx_lh.gii"
SCTX_RH = SCTX_DIR / "sctx_rh.gii"

# ---- canonical order expected by ENIGMA plots (16 entries) ----
SUBCORT16_ORDER = [
    "L_accumbens","L_amygdala","L_caudate","L_hippocampus",
    "L_pallidum","L_putamen","L_thalamus","L_ventricles",
    "R_accumbens","R_amygdala","R_caudate","R_hippocampus",
    "R_pallidum","R_putamen","R_thalamus","R_ventricles",
]

# Plot settings
def truncate_cmap(cmap='Reds', start=0.30, end=1.0, n=256):   # same as new_plot_SHAP_brain_no_DK.py
    base = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    new = LinearSegmentedColormap.from_list(
        f'{getattr(base, "name", "cmap")}_trunc_{start:.2f}_{end:.2f}',
        base(np.linspace(start, end, n))
    )
    return new
# brain parts in one colour family, as the brain labels in the beeswarm; near-white end dropped so small values stay visible
CMAP_BRAIN = truncate_cmap('Purples', start=0.15, end=1.0)
OUTLINE_CMAP = ListedColormap(['#4D4D4D'])   # network borders on the cortex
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
N_GROUPS = len(group_names)
BLOCK_OF = dict(zip(group_names, block_of_group))
NONBRAIN = group_names[:8]

# label colours: sleep and demographics (+ depressive score) separately; brain parts in one colour family (purples)
BLOCK_COLORS = {'Sleep': '#1B7837', 'Demographics & depression': '#B35806',
                'Brain: CT': '#3F007D', 'Brain: SA': '#6A51A3', 'Brain: Subcortical': '#9E7BC4'}

# ASEG groups on the ENIGMA subcortex mesh (bilateral: same value left and right) and the rest (beeswarm)
MESH_GROUPS = {'Accumbens-area': 'accumbens', 'Amygdala': 'amygdala', 'Caudate': 'caudate',
               'Hippocampus': 'hippocampus', 'Pallidum': 'pallidum', 'Putamen': 'putamen',
               'Thalamus': 'thalamus', 'Lateral-Ventricle': 'ventricles'}
STRIP_GROUPS = ['Inf-Lat-Vent', 'Cerebellum-White-Matter', 'Cerebellum-Cortex', 'VentralDC', 'vessel',
                'Corpus-callosum', '3rd-Ventricle', '4th-Ventricle', 'Brain-Stem', 'CSF', '5th-Ventricle']
if sorted(list(MESH_GROUPS) + STRIP_GROUPS) != sorted(bilateral_structures + ['Corpus-callosum'] + midline_structures):
    raise ValueError('Mesh + off-mesh groups must cover the 19 subcortical groups exactly once.')

# top: beeswarm rows (19 groups); bottom: brain maps (22 groups)
BEESWARM_GROUPS = NONBRAIN + STRIP_GROUPS
MAP_GROUPS = [g for g in group_names if BLOCK_OF[g] in ('Brain: CT', 'Brain: SA')] + list(MESH_GROUPS)
if sorted(BEESWARM_GROUPS + MAP_GROUPS) != sorted(group_names):
    raise ValueError('Beeswarm + brain-map groups must cover the 41 groups exactly once.')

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
    """844 original features -> 41 display groups, checked against the SHAP feature order."""
    mapping = pd.read_csv(mapping_file, keep_default_na=False)
    if mapping['feature'].tolist() != list(feature_names):
        raise ValueError('SHAP feature names/order differ from the 844-feature group mapping.')
    groups = mapping[['group_index', 'group']].drop_duplicates().sort_values('group_index')
    if groups['group_index'].tolist() != list(range(N_GROUPS)) or groups['group'].tolist() != group_names:
        raise ValueError('The mapping does not contain the 41 display groups in the Fig 6/7 order.')
    return mapping

def group_explanation(exp: shap.Explanation, mapping: pd.DataFrame) -> shap.Explanation:
    """
    41-column explanation:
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

def grouped_csv_path(cohort: str) -> Path:
    return GROUPED_DIR / f"{MODEL}_{TARGET}_{FEATURE_COMB}_SHAP_grouped_{cohort}.csv"

def check_against_grouped_csv(table: pd.DataFrame, cohort: str) -> None:
    """The recomputed 41-group table must equal the table behind the 41-group figures and the Fig 5c heatmap."""
    saved = pd.read_csv(grouped_csv_path(cohort)).set_index('group').reindex(table['group'])
    error = 0.0
    for column in ['mean_abs_grouped_shap', 'percent_of_total']:
        expected = saved[column].to_numpy()
        if np.isnan(expected).any() or not np.allclose(expected, table[column], rtol=1e-8, atol=1e-10):
            raise ValueError(f'{cohort}: {column} differs from {grouped_csv_path(cohort)}')
        error = max(error, float(np.abs(expected - table[column].to_numpy()).max()))
    print(f"[check] {cohort}: matches {grouped_csv_path(cohort).name} (max error {error:.1e}) PASS")

def brain_color_range(pct: pd.Series, cohort: str) -> Tuple[float, float]:
    """One colour range for all brain maps of the cohort (as in new_plot_SHAP_brain_no_DK.py): 0 .. max % of the mapped groups."""
    vmax = float(pct.reindex(MAP_GROUPS).max())
    print(f"[cm-range] {cohort}: brain colour range = (0, {vmax:.2f}) % of total")
    return (0.0, vmax)

def schaefer_networks(mapping: pd.DataFrame) -> np.ndarray:
    """
    Yeo-7 network of every Schaefer-400 parcel (LH 1..200, RH 1..200 = brainspace labels 1..400),
    checked against the CT and SA features and groups of the mapping.
    """
    atlas = fetch_atlas_schaefer_2018(n_rois=400, yeo_networks=7, verbose=0)
    labels = [l.decode() if isinstance(l, bytes) else l for l in atlas['labels']]
    tokens = [l.split('_', 1)[1] for l in labels if not l.lower().startswith('background')]  # e.g. 'LH_Vis_1'
    parcel_net = np.array([t.split('_')[1] for t in tokens])
    if len(tokens) != 400 or set(parcel_net) != set(networks):
        raise ValueError('Unexpected Schaefer-400 7-network labels.')
    for measure in ['thickness', 'area']:
        rows = mapping[mapping['measure'] == measure]
        expected = pd.Series([f'{n}_{measure}' for n in parcel_net], index=[f'{t}_{measure}' for t in tokens])
        if sorted(rows['feature']) != sorted(expected.index) or (rows.set_index('feature')['group'] != expected.reindex(rows['feature'])).any():
            raise ValueError(f'Schaefer {measure} features/groups of the mapping differ from the atlas labels.')
    return parcel_net

def network_vertex_data(values_by_net: dict, parcel_net: np.ndarray) -> dict:
    """
    Paint each network value on all its parcels and map to fsLR (Conte69) vertices.
    map_to_labels assigns values by label position, so the parcel labels are passed explicitly
    (brainspace Schaefer-400: LH labels 1..200, RH labels 201..400).
    """
    labL, labR = load_parcellation('schaefer', scale=400, join=False)
    labL, labR = np.asarray(labL, dtype=int), np.asarray(labR, dtype=int)
    vals = np.array([values_by_net[n] for n in parcel_net], dtype=float)
    lh_data = map_to_labels(vals[:200], labL, mask=labL > 0, fill=np.nan, source_lab=np.arange(1, 201)).astype(float)
    rh_data = map_to_labels(vals[200:], labR, mask=labR > 0, fill=np.nan, source_lab=np.arange(201, 401)).astype(float)
    for lab, data in [(labL, lh_data), (labR, rh_data)]:
        for k in np.unique(lab[lab > 0]):
            if not np.allclose(data[lab == k], vals[k - 1]):
                raise ValueError(f'Schaefer parcel {k} did not receive its network value.')
    return {'left': lh_data, 'right': rh_data}

def subcortical_vector16(pct: pd.Series) -> np.ndarray:
    """ENIGMA 16-structure vector (L then R) from the bilateral ASEG groups on the mesh."""
    struct_value = {struct: float(pct[group]) for group, struct in MESH_GROUPS.items()}
    return np.array([struct_value[name.split('_', 1)[1]] for name in SUBCORT16_ORDER], dtype=float)

def crop_image(img: np.ndarray, pad: int = 12) -> np.ndarray:
    """Remove the white/transparent margin around a rendered brain screenshot."""
    alpha = img[..., 3] if img.shape[-1] == 4 else np.ones(img.shape[:2])
    keep = (alpha > 0.05) & (img[..., :3].min(axis=-1) < 0.98)
    rows, cols = np.flatnonzero(keep.any(axis=1)), np.flatnonzero(keep.any(axis=0))
    return img[max(rows[0] - pad, 0):rows[-1] + pad + 1, max(cols[0] - pad, 0):cols[-1] + pad + 1]

# -------- ENIGMA subcortex helpers (copied from new_plot_SHAP_brain_no_DK.py) --------
def subcorticalvertices(subcortical_values=None):
    """
    Expand 16 region values into per-vertex data for the ENIGMA subcortex mesh.
    Order must be:
    L_accumbens, L_amygdala, L_caudate, L_hippocampus, L_pallidum, L_putamen, L_thalamus, L_ventricles,
    R_accumbens, R_amygdala, R_caudate, R_hippocampus, R_pallidum, R_putamen, R_thalamus, R_ventricles
    """
    numvertices = [867,1419,3012,3784,1446,4003,3726,7653,  838,1457,3208,3742,1373,3871,3699,7180]
    data = []
    if isinstance(subcortical_values, np.ndarray):
        for ii in range(16):
            data.append(np.tile(subcortical_values[ii], (numvertices[ii], 1)))
        data = np.vstack(data).flatten()
    return data

def plot_subcortical(array_name=None,
                     ventricles=True,
                     color_bar=False,
                     color_range=None,
                     cmap="Reds",
                     nan_color=(1,1,1,0),
                     zoom=1.3,
                     background=(1,1,1),
                     size=(1200,300),
                     interactive=False,
                     embed_nb=True,
                     screenshot=True,
                     filename=None,
                     transparent_bg=True,
                     scale=(1,1),
                     **kwargs):

    if not (SCTX_LH.exists() and SCTX_RH.exists()):
        raise FileNotFoundError(f"sctx meshes not found at {SCTX_LH} / {SCTX_RH}")

    surf_lh = _bs_read_surface(str(SCTX_LH))
    surf_rh = _bs_read_surface(str(SCTX_RH))
    n_pts_lh, n_pts_rh = surf_lh.n_points, surf_rh.n_points
    n_pts_tot = n_pts_lh + n_pts_rh

    layout4 = ["lh","lh","rh","rh"]
    view4   = ["lateral","medial","lateral","medial"]
    surfs   = {"lh": surf_lh, "rh": surf_rh}

    def _ensure_vertex_vec(vec_or_regionvals):
        """Accept a 16/14-len region vector OR an already-vertex vector; return vertex vec len==n_pts_tot."""
        v = np.asarray(vec_or_regionvals)
        if v.ndim != 1:
            raise ValueError("Only 1D vectors are accepted here.")
        if v.size == 16 and ventricles:
            return np.asarray(subcorticalvertices(v))
        if v.size == 14 and not ventricles:
            tmp = np.empty(16); tmp[:] = np.nan
            tmp[:7]  = v[:7]
            tmp[8:15] = v[7:]
            return np.asarray(subcorticalvertices(tmp))
        if v.size == n_pts_tot:
            return v
        raise ValueError(f"Unexpected vector length {v.size}; "
                         f"expected 16 (ventricles=True), 14 (ventricles=False), or {n_pts_tot} vertices.")

    def _append_vec_to_meshes(vec):
        """Append per-vertex data to LH/RH and return the array name (string)."""
        name = surf_lh.append_array(vec[:n_pts_lh], at="p")
        surf_rh.append_array(vec[n_pts_lh:], name=name, at="p")
        return name

    # single map only in this script
    vec = _ensure_vertex_vec(np.asarray(array_name))
    name_arg = _append_vec_to_meshes(vec)

    # render
    return _bs_plot_surf(
        surfs,
        [layout4],
        array_name=name_arg,
        color_bar=('right' if color_bar else False),
        color_range=color_range,
        cmap=cmap,
        nan_color=nan_color,
        view=view4,
        share="r",
        zoom=zoom,
        background=background,
        size=size,
        interactive=interactive,
        embed_nb=embed_nb,
        screenshot=screenshot,
        filename=filename,
        transparent_bg=transparent_bg,
        scale=scale,
        **kwargs,
    )

# %%
# -------------------------------
# Plot: beeswarm + importance bar (19 groups off the brain maps, % of all 41 groups)
# -------------------------------
def plot_combined(exp: shap.Explanation,
                  title: str,
                  feature_order: Optional[List[str]],
                  denom: float,
                  fig_size: Optional[Tuple[float, float]] = None,
                  max_display: int = 20) -> plt.Figure:
    """Top part of the figure; returned unsaved so that add_brain_maps can extend it downwards."""
    FS_TICK  = 12
    FS_LABEL = 14
    FS_TITLE = 14

    exp_ord = reindex_explanation(exp, feature_order)
    pretty_names = [display_label(n) for n in exp_ord.feature_names]
    label_block = {display_label(n): BLOCK_OF[n] for n in exp_ord.feature_names}

    imp = mean_abs_shap_by_feature(exp_ord).reindex(exp_ord.feature_names)
    imp_max = float(imp.max()) if imp.size else 1.0
    imp_map_raw = dict(zip(pretty_names, imp.values))
    # denom: sum over all 41 groups (brain groups included), so % match the heatmap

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
    ax2.set_xlabel("Mean |grouped SHAP value| (feature importance)", fontsize=FS_LABEL)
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
        cbar_ax.set_ylabel("Feature value (within-group mean z)", fontsize=FS_LABEL)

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

    # share of the groups shown on the brain maps, below the x-axis label
    brain_pct = 100.0 * (denom - float(imp.sum())) / denom
    foot_tr = transforms.offset_copy(ax1.transAxes, fig=fig, y=-52, units='points')
    ax1.text(0.0, 0.0, f"Brain maps ({N_GROUPS - len(exp_ord.feature_names)} groups, below): {brain_pct:.1f}% of total",
             transform=foot_tr, ha="left", va="top", fontsize=FS_TICK-1, color=COLOR_PCT)

    # y labels coloured by feature block (after both summary plots have set the shared ticks)
    fig.canvas.draw()
    for t in ax1.get_yticklabels():
        t.set_color(BLOCK_COLORS[label_block[t.get_text()]])

    plt.suptitle(title, fontsize=FS_TITLE)
    plt.tight_layout()
    return fig

# %%
# -------------------------------
# Plot: brain maps (22 groups: CT and SA networks, subcortex mesh)
# -------------------------------
def render_cortex(data_lr: dict, outline_lr: dict, out_png: Path,
                  color_range: Tuple[float, float], size: Tuple[int, int] = (1600, 800)) -> None:
    """Schaefer-400 parcels coloured by their network value on fsLR, with network borders."""
    fslr = fetch_fslr()
    lh_surf, rh_surf = fslr["inflated"]
    with _virtual_display(size=(max(size[0], 1200), max(size[1], 600))):
        p = Plot(lh_surf, rh_surf, size=size, zoom=1.2, layout='row')
        p.add_layer(data=data_lr, cmap=CMAP_BRAIN, cbar=False, color_range=color_range)
        p.add_layer(data=outline_lr, cmap=OUTLINE_CMAP, as_outline=True, cbar=False)
        fig = p.build()
        fig.savefig(str(out_png), dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"[ok] saved cortical surface (surfplot fsLR) -> {out_png}")

def render_subcortex(v16: np.ndarray, out_png: Path,
                     color_range: Tuple[float, float], size: Tuple[int, int] = (1200, 300)) -> None:
    with _virtual_display(size=(max(size[0], 800), max(size[1], 300))):
        plot_subcortical(
            array_name=v16,
            ventricles=True,
            size=size,
            zoom=1.0,
            color_range=color_range,
            cmap=CMAP_BRAIN,
            embed_nb=True,
            screenshot=True,
            filename=str(out_png),
            transparent_bg=True,
        )
    print(f"[ok] saved subcortical surface -> {out_png}")

def add_brain_maps(fig: plt.Figure, table: pd.DataFrame, images: dict, color_range: Tuple[float, float],
                   out_stem: Path) -> None:
    """Extend the beeswarm figure downwards with the brain maps (CT, SA networks; subcortex mesh) and save it."""
    FS_TICK  = 12
    FS_LABEL = 14

    pct = table.set_index('group')['percent_of_total']
    block_pct = table.groupby('block')['percent_of_total'].sum()
    cmap = CMAP_BRAIN
    norm = Normalize(vmin=color_range[0], vmax=color_range[1])

    rows = [(f"Cortical thickness, 7 networks: {block_pct['Brain: CT']:.1f}% of total",
             images['CT'], 1.0, BLOCK_COLORS['Brain: CT']),
            (f"Surface area, 7 networks: {block_pct['Brain: SA']:.1f}% of total",
             images['SA'], 1.0, BLOCK_COLORS['Brain: SA']),
            (f"Subcortical volumes, {len(MESH_GROUPS)} structures: {pct.reindex(list(MESH_GROUPS)).sum():.1f}% of total",
             images['Subcortex'], 0.75, BLOCK_COLORS['Brain: Subcortical'])]

    # layout in inches: content box of the beeswarm part, then the rows below it
    GAP, TITLE_H, ROW_GAP, CBAR_GAP, CBAR_H, BOTTOM = 0.45, 0.4, 0.2, 0.3, 0.14, 0.6
    fig.canvas.draw()
    W, H_top = fig.get_size_inches()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    x_mid, width = bb.x0 + bb.width / 2, bb.width
    heights = [frac * width * img.shape[0] / img.shape[1] for _, img, frac, _ in rows]
    brain_h = sum(TITLE_H + h + ROW_GAP for h in heights) + CBAR_GAP + CBAR_H + BOTTOM
    H_bot = max(GAP + brain_h - bb.y0, 0.0)
    H = H_top + H_bot

    # enlarge the figure and move the beeswarm part up (its layout in inches is unchanged);
    # positions are read first because set_position also moves the twiny sibling
    positions = [(ax, ax.get_position()) for ax in fig.axes]
    fig.set_size_inches(W, H)
    for ax, p in positions:
        ax.set_position([p.x0, (p.y0 * H_top + H_bot) / H, p.width, p.height * H_top / H])
    if fig._suptitle is not None:
        fig._suptitle.set_y((fig._suptitle.get_position()[1] * H_top + H_bot) / H)

    # brain rows: title (left-aligned with the beeswarm part), then the rendered surfaces
    y = H_bot + bb.y0 - GAP
    for (name, img, frac, color), h in zip(rows, heights):
        y -= TITLE_H
        fig.text(bb.x0 / W, (y + 0.08) / H, name, ha='left', va='bottom', fontsize=FS_LABEL, color=color)
        y -= h
        w = frac * width
        ax = fig.add_axes([(x_mid - w / 2) / W, y / H, w / W, h / H])
        ax.imshow(img)
        ax.axis('off')
        y -= ROW_GAP

    # shared colour bar of the brain maps
    y -= CBAR_GAP + CBAR_H
    ax_c = fig.add_axes([(x_mid - 0.25 * width) / W, y / H, 0.5 * width / W, CBAR_H / H])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax_c, orientation='horizontal')
    cb.set_label("% of total mean |grouped SHAP|", fontsize=FS_TICK)
    cb.ax.tick_params(labelsize=FS_TICK-2)

    if SAVE_PNG:
        fig.savefig(str(out_stem) + ".png", dpi=DPI, bbox_inches="tight")
    if SAVE_SVG:
        fig.savefig(str(out_stem) + ".svg", format="svg", bbox_inches="tight")
    if SHOW_FIG:
        plt.show()
    plt.close(fig)

# %%
"""
run (one figure per cohort: beeswarm on top, brain maps below)
"""
OUT_DIR.mkdir(parents=True, exist_ok=True)
SURF_DIR.mkdir(parents=True, exist_ok=True)
cohorts = [args.site] if args.site else COHORTS_BY_TARGET[TARGET]
parcel_net = None
for cohort in cohorts:
    pkl_path = shap_pickle_path(cohort)
    if not pkl_path.exists():
        print(f"[skip] Missing SHAP for {cohort}: {pkl_path}")
        continue

    exp = load_explanation(pkl_path)
    mapping = load_mapping(MAPPING_FILE, list(exp.feature_names))
    if parcel_net is None:
        parcel_net = schaefer_networks(mapping)
        outline_lr = network_vertex_data({n: i + 1 for i, n in enumerate(networks)}, parcel_net)
    gexp = group_explanation(exp, mapping)
    table = grouped_table(gexp, mapping)
    if args.shap_file is None:   # the 41-group tables exist only for the local cohorts
        check_against_grouped_csv(table, cohort)
    pct = table.set_index('group')['percent_of_total']
    color_range = brain_color_range(pct, cohort)

    pretty_site = SITE_LABEL.get(cohort, cohort)
    concrete_t = concrete_target_for_site(cohort, TARGET)
    out_stem = OUT_DIR / f"{MODEL}_{TARGET}_{FEATURE_COMB}_SHAP_grouped_{cohort}"

    # brain-map groups: cortex (CT, SA networks) and subcortex mesh
    surf_stem = SURF_DIR / f"{MODEL}_{TARGET}_{cohort}"
    for measure, tag in [('thickness', 'CT'), ('area', 'SA')]:
        render_cortex(network_vertex_data({n: pct[f'{n}_{measure}'] for n in networks}, parcel_net),
                      outline_lr, Path(f"{surf_stem}_{tag}_networks.png"), color_range)
    render_subcortex(subcortical_vector16(pct), Path(f"{surf_stem}_Subcortex_mesh.png"), color_range)
    images = {tag: crop_image(plt.imread(f"{surf_stem}_{tag}_networks.png")) for tag in ['CT', 'SA']}
    images['Subcortex'] = crop_image(plt.imread(f"{surf_stem}_Subcortex_mesh.png"))

    # top: beeswarm + bar of the other 19 groups (% of all 41 groups); bottom: brain maps
    denom = float(table['mean_abs_grouped_shap'].sum())
    fig = plot_combined(reindex_explanation(gexp, BEESWARM_GROUPS),
                        f"{pretty_site} – {pretty_target_label(concrete_t)} (Sleep, Cov, Brain; 41 groups)",
                        feature_order=None, denom=denom,
                        fig_size=(9, 0.3 * len(BEESWARM_GROUPS) + 2.5), max_display=len(BEESWARM_GROUPS))
    add_brain_maps(fig, table, images, color_range, out_stem)
    print(f"[ok] {out_stem}.png")

    shown_as = {**{g: 'cortex' for g in group_names if BLOCK_OF[g] in ('Brain: CT', 'Brain: SA')},
                **{g: 'subcortex mesh' for g in MESH_GROUPS}, **{g: 'beeswarm' for g in STRIP_GROUPS}}
    values = table[table['group'].isin(shown_as)][['group', 'label', 'block', 'percent_of_total']].copy()
    values['shown_as'] = values['group'].map(shown_as)
    if len(values) != 33 or not np.isclose(values['percent_of_total'].sum() + pct.reindex(NONBRAIN).sum(), 100.0):
        raise ValueError('Brain + non-brain groups must cover all 41 groups and 100% of the total.')
    values.to_csv(str(out_stem) + "_brain_values.csv", index=False)
    if args.shap_file:   # e.g. EMC: the 41-group table (same file as new_plot_SHAP_grouped_Sleep_Cov_Brain.py) for the heatmap
        table.to_csv(str(out_stem) + ".csv", index=False)
        print(f"[ok] {out_stem}.csv")
