import os
import sys

sys.path.append('/data/project/sleep_ENIGMA_Cognition/Codes/ENIGMA_Sleep_Cognitive/Code/lib/')
import utils
import AutoGluon_pipeline
from AutoGluon_pipeline import AdMLPipeline
from autogluon.tabular import TabularPredictor

import argparse
import json
import re
import time
import numpy as np
import pandas as pd
import pickle
import xgboost as xgb
from joblib import dump, load, Parallel, delayed
from datetime import datetime
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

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
parser = argparse.ArgumentParser(description='Surrogate (XGBoost) TreeSHAP interaction networks for AutoGluon, SHIP_Trend dataset, Sleep_Cov_Brain.')
parser.add_argument('feature_comb', type=str, choices=['Sleep_Cov_Brain'], help='''Name of the feature combination to be used.
    Only Sleep_Cov_Brain (no_DK, 844 features; displayed as 41 feature groups) is supported.
''')

parser.add_argument('target', type=str, choices=['Stroop', 'Memory'], help='''Name of the target to be predicted.
    Available targets are:
    - Stroop: Stroop_Test
    - Memory: Memory_Test
''')
parser.add_argument('--n-synthetic', type=int, default=20000, help='Synthetic (group-mixed) rows labelled by AutoGluon per surrogate fit.')
parser.add_argument('--cv-folds', type=int, default=5, help='Folds for the out-of-fold surrogate fidelity check.')
parser.add_argument('--n-cpus', type=int, default=2, help='CPUs to use (set to request_cpus on HTCondor; the login node allows 2).')
parser.add_argument('--show', action='store_true', help='Display figures as well as saving them.')

args = parser.parse_args()
feature_comb = args.feature_comb
target = args.target

print(f"\nStarting surrogate TreeSHAP interaction networks for {target} prediction with feature combination {feature_comb}.\n")

# %%
data_save_path = '/data/project/sleep_ENIGMA_Cognition/Codes/ENIGMA_Sleep_Cognitive/Data/'
results_path = f'/data/project/sleep_ENIGMA_Cognition/Codes/ENIGMA_Sleep_Cognitive/Code/Out-of-sample_validation/models/AutoGluon_no_DK/{target}/'

# %%
df_SHIP = pd.read_csv(data_save_path + 'SHIP_Trend_dataset_renamed.csv', dtype={'Sub_ID': str})
df_SHIP = df_SHIP.dropna(subset=['Stroop_Test', 'Memory_Test'])

# %%
"""
Define feature lists
"""
Sleep = ['PSG_Sleep_Dur', 'PSG_Sleep_Eff', 'Self_Sleep_Dur', 'Self_Sleep_Eff', 'Depression_score']
Cov = ['Age_at_Scan', 'SEX', 'BMI']
APOE4 = ['APOE4']
TIV = 'EstimatedTotalIntraCranialVol'

columns = df_SHIP.columns.tolist()
Thickness_DK = columns[columns.index('lh_bankssts_thickness'):columns.index('rh_insula_thickness') + 1]
Thickness_Schaefer = columns[columns.index('LH_Vis_1_thickness'):columns.index('RH_Default_pCunPCC_9_thickness') + 1]
Area_DK = columns[columns.index('lh_bankssts_area'):columns.index('rh_insula_area') + 1]
Area_Schaefer = columns[columns.index('LH_Vis_1_area'):columns.index('RH_Default_pCunPCC_9_area') + 1]
Subcortical = columns[columns.index('Left-Lateral-Ventricle'):columns.index('CC_Anterior') + 1]

targets = ['Stroop_Test', 'Memory_Test']

# %%
"""
Data preprocessing for SHIP_Trend dataset
1. Convert sleep measurements units
2. Brain correction by brain size using internal data normalisation
3. NAI_Wordlist_Test transfer to accuracy
4. Shuffle the corresponding features when Sleep_Shuffle_Cov, Sleep_Cov_Subcor_Shuffle, Cov_Brain_Shuffle, Cov_Subcor_Shuffle
"""
# convert sleep measurements units
sleep_dur_cols = ['PSG_Sleep_Dur', 'Self_Sleep_Dur']
sleep_eff_cols = ['PSG_Sleep_Eff', 'Self_Sleep_Eff']
df_SHIP_ml = utils.convert_units(df_SHIP, sleep_dur_cols, sleep_eff_cols)

# Brain correction by brain size using internal data normalisation
df_SHIP_ml[Thickness_DK] = df_SHIP_ml[Thickness_DK].div(df_SHIP_ml[Thickness_DK].sum(axis=1), axis=0)
df_SHIP_ml[Thickness_Schaefer] = df_SHIP_ml[Thickness_Schaefer].div(df_SHIP_ml[Thickness_Schaefer].sum(axis=1), axis=0)
df_SHIP_ml[Area_DK] = df_SHIP_ml[Area_DK].div(df_SHIP_ml[Area_DK].sum(axis=1), axis=0)
df_SHIP_ml[Area_Schaefer] = df_SHIP_ml[Area_Schaefer].div(df_SHIP_ml[Area_Schaefer].sum(axis=1), axis=0)
df_SHIP_ml[Subcortical] = df_SHIP_ml[Subcortical].div(df_SHIP_ml['EstimatedTotalIntraCranialVol'], axis=0)

# NAI_Wordlist_Test transfer to accuracy
df_SHIP_ml['Memory_Test'] = df_SHIP_ml['Memory_Test'].apply(lambda x: x / 16) * 100

# Shuffle the corresponding features when Sleep_Shuffle_Cov, Sleep_Cov_Subcor_Shuffle, Cov_Brain_Shuffle, Cov_Subcor_Shuffle
if feature_comb == 'Sleep_Shuffle_Cov':
    df_SHIP_ml[Sleep] = df_SHIP_ml[Sleep].sample(frac=1, random_state=33).reset_index(drop=True)
if feature_comb == 'Sleep_Cov_Subcor_Shuffle':
    df_SHIP_ml[Subcortical] = df_SHIP_ml[Subcortical].sample(frac=1, random_state=33).reset_index(drop=True)
if feature_comb == 'Sleep_Shuffle_Cov_Subcor':
    df_SHIP_ml[Sleep] = df_SHIP_ml[Sleep].sample(frac=1, random_state=33).reset_index(drop=True)
if feature_comb == 'Sleep_Shuffle_Subcor':
    df_SHIP_ml[Sleep] = df_SHIP_ml[Sleep].sample(frac=1, random_state=33).reset_index(drop=True)
if feature_comb == 'Cov_Brain_Shuffle':
    df_SHIP_ml[Thickness_DK] = df_SHIP_ml[Thickness_DK].sample(frac=1, random_state=33).reset_index(drop=True)
    df_SHIP_ml[Thickness_Schaefer] = df_SHIP_ml[Thickness_Schaefer].sample(frac=1, random_state=33).reset_index(drop=True)
    df_SHIP_ml[Area_DK] = df_SHIP_ml[Area_DK].sample(frac=1, random_state=33).reset_index(drop=True)
    df_SHIP_ml[Area_Schaefer] = df_SHIP_ml[Area_Schaefer].sample(frac=1, random_state=33).reset_index(drop=True)
    df_SHIP_ml[Subcortical] = df_SHIP_ml[Subcortical].sample(frac=1, random_state=33).reset_index(drop=True)
if feature_comb == 'Cov_Subcor_Shuffle':
    df_SHIP_ml[Subcortical] = df_SHIP_ml[Subcortical].sample(frac=1, random_state=33).reset_index(drop=True)
if 'APOE_Shuffle' in feature_comb:
    df_SHIP_ml[APOE4] = df_SHIP_ml[APOE4].sample(frac=1, random_state=33).reset_index(drop=True)
if feature_comb == 'Sleep_Cov_Brain_Shuffle':
    df_SHIP_ml[Thickness_DK] = df_SHIP_ml[Thickness_DK].sample(frac=1, random_state=33).reset_index(drop=True)
    df_SHIP_ml[Thickness_Schaefer] = df_SHIP_ml[Thickness_Schaefer].sample(frac=1, random_state=33).reset_index(drop=True)
    df_SHIP_ml[Area_DK] = df_SHIP_ml[Area_DK].sample(frac=1, random_state=33).reset_index(drop=True)
    df_SHIP_ml[Area_Schaefer] = df_SHIP_ml[Area_Schaefer].sample(frac=1, random_state=33).reset_index(drop=True)
    df_SHIP_ml[Subcortical] = df_SHIP_ml[Subcortical].sample(frac=1, random_state=33).reset_index(drop=True)

columns_to_object = ['SEX', 'APOE4']
df_SHIP_ml[columns_to_object] = df_SHIP_ml[columns_to_object].astype('category')

columns_to_float = Sleep + ['Age_at_Scan', 'BMI', TIV] + Thickness_DK + Thickness_Schaefer + Area_DK + Area_Schaefer + Subcortical + targets
df_SHIP_ml[columns_to_float] = df_SHIP_ml[columns_to_float].astype('float64')

# %%
"""
Define X and y
"""
X_dict = {
    'Sleep': Sleep,
    'Cov': Cov,
    'Sleep_Cov': Sleep + Cov,
    'Sleep_Shuffle_Cov': Sleep + Cov,
    'Brain': Thickness_Schaefer + Area_Schaefer + Subcortical,
    'Sleep_Cov_Brain': Sleep + Cov + Thickness_Schaefer + Area_Schaefer + Subcortical,
    'Sleep_Cov_Brain_Shuffle': Sleep + Cov + Thickness_Schaefer + Area_Schaefer + Subcortical,
    'Sleep_APOE': Sleep + APOE4,
    'Sleep_APOE_Shuffle': Sleep + APOE4,
    'Sleep_Cov_APOE': Sleep + Cov + APOE4,
    'Sleep_Cov_APOE_Shuffle': Sleep + Cov + APOE4,
    'Sleep_Cov_Brain_APOE': Sleep + Cov + Thickness_Schaefer + Area_Schaefer + Subcortical + APOE4,
    'Sleep_Cov_Brain_APOE_Shuffle': Sleep + Cov + Thickness_Schaefer + Area_Schaefer + Subcortical + APOE4
}

y_dict = {
    'Stroop': 'Stroop_Test',
    'Memory': 'Memory_Test',
    'Stroop_rgo_age': 'Stroop_rgo_age',
    'Memory_rgo_age': 'Memory_rgo_age'
}

# %%
'''
shapiq explanation
'''
# create a wrapper class around AutoGluon to allow it to be called for prediction inside of the shapiq package
class AutogluonWrapper:
    def __init__(self, predictor, feature_names):
        self.ag_model = predictor
        self.feature_names = feature_names

    def predict(self, X):
        if isinstance(X, pd.Series):
            X = X.values.reshape(1, -1)
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)
        return self.ag_model.predict(X)


case_results_path = results_path + f"{feature_comb}/"
predictor_save_path = case_results_path + 'autogluon/'

# load data and model
X = X_dict[feature_comb]
y = y_dict[target]
df_train = df_SHIP_ml

model = TabularPredictor.load(predictor_save_path)

# %%
if 'Age_at_Scan' in X and 'rgo_age' in y:
    whole_age_poly_saved_path = case_results_path + 'whole_age_poly.pkl'
    whole_age_poly = load(whole_age_poly_saved_path)

    whole_age_lr_saved_path = case_results_path + 'whole_age_lr.pkl'
    whole_age_lr = load(whole_age_lr_saved_path)
else:
    whole_age_poly = None
    whole_age_lr = None

rgo_age = False
if 'Age_at_Scan' in X and 'rgo_age' in y:
    y = y.replace('_rgo_age', '_Test')
    rgo_age = True
    X.remove('Age_at_Scan')

y_train = df_train[y].values

if rgo_age:
    age_train = df_train['Age_at_Scan'].values.reshape(-1, 1)

    age_train_poly = whole_age_poly.transform(age_train)

    y_train = y_train - whole_age_lr.predict(age_train_poly)

    y_true = y_train
    df_train[y] = y_train

    print(f"\ny_true range: {y_true.min()} - {y_true.max()}\n")

else:
    y_true = y_train

# %%
"""
Paths, feature order and the 41 display groups
"""
validation_path = '/data/project/sleep_ENIGMA_Cognition/Codes/ENIGMA_Sleep_Cognitive/Code/Out-of-sample_validation/'
cluster_path = case_results_path + 'SHAP_clustering/all_features_SHIP/spectral_umap_844_20260924/finalize/'
output_path = case_results_path + 'SHAP-IQ_surrogate_new/'
os.makedirs(output_path, exist_ok=True)
net_dir = output_path + "cluster_networks/"
os.makedirs(net_dir, exist_ok=True)

feature_list = pd.read_csv(validation_path + 'Sleep_Cov_Brain_no_DK_feature_list.csv')['feature'].tolist()
if X != feature_list:
    raise ValueError('Feature order differs from Sleep_Cov_Brain_no_DK_feature_list.csv.')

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
if len(X) != 844 or n_groups != 41 or (np.bincount(group_index, minlength=n_groups) == 0).any():
    raise ValueError('Expected 844 features mapped once into 41 non-empty display groups.')
onehot = np.zeros((len(X), n_groups))
onehot[np.arange(len(X)), group_index] = 1

# %%
"""
AutoGluon predictions and group-wise mixed synthetic rows for distillation
"""
df_real = df_train[X].reset_index(drop=True)
sex_categories = df_real['SEX'].cat.categories
X_real = df_real.astype({'SEX': 'float64'}).to_numpy(dtype=float)      # surrogate input: SEX as numeric code

n_cpus = min(args.n_cpus, len(os.sched_getaffinity(0)))   # cores requested for this job (not all cores of the node)
ag_workers = max(1, n_cpus // 4)               # parallel AutoGluon labelling processes
print(f"Using {n_cpus} CPUs ({ag_workers} AutoGluon labelling workers).")

def predict_chunk(values, predictor_path, columns, categories):
    """One worker: load the AutoGluon predictor and predict a chunk of numeric rows."""
    frame = pd.DataFrame(values, columns=columns)
    frame['SEX'] = pd.Categorical(frame['SEX'], categories=categories)
    return TabularPredictor.load(predictor_path).predict(frame).to_numpy(dtype=float)

def autogluon_predict(values, chunk=2000):
    """AutoGluon predictions for a numeric matrix in the model's feature order (parallel over chunks)."""
    chunks = [values[start:start + chunk] for start in range(0, len(values), chunk)]
    out = Parallel(n_jobs=min(ag_workers, len(chunks)), backend='loky')(
        delayed(predict_chunk)(c, predictor_save_path, X, sex_categories) for c in chunks)
    return np.concatenate(out)

def mixed_rows(rows, n, rng):
    """Synthetic rows: each of the 41 groups is taken from one of two random real rows (p = 0.5)."""
    a = X_real[rng.choice(rows, size=n)]
    b = X_real[rng.choice(rows, size=n)]
    take_a = rng.random((n, n_groups)) < 0.5
    return np.where(take_a[:, group_index], a, b)

started = time.time()
f_AG = autogluon_predict(X_real)
check = model.predict(df_real).to_numpy(dtype=float)
if not np.allclose(f_AG, check, rtol=1e-6, atol=1e-6):
    raise ValueError('Numeric round trip changes AutoGluon predictions.')
print(f"AutoGluon predictions for {len(f_AG)} real rows ({time.time() - started:.0f} s).")

# %%
"""
XGBoost surrogate: fit on real + synthetic rows labelled by AutoGluon, early stopping on synthetic validation rows
"""
def fit_surrogate(rows, synthetic, y_synthetic, seed):
    n_val = len(synthetic) // 10
    X_fit = np.vstack([X_real[rows], synthetic[n_val:]])
    y_fit = np.concatenate([f_AG[rows], y_synthetic[n_val:]])
    surrogate = xgb.XGBRegressor(
        n_estimators=3000, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.5,
        tree_method='hist', early_stopping_rounds=100, n_jobs=n_cpus, random_state=seed)
    surrogate.fit(X_fit, y_fit, eval_set=[(synthetic[:n_val], y_synthetic[:n_val])], verbose=False)
    return surrogate

# synthetic rows for every fit (CV folds use only their training rows), labelled by AutoGluon in one parallel pass
splits = list(KFold(args.cv_folds, shuffle=True, random_state=33).split(X_real))
fits = [(train_rows, 33 + fold) for fold, (train_rows, _) in enumerate(splits)] + [(np.arange(len(X_real)), 33)]
pools = [mixed_rows(rows, args.n_synthetic, np.random.default_rng(seed)) for rows, seed in fits]
labels = autogluon_predict(np.vstack(pools))
labels = np.split(labels, len(pools))
print(f"AutoGluon labels for {len(pools)} x {args.n_synthetic} synthetic rows ({time.time() - started:.0f} s).")

# out-of-fold fidelity on the real rows
oof = np.zeros(len(X_real))
for fold, (train_rows, test_rows) in enumerate(splits):
    fold_model = fit_surrogate(train_rows, pools[fold], labels[fold], 33 + fold)
    oof[test_rows] = fold_model.predict(X_real[test_rows])
    print(f"  fold {fold + 1}/{args.cv_folds}: R² = {r2_score(f_AG[test_rows], oof[test_rows]):.3f} "
          f"({fold_model.best_iteration + 1} trees, {time.time() - started:.0f} s)")

surrogate = fit_surrogate(np.arange(len(X_real)), pools[-1], labels[-1], 33)
n_trees = surrogate.best_iteration + 1
surrogate.save_model(output_path + 'surrogate_xgb.json')
print(f"saved {output_path + 'surrogate_xgb.json'} ({n_trees} trees)")

# %%
"""
Exact TreeSHAP interaction values of the surrogate (XGBoost pred_interactions; last index = bias)
"""
booster = surrogate.get_booster()
dmatrix = xgb.DMatrix(X_real, feature_names=None)
interactions = booster.predict(dmatrix, pred_interactions=True, iteration_range=(0, n_trees))   # (n, M+1, M+1)
f_sur = booster.predict(dmatrix, output_margin=True, iteration_range=(0, n_trees))
M = len(X)
if interactions.shape != (len(X_real), M + 1, M + 1):
    raise ValueError(f'Unexpected interaction array shape {interactions.shape}.')
sum_error = np.abs(interactions.sum(axis=(1, 2)) - f_sur).max()
if sum_error > 1e-3:
    raise ValueError(f'Interaction values do not sum to the surrogate prediction (max error {sum_error:.2e}).')
print(f"Exact interaction values: {interactions.shape}, max sum error {sum_error:.1e} ({time.time() - started:.0f} s).")

phi = interactions[:, :M, :M]
bias = interactions[:, M, M].astype(float)
surrogate_shap = phi.sum(axis=2)                                   # TreeSHAP values of the surrogate (n, 844)

# group into the 41 display groups: diagonal = node (main effects + pairs inside the group),
# off-diagonal G,H = sum of phi_ij over i in G, j in H; edge = both halves
grouped = np.einsum('ig,nij,jh->ngh', onehot, phi, onehot, optimize=True)
node_all = np.diagonal(grouped, axis1=1, axis2=2).copy()            # (n, 41)
edge_all = grouped + grouped.transpose(0, 2, 1)                     # (n, 41, 41), symmetric
idx_g = np.arange(n_groups)
edge_all[:, idx_g, idx_g] = 0
iu = np.triu_indices(n_groups, k=1)
group_sum_error = np.abs(node_all.sum(axis=1) + edge_all[:, iu[0], iu[1]].sum(axis=1) + bias - f_sur).max()
if group_sum_error > 1e-3:
    raise ValueError(f'Grouped values do not sum to the surrogate prediction (max error {group_sum_error:.2e}).')
del interactions, phi

# %%
"""
Fidelity: surrogate vs AutoGluon predictions, and surrogate TreeSHAP vs saved AutoGluon SHAP
"""
with open(case_results_path + 'SHAP/explanation_train_set_train.pkl', 'rb') as f:
    explanation = pickle.load(f)
if list(explanation.feature_names) != X:
    raise ValueError('Saved SHAP feature names differ from the model feature order.')
ag_importance = np.abs(np.asarray(explanation.values, dtype=float)).mean(axis=0)
sur_importance = np.abs(surrogate_shap).mean(axis=0)
age = X.index('Age_at_Scan')
fidelity = {
    'target': target, 'n_real': len(X_real), 'n_synthetic_per_fit': args.n_synthetic, 'cv_folds': args.cv_folds,
    'surrogate': {'model': 'XGBRegressor', 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8,
                  'colsample_bytree': 0.5, 'n_trees': int(n_trees)},
    'oof_r2': float(r2_score(f_AG, oof)), 'oof_pearson_r': float(pearsonr(f_AG, oof)[0]),
    'in_sample_r2': float(r2_score(f_AG, f_sur)),
    'shap_importance_spearman': float(spearmanr(ag_importance, sur_importance)[0]),
    'shap_top10_overlap': int(len(set(np.argsort(-ag_importance)[:10]) & set(np.argsort(-sur_importance)[:10]))),
    'age_rank_autogluon_shap': int((ag_importance > ag_importance[age]).sum() + 1),
    'age_rank_surrogate_shap': int((sur_importance > sur_importance[age]).sum() + 1),
    'max_interaction_sum_error': float(sum_error), 'max_grouped_sum_error': float(group_sum_error),
    'caveats': ['Interaction values of the XGBoost surrogate distilled from AutoGluon; validity for AutoGluon depends on fidelity.',
                'XGBoost TreeSHAP interactions are path-dependent (conditional on tree cover); saved AutoGluon SHAP may use a different background.'],
}
with open(output_path + 'fidelity.json', 'w') as f:
    json.dump(fidelity, f, indent=2)
print(json.dumps({k: v for k, v in fidelity.items() if k != 'caveats'}, indent=2))
if fidelity['oof_r2'] < 0.8:
    print(f"\nWARNING: out-of-fold surrogate R² = {fidelity['oof_r2']:.3f} < 0.8; interpret the figures with caution.\n")

np.savez_compressed(output_path + 'grouped_values.npz', node=node_all, edge=edge_all, bias=bias,
                    surrogate_prediction=f_sur, autogluon_prediction=f_AG, oof_prediction=oof,
                    group_names=np.asarray(group_names), Sub_ID=df_train['Sub_ID'].astype(str).to_numpy())

# %%
"""
Existing Spectral clusters (spectral_umap_844_20260924); rows follow the SHIP training order
"""
members = pd.read_csv(cluster_path + 'cluster_members.csv', dtype={'Sub_ID': str}).sort_values('participant_index')
if (len(members) != len(X_real) or members['participant_index'].tolist() != list(range(len(X_real)))
        or members['Sub_ID'].tolist() != df_train['Sub_ID'].astype(str).tolist()):
    raise ValueError('Cluster labels do not match the SHIP training rows.')
labels_final = members['cluster'].astype(int).astype(str).to_numpy()
print(f"Spectral clustering (k={len(np.unique(labels_final))}) cluster sizes:")
for cl in np.unique(labels_final):
    print(f"  – Cluster {cl}: N={(labels_final == cl).sum():3d}")

# %%
"""
Strength and direction consistency (same definition as the Sleep_Cov figures)
    strength    = mean(|φ|)                  → node size / edge width
    consistency = mean(φ) / mean(|φ|) ∈ [-1, 1] → colour (hue = direction, depth = consistency)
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

label_set = [cl for cl in np.unique(labels_final) if cl != "-1"]
groups = {"all": np.arange(len(X_real))}
for cl in label_set:
    groups[cl] = np.where(labels_final == cl)[0]

summary = {}      # {group: dict(s1, m1, r1, s2, m2, r2, n)}
for grp, idx in groups.items():
    s1, m1, r1 = strength_consistency(node_all[idx])
    s2, m2, r2 = strength_consistency(edge_all[idx])
    summary[grp] = dict(s1=s1, m1=m1, r1=r1, s2=s2, m2=m2, r2=r2, n=len(idx))

# shared node scale → node sizes are comparable across all figures of this target
node_max = max(np.max(v["s1"]) for v in summary.values())
print(f"\nShared node scale: node_max = {node_max:.4g}")

rows_1, rows_2 = [], []
for grp, v in summary.items():
    for i, name in enumerate(group_names):
        rows_1.append(dict(group=grp, n=v["n"], player=name, block=block_of_group[i],
                           strength=v["s1"][i], signed_mean=v["m1"][i], consistency=v["r1"][i]))
    for i, j in zip(*iu):
        rows_2.append(dict(group=grp, n=v["n"], player_i=group_names[i], player_j=group_names[j],
                           strength=v["s2"][i, j], signed_mean=v["m2"][i, j], consistency=v["r2"][i, j]))
nodes_csv = output_path + "network_values_nodes.csv"
edges_csv = output_path + "network_values_edges.csv"
pd.DataFrame(rows_1).to_csv(nodes_csv, index=False)
pd.DataFrame(rows_2).to_csv(edges_csv, index=False)
print(f"saved {nodes_csv}")
print(f"saved {edges_csv}")

# %%
"""
Network plot: node size = mean |main effect|, edge width = mean |interaction|,
colour = direction consistency (nodes and edges)
"""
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

def plot_interaction_network(s1, r1, s2, r2, feature_names, blocks, node_max, title, out, top_n_edges=None):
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
    fig.text(0.5, 0.02,
             f"Exact TreeSHAP interaction values of an XGBoost surrogate distilled from AutoGluon "
             f"(out-of-fold R² = {fidelity['oof_r2']:.2f}; SHAP importance ρ = {fidelity['shap_importance_spearman']:.2f}).\n"
             f"Edges: {edge_note}. Brain groups: values summed over parcels (Yeo-7 network × CT/SA, ASEG structures).",
             ha="center", fontsize=8)

    plt.savefig(out, dpi=300, bbox_inches="tight")
    out_svg = os.path.splitext(str(out))[0] + ".svg"      # vector copy with editable text
    plt.savefig(out_svg, bbox_inches="tight")
    plt.show(); plt.close()
    print(f"saved {out} (+ .svg)")

labels_41 = [display_label(name) for name in group_names]

# %%
"""
Network plot for every cluster
"""
for cl in label_set:
    v = summary[cl]
    plot_interaction_network(
        v["s1"], v["r1"], v["s2"], v["r2"],
        feature_names = labels_41,
        blocks        = block_of_group,
        node_max      = node_max,
        title         = f"Cluster {cl} – surrogate SHAP-IQ strength & consistency (n={v['n']})",
        out           = f"{net_dir}cluster_{cl}_network.png",
        top_n_edges   = TOP_N_EDGES,
    )

# %%
"""
Network plot based on all subjects
"""
v = summary["all"]
plot_interaction_network(
    v["s1"], v["r1"], v["s2"], v["r2"],
    feature_names = labels_41,
    blocks        = block_of_group,
    node_max      = node_max,
    title         = f"All subjects – surrogate SHAP-IQ strength & consistency (n={v['n']})",
    out           = output_path + "network_all_subjects.png",
    top_n_edges   = TOP_N_EDGES,
)

print(f"\nDone! Surrogate TreeSHAP interaction networks for {target} prediction by {feature_comb} ({time.time() - started:.0f} s).")
print("Current date and time: ", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
