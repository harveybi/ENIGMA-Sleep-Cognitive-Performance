import os
import sys

# SkopeRules deduplication traverses sets; fix Python's hash seed before startup.
if __name__ == '__main__' and os.environ.get('PYTHONHASHSEED') != '42':
    os.environ['PYTHONHASHSEED'] = '42'
    os.execv(sys.executable, [sys.executable] + sys.argv)

# Set thread limits before importing numerical libraries.
for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[variable] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/sleep_cov_brain_cluster_mpl')
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)
os.environ.setdefault('NUMBA_CACHE_DIR', '/tmp/sleep_cov_brain_cluster_numba')
os.makedirs(os.environ['NUMBA_CACHE_DIR'], exist_ok=True)

import argparse
import hashlib
import importlib.util
import inspect
import json
import pickle
import re
import resource
import time
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl

if '--show' not in sys.argv:
    mpl.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, PathPatch, Wedge
from matplotlib.path import Path as CurvePath
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_samples, calinski_harabasz_score,
                             davies_bouldin_score, pairwise_distances, adjusted_rand_score, normalized_mutual_info_score)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import kneighbors_graph
from threadpoolctl import threadpool_limits

# Tell Matplotlib: "Whenever I ask for sans-serif, try Arial first"
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
mpl.rcParams['svg.fonttype'] = 'none'

# %%
"""
Paths and fixed analysis settings
"""
script_path = Path(__file__).resolve()
code_path = script_path.parents[1]
project_path = code_path.parent
helper_path = script_path.with_name('plot_SHAP-IQ_Sleep_Cov_Brain.py')
spec = importlib.util.spec_from_file_location('grouped_shapiq', helper_path)
grouped = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grouped)
algorithms = ['kmeans', 'spectral', 'gmm']
algorithm_colors = {'kmeans': '#1f77b4', 'spectral': '#ff7f0e', 'gmm': '#2ca02c'}
comparison_run_id = 'signed_shap_41_20260916'
cluster_numbers = list(range(1, 16))
n_references = 20
random_state = 42
identity_note = ('Ordinary SHAP rows are checked against the filtered and preprocessed SHIP data. '
                 'Historical SHAP-IQ objects contain no participant identifiers; their correspondence '
                 'relies on the original producer save order recorded in the validated v2 cache.')


def write_json(path, value):
    """Write strict JSON, representing undefined statistics as null."""
    def clean(item):
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple, np.ndarray)):
            return [clean(v) for v in item]
        if isinstance(item, (np.integer, np.bool_)):
            return item.item()
        if isinstance(item, (float, np.floating)):
            return float(item) if np.isfinite(item) else None
        return item
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(clean(value), indent=2) + '\n')
    temporary.replace(path)


def fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'size': path.stat().st_size,
            'mtime_ns': path.stat().st_mtime_ns, 'sha256': digest.hexdigest()}


def array_hash(values):
    values = np.ascontiguousarray(values)
    return hashlib.sha256(str(values.shape).encode() + str(values.dtype).encode() + values.tobytes()).hexdigest()


def environment():
    packages = ['numpy', 'pandas', 'scipy', 'scikit-learn', 'umap-learn', 'shap',
                'shapiq', 'matplotlib', 'seaborn', 'imodels', 'mlxtend']
    return {'executable': sys.executable, 'python': sys.version,
            'python_hash_seed': os.environ.get('PYTHONHASHSEED'),
            'packages': {name: version(name) for name in packages}}


def validate_identity(data, subjects, names):
    if data['group_names'].tolist() != names:
        raise ValueError('The cached group order differs from the feature mapping.')
    for column in ['participant_index', 'source_row_index', 'Sub_ID']:
        if not np.array_equal(data[column], subjects[column].to_numpy()):
            raise ValueError(f'Participant correspondence failed: {column}')
    if data['grouped_shap'].shape != (len(subjects), 41) or not np.isfinite(data['grouped_shap']).all():
        raise ValueError('Expected finite participant by 41 signed SHAP values.')


def validate_feature_matrix(values):
    """Only complete signed, original-feature SHAP matrices enter fitting and metrics."""
    if values.ndim != 2 or values.shape[1] != 844 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Expected a finite participant by 844 original-feature SHAP matrix.')


def load_inputs(target):
    model_path = code_path / 'Out-of-sample_validation/models/AutoGluon_no_DK' / target / 'Sleep_Cov_Brain'
    cache_path = model_path / 'shapiq/grouped_SHIP_v2'
    files = {
        'source_data': project_path / 'Data/SHIP_Trend_dataset_renamed.csv',
        'feature_list': code_path / 'Out-of-sample_validation/Sleep_Cov_Brain_no_DK_feature_list.csv',
        'shap': model_path / 'SHAP/explanation_train_set_train.pkl',
        'cache': cache_path / 'participant_grouped_values.npz',
        'mapping': cache_path / 'feature_group_mapping.csv',
        'participants': cache_path / 'participants.csv',
        'validation': cache_path / 'validation_report.json',
        'model_metadata': model_path / 'autogluon/learner.pkl',
        'plot_helper': helper_path,
        'grouped_cluster_script': script_path.with_name('plot_SHAP_cluster_SHAP-IQ_Sleep_Cov_Brain.py'),
    }
    mapping, names = grouped.make_group_mapping(pd.read_csv(files['feature_list']))
    saved_mapping = pd.read_csv(files['mapping'], keep_default_na=False)
    pd.testing.assert_frame_equal(mapping, saved_mapping, check_dtype=False)
    data = grouped.load_grouped_cache(str(cache_path), target, 'Sleep_Cov_Brain')
    shap_values, subjects = grouped.load_shap_and_subjects(str(files['shap']), str(files['source_data']), mapping)
    saved_subjects = pd.read_csv(files['participants'], dtype={'Sub_ID': str})
    pd.testing.assert_frame_equal(subjects, saved_subjects, check_dtype=False)
    validate_identity(data, subjects, names)
    group_index = mapping['group_index'].to_numpy()
    counts = np.bincount(group_index, minlength=41)
    if not np.array_equal(counts, data['group_feature_counts']):
        raise ValueError('Cached group feature counts differ from the mapping.')
    validations = {'identity': 'PASS', 'feature_mapping': 'PASS', 'finite_grouped_shap': 'PASS'}
    for key, source in [('grouped_shap', shap_values), ('grouped_shap_abs_activity', np.abs(shap_values))]:
        expected = grouped.sum_features(source, group_index, 41)
        validations[key + '_max_error'] = grouped.assert_conserved(expected, data[key], key)
    grouped.assert_conserved(shap_values.sum(axis=1), data['grouped_shap'].sum(axis=1), 'Ordinary SHAP')
    with files['shap'].open('rb') as stream:
        explanation = pickle.load(stream)
    data['feature_shap'] = shap_values
    data['feature_names'] = np.asarray(mapping['feature'].tolist())
    validate_feature_matrix(data['feature_shap'])
    data['nonimaging_data'] = np.asarray(explanation.data, dtype=float)[:, :8]
    data['names'] = names
    data['subjects'] = subjects
    data['mapping'] = mapping
    data['model_path'] = model_path
    comparison_path = model_path / 'SHAP_clustering/grouped_SHIP' / comparison_run_id
    for name in ['explore/manifest.json', 'explore/candidate_labels.npz', 'explore/clustering_input.npz',
                 'explore/metrics.csv', 'finalize/final_labels.npz', 'finalize/selection.json']:
        files['comparison_' + name.replace('/', '_')] = comparison_path / name
    data['comparison_path'] = comparison_path
    data['provenance'] = {
        'inputs': {name: fingerprint(path) for name, path in files.items()},
        'model_directory': str(model_path / 'autogluon'), 'target': target, 'cohort': 'SHIP',
        'feature_comb': 'Sleep_Cov_Brain', 'n_participants': len(subjects), 'n_groups': 41,
        'n_clustering_features': 844, 'feature_shap_hash': array_hash(shap_values),
        'feature_order': mapping['feature'].tolist(),
        'group_order': names, 'grouped_shap_hash': array_hash(data['grouped_shap']),
        'identity_limitation': identity_note, 'validation': validations,
        'preprocessing': '844 signed original feature SHAP values; no scaling, absolute value, feature selection or group-size division.',
    }
    print(f'Validated {target}: {len(subjects)} participants, 844 features, 41 groups.', flush=True)
    return data



def analysis_parameters():
    return {
        'n_features': 844, 'clustering_representation': 'feature_shap', 'random_state': 42, 'k': cluster_numbers, 'reference_count': n_references,
        'kmeans': {'init': 'k-means++', 'n_init': 50, 'max_iter': 500},
        'spectral': {'affinity': 'nearest_neighbors', 'n_neighbors': 15, 'assign_labels': 'kmeans', 'n_init': 10},
        'gmm': {'covariance_type': 'diag', 'n_init': 10, 'max_iter': 500, 'reg_covar': 1e-6},
        'gap': {'reference': 'Independent column-wise uniform min-max, shared across algorithms and k',
                'reference_seed': '42 + b, b = 0,...,19', 'dispersion': 'Within-cluster sum of squared Euclidean distances',
                'standard_error': 'std(log(reference dispersion), ddof=0) * sqrt(1 + 1/B)',
                'selection': 'Smallest k with Gap(k) >= Gap(k+1) - SE(k+1); otherwise maximum Gap'},
        'umap': {'n_neighbors': 40, 'min_dist': 0.1, 'metric': 'euclidean', 'random_state': 42},
    }



# %%
def fit_candidate(values, algorithm, k, seed):
    """Use exactly the same estimator settings for observed and reference data."""
    validate_feature_matrix(values)
    started = time.monotonic()
    result = {'algorithm': algorithm, 'n_features': values.shape[1], 'parameters': analysis_parameters()[algorithm], 'k': k, 'seed': seed, 'status': 'PASS', 'bic': np.nan,
              'converged': True, 'graph_components': None, 'warnings': []}
    labels = np.full(len(values), -1, dtype=int)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if algorithm == 'gmm':
                estimator = GaussianMixture(n_components=k, covariance_type='diag', n_init=10,
                                            max_iter=500, reg_covar=1e-6, random_state=seed)
                labels = estimator.fit_predict(values)
                result['bic'] = float(estimator.bic(values))
                result['converged'] = bool(estimator.converged_)
                result['n_iter'] = int(estimator.n_iter_)
                if not result['converged']:
                    result['status'] = 'NOT_CONVERGED'
            elif k == 1:
                labels = np.zeros(len(values), dtype=int)
            elif algorithm == 'kmeans':
                labels = KMeans(n_clusters=k, init='k-means++', n_init=50, max_iter=500,
                                random_state=seed).fit_predict(values)
            elif algorithm == 'spectral':
                graph = kneighbors_graph(values, n_neighbors=15, include_self=True)
                result['graph_components'] = int(connected_components(0.5 * (graph + graph.T), directed=False)[0])
                labels = SpectralClustering(n_clusters=k, affinity='nearest_neighbors', n_neighbors=15,
                                           assign_labels='kmeans', n_init=10, random_state=seed).fit_predict(values)
            else:
                raise ValueError(f'Unknown algorithm: {algorithm}')
            result['warnings'] = [str(w.message) for w in caught]
        result['actual_k'] = len(np.unique(labels))
        if result['actual_k'] != k:
            result['status'] = 'WRONG_CLUSTER_COUNT'
        result['wcss'] = float(sum(((values[labels == c] - values[labels == c].mean(axis=0)) ** 2).sum()
                                   for c in np.unique(labels)))
        if not np.isfinite(result['wcss']) or result['wcss'] <= 0:
            result['status'] = 'INVALID_DISPERSION'
    except Exception as error:
        result.update(status='FAILED', error=f'{type(error).__name__}: {error}', wcss=np.nan, actual_k=0)
    result['elapsed_seconds'] = time.monotonic() - started
    return labels, result



def cluster_metrics(values, labels, result):
    validate_feature_matrix(values)
    result = dict(result)
    samples = np.full(len(values), np.nan)
    result.update(silhouette=np.nan, calinski_harabasz=np.nan, davies_bouldin=np.nan, negative_silhouette_fraction=np.nan)
    if result['status'] == 'PASS':
        sizes = np.bincount(labels, minlength=result['k'])
        result.update(cluster_sizes=sizes.tolist(), min_cluster_size=int(sizes.min()),
                      small_cluster_count=int((sizes < max(10, int(np.ceil(0.02 * len(values))))).sum()))
        if result['k'] > 1:
            samples = silhouette_samples(values, labels, metric='euclidean')
            result.update(silhouette=float(samples.mean()),
                          calinski_harabasz=float(calinski_harabasz_score(values, labels)),
                          davies_bouldin=float(davies_bouldin_score(values, labels)),
                          negative_silhouette_fraction=float((samples < 0).mean()))
    return result, samples



def gap_suggestion(rows):
    valid = {row['k']: row for row in rows if row.get('gap_status') == 'PASS'}
    for k in sorted(valid):
        if k + 1 in valid and valid[k]['gap'] >= valid[k + 1]['gap'] - valid[k + 1]['gap_se']:
            return {'k': k, 'rule': 'one_standard_error', 'incomplete_grid': len(valid) != 15}
    if valid:
        return {'k': max(valid, key=lambda k: (valid[k]['gap'], -k)),
                'rule': 'maximum_gap_fallback', 'incomplete_grid': len(valid) != 15}
    return {'k': None, 'rule': 'no_valid_gap'}


def save_figure(fig, output_path, filename, show):
    grouped.save_figure(fig, str(output_path), filename, show)


def plot_candidate(values, labels, samples, names, title, output_path, show):
    k = len(np.unique(labels))
    colors = plt.get_cmap('tab20')(np.arange(k))
    fig = plt.figure(figsize=(18, 13))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.5], hspace=0.3, wspace=0.25)
    ax, size_ax, profile_ax = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    bottom = 0
    for cluster in range(k):
        part = np.sort(samples[labels == cluster])
        ax.fill_betweenx(np.arange(bottom, bottom + len(part)), 0, part, color=colors[cluster], alpha=0.85)
        ax.text(0.01, bottom + len(part) / 2, f'C{cluster + 1}', fontsize=9, transform=ax.get_yaxis_transform())
        bottom += len(part) + 10
    ax.axvline(np.nanmean(samples), color='black', linestyle='--')
    ax.set(xlabel='Silhouette in 844-dimensional signed SHAP space', ylabel='Participants',
           xlim=(min(-0.2, float(np.nanmin(samples)) - 0.05), 1))
    sizes = np.bincount(labels, minlength=k)
    size_ax.bar(np.arange(k), sizes, color=colors)
    for c, count in enumerate(sizes):
        size_ax.text(c, count, str(count), ha='center', va='bottom', fontsize=9)
    size_ax.axhline(max(10, int(np.ceil(0.02 * len(values)))), color='red', linestyle=':', label='Small-cluster threshold')
    size_ax.set(xticks=np.arange(k), xticklabels=[f'C{c + 1}' for c in range(k)], ylabel='Participants')
    size_ax.legend(frameon=False)
    top = np.argsort(-np.abs(values).mean(axis=0), kind='stable')[:30]
    means = np.array([values[labels == c].mean(axis=0) for c in range(k)])[:, top]
    vmax = np.max(np.abs(means)) or 1
    sns.heatmap(means, ax=profile_ax, cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                xticklabels=np.asarray(names)[top],
                yticklabels=[f'C{c + 1} (n={sizes[c]})' for c in range(k)],
                cbar_kws={'label': 'Mean signed original-feature SHAP (predicted score units)'})
    profile_ax.tick_params(axis='x', labelrotation=90, labelsize=8)
    profile_ax.set_title('Fixed Top 30 by full-sample mean absolute SHAP; display only', fontsize=11)
    fig.suptitle(title, fontsize=16)
    fig.subplots_adjust(bottom=0.30, top=0.94)
    save_figure(fig, output_path, 'diagnostics', show)



def plot_four_metrics(table, target, output_path, show):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fields = [('gap', 'Gap statistic'), ('silhouette', 'Silhouette vs k'),
              ('bic', 'BIC (diagonal Gaussian mixture; lower is better)'), ('wcss', 'Elbow (within-cluster SS)')]
    for letter, ax, (field, title) in zip('abcd', axes.flat, fields):
        for algorithm in algorithms:
            if field == 'bic' and algorithm != 'gmm':
                continue
            subset = table.loc[(table.algorithm == algorithm) & (table.status == 'PASS')].sort_values('k')
            if field == 'gap':
                subset = subset.loc[subset.gap_status == 'PASS']
                ax.errorbar(subset.k, subset[field], yerr=subset.gap_se, fmt='o-', capsize=2,
                            markersize=3, color=algorithm_colors[algorithm], label=algorithm)
            else:
                ax.plot(subset.k, subset[field], 'o-', markersize=3, color=algorithm_colors[algorithm], label=algorithm)
            failed = table.loc[(table.algorithm == algorithm) & (table.status != 'PASS'), 'k'].tolist()
            if failed:
                ax.plot([], [], 'x', color=algorithm_colors[algorithm], label=f'{algorithm} invalid k: {failed}')
        ax.set(title=title, xlabel='k', ylabel=field, xticks=range(1, 16))
        ax.text(-0.12, 1.05, letter, transform=ax.transAxes, fontsize=13)
        ax.grid(alpha=0.4)
        ax.legend(fontsize=8)
    fig.suptitle(f'SHIP | {target} | All 844 signed SHAP features', fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_figure(fig, output_path, 'clustering_metrics_four_panel', show)


def plot_exploration(rows, labels, coordinates, target, output_path, show):
    table = pd.DataFrame(rows)
    fields = ['silhouette', 'calinski_harabasz', 'davies_bouldin', 'wcss', 'gap', 'bic']
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, field in zip(axes.flat, fields):
        for algorithm in algorithms:
            data = table.loc[(table.algorithm == algorithm) & (table.status == 'PASS')]
            if field == 'bic' and algorithm != 'gmm':
                continue
            ax.plot(data.k, data[field], 'o-', label=algorithm, markersize=3, color=algorithm_colors[algorithm])
            if field == 'gap':
                ax.errorbar(data.k, data[field], yerr=data.gap_se, fmt='none', capsize=2, color=algorithm_colors[algorithm])
        ax.set(title=field, xlabel='Number of clusters', xticks=range(1, 16, 2))
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle(f'SHIP | {target} | Metrics computed in the original 844 SHAP dimensions')
    fig.tight_layout()
    save_figure(fig, output_path, 'clustering_metrics', show)
    plot_four_metrics(table, target, output_path, show)
    for algorithm in algorithms:
        for method, xy in coordinates.items():
            fig, axes = plt.subplots(4, 4, figsize=(16, 15), sharex=True, sharey=True)
            for ax, k in zip(axes.flat, range(2, 16)):
                name = f'{algorithm}_{k:02d}'
                lab = labels[name]
                row = table.loc[(table.algorithm == algorithm) & (table.k == k)].iloc[0]
                if row.status != 'PASS':
                    ax.text(0.5, 0.5, row.status, transform=ax.transAxes, ha='center')
                    ax.set_title(f'k={k}; excluded from selection', fontsize=9)
                    continue
                ax.scatter(xy[:, 0], xy[:, 1], c=lab, cmap='tab20', vmin=0, vmax=19, s=6, alpha=0.8, rasterized=True)
                ax.set_title(f'k={k}; silhouette={row.silhouette:.3f}; min n={row.get("min_cluster_size", 0)}', fontsize=9)
            for ax in axes.flat[14:]:
                ax.axis('off')
            fig.suptitle(f'{target} | {algorithm} | Shared {method} coordinates; visualization only')
            fig.tight_layout(rect=[0, 0, 1, 0.965])
            save_figure(fig, output_path, f'{algorithm}_{method}_comparison', show)



# %%
def save_feature_statistics(data, labels, output_path):
    values = data['feature_shap']
    validate_feature_matrix(values)
    tables = []
    for cluster in np.unique(labels):
        mask = labels == cluster
        table = data['mapping'].copy()
        table.insert(0, 'cluster', int(cluster) + 1)
        table.insert(1, 'n_participants', int(mask.sum()))
        table['signed_mean'] = values[mask].mean(axis=0)
        table['mean_abs_shap'] = np.abs(values[mask]).mean(axis=0)
        tables.append(table)
    pd.concat(tables, ignore_index=True).to_csv(output_path / 'feature_shap_statistics.csv', index=False)


def load_comparison(data):
    previous = data['comparison_path']
    with np.load(previous / 'explore/clustering_input.npz') as saved:
        old_ids = saved['Sub_ID'].astype(str)
        if len(set(old_ids)) != len(old_ids) or set(old_ids) != set(data['Sub_ID']):
            raise ValueError('Old and new clustering do not have the same unique participants.')
        indices = pd.Index(old_ids).get_indexer(data['Sub_ID'])
        if (not np.array_equal(saved['source_row_index'][indices], data['source_row_index'])
                or not np.array_equal(saved['group_names'], data['group_names'])
                or not np.allclose(saved['grouped_shap'][indices], data['grouped_shap'], rtol=1e-10, atol=1e-12)):
            raise ValueError('Grouped comparison data differ from the validated v2 cache.')
    with np.load(previous / 'explore/candidate_labels.npz') as saved:
        candidates = {name: saved[name][indices] for name in saved.files}
    with np.load(previous / 'finalize/final_labels.npz') as saved:
        final_indices = pd.Index(saved['Sub_ID'].astype(str)).get_indexer(data['Sub_ID'])
        if (final_indices < 0).any() or len(saved['Sub_ID']) != len(data['Sub_ID']):
            raise ValueError('Previous final labels have incomplete participant identities.')
        final_labels = saved['labels'][final_indices]
    metrics = pd.read_csv(previous / 'explore/metrics.csv')
    selection = json.loads((previous / 'finalize/selection.json').read_text())
    return candidates, final_labels, metrics, selection


def compare_candidates(data, output_path, candidate_labels, rows):
    previous, _, old_metrics, _ = load_comparison(data)
    comparison_path = output_path / 'comparison'
    comparison_path.mkdir(exist_ok=True)
    comparisons = []
    for row in rows:
        name = f'{row["algorithm"]}_{row["k"]:02d}'
        old = old_metrics.loc[(old_metrics.algorithm == row['algorithm']) & (old_metrics.k == row['k'])].iloc[0]
        record = {'algorithm': row['algorithm'], 'k': row['k'], 'new_status': row['status'], 'old_status': old.status,
                  'ari': np.nan, 'nmi': np.nan,
                  'covariance_note': 'New GMM diag; old GMM full; representation and covariance both change'
                  if row['algorithm'] == 'gmm' else 'Estimator settings unchanged; clustering representation changes'}
        if row['status'] == 'PASS' and old.status == 'PASS':
            record.update(ari=float(adjusted_rand_score(previous[name], candidate_labels[name])),
                          nmi=float(normalized_mutual_info_score(previous[name], candidate_labels[name])))
        comparisons.append(record)
    pd.DataFrame(comparisons).to_csv(comparison_path / 'matched_algorithm_k.csv', index=False)


def compare_final_labels(data, output_path, labels, selection):
    _, old_labels, _, old_selection = load_comparison(data)
    comparison_path = output_path / 'comparison'
    comparison_path.mkdir(exist_ok=True)
    members = data['subjects'].copy()
    members['old_cluster'] = old_labels + 1
    members['new_cluster'] = labels + 1
    members.to_csv(comparison_path / 'aligned_members.csv', index=False)
    pd.crosstab(members.old_cluster, members.new_cluster).to_csv(comparison_path / 'final_labels_crosstab.csv')
    result = {'old_algorithm': old_selection['algorithm'], 'old_k': old_selection['n_clusters'],
              'new_algorithm': selection['algorithm'], 'new_k': selection['n_clusters'],
              'ari': float(adjusted_rand_score(old_labels, labels)),
              'nmi': float(normalized_mutual_info_score(old_labels, labels)),
              'aligned_by': 'Sub_ID', 'old_run': str(data['comparison_path']),
              'interpretation': 'Descriptive agreement; final algorithms or k may differ. GMM covariance changes from full to diag.'}
    write_json(comparison_path / 'final_comparison.json', result)
    (comparison_path / 'grouped_comparison.md').write_text(
        f'Old 41-group selection: {result["old_algorithm"]}, k={result["old_k"]}. '
        f'New 844-feature selection: {result["new_algorithm"]}, k={result["new_k"]}.\n\n'
        f'After Sub_ID alignment, ARI={result["ari"]:.6f}, NMI={result["nmi"]:.6f}. '
        'These are label-agreement measures, not evidence that one representation is more valid. '
        'See matched_algorithm_k.csv for corresponding algorithm/k comparisons; GMM also changes covariance assumptions.\n')


def export_cluster_drivers(data, labels, output_path, target, show):
    """Decompose between-cluster squared distances in the original 844 dimensions."""
    values = data['feature_shap']
    means = np.array([values[labels == c].mean(axis=0) for c in np.unique(labels)])
    sizes = np.array([(labels == c).sum() for c in np.unique(labels)])
    between_ss = (sizes[:, None] * (means - values.mean(axis=0)) ** 2).sum(axis=0)
    total = float(between_ss.sum())
    features = data['mapping'].copy()
    features['between_cluster_ss'] = between_ss
    features['fraction'] = between_ss / total if total else np.nan
    features.to_csv(output_path / 'drivers_by_feature.csv', index=False)
    groups = features.groupby(['group_index', 'group', 'block'], sort=False)[['between_cluster_ss', 'fraction']].sum().reset_index()
    blocks = features.groupby('block', sort=False)[['between_cluster_ss', 'fraction']].sum().reset_index()
    groups.to_csv(output_path / 'drivers_by_group.csv', index=False)
    blocks.to_csv(output_path / 'drivers_by_block.csv', index=False)
    if not np.isclose(groups.between_cluster_ss.sum(), total) or not np.isclose(blocks.between_cluster_ss.sum(), total):
        raise ValueError('Feature-level between-cluster sums of squares were not conserved.')
    fig, axes = plt.subplots(1, 2, figsize=(17, 8), gridspec_kw={'width_ratios': [2, 1]})
    top = features.sort_values('between_cluster_ss', ascending=False, kind='stable').head(20).iloc[::-1]
    axes[0].barh(top.feature, top.fraction * 100, color='#4477AA')
    axes[0].set(xlabel='Share of between-cluster squared distances (%)', title='Top 20 original features')
    axes[0].tick_params(axis='y', labelsize=8)
    axes[1].barh(blocks.block, blocks.fraction * 100, color=grouped.block_colors)
    axes[1].set(xlabel='Share (%)', title='Sum of constituent feature contributions')
    fig.suptitle(f'{target} | Geometric differences between clusters in 844-dimensional SHAP space')
    fig.text(0.05, 0.015, 'Descriptive decomposition, not causal importance. Groups sum original-feature squared differences; group sums are not squared again.', fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    save_figure(fig, output_path, 'cluster_drivers', show)


def explore(data, output_path, target, show):
    started = time.monotonic()
    stage_path = output_path / 'explore'
    stage_path.mkdir(parents=True, exist_ok=True)
    if (stage_path / 'completed.json').exists():
        raise FileExistsError('This exploration is complete; use a new run ID.')
    manifest = {'provenance': data['provenance'], 'parameters': analysis_parameters()}
    manifest_file = stage_path / 'manifest.json'
    if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
        raise ValueError('Cannot resume exploration with changed inputs or parameters.')
    write_json(manifest_file, manifest)
    write_json(stage_path / 'environment.json', environment())
    data['mapping'].to_csv(stage_path / 'feature_group_mapping.csv', index=False)
    data['subjects'].to_csv(stage_path / 'participants.csv', index=False)
    values = data['feature_shap']
    validate_feature_matrix(values)
    input_file = stage_path / 'clustering_input.npz'
    if not input_file.exists():
        from umap import UMAP
        print('Computing shared PCA and UMAP coordinates.', flush=True)
        pca = PCA(n_components=2, svd_solver='full')
        pca_xy = pca.fit_transform(values)
        umap_xy = UMAP(n_neighbors=40, min_dist=0.1, metric='euclidean', random_state=42, n_jobs=1).fit_transform(values)
        np.savez_compressed(input_file, feature_shap=values, Sub_ID=data['Sub_ID'], source_row_index=data['source_row_index'],
                            feature_names=data['feature_names'], group_names=data['group_names'], PCA=pca_xy, UMAP=umap_xy,
                            pca_explained_variance_ratio=pca.explained_variance_ratio_)
    with np.load(input_file) as saved:
        if not np.array_equal(saved['feature_shap'], values) or not np.array_equal(saved['Sub_ID'], data['Sub_ID']):
            raise ValueError('Saved exploration input changed.')
        coordinates = {key: saved[key] for key in ['PCA', 'UMAP']}
    # One reference bank is reused by every algorithm and every k.
    references = [np.random.default_rng(42 + b).uniform(values.min(axis=0), values.max(axis=0), values.shape)
                  for b in range(n_references)]
    write_json(stage_path / 'reference_fingerprints.json', [array_hash(ref) for ref in references])
    rows, all_labels, reference_rows = [], {}, []
    for algorithm in algorithms:
        for k in cluster_numbers:
            candidate_name = f'{algorithm}_{k:02d}'
            candidate_path = stage_path / candidate_name
            candidate_path.mkdir(exist_ok=True)
            result_file = candidate_path / 'candidate.json'
            if result_file.exists():
                result = json.loads(result_file.read_text())
                with np.load(candidate_path / 'labels.npz') as saved:
                    labels, samples = saved['labels'], saved['silhouette']
            else:
                labels, result = fit_candidate(values, algorithm, k, 42)
                result, samples = cluster_metrics(values, labels, result)
                np.savez_compressed(candidate_path / 'labels.npz', labels=labels, silhouette=samples)
                write_json(result_file, result)
            all_labels[candidate_name] = labels
            ref_results = []
            for b, reference in enumerate(references):
                ref_file = candidate_path / f'reference_{b:02d}.json'
                if ref_file.exists():
                    ref_result = json.loads(ref_file.read_text())
                else:
                    _, ref_result = fit_candidate(reference, algorithm, k, 42 + b)
                    write_json(ref_file, ref_result)
                if (b + 1) % 5 == 0:
                    print(f'{target} {candidate_name}: reference {b + 1}/{n_references}', flush=True)
                ref_results.append(ref_result)
                reference_rows.append({**ref_result, 'reference_index': b})
            if result['status'] == 'PASS' and all(r['status'] == 'PASS' for r in ref_results):
                log_reference = np.log([r['wcss'] for r in ref_results])
                result.update(gap=float(log_reference.mean() - np.log(result['wcss'])),
                              gap_se=float(log_reference.std(ddof=0) * np.sqrt(1 + 1 / n_references)), gap_status='PASS')
            else:
                result.update(gap=np.nan, gap_se=np.nan, gap_status='FAILED_FIT')
            write_json(result_file, result)
            rows.append(result)
            pd.DataFrame(rows).to_csv(stage_path / 'metrics.csv', index=False)
            pd.DataFrame(reference_rows).to_csv(stage_path / 'reference_fits.csv', index=False)
            print(f'{target} {candidate_name}: {result["status"]}, silhouette={result.get("silhouette")}, '
                  f'Gap={result["gap"]}, sizes={result.get("cluster_sizes")}', flush=True)
            if result['status'] == 'PASS':
                save_feature_statistics(data, labels, candidate_path)
            if k > 1 and result['status'] == 'PASS' and not (candidate_path / 'diagnostics.svg').exists():
                plot_candidate(values, labels, samples, data['feature_names'], f'{target} | {algorithm} | k={k}', candidate_path, show)
    np.savez_compressed(stage_path / 'candidate_labels.npz', **all_labels)
    suggestions = {algo: gap_suggestion([row for row in rows if row['algorithm'] == algo]) for algo in algorithms}
    write_json(stage_path / 'gap_suggestions.json', suggestions)
    plot_exploration(rows, all_labels, coordinates, target, stage_path, show)
    pd.DataFrame(rows).loc[lambda frame: frame.k == 3].to_csv(stage_path / 'three_class_candidates.csv', index=False)
    pd.DataFrame(data['mapping']).assign(mean_abs_shap=np.abs(values).mean(axis=0)).to_csv(stage_path / 'feature_inventory.csv', index=False)
    compare_candidates(data, output_path, all_labels, rows)
    write_json(stage_path / 'completed.json', {
        'status': 'PASS', 'created_utc': datetime.now(timezone.utc).isoformat(), 'script': fingerprint(script_path),
        'n_features': 844, 'n_failed_observed': sum(row['status'] != 'PASS' for row in rows),
        'n_failed_references': sum(row['status'] != 'PASS' for row in reference_rows), 'n_candidates': len(rows), 'n_reference_fits': len(reference_rows), 'gap_suggestions': suggestions,
        'elapsed_seconds_this_invocation': time.monotonic() - started,
        'peak_memory_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        'interpretation': 'Exploratory segmentation of saved SHAP profiles; two-dimensional islands alone do not establish clusters.'})



def require_exploration(data, output_path):
    stage_path = output_path / 'explore'
    if not (stage_path / 'completed.json').exists():
        raise ValueError('Complete this run exploration before finalization.')
    manifest = json.loads((stage_path / 'manifest.json').read_text())
    if manifest['provenance'] != data['provenance'] or manifest['parameters'] != analysis_parameters():
        raise ValueError('Exploration provenance or parameters differ from current inputs.')
    return stage_path


# %%
def summarize_subset(data, mask):
    values = data['grouped_shap'][mask]
    counts = data['group_feature_counts']
    edges, within = grouped.make_interaction_tables(
        data['between_interactions'][mask], data['within_interactions'][mask],
        data['between_abs_activity'][mask], data['within_abs_activity'][mask],
        data['pair_counts'], data['names'], counts)
    importance = pd.DataFrame({
        'group': data['names'], 'n_features': counts, 'n_participants': int(mask.sum()),
        'signed_mean': values.mean(axis=0), 'mean_abs_grouped_shap': np.abs(values).mean(axis=0),
        'mean_sum_abs_feature_shap': data['grouped_shap_abs_activity'][mask].mean(axis=0),
        'mean_abs_per_feature': data['grouped_shap_abs_activity'][mask].mean(axis=0) / counts,
    })
    singleton = pd.DataFrame({
        'group': data['names'], 'signed_mean': data['grouped_singleton'][mask].mean(axis=0),
        'mean_abs_grouped_singleton': np.abs(data['grouped_singleton'][mask]).mean(axis=0),
    })
    matrices = {}
    for metric in ['mean_abs_aggregated', 'signed_mean', 'mean_abs_per_pair', 'signed_mean_per_pair']:
        matrix = np.zeros((41, 41))
        g, h = edges.group_index_g.to_numpy(), edges.group_index_h.to_numpy()
        matrix[g, h] = edges[metric]
        matrix[h, g] = edges[metric]
        matrices[metric] = matrix
    return {'edges': edges, 'within': within, 'importance': importance, 'singleton': singleton, 'matrices': matrices}


def plot_nonimaging(data, labels, target, output_path, show):
    """Retain every row and explicitly disclose missing source values in scatter panels."""
    if np.isinf(data['nonimaging_data']).any():
        raise ValueError('Infinite non-imaging source values.')
    table = data['subjects'].copy()
    table['cluster'] = labels + 1
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for g, ax in enumerate(axes.flat):
        finite = np.isfinite(data['nonimaging_data'][:, g])
        table[data['names'][g] + '_value'] = data['nonimaging_data'][:, g]
        table[data['names'][g] + '_SHAP'] = data['grouped_shap'][:, g]
        for c in np.unique(labels):
            mask = (labels == c) & finite
            ax.scatter(data['nonimaging_data'][mask, g], data['grouped_shap'][mask, g], s=10,
                       color=plt.get_cmap('tab20')(c), alpha=0.65, label=f'C{c + 1}')
        ax.set(xlabel=grouped.display_label(data['names'][g]), ylabel='Signed SHAP (predicted score units)')
        ax.set_title(f'Observed values: n={finite.sum()}; missing: {(~finite).sum()}', fontsize=10)
        ax.axhline(0, color='gray', lw=0.5)
    axes.flat[-1].legend(fontsize=8)
    fig.suptitle(f'{target} | Non-imaging values and ordinary SHAP by cluster')
    fig.text(0.05, 0.015, 'Missing original values cannot be plotted on a numeric axis; all participants remain in SHAP clustering and rule fitting.', fontsize=10)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    save_figure(fig, output_path, 'nonimaging_value_shap', show)
    table.to_csv(output_path / 'nonimaging_value_shap.csv', index=False)


def finalize(data, output_path, args):
    started = time.monotonic()
    exploration = require_exploration(data, output_path)
    candidate_name = f'{args.algorithm}_{args.n_clusters:02d}'
    candidate = json.loads((exploration / candidate_name / 'candidate.json').read_text())
    if candidate['status'] != 'PASS':
        raise ValueError('Cannot select a failed or unconverged candidate.')
    with np.load(exploration / 'candidate_labels.npz') as saved:
        labels = saved[candidate_name]
    with np.load(exploration / candidate_name / 'labels.npz') as saved:
        if not np.array_equal(labels, saved['labels']):
            raise ValueError('Candidate labels do not match the saved exploration.')
    if labels.shape != (len(data['Sub_ID']),) or not np.array_equal(np.unique(labels), np.arange(args.n_clusters)):
        raise ValueError('Every participant must belong to exactly one selected cluster.')
    stage_path = output_path / 'finalize'
    stage_path.mkdir(exist_ok=False)
    members = data['subjects'].copy()
    members['cluster'] = labels + 1
    members.to_csv(stage_path / 'cluster_members.csv', index=False)
    np.savez_compressed(stage_path / 'final_labels.npz', labels=labels, Sub_ID=data['Sub_ID'],
                        source_row_index=data['source_row_index'], group_names=data['group_names'],
                        feature_names=data['feature_names'])
    selection = {
        'algorithm': args.algorithm, 'n_clusters': args.n_clusters, 'candidate': candidate_name,
        'selection_note': args.selection_note, 'selected_metrics': candidate,
        'gap_suggestions': json.loads((exploration / 'gap_suggestions.json').read_text()),
        'label_hash': array_hash(labels), 'provenance': data['provenance'], 'environment': environment(),
        'multicluster_supported': args.n_clusters > 1,
        'interpretation': 'Exploratory SHAP-profile segmentation, not established biological subtypes.',
    }
    write_json(stage_path / 'selection.json', selection)
    if args.n_clusters == 1:
        save_feature_statistics(data, labels, stage_path)
        compare_final_labels(data, output_path, labels, selection)
        write_json(stage_path / 'completed.json', {
            'status': 'NO_MULTICLUSTER_SUPPORT', 'selection': selection,
            'elapsed_seconds': time.monotonic() - started,
            'peak_memory_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
        (output_path / 'analysis_report.md').write_text(
            f'# SHIP {args.target}: 844-feature SHAP clustering\n\n'
            'No supported multicluster solution was selected.\n\n' + args.selection_note + '\n')
        print('Single-cluster baseline selected; cluster interaction and rule stages are skipped.', flush=True)
        return

    values = data['feature_shap']
    validate_feature_matrix(values)
    masks = {'all_participants': np.ones(len(labels), dtype=bool)}
    masks.update({f'cluster_{c + 1:02d}': labels == c for c in range(args.n_clusters)})
    summaries = {name: summarize_subset(data, mask) for name, mask in masks.items()}
    sizes = np.bincount(labels)
    conservation = {}
    for field in ['feature_shap', 'grouped_shap', 'grouped_singleton', 'between_interactions', 'within_interactions']:
        restored = np.average(np.array([data[field][labels == c].mean(axis=0) for c in range(args.n_clusters)]),
                              axis=0, weights=sizes)
        conservation[field] = grouped.assert_conserved(data[field].mean(axis=0), restored, 'Cluster weighted ' + field)
    medoids = []
    for c in range(args.n_clusters):
        indices = np.flatnonzero(labels == c)
        local = np.argmin(pairwise_distances(values[indices], metric='euclidean').sum(axis=1))
        i = indices[local]
        medoids.append({'cluster': c + 1, 'participant_index': int(i), 'source_row_index': int(data['source_row_index'][i]),
                        'Sub_ID': str(data['Sub_ID'][i]), 'n_participants': len(indices),
                        **{name: float(value) for name, value in zip(data['feature_names'], values[i])}})
    save_feature_statistics(data, labels, stage_path)
    export_cluster_drivers(data, labels, stage_path, args.target, args.show)
    compare_final_labels(data, output_path, labels, selection)
    pd.DataFrame(medoids).to_csv(stage_path / 'cluster_medoids.csv', index=False)
    with np.load(exploration / 'clustering_input.npz') as saved:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, method in zip(axes, ['PCA', 'UMAP']):
            xy = saved[method]
            for c in range(args.n_clusters):
                mask = labels == c
                ax.scatter(xy[mask, 0], xy[mask, 1], s=12, color=plt.get_cmap('tab20')(c),
                           alpha=0.75, label=f'C{c + 1} (n={mask.sum()})')
            ax.set(title=method + ' (visualization only)', xlabel=method + ' 1', ylabel=method + ' 2')
            ax.legend(frameon=False)
        fig.suptitle(f'{args.target} | {args.algorithm}, k={args.n_clusters} | Clustering fitted in 844 signed SHAP dimensions')
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        save_figure(fig, stage_path, 'selected_PCA_UMAP', args.show)
    scales = {metric: max(float(np.abs(summary['matrices'][metric]).max()) for summary in summaries.values()) or 1.0
              for metric in summaries['all_participants']['matrices']}
    bar_fields = [('importance', 'mean_abs_grouped_shap'), ('importance', 'mean_abs_per_feature'),
                  ('within', 'mean_abs_aggregated'), ('within', 'mean_abs_per_pair')]
    bar_scales = {f'{table}_{metric}': max(float(summary[table][metric].max()) for summary in summaries.values()) or 1.0
                  for table, metric in bar_fields}
    network_scales = grouped.consistency_scales([summary['edges'] for summary in summaries.values()],
                                                [summary['singleton'] for summary in summaries.values()],
                                                data['group_feature_counts'])
    write_json(stage_path / 'shared_plot_scales.json', {'heatmaps': scales, 'bars': bar_scales,
               'networks': network_scales, 'network_definitions': grouped.consistency_definitions,
               'scope': 'Shared within this target across all clusters, full sample and both edge scopes'})
    sizes_threshold = max(10, int(np.ceil(0.02 * len(labels))))
    for name, mask in masks.items():
        subset_path = stage_path / name
        subset_path.mkdir()
        summary = summaries[name]
        title = f'{args.target} | {name.replace("_", " ")} (n={mask.sum()})'
        if mask.sum() < sizes_threshold:
            title += ' | small cluster'
        for table in ['edges', 'within', 'importance', 'singleton']:
            summary[table].to_csv(subset_path / f'{table}.csv', index=False)
        for metric, matrix in summary['matrices'].items():
            pd.DataFrame(matrix, index=data['names'], columns=data['names']).to_csv(subset_path / f'matrix_{metric}.csv')
            grouped.plot_heatmaps(matrix, data['names'], title, metric.startswith('signed'), scales[metric],
                                  str(subset_path), args.show, normalized=metric.endswith('per_pair'))
        for table, metric in bar_fields:
            plot_group_bars(summary[table][metric], data['names'], title, table == 'within', str(subset_path), args.show,
                            normalized=metric in ['mean_abs_per_feature', 'mean_abs_per_pair'],
                            shared_max=bar_scales[f'{table}_{metric}'])
        grouped.plot_consistency_outputs(
            summary['edges'], summary['singleton'], data['between_interactions'][mask], data['pair_counts'],
            data['group_feature_counts'], data['names'], title, str(subset_path), args.show, network_scales,
            data['provenance']['inputs']['cache'])
        write_json(subset_path / 'summary.json', {
            'n_participants': int(mask.sum()), 'small_cluster': int(mask.sum()) < sizes_threshold,
            'bootstrap': '500 within-subset participant resamples, seed 33; sample ranking stability, not estimator accuracy',
            'pair_candidates': {'all': 820, 'nonimaging': 292}, 'singleton': 'Saved separately; never mixed with ordinary SHAP',
            'clustering_dimensions': 844, 'display_groups': 41,
            'input': data['provenance']['inputs']['cache'], 'identity_limitation': identity_note,
        })
    plot_nonimaging(data, labels, args.target, stage_path, args.show)
    pd.concat([summary['importance'].assign(subset=name) for name, summary in summaries.items()]).to_csv(
        stage_path / 'all_grouped_shap_statistics.csv', index=False)
    with np.load(exploration / candidate_name / 'labels.npz') as saved:
        plot_candidate(values, labels, saved['silhouette'], data['feature_names'],
                       f'{args.target} | Selected {args.algorithm}, k={args.n_clusters}', stage_path, args.show)
    write_json(stage_path / 'completed.json', {
        'status': 'PASS', 'script': fingerprint(script_path), 'environment': environment(),
        'weighted_mean_conservation_max_errors': conservation, 'saved_candidate_labels_identical': True,
        'network_figures': 'strength / direction-consistency chord and network (plot_consistency_outputs)',
        'n_clustering_features': 844, 'all_medoids_are_cluster_members': True, 'elapsed_seconds': time.monotonic() - started,
        'peak_memory_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})


def consistency(data, output_path, target, show):
    """Add strength / direction-consistency chord and network figures to an existing finalized run."""
    started = time.monotonic()
    stage_path = output_path / 'finalize'
    completed = json.loads((stage_path / 'completed.json').read_text())
    if completed['status'] != 'PASS':
        raise ValueError('Consistency figures need a finalized multicluster run.')
    status_file = stage_path / 'consistency_completed.json'
    scale_file = stage_path / 'shared_consistency_scales.json'
    for path in [status_file, scale_file]:
        if path.exists():
            raise FileExistsError(f'Existing consistency output will not be overwritten: {path}')
    environment()  # fail before writing anything if the recorded package set is unavailable
    with np.load(stage_path / 'final_labels.npz', allow_pickle=False) as saved:
        labels = saved['labels']
        if (not np.array_equal(saved['Sub_ID'], data['Sub_ID'])
                or not np.array_equal(saved['source_row_index'], data['source_row_index'])
                or saved['group_names'].tolist() != data['names']):
            raise ValueError('Saved cluster labels do not match the current participant or group order.')
    members = pd.read_csv(stage_path / 'cluster_members.csv', dtype={'Sub_ID': str})
    if (not np.array_equal(members['cluster'].to_numpy(), labels + 1)
            or members['Sub_ID'].tolist() != data['Sub_ID'].astype(str).tolist()):
        raise ValueError('cluster_members.csv and final_labels.npz differ.')
    n_clusters = int(labels.max()) + 1
    masks = {'all_participants': np.ones(len(labels), dtype=bool)}
    masks.update({f'cluster_{c + 1:02d}': labels == c for c in range(n_clusters)})
    summaries = {name: summarize_subset(data, mask) for name, mask in masks.items()}
    # The rebuilt summaries must reproduce the saved finalize tables before anything new is written.
    for name, summary in summaries.items():
        for table in ['edges', 'singleton']:
            saved = pd.read_csv(stage_path / name / f'{table}.csv')
            numeric = saved.select_dtypes('number').columns
            if (saved.drop(columns=numeric).astype(str).to_dict('list')
                    != summary[table].drop(columns=numeric).astype(str).to_dict('list')
                    or not np.allclose(saved[numeric], summary[table][numeric], rtol=1e-10, atol=1e-12, equal_nan=True)):
                raise ValueError(f'{name}/{table}.csv differs from the rebuilt summary.')
    scales = grouped.consistency_scales([summary['edges'] for summary in summaries.values()],
                                        [summary['singleton'] for summary in summaries.values()],
                                        data['group_feature_counts'])
    with scale_file.open('x') as stream:
        json.dump({'networks': scales, 'definitions': grouped.consistency_definitions,
                   'scope': 'Shared within this target across all clusters, full sample and both edge scopes'},
                  stream, indent=2)
    sizes_threshold = max(10, int(np.ceil(0.02 * len(labels))))
    reports = {}
    for name, mask in masks.items():
        title = f'{target} | {name.replace("_", " ")} (n={mask.sum()})'
        if mask.sum() < sizes_threshold:
            title += ' | small cluster'
        reports[name] = grouped.plot_consistency_outputs(
            summaries[name]['edges'], summaries[name]['singleton'], data['between_interactions'][mask],
            data['pair_counts'], data['group_feature_counts'], data['names'], title, str(stage_path / name), show,
            scales, data['provenance']['inputs']['cache'])
    status = {'status': 'PASS', 'script': fingerprint(script_path), 'environment': environment(),
              'n_clusters': n_clusters, 'subsets': reports, 'saved_tables_reproduced': True,
              'elapsed_seconds': time.monotonic() - started}
    with status_file.open('x') as stream:
        json.dump(status, stream, indent=2)
    print(f'Consistency figures added for {len(masks)} participant sets under {stage_path}', flush=True)



# %%
def rule_mask(values, rule, feature_names):
    """Evaluate structured rule terms without rounding or executing rule text."""
    operations = {'<=': np.less_equal, '>': np.greater, '<': np.less, '>=': np.greater_equal, '==': np.equal}
    mask = np.ones(len(values), dtype=bool)
    for (feature, symbol), threshold in rule.agg_dict.items():
        if feature not in feature_names or symbol not in operations:
            raise ValueError(f'Unexpected rule term: {feature} {symbol}')
        threshold = float(threshold)
        if not np.isfinite(threshold):
            raise ValueError('Nonfinite rule threshold.')
        mask &= operations[symbol](values[:, feature_names.index(feature)], threshold)
    return mask


def descriptive_rule_metrics(mask, positive):
    tp, fp = int((mask & positive).sum()), int((mask & ~positive).sum())
    fn, tn = int((~mask & positive).sum()), int((~mask & ~positive).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    prevalence = float(positive.mean())
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'precision': precision, 'recall': recall, 'f1': f1,
            'n_matched': int(mask.sum()), 'support_all': float(mask.mean()), 'cluster_prevalence': prevalence,
            'lift': precision / prevalence if prevalence else np.nan}


def plot_rule_summary(main_table, target, stage_path, show, space='original-feature SHAP space'):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for row in main_table.itertuples(index=False):
        if row.status == 'no_rule':
            continue
        color = plt.get_cmap('tab20')(row.cluster - 1)
        axes[0].scatter(row.oob_recall, row.oob_precision, color=color)
        axes[0].annotate(f'C{row.cluster}', (row.oob_recall, row.oob_precision))
        axes[1].scatter(row.recall, row.precision, color=color)
        axes[1].annotate(f'C{row.cluster}', (row.recall, row.precision))
    for ax, title in zip(axes[:2], ['Internal OOB screening', 'Full-sample descriptive fidelity']):
        ax.set(xlim=(0, 1.05), ylim=(0, 1.05), xlabel='Recall', ylabel='Precision', title=title)
        ax.grid(alpha=0.2)
    colors = [plt.get_cmap('tab20')(c - 1) for c in main_table.cluster]
    axes[2].bar(main_table.cluster, main_table.support_all.fillna(0), color=colors)
    axes[2].set(xlabel='Cluster primary rule', ylabel='Fraction of all participants matched',
                title='Coverage (rules may overlap)', xticks=main_table.cluster,
                xticklabels=[f'C{c}' for c in main_table.cluster])
    fig.suptitle(f'{target} | Rules in 844-dimensional {space}')
    fig.tight_layout()
    save_figure(fig, stage_path, 'rule_fidelity_and_coverage', show)



def write_report(output_path, target):
    selection = json.loads((output_path / 'finalize/selection.json').read_text())
    rule_report = json.loads((output_path / 'rules/completed.json').read_text())
    primary = pd.read_csv(output_path / 'rules/primary_rules.csv')
    metrics = selection['selected_metrics']
    n = selection['provenance']['n_participants']
    source_values = pd.read_csv(output_path / 'finalize/nonimaging_value_shap.csv')
    missing = {col.removesuffix('_value'): int(source_values[col].isna().sum())
               for col in source_values if col.endswith('_value') and source_values[col].isna().any()}
    drivers = pd.read_csv(output_path / 'finalize/drivers_by_feature.csv')
    blocks = pd.read_csv(output_path / 'finalize/drivers_by_block.csv')
    driver_text = '\n'.join(f'- {row.feature}: {row.fraction:.2%} of between-cluster sum of squares.'
                            for row in drivers.sort_values('fraction', ascending=False, kind='stable').head(5).itertuples())
    block_text = '; '.join(f'{row.block}: {row.fraction:.2%}' for row in blocks.itertuples())
    lines = [f'# SHIP {target}: 844-feature SHAP clustering and rules', '',
             f'Selected {selection["algorithm"]}, k={selection["n_clusters"]}; cluster sizes {metrics["cluster_sizes"]}.',
             f'Silhouette {metrics["silhouette"]:.6f}; CH {metrics["calinski_harabasz"]:.3f}; '
             f'DB {metrics["davies_bouldin"]:.6f}; negative silhouette fraction {metrics["negative_silhouette_fraction"]:.4%}.', '',
             '## Selection and conflicting evidence', '', selection['selection_note'], '',
             '## Computation', '',
             f'All {n} validated participants are clustered using 844 signed original-feature SHAP values, in original predicted-score units. '
             'No z-scoring, absolute-value transformation, group-size division or two-dimensional embedding is used for clustering. '
             'The final labels are loaded from the saved candidate, without refitting.', '',
             'KMeans, spectral clustering and diagonal-covariance GMM are compared for k=2 to 15, with a k=1 baseline. '
             'Gap uses the same 20 min-max uniform reference matrices across algorithms; every reference uses its corresponding estimator. '
             'PCA and UMAP are shared visualization coordinates only.', '',
             'For each participant, signed pairwise terms were summed in the existing v2 cache. Cluster interaction summaries report '
             'mean(abs(group sum)), mean(group sum), mean(sum(abs(feature pairs))) and the latter divided by pair count. '
             'These quantities are distinct. Within-group pairs and k-SII singletons remain separate from ordinary SHAP.', '',
             'Networks rank mean absolute interaction per constituent pair. Within each subset, the original Top 20 is filtered at '
             '80% selection frequency across 500 participant bootstrap resamples (seed 33). Nodes have equal size. '
             'All clusters and the full sample share metric-specific color and edge-width scales. '
             'This bootstrap describes sample ranking stability, not SHAP-IQ estimation accuracy.', '',
             '## Comparison with grouped SHAP clustering', '',
             (output_path / 'comparison/grouped_comparison.md').read_text(), '',
             'The representation changes Euclidean geometry: the 844-feature distance is the sum of squared feature-wise differences, '
             'whereas the 41-group distance squares each within-group signed sum. The latter includes cross-products between constituent '
             'features, which can amplify or cancel their combined differences. Different final partitions therefore need not indicate an '
             'alignment error, and improved silhouette alone does not establish greater biological validity.', '',
             'BIC values compare k only within this target and the 844-dimensional diagonal GMM family. '
             'They are not comparable to the old 41-dimensional full GMM BIC values.', '',
             '## Dimensions distinguishing the selected clusters', '', driver_text, '', block_text + '.', '',
             'These fractions decompose squared differences between cluster means in the original 844-dimensional SHAP space. '
             'They describe this partition geometrically and do not establish causal drivers or biological subtypes.', '',
             '## Primary rules', '',
             'Rules use the same 844 signed SHAP dimensions. Thresholds are SHAP contributions, not raw age, sleep or anatomical measurements. '
             'Internal OOB scores were used to screen rules; full-sample scores below describe fidelity to the fixed clusters.', '',
             '| Cluster | Rule | OOB precision / recall | Full-sample precision / recall | Matched |',
             '|---|---|---|---|---|']
    for row in primary.itertuples(index=False):
        if row.status == 'no_rule':
            lines.append(f'| {row.cluster} | No retained rule | NA | NA | 0 |')
        else:
            lines.append(f'| {row.cluster} | `{row.display_rule}` | {row.oob_precision:.3f} / {row.oob_recall:.3f} '
                         f'| {row.precision:.3f} / {row.recall:.3f} | {row.n_matched} |')
    lines += ['', f'Primary rules leave {rule_report["n_uncovered"]} participants uncovered; '
              f'{rule_report["n_multiple_rules"]} match multiple rules. The original cluster labels remain unchanged.', '',
              '## Validation and limits', '', identity_note, '',
              f'Missing original non-imaging source values: {missing}. '
              'These are retained and agree with the original SHAP input. Every original-feature SHAP value is finite; all participants remain in clustering '
              'and rule fitting. Scatter plots disclose missing source-value counts.', '',
              'This is an exploratory segmentation of model explanations, not validation of biological subtypes or the accuracy of the saved '
              'SHAP-IQ estimates. No predictive model, ordinary SHAP, or SHAP-IQ was re-estimated. No large raw SHAP-IQ pickle was loaded.', '',
              '## Files', '',
              '- `explore/metrics.csv`, `reference_fits.csv`, candidate diagnostics and shared PCA/UMAP grids.',
              '- `finalize/selection.json`, `cluster_members.csv`, `cluster_medoids.csv`, `selected_PCA_UMAP.png`.',
              '- `finalize/all_participants/`, `cluster_01/`, etc.: SHAP and SHAP-IQ tables, SVG and 300 dpi PNG figures.',
              '- `rules/all_rules.csv`, `primary_rules.csv`, `primary_rule_matches.csv`, `rules_if_then.txt`, and fitted rule models.',
              '- `rules/all_rule_matches.npz` and `exact_rule_conditions.json` preserve all rule hits and exact retained-rule thresholds.',
              '- `finalize/feature_shap_statistics.csv`, `drivers_by_feature.csv`, `drivers_by_group.csv`, `drivers_by_block.csv` describe the original 844 dimensions.',
              '- `explore/three_class_candidates.csv` and the selection note document the three-class alternative.',
              '- Stage `completed.json` files contain timings, peak memory, validation results and provenance.', '',
              '## Resources', '', '| Stage | Seconds | Peak resident memory (MiB) |', '|---|---|---|']
    for stage in ['explore', 'finalize', 'rules']:
        report = json.loads((output_path / stage / 'completed.json').read_text())
        seconds = report.get('elapsed_seconds', report.get('elapsed_seconds_this_invocation'))
        lines.append(f'| {stage} | {seconds:.2f} | {report["peak_memory_mb"]:.2f} |')
    (output_path / 'analysis_report.md').write_text('\n'.join(lines) + '\n')



def rules(data, output_path, target, show):
    started = time.monotonic()
    require_exploration(data, output_path)
    final_path = output_path / 'finalize'
    if not (final_path / 'completed.json').exists():
        raise ValueError('Finalize the cluster choice before extracting rules.')
    selection = json.loads((final_path / 'selection.json').read_text())
    if selection['provenance'] != data['provenance']:
        raise ValueError('Final labels refer to different inputs.')
    stage_path = output_path / 'rules'
    stage_path.mkdir(exist_ok=False)
    if not selection['multicluster_supported']:
        write_json(stage_path / 'completed.json', {'status': 'SKIPPED_SINGLE_CLUSTER'})
        return
    with np.load(final_path / 'final_labels.npz') as saved:
        labels = saved['labels']
        if (array_hash(labels) != selection['label_hash'] or not np.array_equal(saved['Sub_ID'], data['Sub_ID'])
                or not np.array_equal(saved['source_row_index'], data['source_row_index'])):
            raise ValueError('Rules require exactly the selected participant labels and order.')
    from imodels import SkopeRulesClassifier
    from imodels.util import score, extract, rule as rule_module
    import joblib
    feature_names = [f'F{i:03d}' for i in range(844)]
    feature_map = dict(zip(feature_names, data['feature_names']))
    feature_mapping = data['mapping'].copy()
    feature_mapping.insert(0, 'internal_name', feature_names)
    feature_mapping['units'] = 'Original-feature SHAP predicted score contribution'
    feature_mapping.to_csv(stage_path / 'rule_feature_mapping.csv', index=False)
    parameters = {'n_estimators': 30, 'precision_min': 0.5, 'recall_min': 0.3, 'max_depth': 4,
                  'max_depth_duplication': 6, 'max_samples': 0.8, 'max_samples_features': 1.0,
                  'max_features': None, 'bootstrap': False, 'bootstrap_features': False,
                  'random_state': 42, 'n_jobs': 1}
    values = data['feature_shap']
    validate_feature_matrix(values)
    frame = pd.DataFrame(values, columns=feature_names)
    all_rules, primary_rules, statuses, oob_checks = [], [], [], []
    all_rule_hits, exact_conditions = {}, []
    hits = data['subjects'].copy()
    instructions = []
    for c in range(selection['n_clusters']):
        positive = labels == c
        estimator = SkopeRulesClassifier(**parameters)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            estimator.fit(values, positive.astype(int), feature_names=feature_names)
        # Verify the fitted tree sample indices leave nonempty, disjoint OOB rows.
        for sample in estimator.estimators_samples_:
            in_bag = np.zeros(len(values), dtype=bool)
            in_bag[sample] = True
            if in_bag.all() or not in_bag.any():
                raise ValueError('Invalid internal OOB split in rule fitting.')
            oob_checks.append({'cluster': c + 1, 'in_bag': int(in_bag.sum()), 'out_of_bag': int((~in_bag).sum())})
        joblib.dump(estimator, stage_path / f'cluster_{c + 1:02d}_rules.joblib')
        cluster_rules = []
        masks_by_rule = {}
        for rule in estimator.rules_:
            mask = rule_mask(values, rule, feature_names)
            # Cross-check exact structured comparisons against the library's query representation.
            library_mask = np.zeros(len(values), dtype=bool)
            library_mask[frame.query(str(rule), engine='python').index.to_numpy()] = True
            if not np.array_equal(mask, library_mask):
                raise ValueError('Structured rule evaluation and library rule text disagree.')
            precision, recall = map(float, rule.args[:2])
            text = str(rule)
            display = re.sub(r'\bF\d{3}\b', lambda m: feature_map[m.group()] + '_SHAP', text)
            record = {'cluster': c + 1, 'rule': text, 'display_rule': display,
                      'n_conditions': len(rule.agg_dict), 'oob_precision': precision, 'oob_recall': recall,
                      'oob_f1': 2 * precision * recall / (precision + recall) if precision + recall else 0,
                      **descriptive_rule_metrics(mask, positive)}
            cluster_rules.append(record)
            masks_by_rule[text] = mask
        cluster_rules.sort(key=lambda r: (-r['oob_f1'], -r['oob_precision'], -r['oob_recall'], r['n_conditions'], r['rule']))
        for number, record in enumerate(cluster_rules, start=1):
            rule_id = f'cluster_{c + 1:02d}_rule_{number:03d}'
            record['rule_id'] = rule_id
            all_rule_hits[rule_id] = masks_by_rule[record['rule']]
            source_rule = next(rule for rule in estimator.rules_ if str(rule) == record['rule'])
            exact_conditions.append({'rule_id': rule_id, 'cluster': c + 1,
                                     'conditions': [{'internal_name': feature, 'feature': feature_map[feature],
                                                     'operator': operator, 'threshold': float(threshold),
                                                     'threshold_text': str(threshold)}
                                                    for (feature, operator), threshold in source_rule.agg_dict.items()],
                                     'units': 'Original-feature SHAP predicted score contribution'})
        all_rules.extend(cluster_rules)
        if cluster_rules:
            best = cluster_rules[0]
            primary_rules.append({**best, 'status': 'PASS'})
            hits[f'cluster_{c + 1:02d}_rule_match'] = masks_by_rule[best['rule']]
            instructions.append(f'Cluster {c + 1}: IF {best["display_rule"]} THEN describe membership in cluster {c + 1}.')
        else:
            primary_rules.append({'cluster': c + 1, 'status': 'no_rule'})
            hits[f'cluster_{c + 1:02d}_rule_match'] = False
            instructions.append(f'Cluster {c + 1}: no rule met the fixed precision/recall thresholds.')
        statuses.append({'cluster': c + 1, 'n_rules': len(cluster_rules), 'status': 'PASS' if cluster_rules else 'no_rule',
                         'warnings': [str(w.message) for w in caught]})
        print(f'{target} rules cluster {c + 1}: {len(cluster_rules)} retained rules.', flush=True)
    all_columns = ['cluster', 'rule_id', 'rule', 'display_rule', 'n_conditions', 'oob_precision', 'oob_recall', 'oob_f1',
                   'tp', 'fp', 'fn', 'tn', 'precision', 'recall', 'f1', 'n_matched', 'support_all', 'cluster_prevalence', 'lift']
    pd.DataFrame(all_rules, columns=all_columns).to_csv(stage_path / 'all_rules.csv', index=False)
    np.savez_compressed(stage_path / 'all_rule_matches.npz', Sub_ID=data['Sub_ID'],
                        source_row_index=data['source_row_index'], rule_ids=np.asarray(list(all_rule_hits), dtype=str),
                        matches=np.column_stack(list(all_rule_hits.values())) if all_rule_hits else np.zeros((len(values), 0), dtype=bool))
    write_json(stage_path / 'exact_rule_conditions.json', exact_conditions)
    main_table = pd.DataFrame(primary_rules).reindex(columns=all_columns + ['status'])
    main_table.to_csv(stage_path / 'primary_rules.csv', index=False)
    hit_columns = [c for c in hits if c.endswith('_rule_match')]
    hits['n_primary_rules_matched'] = hits[hit_columns].sum(axis=1)
    hits.to_csv(stage_path / 'primary_rule_matches.csv', index=False)
    (stage_path / 'rules_if_then.txt').write_text(
        'Rules describe the fixed SHAP-space clusters. Every threshold is a SHAP contribution in predicted score units.\n'
        'These rules do not specify raw age/sleep/brain thresholds and do not reassign cluster labels.\n\n' + '\n\n'.join(instructions) + '\n')
    plot_rule_summary(main_table, target, stage_path, show)
    sources = {module.__name__: fingerprint(inspect.getfile(module)) for module in [score, extract, rule_module]}
    sources['SkopeRulesClassifier'] = fingerprint(inspect.getfile(SkopeRulesClassifier))
    write_json(stage_path / 'completed.json', {
        'status': 'PASS', 'environment': environment(), 'script': fingerprint(script_path),
        'sources': sources, 'parameters': parameters, 'feature_map': feature_map, 'label_hash': selection['label_hash'],
        'n_features': 844, 'feature_shap_hash': array_hash(values), 'cluster_status': statuses, 'oob_sample_counts': oob_checks,
        'all_rule_masks_match_library_query': True, 'n_uncovered': int((hits.n_primary_rules_matched == 0).sum()),
        'n_multiple_rules': int((hits.n_primary_rules_matched > 1).sum()),
        'selection': 'Internal OOB F1, precision, recall descending; number of conditions and rule text ascending',
        'interpretation': 'Descriptive fidelity to fixed, full-sample clusters; no independent validation of clusters or prediction.',
        'elapsed_seconds': time.monotonic() - started,
        'peak_memory_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
    write_report(output_path, target)



def parse_args():
    parser = argparse.ArgumentParser(description='Cluster all 844 signed feature SHAP values and summarize saved SHAP-IQ for SHIP.')
    parser.add_argument('feature_comb', choices=['Sleep_Cov_Brain'])
    parser.add_argument('target', choices=['Stroop', 'Memory'])
    parser.add_argument('--stage', choices=['explore', 'finalize', 'rules', 'consistency'], default='explore')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--algorithm', choices=algorithms)
    parser.add_argument('--n-clusters', type=int, choices=range(1, 16))
    parser.add_argument('--selection-note')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id):
        parser.error('run-id must be a safe directory name.')
    if args.stage == 'finalize' and (args.algorithm is None or args.n_clusters is None or not args.selection_note):
        parser.error('finalize requires --algorithm, --n-clusters and --selection-note.')
    return args



def main():
    args = parse_args()
    with threadpool_limits(limits=1):
        data = load_inputs(args.target)
        output_path = data['model_path'] / 'SHAP_clustering/all_features_SHIP' / args.run_id
        output_path.mkdir(parents=True, exist_ok=True)
        print(f'Output: {output_path}', flush=True)
        if args.stage == 'explore':
            explore(data, output_path, args.target, args.show)
        elif args.stage == 'finalize':
            finalize(data, output_path, args)
        elif args.stage == 'consistency':
            consistency(data, output_path, args.target, args.show)
        else:
            rules(data, output_path, args.target, args.show)



# %%
# Keep the v2 drawing conventions, with a shared target-wide scale for every cluster.
block_names = grouped.block_names
block_limits = grouped.block_limits
block_colors = grouped.block_colors
direction_colors = grouped.direction_colors
display_label = grouped.display_label
top_k, n_bootstrap, bootstrap_threshold, direction_threshold, cache_version = 20, 500, 0.8, 0.8, 2

def plot_group_bars(values, group_names, target, within, output_path, show, normalized=False, shared_max=None):
    values = np.asarray(values)
    fig, axes = plt.subplots(1, 4, figsize=(23, 10), gridspec_kw={'width_ratios': [1, 1, 1, 1.35]})
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.17, wspace=1.05)
    finite = values[np.isfinite(values)]
    xmax = (shared_max or (float(finite.max()) if finite.size else 0.0) or 1.0) * 1.10
    for b, ax in enumerate(axes):
        start, stop = block_limits[b:b + 2]
        ax.barh(np.arange(stop - start), values[start:stop], color=block_colors[b], height=0.65)
        for row in np.flatnonzero(~np.isfinite(values[start:stop])):
            ax.text(xmax * 0.02, row, 'No within-group feature pair', va='center', fontsize=8, color='#666666')
        ax.set_yticks(np.arange(stop - start), [display_label(g) for g in group_names[start:stop]])
        ax.set_ylim(stop - start - 0.5, -0.5)
        ax.set_xlim(0, xmax)
        ax.set_title(block_names[b], fontsize=13)
        ax.tick_params(axis='both', labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#dddddd', linewidth=0.6)
        sns.despine(ax=ax)
    title = 'Within-group pairwise interaction' if within else 'Aggregated SHAP attribution'
    xlabel = 'Mean |within-group pairwise sum|' if within else 'Mean |within-group signed SHAP sum|'
    if normalized:
        title = 'Within-group mean feature-pair interaction magnitude' if within else 'Mean feature-level SHAP magnitude within group'
        xlabel = 'Mean absolute interaction per feature pair' if within else 'Mean absolute SHAP per feature'
    fig.suptitle(f'SHIP | {target} | {title}', fontsize=17, y=0.96)
    fig.supxlabel(xlabel + ' (predicted score units)', fontsize=12, y=0.08)
    note = ('Only distinct feature pairs within each group; singleton terms are excluded. One-feature groups have zero within-group pairs.'
            if within else 'Post-hoc aggregation of saved ordinary SHAP attributions; these are separate from k-SII singleton and pairwise terms.')
    if normalized:
        note += '\nMean constituent magnitude; this is not an additive group attribution.'
    fig.text(0.06, 0.025, note, fontsize=10)
    filename = ('within_group_pair_normalized' if normalized else 'within_group_total_aggregated') if within else (
        'shap_mean_feature_level' if normalized else 'shap_total_aggregated')
    save_figure(fig, output_path, filename, show)


def plot_chord(edges, group_names, target, output_path, show, scope, shared_max, input_fingerprint):
    fig, ax = plt.subplots(figsize=(14, 14))
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.18, top=0.91)
    ax.set_aspect('equal')
    ax.axis('off')
    n_groups = len(group_names)
    angles = np.pi / 2 - 2 * np.pi * np.arange(n_groups) / n_groups
    xy = np.column_stack([np.cos(angles), np.sin(angles)])
    selected = edges.loc[edges['selected']].sort_values('mean_abs_per_pair', kind='stable')
    strength_max = shared_max or 1.0

    for row in selected.itertuples(index=False):
        start, stop = xy[row.group_index_g] * 0.965, xy[row.group_index_h] * 0.965
        curve = CurvePath([start, start * 0.12, stop * 0.12, stop],
                     [CurvePath.MOVETO, CurvePath.CURVE4, CurvePath.CURVE4, CurvePath.CURVE4])
        ax.add_patch(PathPatch(curve, facecolor='none', edgecolor=direction_colors[row.direction],
                                linewidth=5.5 * row.mean_abs_per_pair / strength_max,
                                alpha=0.72, zorder=1))
    for g, group in enumerate(group_names):
        degrees = np.degrees(angles[g])
        block = np.searchsorted(block_limits[1:], g, side='right')
        half_width = 180 / n_groups - 0.8
        ax.add_patch(Wedge((0, 0), 1.03, degrees - half_width, degrees + half_width,
                            width=0.065, facecolor=block_colors[block], edgecolor='white', zorder=2))
        left = xy[g, 0] < -1e-8
        rotation = degrees + 180 if left else degrees
        ax.text(*(xy[g] * 1.09), display_label(group), rotation=rotation,
                rotation_mode='anchor', ha='right' if left else 'left', va='center', fontsize=9)
    for boundary in block_limits[:-1]:
        angle = np.pi / 2 - 2 * np.pi * (boundary - 0.5) / n_groups
        point = np.array([np.cos(angle), np.sin(angle)])
        ax.plot([point[0] * 0.95, point[0] * 1.065], [point[1] * 0.95, point[1] * 1.065],
                color='#222222', linewidth=1.4)
    if selected.empty:
        ax.text(0, 0, 'No edges satisfy the\nTop 20 + bootstrap selection rule.', ha='center', va='center', fontsize=12)
    ax.set_xlim(-1.65, 1.65)
    ax.set_ylim(-1.65, 1.65)
    fig.suptitle(f'SHIP | {target} | Mean feature-pair interaction chord chart', fontsize=17, y=0.975)
    ax.set_title(f'{scope} | {len(selected)} of {len(edges)} group pairs retained | Top 20 and bootstrap frequency >= 80%', fontsize=11, pad=4)
    block_handles = [Patch(facecolor=color, label=name) for color, name in zip(block_colors, block_names)]
    fig.legend(handles=block_handles, loc='lower center', bbox_to_anchor=(0.5, 0.15), ncol=4, frameon=False)
    sign_handles = [Line2D([0], [0], color=direction_colors[direction], linewidth=3, label=label)
                    for direction, label in [('positive', 'Positive in >=80% of participants'),
                                              ('negative', 'Negative in >=80% of participants'),
                                              ('mixed', 'Mixed / insufficient sign consistency')]]
    fig.legend(handles=sign_handles, loc='lower center', bbox_to_anchor=(0.5, 0.12), ncol=3, frameon=False, fontsize=9)
    if len(selected):
        width_handles = [Line2D([0], [0], color='#666666', linewidth=5.5 * fraction,
                                label=f'{strength_max * fraction:.3g}') for fraction in [0.25, 0.5, 1.0]]
        fig.legend(handles=width_handles, title='Mean absolute interaction per feature pair (predicted score units)',
                   loc='lower center', bbox_to_anchor=(0.5, 0.063), ncol=3, frameon=False, fontsize=9, title_fontsize=9)
    fig.text(0.05, 0.015,
             'Post-hoc model interactions, not anatomical or functional connectivity. No arrows or causal interpretation.\n'
             '500 participant bootstraps (seed=33) assess sample ranking stability, not SHAP-IQ estimation accuracy.', fontsize=9)
    save_figure(fig, output_path, f'interaction_chord_pair_normalized_{scope}', show)


def plot_shapiq_network(edges, group_names, target, output_path, show, scope, shared_max, input_fingerprint):
    """Use native pairwise curves with equal category nodes and separately defined direction colors."""
    import shapiq
    from importlib.metadata import version

    n_groups = len(group_names)
    selected = edges.loc[edges['selected']].sort_values('mean_abs_per_pair', kind='stable')
    if (n_groups != 41 or len(set(group_names)) != n_groups
            or not np.isfinite(edges['mean_abs_per_pair']).all() or (edges['mean_abs_per_pair'] < 0).any()
            or (selected['mean_abs_per_pair'] <= 0).any()):
        raise ValueError('Invalid groups or normalized network magnitudes.')
    filename = f'shapiq_network_pair_normalized_{scope}'
    for extension in ['svg', 'png', 'json']:
        if os.path.exists(os.path.join(output_path, f'{filename}.{extension}')):
            raise FileExistsError(f'Existing network output will not be overwritten: {filename}.{extension}')

    keys = [(g,) for g in range(n_groups)] + list(zip(selected['group_index_g'], selected['group_index_h']))
    lookup = {key: index for index, key in enumerate(keys)}
    # Zero singleton placeholders register every node; they do not encode measured singleton terms.
    # This container holds display summaries, not a newly estimated group-player k-SII decomposition.
    values = np.concatenate([np.zeros(n_groups), selected['mean_abs_per_pair'].to_numpy()])
    network_values = shapiq.InteractionValues(
        values=values, index='k-SII', max_order=2, min_order=1, n_players=n_groups,
        baseline_value=0.0, interaction_lookup=lookup, estimated=True
    )
    angles = np.pi / 2 - 2 * np.pi * np.arange(n_groups) / n_groups
    xy = np.column_stack([np.cos(angles), np.sin(angles)])
    pos = {g: xy[g] for g in range(n_groups)}
    # The installed native plot rescales supplied positions to [0, 1].
    node_pos = (xy - xy.min(axis=0)) / np.ptp(xy, axis=0)
    labels = [display_label(g) for g in group_names]
    scale_max = shared_max or 1.0
    fig, ax = shapiq.network_plot(
        interaction_values=network_values, feature_names=labels, show=False,
        pos=pos, draw_threshold=0.0, n_interactions=None, node_size_scaling=0.4,
        min_max_interactions=(0.0, scale_max), plot_original_nodes=False,
        plot_explanation=bool(len(selected)), random_seed=33, adjust_node_pos=False
    )
    # With zero singleton terms and no original graph edges, each patch is one native pair curve.
    # Check the installed renderer before applying the participant sign-consistency colors.
    if len(selected):
        if len(ax.patches) != len(selected):
            plt.close(fig)
            raise RuntimeError('Unexpected SHAP-IQ native edge artists; review the installed plotting API.')
        for patch, row in zip(ax.patches, selected.itertuples(index=False)):
            patch.set_facecolor(direction_colors[row.direction])
            patch.set_alpha(0.72)
            patch.set_zorder(1)
            patch.set_gid(f'pair-{row.group_index_g}-{row.group_index_h}')
    else:
        # The native empty-explanation fallback draws white nodes; replace these with category nodes.
        for patch in list(ax.patches):
            patch.remove()
        ax.text(0.5, 0.5, 'No edges satisfy the\nTop 20 + bootstrap selection rule.',
                ha='center', va='center', fontsize=12)
    for g in range(n_groups):
        block = np.searchsorted(block_limits[1:], g, side='right')
        node = Circle(node_pos[g], radius=0.014, facecolor=block_colors[block],
                      edgecolor='white', linewidth=0.7, zorder=3)
        node.set_gid(f'group-node-{g}')
        ax.add_patch(node)
    for boundary in block_limits[:-1]:
        angle = np.pi / 2 - 2 * np.pi * (boundary - 0.5) / n_groups
        point = np.array([np.cos(angle), np.sin(angle)])
        ax.plot(0.5 + point[0] * np.array([0.47, 0.54]),
                0.5 + point[1] * np.array([0.47, 0.54]), color='#444444', linewidth=1.2)
    for text in ax.texts:
        if text.get_text() not in labels:
            continue
        g = labels.index(text.get_text())
        left = xy[g, 0] < -1e-8
        text.set_position(0.5 + (node_pos[g] - 0.5) * 1.20)
        text.set_rotation(np.degrees(angles[g]) + (180 if left else 0))
        text.set_rotation_mode('anchor')
        text.set_ha('right' if left else 'left')
        text.set_fontsize(9)
    fig.set_size_inches(14, 14)
    fig.subplots_adjust(left=0.06, right=0.94, bottom=0.19, top=0.91)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.35, 1.35)
    fig.suptitle(f'SHIP | {target} | Grouped interaction network', fontsize=17, y=0.975)
    ax.set_title(f'{scope} | {len(selected)} of {len(edges)} group pairs retained | Top 20 and bootstrap frequency >= 80%',
                 fontsize=11, pad=12)
    fig.legend(handles=[Patch(facecolor=c, label=b) for c, b in zip(block_colors, block_names)],
               loc='lower center', bbox_to_anchor=(0.5, 0.155), ncol=4, frameon=False)
    handles = [Line2D([0], [0], color=direction_colors[d], linewidth=3, label=label)
               for d, label in [('positive', 'Positive in >=80% of participants'),
                                ('negative', 'Negative in >=80% of participants'),
                                ('mixed', 'Mixed / insufficient sign consistency')]]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.125), ncol=3, frameon=False, fontsize=9)
    if len(selected):
        handles = [Line2D([0], [0], color='#666666', linewidth=5.5 * f,
                          label=f'{scale_max * f:.3g}') for f in [0.25, 0.5, 1.0]]
        fig.legend(handles=handles, title='Mean absolute interaction per feature pair (predicted score units)',
                   loc='lower center', bbox_to_anchor=(0.5, 0.07), ncol=3, frameon=False, fontsize=9, title_fontsize=9)
    fig.text(0.05, 0.015,
             'SHAP-IQ native pair curves with adjusted display: equal category nodes; singleton terms do not set node size.\n'
             'Post-hoc summaries of the complete 844-feature model, not anatomical connectivity or group-player Shapley interactions.\n'
             '500 participant bootstraps (seed=33) assess sample ranking stability, not SHAP-IQ estimation accuracy.', fontsize=9)
    save_figure(fig, output_path, filename, show)
    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'script': fingerprint(script_path),
        'grouped_input': input_fingerprint,
        'cohort': 'SHIP', 'target': target, 'cache_version': cache_version,
        'group_order': list(group_names), 'shapiq_version': version('shapiq'),
        'function': 'shapiq.network_plot', 'node_radius': 0.014, 'nodes': 'equal category nodes; zero singleton placeholders',
        'edges': 'mean_abs_per_pair; participant sign-consistency colors; no arrows',
        'edge_scope': scope, 'candidate_pairs': len(edges), 'n_selected': len(selected),
        'selected_pairs': [[int(g), int(h)] for g, h in zip(selected['group_index_g'], selected['group_index_h'])],
        'native_edge_scale_max': scale_max, 'native_edge_artist_count': len(selected),
        'ranking_metric': 'mean_abs_per_pair', 'top_k': top_k, 'bootstrap_resamples': n_bootstrap,
        'bootstrap_threshold': bootstrap_threshold, 'seed': 33,
        'direction_threshold_all_participants': direction_threshold,
        'interpretation': 'Post-hoc display summaries; not estimated group-player interactions or estimation-accuracy QC.'
    }
    with open(os.path.join(output_path, filename + '.json'), 'w') as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == '__main__':
    main()
