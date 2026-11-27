import os
import sys

# Keep numerical libraries and plotting caches predictable.
for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[variable] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/sleep_cov_brain_oocv_mpl')
os.environ.setdefault('NUMBA_CACHE_DIR', '/tmp/sleep_cov_brain_oocv_numba')
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)
os.makedirs(os.environ['NUMBA_CACHE_DIR'], exist_ok=True)

import gc
import hashlib
import importlib.util
import json
import pickle
import resource
import time
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
mpl.rcParams['svg.fonttype'] = 'none'


# %%
# Config (no argparse)
feature_comb = 'Sleep_Cov_Brain'
targets = ['Stroop', 'Memory']
run_id = 'spectral_umap_844_20260924'
# 'raw': SkopeRules on the 844 original input features (rules_raw/, Methods); 'shap': SHAP-contribution rules (rules/)
rule_space = 'raw'
rules_folder = {'raw': 'rules_raw', 'shap': 'rules'}[rule_space]
output_run_id = run_id if rule_space == 'shap' else f'{run_id}_raw_rules'
SHOW_PLOTS = False

script_path = Path(__file__).resolve()
code_path = script_path.parent
project_path = code_path.parent.parent
data_path = project_path / 'Data'
models_path = code_path / 'models/AutoGluon_no_DK'
results_path = code_path / 'Results/OOCV_SHAP_clustering'
feature_list_path = code_path / 'Sleep_Cov_Brain_no_DK_feature_list.csv'
cluster_script_path = code_path.parent / 'AutoGluon/plot_SHAP_cluster_SHAP-IQ_Sleep_Cov_Brain_all_features.py'

spec = importlib.util.spec_from_file_location('ship_all_feature_cluster', cluster_script_path)
cluster = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cluster)
grouped = cluster.grouped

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


def fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'size': path.stat().st_size, 'sha256': digest.hexdigest()}


def write_json(path, data):
    def clean(value):
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, (np.integer, np.bool_)):
            return value.item()
        if isinstance(value, (float, np.floating)):
            return float(value) if np.isfinite(value) else None
        return value
    Path(path).write_text(json.dumps(clean(data), indent=2) + '\n')


def save_figure(fig, folder, name):
    fig.savefig(folder / f'{name}.svg', bbox_inches='tight')
    fig.savefig(folder / f'{name}.png', dpi=300, bbox_inches='tight')
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


# %%
# Load the saved SHIP rules and verify their original participant-level hits.
def rule_masks(values, conditions, feature_names):
    positions = {name: i for i, name in enumerate(feature_names)}
    masks = {}
    for item in conditions:
        mask = np.ones(len(values), dtype=bool)
        for part in item['conditions']:
            if part['feature'] not in positions or part['internal_name'] != f"F{positions[part['feature']]:03d}":
                raise ValueError('Rule feature name and original column position disagree.')
            threshold = float(part['threshold'])
            if not np.isfinite(threshold):
                raise ValueError('Nonfinite rule threshold.')
            column = values[:, positions[part['feature']]]
            if part['operator'] == '>':
                mask &= column > threshold
            elif part['operator'] == '>=':
                mask &= column >= threshold
            elif part['operator'] == '<':
                mask &= column < threshold
            elif part['operator'] == '<=':
                mask &= column <= threshold
            elif part['operator'] == '==':
                mask &= column == threshold
            else:
                raise ValueError('Unsupported rule comparison.')
        masks[item['rule_id']] = mask
    return masks


def load_rules(target, names):
    model_path = models_path / target / feature_comb
    source = model_path / 'SHAP_clustering/all_features_SHIP' / run_id
    rules_path = source / rules_folder
    selection = json.loads((source / 'finalize/selection.json').read_text())
    if selection['algorithm'] != 'spectral' or selection['n_clusters'] != (3 if target == 'Stroop' else 4):
        raise ValueError('Unexpected SHIP Spectral clustering selection.')
    complete = json.loads((rules_path / 'completed.json').read_text())
    if complete['status'] != 'PASS' or complete['label_hash'] != selection['label_hash']:
        raise ValueError('Saved SHIP rules and selected labels disagree.')
    feature_map = pd.read_csv(rules_path / 'rule_feature_mapping.csv')
    if feature_map['feature'].tolist() != names or feature_map['internal_name'].tolist() != [f'F{i:03d}' for i in range(844)]:
        raise ValueError('The rule feature mapping differs from the no-DK feature list.')
    primary = pd.read_csv(rules_path / 'primary_rules.csv')
    if (primary['status'] != 'PASS').any() or primary['cluster'].tolist() != list(range(1, selection['n_clusters'] + 1)):
        raise ValueError('Exactly one retained primary rule is required per SHIP cluster.')
    all_conditions = json.loads((rules_path / 'exact_rule_conditions.json').read_text())
    by_id = {item['rule_id']: item for item in all_conditions}
    if len(by_id) != len(all_conditions):
        raise ValueError('Duplicate saved rule identifiers.')
    conditions = [by_id[rule_id] for rule_id in primary['rule_id']]
    if [item['cluster'] for item in conditions] != primary['cluster'].tolist():
        raise ValueError('Primary rules and exact thresholds disagree.')

    ship_file = model_path / 'SHAP/explanation_train_set_train.pkl'
    with ship_file.open('rb') as stream:
        explanation = pickle.load(stream)
    values = np.asarray(explanation.values, dtype=float)
    if list(explanation.feature_names) != names or values.shape != (845, 844) or not np.isfinite(values).all():
        raise ValueError('The saved SHIP SHAP explanation is incompatible with the rules.')
    if rule_space == 'raw':   # rules on the input values of the explanation (missing values fail every term)
        values = np.asarray(explanation.data, dtype=float)
    saved = pd.read_csv(rules_path / 'primary_rule_matches.csv', dtype={'Sub_ID': str})
    if len(saved) != len(values):
        raise ValueError('The saved SHIP rule-hit table has different rows.')
    source_data = pd.read_csv(data_path / 'SHIP_Trend_dataset_renamed.csv', dtype={'Sub_ID': str})
    source_data = source_data.dropna(subset=['Stroop_Test', 'Memory_Test'])
    if not np.array_equal(saved['Sub_ID'].to_numpy(), source_data['Sub_ID'].to_numpy()):
        raise ValueError('The SHIP rule-hit table and source identities disagree.')
    masks = rule_masks(values, conditions, names)
    for c, item in enumerate(conditions, 1):
        field = f'cluster_{c:02d}_rule_match'
        if not np.array_equal(masks[item['rule_id']], saved[field].to_numpy(dtype=bool)):
            raise ValueError(f'The SHIP primary rule cannot be reproduced: {item["rule_id"]}')
    if not np.array_equal(np.column_stack(list(masks.values())).sum(axis=1), saved['n_primary_rules_matched']):
        raise ValueError('The SHIP rule match counts cannot be reproduced.')
    print(f'{target}: reproduced every SHIP primary-rule hit for {len(values)} participants.', flush=True)
    return {'source': source, 'model': model_path, 'primary': primary, 'conditions': conditions,
            'files': {name: fingerprint(path) for name, path in {
                'selection': source / 'finalize/selection.json', 'rules': rules_path / 'primary_rules.csv',
                'conditions': rules_path / 'exact_rule_conditions.json',
                'mapping': rules_path / 'rule_feature_mapping.csv', 'SHIP_SHAP': ship_file}.items()}}


# %%
# Reproduce each external producer's filtering and no-DK preprocessing.
def load_site(target, site, config, source, mapping):
    filename = data_path / config['filename']
    df = pd.read_csv(filename, dtype={'Sub_ID': str}, index_col=config.get('index_col'))
    df = df.dropna(subset=config['dropna']).copy()
    if site == 'VETSA':
        df['PSG_Sleep_Dur'] = np.nan
        df['PSG_Sleep_Eff'] = np.nan
    if df.empty or df['Sub_ID'].isna().any() or not df['Sub_ID'].is_unique:
        raise ValueError('Empty site or missing/duplicate Sub_ID.')
    source_row_index = df.index.to_numpy()
    df = df.copy()
    for column in ['PSG_Sleep_Dur', 'Self_Sleep_Dur']:
        if df[column].max() > 24:
            df[column] = df[column] / 60
    for column in ['PSG_Sleep_Eff', 'Self_Sleep_Eff']:
        if df[column].max() > 2:
            df[column] = df[column] / 100
    for measure in ['thickness', 'area']:
        cols = mapping.loc[mapping['measure'] == measure, 'feature'].tolist()
        df[cols] = df[cols].div(df[cols].sum(axis=1), axis=0)
    cols = mapping.loc[mapping['measure'] == 'volume', 'feature'].tolist()
    df[cols] = df[cols].div(df['EstimatedTotalIntraCranialVol'], axis=0)

    shap_file = source['model'] / 'SHAP' / f'explanation_train_set_test_{config["suffix"]}.pkl'
    with shap_file.open('rb') as stream:
        explanation = pickle.load(stream)
    names = mapping['feature'].tolist()
    values = np.asarray(explanation.values, dtype=float)
    expected_data = df[names].to_numpy(dtype=float)
    if list(explanation.feature_names) != names or values.shape != expected_data.shape or not np.isfinite(values).all():
        raise ValueError(f'{site}: invalid SHAP feature order, dimensions, or values.')
    if not np.allclose(np.asarray(explanation.data, dtype=float), expected_data,
                       rtol=1e-7, atol=1e-10, equal_nan=True):
        raise ValueError(f'{site}: SHAP source data rows do not match the reconstructed input.')
    group_index = mapping['group_index'].to_numpy()
    grouped_shap = grouped.sum_features(values, group_index, 41)
    grouped_abs = grouped.sum_features(np.abs(values), group_index, 41)
    grouped.assert_conserved(values.sum(axis=1), grouped_shap.sum(axis=1), f'{site} SHAP grouping')
    if not np.isfinite(grouped_shap).all():
        raise ValueError(f'{site}: nonfinite grouped SHAP.')
    columns = {'SHAP_row_index': np.arange(len(df)), 'source_row_index': source_row_index,
               'Sub_ID': df['Sub_ID'].to_numpy()}
    subjects = pd.DataFrame(columns)
    rule_values = values if rule_space == 'shap' else np.asarray(explanation.data, dtype=float)
    return {'site': site, 'values': values, 'rule_values': rule_values,
            'grouped_shap': grouped_shap, 'grouped_shap_abs_activity': grouped_abs,
            'subjects': subjects, 'shap_file': shap_file, 'source_file': filename,
            'source_data_nonfinite': int((~np.isfinite(expected_data)).sum())}


def assign_rules(site_data, conditions, names):
    masks = rule_masks(site_data['rule_values'], conditions, names)
    hits = np.column_stack([masks[item['rule_id']] for item in conditions])
    number = hits.sum(axis=1)
    unique = number == 1
    assigned = np.zeros(len(number), dtype=int)
    assigned[unique] = hits[unique].argmax(axis=1) + 1
    status = np.where(number == 0, 'unassigned', np.where(number == 1, 'unique', 'ambiguous'))
    members = site_data['subjects'].copy()
    for c in range(hits.shape[1]):
        members[f'cluster_{c + 1:02d}_rule_match'] = hits[:, c]
    members['n_rules_matched'] = number
    members['assignment_status'] = status
    members['assigned_cluster'] = assigned
    if int((number == 0).sum() + unique.sum() + (number > 1).sum()) != len(number):
        raise ValueError('Rule assignment categories do not conserve participant count.')
    return members


def grouped_shap_table(data, mask, names, counts):
    values = data['grouped_shap'][mask]
    absolute = data['grouped_shap_abs_activity'][mask]
    return pd.DataFrame({'group_index': np.arange(41), 'group': names, 'n_features': counts,
                         'n_participants': int(mask.sum()), 'signed_mean': values.mean(axis=0),
                         'mean_abs_grouped_shap': np.abs(values).mean(axis=0),
                         'mean_sum_abs_feature_shap': absolute.mean(axis=0),
                         'mean_abs_per_feature': absolute.mean(axis=0) / counts})


def plot_feature_shap(data, mask, target, site, label, folder):
    values = data['values'][mask]
    names = np.asarray(data['feature_names'])
    magnitude = np.abs(values).mean(axis=0)
    ranked = np.lexsort((np.arange(len(names)), -magnitude))[:20]
    table = pd.DataFrame({'rank': np.arange(1, 21), 'feature': names[ranked],
                          'mean_abs_shap': magnitude[ranked], 'signed_mean_shap': values[:, ranked].mean(axis=0)})
    table.to_csv(folder / 'ordinary_shap_top20.csv', index=False)
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh(np.arange(len(ranked)), magnitude[ranked][::-1], color='#4477AA')
    ax.set_yticks(np.arange(len(ranked)), names[ranked][::-1], fontsize=8)
    ax.set_xlabel('Mean |ordinary feature SHAP| (predicted score units)')
    ax.set_title(f'SHIP-trained {target} model | {site} | {label} (n={mask.sum()})')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    save_figure(fig, folder, 'ordinary_shap_top20')


# %%
# Validate and aggregate saved participant-level SHAP-IQ once per external site.
def aggregate_site_shapiq(data, mapping, target, output_path):
    site = data['site']
    shapiq_file = models_path / target / feature_comb / 'shapiq' / f'ivs_SHIP_{sites[site]["suffix"]}.pkl'
    started = time.monotonic()
    print(f'{target} {site}: loading saved SHAP-IQ from {shapiq_file}', flush=True)
    with shapiq_file.open('rb') as stream:
        ivs = pickle.load(stream)
    result = grouped.aggregate_interactions(ivs, mapping['group_index'].to_numpy(), 41, len(data['subjects']))
    del ivs
    gc.collect()
    between, within, singleton, between_abs, within_abs, pair_counts, baseline, metadata, errors = result
    cache_file = output_path / 'participant_grouped_values.npz'
    np.savez_compressed(cache_file, between_interactions=between, within_interactions=within,
                        between_abs_activity=between_abs, within_abs_activity=within_abs,
                        grouped_singleton=singleton, baseline_values=baseline, pair_counts=pair_counts,
                        Sub_ID=data['subjects']['Sub_ID'].to_numpy(dtype=str),
                        source_row_index=data['subjects']['source_row_index'].to_numpy(),
                        group_names=np.asarray(data['group_names'], dtype=str))
    for field, values in [('between_interactions', between), ('within_interactions', within),
                          ('between_abs_activity', between_abs), ('within_abs_activity', within_abs),
                          ('grouped_singleton', singleton)]:
        data[field] = values
    data['pair_counts'] = pair_counts
    write_json(output_path / 'shapiq_validation.json', {
        'status': 'PASS', 'n_participants': len(data['subjects']), 'metadata': metadata,
        'conservation': errors, 'source': fingerprint(shapiq_file),
        'participant_identity': 'Position follows the producer Parallel input order; original pickle has no Sub_ID.',
        'elapsed_seconds': time.monotonic() - started,
        'peak_memory_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
    print(f'{target} {site}: grouped {len(data["subjects"])} saved SHAP-IQ objects.', flush=True)


def load_site_shapiq_cache(data, output_path):
    report = json.loads((output_path / 'shapiq_validation.json').read_text())
    if report['status'] != 'PASS':
        raise ValueError('The existing site SHAP-IQ cache did not pass validation.')
    with np.load(output_path / 'participant_grouped_values.npz', allow_pickle=False) as saved:
        if (not np.array_equal(saved['Sub_ID'], data['subjects']['Sub_ID'].to_numpy(dtype=str))
                or not np.array_equal(saved['source_row_index'], data['subjects']['source_row_index'].to_numpy())
                or not np.array_equal(saved['group_names'], np.asarray(data['group_names'], dtype=str))):
            raise ValueError('Cached site SHAP-IQ participant or group order differs.')
        for field in ['between_interactions', 'within_interactions', 'between_abs_activity',
                      'within_abs_activity', 'grouped_singleton', 'pair_counts']:
            data[field] = saved[field]
    print(f'{data["site"]}: reused validated participant-level grouped SHAP-IQ cache.', flush=True)


def summarize_interaction(data, mask):
    values = data['grouped_shap'][mask]
    counts = data['group_feature_counts']
    edges, within = grouped.make_interaction_tables(
        data['between_interactions'][mask], data['within_interactions'][mask],
        data['between_abs_activity'][mask], data['within_abs_activity'][mask],
        data['pair_counts'], data['group_names'], counts)
    singleton = pd.DataFrame({'group_index': np.arange(41), 'group': data['group_names'],
                              'signed_mean': data['grouped_singleton'][mask].mean(axis=0),
                              'mean_abs_grouped_singleton': np.abs(data['grouped_singleton'][mask]).mean(axis=0)})
    matrices = {}
    for metric in ['mean_abs_aggregated', 'signed_mean', 'mean_abs_per_pair', 'signed_mean_per_pair']:
        matrix = np.zeros((41, 41))
        g, h = edges.group_index_g.to_numpy(), edges.group_index_h.to_numpy()
        matrix[g, h] = edges[metric]
        matrix[h, g] = edges[metric]
        matrices[metric] = matrix
    return {'edges': edges, 'within': within, 'singleton': singleton, 'matrices': matrices}


def plot_interaction(data, mask, summary, target, site, label, folder, scales, source):
    title = f'{target} model to {site} | {label} (n={mask.sum()})'
    for table in ['edges', 'within', 'singleton']:
        summary[table].to_csv(folder / f'{table}.csv', index=False)
    for metric, matrix in summary['matrices'].items():
        pd.DataFrame(matrix, index=data['group_names'], columns=data['group_names']).to_csv(folder / f'matrix_{metric}.csv')
        grouped.plot_heatmaps(matrix, data['group_names'], title, metric.startswith('signed'),
                              scales['heatmaps'][metric], str(folder), SHOW_PLOTS,
                              normalized=metric.endswith('per_pair'))
    for metric, normalized in [('mean_abs_aggregated', False), ('mean_abs_per_pair', True)]:
        cluster.plot_group_bars(summary['within'][metric], data['group_names'], title, True,
                                str(folder), SHOW_PLOTS, normalized=normalized,
                                shared_max=scales['within'][metric])
    grouped.plot_consistency_outputs(
        summary['edges'], summary['singleton'], data['between_interactions'][mask], data['pair_counts'],
        data['group_feature_counts'], data['group_names'], title, str(folder), SHOW_PLOTS, scales['networks'],
        source, cohort=None)
    write_json(folder / 'summary.json', {
        'site': site, 'target': target, 'subgroup': label, 'n_participants': int(mask.sum()),
        'interpretation': 'Rule-unique external members; grouped saved explanations of the complete SHIP-trained model.',
        'bootstrap': '500 within-subgroup participant resamples; sample ranking stability, not estimator accuracy',
        'source': source})


# %%
def run_target(target):
    started = time.monotonic()
    output_path = results_path / target / f'{feature_comb}_no_DK' / output_run_id
    if (output_path / 'completed.json').exists():
        print(f'{target}: completed output already exists; refusing to overwrite.', flush=True)
        return
    if output_path.exists() and any(output_path.iterdir()):
        print(f'{target}: resuming incomplete output after checking saved site inputs.', flush=True)
    mapping, names = grouped.make_group_mapping(pd.read_csv(feature_list_path))
    source = load_rules(target, mapping['feature'].tolist())
    selected_sites = ['Liege', 'VETSA', 'Pitts'] + (
        ['KI', 'Juelich_sess-1', 'Juelich_sess-2', 'Juelich_sess-SD'] if target == 'Memory' else [])
    output_path.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(output_path / 'feature_group_mapping.csv', index=False)
    data_by_site = {}
    statuses = []
    for site in selected_sites:
        site_path = output_path / site
        site_path.mkdir(exist_ok=True)
        try:
            data = load_site(target, site, sites[site], source, mapping)
            data['feature_names'] = mapping['feature'].tolist()
            data['group_names'] = names
            data['group_feature_counts'] = np.bincount(mapping['group_index'], minlength=41)
            members = assign_rules(data, source['conditions'], data['feature_names'])
            members_file = site_path / 'members.csv'
            if members_file.exists():
                previous = pd.read_csv(members_file, dtype={'Sub_ID': str})
                pd.testing.assert_frame_equal(previous, members, check_dtype=False)
            else:
                members.to_csv(members_file, index=False)
            data['members'] = members
            data_by_site[site] = data
            counts = members['assignment_status'].value_counts()
            for c in range(1, len(source['conditions']) + 1):
                statuses.append({'target': target, 'site': site, 'group': f'cluster_{c:02d}',
                                 'n_participants': len(members), 'n': int((members.assigned_cluster == c).sum()),
                                 'rule_hit_n': int(members[f'cluster_{c:02d}_rule_match'].sum()),
                                 'status': 'PASS'})
            statuses.append({'target': target, 'site': site, 'group': 'unassigned',
                             'n_participants': len(members), 'n': int(counts.get('unassigned', 0)),
                             'status': 'PASS'})
            statuses.append({'target': target, 'site': site, 'group': 'ambiguous',
                             'n_participants': len(members), 'n': int(counts.get('ambiguous', 0)),
                             'status': 'PASS'})
            print(f'{target} {site}: {len(members)} rows; unique={int(counts.get("unique", 0))}, '
                  f'unassigned={int(counts.get("unassigned", 0))}, ambiguous={int(counts.get("ambiguous", 0))}.', flush=True)
        except Exception as error:
            statuses.append({'target': target, 'site': site, 'group': 'input', 'status': 'FAILED',
                             'reason': str(error)})
            write_json(site_path / 'failure.json', {'stage': 'input', 'error': str(error)})
            print(f'{target} {site}: input FAILED: {error}', flush=True)
    if not data_by_site:
        raise ValueError(f'{target}: no external site passed SHAP identity validation.')

    for site, data in data_by_site.items():
        if site.startswith('Juelich'):
            data['shapiq_status'] = 'UNAVAILABLE_SESSION_IDENTITY'
            continue
        site_path = output_path / site
        try:
            if (site_path / 'shapiq_validation.json').exists() and (site_path / 'participant_grouped_values.npz').exists():
                load_site_shapiq_cache(data, site_path)
            else:
                aggregate_site_shapiq(data, mapping, target, site_path)
            data['shapiq_status'] = 'PASS'
        except Exception as error:
            data['shapiq_status'] = 'FAILED'
            data['shapiq_reason'] = str(error)
            write_json(site_path / 'shapiq_failure.json', {'stage': 'SHAP-IQ', 'error': str(error)})
            print(f'{target} {site}: SHAP-IQ FAILED: {error}', flush=True)

    # Use one display scale per target and metric across SHIP and all external subgroups.
    ship_cache = grouped.load_grouped_cache(str(source['model'] / 'shapiq/grouped_SHIP_v2'), target, feature_comb)
    ship_cache['group_names'] = names
    ship_cache['group_feature_counts'] = np.bincount(mapping['group_index'], minlength=41)
    summaries = [summarize_interaction(ship_cache, np.ones(len(ship_cache['grouped_shap']), dtype=bool))]
    site_summaries = {}
    bar_max = float(np.abs(ship_cache['grouped_shap']).mean(axis=0).max())
    for site, data in data_by_site.items():
        members = data['members']
        masks = {'all_participants': np.ones(len(members), dtype=bool)}
        masks.update({f'cluster_{c:02d}': (members.assigned_cluster.to_numpy() == c)
                      for c in range(1, len(source['conditions']) + 1)})
        data['masks'] = masks
        for mask in masks.values():
            if mask.any():
                bar_max = max(bar_max, float(np.abs(data['grouped_shap'][mask]).mean(axis=0).max()))
        if data['shapiq_status'] == 'PASS':
            site_summaries[site] = {label: summarize_interaction(data, mask)
                                    for label, mask in masks.items() if mask.any()}
            summaries.extend(site_summaries[site].values())
    scales = {
        'heatmaps': {metric: max(float(np.abs(s['matrices'][metric]).max()) for s in summaries) or 1.0
                     for metric in summaries[0]['matrices']},
        'within': {metric: max(float(s['within'][metric].max()) for s in summaries) or 1.0
                   for metric in ['mean_abs_aggregated', 'mean_abs_per_pair']},
        'grouped_shap': bar_max or 1.0,
        'networks': grouped.consistency_scales([s['edges'] for s in summaries], [s['singleton'] for s in summaries],
                                               ship_cache['group_feature_counts']),
    }
    write_json(output_path / 'shared_plot_scales.json', scales)

    figure_rows = []
    for site, data in data_by_site.items():
        site_path = output_path / site
        for label, mask in data['masks'].items():
            if not mask.any():
                figure_rows.append({'target': target, 'site': site, 'subgroup': label,
                                    'n': 0, 'status': 'EMPTY', 'shapiq_status': data['shapiq_status']})
                continue
            folder = site_path / label
            folder.mkdir(exist_ok=True)
            grouped_shap_table(data, mask, names, data['group_feature_counts']).to_csv(
                folder / 'grouped_shap_importance.csv', index=False)
            title = f'{target} model to {site} | {label} (n={mask.sum()})'
            cluster.plot_group_bars(np.abs(data['grouped_shap'][mask]).mean(axis=0), names,
                                    title, False, str(folder), SHOW_PLOTS, shared_max=scales['grouped_shap'])
            plot_feature_shap(data, mask, target, site, label, folder)
            if data['shapiq_status'] == 'PASS':
                source_file = models_path / target / feature_comb / 'shapiq' / f'ivs_SHIP_{sites[site]["suffix"]}.pkl'
                plot_interaction(data, mask, site_summaries[site][label], target, site, label,
                                 folder, scales, fingerprint(source_file))
            figure_rows.append({'target': target, 'site': site, 'subgroup': label,
                                'n': int(mask.sum()), 'status': 'PASS',
                                'shapiq_status': data['shapiq_status'], 'figure_dir': str(folder)})
        write_json(site_path / 'validation.json', {
            'status': 'PASS', 'site': site, 'target': target, 'n_participants': len(data['members']),
            'source': fingerprint(data['source_file']), 'SHAP': fingerprint(data['shap_file']),
            'feature_count': 844, 'group_count': 41, 'source_data_nonfinite': data['source_data_nonfinite'],
            'SHAP_data_row_match': True, 'SHAP_group_conservation': True,
            'SHAP_IQ': data['shapiq_status'], 'SHAP_IQ_reason': data.get('shapiq_reason',
                'Juelich SHAP-IQ session identity cannot be verified.' if site.startswith('Juelich') else None)})

    pd.DataFrame(statuses).to_csv(output_path / 'site_rule_summary.csv', index=False)
    pd.DataFrame(figure_rows).to_csv(output_path / 'figure_index.csv', index=False)
    write_json(output_path / 'provenance.json', {
        'target': target, 'feature_comb': feature_comb, 'source_rules': source['files'],
        'feature_list': fingerprint(feature_list_path), 'script': fingerprint(script_path),
        'rule_interpretation': ('Exact saved SHAP-contribution thresholds of the SHIP 844-feature Spectral primary rules.'
                                if rule_space == 'shap' else
                                'Exact saved original-feature thresholds (SkopeRules, rules_raw) of the SHIP 844-feature '
                                'Spectral primary rules; a missing feature value fails the rule term.'),
        'assignment': 'Only one primary-rule hit gives a subgroup; zero and multiple hits remain separate.',
        'Juelich': 'No session-resolved SHAP-IQ objects; all three sessions are SHAP-only.',
        'SHAP_IQ_identity_limit': 'Historical objects lack Sub_ID; saved producer input order and object count establish positional correspondence.'})
    write_json(output_path / 'completed.json', {
        'status': 'PASS' if all(row.get('status') != 'FAILED' for row in statuses) and
                  all(d['shapiq_status'] != 'FAILED' for d in data_by_site.values()) else 'PARTIAL',
        'elapsed_seconds': time.monotonic() - started,
        'peak_memory_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        'sites': {site: {'n': len(d['members']), 'shapiq_status': d['shapiq_status']}
                  for site, d in data_by_site.items()}})
    print(f'{target}: saved rule transfer results under {output_path}', flush=True)


def audit_results(target, force=False):
    output_path = results_path / target / f'{feature_comb}_no_DK' / output_run_id
    if (output_path / 'audit.json').exists() and not force:
        print(f'{target}: completed audit already exists; refusing to overwrite.', flush=True)
        return
    completed = json.loads((output_path / 'completed.json').read_text())
    if completed['status'] != 'PASS':
        raise ValueError(f'{target}: the rule-transfer run is not complete.')
    figure_table = pd.read_csv(output_path / 'figure_index.csv')
    site_rows, file_rows, checks = [], [], {'site_counts': True, 'figure_pairs': True,
                                              'matrix_csv': True, 'grouped_shap_csv': True}
    for site in ['Liege', 'VETSA', 'Pitts'] + (
            ['KI', 'Juelich_sess-1', 'Juelich_sess-2', 'Juelich_sess-SD'] if target == 'Memory' else []):
        site_path = output_path / site
        members = pd.read_csv(site_path / 'members.csv', dtype={'Sub_ID': str})
        n = len(members)
        if (members['Sub_ID'].isna().any() or not members['Sub_ID'].is_unique
                or not np.array_equal(members['n_rules_matched'],
                    members[[c for c in members if c.endswith('_rule_match')]].sum(axis=1))):
            raise ValueError(f'{site}: participant identity or rule-hit counts are invalid.')
        unique = int((members.assignment_status == 'unique').sum())
        unassigned = int((members.assignment_status == 'unassigned').sum())
        ambiguous = int((members.assignment_status == 'ambiguous').sum())
        if unique + unassigned + ambiguous != n or unique != int((members.assigned_cluster > 0).sum()):
            raise ValueError(f'{site}: rule assignment counts do not conserve participants.')
        row = {'target': target, 'site': site, 'n_participants': n,
               'unique_n': unique, 'unique_fraction': unique / n,
               'unassigned_n': unassigned, 'unassigned_fraction': unassigned / n,
               'ambiguous_n': ambiguous, 'ambiguous_fraction': ambiguous / n,
               'shapiq_status': json.loads((site_path / 'validation.json').read_text())['SHAP_IQ']}
        for c in range(1, 4 if target == 'Stroop' else 5):
            row[f'cluster_{c:02d}_unique_n'] = int((members.assigned_cluster == c).sum())
            row[f'cluster_{c:02d}_rule_hit_n'] = int(members[f'cluster_{c:02d}_rule_match'].sum())
            row[f'cluster_{c:02d}_rule_hit_fraction'] = row[f'cluster_{c:02d}_rule_hit_n'] / n
        site_rows.append(row)

        entries = figure_table.loc[figure_table.site == site]
        if len(entries) != (4 if target == 'Stroop' else 5):
            raise ValueError(f'{site}: missing subgroup index rows.')
        for entry in entries.itertuples(index=False):
            expected_n = n if entry.subgroup == 'all_participants' else int(
                (members.assigned_cluster == int(entry.subgroup[-2:])).sum())
            if entry.n != expected_n:
                raise ValueError(f'{site} {entry.subgroup}: indexed count differs from members.')
            folder = site_path / entry.subgroup
            if expected_n == 0:
                if folder.exists():
                    raise ValueError(f'{site} {entry.subgroup}: empty subgroup has a figure folder.')
                continue
            table = pd.read_csv(folder / 'grouped_shap_importance.csv')
            if (len(table) != 41 or table['group_index'].tolist() != list(range(41))
                    or not (table.n_participants == expected_n).all()
                    or not np.isfinite(table.mean_abs_grouped_shap).all()):
                raise ValueError(f'{site} {entry.subgroup}: invalid 41-group ordinary SHAP table.')
            if entry.shapiq_status == 'PASS':
                edges = pd.read_csv(folder / 'edges.csv')
                within = pd.read_csv(folder / 'within.csv')
                if len(edges) != 820 or len(within) != 41:
                    raise ValueError(f'{site} {entry.subgroup}: incomplete interaction table.')
                g, h = edges.group_index_g.to_numpy(), edges.group_index_h.to_numpy()
                for metric in ['mean_abs_aggregated', 'signed_mean',
                               'mean_abs_per_pair', 'signed_mean_per_pair']:
                    matrix = pd.read_csv(folder / f'matrix_{metric}.csv', index_col=0).to_numpy(dtype=float)
                    if (matrix.shape != (41, 41) or not np.allclose(matrix, matrix.T)
                            or not np.allclose(np.diag(matrix), 0)
                            or not np.allclose(matrix[g, h], edges[metric])):
                        raise ValueError(f'{site} {entry.subgroup}: matrix and edge CSV disagree for {metric}.')
            elif list(folder.glob('interaction_*.png')) or list(folder.glob('shapiq_network_*.png')):
                raise ValueError(f'{site} {entry.subgroup}: interaction image exists without identified source.')
            png = sorted(folder.glob('*.png'))
            svg = sorted(folder.glob('*.svg'))
            expected_figures = 16 if entry.shapiq_status == 'PASS' else 2
            if len(png) != expected_figures or [p.stem for p in png] != [p.stem for p in svg]:
                raise ValueError(f'{site} {entry.subgroup}: missing PNG/SVG figure pairs.')
            for image in png:
                file_rows.append({'target': target, 'site': site, 'subgroup': entry.subgroup,
                                  'n_participants': expected_n, 'figure': image.stem,
                                  'png': str(image.relative_to(output_path)),
                                  'svg': str(image.with_suffix('.svg').relative_to(output_path))})

    coverage = pd.DataFrame(site_rows)
    coverage.to_csv(output_path / 'site_coverage.csv', index=False)
    pd.DataFrame(file_rows).to_csv(output_path / 'figure_files.csv', index=False)
    lines = [f'# {target}: external transfer of SHIP Sleep_Cov_Brain Spectral rules', '',
             ('The primary SHIP rules are applied to saved external ordinary SHAP contributions from the same no-DK model.'
              if rule_space == 'shap' else
              'The primary SHIP rules (original input features) are applied to the external input features of the same no-DK model.'),
             'Subgroups contain only participants who match exactly one primary rule; they are not newly fitted external clusters.', '',
             '| Site / session | N | Unique | Unassigned | Ambiguous | SHAP-IQ |',
             '|---|---:|---:|---:|---:|---|']
    for row in site_rows:
        lines.append(f'| {row["site"]} | {row["n_participants"]} | {row["unique_n"]} '
                     f'({row["unique_fraction"]:.1%}) | {row["unassigned_n"]} '
                     f'| {row["ambiguous_n"]} | {row["shapiq_status"]} |')
    lines += ['', f'Figure pairs: {len(file_rows)}; see `figure_files.csv` for every SVG and PNG.',
              'See `site_coverage.csv` for each rule hit rate and unique subgroup size.', '']
    if target == 'Memory':
        lines.append('Juelich sessions 1, 2 and SD are kept separate. Their shared saved SHAP-IQ filename has no session or participant identifier, so no Juelich interaction plots were made.')
    lines += ['Historical SHAP-IQ objects lack participant IDs; positional matching follows their validated producer input order.',
              'Small rule-matched subgroups and participant bootstrap ranks are descriptive; neither validates external cluster accuracy or SHAP-IQ estimation accuracy.', '',
              f'Elapsed time: {completed["elapsed_seconds"]:.1f} s; peak resident memory: {completed["peak_memory_mb"]:.1f} MiB.', '']
    (output_path / 'report.md').write_text('\n'.join(lines))
    write_json(output_path / 'audit.json', {'status': 'PASS', 'target': target,
                                            'n_sites': len(site_rows), 'n_figure_pairs': len(file_rows),
                                            'checks': checks, 'current_script': fingerprint(script_path)})
    print(f'{target}: audited {len(site_rows)} sites and {len(file_rows)} SVG/PNG figure pairs.', flush=True)


# %%
def consistency_tables(data, mask):
    edges, _ = grouped.make_interaction_tables(
        data['between_interactions'][mask], data['within_interactions'][mask],
        data['between_abs_activity'][mask], data['within_abs_activity'][mask],
        data['pair_counts'], data['group_names'], data['group_feature_counts'])
    singleton = pd.DataFrame({'group_index': np.arange(41), 'group': data['group_names'],
                              'signed_mean': data['grouped_singleton'][mask].mean(axis=0),
                              'mean_abs_grouped_singleton': np.abs(data['grouped_singleton'][mask]).mean(axis=0)})
    return edges, singleton


def check_saved_table(saved_file, table):
    saved = pd.read_csv(saved_file)
    numeric = saved.select_dtypes('number').columns
    if (saved.drop(columns=numeric).astype(str).to_dict('list') != table.drop(columns=numeric).astype(str).to_dict('list')
            or not np.allclose(saved[numeric], table[numeric], rtol=1e-10, atol=1e-12, equal_nan=True)):
        raise ValueError(f'{saved_file} differs from the rebuilt site summary.')


def run_consistency(target):
    """Add strength / direction-consistency chord and network figures to completed rule-transfer results."""
    started = time.monotonic()
    output_path = results_path / target / f'{feature_comb}_no_DK' / output_run_id
    completed = json.loads((output_path / 'completed.json').read_text())
    if completed['status'] != 'PASS':
        raise ValueError(f'{target}: rule-transfer results are not complete.')
    scale_file = output_path / 'shared_consistency_scales.json'
    index_file = output_path / 'consistency_figure_index.csv'
    for path in [scale_file, index_file]:
        if path.exists():
            raise FileExistsError(f'{target}: existing consistency output will not be overwritten: {path}')
    mapping, names = grouped.make_group_mapping(pd.read_csv(feature_list_path))
    pd.testing.assert_frame_equal(mapping, pd.read_csv(output_path / 'feature_group_mapping.csv', keep_default_na=False),
                                  check_dtype=False)
    counts = np.bincount(mapping['group_index'], minlength=41)
    index = pd.read_csv(output_path / 'figure_index.csv')
    index = index.loc[(index['status'] == 'PASS') & (index['shapiq_status'] == 'PASS')].reset_index(drop=True)

    # Rebuild every subgroup from the saved site caches and require the saved tables to match.
    cases = []
    for site, rows in index.groupby('site', sort=False):
        site_path = output_path / site
        if json.loads((site_path / 'shapiq_validation.json').read_text())['status'] != 'PASS':
            raise ValueError(f'{target} {site}: site SHAP-IQ cache did not pass validation.')
        data = {'group_names': names, 'group_feature_counts': counts}
        with np.load(site_path / 'participant_grouped_values.npz', allow_pickle=False) as saved:
            for field in ['between_interactions', 'within_interactions', 'between_abs_activity',
                          'within_abs_activity', 'grouped_singleton', 'pair_counts']:
                data[field] = saved[field]
            if saved['group_names'].tolist() != names:
                raise ValueError(f'{target} {site}: cached group order differs.')
            cached_ids = saved['Sub_ID'].tolist()
        members = pd.read_csv(site_path / 'members.csv', dtype={'Sub_ID': str})
        if members['Sub_ID'].tolist() != cached_ids:
            raise ValueError(f'{target} {site}: members.csv and the SHAP-IQ cache differ in participant order.')
        for row in rows.itertuples(index=False):
            mask = (np.ones(len(members), dtype=bool) if row.subgroup == 'all_participants' else
                    members['assigned_cluster'].to_numpy() == int(row.subgroup.split('_')[1]))
            if int(mask.sum()) != int(row.n):
                raise ValueError(f'{target} {site} {row.subgroup}: subgroup size differs from figure_index.csv.')
            folder = Path(row.figure_dir)
            edges, singleton = consistency_tables(data, mask)
            check_saved_table(folder / 'edges.csv', edges)
            check_saved_table(folder / 'singleton.csv', singleton)
            cases.append({'site': site, 'subgroup': row.subgroup, 'folder': folder, 'mask': mask, 'data': data,
                          'edges': edges, 'singleton': singleton,
                          'source': fingerprint(site_path / 'participant_grouped_values.npz')})

    # Use one display scale per target across SHIP and all external subgroups, as for the other figures.
    ship_cache = grouped.load_grouped_cache(str(models_path / target / feature_comb / 'shapiq/grouped_SHIP_v2'),
                                            target, feature_comb)
    ship_cache['group_names'], ship_cache['group_feature_counts'] = names, counts
    ship_edges, ship_singleton = consistency_tables(ship_cache, np.ones(len(ship_cache['Sub_ID']), dtype=bool))
    scales = grouped.consistency_scales([ship_edges] + [case['edges'] for case in cases],
                                        [ship_singleton] + [case['singleton'] for case in cases], counts)
    with scale_file.open('x') as stream:
        json.dump({'networks': scales, 'definitions': grouped.consistency_definitions,
                   'scope': 'Shared within this target across SHIP all participants and all external subgroups'},
                  stream, indent=2)

    rows = []
    for case in cases:
        mask, data = case['mask'], case['data']
        title = f'{target} model to {case["site"]} | {case["subgroup"]} (n={mask.sum()})'
        reports = grouped.plot_consistency_outputs(
            case['edges'], case['singleton'], data['between_interactions'][mask], data['pair_counts'], counts, names,
            title, str(case['folder']), SHOW_PLOTS, scales, case['source'], cohort=None)
        rows.append({'target': target, 'site': case['site'], 'subgroup': case['subgroup'], 'n': int(mask.sum()),
                     'selected_all': reports['all']['network'], 'selected_nonimaging': reports['nonimaging']['network'],
                     'figure_dir': str(case['folder'])})
    pd.DataFrame(rows).to_csv(index_file, index=False, mode='x')
    print(f'{target}: consistency figures added for {len(rows)} external subgroups '
          f'({time.monotonic() - started:.1f} s).', flush=True)


if __name__ == '__main__':
    # Stage: 'run' (default) transfers rules and draws everything; 'consistency' only adds the
    # strength / direction-consistency figures to completed results.
    stage = sys.argv[1] if len(sys.argv) > 1 else 'run'
    if stage not in ['run', 'consistency']:
        raise SystemExit(f'Unknown stage {stage!r}; use "run" or "consistency".')
    for target in targets:
        if stage == 'consistency':
            run_consistency(target)
        else:
            run_target(target)
            audit_results(target)
