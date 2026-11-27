import os
import sys

# SkopeRules uses sets; keep rule extraction reproducible.
if __name__ == '__main__' and os.environ.get('PYTHONHASHSEED') != '42':
    os.environ['PYTHONHASHSEED'] = '42'
    os.execv(sys.executable, [sys.executable] + sys.argv)

for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[variable] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/sleep_cov_brain_cluster_mpl')
os.environ.setdefault('NUMBA_CACHE_DIR', '/tmp/sleep_cov_brain_cluster_numba')

import argparse
import importlib.util
import json
import pickle
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


# %%
"""
Paths and fixed alternative selections
"""
script_path = Path(__file__).resolve()
base_script = script_path.with_name('plot_SHAP_cluster_SHAP-IQ_Sleep_Cov_Brain_all_features.py')
spec = importlib.util.spec_from_file_location('all_features_cluster', base_script)
cluster = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cluster)

source_run_id = 'signed_shap_844_20260916'
default_run_id = 'spectral_umap_844_20260924'
selected_k = {'Stroop': 3, 'Memory': 4}


def check_source(data, source_path, target, k):
    exploration = source_path / 'explore'
    if not (exploration / 'completed.json').is_file():
        raise ValueError('The original exploration must be complete.')
    manifest = json.loads((exploration / 'manifest.json').read_text())
    if manifest['provenance'] != data['provenance'] or manifest['parameters'] != cluster.analysis_parameters():
        raise ValueError('The source exploration differs from the current input data or settings.')
    candidate = json.loads((exploration / f'spectral_{k:02d}/candidate.json').read_text())
    if candidate['status'] != 'PASS':
        raise ValueError('The requested Spectral candidate is invalid.')
    with np.load(exploration / 'candidate_labels.npz') as saved:
        labels = saved[f'spectral_{k:02d}']
    with np.load(exploration / f'spectral_{k:02d}/labels.npz') as saved:
        if not np.array_equal(labels, saved['labels']):
            raise ValueError('The saved Spectral label copies disagree.')
    if len(labels) != len(data['Sub_ID']) or not np.array_equal(np.unique(labels), np.arange(k)):
        raise ValueError('The Spectral labels are incomplete.')
    return exploration, candidate, labels


def prepare_output(output_path, source_exploration, candidate, labels, target, k):
    output_path.mkdir(parents=True, exist_ok=True)
    link = output_path / 'explore'
    if not link.exists() and not link.is_symlink():
        link.symlink_to(source_exploration, target_is_directory=True)
    if not link.is_symlink() or link.resolve() != source_exploration.resolve():
        raise ValueError('This run points to a different exploration.')
    record = output_path / 'spectral_source.json'
    source = {
        'target': target, 'source_run': str(source_exploration.parent),
        'candidate': f'spectral_{k:02d}', 'candidate_metrics': candidate,
        'source_manifest': cluster.fingerprint(source_exploration / 'manifest.json'),
        'candidate_labels_hash': cluster.array_hash(labels),
        'candidate_refitted': False,
        'selection_basis': 'User-chosen UMAP visualization with fixed 844-dimensional Spectral candidate; PCA and UMAP were not used for fitting.',
        'limitation': 'UMAP projection alone does not establish distinct biological subtypes.',
    }
    if record.exists():
        if json.loads(record.read_text()) != source:
            raise ValueError('Existing spectral run provenance differs.')
    else:
        cluster.write_json(record, source)


def summarize_selection(data, output_path, target, k):
    final_path = output_path / 'finalize'
    if not (final_path / 'completed.json').is_file() or not (output_path / 'rules/completed.json').is_file():
        raise ValueError('Finish clustering summaries and rules before making the interpretation report.')
    with np.load(final_path / 'final_labels.npz', allow_pickle=False) as saved:
        labels = saved['labels']
        if not np.array_equal(saved['Sub_ID'], data['Sub_ID']):
            raise ValueError('Participant identities differ from the selected labels.')
    values = data['feature_shap']
    names = data['feature_names']
    distributions = []
    for c in range(k):
        mask = labels == c
        for i, name in enumerate(names):
            x = values[mask, i]
            distributions.append({'cluster': c + 1, 'n_participants': int(mask.sum()), 'feature': name,
                                  'signed_mean': float(x.mean()), 'mean_abs_shap': float(np.abs(x).mean()),
                                  'q25': float(np.quantile(x, 0.25)), 'median': float(np.median(x)),
                                  'q75': float(np.quantile(x, 0.75)),
                                  'positive_fraction': float((x > 0).mean())})
    pd.DataFrame(distributions).to_csv(final_path / 'feature_shap_distributions.csv', index=False)
    contrasts = []
    for a in range(k):
        for b in range(a + 1, k):
            difference = values[labels == a].mean(axis=0) - values[labels == b].mean(axis=0)
            squared = difference ** 2
            for i, name in enumerate(names):
                contrasts.append({'cluster_a': a + 1, 'cluster_b': b + 1, 'feature': name,
                                  'mean_a_minus_b': float(difference[i]),
                                  'squared_difference_share': float(squared[i] / squared.sum())})
    pd.DataFrame(contrasts).to_csv(final_path / 'pairwise_centroid_contrasts.csv', index=False)
    raw_rows = []
    for c in range(k):
        for i, name in enumerate(names[:8]):
            x = data['nonimaging_data'][labels == c, i]
            x = x[np.isfinite(x)]
            raw_rows.append({'cluster': c + 1, 'feature': name, 'n_observed': len(x),
                             'mean': float(x.mean()), 'q25': float(np.quantile(x, 0.25)),
                             'median': float(np.median(x)), 'q75': float(np.quantile(x, 0.75))})
    pd.DataFrame(raw_rows).to_csv(final_path / 'nonimaging_raw_distributions.csv', index=False)
    features = pd.read_csv(final_path / 'feature_shap_statistics.csv')
    blocks = features.groupby(['cluster', 'block'], sort=False).signed_mean.sum().unstack()
    ages = features.loc[features.feature == 'Age_at_Scan'].set_index('cluster')
    raw = pd.read_csv(final_path / 'nonimaging_value_shap.csv')
    profile = pd.DataFrame({'n_participants': ages.n_participants,
                            'mean_age_years': raw.groupby('cluster').Age_at_Scan_value.mean(),
                            'mean_age_shap': ages.signed_mean,
                            'mean_CT_total_shap': blocks['Thickness'],
                            'mean_SA_total_shap': blocks['Surface area'],
                            'mean_ASEG_total_shap': blocks['ASEG']})
    profile.to_csv(final_path / 'interpretation_profile_summary.csv')

    fig, axes = cluster.plt.subplots(1, 2, figsize=(12, 4.5))
    locations = np.arange(k)
    axes[0].bar(locations, profile.mean_age_shap, color='#4477AA')
    axes[0].set(title='Age contribution', ylabel='Mean signed SHAP contribution')
    for offset, (column, name, color) in enumerate([
            ('mean_CT_total_shap', 'All thickness', '#EE6677'),
            ('mean_SA_total_shap', 'All surface area', '#228833'),
            ('mean_ASEG_total_shap', 'All ASEG', '#CCBB44')]):
        axes[1].bar(locations + (offset - 1) * 0.24, profile[column], width=0.24,
                    label=name, color=color)
    axes[1].set(title='Sum of contributions within each anatomical block',
                ylabel='Mean summed signed SHAP contribution')
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.axhline(0, color='black', linewidth=0.6)
        ax.set_xticks(locations, [f'C{c + 1} (n={(labels == c).sum()})' for c in range(k)])
    fig.suptitle(f'{target} | Saved Spectral k={k} | Descriptive cluster means')
    fig.text(0.02, 0.02, 'Signed SHAP indicates predicted-score direction; brain blocks contain many features.', fontsize=8)
    fig.tight_layout(rect=[0, 0.065, 1, 0.95])
    cluster.save_figure(fig, final_path, 'interpretation_block_profiles', False)

    top = pd.read_csv(final_path / 'drivers_by_feature.csv').sort_values('fraction', ascending=False, kind='stable').head(12)
    indices = [list(names).index(name) for name in top.feature]
    means = np.array([values[labels == c].mean(axis=0)[indices] for c in range(k)])
    fig, ax = cluster.plt.subplots(figsize=(13, max(5, 1.1 * k)))
    cluster.sns.heatmap(means, ax=ax, cmap='RdBu_r', center=0, annot=True, fmt='.2f',
                        xticklabels=top.feature, yticklabels=[f'C{c+1} (n={(labels==c).sum()})' for c in range(k)],
                        cbar_kws={'label': 'Mean signed SHAP contribution'})
    ax.set_title(f'{target} | Saved Spectral k={k} | Top 12 centroid-separating features')
    ax.tick_params(axis='x', labelrotation=60, labelsize=8)
    fig.tight_layout()
    cluster.save_figure(fig, final_path, 'spectral_cluster_profiles', False)

    root = data['model_path'] / 'SHAP_clustering/all_features_SHIP'
    for run_id, name in [('signed_shap_844_20260916', 'previous_two_cluster'),
                         ('bic_gmm_interpretation_20260922', 'previous_gmm')]:
        with np.load(root / run_id / 'finalize/final_labels.npz', allow_pickle=False) as previous:
            if not np.array_equal(previous['Sub_ID'], data['Sub_ID']):
                raise ValueError(f'Participant order differs from {run_id}.')
            old_labels = previous['labels']
        pd.crosstab(pd.Series(old_labels + 1, name=name),
                    pd.Series(labels + 1, name='spectral_cluster')).to_csv(final_path / f'{name}_crosstab.csv')

    selection = json.loads((final_path / 'selection.json').read_text())
    rules = pd.read_csv(output_path / 'rules/primary_rules.csv')
    drivers = pd.read_csv(final_path / 'drivers_by_feature.csv').sort_values('fraction', ascending=False, kind='stable')
    report = [f'# SHIP {target}: cluster-level results of the 844-feature spectral clustering, k={k}', '',
              f'The spectral labels saved by the exploratory run are reused, as selected after inspection of the UMAP projection; cluster sizes are {np.bincount(labels).tolist()}. '
              'Spectral clustering was fitted on the 844 signed SHAP values; UMAP is used for display only.',
              f'Silhouette: {selection["selected_metrics"]["silhouette"]:.3f}. '
              'The result describes patterns of model contributions; biological subtypes cannot be inferred from the two-dimensional projection.', '',
              '## Cluster means', '',
              '| Cluster | n | Mean age (years) | Age SHAP | Thickness total | Area total | ASEG total |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for c, row in profile.iterrows():
        report.append(f'| C{c} | {int(row.n_participants)} | {row.mean_age_years:.2f} | '
                      f'{row.mean_age_shap:+.3f} | {row.mean_CT_total_shap:+.3f} | '
                      f'{row.mean_SA_total_shap:+.3f} | {row.mean_ASEG_total_shap:+.3f} |')
    report += ['', 'These values are cluster means; the sign only indicates the direction of the contribution to the predicted score. '
               'A brain block is the signed sum over several features and does not equal the share of that block in the clustering distance.',
               f'The feature with the largest share of the between-cluster squared mean difference in the 844 dimensions is {drivers.iloc[0].feature} '
               f'({drivers.iloc[0].fraction:.1%}). This is a geometric description, not a causal explanation.', '',
               '## Primary rules', '',
               '| Cluster | Rule status | Precision (full sample) | Recall (full sample) |',
               '|---|---|---:|---:|']
    for row in rules.itertuples():
        if row.status == 'no_rule':
            report.append(f'| C{row.cluster} | no qualifying rule | — | — |')
        else:
            report.append(f'| C{row.cluster} | see `rules/primary_rules.csv` | {row.precision:.1%} | {row.recall:.1%} |')
    report += ['', 'Rule thresholds are SHAP contribution values of the original features; they only describe the fixed labels and do not reassign members.', '',
               '## Files', '',
               '- `finalize/cluster_members.csv`: Sub_ID and label; `selected_PCA_UMAP.png`: two-dimensional display.',
               '- `finalize/interpretation_block_profiles.png`, `spectral_cluster_profiles.png`: contribution profiles.',
               '- `finalize/feature_shap_distributions.csv`, `pairwise_centroid_contrasts.csv`: cluster-level values in the 844 dimensions.',
               '- `finalize/previous_two_cluster_crosstab.csv`, `previous_gmm_crosstab.csv`: comparison with the earlier solutions.',
               '- `SHAP-IQ_subgroup_figure_index.md`: SHAP-IQ figures and value tables of the 41 groups per cluster.',
               '- `rules/primary_rules.csv`, `all_rules.csv`: rules and their descriptive metrics.',
               '- `shapiq_delivery_audit.json`: audit of figures, identities, interaction statistics and network edge filtering.', '',
               'SHAP-IQ values were summarised post hoc into 41 groups from the saved participant-level results of the full 844-feature model; '
               'no model was retrained and neither SHAP nor SHAP-IQ values were recomputed.', '']
    (output_path / 'spectral_summary.md').write_text('\n'.join(report))
    cluster.write_json(output_path / 'spectral_delivery_status.json', {
        'status': 'PASS', 'target': target, 'algorithm': 'spectral', 'k': k,
        'cluster_sizes': np.bincount(labels), 'labels_equal_saved_candidate': True,
        'feature_shap_distributions': len(distributions), 'pairwise_contrasts': len(contrasts),
        'input_source': json.loads((output_path / 'spectral_source.json').read_text()),
    })
    print(f'Saved {target} Spectral k={k} interpretation summary.', flush=True)


def rules_raw(data, output_path, target, k):
    """
    Rule descriptions of the fixed SHAP clusters in the 844 original AutoGluon input features
    (SkopeRules as in the Sleep_Cov analysis and the Methods). Written next to the SHAP-space rules in rules_raw/.
    """
    import collections, collections.abc, six, sklearn
    collections.Iterable = collections.abc.Iterable
    sklearn.externals.six = six
    import skrules
    from skrules import SkopeRules

    started = time.monotonic()
    final_path = output_path / 'finalize'
    selection = json.loads((final_path / 'selection.json').read_text())
    # Same data inputs as the clustering; only the plotting-code fingerprints may differ (edited after 2026-10-01)
    code_files = ['plot_helper', 'grouped_cluster_script']
    def data_inputs(provenance):
        provenance = json.loads(json.dumps(provenance, default=str))
        provenance['inputs'] = {name: v for name, v in provenance['inputs'].items() if name not in code_files}
        return provenance
    if data_inputs(selection['provenance']) != data_inputs(data['provenance']) or selection['n_clusters'] != k:
        raise ValueError('Final labels refer to different inputs.')
    code_fingerprints = {name: {'clustering': selection['provenance']['inputs'][name],
                                'rules_raw': data['provenance']['inputs'][name]} for name in code_files}
    stage_path = output_path / 'rules_raw'
    stage_path.mkdir(exist_ok=False)
    with np.load(final_path / 'final_labels.npz') as saved:
        labels = saved['labels']
        if (cluster.array_hash(labels) != selection['label_hash'] or not np.array_equal(saved['Sub_ID'], data['Sub_ID'])
                or not np.array_equal(saved['source_row_index'], data['source_row_index'])):
            raise ValueError('Rules require exactly the selected participant labels and order.')

    # Original input values of the SHAP explanation (= AutoGluon training features, parcels ratio-adjusted)
    shap_file = data['model_path'] / 'SHAP/explanation_train_set_train.pkl'
    with shap_file.open('rb') as stream:
        explanation = pickle.load(stream)
    values = np.asarray(explanation.data, dtype=float)
    if (list(explanation.feature_names) != data['feature_names'].tolist() or values.shape != (len(labels), 844)
            or not np.array_equal(np.asarray(explanation.values, dtype=float), data['feature_shap'])
            or not np.allclose(values[:, :8], data['nonimaging_data'], equal_nan=True)):
        raise ValueError('The SHAP input values do not belong to the clustered SHAP values.')
    if np.isnan(values[:, 8:]).any():
        raise ValueError('Missing brain feature values.')

    feature_names = [f'F{i:03d}' for i in range(844)]
    feature_map = dict(zip(feature_names, data['feature_names']))
    units = 'Original feature value (AutoGluon input; CT/SA as fraction of the summed parcels, volumes divided by TIV)'
    feature_mapping = data['mapping'].copy()
    feature_mapping.insert(0, 'internal_name', feature_names)
    feature_mapping['units'] = units
    feature_mapping.to_csv(stage_path / 'rule_feature_mapping.csv', index=False)
    # same SkopeRules settings as the Sleep_Cov rules (AutoGluon/SHAP-cluster_rules_AutoGluon.py)
    parameters = {'n_estimators': 30, 'recall_min': 0.30, 'max_depth': 4, 'max_depth_duplication': 6,
                  'max_samples': 0.80, 'max_features': None, 'random_state': 42}
    frame = pd.DataFrame(values, columns=feature_names)
    term = re.compile(r'(F\d{3}) (<=|>|<|>=) (\S+)')
    operations = {'<=': np.less_equal, '>': np.greater, '<': np.less, '>=': np.greater_equal}
    all_rules, primary_rules, statuses, exact_conditions, instructions = [], [], [], [], []
    all_rule_hits = {}
    hits = data['subjects'].copy()
    for c in range(k):
        positive = labels == c
        sr = SkopeRules(feature_names=feature_names, **parameters).fit(frame, positive.astype(int))
        cluster_rules = []
        for number, (text, (precision, recall, _)) in enumerate(sr.rules_, start=1):   # sorted by OOB F1
            parts = text.split(' and ')
            terms = [term.fullmatch(part) for part in parts]
            if not all(terms):
                raise ValueError(f'Unexpected rule text: {text}')
            mask = np.ones(len(values), dtype=bool)   # NaN fails every comparison, as in pandas query
            for match in terms:
                mask &= operations[match[2]](values[:, int(match[1][1:])], float(match[3]))
            library_mask = np.zeros(len(values), dtype=bool)
            library_mask[frame.query(text).index.to_numpy()] = True
            if not np.array_equal(mask, library_mask):
                raise ValueError('Structured rule evaluation and library rule text disagree.')
            rule_id = f'cluster_{c + 1:02d}_rule_{number:03d}'
            record = {'cluster': c + 1, 'rule_id': rule_id, 'rule': text,
                      'display_rule': re.sub(r'\bF\d{3}\b', lambda m: feature_map[m.group()], text),
                      'n_conditions': len(parts), 'oob_precision': float(precision), 'oob_recall': float(recall),
                      'oob_f1': 2 * precision * recall / (precision + recall) if precision + recall else 0,
                      **cluster.descriptive_rule_metrics(mask, positive)}
            cluster_rules.append(record)
            all_rule_hits[rule_id] = mask
            exact_conditions.append({'rule_id': rule_id, 'cluster': c + 1,
                                     'conditions': [{'internal_name': m[1], 'feature': feature_map[m[1]], 'operator': m[2],
                                                     'threshold': float(m[3]), 'threshold_text': m[3]} for m in terms],
                                     'units': units})
        all_rules.extend(cluster_rules)
        if cluster_rules:
            best = cluster_rules[0]
            primary_rules.append({**best, 'status': 'PASS'})
            hits[f'cluster_{c + 1:02d}_rule_match'] = all_rule_hits[best['rule_id']]
            instructions.append(f'Cluster {c + 1}: IF {best["display_rule"]} THEN describe membership in cluster {c + 1}.')
        else:
            primary_rules.append({'cluster': c + 1, 'status': 'no_rule'})
            hits[f'cluster_{c + 1:02d}_rule_match'] = False
            instructions.append(f'Cluster {c + 1}: no rule met the fixed precision/recall thresholds.')
        statuses.append({'cluster': c + 1, 'n_rules': len(cluster_rules), 'status': 'PASS' if cluster_rules else 'no_rule'})
        print(f'{target} raw-feature rules cluster {c + 1}: {len(cluster_rules)} retained rules.', flush=True)

    all_columns = ['cluster', 'rule_id', 'rule', 'display_rule', 'n_conditions', 'oob_precision', 'oob_recall', 'oob_f1',
                   'tp', 'fp', 'fn', 'tn', 'precision', 'recall', 'f1', 'n_matched', 'support_all', 'cluster_prevalence', 'lift']
    pd.DataFrame(all_rules, columns=all_columns).to_csv(stage_path / 'all_rules.csv', index=False)
    np.savez_compressed(stage_path / 'all_rule_matches.npz', Sub_ID=data['Sub_ID'],
                        source_row_index=data['source_row_index'], rule_ids=np.asarray(list(all_rule_hits), dtype=str),
                        matches=np.column_stack(list(all_rule_hits.values())))
    cluster.write_json(stage_path / 'exact_rule_conditions.json', exact_conditions)
    main_table = pd.DataFrame(primary_rules).reindex(columns=all_columns + ['status'])
    main_table.to_csv(stage_path / 'primary_rules.csv', index=False)
    hit_columns = [c for c in hits if c.endswith('_rule_match')]
    hits['n_primary_rules_matched'] = hits[hit_columns].sum(axis=1)
    hits.to_csv(stage_path / 'primary_rule_matches.csv', index=False)
    (stage_path / 'rules_if_then.txt').write_text(
        'Rules describe the fixed SHAP-space clusters with the original AutoGluon input features (raw age, sex, BMI, '
        'sleep, depressive score; CT/SA as fraction of the summed parcels; volumes divided by TIV).\n'
        'The cluster labels are not reassigned.\n\n' + '\n\n'.join(instructions) + '\n')
    cluster.plot_rule_summary(main_table, target, stage_path, False, space='original input feature space')
    cluster.write_json(stage_path / 'completed.json', {
        'status': 'PASS', 'environment': cluster.environment(), 'script': cluster.fingerprint(script_path),
        'sources': {'skrules': cluster.fingerprint(skrules.__file__.replace('__init__.py', 'skope_rules.py')),
                    'SHAP_input_values': cluster.fingerprint(shap_file)},
        'plotting_code_fingerprints': code_fingerprints,
        'parameters': parameters, 'label_hash': selection['label_hash'], 'n_features': 844,
        'feature_values_hash': cluster.array_hash(np.nan_to_num(values, nan=-999.0)), 'cluster_status': statuses,
        'n_missing_values': int(np.isnan(values).sum()),
        'missing_values': 'Passed to SkopeRules as NaN (as in the Sleep_Cov rules); a rule term with a missing value is not met.',
        'n_uncovered': int((hits.n_primary_rules_matched == 0).sum()),
        'n_multiple_rules': int((hits.n_primary_rules_matched > 1).sum()),
        'selection': 'First SkopeRules rule per cluster (rules sorted by out-of-bag F1)',
        'interpretation': 'Descriptive fidelity to fixed, full-sample clusters; no independent validation of clusters or prediction.',
        'elapsed_seconds': time.monotonic() - started})


def main():
    parser = argparse.ArgumentParser(description='Finalize saved 844-feature Spectral clustering for SHIP.')
    parser.add_argument('feature_comb', choices=['Sleep_Cov_Brain'])
    parser.add_argument('target', choices=list(selected_k))
    parser.add_argument('--run-id', default=default_run_id)
    parser.add_argument('--stage', choices=['all', 'finalize', 'rules', 'summarize', 'rules_raw'], default='all')
    args = parser.parse_args()
    if not args.run_id.replace('_', '').replace('-', '').replace('.', '').isalnum():
        parser.error('Use a safe run ID containing letters, numbers, underscores, hyphens or periods.')
    with threadpool_limits(limits=1):
        data = cluster.load_inputs(args.target)
        root = data['model_path'] / 'SHAP_clustering/all_features_SHIP'
        source = root / source_run_id
        output = root / args.run_id
        if output.resolve() == source.resolve():
            raise ValueError('The output run must differ from the original exploration.')
        if args.run_id == 'bic_gmm_interpretation_20260922':
            raise ValueError('The GMM interpretation run is reserved.')
        k = selected_k[args.target]
        if args.stage == 'rules_raw':   # rules in the original input features (Methods), next to the SHAP-space rules
            rules_raw(data, output, args.target, k)
            print(f'Finished {args.target} Spectral k={k} raw-feature clustering rules.', flush=True)
            print(f'Output: {output}', flush=True)
            return
        exploration, candidate, labels = check_source(data, source, args.target, k)
        prepare_output(output, exploration, candidate, labels, args.target, k)
        selection_note = (
            f'The user selected the saved 844-feature Spectral k={k} candidate after reviewing the UMAP projection. '
            'The Spectral model and all metrics were computed in the original 844 signed SHAP dimensions, '
            'not on the two-dimensional UMAP coordinates. The projection is a visualization, not independent '
            'evidence for biological subtypes. This is an exploratory alternative to the original two-cluster '
            'selection and the BIC-minimizing diagonal-GMM interpretation; those runs remain unchanged. '
            'Use the exact saved candidate labels, without refitting clustering or SHAP-IQ.'
        )
        final_args = SimpleNamespace(algorithm='spectral', n_clusters=k, target=args.target,
                                     show=False, selection_note=selection_note)
        if args.stage in ['all', 'finalize']:
            if (output / 'finalize').exists():
                raise FileExistsError('Finalization already exists for this run.')
            cluster.finalize(data, output, final_args)
            print(f'Finished {args.target} Spectral k={k} subgroup summaries.', flush=True)
        if args.stage in ['all', 'rules']:
            if (output / 'rules').exists():
                raise FileExistsError('Rule output already exists for this run.')
            cluster.rules(data, output, args.target, False)
            print(f'Finished {args.target} Spectral k={k} clustering rules.', flush=True)
        if args.stage in ['all', 'summarize']:
            summarize_selection(data, output, args.target, k)
        print(f'Output: {output}', flush=True)


if __name__ == '__main__':
    main()
