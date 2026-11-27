"""Format the AutoGluon results of the feature sets with brain morphometry for the supplementary tables.

Reads the score files written by the cross-validation script in the Greifswald cohort
(CV_AutoGluon_SHIP_Stroop_NAI_no_DK.py) and the metric files written by the validation
scripts of the external cohorts (AutoGluon_<cohort>_validate_no_DK.py), and writes

    no_DK_AutoGluon_brain_blocks_for_Supp_Tables_3-4.csv    mean (SD) over the 50 outer test folds
    no_DK_AutoGluon_brain_rows_for_Supp_Tables_10-23.csv    one row per cohort, outcome and feature set

The Rotterdam rows (Supplementary Table 9) are produced at the site, see
scripts/site_packages/EMC/validation_shap/.
"""
from enigma_sleep_cognition.paths import PROJECT_ROOT
import argparse

import pandas as pd

results_path = PROJECT_ROOT + '/Code/Out-of-sample_validation/Results/AutoGluon_no_DK'

parser = argparse.ArgumentParser(description='Rows of the supplementary tables for the AutoGluon models with brain morphometry.')
parser.add_argument('--out-dir', default=results_path, help='Folder for the two csv files.')
args = parser.parse_args()
out_dir = args.out_dir.rstrip('/') + '/'


def stars(p):
    return '' if pd.isna(p) else '****' if p <= 1e-4 else '***' if p <= 1e-3 else '**' if p <= 1e-2 else '*' if p <= 5e-2 else ''


def get(path):
    d = pd.read_csv(path).iloc[0]
    v = lambda inc, exc=None: [x for k, x in d.items() if inc in k and (exc is None or exc not in k)][0]
    return dict(mae=v('MAE'), rmse=v('RMSE'), r2=v(' R2'), r=v('Pearson r', 'p-value'), rp=v('Pearson r p-value'),
                rho=v('Spearman r', 'p-value'), rhop=v('Spearman r p-value'))


# %%
# Supplementary Tables 10-23: external cohorts
feats = [('Brain', 'Brain'),
         ('Sleep_Cov_Brain', 'Sleep, Demo, Brain'),
         ('Sleep_Cov_Brain_Shuffle', 'Sleep, Demo, Brain (Shuffled)'),
         ('Sleep_Cov_Brain_APOE', 'Sleep, Demo, Brain, APOE'),
         ('Sleep_Cov_Brain_APOE_Shuffle', 'Sleep, Demo, Brain, APOE (Shuffled)')]
tabs = [(10, 'VETSA', 'Stroop', 'San Diego, Stroop'),
        (11, 'VETSA', 'Memory_Digit', 'San Diego, digit-based memory'),
        (12, 'VETSA', 'Memory_Letter', 'San Diego, letter-based memory'),
        (13, 'Liege', 'Stroop', 'Liège, Stroop'),
        (14, 'Liege', 'Memory', 'Liège, memory'),
        (15, 'KI', 'Memory', 'Stockholm, memory'),
        (16, 'Pitts', 'Memory_Spatial', 'Pittsburgh, spatial memory'),
        (17, 'Pitts', 'Memory_Letter', 'Pittsburgh, letter-based memory'),
        (18, 'Juelich/sess-1', 'Memory_Spatial', 'Jülich session 1, spatial'),
        (19, 'Juelich/sess-1', 'Memory_Letter', 'Jülich session 1, letter'),
        (20, 'Juelich/sess-2', 'Memory_Spatial', 'Jülich session 2, spatial'),
        (21, 'Juelich/sess-2', 'Memory_Letter', 'Jülich session 2, letter'),
        (22, 'Juelich/sess-SD', 'Memory_Spatial', 'Jülich session SD, spatial'),
        (23, 'Juelich/sess-SD', 'Memory_Letter', 'Jülich session SD, letter')]

rows = []
for no, c, t, lab in tabs:
    for f, fl in feats:
        n = get(f'{results_path}/{c}/{t}/{f}/results_metrics.csv')
        rows.append({'Supplementary Table': no, 'Cohort and outcome': lab, 'Model': 'AutoGluon', 'Feature Combination': fl,
                     'Performance Test Set MAE': f"{n['mae']:.2f}",
                     'Performance Test Set RMSE': f"{n['rmse']:.2f}",
                     'Performance Test Set R2': f"{n['r2']:.2f}",
                     'Performance Test Set Pearson r': f"{n['r']:.2f}{stars(n['rp'])}",
                     'Performance Test Set Spearman r': f"{n['rho']:.2f}{stars(n['rhop'])}"})
d = pd.DataFrame(rows)
d.to_csv(out_dir + 'no_DK_AutoGluon_brain_rows_for_Supp_Tables_10-23.csv', index=False)
print(d.shape)

# %%
# Supplementary Tables 3-4: nested cross-validation in the Greifswald cohort
blocks = [('Brain', 'Brain'),
          ('Sleep_Cov_Brain', 'Demo + Sleep + Brain'),
          ('Sleep_Cov_Brain_Shuffle', 'Demo + Sleep + Brain (shuffle)'),
          ('Sleep_Cov_Brain_APOE', 'Demo + Sleep + Brain + APOE'),
          ('Sleep_Cov_Brain_APOE_Shuffle', 'Demo + Sleep + Brain + APOE (shuffle)')]
cols = [('test_neg_mean_absolute_error', 'Test MAE', -1),
        ('test_neg_root_mean_squared_error', 'Test RMSE', -1),
        ('test_r2', 'Test R2', 1),
        ('test_r_corr', 'Test Pearson r', 1),
        ('test_spearmanr', 'Test Spearman r', 1)]

r2 = []
for T, tab in [('Stroop', 3), ('Memory', 4)]:
    for f, bl in blocks:
        n = pd.read_csv(PROJECT_ROOT + f'/Results/AutoGluon/{T}/SHIP_Trend_no_DK/{f}/scores.csv')
        for c, name, s in cols:
            r2.append({'Supplementary Table': tab, 'Block': bl, 'Metric': name,
                       'AutoGluon no_DK': f"{s * n[c].mean():.2f} ({n[c].std():.2f})"})
d2 = pd.DataFrame(r2)
d2.to_csv(out_dir + 'no_DK_AutoGluon_brain_blocks_for_Supp_Tables_3-4.csv', index=False)
print(d2.shape)
