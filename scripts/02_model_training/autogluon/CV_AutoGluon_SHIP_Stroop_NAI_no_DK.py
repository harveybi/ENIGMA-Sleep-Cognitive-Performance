from enigma_sleep_cognition.paths import PROJECT_ROOT, TRAINING_LIB
import os
import sys

sys.path.append(TRAINING_LIB)
import utils
import AutoGluon_pipeline_GPU
from AutoGluon_pipeline_GPU import AdMLPipeline

import argparse
import pandas as pd
import numpy as np
import shap
import pickle
import joblib
from datetime import datetime
from autogluon.tabular import TabularPredictor

import warnings

# Ignore FutureWarning in the whole script
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings('ignore', category=pd.errors.SettingWithCopyWarning)

# %%
# Argument parsing
parser = argparse.ArgumentParser(description='AutoGluon, SHIP_Trend dataset.')
parser.add_argument('feature_comb', type=str, help='''Name of the feature combination to be used.
    Available combinations are:
    - Brain: Uses brain imaging data only.
    - Sleep_Cov_Brain: Uses sleep features, covariates, and brain imaging data.
    - Sleep_Cov_Brain_APOE: Sleep + Cov + Brain + APOE
    - Sleep_Cov_Brain_APOE_Shuffle: Sleep + Cov + Brain + APOE (Shuffled)
    - Sleep_Cov_Brain_Shuffle: Uses sleep features, covariates, and brain imaging data (shuffled).
''')

parser.add_argument('target', type=str, help='''Name of the target to be predicted.
    Available targets are:
    - Stroop: Stroop_Test
    - Memory: NAI_Wordlist_Test
''')

# Add num_cores as an optional argument with a default value
parser.add_argument('num_cores', type=int, default=1,
                    help='Number of cores to be used for parallel processing. Default is 1.')


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


# Add htcondorcluster as an optional argument with a default value
parser.add_argument('htcondorcluster', type=str2bool, default=False,
                    help='''Whether to use HTCondorCluster for parallel processing. Default is False.''')

args = parser.parse_args()
feature_comb = args.feature_comb
target = args.target
num_cores = args.num_cores
htcondor_cluster = args.htcondorcluster

print(f"\nStarting AutoGluon pipeline for {target} prediction with feature combination {feature_comb}.\n")

# %%
data_save_path = PROJECT_ROOT + '/Data/'
model_save_path = PROJECT_ROOT + f'/Results/AutoGluon/{target}/SHIP_Trend_no_DK/'

# %%
df_SHIP = pd.read_csv(data_save_path + 'SHIP_Trend_dataset_renamed.csv')

# %%
# remove subjects with missing values in 'Stroop_Test' and 'Memory_Test'
df_SHIP = df_SHIP.dropna(subset=['Stroop_Test', 'Memory_Test'])

# %%
"""
Define feature lists
"""
Sleep = ['PSG_Sleep_Dur', 'PSG_Sleep_Eff', 'Self_Sleep_Dur', 'Self_Sleep_Eff']
Cov = ['Depression_score', 'Age_at_Scan', 'SEX', 'BMI']
APOE4 = ['APOE4']
TIV = 'EstimatedTotalIntraCranialVol'

columns = df_SHIP.columns.tolist()
Thickness_Schaefer = columns[columns.index('LH_Vis_1_thickness'):columns.index('RH_Default_pCunPCC_9_thickness') + 1]
Area_Schaefer = columns[columns.index('LH_Vis_1_area'):columns.index('RH_Default_pCunPCC_9_area') + 1]
Subcortical = columns[columns.index('Left-Lateral-Ventricle'):columns.index('CC_Anterior') + 1]

targets = ['Stroop_Test', 'Memory_Test']

# %%
"""
Data preprocessing for SHIP_Trend dataset
1. Convert sleep measurements units
2. Add group based on age and sex
3. Brain correction by brain size using internal data normalisation
4. NAI_Wordlist_Test transfer to accuracy
5. Shuffle the features of the negative-control feature sets
"""
# convert sleep measurements units
sleep_dur_cols = ['PSG_Sleep_Dur', 'Self_Sleep_Dur']
sleep_eff_cols = ['PSG_Sleep_Eff', 'Self_Sleep_Eff']
df_SHIP_ml = utils.convert_units(df_SHIP, sleep_dur_cols, sleep_eff_cols)

# add a column of 'Age_Group' after 'Age_at_Scan'.
df_SHIP_ml = utils.add_age_groups(df_SHIP_ml)
# add a column of Group which represents the group of age groups and SEX groups
df_SHIP_ml = utils.add_groups_age_sex(df_SHIP_ml)

# Brain correction by brain size using internal data normalisation
df_SHIP_ml[Thickness_Schaefer] = df_SHIP_ml[Thickness_Schaefer].div(df_SHIP_ml[Thickness_Schaefer].sum(axis=1), axis=0)
df_SHIP_ml[Area_Schaefer] = df_SHIP_ml[Area_Schaefer].div(df_SHIP_ml[Area_Schaefer].sum(axis=1), axis=0)
df_SHIP_ml[Subcortical] = df_SHIP_ml[Subcortical].div(df_SHIP_ml['EstimatedTotalIntraCranialVol'], axis=0)

# NAI_Wordlist_Test transfer to accuracy
df_SHIP_ml['Memory_Test'] = df_SHIP_ml['Memory_Test'].apply(lambda x: x / 16) * 100

# Shuffle the features of the negative-control feature sets
if 'APOE_Shuffle' in feature_comb:
    df_SHIP_ml[APOE4] = df_SHIP_ml[APOE4].sample(frac=1, random_state=33).reset_index(drop=True)
if feature_comb == 'Sleep_Cov_Brain_Shuffle':
    df_SHIP_ml[Thickness_Schaefer] = df_SHIP_ml[Thickness_Schaefer].sample(frac=1, random_state=33).reset_index(drop=True)
    df_SHIP_ml[Area_Schaefer] = df_SHIP_ml[Area_Schaefer].sample(frac=1, random_state=33).reset_index(drop=True)
    df_SHIP_ml[Subcortical] = df_SHIP_ml[Subcortical].sample(frac=1, random_state=33).reset_index(drop=True)

# %%
# convert data types of columns. 'SEX' and 'APOE4' convert to object. Sleep, 'Depression_score', 'Age_at_Scan', 'BMI', TIV and all imaging data to float64
columns_to_object = ['SEX', 'APOE4']
df_SHIP_ml[columns_to_object] = df_SHIP_ml[columns_to_object].astype('category')

# Convert specified columns to 'float64' data type
columns_to_float = Sleep + ['Depression_score', 'Age_at_Scan', 'BMI', TIV] + Thickness_Schaefer + Area_Schaefer + Subcortical + targets
df_SHIP_ml[columns_to_float] = df_SHIP_ml[columns_to_float].astype('float64')

# %%
"""
Define X and y
"""
X_dict = {
    'Brain': Thickness_Schaefer + Area_Schaefer + Subcortical,
    'Sleep_Cov_Brain': Sleep + Cov + Thickness_Schaefer + Area_Schaefer + Subcortical,
    'Sleep_Cov_Brain_APOE': Sleep + Cov + Thickness_Schaefer + Area_Schaefer + Subcortical + APOE4,
    'Sleep_Cov_Brain_APOE_Shuffle': Sleep + Cov + Thickness_Schaefer + Area_Schaefer + Subcortical + APOE4,
    'Sleep_Cov_Brain_Shuffle': Sleep + Cov + Thickness_Schaefer + Area_Schaefer + Subcortical
}

y_dict = {
    'Stroop': 'Stroop_Test',
    'Memory': 'Memory_Test',
}

# %%
case_results_path = model_save_path + f"{feature_comb}/"
if not os.path.exists(case_results_path):
    os.makedirs(case_results_path)
predictor_save_path = model_save_path + f"{feature_comb}/" + 'autogluon/'

X = X_dict[feature_comb]
y = y_dict[target]
df_train = df_SHIP_ml

# %%
# (self, X, y, df_train=None, num_cores=None, save_path=None, model=None)
ml_pipe_instance = AdMLPipeline(X, y, df_train, num_cores=num_cores, save_path=case_results_path)

print(f"\nStart CV resulting")
scores = ml_pipe_instance.run_autogluon_cross_val_iteration(stratified_label='Group_Age_SEX', htcondorcluster=htcondor_cluster)

# save scores
scores.to_csv(case_results_path + 'scores.csv', index=False)

print(f"\nCV resulting finished")


# %%
# load results csv
results = pd.read_csv(case_results_path + 'results.csv', index_col=0)

results['Average CV Test MAE'] = -scores['test_neg_mean_absolute_error'].mean()
results['Average CV Test RMSE'] = -scores['test_neg_root_mean_squared_error'].mean()
results['Average CV Test R2'] = scores['test_r2'].mean()
results['Average CV Test Pearson r'] = scores['test_r_corr'].mean()
results['Average CV Test Spearman r'] = scores['test_spearmanr'].mean()

# # after 'Average CV Test MAE' column, add 'OOF MAE'
# loc_mae = results.columns.get_loc('Average CV Test MAE')
# results.insert(loc_mae + 1, 'OOF MAE', mae_oof)
# # after 'Average CV Test RMSE' column, add 'OOF RMSE'
# loc_rmse = results.columns.get_loc('Average CV Test RMSE')
# results.insert(loc_rmse + 1, 'OOF RMSE', np.sqrt(mse_oof))
# # after 'Average CV Test R2' column, add 'OOF R2'
# loc_r2 = results.columns.get_loc('Average CV Test R2')
# results.insert(loc_r2 + 1, 'OOF R2', r2_oof)
# # after 'Average CV Test Pearson r' column, add 'OOF Pearson r'
# loc_r_corr = results.columns.get_loc('Average CV Test Pearson r')
# results.insert(loc_r_corr + 1, 'OOF Pearson r', r_corr_oof)
# # after 'Average CV Test Spearman r' column, add 'OOF Spearman r'
# loc_r_spearman = results.columns.get_loc('Average CV Test Spearman r')
# results.insert(loc_r_spearman + 1, 'OOF Spearman r', r_spearman_oof)

# save results
results.to_csv(case_results_path + 'cv_results.csv')

# %%
print(f"\nDone! AutoGluon pipeline for {target} prediction by {feature_comb} completed successfully.")

# print Date and Time
print("Current date and time: ", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
