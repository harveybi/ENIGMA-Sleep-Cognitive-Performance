from enigma_sleep_cognition.paths import PROJECT_ROOT, VALIDATION_LIB
import os
import sys

sys.path.append(VALIDATION_LIB)
import utils
import AutoGluon_pipeline
from AutoGluon_pipeline import AdMLPipeline

import argparse
import pandas as pd
import shap
import pickle
from autogluon.tabular import TabularPredictor
from datetime import datetime

import warnings
# Ignore FutureWarning in the whole script
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings('ignore', category=pd.errors.SettingWithCopyWarning)

# %%
# reload AutoGluon_pipeline
import importlib
importlib.reload(AutoGluon_pipeline)
from AutoGluon_pipeline import AdMLPipeline

# %%
# Argument parsing
parser = argparse.ArgumentParser(description='AutoGluon, out-of-sample validation')
parser.add_argument('feature_comb', type=str, help='''Name of the feature combination to be used.
    Available combinations are:
    - Sleep: Uses sleep features only.
    - Cov: Uses covariates only.
    - Sleep_Cov: Uses sleep features combined with covariates.
    - Sleep_Shuffle_Cov: Uses sleep features (shuffled) and covariates.
    - Sleep_APOE: Uses sleep features and APOE4.
    - Sleep_APOE_Shuffle: Uses sleep features (shuffled) and APOE4.
    - Sleep_Cov_APOE: Uses sleep features, covariates, and APOE4.
    - Sleep_Cov_APOE_Shuffle: Uses sleep features, covariates (shuffled), and APOE4.
''')

parser.add_argument('target', type=str, help='''Name of the target to be predicted.
    Available targets are:
    - Executive: Executive_Functioning_Test
    - Memory_Letter: Memory_Letter_Test
    - Memory_Spatial: Memory_Spatial_Test
''')

args = parser.parse_args()
feature_comb = args.feature_comb
target = args.target

print(f"\nStarting AutoGluon out-of-sample validation pipeline for {target} prediction with feature combination {feature_comb}.\n")

# %%
data_save_path = PROJECT_ROOT + '/Data/'  # where the data is saved
results_path = PROJECT_ROOT + f'/Code/Out-of-sample_validation/Results/AutoGluon/Pitts/{target}/{feature_comb}/'  # where the results will be saved

if target == 'Memory_Letter' or target == 'Memory_Spatial':
    trained_models_path = PROJECT_ROOT + f'/Code/Out-of-sample_validation/models/AutoGluon/Memory/{feature_comb}/'  # where the trained models

df_Pitts = pd.read_csv(data_save_path + 'Pitts_dataset_renamed_target_cleaned.csv')
df_Pitts = df_Pitts.dropna(subset=['Executive_Functioning_Test', 'Memory_Letter_Test', 'Memory_Spatial_Test'])

# print range of Stroop
print(f"Range of Executive_Functioning_Test: {df_Pitts['Executive_Functioning_Test'].min()} - {df_Pitts['Executive_Functioning_Test'].max()}")
print(f"Range of Memory_Letter_Test: {df_Pitts['Memory_Letter_Test'].min()} - {df_Pitts['Memory_Letter_Test'].max()}")
print(f"Range of Memory_Spatial_Test: {df_Pitts['Memory_Spatial_Test'].min()} - {df_Pitts['Memory_Spatial_Test'].max()}")

df_Pitts['APOE4'] = None

# %%
"""
Define feature lists
"""
# load the feature lists from feature_lists.pkl
feature_lists_path = PROJECT_ROOT + '/Code/Out-of-sample_validation/feature_lists.pkl'  # where the feature lists are saved
with open(feature_lists_path, 'rb') as f:
    feature_lists = pickle.load(f)

Sleep = feature_lists[0]
Cov = feature_lists[1]
APOE4 = feature_lists[2]
targets = feature_lists[7]

sleep_dur_cols = ['PSG_Sleep_Dur', 'Self_Sleep_Dur']
sleep_eff_cols = ['PSG_Sleep_Eff', 'Self_Sleep_Eff']

"""
Data preprocessing for Pitts dataset
1. Convert sleep measurements units
2. Shuffle the features of the negative-control feature sets
"""
# convert sleep measurements units
df_Pitts_ml = utils.convert_units(df_Pitts, sleep_dur_cols, sleep_eff_cols)

# Shuffle the features of the negative-control feature sets
if feature_comb == 'Sleep_Shuffle_Cov':
    df_Pitts_ml[Sleep] = df_Pitts_ml[Sleep].sample(frac=1, random_state=33).reset_index(drop=True)
if 'APOE_Shuffle' in feature_comb:
    df_Pitts_ml[APOE4] = df_Pitts_ml[APOE4].sample(frac=1, random_state=33).reset_index(drop=True)


# convert data types of columns. 'SEX' and 'APOE4' convert to object. Sleep, 'Depression_score', 'Age_at_Scan' and 'BMI' to float64
columns_to_object = ['SEX', 'APOE4']
df_Pitts_ml[columns_to_object] = df_Pitts_ml[columns_to_object].astype('category')

# Convert specified columns to 'float64' data type
columns_to_float = Sleep + ['Depression_score', 'Age_at_Scan', 'BMI']
df_Pitts_ml[columns_to_float] = df_Pitts_ml[columns_to_float].astype('float64')

# %%
"""
Define X and y
"""
X_dict = {
        'Sleep': Sleep,
        'Cov': Cov,
        'Sleep_Cov': Sleep + Cov,
        'Sleep_Shuffle_Cov': Sleep + Cov,
        'Sleep_APOE': Sleep + APOE4,
        'Sleep_APOE_Shuffle': Sleep + APOE4,
        'Sleep_Cov_APOE': Sleep + Cov + APOE4,
        'Sleep_Cov_APOE_Shuffle': Sleep + Cov + APOE4,
    }

y_dict = {
    'Memory_Letter': 'Memory_Letter_Test',
    'Memory_Spatial': 'Memory_Spatial_Test',
}

print(f"\nLoad model")
model = TabularPredictor.load(trained_models_path + 'autogluon')
X = X_dict[feature_comb]
y = y_dict[target]

# %%
df_test_Pitts = df_Pitts_ml
numeric_features = [feature for feature in X if df_test_Pitts[feature].dtype.name in ['int64', 'float64']]


if not os.path.exists(results_path):
    os.makedirs(results_path)

ml_pipe_instance = AdMLPipeline(X, y, save_path=results_path, model=model)

# %%
test_mae_Pitts, test_rmse_Pitts, test_r2_Pitts, test_corr_Pitts, test_corr_p_Pitts, test_corr_spearman_Pitts, test_corr_spearman_p_Pitts, Pitts_pred, Pitts_true = ml_pipe_instance.test_perform_plot(df_test_Pitts, fig_title=f'Pittsburgh', scatter_color='#96D3A1')

results_metrics_df = pd.DataFrame({
    'Model': ['AutoGluon'],
    'Feature Combination': [feature_comb],
    'Target': [target],
    'Performance Test Set MAE Pitts': [test_mae_Pitts],
    'Performance Test Set RMSE Pitts': [test_rmse_Pitts],
    'Performance Test Set R2 Pitts': [test_r2_Pitts],
    'Performance Test Set Pearson r Pitts': [test_corr_Pitts],
    'Performance Test Set Pearson r p-value Pitts': [test_corr_p_Pitts],
    'Performance Test Set Spearman r Pitts': [test_corr_spearman_Pitts],
    'Performance Test Set Spearman r p-value Pitts': [test_corr_spearman_p_Pitts]
})

# Fix the creation of results_values_df to avoid SettingWithCopyError
results_values_df = df_test_Pitts[['Age_at_Scan']].copy()  # Explicitly create a new DataFrame
results_values_df['Pitts_pred'] = Pitts_pred  # Add predictions
results_values_df['Pitts_true'] = Pitts_true  # Add true values

# Save model metrics and performance
results_metrics_df.to_csv(results_path + 'results_metrics.csv', index=False)

# Save age, true values, and predicted values
results_values_df.to_csv(results_path + 'results_values.csv', index=False)

# print metrix dataframe
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)  # Adjust the width to prevent truncation
pd.set_option('display.colheader_justify', 'left')  # Optional: Align columns for better readability
print(f"\n{results_metrics_df}\n")

print(f"\nDone! AutoGluon pipeline for {target} prediction by {feature_comb} in Pitts completed successfully.")

# print Date and Time
print("Current date and time: ", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
