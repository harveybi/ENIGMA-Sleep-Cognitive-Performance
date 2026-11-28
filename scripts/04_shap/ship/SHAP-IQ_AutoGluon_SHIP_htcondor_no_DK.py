from enigma_sleep_cognition.paths import PROJECT_ROOT, TRAINING_LIB, HTCONDOR_POOL
import os
import sys

sys.path.append(TRAINING_LIB)
import utils
import AutoGluon_pipeline
from AutoGluon_pipeline import AdMLPipeline
from autogluon.tabular import TabularPredictor

import argparse
import pandas as pd
import shapiq
import pickle
from joblib import dump, Parallel, delayed, parallel_config
from joblib_htcondor import register_htcondor
from datetime import datetime

import matplotlib.pyplot as plt

import warnings
# Ignore FutureWarning in the whole script
warnings.filterwarnings("ignore", category=FutureWarning)

# %%
# Argument parsing
parser = argparse.ArgumentParser(description='SHAP-IQ for AutoGluon, SHIP_Trend dataset.')
parser.add_argument('feature_comb', type=str, help='''Name of the feature combination to be used.
    Available combinations are:
    - Brain: Uses brain features only.
    - Sleep_Cov_Brain: Uses sleep features, covariates, and brain features.
    - Sleep_Cov_Brain_Shuffle: Uses sleep features, covariates, and brain features (shuffled).
    - Sleep_Cov_Brain_APOE: Uses sleep features, covariates, brain features, and APOE4.
    - Sleep_Cov_Brain_APOE_Shuffle: Uses sleep features, covariates, brain features (shuffled), and APOE4.
''')

parser.add_argument('target', type=str, help='''Name of the target to be predicted.
    Available targets are:
    - Stroop: Stroop_Test
    - Memory: Memory_Test
''')

args = parser.parse_args()
feature_comb = args.feature_comb
target = args.target

print(f"\nStarting SHAP-IQ for AutoGluon pipeline for {target} prediction with feature combination {feature_comb}.\n")

# %%
data_save_path = PROJECT_ROOT + '/Data/'
results_path = PROJECT_ROOT + f'/Code/Out-of-sample_validation/models/AutoGluon_no_DK/{target}/'

# %%
df_SHIP = pd.read_csv(data_save_path + 'SHIP_Trend_dataset_renamed.csv')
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
2. Brain correction by brain size using internal data normalisation
3. NAI_Wordlist_Test transfer to accuracy
4. Shuffle the features of the negative-control feature sets
"""
# convert sleep measurements units
sleep_dur_cols = ['PSG_Sleep_Dur', 'Self_Sleep_Dur']
sleep_eff_cols = ['PSG_Sleep_Eff', 'Self_Sleep_Eff']
df_SHIP_ml = utils.convert_units(df_SHIP, sleep_dur_cols, sleep_eff_cols)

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

columns_to_object = ['SEX', 'APOE4']
df_SHIP_ml[columns_to_object] = df_SHIP_ml[columns_to_object].astype('category')

columns_to_float = Sleep + ['Depression_score', 'Age_at_Scan', 'BMI', TIV] + Thickness_Schaefer + Area_Schaefer + Subcortical + targets
df_SHIP_ml[columns_to_float] = df_SHIP_ml[columns_to_float].astype('float64')

# %%
"""
Define X and y
"""
X_dict = {
    'Brain': Thickness_Schaefer + Area_Schaefer + Subcortical,
    'Sleep_Cov_Brain': Sleep + Cov + Thickness_Schaefer + Area_Schaefer + Subcortical,
    'Sleep_Cov_Brain_Shuffle': Sleep + Cov + Thickness_Schaefer + Area_Schaefer + Subcortical,
    'Sleep_Cov_Brain_APOE': Sleep + Cov + Thickness_Schaefer + Area_Schaefer + Subcortical + APOE4,
    'Sleep_Cov_Brain_APOE_Shuffle': Sleep + Cov + Thickness_Schaefer + Area_Schaefer + Subcortical + APOE4
}

y_dict = {
    'Stroop': 'Stroop_Test',
    'Memory': 'Memory_Test',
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


# %%
shapiq_path = case_results_path + 'shapiq/'
if not os.path.exists(shapiq_path):
    os.makedirs(shapiq_path)

ag_wrapper = AutogluonWrapper(model, X)

# get sample size from the training data
sample_size = df_train.shape[0]
imputer = shapiq.MarginalImputer(
    model=ag_wrapper.predict, data=df_train[X].values, sample_size=sample_size, random_state=33
)

approx = "svarm"

print(f"\nStart of explainer\n")
explainer_train_set = shapiq.TabularExplainer(
    model=ag_wrapper.predict,
    data=df_train[X].values,
    imputer=imputer,
    approximator=approx,
    random_state=33
)
print(f"\nExplainer created\n")
# explainer_train_set = shapiq.TabularExplainer(ag_wrapper.predict, data=df_train[X].values, random_state=33)

# %%
print(f"\nStart of explanation\n")
register_htcondor("INFO")

def explain_instance(x):
    # This function calls the explainer's explain method on a single instance.
    return explainer_train_set.explain(x, budget=1024)

# if 'Brain' in feature_comb, request 2GB disk
memory_request = "4GB"

with parallel_config(
        backend="htcondor",
        pool=HTCONDOR_POOL,
        n_jobs=-1,
        request_cpus=1,
        request_disk="1GB",
        request_memory=memory_request,
        shared_data_dir=PROJECT_ROOT + "/Code/AutoGluon/joblib_htcondor/SHAP-IQ",
        log_dir_prefix=PROJECT_ROOT + "/Code/AutoGluon/logs/SHAP-IQ",
        throttle=[100],
        export_metadata=True
):
    # ivs = explainer_train_set.explain_X(df_train[X].values, budget=1024, n_jobs=-1)
    # ivs = explainer_train_set.explain_X(df_train[X].values[:10, :], budget=1024)
    ivs = Parallel()(
        delayed(explain_instance)(df_train[X].values[i, :]) for i in range(sample_size)
    )
print(f"\nExplanation completed\n")

# save ivs by pickle
with open(shapiq_path + 'ivs_SHIP_SHIP.pkl', 'wb') as f:
    pickle.dump(ivs, f)

# %%
# load ivs by pickle
# with open(shapiq_path + 'ivs.pkl', 'rb') as f:
#     ivs = pickle.load(f)

# %%
# shapiq.plot.bar_plot(ivs, feature_names=X)
# plt.show()

# %%
# # first subject
# interaction_values = ivs[2]


# %%
# save the explainer
# with open(shapiq_path + 'explainer_train_set.pkl', 'wb') as f:
#     pickle.dump(explainer_train_set, f)
#
# print("shapiq explainer saved.\n")
#
# # %%
# print("\nStart shapiq explanation")
# # explanation for the training set
# explanation_train_set_train = explainer_train_set(df_train[X], max_evals=2000)
# with open(shapiq_path + 'explanation_train_set_train.pkl', 'wb') as f:
#     pickle.dump(explanation_train_set_train, f)
#
# print("shapiq explanation completed.\n")

# %%
# ml_pipe_instance = AdMLPipeline(X, y)
#
# ml_pipe_instance.shapiq_explain(explanation_train_set_train, shapiq_path, 'train_set_train')

print("\nNote, the SHAP-IQ value based on SHIP-Trend is saved, but no plots were generated.\n")

# %%
print(f"\nDone! SHAP-IQ AutoGluon pipeline for {target} prediction by {feature_comb} completed successfully.")

# print Date and Time
print("Current date and time: ", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
