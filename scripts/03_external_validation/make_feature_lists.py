"""Write the feature names of the feature domains to feature_lists.pkl.

The validation, SHAP and figure scripts read the lists from this file, so that the external
cohorts use the same feature names in the same order as the models trained in the Greifswald
cohort. The lists are defined as in scripts/02_model_training/: sleep and demographic features
by name, brain features by their position in the Greifswald table.
"""
from enigma_sleep_cognition.paths import PROJECT_ROOT
import pickle

import pandas as pd

columns = pd.read_csv(PROJECT_ROOT + '/Data/SHIP_Trend_dataset_renamed.csv', nrows=0).columns.tolist()

Sleep = ['PSG_Sleep_Dur', 'PSG_Sleep_Eff', 'Self_Sleep_Dur', 'Self_Sleep_Eff']
Cov = ['Depression_score', 'Age_at_Scan', 'SEX', 'BMI']
APOE4 = ['APOE4']
TIV = 'EstimatedTotalIntraCranialVol'
Thickness_DK = columns[columns.index('lh_bankssts_thickness'):columns.index('rh_insula_thickness') + 1]
Thickness_Schaefer = columns[columns.index('LH_Vis_1_thickness'):columns.index('RH_Default_pCunPCC_9_thickness') + 1]
Area_DK = columns[columns.index('lh_bankssts_area'):columns.index('rh_insula_area') + 1]
Area_Schaefer = columns[columns.index('LH_Vis_1_area'):columns.index('RH_Default_pCunPCC_9_area') + 1]
Subcortical = columns[columns.index('Left-Lateral-Ventricle'):columns.index('CC_Anterior') + 1]
targets = ['Stroop_Test', 'Memory_Test']

# the reading scripts take the lists by position, in this order
feature_lists = [Sleep, Cov, APOE4, TIV, Thickness_DK, Thickness_Schaefer, Area_DK, Area_Schaefer, Subcortical, targets]

with open(PROJECT_ROOT + '/Code/Out-of-sample_validation/feature_lists.pkl', 'wb') as f:
    pickle.dump(feature_lists, f)
print([len(x) if isinstance(x, list) else x for x in feature_lists])
