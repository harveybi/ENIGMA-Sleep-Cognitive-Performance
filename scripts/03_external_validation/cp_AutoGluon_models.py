from enigma_sleep_cognition.paths import PROJECT_ROOT
import os

# %%
results_path = PROJECT_ROOT + '/Results/AutoGluon/'
model_save_path = PROJECT_ROOT + '/Code/Out-of-sample_validation/models/'

# %%
target_list = ['Memory', 'Stroop']
# (folder of the training results, folder of the copied models, feature sets)
copies = [
    ('SHIP_Trend', 'AutoGluon',
     ['Sleep', 'Cov', 'Sleep_Cov', 'Sleep_Shuffle_Cov',
      'Sleep_APOE', 'Sleep_APOE_Shuffle', 'Sleep_Cov_APOE', 'Sleep_Cov_APOE_Shuffle']),
    ('SHIP_Trend_no_DK', 'AutoGluon_no_DK',
     ['Brain', 'Sleep_Cov_Brain', 'Sleep_Cov_Brain_Shuffle',
      'Sleep_Cov_Brain_APOE', 'Sleep_Cov_Brain_APOE_Shuffle']),
]

# %%
for trend_folder, model_folder, feature_list in copies:
    for feature in feature_list:
        for target in target_list:

            original_model_folder = results_path + target + '/' + trend_folder + '/' + feature + '/autogluon/'
            save_model_folder = model_save_path + model_folder + '/' + target + '/' + feature + '/'

            # Check if the original_model_folder exists, if not, report and skip this iteration
            if not os.path.exists(original_model_folder):
                print('The original_model_folder does not exist: ', original_model_folder)
                continue

            # Check if the save_model_folder exists, if not, create it
            if not os.path.exists(save_model_folder):
                os.makedirs(save_model_folder)

            # copy the original_model_folder to save_model_folder
            os.system('cp -r ' + original_model_folder + ' ' + save_model_folder)

            print(f'The model of {target}_{feature} has been saved to: ', save_model_folder)
