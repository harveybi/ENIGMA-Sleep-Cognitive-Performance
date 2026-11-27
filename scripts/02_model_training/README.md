# 02 Model training (Greifswald cohort)

All scripts take `<feature_set> <target> [<n_cores>]` and write to
`$ENIGMA_SLEEP_ROOT/Results/<model>/<target>/`.

| Script | Purpose | Environment |
|---|---|---|
| `autogluon/CV_AutoGluon_SHIP_Stroop_NAI.py` | Nested cross-validation (5 folds, 10 repeats), feature sets without brain morphometry | `gpu_autogluon` |
| `autogluon/CV_AutoGluon_SHIP_Stroop_NAI_no_DK.py` | Nested cross-validation, feature sets with brain morphometry | `gpu_autogluon` |
| `autogluon/AutoGluon_SHIP_Stroop_NAI.py` | Final models on the full cohort, without brain morphometry | `new_autogluon` |
| `autogluon/AutoGluon_SHIP_Stroop_NAI_no_DK.py` | Final models on the full cohort, with brain morphometry | `gpu_autogluon` |
| `autogluon/AutoGluon_SHIP_Stroop_log_no_DK.py` | Final model with a log-transformed Stroop target; used by the San Diego validation scripts | `gpu_autogluon` |
| `xgboost/XGBoost_SHIP_htcondor.py` | XGBoost with Optuna tuning, nested cross-validation and final fit | `XGBoost` |
| `xgboost/XGBoost_SHIP_Stroop_NAI.py` | Earlier XGBoost training script | `new_autogluon` |
| `xgboost/CV_XGBoost_SHIP_APOE_Stroop_NAI.py` | XGBoost cross-validation for the APOE feature sets | `new_autogluon` |
| `baselines/<model>/<model>_SHIP_Stroop_NAI.py` | Dummy, linear, ridge, SVM (linear, rbf) and random forest regressors (julearn) | `julearn` |
| `baselines/rf/htcondor_rf_SHIP_Stroop_NAI.py` | Random forest with the grid search distributed over HTCondor | `julearn` |

Wrappers and submit-file generators: `hpc/condor/02_model_training/`.
