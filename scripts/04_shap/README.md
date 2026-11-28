# 04 SHAP and SHAP-IQ

| Script | Purpose | Environment |
|---|---|---|
| `ship/SHAP_AutoGluon_SHIP_final.py` | SHAP values in Greifswald, models without brain morphometry | `new_autogluon` |
| `ship/SHAP_AutoGluon_SHIP_final_no_DK.py` | SHAP values in Greifswald, models with brain morphometry | `gpu_autogluon` |
| `ship/SHAP-IQ_AutoGluon_SHIP_htcondor.py` | Pairwise interaction values (SHAP-IQ), models without brain morphometry | `new_autogluon` |
| `ship/SHAP-IQ_AutoGluon_SHIP_htcondor_no_DK.py` | SHAP-IQ, models with brain morphometry | `gpu_autogluon` |
| `external/<cohort>/SHAP_AutoGluon_<cohort>.py`, `..._no_DK.py` | SHAP values in each external cohort | `new_autogluon`, `gpu_autogluon` |
| `external/<cohort>/SHAP-IQ_AutoGluon_<cohort>.py`, `..._htcondor_no_DK.py` | SHAP-IQ in each external cohort | `new_autogluon`, `gpu_autogluon` |
| `external/rename_shap_explanation_shap-iq_ivs.py` | Rename saved SHAP and SHAP-IQ files to the common naming | any |

For Rotterdam, `external/EMC/` holds the SHAP-IQ script of the models with demographics and
sleep. Arguments: `<feature_set> <target>`. The SHAP-IQ scripts distribute the computation over
HTCondor with `joblib-htcondor`. Wrappers and generators: `hpc/condor/04_shap/`.
