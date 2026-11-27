# 03 External validation

The final models from stage 02 are applied to each external cohort without retraining.
Run the three preparation scripts once, then the cohort scripts.

| Script | Purpose | Environment |
|---|---|---|
| `cp_AutoGluon_models.py`, `cp_XGBoost_models.py` | Copy the final models into `Code/Out-of-sample_validation/models/` | any |
| `preprocessor_make_save.py` | Fit and save the z-score transformers of the full Greifswald data for XGBoost | `XGBoost` |
| `<cohort>/AutoGluon_<cohort>_validate.py` | AutoGluon models without brain morphometry | `new_autogluon` |
| `<cohort>/AutoGluon_<cohort>_validate_no_DK.py` | AutoGluon models with brain morphometry | `gpu_autogluon` |
| `<cohort>/XGBoost_<cohort>_validate.py` | XGBoost models | `XGBoost` |
| `<cohort>/run_*_validate*.py` | Loop over feature sets and targets | as above |

Cohort folders: `KI` (Stockholm), `Liege`, `Pitts` (Pittsburgh), `VETSA` (San Diego),
`Juelich`. The Jülich scripts take the session (`sess-1`, `sess-2`, `sess-SD`) as an extra
argument. The Rotterdam validation is in `../site_packages/EMC/validation_shap/`.

Arguments: `<feature_set> <target>`. Outputs: `Code/Out-of-sample_validation/Results/`.
Wrappers: `hpc/condor/03_external_validation/`.
