# Code run at the Rotterdam site

Individual-level data of the Rotterdam cohort could not leave the site. These scripts were
sent to the site together with the trained models, run there by the local analyst, and only
aggregate outputs were returned.

| Folder | Content |
|---|---|
| `validation_shap/` | Cohort table, application of the AutoGluon and XGBoost models, SHAP, SHAP-IQ and subgroup analysis; `run_*.py` are the drivers |
| `surrogate_shapiq/` | Surrogate interaction analysis for the subgroups of the all-feature model |
| `sleep_ridge_plots/` | Distributions of the sleep measurements (Supplementary Figure 1) |
| `grouped_brain_figure/` | Grouped SHAP figure with brain maps |

The three package folders keep the README that was sent with them. They refer to a
`ship_files/` folder with model files and subgroup rules derived from the Greifswald cohort;
that folder is not part of this repository. Scripts that take `--project_root` expect the
pipeline modules of `src/enigma_sleep_cognition/` in `<project_root>/lib`.
