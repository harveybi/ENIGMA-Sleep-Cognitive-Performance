# Workspace layout

The scripts read the data from, and write every output to, one workspace folder. Its location
is given by the environment variable `ENIGMA_SLEEP_ROOT`. The repository itself is never
written to.

The folder names below are the ones the scripts use. They reflect how the study was run:
outputs of the later stages were written next to the analysis code of that stage, in a
folder called `Code/`.

```text
$ENIGMA_SLEEP_ROOT/
├── Data/                                   prepared cohort tables (one CSV per cohort)
│   └── raw_datasets/                       site-specific source files
├── Results/                                outputs of training in the Greifswald cohort
│   ├── AutoGluon/<target>/SHIP_Trend/              models without brain morphometry
│   ├── AutoGluon/<target>/SHIP_Trend_no_DK/        models with brain morphometry
│   ├── XGBoost/, Ridge/, Linear/, SVM-linear/, SVM-rbf/, rf/, Dummy/
│   └── ...                                 cross-validation scores, fitted models, SHAP values
└── Code/
    ├── AutoGluon/, XGBoost/, ...           job logs and scratch files of the training stage
    ├── Out-of-sample_validation/
    │   ├── feature_lists.pkl               feature names, written by make_feature_lists.py
    │   ├── models/AutoGluon/               final models without brain morphometry
    │   ├── models/AutoGluon_no_DK/         final models with brain morphometry, SHAP outputs,
    │   │                                   subgroup analyses and publication figures
    │   ├── models/XGBoost/                 final XGBoost models
    │   ├── preprocessors_XGBoost_AutoGluon/  fitted z-score transformers for XGBoost
    │   └── Results/                        validation metrics and predictions per cohort
    └── Results_making/                     collected scores, statistics tables and figures
```

`scripts/03_external_validation/cp_AutoGluon_models.py` and `cp_XGBoost_models.py` copy the
final models from `Results/` to `Code/Out-of-sample_validation/models/`.

To locate the exact folder a script uses, search it for `PROJECT_ROOT`.
