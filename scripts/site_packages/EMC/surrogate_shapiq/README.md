# Instructions for running the Sleep_Cov_Brain SHAP-IQ (surrogate) and subgroup validation at EMC

## Update (November 2026): new subgroup rules, please run once more

The three SHIP subgroup rules are now defined on the original input features (age and brain measures), as described
in our Methods, instead of on SHAP values. Only `ship_files/Stroop/ship_subgroup_rules.json` and the subgroup step of
`SHAP-IQ_surrogate_Sleep_Cov_Brain_EMC.py` changed. Please replace both files, keep everything else (including your
`results/SHAP-IQ_surrogate_EMC/Stroop/local_only/` folder) and submit the same `.sge` job again.

The script reuses the interaction values of your earlier run (`local_only/grouped_values_EMC.npz`), so it finishes in a
few minutes and prints `Reusing the interaction values of the earlier complete run`. Then upload the new `share_back/`
folder as before; it replaces the earlier one.

This package replaces the earlier `SHAP-IQ_AutoGluon_EMC_no_DK.py`. That script needed the SHIP training data
(`SHIP_Trend_dataset_renamed.csv`), which cannot be shared. With 844 features it was also too slow and too imprecise.

The new script uses a surrogate of our SHIP-trained AutoGluon model: an XGBoost model that we trained to reproduce the
AutoGluon predictions. It is included in this package. For a tree model the interaction values can be computed exactly
and quickly, so **no SHIP data is needed**. The script uses only the EMC files you already have.

In one run it does the same analyses as for the other validation cohorts:

1. Checks that the surrogate loads correctly and that the EMC input is identical to the input of your Sleep_Cov_Brain SHAP run.
2. Fidelity: compares the surrogate with the AutoGluon model on EMC.
3. Subgroup validation: applies the three SHIP subgroup rules to the EMC input features, then summarises the SHAP values of each subgroup.
4. Computes the interaction values for every EMC participant.
5. Draws the interaction network figures (all participants and each subgroup) and writes aggregate tables.

## What you need

These are all files from your earlier runs. The paths below are the defaults the script expects.

```
/home/hnguyen/ENIGMA-Sleep/
├── lib/                                   (utils.py, as for the SHAP scripts)
├── feature_lists.pkl
├── EMC_dataset_renamed_2910.csv
└── models/AutoGluon/Stroop/Sleep_Cov_Brain/
    ├── autogluon/                         (the Sleep_Cov_Brain model we sent you)
    └── SHAP/explanation_train_set_test_EMC.pkl   (result of your Sleep_Cov_Brain SHAP run)
```

Environment: `cpu_autogluon_Sleep_Cov_Brain`, the one you used for the Sleep_Cov_Brain SHAP run. It needs:
- autogluon 1.4.0;
- xgboost ≥ 2.0. It is already installed, because the AutoGluon ensemble contains XGBoost models;
- shap, scipy, scikit-learn and matplotlib, already installed for the SHAP run;
- seaborn. If it is missing, run `pip install seaborn`.

## Step 1: Copy the package

Copy the whole folder `EMC_SHAP-IQ_surrogate_package` to `/home/hnguyen/ENIGMA-Sleep/`. Keep the subfolder
`ship_files/Stroop/` next to the script:

```
/home/hnguyen/ENIGMA-Sleep/EMC_SHAP-IQ_surrogate_package/
├── SHAP-IQ_surrogate_Sleep_Cov_Brain_EMC.py
├── submit_SHAP-IQ_surrogate_Sleep_Cov_Brain_EMC.sge
├── README.md
└── ship_files/Stroop/
    ├── surrogate_xgb.json                 (the surrogate model)
    ├── surrogate_info.json                (surrogate settings and a self-check)
    ├── ship_subgroup_rules.json           (the three SHIP subgroup rules, on the original input features)
    └── Sleep_Cov_Brain_no_DK_feature_list.csv
```

If any of your paths differ, edit them in the `.sge` file; you do not need to edit the `.py` file. The paths are
`PROJECT_ROOT`, `--data_file`, `--model_dir` and `--output_dir`. If your SHAP file has a different name, add
`--shap_file <path>`.

## Step 2: Submit the job

```
cd /home/hnguyen/ENIGMA-Sleep/EMC_SHAP-IQ_surrogate_package
qsub submit_SHAP-IQ_surrogate_Sleep_Cov_Brain_EMC.sge
```

The job uses 8 slots, which are passed to XGBoost automatically. The slowest step is the interaction values. In our
tests they took 70–140 CPU-seconds per participant, so with 8 slots expect roughly 10–20 seconds per participant
(about 3–5 hours for 1,000 participants). The time limit in the `.sge` file is 48 hours. The script saves a checkpoint
every 50 participants. If the job is stopped, submit it again and it continues from the last checkpoint.

## Step 3: Check the log

The log is in `logs/sge/shapiq_surrogate_EMC.<job id>.out`. A successful run prints, in this order:

```
Surrogate check passed: 3000 trees, xgboost ..., 8 threads.
EMC input checked against the SHAP explanation: <N> participants, 844 features, ...
Fidelity on EMC: R² = ..., r = ..., SHAP ρ = ...
Subgroups: cluster_01 n=..., cluster_02 n=..., cluster_03 n=..., unassigned n=..., ambiguous n=...
  interactions 50/<N> participants (...)
  ...
Done! Please send back the folder .../share_back (figures and aggregate tables only).
```

## Step 4: Upload the results

Upload these to the Google Drive:

1. The whole folder `results/SHAP-IQ_surrogate_EMC/Stroop/share_back/`. It contains only aggregate results:
   - `fidelity_EMC.csv`: how well the surrogate matches the AutoGluon model on EMC;
   - `subgroup_counts_EMC.csv`: number of EMC participants assigned to each SHIP subgroup;
   - `subgroup_shap/<subgroup>/`: SHAP summaries of each subgroup (`grouped_shap_importance.csv`,
     `ordinary_shap_top20.csv/.png/.svg`);
   - `network_values_nodes.csv`, `network_values_edges.csv`: mean interaction values of all participants and of
     each subgroup;
   - `network_all_subjects.png/.svg`, `cluster_networks/cluster_<k>_network.png/.svg`: the interaction network figures;
   - `run_report_EMC.json`: run summary (checks, versions, run time).
2. The log files `logs/sge/shapiq_surrogate_EMC.<job id>.out` and `.err`.

**Please do not upload** `results/SHAP-IQ_surrogate_EMC/Stroop/local_only/`. It contains participant-level values
(subgroup membership per row and interaction values per participant) and should stay at EMC.

## If something goes wrong

| Message | Meaning / what to do |
|---|---|
| `The surrogate does not reproduce the reference values` | The surrogate file is damaged or your xgboost version behaves differently. Please send us the log, which shows the xgboost version. |
| `feature_lists.pkl does not give the 844 Sleep_Cov_Brain features` or `The AutoGluon model does not use the 844 Sleep_Cov_Brain (no_DK) features` | `--project_root` or `--model_dir` points to a different feature list or model. Use the Sleep_Cov_Brain model that the SHAP run used. |
| `The preprocessed EMC input differs from the data stored in the SHAP explanation` | `--data_file` is not the csv that was used for the Sleep_Cov_Brain SHAP run. Point it to the same file. |
| `SHAP explanation (...) does not match the EMC input` | Same as above, or `--shap_file` points to another SHAP file (for example Sleep_Cov instead of Sleep_Cov_Brain). |
| Job killed for memory | 32 GB is more than enough. You can also lower `--batch_size` to 20. |

For any other error, please send us the `.out` and `.err` logs.
