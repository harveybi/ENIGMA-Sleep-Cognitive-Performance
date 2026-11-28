# 05 Subgroups and interactions

Participants of the Greifswald cohort are clustered on their SHAP values; rules that describe
each subgroup are learned on the original features with Skope-Rules and applied to the
external cohorts; interactions are summarised per subgroup.

## `sleep_cov/`: models with demographics and sleep

| Script | Purpose |
|---|---|
| `SHAP-cluster_rules_AutoGluon.py` | Clustering, cluster validity metrics, UMAP, subgroup rules |
| `plot_SHAP_cluster_SHAP-IQ_AutoGluon_SHIP.py` | Cluster-number metrics for k-means, Gaussian mixture and spectral clustering (Supplementary Figure 11); subgroup-level SHAP-IQ summaries |
| `new_OOCV_SHAP-cluster_rules_AutoGluon.py` | Apply the subgroup rules to the external cohorts |
| `SHAP_subgroup_EMC.py`, `run_SHAP_subgroup_EMC.py` | Rotterdam: apply the subgroup rules, SHAP and SHAP-IQ summaries per subgroup |

## `sleep_cov_brain/`: models with demographics, sleep and brain morphometry

| Script | Purpose |
|---|---|
| `plot_SHAP_cluster_SHAP-IQ_Sleep_Cov_Brain.py` | Clustering on SHAP values summed into 41 feature groups |
| `plot_SHAP_cluster_SHAP-IQ_Sleep_Cov_Brain_all_features.py` | Clustering on the SHAP values of all 844 features; cluster-number metrics and UMAP (Supplementary Figures 7 and 8) |
| `finalize_SHAP_cluster_Sleep_Cov_Brain_spectral.py` | Final spectral clustering and subgroup rules (`--stage rules_raw`: rules on the original features) |
| `SHAP-IQ_surrogate_Sleep_Cov_Brain_SHIP_new.py` | XGBoost surrogate of the AutoGluon model and its agreement with the AutoGluon model; TreeSHAP main effects and pairwise interactions per subgroup |
| `new_OOCV_SHAP-cluster_rules_Sleep_Cov_Brain_no_DK.py` | Apply the subgroup rules to the external cohorts |
| `SHAP-IQ_surrogate_Sleep_Cov_Brain_OOCV_new.py` | Surrogate interactions in the external cohorts |
| `SHAP-IQ_surrogate_Sleep_Cov_Brain_EMC.py` | Rotterdam: subgroup assignment and surrogate interactions; takes the surrogate model and the subgroup rules of the Greifswald cohort from the folder given by `--package_dir` |

Environment: `cluster_rules` for clustering and rules, `gpu_autogluon` for the surrogate
scripts.
