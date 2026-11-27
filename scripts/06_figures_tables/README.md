# 06 Figures and tables

[`docs/figure_map.md`](../../docs/figure_map.md) lists the script behind every figure and
table. The scripts have no command-line arguments; settings are constants at the top.

| Script | Purpose |
|---|---|
| `cp_Results2Results_making.py` | Collect the cross-validation scores into `Code/Results_making/model_results/` |
| `single_model_results_stats.py`, `cross_model_results_stats.py`, `all_model_feature_stats.py` | Corrected resampled t-tests and performance tables for the Greifswald cohort |
| `OOCV_model_feature_stats.py` | Performance tables for the external cohorts |
| `new_plot_single_model_results_no_DK.py`, `..._APOE.py` | AutoGluon performance by feature set |
| `new_plot_cross_model_results_no_DK.py` | Performance by model and feature set |
| `plot_validation_cross_sites_no_DK_short_title.py`, `..._long_title.py` | Observed against predicted scores in the external cohorts |
| `new_plot_SHAP_bar_beeswarm.py`, `plot_SHAP_AutoGluon_SHIP_final.py`, `plot_SHAP_AutoGluon_KI.py`, `plot_SHAP_AutoGluon_Liege.py` | SHAP summary and dependence plots |
| `new_plot_SHAP_grouped_Sleep_Cov_Brain.py` | SHAP values summed into 41 feature groups |
| `new_plot_SHAP_grouped_brain_Sleep_Cov_Brain.py`, `new_plot_SHAP_brain_no_DK.py` | Brain maps (environment `brain_visual`) |
| `plot_SHAP-IQ_surrogate_networks_publication*_Sleep_Cov_Brain*.py` | Interaction networks of the subgroups, all-feature models |
| `plot_SHAP-IQ_networks_*_Sleep_Cov.py`, `plot_SHAP_cluster_UMAP_Sleep_Cov.py` | Interaction networks and UMAP of the subgroups, models with demographics and sleep |
| `new_table_cluster_rules_Sleep_Cov_Brain.py` | Subgroup-rule tables |
| `demographic_vis.py`, `feature_distribution.py` | Descriptive plots of the cohorts |
| `earth_map_making2.py` | Map of the sites (needs cartopy) |
