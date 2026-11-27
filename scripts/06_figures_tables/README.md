# 06 Figures and tables

[`docs/figure_map.md`](../../docs/figure_map.md) lists the script behind every figure and
table. Most scripts have no command-line arguments; settings are constants at the top.

| Script | Purpose |
|---|---|
| `cp_Results2Results_making.py` | Collect the cross-validation scores into `Code/Results_making/model_results/` |
| `single_model_results_stats.py`, `cross_model_results_stats.py`, `all_model_feature_stats.py` | Corrected resampled t-tests and performance tables for the Greifswald cohort |
| `OOCV_model_feature_stats.py` | Performance tables for the external cohorts |
| `supp_table_rows_no_DK.py` | Rows of Supplementary Tables 3–4 and 10–23 for the AutoGluon models with brain morphometry |
| `new_plot_single_model_results_no_DK.py`, `..._APOE.py` | AutoGluon performance by feature set |
| `new_plot_cross_model_results_no_DK.py` | Performance by model and feature set |
| `plot_validation_cross_sites_no_DK_short_title.py`, `..._long_title.py` | Observed against predicted scores in the external cohorts |
| `new_plot_SHAP_bar_beeswarm.py` | SHAP beeswarm and bar plots, models with demographics and sleep |
| `plot_SHAP_AutoGluon_SHIP_final.py` | SHAP dependence plots in Greifswald |
| `new_plot_SHAP_grouped_Sleep_Cov_Brain.py` | SHAP values summed into 41 feature groups |
| `new_plot_SHAP_grouped_brain_Sleep_Cov_Brain.py` | Brain maps of the feature groups (environment `brain_visual`) |
| `plot_SHAP-IQ_surrogate_networks_publication_compact_Sleep_Cov_Brain.py` | Interaction networks of the subgroups, all-feature models (Figures 6 and 7, Supplementary Figures 9 and 10) |
| `plot_SHAP-IQ_networks_publication_Sleep_Cov.py` | Subgroup membership, subgroup sizes and mean main effects and interactions per cohort and subgroup, models with demographics and sleep |
| `plot_SHAP-IQ_networks_old_style_Sleep_Cov.py` | SHAP-IQ networks of the subgroups (Supplementary Figures 13 and 14) |
| `plot_SHAP_cluster_UMAP_Sleep_Cov.py` | UMAP of the subgroups (Supplementary Figure 12) |
| `new_table_cluster_rules_Sleep_Cov_Brain.py` | Subgroup-rule tables |
| `earth_map_making2.py` | Map of the European sites for Figure 1a (needs cartopy) |
