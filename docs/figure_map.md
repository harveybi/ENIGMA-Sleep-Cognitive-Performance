# Which script produces which figure and table

Figure and table numbers follow the submitted manuscript. Paths are relative to `scripts/`.
"Upstream" names the scripts whose outputs the figure script reads. Some multi-panel figures
were assembled by hand from the panels that the scripts write.

## Main figures

| Figure | Content | Figure script | Upstream |
|---|---|---|---|
| 1a | Cohorts and data types | `06_figures_tables/earth_map_making2.py` (map of the European sites); the panel was assembled by hand | – |
| 1b | Age distributions by cohort | `01_data_preparation/every_data_checking_new.py` | cohort tables from `01_data_preparation/` |
| 1c | Pipeline schematic | drawn by hand | – |
| 2 | Cross-validated prediction of Stroop and memory test scores by feature set (AutoGluon) | `06_figures_tables/new_plot_single_model_results_no_DK.py` | `02_model_training/autogluon/CV_AutoGluon_SHIP_Stroop_NAI.py`, `CV_AutoGluon_SHIP_Stroop_NAI_no_DK.py`; `06_figures_tables/cp_Results2Results_making.py` |
| 3 | Out-of-cohort validation, Stroop test score | `06_figures_tables/plot_validation_cross_sites_no_DK_short_title.py` | `03_external_validation/<cohort>/AutoGluon_<cohort>_validate*.py`; Rotterdam: `site_packages/EMC/validation_shap/` |
| 4 | Out-of-cohort validation, memory test score | `06_figures_tables/plot_validation_cross_sites_no_DK_short_title.py` | as Figure 3 |
| 5 | SHAP explanation of the all-feature models (41 feature groups, brain maps) | `06_figures_tables/new_plot_SHAP_grouped_Sleep_Cov_Brain.py`, `06_figures_tables/new_plot_SHAP_grouped_brain_Sleep_Cov_Brain.py` | `04_shap/ship/SHAP_AutoGluon_SHIP_final_no_DK.py` |
| 6, 7 | Interaction networks of the SHAP-derived subgroups, Stroop and memory | `06_figures_tables/plot_SHAP-IQ_surrogate_networks_publication_compact_Sleep_Cov_Brain.py` | `05_subgroups_interactions/sleep_cov_brain/finalize_SHAP_cluster_Sleep_Cov_Brain_spectral.py` (subgroups), `SHAP-IQ_surrogate_Sleep_Cov_Brain_SHIP_new.py` (surrogate, main effects, interactions) |

## Supplementary figures

| Figure | Content | Figure script | Upstream |
|---|---|---|---|
| S1 | Distributions of age, test scores and sleep measurements | `01_data_preparation/every_data_checking_new.py`; Rotterdam ridges: `site_packages/EMC/sleep_ridge_plots/sleep_KDE_EMC.py` | cohort tables |
| S2 | Cross-validated prediction by algorithm and feature set | `06_figures_tables/new_plot_cross_model_results_no_DK.py` | all of `02_model_training/` |
| S3 | Out-of-cohort validation, memory outcomes not shown in Figure 4 | `06_figures_tables/plot_validation_cross_sites_no_DK_long_title.py` | as Figure 3 |
| S4 | SHAP in the external cohorts, all-feature models | `06_figures_tables/new_plot_SHAP_grouped_Sleep_Cov_Brain.py`, `new_plot_SHAP_grouped_brain_Sleep_Cov_Brain.py`; Rotterdam: `site_packages/EMC/grouped_brain_figure/` | `04_shap/external/<cohort>/SHAP_AutoGluon_<cohort>_no_DK.py` |
| S5 | SHAP, models with demographics and sleep | `06_figures_tables/new_plot_SHAP_bar_beeswarm.py`; Rotterdam: `site_packages/EMC/validation_shap/SHAP_AutoGluon_EMC.py` | `04_shap/ship/SHAP_AutoGluon_SHIP_final.py`, `04_shap/external/<cohort>/SHAP_AutoGluon_<cohort>.py` |
| S6 | SHAP dependence plots, age and sleep | `06_figures_tables/plot_SHAP_AutoGluon_SHIP_final.py` | `04_shap/ship/SHAP_AutoGluon_SHIP_final.py` |
| S7 | Cluster-number metrics, all-feature models | `05_subgroups_interactions/sleep_cov_brain/plot_SHAP_cluster_SHAP-IQ_Sleep_Cov_Brain_all_features.py` | `04_shap/ship/SHAP_AutoGluon_SHIP_final_no_DK.py` |
| S8 | UMAP of the SHAP-derived subgroups, all-feature models | UMAP panel of `selected_PCA_UMAP`, written by `05_subgroups_interactions/sleep_cov_brain/plot_SHAP_cluster_SHAP-IQ_Sleep_Cov_Brain_all_features.py` | as S7 |
| S9, S10 | Subgroup interaction networks in the external cohorts, all-feature models | `06_figures_tables/plot_SHAP-IQ_surrogate_networks_publication_compact_Sleep_Cov_Brain.py` | `05_subgroups_interactions/sleep_cov_brain/new_OOCV_SHAP-cluster_rules_Sleep_Cov_Brain_no_DK.py`, `SHAP-IQ_surrogate_Sleep_Cov_Brain_OOCV_new.py`; Rotterdam: `site_packages/EMC/surrogate_shapiq/` |
| S11 | Cluster-number metrics, models with demographics and sleep | `05_subgroups_interactions/sleep_cov/plot_SHAP_cluster_SHAP-IQ_AutoGluon_SHIP.py` | `04_shap/ship/SHAP_AutoGluon_SHIP_final.py` |
| S12 | UMAP of the SHAP-derived subgroups, models with demographics and sleep | `06_figures_tables/plot_SHAP_cluster_UMAP_Sleep_Cov.py` | `06_figures_tables/plot_SHAP-IQ_networks_publication_Sleep_Cov.py` (subgroup membership) |
| S13, S14 | Subgroup SHAP-IQ networks, models with demographics and sleep | `06_figures_tables/plot_SHAP-IQ_networks_old_style_Sleep_Cov.py`; Rotterdam: `site_packages/EMC/validation_shap/SHAP_subgroup_EMC.py` | `04_shap/ship/SHAP-IQ_AutoGluon_SHIP_htcondor.py`, `04_shap/external/<cohort>/SHAP-IQ_AutoGluon_<cohort>.py`, `05_subgroups_interactions/sleep_cov/` |
| S15 | APOE-ε4 status in the prediction models | `06_figures_tables/new_plot_single_model_results_no_DK_APOE.py` | `02_model_training/autogluon/CV_AutoGluon_SHIP_Stroop_NAI*.py` with the `_APOE` feature sets |

## Supplementary tables

| Table | Content | Script |
|---|---|---|
| S1 | Demographics, depressive score, APOE-ε4 and sleep by cohort | `01_data_preparation/every_data_checking_new.py` (section "Demographic table of all sites"); Rotterdam: `site_packages/EMC/validation_shap/Demo_info_EMC.py` |
| S2 | Cohort-specific information | no code |
| S3, S4 | Cross-validated performance in Greifswald by algorithm and feature set | `06_figures_tables/all_model_feature_stats.py`, `cross_model_results_stats.py`, `single_model_results_stats.py`; AutoGluon rows of the feature sets with brain morphometry: `06_figures_tables/supp_table_rows_no_DK.py` |
| S5, S6 | Subgroup rules, all-feature models | `06_figures_tables/new_table_cluster_rules_Sleep_Cov_Brain.py`, from the `rules_raw` stage of `05_subgroups_interactions/sleep_cov_brain/finalize_SHAP_cluster_Sleep_Cov_Brain_spectral.py` |
| S7, S8 | Subgroup rules, models with demographics and sleep | `05_subgroups_interactions/sleep_cov/SHAP-cluster_rules_AutoGluon.py`, `new_OOCV_SHAP-cluster_rules_AutoGluon.py` |
| S9–S23 | Out-of-cohort validation per cohort and outcome | `03_external_validation/<cohort>/` (metrics), `06_figures_tables/OOCV_model_feature_stats.py` (tables); AutoGluon rows of the feature sets with brain morphometry: `06_figures_tables/supp_table_rows_no_DK.py`; Rotterdam (S9): `site_packages/EMC/validation_shap/` |

## Results reported in the text

| Result | Script and output |
|---|---|
| Agreement between the XGBoost surrogate and the AutoGluon model (STAR Methods) | `05_subgroups_interactions/sleep_cov_brain/SHAP-IQ_surrogate_Sleep_Cov_Brain_SHIP_new.py` writes `fidelity.json` (5-fold out-of-fold agreement in Greifswald); `SHAP-IQ_surrogate_Sleep_Cov_Brain_OOCV_new.py --stage fidelity` for the external cohorts; Rotterdam: `site_packages/EMC/surrogate_shapiq/` |
| Subgroup sizes in the external cohorts (Results, Supplementary Results) | models with demographics and sleep: `subgroup_counts.csv` from `06_figures_tables/plot_SHAP-IQ_networks_publication_Sleep_Cov.py`; all-feature models: column `n` of `network_values_nodes.csv` from `05_subgroups_interactions/sleep_cov_brain/SHAP-IQ_surrogate_Sleep_Cov_Brain_OOCV_new.py` |
| Interaction between self-reported sleep efficiency and age in the older male subgroup, tested in the external cohorts | `06_figures_tables/plot_SHAP-IQ_networks_publication_Sleep_Cov.py` writes the mean main effects (`network_values_nodes.csv`) and mean interaction values (`network_values_edges.csv`, column `signed_mean`) per cohort and subgroup; Rotterdam: `site_packages/EMC/validation_shap/SHAP_subgroup_EMC.py` |
