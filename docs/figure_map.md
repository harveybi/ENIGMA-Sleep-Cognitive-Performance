# Which script produces which figure and table

Paths are relative to `scripts/`. "Upstream" names the scripts whose outputs the figure
script reads. Rows marked *to confirm* were assigned from the scripts' output folders and
have not yet been confirmed by the authors against the submitted figures.

## Main figures

| Figure | Content | Figure script | Upstream |
|---|---|---|---|
| 1a | Cohorts and data types | `06_figures_tables/earth_map_making2.py` (site map; *to confirm*) | – |
| 1b | Age distributions by cohort | `01_data_preparation/every_data_checking_new.py` | cohort tables from `01_data_preparation/` |
| 1c | Pipeline schematic | drawn by hand | – |
| 2 | Cross-validated prediction of Stroop and memory scores by feature set (AutoGluon) | `06_figures_tables/new_plot_single_model_results_no_DK.py` | `02_model_training/autogluon/CV_AutoGluon_SHIP_Stroop_NAI.py`, `CV_AutoGluon_SHIP_Stroop_NAI_no_DK.py`; `06_figures_tables/cp_Results2Results_making.py` |
| 3 | Out-of-cohort validation, Stroop | `06_figures_tables/plot_validation_cross_sites_no_DK_short_title.py` | `03_external_validation/<cohort>/AutoGluon_<cohort>_validate*.py`; Rotterdam: `site_packages/EMC/validation_shap/` |
| 4 | Out-of-cohort validation, memory | `06_figures_tables/plot_validation_cross_sites_no_DK_short_title.py` | as Figure 3 |
| 5 | SHAP explanation of the all-feature models (41 feature groups, brain maps) | `06_figures_tables/new_plot_SHAP_grouped_Sleep_Cov_Brain.py`, `06_figures_tables/new_plot_SHAP_grouped_brain_Sleep_Cov_Brain.py` | `04_shap/ship/SHAP_AutoGluon_SHIP_final_no_DK.py` |
| 6, 7 | Subgroups and feature-interaction networks, Stroop and memory | `06_figures_tables/plot_SHAP-IQ_surrogate_networks_publication_compact_Sleep_Cov_Brain.py` (compact layout) or `plot_SHAP-IQ_surrogate_networks_publication_Sleep_Cov_Brain_SHIP_new.py` (earlier layout); *to confirm which* | `05_subgroups_interactions/sleep_cov_brain/` |

## Supplementary figures

| Figure | Content | Figure script | Upstream |
|---|---|---|---|
| S1 | Distributions of age, test scores and sleep measurements | `01_data_preparation/every_data_checking_new.py`; Rotterdam: `site_packages/EMC/sleep_ridge_plots/sleep_KDE_EMC.py` | cohort tables |
| S2 | Cross-validated prediction by model and feature set | `06_figures_tables/new_plot_cross_model_results_no_DK.py` | all of `02_model_training/` |
| S3 | Out-of-cohort validation, remaining memory outcomes | `06_figures_tables/plot_validation_cross_sites_no_DK_long_title.py` | as Figure 3 |
| S4 | SHAP in the external cohorts, all-feature models | `06_figures_tables/new_plot_SHAP_grouped_Sleep_Cov_Brain.py`, `new_plot_SHAP_grouped_brain_Sleep_Cov_Brain.py`, `new_plot_SHAP_brain_no_DK.py`; Rotterdam: `site_packages/EMC/grouped_brain_figure/` (*to confirm*) | `04_shap/external/<cohort>/SHAP_AutoGluon_<cohort>_no_DK.py` |
| S5 | SHAP, models with demographics and sleep | `06_figures_tables/new_plot_SHAP_bar_beeswarm.py`, `plot_SHAP_AutoGluon_KI.py`, `plot_SHAP_AutoGluon_Liege.py` (*to confirm*) | `04_shap/ship/SHAP_AutoGluon_SHIP_final.py`, `04_shap/external/<cohort>/SHAP_AutoGluon_<cohort>.py` |
| S6 | SHAP dependence plots, age and sleep | `06_figures_tables/plot_SHAP_AutoGluon_SHIP_final.py` | `04_shap/ship/SHAP_AutoGluon_SHIP_final.py` |
| S7 | Cluster-number metrics, all-feature models | `05_subgroups_interactions/sleep_cov_brain/plot_SHAP_cluster_SHAP-IQ_Sleep_Cov_Brain_all_features.py` (*to confirm*) | `04_shap/ship/SHAP_AutoGluon_SHIP_final_no_DK.py` |
| S8 | SHAP-based clustering in Greifswald, all-feature models | `05_subgroups_interactions/sleep_cov_brain/finalize_SHAP_cluster_Sleep_Cov_Brain_spectral.py` (*to confirm*) | as S7 |
| S9, S10 | Subgroup interaction networks in the external cohorts | `06_figures_tables/plot_SHAP-IQ_surrogate_networks_publication_compact_Sleep_Cov_Brain.py` | `05_subgroups_interactions/sleep_cov_brain/new_OOCV_SHAP-cluster_rules_Sleep_Cov_Brain_no_DK.py`, `SHAP-IQ_surrogate_Sleep_Cov_Brain_OOCV_new.py`; Rotterdam: `site_packages/EMC/surrogate_shapiq/` |
| S11 | Cluster-number metrics, models with demographics and sleep | `05_subgroups_interactions/sleep_cov/plot_SHAP_cluster_SHAP-IQ_AutoGluon_SHIP.py` (*to confirm*) | `04_shap/ship/SHAP_AutoGluon_SHIP_final.py` |
| S12 | SHAP-based clustering in Greifswald, demographics and sleep | `06_figures_tables/plot_SHAP_cluster_UMAP_Sleep_Cov.py` | `05_subgroups_interactions/sleep_cov/SHAP-cluster_rules_AutoGluon.py` |
| S13, S14 | Subgroups and SHAP-IQ networks, demographics and sleep | `06_figures_tables/plot_SHAP-IQ_networks_publication_Sleep_Cov.py` or `plot_SHAP-IQ_networks_old_style_Sleep_Cov.py`; *to confirm which* | `04_shap/ship/SHAP-IQ_AutoGluon_SHIP_htcondor.py`, `05_subgroups_interactions/sleep_cov/` |
| S15 | APOE-ε4 status in the prediction models | `06_figures_tables/new_plot_single_model_results_no_DK_APOE.py` | `02_model_training/autogluon/CV_AutoGluon_SHIP_Stroop_NAI*.py` with the `_APOE` feature sets |

## Supplementary tables

| Table | Content | Script |
|---|---|---|
| S1 | Demographics, depressive score, APOE-ε4 and sleep by cohort | `01_data_preparation/every_data_checking_new.py`, `06_figures_tables/demographic_vis.py`, `06_figures_tables/feature_distribution.py`; Rotterdam: `site_packages/EMC/validation_shap/Demo_info_EMC.py` (*to confirm*) |
| S2 | Cohort-specific information | no code |
| S3, S4 | Cross-validated performance in Greifswald by model and feature set | `06_figures_tables/all_model_feature_stats.py`, `cross_model_results_stats.py`, `single_model_results_stats.py` |
| S5, S6 | Subgroup rules, all-feature models | `06_figures_tables/new_table_cluster_rules_Sleep_Cov_Brain.py`, from the `rules_raw` stage of `05_subgroups_interactions/sleep_cov_brain/finalize_SHAP_cluster_Sleep_Cov_Brain_spectral.py` |
| S7, S8 | Subgroup rules, models with demographics and sleep | `05_subgroups_interactions/sleep_cov/SHAP-cluster_rules_AutoGluon.py` |
| S9–S23 | Out-of-cohort validation per cohort and outcome | `03_external_validation/<cohort>/` (metrics), `06_figures_tables/OOCV_model_feature_stats.py` (tables); Rotterdam: `site_packages/EMC/validation_shap/` |

The rows of Supplementary Tables 3–4 and 10–23 for the models with brain morphometry were
assembled from the per-cohort metric files; the script for that assembly step is not yet in
the repository.
