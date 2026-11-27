# Instructions for the grouped SHAP figure with brain maps (EMC, Stroop)

For the paper we summarise the SHAP values of the Sleep_Cov_Brain model in 41 feature groups: the 4 sleep features,
age, sex, BMI and the depressive score, the 7 Yeo networks for cortical thickness and for surface area, and 19
subcortical (ASEG) groups. Each cohort gets one figure:

- top: beeswarm and importance bars of the 19 groups that are not on a brain map (sleep, demographics and depression,
  and the 11 subcortical groups that are not part of the ENIGMA subcortex mesh);
- bottom: the cortical thickness and surface area networks on the cortex, and 8 subcortical structures on the ENIGMA
  subcortex mesh. Colours show each group's share (%) of the total mean |grouped SHAP|.

This package makes the Rotterdam figure from your Sleep_Cov_Brain SHAP result. The script uses the same Python packages
as `plot_SHAP_brain_no_DK.py`, which you ran before, and takes about a minute.

## What you need

These are files from your earlier runs. The paths below are the ones used in the command in Step 2.

```
/home/hnguyen/ENIGMA-Sleep/
└── models/AutoGluon/Stroop/Sleep_Cov_Brain/
    └── SHAP/explanation_train_set_test_EMC.pkl   (result of your Sleep_Cov_Brain SHAP run)
```

Environment: the one you used for `plot_SHAP_brain_no_DK.py`. It already has shap, matplotlib, seaborn, surfplot,
brainspace, neuromaps, nilearn, enigmatoolbox and pyvirtualdisplay. The fsLR surfaces and the Schaefer atlas were
downloaded during that run and are reused.

## Step 1: Copy the package

Copy the whole folder `EMC_SHAP_grouped_brain_package` to `/home/hnguyen/ENIGMA-Sleep/`. Keep the subfolder
`ship_files/` next to the script:

```
/home/hnguyen/ENIGMA-Sleep/EMC_SHAP_grouped_brain_package/
├── new_plot_SHAP_grouped_brain_Sleep_Cov_Brain.py
├── README.md
└── ship_files/
    └── feature_group_mapping.csv          (which of the 844 features belongs to which of the 41 groups)
```

You do not need to edit the `.py` file; all paths are given in the command below.

## Step 2: Run the script

Activate the environment that you used for `plot_SHAP_brain_no_DK.py`, then run the script in the same way, for example:

```
cd /home/hnguyen/ENIGMA-Sleep
python EMC_SHAP_grouped_brain_package/new_plot_SHAP_grouped_brain_Sleep_Cov_Brain.py Stroop \
    --site EMC \
    --shap_file models/AutoGluon/Stroop/Sleep_Cov_Brain/SHAP/explanation_train_set_test_EMC.pkl \
    --mapping_file EMC_SHAP_grouped_brain_package/ship_files/feature_group_mapping.csv \
    --output_dir results/SHAP_grouped_brain_EMC/Stroop
```

A successful run prints:

```
[cm-range] EMC: brain colour range = (0, ...) % of total
[ok] saved cortical surface (surfplot fsLR) -> .../surfaces/AutoGluon_no_DK_Stroop_EMC_CT_networks.png
[ok] saved cortical surface (surfplot fsLR) -> .../surfaces/AutoGluon_no_DK_Stroop_EMC_SA_networks.png
[ok] saved subcortical surface -> .../surfaces/AutoGluon_no_DK_Stroop_EMC_Subcortex_mesh.png
[ok] .../AutoGluon_no_DK_Stroop_Sleep_Cov_Brain_SHAP_grouped_EMC.png
[ok] .../AutoGluon_no_DK_Stroop_Sleep_Cov_Brain_SHAP_grouped_EMC.csv
```

An `XIO: fatal IO error` line at the very end comes from closing the virtual display and can be ignored.

Please have a quick look at the figure: the title should be "Rotterdam – Stroop (Sleep, Cov, Brain; 41 groups)", the top
part should have 19 rows, and the brain maps should be coloured in purple.

## Step 3: Upload the results

Upload the whole folder `results/SHAP_grouped_brain_EMC/Stroop/` to the Google Drive. It contains:

- `AutoGluon_no_DK_Stroop_Sleep_Cov_Brain_SHAP_grouped_EMC.png/.svg`: the figure;
- `AutoGluon_no_DK_Stroop_Sleep_Cov_Brain_SHAP_grouped_EMC.csv`: mean |grouped SHAP| and % of total of the 41 groups
  (we use it for the cross-cohort heatmap);
- `AutoGluon_no_DK_Stroop_Sleep_Cov_Brain_SHAP_grouped_EMC_brain_values.csv`: the values shown on the brain maps;
- `surfaces/`: the three brain renderings used in the figure.

## If something goes wrong

| Message | Meaning / what to do |
|---|---|
| `SHAP feature names/order differ from the 844-feature group mapping` | `--shap_file` points to another SHAP file (for example Sleep_Cov instead of Sleep_Cov_Brain). Use the explanation of the Sleep_Cov_Brain SHAP run. |
| `ModuleNotFoundError: No module named ...` | The environment is not the one used for `plot_SHAP_brain_no_DK.py`. Activate that environment and run again. |
| An error about the display or Xvfb | Run the script where you ran `plot_SHAP_brain_no_DK.py` (same machine and the same way of starting it). |

For any other error, please send us the full output of the run.
