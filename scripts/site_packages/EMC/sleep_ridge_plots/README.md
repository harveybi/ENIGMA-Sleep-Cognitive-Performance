# Instructions for making the sleep ridge plots with the EMC data

For the paper we show the distributions of the four sleep features of every cohort as ridge plots (one ridge per
cohort): PSG sleep duration, self-reported sleep duration, PSG sleep efficiency and self-reported sleep efficiency.
The EMC (Rotterdam) ridges are still missing.

This package makes the complete ridge plots at EMC, so **no participant-level data needs to leave EMC**. The script
estimates the density curve (KDE) of each EMC sleep feature on a fixed grid, with the same settings that we use for the
other cohorts, and draws them together with the density curves of the other cohorts, which are included in the
package (density curves only, no participant data). Only the figures, the EMC curves and a summary table are sent
back. The run takes about a minute.

The script:

1. Checks that the KDE on your system gives the same values as ours (a reference check included in the package).
2. Loads the EMC data with the same filtering and unit conversion as the EMC validation: participants with a Stroop
   score; sleep duration in hours, sleep efficiency in %.
3. Computes the density curve of each sleep feature, and a summary table (n, mean, SD, quartiles).
4. Draws a check figure of the four EMC curves.
5. Draws the four complete ridge plots (all cohorts, Rotterdam included).

## What you need

These are all files from your earlier runs. The paths below are the defaults the script expects.

```
/home/hnguyen/ENIGMA-Sleep/
├── lib/                                   (utils.py, as for the SHAP scripts)
└── EMC_dataset_renamed_2910.csv           (the EMC data file of the SHAP runs)
```

Environment: `cpu_autogluon_Sleep_Cov_Brain`, the one you used for the Sleep_Cov_Brain SHAP run. pandas and matplotlib
are already installed. Please install the packages for the ridge plots once (on a node with internet access):

```
conda activate cpu_autogluon_Sleep_Cov_Brain
pip install statsmodels ridgeplot==0.5.0 kaleido
python -c "import kaleido; kaleido.get_chrome_sync()"
```

The last line downloads the Chrome browser that kaleido uses to save the figures as svg/png. If this does not work on
your system, the script still saves the ridge plots as html files, and we can convert them.

## Step 1: Copy the package

Copy the whole folder `EMC_sleep_ridge_plot_package` to `/home/hnguyen/ENIGMA-Sleep/`. Keep the subfolder
`ship_files/` next to the script:

```
/home/hnguyen/ENIGMA-Sleep/EMC_sleep_ridge_plot_package/
├── sleep_KDE_EMC.py
├── submit_sleep_KDE_EMC.sge
├── README.md
└── ship_files/
    ├── kde_settings.json                  (KDE grid and bandwidth, site order and colors, and the reference check)
    └── sleep_KDE_other_sites.csv          (density curves of the other cohorts)
```

If any of your paths differ, edit them in the `.sge` file; you do not need to edit the `.py` file. The paths are
`PROJECT_ROOT`, `--data_file` and `--output_dir`.

## Step 2: Submit the job

```
cd /home/hnguyen/ENIGMA-Sleep/EMC_sleep_ridge_plot_package
qsub submit_sleep_KDE_EMC.sge
```

The job needs one slot and little memory. You can also run the script directly in the environment:

```
conda activate cpu_autogluon_Sleep_Cov_Brain
python /home/hnguyen/ENIGMA-Sleep/EMC_sleep_ridge_plot_package/sleep_KDE_EMC.py --project_root /home/hnguyen/ENIGMA-Sleep
```

## Step 3: Check the log

The log is in `logs/sge/sleep_KDE_EMC.<job id>.out`. A successful run prints, in this order:

```
KDE check passed: statsmodels ..., max difference ...
PSG_Sleep_Dur converted to hours          (or "already in hours"; the same for the other three features)
...
EMC participants with a Stroop score: <N>.
  PSG_Sleep_Dur  : n=..., mean=... h, SD=..., outside the grid: ...
  Self_Sleep_Dur : n=..., mean=... h, SD=..., outside the grid: ...
  PSG_Sleep_Eff  : n=..., mean=... %, SD=..., outside the grid: ...
  Self_Sleep_Eff : n=..., mean=... %, SD=..., outside the grid: ...
Ridge plots saved in .../share_back/ridge_plots (svg/png: 4 of 4).

Done! Please send back the folder .../share_back (density curves, aggregate tables and figures only).
```

Please also have a quick look at the ridge plots: the Rotterdam ridge (pink) should lie in a similar range as the
other cohorts, e.g. sleep duration around 5–9 h and sleep efficiency around 70–100 %.

## Step 4: Upload the results

Upload these to the Google Drive:

1. The whole folder `results/sleep_KDE_EMC/share_back/`. It contains only aggregate results:
   - `ridge_plots/<feature>_ridge_plot.svg/.png/.html`: the four complete ridge plots;
   - `sleep_KDE_EMC.csv`: the density curve of each EMC sleep feature (500 grid points per feature);
   - `sleep_summary_EMC.csv`: n, number missing, mean, SD and quartiles of each sleep feature;
   - `sleep_KDE_EMC.png/.svg`: the check figure of the EMC curves;
   - `run_report_EMC.json`: run summary (number of participants, versions, run time).
2. The log files `logs/sge/sleep_KDE_EMC.<job id>.out` and `.err`.

A sleep feature with fewer than 10 EMC values is skipped; its ridge plot then has no Rotterdam ridge.

## If something goes wrong

| Message | Meaning / what to do |
|---|---|
| `ModuleNotFoundError: No module named 'statsmodels'` (or `'ridgeplot'`, `'kaleido'`) | Install the packages as in "What you need" and submit again. |
| `The KDE does not reproduce the reference values` | Your statsmodels version computes the KDE differently. Please send us the log, which shows the statsmodels version. |
| `Columns missing in the EMC data file` | `--data_file` points to a file without `Stroop_Test` or one of the sleep columns. Use the csv of the Sleep_Cov_Brain SHAP run. |
| `...: median ... after conversion, expected hours` or `expected a fraction (0-1)` | The unit of this sleep column is not minutes/hours or %/fraction. Please send us the log and tell us the unit of the column. |
| `svg/png not saved (...)` | kaleido could not find or start Chrome. The html files are saved; please send them back, or run `python -c "import kaleido; kaleido.get_chrome_sync()"` and submit again. |
| `No module named 'utils'` | `--project_root` does not contain `lib/utils.py`. |

For any other error, please send us the `.out` and `.err` logs.
