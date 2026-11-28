# 01 Data preparation

Builds one analysis table per cohort in `$ENIGMA_SLEEP_ROOT/Data/`. The scripts are written
as cell scripts (`# %%`) and were run interactively, top to bottom.

| Script | Purpose |
|---|---|
| `freesurfer_extraction/fs_results_extract_ENIGMA.py`, `fs_results_extract.py` | Extract cortical thickness, surface area (Schaefer atlas) and subcortical volumes from FreeSurfer outputs. These were sent to the sites; the paths at the top are placeholders to edit. |
| `juelich_freesurfer/FreeSurfer_formatting_Juelich.py` | Collect the Jülich T1-weighted images for FreeSurfer. |
| `juelich_freesurfer/fs_results_extract_ENIGMA.py` | Extraction of the Jülich FreeSurfer outputs. |
| `make_KI_dataset.py`, `make_Pitts_dataset.py`, `make_VETSA_dataset.py`, `make_EMC_dataset.py` | Cohort tables for Stockholm, Pittsburgh, San Diego and Rotterdam. |
| `make_Juelich_dataset.py` | Jülich sleep and cognition table; matches each test session to its polysomnography night. |
| `make_Juelich_dataset_brain.py` | Jülich brain-morphometry table (in the working tree this file was also named `make_Juelich_dataset.py`). |
| `every_data_checking_new.py` | Cleaning and harmonised naming of all cohort tables; distribution plots (Figure 1b, Supplementary Figure 1); demographic table (Supplementary Table 1). |
| `Demo_info_EMC.py`, `sleep_KDE_EMC.py` | Rotterdam: demographic summary (Supplementary Table 1) and distributions of the sleep measurements (Supplementary Figure 1); `sleep_KDE_EMC.py` reads the density settings from the folder given by `--package_dir`. |
| `templates/control_*.csv` | Column-name templates (header rows only) for the FreeSurfer tables. |

For Jülich, FreeSurfer 7.4 was run per participant with `recon-all -s sub-<ID> -i <T1w image> -all`.

Environment: any of the analysis environments (pandas, NumPy, matplotlib, seaborn).
