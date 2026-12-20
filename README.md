# ENIGMA-Sleep: prediction of cognitive performance

Analysis code for the manuscript

> Prediction of cognitive performance by demographics, sleep, and brain morphometry:
> machine learning findings from ENIGMA-Sleep Working Group (under review).

Models are trained and evaluated with nested cross-validation in the Greifswald cohort
(SHIP-Trend) and then applied, without retraining, to six external cohorts. Model
explanations use SHAP and SHAP-IQ; participant subgroups are derived from SHAP values.

<p align="center">
  <img src="docs/figure1.png" width="100%" alt="Figure 1: cohorts and data types, age distributions of the cohorts, and the machine learning pipeline">
</p>

*Figure 1. Data description and machine learning pipeline. **a**, Data from 2,372 participants in
seven cohorts of the ENIGMA-Sleep Working Group: demographics, sleep measurements, cognitive
performance scores and brain morphometry from T1-weighted MRI. **b**, Age distributions of the
cohorts; the Greifswald cohort spans early to late adulthood and was used for model development.
**c**, T1 MRI was processed with FreeSurfer, participants with incomplete data and outliers were
excluded, and models were trained in the Greifswald cohort with nested cross-validation. Stroop
predictions were validated in Rotterdam, San Diego and Liège, memory predictions in San Diego,
Liège, Stockholm, Pittsburgh and Jülich. Models were explained with SHAP and SHAP-IQ, and
participant subgroups were identified by spectral clustering of SHAP values.*

The repository contains code only. Participant-level data, trained models and result files
are not included (see [Data availability](#data-availability)).

## Repository layout

```text
src/enigma_sleep_cognition/     shared modules
    paths.py                    every location the scripts use, read from environment variables
    training/                   pipeline modules used in the Greifswald cohort
    validation/                 pipeline modules used in the external cohorts
scripts/
    01_data_preparation/        cohort tables, FreeSurfer extraction, data checks
    02_model_training/          AutoGluon, XGBoost and baseline models (Greifswald)
    03_external_validation/     application of the trained models to each external cohort
    04_shap/                    SHAP and SHAP-IQ values (Greifswald and external cohorts)
    05_subgroups_interactions/  SHAP-based clustering, subgroup rules, interaction analysis
    06_figures_tables/          manuscript figures and tables
envs/                           conda environment specifications
config/env.example.sh           template for the environment variables
docs/figure1.png                Figure 1 of the manuscript (shown above)
docs/figure_map.md              which script produces which figure and table
docs/workspace_layout.md        folders the scripts read from and write to
```

Each folder under `scripts/` has a README that lists its scripts in the order they are run.

## Names used in the code

| In the code | In the manuscript |
|---|---|
| `SHIP`, `SHIP_Trend` | Greifswald cohort (training and cross-validation) |
| `EMC` | Rotterdam cohort |
| `VETSA` | San Diego cohort |
| `Liege` | Liège cohort |
| `KI` | Stockholm cohort |
| `Pitts` | Pittsburgh cohort |
| `Juelich` | Jülich cohort |
| `Cov` | demographics: age, sex, BMI and depressive score |
| `Sleep` | sleep duration and sleep efficiency, each from polysomnography and from questionnaires |
| `Sleep_Cov`, `Brain`, `Sleep_Cov_Brain` | feature sets: sleep with demographics (eight features), brain morphometry, all three (844 features) |
| `..._Shuffle` | negative-control feature sets with shuffled sleep or brain features |
| `..._APOE` | feature sets that add APOE-ε4 carriership |
| `Stroop`, `Memory` | Stroop test score and memory test score |
| `_no_DK` in a file name | AutoGluon script for the feature sets with brain morphometry (Schaefer atlas and ASEG volumes); the AutoGluon scripts without this suffix handle the feature sets without brain morphometry |
| `OOCV` | out-of-cohort validation |

## Requirements

Linux x86_64. The analyses were run on an HTCondor cluster; individual scripts also run on a
workstation. The first three conda environments below correspond to the package versions given
in the manuscript; three smaller ones were used for single steps. The package lists are in `envs/`.

| Environment | Used for | Python | Key packages |
|---|---|---|---|
| `gpu_autogluon` | AutoGluon models that include brain morphometry: training, validation, SHAP, SHAP-IQ | 3.10.18 | AutoGluon 1.4.0, scikit-learn 1.7.2, XGBoost 3.0.5, SHAP 0.49.1, SHAP-IQ 1.3.1, NumPy 2.1.3, pandas 2.3.3 |
| `new_autogluon` | AutoGluon models without brain morphometry: training, validation, SHAP, SHAP-IQ | 3.10.18 | AutoGluon 1.2, scikit-learn 1.4.0, XGBoost 2.1.4, SHAP 0.48.0, SHAP-IQ 1.3.1, NumPy 1.26.4, pandas 2.2.3 |
| `brain_visual` | brain maps | 3.11.14 | nilearn 0.12.1, nibabel 5.3.2, neuromaps 0.0.5, brainspace 0.1.20, surfplot 0.2.0 |
| `XGBoost` | XGBoost models: hyperparameter search, training and validation | 3.10.18 | XGBoost, scikit-learn, Optuna |
| `julearn` | linear, ridge, SVM, random forest and dummy models | 3.10.18 | julearn, scikit-learn |
| `cluster_rules` | clustering, subgroup rules, UMAP | 3.10.18 | scikit-learn, Skope-Rules 1.0.1, UMAP-learn 0.5.7 |

The environment files list the packages installed in each environment in November 2026.

## Installation

```bash
git clone https://github.com/harveybi/ENIGMA-Sleep-Cognitive-Performance.git
cd ENIGMA-Sleep-Cognitive-Performance

conda env create -f envs/gpu_autogluon.yml      # repeat for the environments you need
conda activate gpu_autogluon
pip install -e . --no-deps                      # makes enigma_sleep_cognition importable
```

Install the package with `-e` in every environment you use: the scripts locate the repository
through it.

## Configuration

No path is written in the scripts. Copy `config/env.example.sh`, fill it in and `source` it.

| Variable | Needed by | Meaning |
|---|---|---|
| `ENIGMA_SLEEP_ROOT` | all scripts | workspace with the data and everything the scripts generate ([layout](docs/workspace_layout.md)) |
| `ENIGMA_SLEEP_HTCONDOR_POOL` | scripts that distribute work with `joblib-htcondor` | name of the HTCondor scheduler; leave unset to use the local default |
| `ENIGMA_SLEEP_JUELICH_MRI` | Jülich FreeSurfer scripts | folder with the Jülich BIDS datasets and FreeSurfer outputs |
| `ENIGMA_SLEEP_SCHAEFER_GCS` | Jülich FreeSurfer scripts | folder with the Schaefer2018 FreeSurfer classifier files |
| `ENIGMA_TOOLBOX_DIR` | brain-map scripts | `enigmatoolbox` folder of an ENIGMA Toolbox checkout |

## Running the analyses

The stages are run in the order of the folder numbers. Most scripts take the feature set and
the target as positional arguments, for example:

```bash
python scripts/02_model_training/autogluon/CV_AutoGluon_SHIP_Stroop_NAI_no_DK.py Sleep_Cov_Brain Stroop 16
```

1. **Data preparation** (`scripts/01_data_preparation/`): build one table per cohort from the
   site-specific sleep, cognition and FreeSurfer outputs.
2. **Model training** (`scripts/02_model_training/`): nested cross-validation and final model
   fits in the Greifswald cohort.
3. **External validation** (`scripts/03_external_validation/`): apply the final models to each
   external cohort.
4. **SHAP and SHAP-IQ** (`scripts/04_shap/`): feature attributions and pairwise interactions.
5. **Subgroups and interactions** (`scripts/05_subgroups_interactions/`): cluster participants
   on SHAP values, learn subgroup rules, estimate subgroup-level interactions.
6. **Figures and tables** (`scripts/06_figures_tables/`): see [docs/figure_map.md](docs/figure_map.md).

On the cluster, each combination of feature set and target was one HTCondor job that
activated the conda environment of the stage and started the script. The SHAP-IQ scripts and
`htcondor_rf_SHIP_Stroop_NAI.py` distribute their work over HTCondor themselves, through
`joblib-htcondor`.

The scripts with `EMC` in their name were run at the Rotterdam site by the local team; only
summary results were returned.

## Data availability

The data used in this study were collected independently at participating sites and analyzed
following the standardized ENIGMA protocols. Due to participant privacy considerations, ethical
restrictions, and site-level data-sharing agreements, individual-level data cannot be made
publicly available. Data requests will be reviewed by the respective site and must comply with
local ethics approvals and data-use agreements.

- Greifswald (SHIP-Trend): applications through the SHIP transfer portal,
  https://transfer.ship-med.uni-greifswald.de/FAIRequest/?lang=en
- San Diego (VETSA): https://psychiatry.ucsd.edu/research/programs-centers/vetsa/researchers.html;
  de-identified VETSA Wave 1–3 data: https://www.icpsr.umich.edu/web/ICPSR/studies/38836
- Stockholm: anonymized data at https://openneuro.org/datasets/ds000201

Trained models are not distributed, because they were fitted on controlled-access data.

The study was preregistered on the Open Science Framework: https://osf.io/nhbkq/

## License

MIT + NO CLAUDE License (`MITNC-1.0`), see [LICENSE](LICENSE): MIT-style terms for everyone except
Anthropic, PBC.

## Citation

Please cite the manuscript (reference to be added on publication); see also
[CITATION.cff](CITATION.cff).

## Contact

Open a GitHub issue, or write to h.bi@fz-juelich.de.
