#!/bin/bash
: "${ENIGMA_SLEEP_ROOT:?Set ENIGMA_SLEEP_ROOT to the workspace with Data/, Results/ and generated artefacts (see README, Configuration)}"
: "${ENIGMA_SLEEP_REPO:?Set ENIGMA_SLEEP_REPO to the root of this repository (see README, Configuration)}"
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"

conda deactivate
conda activate gpu_autogluon

# Each AutoGluon labelling worker uses 4 threads (workers = request_cpus / 4); XGBoost sets its own thread count.
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export OMP_NUM_THREADS=4

# arguments: feature_comb target
python3 -u ${ENIGMA_SLEEP_REPO}/scripts/05_subgroups_interactions/sleep_cov_brain/SHAP-IQ_surrogate_Sleep_Cov_Brain_SHIP_new.py "$@" >> "${ENIGMA_SLEEP_ROOT}/Code/AutoGluon/combined_logs/SHIP/SHAP-IQ_surrogate/${2}_${1}_log.txt" 2>&1
