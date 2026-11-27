#!/bin/bash
: "${ENIGMA_SLEEP_ROOT:?Set ENIGMA_SLEEP_ROOT to the workspace with Data/, Results/ and generated artefacts (see README, Configuration)}"
: "${ENIGMA_SLEEP_REPO:?Set ENIGMA_SLEEP_REPO to the root of this repository (see README, Configuration)}"
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"

conda deactivate
conda activate new_autogluon

# Set the environment variables
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=1

# Set the directory path
combine_log_dir="${ENIGMA_SLEEP_ROOT}/Code/XGBoost/combined_logs/SHIP/cv/${2}_${1}/"

# Check if the directory exists and create it if not
mkdir -p "$combine_log_dir"

python3 ${ENIGMA_SLEEP_REPO}/scripts/02_model_training/xgboost/CV_XGBoost_SHIP_APOE_Stroop_NAI.py "${1}" "${2}" "${3}" "${4}" "${5}" >> "${combine_log_dir}${3}_${4}_log.txt" 2>&1
