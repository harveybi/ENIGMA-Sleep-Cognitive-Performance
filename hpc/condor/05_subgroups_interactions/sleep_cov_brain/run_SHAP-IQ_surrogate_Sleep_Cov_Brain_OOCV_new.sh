#!/bin/bash
: "${ENIGMA_SLEEP_ROOT:?Set ENIGMA_SLEEP_ROOT to the workspace with Data/, Results/ and generated artefacts (see README, Configuration)}"
: "${ENIGMA_SLEEP_REPO:?Set ENIGMA_SLEEP_REPO to the root of this repository (see README, Configuration)}"
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"

conda deactivate
conda activate gpu_autogluon

# XGBoost interaction values use all requested CPUs: thread count follows the --n-cpus argument
N_CPUS=$(echo "$@" | sed -n 's/.*--n-cpus \([0-9]*\).*/\1/p')
N_CPUS=${N_CPUS:-1}
export MKL_NUM_THREADS=$N_CPUS
export OPENBLAS_NUM_THREADS=$N_CPUS
export NUMEXPR_NUM_THREADS=$N_CPUS
export OMP_NUM_THREADS=$N_CPUS

# arguments: target --stage interactions --site <site> --n-cpus 32
python3 -u ${ENIGMA_SLEEP_REPO}/scripts/05_subgroups_interactions/sleep_cov_brain/SHAP-IQ_surrogate_Sleep_Cov_Brain_OOCV_new.py "$@" >> "${ENIGMA_SLEEP_ROOT}/Code/Out-of-sample_validation/logs/SHAP-IQ_surrogate_OOCV/${1}_${5}_log.txt" 2>&1
