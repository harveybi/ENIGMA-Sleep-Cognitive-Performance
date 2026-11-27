#!/bin/bash
: "${ENIGMA_SLEEP_ROOT:?Set ENIGMA_SLEEP_ROOT to the workspace with Data/, Results/ and generated artefacts (see README, Configuration)}"
: "${ENIGMA_SLEEP_REPO:?Set ENIGMA_SLEEP_REPO to the root of this repository (see README, Configuration)}"
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"

conda deactivate
#conda activate new_autogluon
conda activate gpu_autogluon

# Set the environment variables
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=1

python3 ${ENIGMA_SLEEP_REPO}/scripts/03_external_validation/Juelich/AutoGluon_Juelich_validate_no_DK.py "$@" >> "${ENIGMA_SLEEP_ROOT}/Code/Out-of-sample_validation/combined_logs/Juelich/AutoGluon_no_DK/${3}_${2}_${1}_log.txt" 2>&1
