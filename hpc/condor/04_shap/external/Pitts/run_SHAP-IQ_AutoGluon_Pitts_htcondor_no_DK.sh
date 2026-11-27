#!/bin/bash
source /home/h.bi/miniforge3/etc/profile.d/conda.sh

conda deactivate
conda activate gpu_autogluon

# Set the environment variables
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=1

python3 /data/project/sleep_ENIGMA_Cognition/Codes/ENIGMA_Sleep_Cognitive/Code/Out-of-sample_validation/Pitts/SHAP-IQ_AutoGluon_Pitts_htcondor_no_DK.py "$@" >> "/data/project/sleep_ENIGMA_Cognition/Codes/ENIGMA_Sleep_Cognitive/Code/Out-of-sample_validation/combined_logs/Pitts/SHAP-IQ_no_DK/${2}_${1}_log.txt" 2>&1