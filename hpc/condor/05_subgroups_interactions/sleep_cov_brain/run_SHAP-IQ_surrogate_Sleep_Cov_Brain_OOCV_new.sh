#!/bin/bash
source /home/h.bi/miniforge3/etc/profile.d/conda.sh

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
python3 -u /data/project/sleep_ENIGMA_Cognition/Codes/ENIGMA_Sleep_Cognitive/Code/Out-of-sample_validation/SHAP-IQ_surrogate_Sleep_Cov_Brain_OOCV_new.py "$@" >> "/data/project/sleep_ENIGMA_Cognition/Codes/ENIGMA_Sleep_Cognitive/Code/Out-of-sample_validation/logs/SHAP-IQ_surrogate_OOCV/${1}_${5}_log.txt" 2>&1
