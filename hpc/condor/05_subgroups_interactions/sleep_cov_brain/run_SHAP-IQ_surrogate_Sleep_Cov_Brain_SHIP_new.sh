#!/bin/bash
source /home/h.bi/miniforge3/etc/profile.d/conda.sh

conda deactivate
conda activate gpu_autogluon

# Each AutoGluon labelling worker uses 4 threads (workers = request_cpus / 4); XGBoost sets its own thread count.
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export OMP_NUM_THREADS=4

# arguments: feature_comb target
python3 -u /data/project/sleep_ENIGMA_Cognition/Codes/ENIGMA_Sleep_Cognitive/Code/AutoGluon/SHAP-IQ_surrogate_Sleep_Cov_Brain_SHIP_new.py "$@" >> "/data/project/sleep_ENIGMA_Cognition/Codes/ENIGMA_Sleep_Cognitive/Code/AutoGluon/combined_logs/SHIP/SHAP-IQ_surrogate/${2}_${1}_log.txt" 2>&1
