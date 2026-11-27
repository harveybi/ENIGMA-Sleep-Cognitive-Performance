#!/bin/bash
: "${ENIGMA_SLEEP_ROOT:?Set ENIGMA_SLEEP_ROOT to the workspace with Data/, Results/ and generated artefacts (see README, Configuration)}"
: "${ENIGMA_SLEEP_REPO:?Set ENIGMA_SLEEP_REPO to the root of this repository (see README, Configuration)}"

# Output file for HTCondor submit
submit_file="submit_run_XGBoost_SHIP_htcondor.submit"

# Clear the existing submit file if it exists
> $submit_file

# Define the number of cores (CPUs)
num_cores=1

# Write the environment settings to the submit file
echo "# The environment" >> $submit_file
echo "universe       = vanilla" >> $submit_file
echo "getenv         = True" >> $submit_file
echo "request_memory = 2GB" >> $submit_file
echo "request_disk   = 1GB" >> $submit_file
echo "request_cpus   = $num_cores" >> $submit_file  # Here, use the num_cores variable
echo "" >> $submit_file

# Write the execution settings to the submit file
echo "# Execution" >> $submit_file
echo "executable = ${ENIGMA_SLEEP_REPO}/hpc/condor/02_model_training/xgboost/run_XGBoost_SHIP_htcondor.sh" >> $submit_file
echo "" >> $submit_file

# Define common variables
log_dir="${ENIGMA_SLEEP_ROOT}/Code/XGBoost/condor_logs/SHIP/ml_pipeline_htcondor"
output_dir="${ENIGMA_SLEEP_ROOT}/Code/XGBoost/condor_outputs/SHIP/ml_pipeline_htcondor"
error_dir="${ENIGMA_SLEEP_ROOT}/Code/XGBoost/condor_errors/SHIP/ml_pipeline_htcondor"

# Define the list of feature combinations, zscore cases, and targets
#feature_combs=("Sleep" "Cov" "Sleep_Cov" "Sleep_Shuffle_Cov" "Brain" "Sleep_Cov_Brain" "Sleep_Cov_Brain_Shuffle" "Sleep_APOE" "Sleep_APOE_Shuffle" "Sleep_Cov_APOE" "Sleep_Cov_APOE_Shuffle" "Sleep_Cov_Brain_APOE" "Sleep_Cov_Brain_APOE_Shuffle")
feature_combs=("Sleep" "Cov" "Sleep_Cov" "Sleep_Shuffle_Cov" "Sleep_APOE" "Sleep_APOE_Shuffle" "Sleep_Cov_APOE" "Sleep_Cov_APOE_Shuffle" "Brain" "Sleep_Cov_Brain" "Sleep_Cov_Brain_Shuffle" "Sleep_Cov_Brain_APOE" "Sleep_Cov_Brain_APOE_Shuffle")
targets=("Stroop" "Memory" "Stroop_rgo_age" "Memory_rgo_age")

# Loop through each combination of feature_comb, zscore_case, and target
for target in "${targets[@]}"; do
  for feature_comb in "${feature_combs[@]}"; do
    # Apply condition: if the target contains '_rgo_age', limit the features
    if [[ "$target" == *_rgo_age ]] && [[ "$feature_comb" != "Sleep_Cov" && "$feature_comb" != "Sleep_Cov_Brain" ]]; then
      continue # Skip this iteration
    fi

    echo "arguments = ${feature_comb} ${target}" >> $submit_file  # Here, use the num_cores variable
    echo "log       = ${log_dir}/${target}_${feature_comb}.log" >> $submit_file
    echo "output    = ${output_dir}/${target}_${feature_comb}.out" >> $submit_file
    echo "error     = ${error_dir}/${target}_${feature_comb}.err" >> $submit_file
    echo "Queue" >> $submit_file
    echo "" >> $submit_file

  done
done
