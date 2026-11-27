#!/bin/bash
: "${ENIGMA_SLEEP_ROOT:?Set ENIGMA_SLEEP_ROOT to the workspace with Data/, Results/ and generated artefacts (see README, Configuration)}"
: "${ENIGMA_SLEEP_REPO:?Set ENIGMA_SLEEP_REPO to the root of this repository (see README, Configuration)}"

# Output file for HTCondor submit
submit_file="submit_CV_AutoGluon_SHIP_Stroop_NAI.submit"

# Clear the existing submit file if it exists
> $submit_file

# Define the number of cores (CPUs)
num_cores=2

# Write the environment settings to the submit file
echo "# The environment" >> $submit_file
echo "universe       = vanilla" >> $submit_file
echo "getenv         = True" >> $submit_file
echo "request_memory = 32GB" >> $submit_file
echo "request_disk   = 32GB" >> $submit_file
echo "request_cpus   = $num_cores" >> $submit_file  # Here, use the num_cores variable
echo "" >> $submit_file

# Write the execution settings to the submit file
echo "# Execution" >> $submit_file
echo "executable = ${ENIGMA_SLEEP_REPO}/hpc/condor/02_model_training/autogluon/run_CV_AutoGluon_SHIP_Stroop_NAI.sh" >> $submit_file
echo "" >> $submit_file

# Define common variables
log_dir="${ENIGMA_SLEEP_ROOT}/Code/AutoGluon/condor_logs/SHIP/CV"
output_dir="${ENIGMA_SLEEP_ROOT}/Code/AutoGluon/condor_outputs/SHIP/CV"
error_dir="${ENIGMA_SLEEP_ROOT}/Code/AutoGluon/condor_errors/SHIP/CV"

# Define the list of feature combinations, zscore cases, and targets
feature_combs=("Sleep" "Cov" "Brain" "CT" "SA" "Subcor" "Sleep_Cov" "Sleep_Cov_Brain" "Sleep_Cov_CT" "Sleep_Cov_SA" "Sleep_Cov_Subcor" "Sleep_Brain" "Sleep_CT" "Sleep_SA" "Sleep_Subcor" "Cov_Brain" "Cov_CT" "Cov_SA" "Cov_Subcor" "Sleep_Shuffle_Cov" "Sleep_Cov_Subcor_Shuffle" "Sleep_Shuffle_Cov_Subcor" "Sleep_Shuffle_Subcor" "Cov_Brain_Shuffle" "Cov_Subcor_Shuffle")
targets=("Stroop" "Memory")

# Loop through each combination of feature_comb, zscore_case, and target
for target in "${targets[@]}"; do
    for feature_comb in "${feature_combs[@]}"; do
        echo "arguments = ${feature_comb} ${target}" >> $submit_file  # Here, use the num_cores variable
        echo "log       = ${log_dir}/${target}_${feature_comb}.log" >> $submit_file
        echo "output    = ${output_dir}/${target}_${feature_comb}.out" >> $submit_file
        echo "error     = ${error_dir}/${target}_${feature_comb}.err" >> $submit_file
        echo "Queue" >> $submit_file
        echo "" >> $submit_file
    done
done
