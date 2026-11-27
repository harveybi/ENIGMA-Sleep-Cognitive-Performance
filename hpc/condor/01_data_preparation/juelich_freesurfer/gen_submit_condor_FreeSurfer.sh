#!/bin/bash
: "${ENIGMA_SLEEP_ROOT:?Set ENIGMA_SLEEP_ROOT to the workspace with Data/, Results/ and generated artefacts (see README, Configuration)}"
: "${ENIGMA_SLEEP_REPO:?Set ENIGMA_SLEEP_REPO to the root of this repository (see README, Configuration)}"
: "${ENIGMA_SLEEP_JUELICH_MRI:?Set ENIGMA_SLEEP_JUELICH_MRI to the folder with the Juelich BIDS datasets and FreeSurfer outputs (see README, Configuration)}"

# Output file for HTCondor submit
submit_file="recon-all_Juelich_FreeSurfer.submit"

# Clear the existing submit file if it exists
> $submit_file

# Define the number of cores (CPUs)
num_cores=1

# Write the environment settings to the submit file
echo "# The environment" >> $submit_file
echo "universe       = vanilla" >> $submit_file
echo "getenv         = True" >> $submit_file
echo "request_memory = 4GB" >> $submit_file
echo "request_disk   = 2GB" >> $submit_file
echo "request_cpus   = $num_cores" >> $submit_file  # Here, use the num_cores variable
echo "" >> $submit_file

# Write the execution settings to the submit file
echo "# Execution" >> $submit_file
echo "executable = ${ENIGMA_SLEEP_REPO}/hpc/condor/01_data_preparation/juelich_freesurfer/recon-all_Juelich_FreeSurfer.sh" >> $submit_file
echo "" >> $submit_file

# Define common variables
log_dir="${ENIGMA_SLEEP_ROOT}/Data/condor_logs/Juelich_FreeSurfer"
output_dir="${ENIGMA_SLEEP_ROOT}/Data/condor_outputs/Juelich_FreeSurfer"
error_dir="${ENIGMA_SLEEP_ROOT}/Data/condor_errors/Juelich_FreeSurfer"

# The subject list is taken from the T1-weighted file names (the part before the first underscore)
subjects=($(ls ${ENIGMA_SLEEP_JUELICH_MRI}/Juelich_FreeSurfer/*.nii.gz | xargs -n 1 basename | cut -d '_' -f 1))

# Loop through subjects
for subject in ${subjects[@]}; do
      echo "arguments = ${subject}" >> $submit_file  # Here, use the num_cores variable
      echo "log       = ${log_dir}/${subject}.log" >> $submit_file
      echo "output    = ${output_dir}/${subject}.out" >> $submit_file
      echo "error     = ${error_dir}/${subject}.err" >> $submit_file
      echo "Queue" >> $submit_file
      echo "" >> $submit_file
done
