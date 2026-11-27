#!/bin/bash
: "${ENIGMA_SLEEP_ROOT:?Set ENIGMA_SLEEP_ROOT to the workspace with Data/, Results/ and generated artefacts (see README, Configuration)}"
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"  # Change the path to your conda.sh file

conda deactivate
conda activate new_autogluon

# Check if an argument is provided
if [ -z "$1" ]; then
    echo "Error: No argument supplied. Please specify the validation folder (e.g., Liege)."
    exit 1
fi

# Define the script path
validation_folder="$1"
script_path="${ENIGMA_SLEEP_ROOT}/Code/Out-of-sample_validation/${validation_folder}/run_AutoGluon_${validation_folder}_validate.py"

# Check if the Python script exists
if [ ! -f "$script_path" ]; then
    echo "Error: Script not found at $script_path"
    exit 1
fi

# Run the Python script
python3 "$script_path" >> "${ENIGMA_SLEEP_ROOT}/Code/Out-of-sample_validation/combined_logs/condor_AutoGluon/AutoGluon_${validation_folder}_validate.txt" 2>&1