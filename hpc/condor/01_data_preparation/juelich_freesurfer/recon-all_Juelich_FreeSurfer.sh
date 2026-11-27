#!/bin/bash
: "${ENIGMA_SLEEP_ROOT:?Set ENIGMA_SLEEP_ROOT to the workspace with Data/, Results/ and generated artefacts (see README, Configuration)}"
: "${ENIGMA_SLEEP_JUELICH_MRI:?Set ENIGMA_SLEEP_JUELICH_MRI to the folder with the Juelich BIDS datasets and FreeSurfer outputs (see README, Configuration)}"
source /etc/profile.d/modules.sh

export SUBJECTS_DIR=${ENIGMA_SLEEP_JUELICH_MRI}/Juelich_FreeSurfer

module avail freesurfer

module load freesurfer/7.4

# Check if the input argument is provided
if [ -z "$1" ]; then
    echo "Error: No subject ID provided."
    exit 1
fi

recon-all -s sub-"$1" -i ${ENIGMA_SLEEP_JUELICH_MRI}/Juelich_FreeSurfer/$1_ses-bl_T1w.nii.gz -all >> "${ENIGMA_SLEEP_ROOT}/Data/combined_logs/Juelich_FreeSurfer/${1}_log.txt" 2>&1