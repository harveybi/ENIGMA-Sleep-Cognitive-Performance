# Copy this file, fill in the paths and `source` it before running scripts or submitting jobs.

# Workspace with Data/, Results/ and the generated artefacts (docs/workspace_layout.md)
export ENIGMA_SLEEP_ROOT=/path/to/workspace

# Root of this repository (needed by the HTCondor wrappers)
export ENIGMA_SLEEP_REPO=/path/to/ENIGMA-Sleep-Cognitive-Performance

# conda.sh of your conda installation (default: $HOME/miniforge3/etc/profile.d/conda.sh)
# export CONDA_SH=/path/to/conda/etc/profile.d/conda.sh

# Name of the HTCondor scheduler for scripts that use joblib-htcondor (optional)
# export ENIGMA_SLEEP_HTCONDOR_POOL=scheduler.example.org

# Only for the Juelich FreeSurfer scripts
# export ENIGMA_SLEEP_JUELICH_MRI=/path/to/juelich_mri
# export ENIGMA_SLEEP_SCHAEFER_GCS=/path/to/Schaefer2018_gcs

# Only for the brain-map scripts
# export ENIGMA_TOOLBOX_DIR=/path/to/ENIGMA/enigmatoolbox
