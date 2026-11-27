"""Every location the analysis scripts need, in one place.

The scripts distinguish two roots:

``REPO_ROOT``
    This repository (code only). Derived from the location of this file, which is correct for an
    editable install (``pip install -e .``); set ``ENIGMA_SLEEP_REPO`` to override it.

``PROJECT_ROOT``
    The workspace that holds the controlled-access data and everything the scripts generate.
    Set it with the environment variable ``ENIGMA_SLEEP_ROOT``. The scripts expect this layout
    (see ``docs/workspace_layout.md``)::

        $ENIGMA_SLEEP_ROOT/
            Data/       prepared cohort tables
            Results/    training outputs (cross-validation scores, fitted models, SHAP values)
            Code/       artefacts written next to the analysis stages
                        (copied models, validation results, logs, figures)

Locations that are only needed by a few scripts are looked up from their own environment
variable the first time a script asks for them, so nothing has to be set that is not used.

The pipeline modules in ``training/`` and ``validation/`` are imported by their plain module
names (``import utils``, ``from AutoGluon_pipeline import AdMLPipeline``): the scripts add
``TRAINING_LIB`` or ``VALIDATION_LIB`` to ``sys.path``. The plain names are kept on purpose,
so that objects pickled during the study can still be loaded.
"""
import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent

REPO_ROOT = os.environ.get("ENIGMA_SLEEP_REPO", str(_HERE.parents[1])).rstrip("/")
TRAINING_LIB = str(_HERE / "training")
VALIDATION_LIB = str(_HERE / "validation")
TEMPLATES_DIR = REPO_ROOT + "/scripts/01_data_preparation/templates/"

# name -> (environment variable, what it points to)
_REQUIRED = {
    "PROJECT_ROOT": (
        "ENIGMA_SLEEP_ROOT",
        "the workspace that holds Data/, Results/ and the generated artefacts",
    ),
    "JUELICH_MRI_ROOT": (
        "ENIGMA_SLEEP_JUELICH_MRI",
        "the folder with the Juelich BIDS datasets and FreeSurfer outputs",
    ),
    "SCHAEFER_GCS_DIR": (
        "ENIGMA_SLEEP_SCHAEFER_GCS",
        "the folder with the Schaefer2018 FreeSurfer classifier (.gcs) files",
    ),
    "ENIGMA_TOOLBOX_DIR": (
        "ENIGMA_TOOLBOX_DIR",
        "the enigmatoolbox package folder of a local ENIGMA Toolbox checkout",
    ),
}

# name -> environment variable; these resolve to None when the variable is not set
_OPTIONAL = {
    "HTCONDOR_POOL": "ENIGMA_SLEEP_HTCONDOR_POOL",
}


def __getattr__(name):
    if name in _REQUIRED:
        variable, meaning = _REQUIRED[name]
        value = os.environ.get(variable)
        if not value:
            raise RuntimeError(
                f"Environment variable {variable} is not set. Point it to {meaning} "
                f"(see the README, section 'Configuration')."
            )
        return value.rstrip("/")
    if name in _OPTIONAL:
        return os.environ.get(_OPTIONAL[name]) or None
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
