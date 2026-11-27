# HTCondor wrappers and submit-file generators

The folders mirror `scripts/`.

- `run_*.sh` activates the conda environment, limits the numerical libraries to one thread and
  starts one Python script, passing its arguments through.
- `gen_submit_*.sh` / `submit_gen_*.sh` writes a submit file with one job per combination of
  feature set and target. Run it, then `condor_submit <file>.submit`.
- `loop_run_*.sh` runs the same combinations one after another without the scheduler.

Set `ENIGMA_SLEEP_ROOT` and `ENIGMA_SLEEP_REPO` (and `CONDA_SH` if conda is not in
`$HOME/miniforge3`) before generating and submitting; the submit files use `getenv = True`.
Job logs go to `$ENIGMA_SLEEP_ROOT/Code/<stage>/condor_logs/` and neighbouring folders, which
have to exist.
