# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Read first:** `plan.md`, then `AGENTS.md`, then the last 10 lines of `worklog.md`. Find the first unchecked box in the
  one-day runbook and continue from there. Do not restart finished steps.
- **Long GPU runs go in the background.** Start `harness/run.py` and `tune/sweep.py` with `run_in_background`.
  You will be notified when they exit, so do not poll in a loop. While a run is going, write the next step's code,
  but never start a second GPU process or a heavy CPU job (pip install, model download, compiles), because that skews energy.
- **sudo:** never run `sudo` yourself without `-n`. If `sudo -n nvidia-smi ...` fails, stop and tell the user the exact command
  to run with the `!` prefix (e.g. `! sudo nvidia-smi -lgc 1500,1500`). Never edit `/etc/sudoers*`.
- **Before each GPU run** check: no compute apps on the GPU, clocks in the expected state, temperature at or below the start threshold,
  and `tests/` passing. After an interrupted run, run `! sudo nvidia-smi -rgc` (or `sudo -n`) before anything else.
- **Judge freeze:** after Step 3, treat `judge/` as read-only. If a later task seems to need a judge change, stop and ask the user.
- **Numbers in replies** come from `results/*.jsonl` only. Quote the run_id. Say plainly when a gate fails or a lever shows nothing.
- **Commits:** commit at each gate with a message like `phase1: baseline 3x, J/correct=<x> ±<y>%`. Never commit `.venv/`,
  model weights, HF cache or `results/raw/` files over 5 MB. Add a `.gitignore` in Step 0.
- **Ask the user** only for: the privileged-command option (A/B), anything that changes frozen inputs, or deleting data.
  Make every other call yourself and note it in `worklog.md`.
