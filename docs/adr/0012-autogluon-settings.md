# 0012 The baseline builder picks AutoGluon's settings; our code trains

Status: accepted (Dec 25, 2026, requested by Pallav in #69)

The baseline builder chooses a preset, a time limit and the columns to drop, each from allowed options and with reasons. `mlteam`'s own script trains AutoGluon with them, as the run's job, on the frozen training rows.

- `MLTEAM_BASELINE_PRESETS` and `MLTEAM_BASELINE_TIME_LIMIT_S` are the options. The default is `medium_quality` for at most 120 seconds. The run key's hypothesis is a hash of them (`ag-...`), so other options make another run.
- The job and the model package use the same pinned environment (`autogluon_baseline/requirements.txt`).
- The settings, the reasons and the job's time go to the `trainings` table, one row for each attempt that trained.
- `MLTEAM_BASELINE=constant` keeps the constant prediction, with its old run key (`h000`), as the score to beat and for fast tests.

Why: a trained model is what makes finding a failure and testing one fix possible, and it needs no agent-written code, so it can also run in local mode (ADR 0011).
Trade-off: the environment is about 800 MB. In Docker, LightGBM is skipped, because the slim base image has no `libgomp`; CatBoost and the scikit-learn models still train. This is not yet the coding node of ADR 0008, nor package contract v2 (ADR 0004): both stay in #16.
