# 0012 The baseline builder picks AutoGluon's settings; our code trains

Status: accepted (Dec 25, 2026, requested by Pallav in #69)

The baseline builder chooses a preset, a time limit and the columns to drop, each from allowed options and with reasons. `mlteam`'s own script trains AutoGluon with them, as the run's job, on the frozen training rows.

- `MLTEAM_BASELINE_PRESETS` and `MLTEAM_BASELINE_TIME_LIMIT_S` are the options. The default is `medium_quality` for at most 120 seconds. The run key's hypothesis is a hash of them (`ag-...`), so other options make another run.
- The job and the model package use the same pinned environment (`autogluon_baseline/requirements.txt`).
- The settings, the reasons and the job's time go to the `trainings` table, one row for each attempt that trained.
- `MLTEAM_BASELINE=constant` keeps the constant prediction, with its old run key (`h000`), as the score to beat and for fast tests.

Why: a trained model is what makes finding a failure and testing one fix possible, and it needs no agent-written code, so it can also run in local mode (ADR 0011).
Trade-off: the environment is about 800 MB. In Docker, LightGBM is skipped, because the slim base image has no `libgomp`; CatBoost and the scikit-learn models still train. This is not yet the coding node of ADR 0008, nor package contract v2 (ADR 0004): both stay in #16.

## Cross-validation (added Dec 25, 2026, #37)

After the holdout score, the same settings train once per frozen fold and seed, using the first `MLTEAM_CV_SEEDS` seeds (2).

- The fits train for log loss, not the frozen metric, because the acceptance rule compares probabilities (ADR 0007). Log loss also serves Brier, which AutoGluon does not offer.
- The seed sets AutoGluon's own holdout rows and its models. By default AutoGluon seeds everything with 0, so without this seed noise would be zero.
- The run's own model gets the seed of `mlteam run --seed` in the same way.
- The run's package is the experiment's one image. The evaluator runs it with each fit's model mounted read-only (contract v2, ADR 0004). The models are deleted once their probabilities are stored.
- Seeds count up from 0 for every experiment, so gains are paired on the seeds both have. Changing how many are used needs no new freeze.
- A failed fold does not fail the run: repeating the command does that fold again.

Trade-off: a model that is stopped by the time limit depends on how fast the machine was, which can add to the measured seed noise and to rerun differences. On Titanic, two fits with the same seed gave identical probabilities.
