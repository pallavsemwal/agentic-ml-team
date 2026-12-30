# 0012 The baseline builder picks AutoGluon's settings; our code trains

Status: accepted (Dec 25, 2026, requested by Pallav in #69)

The baseline builder chooses a preset, a time limit and the columns to drop, each from allowed options and with reasons. `mlteam`'s own script trains AutoGluon with them, as the run's job, on the frozen training rows.

- `MLTEAM_BASELINE_PRESETS` and `MLTEAM_BASELINE_TIME_LIMIT_S` are the options. The default is `medium_quality` for at most 120 seconds. The run key's hypothesis is a hash of them (`ag-...`), so other options make another run.
- The job and the model package use the same pinned environment (`autogluon_baseline/requirements.txt`).
- The settings, the reasons and the job's time go to the `trainings` table, one row for each attempt that trained.
- `MLTEAM_BASELINE=constant` keeps the constant prediction, with its old run key (`h000`), as the score to beat and for fast tests.

Why: a trained model is what makes finding a failure and testing one fix possible, and it needs no agent-written code, so it can also run in local mode (ADR 0011).
Trade-off: the environment is about 800 MB. This is not yet the coding node of ADR 0008, nor package contract v2 (ADR 0004): both stay in #16.

## Cross-validation (added Dec 25, 2026, #37)

After the holdout score, the same settings train once per frozen fold and seed, using the first `MLTEAM_CV_SEEDS` seeds (5; 2 until #135).

- The fits train for log loss, not the frozen metric, because the acceptance rule compares probabilities (ADR 0007). Log loss also serves Brier, which AutoGluon does not offer.
- The seed sets AutoGluon's own holdout rows and its models. By default AutoGluon seeds everything with 0, so without this seed noise would be zero.
- The run's own model gets the seed of `mlteam run --seed` in the same way.
- The run's package is the experiment's one image. The evaluator runs it with each fit's model mounted read-only (contract v2, ADR 0004). The models are deleted once their probabilities are stored.
- Seeds count up from 0 for every experiment, so gains are paired on the seeds both have. Changing how many are used needs no new freeze.
- A failed fold does not fail the run: repeating the command does that fold again.
- For the final test, a champion trains once more on every development row, with the code and settings it was cross-validated with and seed 0, and is scored by its probabilities. The baseline does too: its own package saw only the training split, so its test score would be lower than a proposal's for that reason alone (#134). A baseline whose configuration hash can no longer be reproduced is refused.
- That refit is refused by the rules of a fold's fit, before it is packaged: if the time limit cut it off, if an agent's code changed the limit, or if it left no regular package folder (added Dec 30, 2026, #152). Its limit is not raised for the extra rows, as the limit is one of the champion's settings. A recorded refit is checked again each time it is used. If its files are gone it is done again: how long the whole job took does not show whether AutoGluon left a model out for lack of time.

Trade-off: a model that is stopped by the time limit depends on how fast the machine was, which can add to the measured seed noise and to rerun differences. On Titanic, two fits with the same seed gave identical probabilities.

## No CatBoost, and the time limit as a safety cap (added Dec 28, 2026, #113)

- CatBoost is excluded for every preset, and is not in the environment. On one fold of Bank Marketing it took a fit from 28 to about 240 seconds, for 0.0004 of log loss.
- LightGBM now trains in Docker as well. It needs `libgomp`, which the slim base image lacks, so the image links to the copy in scikit-learn's wheel. That needs no other download host.
- The time limit stays 120 seconds, but only as a safety cap. `train.py` reports a fit as cut off if AutoGluon says that it stopped a model early, made it smaller or left it out for lack of time, or if the fit took 95% of the limit. If an agent's script reports nothing, a job that took as long as the limit counts as cut off.
- A cut-off score is never compared as complete. `mlteam improve` refuses a baseline with cut-off fits. A candidate ends as `implementation_failed`, which means untested, at its first one: its code is too slow, and the round counts as one without progress.
- The flag is a notebook entry that names the attempt, so it needed no new column.

Trade-off: the training code and environment changed, so runs from before cannot be improved further, and need a new baseline. AutoGluon's messages are recognised by their text, which its pinned version keeps stable; a test checks it on a real fit.

## The time limit is checked from outside the candidate's code (added Dec 28, 2026, #120)

An agent may rewrite `train.py`, and one candidate turned AutoGluon's messages off, which silenced the flag above. So the candidate's code is no longer relied on for it.

- Every training job starts with mlteam's own `mlteam_runner.py`, which runs `train.py` and watches each AutoGluon fit: how long it took, the time limit it got, and what AutoGluon said about running out of time, even if the code turned that off. An agent cannot replace this file.
- After the code has run, mlteam compares each fit's limit with the settings. If a candidate changed it, left it out or gave single models one of their own, the run is invalid: it is not scored, and the experiment ends as `implementation_failed`, which means untested. A job without the runner's report is invalid too.
- The same check runs on the sample first, where the engineer can still repair its code.
- A script is believed if it says that it was cut off, but not if an agent wrote it and it denies that.
- The runner is added when a job starts and is not part of the configuration hash, as it changes how a fit is checked and not the fit. So a baseline from before can still be improved.
- No file of the agent replaces a module that the runner or a library imports, such as `json.py` (added Dec 30, 2026, #139). The runner starts with `python -P`, and adds the folder with the agent's files as the last place to look for modules, after its own imports. The engineer's reply is also refused if a file is named after a module of Python's standard library or of a package in the baseline's requirements, as `predict` still looks in its own folder first.

Trade-off: the runner watches from the same process, so it catches careless code, not an attack. Code that trains without AutoGluon has no such limit to check; there a job that took as long as the limit counts as cut off.
