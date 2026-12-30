# 0004 Model package contract v2: one image per experiment, per-row probabilities

Status: accepted (Dec 18, 2026); revised to v2 (Dec 23, 2026: planning doc D-002, 6.1b and 6.3; one image per experiment decided by Pallav, Dec 23; tickets #35 and #16)

Every experiment hands the evaluator one Docker image, built from the run's pinned environment and identified by its digest. The evaluator runs that same image for every logical job (experiment, fold, seed):

- `predict` reads the input rows and a read-only folder of that fold and seed's artifacts, mounted read-only.
- It writes `mlteam_row_id` and one probability per class, as Parquet. The evaluator computes every metric from these per-row probabilities and keeps per-row losses for each fold and seed; the package never reports a score.
- The folder of artifacts must be a regular folder. A training job writes it, so it could be a link to the labels: it is checked before the scoring job starts, and a link ends the experiment as `INVALID_PACKAGE`. The worker also refuses to mount any link.
- Probabilities that are missing, out of range, not finite or do not sum to 1 are refused, and the experiment ends as `INVALID_PACKAGE`.
- The v1 guarantees still hold: no labels, no network, row IDs checked, row order shuffled. The sealed test set is never mounted.
- A change to code or environment is a new image and a new experiment.
- Images of accepted experiments and of the current champion are kept and backed up locally. A rejected experiment's image may be pruned once its model package, readable diff, effective config and dependency lock file are saved (planning doc 7.2).

v1 (`predict --input --output` on one validation split, writing labels) is retired.

Why: per-row probabilities give the per-row scores (log loss, Brier) that the acceptance rule in ADR 0007 needs. One image per experiment means every fold and seed scores the same code, with one build and one digest per experiment. The evaluator never imports agent code into its own process.
Trade-off: an experiment runs n_folds × n_seeds jobs (25 by default). Kept images take storage. Tracking and point-cloud tasks still need an output format beyond per-class probabilities.
