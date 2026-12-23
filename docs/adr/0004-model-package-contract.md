# 0004 Model package contract v2: one image per experiment, fold and seed artifacts mounted read-only

Status: accepted (Dec 18, 2026); revised to v2 (Dec 23, 2026, planning doc D-001 to D-006, section 5.3)

Every experiment hands the evaluator one Docker image, built once from the run's pinned environment. The evaluator runs that same image for every (fold, seed) job of the experiment:

- The fold and seed artifacts for the job (training rows for the fold, the rows to predict, the seed) are mounted read-only. The image never gets the fold's labels for the rows it predicts, and never gets the sealed test set.
- The image writes per-row predicted class probabilities as Parquet: one row per input row, keyed by row ID, one column per class. The evaluator computes every metric from these; the package never reports a score.
- The image is identified by its digest. A change to code or environment means a new image and a new experiment.

v1 (one `predict --input --output` call on the validation split, writing labels) is retired.

Why: one image per experiment means every fold and seed scores the same code, so differences come from data and seed, not rebuilds. Read-only mounts keep the package from changing its own inputs. Probabilities let the evaluator compute log loss, accuracy and any later metric without rerunning the package.
Trade-off: the package must train inside each job, so a job costs a full fit. Image storage grows by one image per experiment. Tracking and point-cloud tasks still need an output format agreed beyond per-row probabilities.
