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

## Contract v3: encoder packages (added Dec 31, 2026; spec "Embedding fine-tuning on FiQA", ticket A3, #164)

For retrieval, a package turns texts into vectors, and the evaluator does the rest. v2 stays as it is for tables.

- The image has the command `encode --input <parquet> --output <parquet>`. The input holds `id`, `text` and `role`, `query` or `passage`. The output holds `id` and `vector`, one for each input row in any order.
- `--artifacts <folder>` is what training left for that fold and seed, mounted read-only. Without it, the package uses the untrained model. The model cache is at `/models`, read-only (ADR 0013).
- The IDs are row numbers of a new shuffle each time, not the dataset's own. The package gets no labels, and is not told which split or fold the queries are from. It has no network.
- The evaluator checks the vectors and scales them to length 1, then ranks every passage for each query by exact cosine similarity. The package never ranks or scores.
- A missing file, a wrong number of vectors, IDs that differ or repeat, vectors of different lengths or of more than 4,096 numbers, values that are missing or not finite, and all-zero vectors end the experiment as `INVALID_PACKAGE`. A job that fails is `UNDETERMINED`, as in v2, because nothing tells yet whether the package is to blame.
- Passages with the same vector tie exactly, and keep the order in which the evaluator gave them.
- An encoder package is built on the neural base image, without a network. It has an `encode.py` and may not have a `requirements.txt`: each package would otherwise bring several GB of its own.
- Encoder packages need Docker; the local backend cannot build them.

Why: exact search leaves no index settings to tune by accident, and ranking on the evaluator's side means that a package cannot claim a rank.
Trade-off: the package sees all of a fold's queries at once, next to the corpus, so in principle it could adapt to them. It has no labels to adapt with.
