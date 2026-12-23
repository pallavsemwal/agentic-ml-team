# Glossary — Agentic ML Team

**Run** — One execution of one hypothesis on one dataset version, at one seed and one ladder rung. Identified by a run key.

**Run key** — The natural key of a run: `dataset@version_hash / hypothesis_id / seed / rung`, e.g. `titanic@a1b2c3d4/h007/s42/full`. Unique in Postgres; a resumed graph looks it up before submitting. Retries of the same run share the key and carry an attempt number.

**Logical job** — The unit of evaluation work: (experiment, fold, seed). It has exactly one authoritative result in Postgres, however many attempts it takes (ADR 0009).

**Attempt** — One try at a logical job, stored as its own row with backend job ID, status and fencing token. A retry adds an attempt and never overwrites one.

**Fencing token** — A strictly increasing number taken when an attempt starts. Every protected write carries it and is refused if a newer token exists, so a stale writer cannot overwrite newer state.

**UNKNOWN** — The state of an attempt whose fate the supervisor cannot tell. It must be reconciled with the backend before any retry.

**Heartbeat** — The supervisor's last successful status read of a job from the backend. It is not a signal sent by the job.

**Statuses** — How an experiment or attempt ends, besides acceptance:
- `REJECTED` — scored correctly, but failed the acceptance rule.
- `IMPLEMENTATION_FAILED` — the agent's code did not run or train (errors, turn limit hit).
- `INVALID_PACKAGE` — the image broke the package contract (wrong output shape, missing rows, bad probabilities).
- `INFRASTRUCTURE_FAILED` — the worker backend or environment failed, through no fault of the candidate.
- `EVALUATION_FAILED` — the evaluator itself could not score a valid package.

**Run ID** — Opaque UUID primary key for a run row. Used in MLflow and object storage paths.

**Rung** — A step of the run ladder: `batch` (one batch), `short`, `full`. Part of the run key, so a short and a full run are separate runs.

**Model hand-off** — What an agent gives the evaluator: the location of a model package. The evaluator runs it in its own sandbox; agents never submit predictions.

**Source of truth** — Postgres owns runs, proposals and decisions (and the lab notebook). MLflow holds only metrics and artifacts.

**Model package** — One Docker image per experiment, built from the run's pinned environment (contract v2, ADR 0004). The evaluator runs it once per (fold, seed) job with that job's fold and seed artifacts mounted read-only. It writes per-row class probabilities as Parquet, and the evaluator computes every metric from them.

**Worker backend** — An implementation of the worker interface. `docker` (local development) and `runpod` (first cloud backend).

**Agent sandbox** — Where agent-written code runs. Network allowed only to PyPI and the Hugging Face Hub.

**Evaluator sandbox** — Where the evaluator runs a model package. No network.

**Lab notebook** — Typed rows in Postgres (`hypothesis`, `result`, `decision`) with full-text search. Agents read it through a query tool, never loaded whole into a prompt.

**Approval gate** — A step that pauses for the user: a full GPU run, dropping a column, changing the split, opening the test set.

**Sealed test set** — The test rows and labels set aside when data is frozen. Scored once per dataset version, after approval. Labels are never given to a run or a model package.

**Decision** — A request for approval and the user's answer: who, what and when. Kept in Postgres.

**Accepted change** — A candidate that passes the acceptance rule (ADR 0007): grouped 5-fold CV × 5 paired seeds, mean paired gain beating a threshold times its standard error (row plus seed noise), at least `min_gain`, and no guard metric worse than its limit. The threshold comes from the run's false-accept budget and proposal cap. `min_gain` and the guard limits are set from measured baseline noise. Every number is a config value.

**Primary metric** — The metric the acceptance rule tests. Log loss by default, swappable per task in config.

**Guard metric** — A metric that must not get worse by more than its guard limit for a change to be accepted. Accuracy by default.

**False-accept budget** — The run's allowed chance of accepting at least one change that is only noise. It is divided across the proposal cap to set each test's threshold.

**Rerun tolerance** — A fresh rerun must match the recorded score within 1% relative.

**Spend cap** — $10 per run and $150 per month during the prototype, enforced outside the model.

**Script-first node** — A node that runs a library of predetermined scripts with options (profiling, error slicing) and has the LLM read the output. If the data does not fit any script, it may fall back to writing code in the agent sandbox, and the fallback is logged in the lab notebook. Data detective and diagnostician are script-first.

**Coding node** — A node that writes code in the agent sandbox as a tool loop with a turn limit. Baseline builder and ML engineer.

**Node output** — A validated schema (e.g. `DataReport`, `Proposal`, `CriticVerdict`). Two retries on invalid output, then the run is marked failed.

**Fixed edges** — Graph order is fixed: detect → baseline → diagnose → propose → run → evaluate → critique. The lead chooses only which proposal runs and when to stop.

**Critic** — Runs after scoring, not before the run. It reviews the evaluator's scores and the evidence, and rules on the result: accept, revise or stop.

**Critic context** — The critic starts fresh with only the evidence (spec, diffs, scores, logs), never the proposer's reasoning.
