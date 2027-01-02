# Glossary — Agentic ML Team

**Run** — One execution of one hypothesis on one dataset version, at one seed and one ladder rung. Identified by a run key.

**Run key** — The natural key of a run: `dataset@version_hash / hypothesis_id / seed / rung`, e.g. `titanic@a1b2c3d4/h007/s42/full`. Unique in Postgres; a resumed graph looks it up before submitting. The attempt number is not part of the key: retries are attempt rows under a logical job (ADR 0009).

**Logical job** — The unit of work: (experiment, fold, seed). Postgres allows it at most one authoritative result, however many attempts it takes (ADR 0009).

**Experiment** — One proposal (or the baseline) evaluated as one model package image across all folds and seeds. It records its lineage: parent, data, fold and test-split hashes, config hash, code commit and image digest.

**Attempt** — One try at a logical job, stored as its own row with state, submission ID, backend ID and cost. A retry adds an attempt. Only the current eligible attempt may commit a result; late outputs are kept for audit. States: queued, running, unknown, finished, failed, lost.

**Fencing token** — A number on the run's lease that goes up by one on every takeover. Every protected write (attempt state, results, spend, the spec) carries it, and Postgres refuses a write with an old one, so a stale supervisor cannot write.

**UNKNOWN** — An attempt whose heartbeat is older than the lease expiry: contact is lost, not the job. It is reconciled with the backend before any retry; if the backend cannot answer, the run pauses for Pallav.

**Heartbeat** — The supervisor's last successful status read of the job, stamped with Postgres time. Jobs never write to Postgres.

**Statuses** — How an experiment ends when it does not pass (planning doc 8.3). Only a valid evaluation can be `REJECTED`, so the notebook never records a broken implementation as a rejected hypothesis. None of these changes the champion.
- `REJECTED` — a valid evaluation that fails the acceptance rule.
- `IMPLEMENTATION_FAILED` — the agent's code could not be built or run within its repair limit.
- `INVALID_PACKAGE` — the model package broke its output contract, or a training job left no regular package folder (a link is never followed).
- `INFRASTRUCTURE_FAILED` — a backend, sandbox or network fault; it advances no agent-failure or no-progress counter.
- `EVALUATION_FAILED` — the evaluator or the data failed, not the candidate; the run pauses.
- `UNDETERMINED` — a scoring failure whose cause the evidence cannot settle; the run pauses for review and no agent failure is charged.

**Run ID** — Opaque UUID primary key for a run row. Used in MLflow and object storage paths.

**Rung** — A step of the run ladder: `batch` (one batch), `short`, `full`. Part of the run key, so a short and a full run are separate runs.

**Model hand-off** — What an agent gives the evaluator: the location of a model package. The evaluator runs it in its own sandbox; agents never submit predictions.

**Source of truth** — Postgres owns runs, proposals and decisions (and the lab notebook). MLflow holds only metrics and artifacts.

**Model package** — One Docker image per experiment, built from the run's pinned environment (contract v2, ADR 0004). The evaluator runs it once per logical job, with that fold and seed's artifacts mounted read-only. `predict` writes `mlteam_row_id` and one probability per class, and the evaluator computes every metric from them.

**Hand-built package** — A model package the user wrote, given with `mlteam run --package`. The run skips the agents and its job leaves those files as its package, which is built and scored like any other. The run key's hypothesis is `hand-` plus a hash of the files. The phase 0 gate uses one for Titanic.

**Worker backend** — An implementation of the worker interface. `docker` (the default), `modal` (only for neural training jobs; ADR 0014), `runpod` (planned) and `local` (plain processes without a sandbox, for development only; ADR 0011).

**Agent sandbox** — Where agent-written code runs. Network allowed only to PyPI and the Hugging Face Hub.

**Evaluator sandbox** — Where the evaluator runs a model package. No network.

**Lab notebook** — Typed rows in Postgres (`hypothesis`, `result`, `decision`), each on one experiment, with the statuses above and full-text search. Agents read it through fixed queries over views that leave out private notes, such as raw evaluator errors.

**Compact view** — The notebook in short: one entry per experiment with its hypothesis, proposal type, status, key result and reason (planning doc 9.1). A failed implementation reads as untested.

**Dataset's notebook** — The lab notebook entries of every campaign on the same data, which the data's hash decides and not its name. The proposer and the lead read a digest of it before each pick; the critic does not. No agent sees the notebook of another dataset (`campaigns.py`, `digest.py`).

**General lessons** — A short list on how to do research, such as changing one thing at a time. The proposer gets it on every task. It names nothing of a task, and only a person changes it (`lessons.py`).

**Recipe card** — A page of known good settings and pitfalls for one family of models, each line with an ID and a source. The proposer gets it and cites its lines. Only a person changes it (`recipes/`).

**Diff check** — Compares a candidate's code with the code that the ML engineer started from, before it trains, and flags what the idea does not need. It is recorded and stops nothing (`diff_check.py`).

**Cause** — Why a try lost: `idea`, `recipe` (training settings), `harness` (a fault, or a change beyond the idea), `compute`, `measurement` or `unknown`. Plain code settles it where the records do; otherwise it is the diagnostician's guess. A loss that no one looked at is `unknown`, until the next campaign on the data does so before its first proposals (`reflection.py`).

**Status of an idea** — `supported` (accepted), `refuted` (it lost because of the idea), `confounded` (it lost for another cause, or an unknown one) or `untested`. Only a refuted idea needs a reason to come back; one whose build failed needs a new method (see Refusal).

**Slice** — A fixed group of development queries, such as the longest, with its size and average scores. A proposal for an embedding model names one and predicts whether it goes up or down, and code checks that after scoring (`slices.py`).

**Proposal** — One change to the champion, as data that code can check: a hypothesis, the change, a competing explanation and a way to disprove it. Its approvals, effective configuration and fingerprint are worked out in code. Numbered P1, P2 and so on within a run.

**Proposer** — The agent that turns the diagnosis into two or three proposals (config), each aimed at a finding. It sees aggregates, the compact notebook and every earlier proposal with what came of it, never rows. It also gets a short list of the ideas already tried or queued. Repeats are refused by code, not by the proposer.

**Competing explanation** — What else could explain a proposal's gain. Its kind is a leak, luck or something else, and only a possible leak counts as still open for the lead's shadow rule: the acceptance rule deals with luck.

**Candidate** — A proposal built into code and a model package by the ML engineer, starting from the champion's code. It is a new experiment, ready to be cross-validated.

**Build** — One try at a candidate's code: it trains on a small sample of the training rows, and its package predicts other rows of the sample. Nothing is scored. Code that fails is repaired, up to a limit (config); after that the experiment is `IMPLEMENTATION_FAILED`. The code, its diff and what went wrong are kept in Postgres.

**Try** — In a retrieval campaign, a proposal scored with the first seed only and flagged above, within or below the bar. It is dropped only if it is below. Otherwise it is alive: `evaluated`, and judged by no rule (ADR 0007).

**Nomination** — The lead's choice to put a live try before the acceptance rule. The try is trained again from scratch with fresh seeds, on every fold, and only those fits count.

**Fingerprint** — A hash of a proposal's parent, type, change in normal form and effective configuration (planning doc 7.2). An equal one is an exact repeat. A change given only in words has none; it can only be a near-repeat.

**Near-repeat** — The idea of an earlier proposal with another number (a feature's bins, a time limit within 10%) or in other words (nearly the same words, or the same named technique, such as calibration, for the same columns). Code compares it with what was tried or is queued for the same champion, and with changes in words that were accepted (`near_repeats.py`). A change in words gives its columns in a field of its own, as a column's name can be an everyday word; the very same words are a repeat whatever columns it gives.

**Refusal** — A proposal turned down because it repeats an earlier one of the run, exactly or nearly. The notebook names the earlier one. It is not evaluated and uses no proposal slot. 3 in a row end the round without progress; 10 in all end the campaign (config). An idea that an earlier campaign on the same data refuted is refused too, unless the proposal says what is different this time. A confounded idea may be proposed again, and so may one whose experiment failed for technical reasons. The exception is a failed build, in campaigns that began with this rule: on the same champion, the idea returns only with a method that differs from the recorded failure, and not at all if a second check confirmed that the champion does it already.

**Approval gate** — A step that pauses for the user: a full GPU run, dropping a column, changing the split, opening the test set. An approval covers one exact action, known by a hash; if anything in it changes, the user is asked again.

**Budget request** — A run's one request for more budget, for a proposal it cannot afford, backed by a cheaper experiment. It expires after 24 hours (config), which counts as a no.

**Top-up** — The amount of an approved budget request. It is added once, to that run only, and counts towards the monthly cap.

**Sealed test set** — The test rows and labels set aside when data is frozen. Opened once per dataset version, after approval. Labels are never given to a run or a model package.

**Opening (of the test set)** — The one time that a dataset version's sealed test set is scored: `mlteam final-test` with a fixed list of runs, all or none. Each run on the list needs an approval that covers the whole list. A champion gets the frozen metric, log loss, Brier score and accuracy, and the losses of each row. Postgres refuses any test score after that.

**Decision** — A request for approval or more budget, and the user's answer: who, what and when. Kept in Postgres.

**Accepted change** — A proposal that passes the acceptance rule (ADR 0007): over grouped 5-fold CV × 5 paired seeds, `t = mean gain / SE` is above `accept_t` (SE from row noise plus seed noise), the mean gain is at least `min_gain`, and no guard fails. `accept_t` comes from the run's false-accept budget and the proposal cap. `min_gain` and the guard hard limits are 3 times the seed noise of the dataset's baseline, or of the champion without its leaking columns, over at least 5 seeds, unless set by hand. They are fixed when round 1 begins. Every number is a config value.

**Primary metric** — The per-row score the acceptance rule tests. Log loss by default, swappable in config to any per-row score, such as Brier.

**Metric plugin** — A score that the gate can use: its name, whether higher or lower is better, the unit it has a loss for (row, query or fold), and the function that gives those losses. The gate compares losses, so lower is always better there.

**Guard metric** — A metric that must not get significantly worse (its t below `-guard_t`) or worse by more than its hard limit. Accuracy by default, plus at most 2 more.

**False-accept budget** — `family_alpha`: the run's allowed chance of accepting at least one change that is only noise (default 0.05). Split across `max_proposals` (default 10), it gives `accept_t` (2.58).

**Champion** — The last accepted experiment. A rejected or failed experiment never changes it. The baseline is champion 1. For the final test, the champion trains once more on every development row.

**Rerun tolerance** — A fresh rerun must match the recorded score within 1% relative.

**Spend cap** — $10 per run and $150 per month during the prototype, enforced outside the model. Unresolved reservations count against both until reconciled: they leave less for new work, but do not stop a job that runs.

**Script-first node** — A node that runs a library of predetermined scripts with options (profiling, error slicing) and has the LLM read the output. If the data does not fit any script, it may fall back to writing code in the agent sandbox, and the fallback is logged in the lab notebook. Data detective and diagnostician are script-first.

**Coding node** — A node that writes code in the agent sandbox as a tool loop with a turn limit. Baseline builder and ML engineer. Until the agent sandbox exists (#13), the ML engineer hands back whole files, which run as a job without a network, and gets the error back.

**Node output** — A validated schema (e.g. `DataReport`, `Proposal`, `CriticReply`). Two retries on invalid output, then the run is marked failed.

**Fixed edges** — Graph order is fixed: detect → baseline → diagnose → propose → run → evaluate → critique. The lead chooses only which proposal runs and when to stop.

**Lead** — The agent that picks which allowed proposal runs next, or stops the campaign early. The policy makes the allowed list and checks the pick; the lead reads blocked proposals but cannot run one.

**Shadow rule** — A fixed rule that picks beside the lead: proposals that target a failure the diagnostician named, then those with no open competing explanation, then the cheapest. Cost breaks ties at each step. Its pick never runs; the lab notebook records both picks and whether they differ (planning doc 5.1b).

**Critic** — Runs after scoring, not before the run. It reviews the proposal, code diff, evaluation method, criteria, scores and guard measurements, and may flag concerns for review. It answers a fixed list of leakage questions, and every concern quotes the evidence. The deterministic acceptance rule decides.

**Leakage audit** — Runs once per campaign, before round 1. A script scores each column alone, and the leakage auditor, an agent, says whether each is known when a prediction is made. Each flagged column goes to the approval gate; only the user drops one. The final test refuses a run until every flagged column has an answer and the champion was scored again without the dropped ones.

**Solo share** — How much of the baseline's gain over a constant prediction one column reaches by itself. At `MLTEAM_AUDIT_SOLO_SHARE` or more, the leakage audit flags it.

**Critic context** — The critic starts fresh with only the evidence. It never sees the initial verdict, the lead's reasoning, other proposals or historical memory (planning doc 9.2).
