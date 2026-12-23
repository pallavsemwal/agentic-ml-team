# Implementation tasks — Phase 0 and 1

Ticket IDs follow the implementation plan in the planning doc ("ML Agent Research and Planning"). Decisions: ADR 0004 (package contract v2), ADR 0007 (acceptance rule), ADR 0009 (job recovery).

## Phase 0: Foundations

- **T0.1 Foundations.** Repo skeleton and CI, `mlteam run` CLI, Postgres schema with Alembic, run key and idempotent submit, MLflow linked by run ID, `docker` worker backend with limits and read-only mounts, network policy (agent sandbox reaches only PyPI and the Hugging Face Hub, evaluator sandbox has no network), evaluator with frozen split and sealed test set behind an approval gate, spend caps. Gate: the evaluator scores a hand-built Titanic model and blocks any test-label access.

## Phase 1: Core loop

- **T1.1 Supervisor graph.** LangGraph supervisor with Postgres checkpointer, fixed edges detect → baseline → diagnose → propose → run → evaluate → critique, and one tool registry that refuses approve and final-test.
- **T1.2 Job ledger.** Logical jobs (experiment, fold, seed) with one authoritative result, attempts as rows, fencing tokens on every protected write, reservations released only on a known terminal state (ADR 0009).
- **T1.3 Reconciliation.** UNKNOWN attempts reconciled with the backend before any retry. Heartbeat is the supervisor's last successful status read.
- **T1.4 Package contract v2.** One image per experiment, fold and seed artifacts mounted read-only, per-row probabilities out, contract checks that end in `INVALID_PACKAGE` (ADR 0004).
- **T1.5 Grouped CV and paired seeds.** Frozen grouped K-fold manifest and S paired seeds per experiment (defaults 5 × 5, config).
- **T1.6 Acceptance rule.** Paired gain, row plus seed noise SE, threshold from the false-accept budget and proposal cap, `min_gain` and guard limits from measured baseline noise, log loss default and swappable, accuracy guard; all values in config (ADR 0007).
- **T1.7 Outcome statuses.** `REJECTED`, `IMPLEMENTATION_FAILED`, `INVALID_PACKAGE`, `INFRASTRUCTURE_FAILED`, `EVALUATION_FAILED`, recorded in Postgres and the lab notebook.
- **T1.8 Data detective.** Script library (duplicates, leaky columns, missing values, groups, time order) and recommended split; code-writing fallback for unusual data, logged.
- **T1.9 Baseline builder.** AutoGluon with a time limit; writes a runnable project and a v2 model package, scored across folds and seeds.
- **T1.10 Approval gate.** The graph pauses, notifies and resumes.
- **T1.11 Agent tools.** Lab notebook write and search tool; coding-loop harness with sandbox file and exec tools and a turn limit; node output schemas with validation and two retries.
- **T1.12 Docs.** ADRs, glossary and this list brought in line with decisions D-001 to D-006.
- **T1.13 Phase 1 gate.** Titanic, Ames and Adult baselines reproduce within the rerun tolerance on a fresh rerun.
