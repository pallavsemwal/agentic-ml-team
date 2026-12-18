# Implementation tasks — Phase 0 and 1

## Phase 0: Foundations
1. Repo skeleton: Python package, `uv` lockfile, pre-commit, CI running tests.
2. CLI (`mlteam run --data --brief --refs --budget`): parses inputs, creates a run directory and local Git branch.
3. Postgres schema: `runs` (UUID, run key unique, attempt, status, cost), `proposals`, `decisions`, `notebook_entries` (typed, full-text index). Migrations with Alembic.
4. Run key builder and idempotent submit: look up key before creating a run.
5. MLflow tracking server (local), linked to Postgres by run ID.
6. Worker interface with `docker` backend: submit, status, logs, cancel, resource limits, read-only data mount.
7. Network policy: agent sandbox allowlist (PyPI, Hugging Face Hub); evaluator sandbox with no network.
8. Model package contract: base Dockerfile, `predict --input --output` Parquet spec, build step.
9. Evaluator: frozen split manifest, metric registry, sealed test set store, validation scoring of a model package, one-shot test scoring behind an approval gate.
10. Spend cap enforcement: per-run and monthly counters, kill on breach.
11. Gate test: evaluator scores a hand-built Titanic model and blocks any test-label access.

## Phase 1: Core loop
12. LangGraph supervisor with Postgres checkpointer; shared state holds spec and notebook pointer.
13. Model spec schema (Problem, Data, Preprocessing, Model, Evaluation, Evidence) as a validated object.
14. Data detective node: script library with options (duplicates, leaky columns, missing values, groups, time order), recommended split; code-writing fallback for unusual data, logged.
15. Baseline builder node: AutoGluon tool with time limit; writes a runnable project and model package.
16. Approval gate mechanism in the graph (pause, notify, resume).
17. Notebook query tool for agents.
17a. Node output schemas (DataReport, BaselineResult, Proposal, CriticVerdict) with validation and two retries.
17b. Coding-loop harness for coding nodes: sandbox file and exec tools, turn limit.
18. Gate test: Titanic, Ames and Adult baselines reproduce within 1% on a fresh rerun.
