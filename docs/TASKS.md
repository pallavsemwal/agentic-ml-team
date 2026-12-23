# Implementation tasks — Phase 0 and 1

Spec: #2. Ticket IDs are those of the implementation plan; decisions are in the planning doc ("ML Agent Research and Planning", D-001 to D-006). Pick a ticket whose blockers are all closed.

Already done under phase 0: #3 run records, #4 Docker worker, #5 MLflow, #6 evaluator, #7 sealed test set, #8 spend caps, #10 supervisor graph.

## Phase 0: Foundations

| Plan | Issue | Title | Blocked by |
|---|---|---|---|
| T0.0 | #30 | `mlteam data fetch` downloads a Kaggle competition's data and records its version | — |
| T0.1 | #9 | Phase 0 gate: score a hand-built Titanic model and block test-label access | #30 |

## Phase 1: Core loop

| Plan | Issue | Title | Blocked by |
|---|---|---|---|
| T1.1 | #31 | `mlteam run` records its work as an experiment, logical jobs and attempts | #9 |
| T1.2 | #32 | A lease with a fencing token decides which command drives a run | #31 |
| T1.3 | #33 | Jobs go through backend interface v2, tested against a fake backend that misbehaves | #31 |
| T1.4 | #34 | Freezing data splits the development rows into grouped folds | #9 |
| T1.5 | #35 | Model packages give per-row probabilities and are scored per fold and seed | #33, #34 |
| T1.6 | #36 | Agents see evaluation errors only as a category and a safe message | #35 |
| T1.7 | #13 | Coding nodes run code in the agent sandbox with a turn limit | #33 |
| T1.8 | #14 | The agent sandbox can reach only PyPI and the Hugging Face Hub | #13 |
| T1.9 | #11 | The data detective reports data problems and chooses the fold grouping | #34, #13 |
| T1.10 | #16 | The baseline builder produces a runnable AutoGluon project and a scored model package | #35, #14, #11 |
| T1.11 | #37 | The baseline is scored as an experiment with noise estimates and becomes champion 1 | #16 |
| T1.12 | #38 | The ADRs, glossary and task list match decisions D-001 to D-006 | #37 |
| T1.13 | #18 | Phase 1 gate: a cross-validated Titanic baseline reproduces within the rerun tolerance | #37 |

## Later phases

Phases 2 to 5 (the loop, recovery and failure paths, node context and tool boundaries, the cloud backend) are in spec #29. Their tickets are written once phase 1 is done. #12 (lab notebook) and #17 (approval gate pause and resume) moved there.
