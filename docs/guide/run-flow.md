# How a run works

```text
mlteam freeze     fixes the target, metric and split, once per data version
      |
mlteam run
      |
   detect         LLM: what do the columns suggest?
      |
   baseline       LLM: which AutoGluon settings suit this?
      |
   run            Docker: train AutoGluon and save a model package
      |
   evaluate       Docker: score the package on validation rows
      |
mlteam final-test (optional, needs your approval, once per data version)
```

## Before the run: freeze

`freeze` splits the rows 60% train, 20% validation, 20% test, and also makes cross-validation
folds. The files go in `evaluation/`; their hashes go in Postgres, so later changes are noticed.
Folds are made and checked, but scoring does not use them yet.

## The four steps

| Step | What happens | Code |
| --- | --- | --- |
| **detect** | The data detective gets the brief, target, metric, row count, and column names, types and missing counts. It returns a summary and findings | `_detect` in `graph.py`, prompt in `agents.py` |
| **baseline** | The baseline builder picks a preset, a time limit and columns to drop, with reasons, from what the settings allow | `_baseline` in `graph.py`, limits in `baseline.py` |
| **run** | A container with no network gets the training rows, read-only, trains AutoGluon and writes a package: `predict.py`, `requirements.txt` and the model. `mlteam` builds it into a Docker image | `autogluon_baseline/train.py`, `execution.py`, `packages.py` |
| **evaluate** | The evaluator runs that image, with no network, on validation rows without the target. It compares the predictions with the labels and saves the score | `evaluator.py`, `scoring.py` |

The agents never see values from the data. With `--package`, the run skips detect and baseline.

## What is passed between steps

One object, the **model spec** (`ModelSpec` in `spec.py`). Each step fills in its part. After each
step LangGraph saves it to Postgres; this is called a checkpoint.

## When something goes wrong

`mlteam ui` shows a run's steps, agent calls, errors and logs as it goes.

| What | Result |
| --- | --- |
| `mlteam` is stopped or crashes | Repeat the same command. It continues after the last finished step and does not start the job twice |
| An agent's reply does not fit its schema | It is asked again, up to 3 tries in all. Then the run fails |
| Claude or OpenAI cannot be reached, or refuses the key | The command stops with an error. Fix it and repeat the command |
| A spend cap is reached | The run stops |
| The job or the scoring fails | The run is marked failed, with a reason. Fix the cause and add `--retry` |

## Names worth knowing

- **Run key**: `titanic@a1b2c3d4/ag-0a1b2c3d4e5f/s42/full` is dataset, data version, hypothesis, seed and rung.
  The same key always means the same run. A file fetched with `mlteam data fetch` is
  named after its dataset, so `data/titanic/train.csv` gives `titanic`; any other is named after
  the file. Titanic runs from before this rule keep their `train@...` keys.
- **Run ID**: a UUID. It names the run's folder. Commands accept either name.
- **Attempt**: one try at a run. `--retry` adds one and starts again from the first step.
