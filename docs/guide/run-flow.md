# How a run works

```text
mlteam freeze     fixes the target, metric and split, once per data version
      |
mlteam run
      |
   detect         LLM: what do the columns suggest?
      |
   baseline       LLM: which AutoGluon settings suit this?
      |           (if it drops columns, the run waits for your approval)
   run            Docker: train AutoGluon and save a model package
      |
   evaluate       Docker: score the package on validation rows
      |
   cross_validate Docker: train and score once per fold and seed; record champion 1
      |
mlteam improve    (optional) rounds of proposals that try to beat the champion
      |
mlteam final-test (optional, needs your approval, once per data version)
```

## Before the run: freeze

`freeze` splits the rows 60% train, 20% validation, 20% test, and also makes cross-validation
folds. The files go in `evaluation/`; their hashes go in Postgres, so later changes are noticed.
The last step of a run trains and scores on the folds.

## The five steps

| Step | What happens | Code |
| --- | --- | --- |
| **detect** | The data detective gets the brief, target, metric, row count, and column names, types and missing counts. It returns a summary and findings | `_detect` in `graph.py`, prompt in `agents.py` |
| **baseline** | The baseline builder picks a preset, a time limit and columns to drop, with reasons, from what the settings allow | `_baseline` in `graph.py`, limits in `baseline.py` |
| **run** | A container with no network gets the training rows, read-only, trains AutoGluon and writes a package: `predict.py`, `requirements.txt` and the model. `mlteam` builds it into a Docker image | `autogluon_baseline/train.py`, `execution.py`, `packages.py` |
| **evaluate** | The evaluator runs that image, with no network, on validation rows without the target. It compares the predictions with the labels and saves the score | `evaluator.py`, `scoring.py` |
| **cross_validate** | For each fold and each of the first `MLTEAM_CV_SEEDS` frozen seeds (5 by default), trains on the other folds, then has the evaluator run the package with that model on the fold's rows. Saves probabilities and per-row losses | `cross_validation.py`, `noise.py` |

These agents never see values from the data. With `--package`, the run skips detect and baseline.

## The rounds of `mlteam improve`

```text
audit -> begin -> diagnose -> propose -> lead -> build -> score -> decide -> critique -> begin ...
```

| Step | What happens | Code |
| --- | --- | --- |
| **audit** | Once, before round 1. A script scores each column alone, and an agent says which are not known when a prediction is made. You are asked about each flagged column. If you approve any drop, a **rescore** step scores the champion again without those columns | `audit.py` |
| **diagnose** | Scripts find where the champion fails, and an agent names likely causes. Once per champion | `diagnostics.py`, `diagnostician.py` |
| **propose** | Two or three typed changes, after reading the digest of every campaign on the same data. Before the first ones, older losses without a cause are looked at once. Exact and near-repeats are refused, and so are ideas that an earlier campaign refuted unless the proposal says what is different | `proposer.py`, `digest.py`, `proposals.py` |
| **lead** | Asks you for the approvals that are missing, then picks from what the policy allows, or stops. The notebook also has the shadow rule's pick | `lead.py`, `policy.py`, `approvals.py` |
| **build** | The engineer writes the code and tries it on a sample, with up to `MLTEAM_BUILD_REPAIRS` repairs. Then the diff check flags what goes beyond the idea, and it trains either way | `engineer.py`, `diff_check.py` |
| **score** | The champion's folds with the first seed; the other seeds only if that gained | `cross_validation.py` |
| **decide** | The acceptance rule accepts, rejects or drops it. Only this makes a champion | `acceptance.py` |
| **critique** | The critic looks for leakage and other doubts. It is not told the ruling. After it, the notebook gets what became of the proposal's prediction and why it lost | `critic.py`, `slices.py`, `reflection.py` |

After the rounds, `mlteam final-test` trains the champion's code on every development row, also if the
champion is still the baseline. If the time limit cuts that training off, it is refused and the set stays
sealed. Once you approve, it scores that model on the sealed test set, on
every metric (`refit.py`, `scoring.py`). A retrieval run has its baseline scored next to its champion,
with one approval for both (`retrieval_final.py`). The set opens once for each data version, so name all the
runs that you want to compare in one command. You approve each, and they are scored together. A run
with an open question from the audit, or with an approved drop that is not rescored, stops them all.

`begin` asks the policy whether there is another round. The steps and where each can lead are in
`loop.py`. An idea whose code fails counts as untested, and the next round starts.

## What is passed between steps

One object, the **model spec** (`ModelSpec` in `spec.py`). Each step fills in its part. After each
step LangGraph saves it to Postgres; this is called a checkpoint.

## When something goes wrong

`mlteam ui --debug` shows a run's steps, agent calls, errors and logs as it goes.

| What | Result |
| --- | --- |
| `mlteam` is stopped or crashes | Repeat the same command. It continues after the last finished step and does not start the job twice |
| An agent's reply does not fit its schema | It is asked again, up to 3 tries in all. Then the run fails |
| Claude or OpenAI cannot be reached, or refuses the key | The command stops with an error. Fix it and repeat the command |
| A spend cap is reached | The run stops |
| The baseline drops columns | The run waits. Answer with `mlteam approve` or `mlteam reject`, then repeat the command |
| `mlteam improve` pauses | It says why: an approval, a fault to fix, or a failure to look at first (`--reviewed`) |
| A cross-validation fold fails | The command stops with an error. Repeat it: finished folds are kept |
| The job or the scoring fails | The run is marked failed, with a reason. Fix the cause and add `--retry` |

## Names worth knowing

- **Run key**: `titanic@a1b2c3d4/ag-0a1b2c3d4e5f/s42/full` is dataset, data version, hypothesis, seed and rung.
  The same key always means the same run. A file fetched with `mlteam data fetch` is
  named after its dataset, so `data/titanic/train.csv` gives `titanic`; any other is named after
  the file. Titanic runs from before this rule keep their `train@...` keys.
- **Run ID**: a UUID. It names the run's folder. Commands accept either name.
- **Attempt**: one try at a run. `--retry` adds one and starts again from the first step.
