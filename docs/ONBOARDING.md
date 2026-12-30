# Onboarding: how the code works today

About 10 minutes. This describes what is built now, not the full plan (that is the
[design doc](Agentic_ML_Team_Design_Doc.md)). Setup is in the [README](../README.md), and terms
are in the [glossary](GLOSSARY.md).

## The short version

You give `mlteam` a table and a one-line brief. Two AI agents look at it, a Docker container
builds a model from their choice, and separate code scores that model. Postgres remembers
everything, so a stopped run can continue.

The agents are still minimal. They see column names, types and missing-value counts, never values
from the data. They choose settings for AutoGluon, which trains the model; they write no code yet.

## One run, step by step

First, once per dataset, `mlteam freeze` fixes the target, the metric and the split: 60% train,
20% validation, 20% test. The test part is sealed. Then `mlteam run` does this:

| Step | What happens | Calls an AI model? |
| --- | --- | --- |
| start | Looks up the run key. An existing run is continued, not duplicated | no |
| 1. detect | The data detective gets the column list and replies with a summary and findings | yes |
| 2. baseline | The baseline builder gets that summary and picks AutoGluon's preset, time limit and columns to drop, with reasons | yes |
| 3. run | A Docker container with no network trains AutoGluon and writes a model package (`predict.py` and the model). It is built into an image | no |
| 4. evaluate | The evaluator runs the image on the validation rows, without their labels, and computes the score itself | no |

A few rules hold throughout:

- **Each step is saved when it finishes.** If anything stops the command, repeat the same command
  and it continues after the last finished step.
- **Replies are checked.** A reply that does not fit the expected form is asked for again, twice
  at most. Then the run fails with the reason.
- **Every AI call is priced** and added to the run's cost before its reply is used. The run stops
  once its cost reaches its cap.
- **The test set stays shut** until you approve `mlteam final-test`. It is opened once, ever, for the
  runs that you name together.

The run key names a run: `titanic@7d118fef/ag-0a1b2c3d4e5f/s42/full` is the dataset and its hash, the
hypothesis (`ag-...` is the AutoGluon baseline and a hash of its allowed settings), the seed, and the size of the run.

## What each module does

All in `src/agentic_ml_team/`. To follow one run, read `cli.py` (`run`), then `graph.py`, then
`agents.py`.

**Running the steps**

| Module | Job |
| --- | --- |
| `cli.py` | Every `mlteam` command |
| `config.py` | Settings from `.env` |
| `runs.py`, `run_key.py` | Start, find or retry a run; build its key |
| `graph.py` | The four steps, in order, with saving and resuming |
| `workspace.py` | The run's folder, a small Git repo |

**The agents**

| Module | Job |
| --- | --- |
| `agents.py` | The prompts |
| `baseline.py` | What the baseline builder may choose, and the training job's files (`autogluon_baseline/`) |
| `spec.py` | The model spec that steps pass along, and the form each reply must fit |
| `llm.py` | Asks, checks, retries and charges for each call |
| `providers.py` | The Claude and OpenAI clients |
| `models.py` | Model names and prices |
| `tools.py` | The list of tools agents may use. Not used in a run yet |

**Running code safely**

| Module | Job |
| --- | --- |
| `execution.py` | Submits the job, follows it, records how it ended |
| `worker.py` | Runs jobs in Docker |
| `packages.py` | Builds a model package into an image |
| `network.py`, `gateway.py` | Which hosts a sandbox may reach, and the proxy that enforces it |
| `untrusted.py` | Reads files written by code we do not trust |

**Scoring and data**

| Module | Job |
| --- | --- |
| `kaggle_data.py` | Downloads Kaggle data |
| `uci_data.py` | Downloads Adult Income and Bank Marketing from UCI |
| `splits.py`, `frozen.py` | Makes the splits and folds; checks they have not changed |
| `scoring.py` | Freezes the rules and records scores |
| `evaluator.py`, `metrics.py` | Runs the package and computes the metric |
| `approvals.py` | Requests for your approval, and your answers |

**Records**

| Module | Job |
| --- | --- |
| `store.py` | The Postgres tables |
| `schema.py` | Checks that the database is at the newest migration, before a command or the page uses it |
| `jobs.py` | Experiments, jobs, attempts, results and money set aside |
| `spend.py` | Costs and caps |
| `tracking.py` | Copies results to MLflow |

`errors.py` holds the base for errors shown as a plain message.

## Where results live in Postgres

| Table | What it answers |
| --- | --- |
| `runs` | Which runs exist, their status, cost and package |
| `experiments` | What the run tested and how it ended |
| `logical_jobs`, `attempts` | The work to do, and each try at it |
| `trainings` | The settings an attempt trained with, why, and its train time |
| `results` | The package an attempt left |
| `scores` | Validation and test scores |
| `test_openings` | Which data had its one test-set opening |
| `costs` | Spend per attempt and month, AI calls (`llm`) apart from compute |
| `reservations` | Money set aside while a job runs |
| `evaluation_rules` | The frozen target, metric and split hashes |
| `decisions` | Approvals you were asked for, and your answers |
| `mlteam_graph.*` | The saved steps, including what the agents replied |

Not in Postgres: `runs/<run ID>/` holds logs and job output, `evaluation/` holds the split files
(private: it includes test labels), and MLflow holds a copy of the metrics.

## Watch a run yourself

Run these in PowerShell from the main checkout, with Docker Desktop open. Start the services,
then the run:

```powershell
docker compose up -d --wait
uv run mlteam run --data data/titanic/train.csv --brief "Predict survival" --budget 1
```

In a second terminal, using the run key or run ID the first one printed:

```powershell
uv run mlteam status <run>     # status, outcome, cost and score
uv run mlteam logs <run>       # what the Docker job printed; no agent replies here
docker ps                      # the job's container, while step 3 or 4 is running
```

List recent runs, or their scores:

```powershell
docker compose exec postgres psql -U mlteam -d mlteam -c "select run_key, status, cost_usd, created_at from runs order by created_at desc limit 10"
docker compose exec postgres psql -U mlteam -d mlteam -c "select r.run_key, s.split, s.metric, s.value from scores s join runs r on r.id = s.run_id"
```

MLflow's page is at http://127.0.0.1:5001.

## Read the agents' replies

There is no `mlteam` command for this yet. This prints what is saved: the reply each agent's step
accepted. A reply that was refused and asked for again is not kept, nor is the exact prompt; the
prompts are built in `agents.py` from the facts shown here. It only reads. Change the run key on
the first line:

```powershell
@'
RUN = "titanic@7d118fef/ag-0a1b2c3d4e5f/s42/full"

import json
from sqlalchemy.orm import Session
from agentic_ml_team import graph
from agentic_ml_team.config import load_settings
from agentic_ml_team.store import connect, find_run

url = load_settings().database_url.get_secret_value()
with Session(connect(url)) as session:
    run = find_run(session, RUN)
with graph._checkpointer(url) as saver:
    saved = saver.get(graph._config(run))
spec = saved["channel_values"]["spec"]
print("GIVEN TO THE DETECTIVE:", json.dumps([spec["problem"], spec["data"]["columns"]], indent=2))
print("DETECTIVE SAID:", spec["data"]["summary"])
for finding in spec["data"]["findings"]:
    print(" -", finding["what"], "| evidence:", finding["evidence"])
print("BUILDER CHOSE:", spec["model"])
for source in spec["evidence"]["sources"]:
    print(" -", source["source"], ":", source["claim"])
'@ | uv run python -
```

Run it while a run is going and you see the steps finished so far; unfinished ones show `None`.

## If something goes wrong

| Message or sign | What to do |
| --- | --- |
| `ANTHROPIC_API_KEY is not set` | Add the key to `.env`, or set both agents to OpenAI models |
| `without a price` | Add the model to `MLTEAM_MODEL_PRICES` in `.env` |
| `cannot connect to Postgres` | Open Docker Desktop, then `docker compose up -d --wait` |
| `schema is out of date` | Back up, then `uv run alembic upgrade head` |
| `a migration that this code does not have` | Your code is older than the database: `git pull`, then `uv sync`. Do not downgrade the database |
| A run stays `created` or `running` | Repeat its command; it continues where it stopped |
| A run is `failed` | Read `mlteam logs`, then repeat the command with `--retry` |
