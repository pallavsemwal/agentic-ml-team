# Reading results

## The quick way

```sh
uv run mlteam status <run>    # status, outcome, cost, settings and why, train time, score
uv run mlteam logs <run>      # what the job's container printed
uv run mlteam noise <run>     # log loss and Brier side by side, with their noise
uv run mlteam diagnose <run> --data <file>   # where the champion fails, in aggregates
```

`<run>` is the run key or run ID that `mlteam run` prints. The logs are the container's, not the
agents' replies; [those are below](#what-did-the-agents-say). Metrics and artifacts are also in
MLflow, at http://127.0.0.1:5001.

## Where things are

| What | Where |
| --- | --- |
| Status, scores, costs, approvals | Postgres |
| What the agents said | Postgres, schema `mlteam_graph` |
| Job output and generated `predict.py` | `runs/<run ID>/outputs/attempt-<n>/` |
| Job logs | `runs/<run ID>/logs/attempt-<n>.log`, and `cv-f<fold>-s<seed>-a<attempt>-<start of the attempt's ID>.log` for each fold (from 0) |
| Splits, folds and the sealed test set | `evaluation/<data hash>/`. Has the labels: keep it private and never show it to an agent |

## What did the agents say?

Postgres keeps the replies inside LangGraph's checkpoints, in a binary format, so plain SQL cannot
show them. Save this as `runs/show_replies.py` (Git ignores that folder). It only reads:

```python
import json
import sys

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from sqlalchemy import make_url

from agentic_ml_team.config import load_settings

run_id, attempt = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "1"
url = make_url(load_settings().database_url.get_secret_value())
with psycopg.connect(
    url.set(drivername="postgresql").render_as_string(hide_password=False),
    autocommit=True,
    row_factory=dict_row,
    options="-c search_path=mlteam_graph",
) as connection:
    config = {"configurable": {"thread_id": f"{run_id}/attempt-{attempt}"}}
    saved = PostgresSaver(connection).get_tuple(config)
spec = saved.checkpoint["channel_values"].get("spec") if saved else None
print(json.dumps(spec, indent=2) if spec else "Nothing saved for that run ID and attempt")
```

Run it from the repo root with the run **ID**, not the key, and the attempt number if it is not 1:

```sh
uv run python runs/show_replies.py <run ID> 1
```

| Look at | For |
| --- | --- |
| `data.summary`, `data.findings` | What the data detective reported |
| `model.training` | What the baseline builder chose. For a constant baseline: `model.strategy` and `model.prediction` |
| `evidence.sources` | The baseline builder's reason |

Only accepted replies are saved. If every try was invalid, the last problem is in the run's status
reason, which `mlteam status` shows.

## Looking in Postgres

```sh
docker compose exec postgres psql -U mlteam -d mlteam
```

Use your own names if you changed `POSTGRES_USER` or `POSTGRES_DB`. Only read; let `mlteam` do the
writing.

| Table | One row for each |
| --- | --- |
| `runs` | Run: key, brief, status, cost, package image |
| `experiments` | Idea tested in a run, its outcome and its lineage. One per run today |
| `logical_jobs` | Piece of work: experiment, split (`holdout` or `cv`), fold and seed |
| `attempts` | Try at a logical job |
| `trainings` | Attempt that trained AutoGluon: its settings, why, and how long it took (`train_s`) |
| `results` | Package an attempt produced, and whether it counts |
| `fold_predictions` | Scored fold and seed: its rows and their class probabilities |
| `row_losses` | Metric of a scored fold and seed: the loss of each row |
| `champions` | Champion of a run. Number 1 is its baseline |
| `scores` | Validation score of a run, or test score of a run in one metric. For the test set, `row_losses` has the loss of each row, in the order of the sealed file, so runs can be compared row by row. Never show these to an agent |
| `test_openings` | Data version whose sealed test set was opened. It cannot be opened again |
| `costs` | Spend by attempt, month and kind (`llm` or `compute`) |
| `reservations` | Money set aside for an attempt |
| `decisions` | Approval or budget request, what it covers, and its answer |
| `evaluation_rules` | Frozen data version |

Latest runs with their validation scores:

```sql
SELECT r.id, r.run_key, r.status, r.status_reason, s.metric, s.value, r.cost_usd
FROM runs r
LEFT JOIN scores s ON s.run_id = r.id AND s.split = 'validation'
ORDER BY r.created_at DESC
LIMIT 10;
```
