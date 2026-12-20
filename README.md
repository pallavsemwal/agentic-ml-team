# Agentic ML Team

A supervised team of agents that proposes, runs and evaluates ML experiments.
Early days: runs execute a placeholder step, and nothing is trained yet.

## Setup

Requires [Docker](https://docs.docker.com/get-docker/), Git and [uv](https://docs.astral.sh/uv/),
which also installs Python 3.12 if needed.

```sh
uv sync
uv run pre-commit install
cp .env.example .env            # first time only; then choose a password in .env
docker compose up -d --wait     # start Postgres and MLflow
uv run alembic upgrade head     # create or update the tables
```

## Usage

```sh
uv run mlteam freeze --data train.csv --target survived --metric accuracy
uv run mlteam run --data train.csv --brief "Predict survival" --budget 5
```

`freeze` fixes the target, metric and split for that version of the data, once. A run is
refused until its data is frozen, and then gets only the training rows. The data must be one
`.csv` or `.parquet` file; folders of tables are not supported yet.

`run` records a run in Postgres, creates its directory (a Git repo with a branch for the run),
then runs a placeholder step in a Docker container and waits for it. The container has no
network and sees the training rows read-only.

Repeating the command with the same data and seed reports the existing run, or goes back to
waiting for it. `--retry` starts the next attempt of a failed or cancelled one. From another
terminal, using the run key or run ID:

```sh
uv run mlteam status <run>
uv run mlteam logs <run>
uv run mlteam cancel <run>
```

Settings come from the environment or from `.env` in the current folder. `.env` is ignored by
Git; never commit credentials.

| Variable | Purpose |
| --- | --- |
| `MLTEAM_DATABASE_URL` | Postgres connection. Required |
| `MLTEAM_MLFLOW_URL` | MLflow tracking server. Required |
| `MLTEAM_RUNS_DIR` | Where run directories go. Default: `runs/` in the current folder |
| `MLTEAM_WORKER_*` | Memory, CPU and time limits for each job. See `.env.example` |
| `MLTEAM_EVALUATION_DIR` | Split manifests, training rows and sealed test sets, including labels. Keep it private. Default: `evaluation/` in the current folder |
| `MLTEAM_RUN_CAP_USD`, `MLTEAM_MONTH_CAP_USD` | Spend caps. Defaults: 10 and 150 |
| `MLTEAM_DOCKER_USD_PER_HOUR` | Price of local compute. Default: 0 |
| `POSTGRES_*`, `MLFLOW_PORT` | Settings for the local containers |

When a run ends, its metrics and artifacts are copied to MLflow, at http://127.0.0.1:5001 by
default, tagged `mlteam.run_id`. If MLflow is down, the run is still recorded, and
`uv run mlteam publish <run>` copies the results later.

### Spend caps

A run stops when it has cost $10, or when all runs together have cost $150 in a calendar month
(UTC). `--budget` can lower the cap for a run but not raise it. Local Docker time costs $0.

### Scoring a model package

A model package is a Docker image that the evaluator runs itself, without network access. A run
produces one by writing a folder to `/output/package` with `predict.py` and a `requirements.txt`
with pinned versions. When the job succeeds, `mlteam` builds the folder and records the image ID,
and only that image can be scored for the run:

```sh
uv run mlteam evaluate <run> --data train.csv
```

The placeholder step does not produce a package yet. `uv run mlteam package <folder> --tag <name>`
checks that a folder builds.

Installing requirements can run any code, so it happens in a sandbox that reaches only PyPI. The
build log names any other host it tried. Requirements must therefore come from PyPI, not from
Git, other URLs or local files. The result is kept as a `mlteam-requirements:<hash>` image, so
packages with the same `requirements.txt` install it once; these images can be deleted at any time.

`predict.py` is
called with `--input <parquet> --output <parquet>`. The input holds the features and a
`mlteam_row_id` column, but not the target. The output must hold two columns,
`mlteam_row_id` and `prediction`, with one row for each input row.

### The sealed test set

`freeze` sets the test rows and their labels aside. No run or model package is given the labels.
The test set is scored once for each version of the data, whichever run is chosen, and only after
you approve:

```sh
uv run mlteam final-test <run>  # refused, and asks for your approval
uv run mlteam approve <run>     # or: uv run mlteam reject <run>
uv run mlteam final-test <run>  # scores the test set, for the first and last time
```

`mlteam status` shows a waiting request. Postgres records who decided, what and when. If the
package fails before giving a score, the approval still stands and the test set stays sealed.

### Network access

Sandboxes have no network, apart from the hosts listed in `src/agentic_ml_team/network.py`. A
sandbox that may reach some hosts has no route to anything else; its only way out is a proxy that
checks each connection and reports what it blocks in the job's logs. Code that ignores the proxy
just fails to connect, which only shows in the logs if the code prints it.

## Development

```sh
uv run mlteam --help            # CLI
uv run pytest                   # tests (Postgres and Docker must be running)
uv run ruff check .             # lint
uv run ruff format .            # format
uv run mypy                     # type-check
```

## Layout

| Path | Purpose |
| --- | --- |
| `src/agentic_ml_team/cli.py` | Command-line entry point |
| `src/agentic_ml_team/graph.py` | LangGraph supervisor graph |
| `src/agentic_ml_team/agents.py` | Agents and their tools |
| `src/agentic_ml_team/execution.py` | Submitting, following and cancelling a run's job |
| `src/agentic_ml_team/worker.py` | Worker interface and the Docker backend |
| `src/agentic_ml_team/network.py` | Hosts that sandboxes may reach |
| `src/agentic_ml_team/gateway.py` | The proxy that enforces it |
| `src/agentic_ml_team/packages.py` | Building model packages in a sandbox |
| `src/agentic_ml_team/tracking.py` | Copying results to MLflow |
| `src/agentic_ml_team/spend.py` | Costs and spend caps |
| `src/agentic_ml_team/evaluator.py` | Running and scoring model packages |
| `src/agentic_ml_team/scoring.py` | Frozen evaluation rules and recorded scores |
| `src/agentic_ml_team/approvals.py` | Approval requests and the user's decisions |
| `src/agentic_ml_team/store.py` | Postgres persistence |
| `migrations/` | Database migrations (Alembic) |
| `docs/` | Design doc, glossary and ADRs |
