# Agentic ML Team

A supervised team of agents that proposes, runs and evaluates ML experiments.
Early days: runs are recorded but not executed.

## Setup

Requires [Docker](https://docs.docker.com/get-docker/), Git and [uv](https://docs.astral.sh/uv/),
which also installs Python 3.12 if needed.

```sh
uv sync
uv run pre-commit install
docker compose up -d --wait     # start Postgres on 127.0.0.1:5433
uv run alembic upgrade head     # create or update the tables
```

## Usage

```sh
uv run mlteam run --data train.csv --brief "Predict survival" --budget 5
```

This records a run in Postgres and creates its directory, a Git repo with a branch for the
run. Nothing is trained yet. Repeating the command with the same data and seed reports the
existing run; `--retry` starts the next attempt of a failed one.

| Variable | Default |
| --- | --- |
| `MLTEAM_DATABASE_URL` | The Postgres in `compose.yaml` |
| `MLTEAM_RUNS_DIR` | `runs/` in the current folder |

## Development

```sh
uv run mlteam --help            # CLI
uv run pytest                   # tests (Postgres must be running)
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
| `src/agentic_ml_team/worker.py` | Run execution backends |
| `src/agentic_ml_team/evaluator.py` | Model package scoring |
| `src/agentic_ml_team/store.py` | Postgres persistence |
| `migrations/` | Database migrations (Alembic) |
| `docs/` | Design doc, glossary and ADRs |
