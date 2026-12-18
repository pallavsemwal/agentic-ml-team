# Agentic ML Team

A supervised team of agents that proposes, runs and evaluates ML experiments.
Early days: runs are recorded but not executed.

## Setup

Requires [Docker](https://docs.docker.com/get-docker/), Git and [uv](https://docs.astral.sh/uv/),
which also installs Python 3.12 if needed.

```sh
uv sync
uv run pre-commit install
cp .env.example .env            # then choose a password in .env
docker compose up -d --wait     # start Postgres
uv run alembic upgrade head     # create or update the tables
```

## Usage

```sh
uv run mlteam run --data train.csv --brief "Predict survival" --budget 5
```

This records a run in Postgres and creates its directory, a Git repo with a branch for the
run. Nothing is trained yet. Repeating the command with the same data and seed reports the
existing run; `--retry` starts the next attempt of a failed one.

Settings come from the environment or from `.env` in the current folder. `.env` is ignored by
Git; never commit credentials.

| Variable | Purpose |
| --- | --- |
| `MLTEAM_DATABASE_URL` | Postgres connection. Required |
| `MLTEAM_RUNS_DIR` | Where run directories go. Default: `runs/` in the current folder |
| `POSTGRES_*` | User, password, database and port for the local Postgres container |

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
