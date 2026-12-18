# Agentic ML Team

A supervised team of agents that proposes, runs and evaluates ML experiments.
Early skeleton: the modules are stubs.

## Setup

Requires [uv](https://docs.astral.sh/uv/), which also installs Python 3.12 if needed.

```sh
uv sync
uv run pre-commit install
```

## Development

```sh
uv run agentic-ml-team --help   # CLI
uv run pytest                   # tests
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
| `docs/` | Design doc, glossary and ADRs |
