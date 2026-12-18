"""Smoke test: every module imports and the CLI runs."""

from importlib import import_module

from typer.testing import CliRunner

from agentic_ml_team import __version__
from agentic_ml_team.cli import app


def test_smoke() -> None:
    for name in ("evaluator", "worker", "store", "graph", "agents"):
        import_module(f"agentic_ml_team.{name}")

    result = CliRunner().invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.output.strip() == __version__
