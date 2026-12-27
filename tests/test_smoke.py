"""Smoke test: every module imports and the CLI runs."""

from importlib import import_module
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from typer.testing import CliRunner

from agentic_ml_team import __version__
from agentic_ml_team.cli import app


def test_smoke() -> None:
    for name in ("evaluator", "worker", "store", "graph", "agents"):
        import_module(f"agentic_ml_team.{name}")

    result = CliRunner().invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.output.strip() == __version__


def test_migrations_form_one_line() -> None:
    """Two branches can each add a migration with the same number, and Git merges them silently."""
    root = Path(__file__).parent.parent
    migrations = ScriptDirectory.from_config(Config(root / "alembic.ini"))
    files = list((root / "migrations" / "versions").glob("*.py"))

    revisions = [script.revision for script in migrations.walk_revisions()]

    assert len(revisions) == len(files)
    assert len(migrations.get_heads()) == 1
