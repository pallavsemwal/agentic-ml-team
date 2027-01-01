"""The database must be at the code's newest migration before a command or the page uses it."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text
from streamlit.testing.v1 import AppTest
from typer import Typer
from typer.testing import CliRunner

from agentic_ml_team.cli import app
from agentic_ml_team.errors import NEWER_SCHEMA, OLD_SCHEMA
from agentic_ml_team.schema import SchemaError, check_schema, open_database
from agentic_ml_team.ui import page

ROOT = Path(__file__).parent.parent
VERSION = "UPDATE alembic_version SET version_num = "

# The arguments of every command that uses the database. None of them names a run that exists.
COMMANDS = {
    "run": ["--data", "DATA", "--brief", "x"],
    "improve": ["x", "--data", "DATA"],
    "freeze": ["--data", "DATA", "--target", "y", "--metric", "accuracy"],
    "status": ["x"],
    "noise": ["x"],
    "notebook search": [],
    "notebook show": ["x"],
    "diagnose": ["x", "--data", "DATA"],
    "replay-proposer": ["x", "--data", "DATA"],
    "logs": ["x"],
    "cancel": ["x"],
    "evaluate": ["x", "--data", "DATA"],
    "final-test": ["x"],
    "approve": ["x"],
    "reject": ["x"],
    "publish": ["x"],
}
WITHOUT_DATABASE = {
    "gpu-check",
    "models fetch",
    "version",
    "package",
    "data fetch",
    "ui",
}  # ``ui`` leaves it to the page.


@contextmanager
def changed(db: Engine, change: str, undo: str) -> Iterator[None]:
    """The other tests share this database, so the change is always undone."""
    with db.begin() as connection:
        connection.execute(text(change))
    try:
        yield
    finally:
        with db.begin() as connection:
            connection.execute(text(undo))


@pytest.fixture
def newest(db: Engine) -> str:
    with db.connect() as connection:
        return str(connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one())


@pytest.mark.slow
def test_current_database_is_opened(newest: str, migrated_url: str) -> None:
    for read_only in (False, True):
        with open_database(migrated_url, read_only=read_only).connect() as connection:
            assert connection.execute(text("SELECT count(*) FROM runs")).scalar_one() == 0


@pytest.mark.slow
def test_database_at_another_migration_is_refused(db: Engine, newest: str) -> None:
    back = f"{VERSION}'{newest}'"
    cases = [
        (f"{VERSION}'0001'", back, OLD_SCHEMA),
        # Never migrated: without a revision, or without Alembic's table.
        (
            "DELETE FROM alembic_version",
            f"INSERT INTO alembic_version VALUES ('{newest}')",
            OLD_SCHEMA,
        ),
        (
            "ALTER TABLE alembic_version RENAME TO hidden",
            "ALTER TABLE hidden RENAME TO alembic_version",
            OLD_SCHEMA,
        ),
        (f"{VERSION}'9999'", back, NEWER_SCHEMA),
    ]
    for change, undo, message in cases:
        with changed(db, change, undo), pytest.raises(SchemaError) as refused:
            check_schema(db)
        assert str(refused.value) == message
    check_schema(db)


def test_every_command_is_listed_here() -> None:
    def names(typer: Typer, prefix: str = "") -> set[str]:
        found = {
            prefix + (item.name or item.callback.__name__.replace("_", "-"))
            for item in typer.registered_commands
            if item.callback is not None
        }
        for group in typer.registered_groups:
            assert group.typer_instance is not None
            found |= names(group.typer_instance, f"{prefix}{group.name} ")
        return found

    assert names(app) == COMMANDS.keys() | WITHOUT_DATABASE


@pytest.mark.slow
@pytest.mark.parametrize("name", COMMANDS)
def test_command_stops_at_an_old_database(
    name: str, db: Engine, newest: str, runs_root: Path, tmp_path: Path
) -> None:
    data = tmp_path / "data.csv"
    data.write_text("x,y\n" + "1,0\n2,1\n" * 10)
    arguments = [str(data) if item == "DATA" else item for item in COMMANDS[name]]

    with changed(db, f"{VERSION}'0001'", f"{VERSION}'{newest}'"):
        result = CliRunner().invoke(app, [*name.split(), *arguments])

    assert result.exit_code == 1
    assert f"Error: {OLD_SCHEMA}" in result.output
    assert not runs_root.exists()
    with db.connect() as connection:
        for table in ("runs", "evaluation_rules"):
            assert connection.execute(text(f"SELECT count(*) FROM {table}")).scalar_one() == 0


@pytest.mark.slow
def test_page_says_that_the_database_is_old_or_newer(db: Engine, newest: str) -> None:
    def errors() -> list[str]:
        test = AppTest.from_file(str(Path(page.__file__)), default_timeout=30).run()
        assert not test.exception
        return [error.value for error in test.error]

    assert errors() == []
    for revision, message in (("0001", OLD_SCHEMA), ("9999", NEWER_SCHEMA)):
        with changed(db, f"{VERSION}'{revision}'", f"{VERSION}'{newest}'"):
            assert errors() == [message]
    assert errors() == []


@pytest.mark.slow
def test_upgrade_makes_an_old_database_usable(db: Engine) -> None:
    config = Config(ROOT / "alembic.ini")
    try:
        command.downgrade(config, "-1")
        with pytest.raises(SchemaError):
            check_schema(db)
    finally:
        command.upgrade(config, "head")
    check_schema(db)
