"""Whether the database is at the migration that this code was written for."""

from functools import cache
from pathlib import Path

from sqlalchemy import Engine

from agentic_ml_team.errors import NEWER_SCHEMA, OLD_SCHEMA, MlteamError
from agentic_ml_team.store import connect

# mlteam runs from its own checkout, so the migrations beside the code are the ones it needs.
_MIGRATIONS = Path(__file__).parents[2] / "migrations"


class SchemaError(MlteamError):
    """The database is behind the code's migrations, or ahead of them."""


def open_database(url: str, *, read_only: bool = False) -> Engine:
    """Connect to a database that is at the newest migration, or raise ``SchemaError``."""
    engine = connect(url, read_only=read_only)
    check_schema(engine)
    return engine


def check_schema(engine: Engine) -> None:
    """Raise ``SchemaError`` unless the database is at the newest migration.

    Without this, a command on an old database works until the first write that the old schema
    refuses, which can be after a paid model call and the user's approval.
    """
    # Imported late because Alembic is slow to load.
    from alembic.runtime.migration import MigrationContext

    with engine.connect() as connection:
        # Empty for a database that was never migrated, with or without Alembic's table.
        found = set(MigrationContext.configure(connection).get_current_heads())
    newest, known = _revisions()
    if not found <= known:
        raise SchemaError(NEWER_SCHEMA)
    if found != newest:
        raise SchemaError(OLD_SCHEMA)


@cache
def _revisions() -> tuple[frozenset[str], frozenset[str]]:
    """The newest migration, and all of them. Read from the files, so nobody has to note it."""
    from alembic.script import ScriptDirectory

    if not _MIGRATIONS.is_dir():
        raise MlteamError("cannot find mlteam's migrations folder. Install it with: uv sync")
    scripts = ScriptDirectory(str(_MIGRATIONS))
    known = frozenset(script.revision for script in scripts.walk_revisions())
    return frozenset(scripts.get_heads()), known
