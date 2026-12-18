"""Fixtures. Tests use a real Postgres: ``docker compose up -d --wait``.

The server comes from ``MLTEAM_DATABASE_URL``, in the environment or ``.env``.
"""

from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, make_url, text

from agentic_ml_team.config import load_settings
from agentic_ml_team.store import connect

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def migrated_url() -> Iterator[str]:
    """A throwaway database, so tests never touch recorded runs."""
    server = make_url(load_settings().database_url.get_secret_value())
    name = f"mlteam_test_{uuid4().hex}"
    url = server.set(database=name).render_as_string(hide_password=False)
    admin = connect(server.render_as_string(hide_password=False)).execution_options(
        isolation_level="AUTOCOMMIT"
    )
    with admin.connect() as connection:
        connection.execute(text(f"CREATE DATABASE {name}"))
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("MLTEAM_DATABASE_URL", url)
            command.upgrade(Config(ROOT / "alembic.ini"), "head")
        yield url
    finally:
        with admin.connect() as connection:
            connection.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
        admin.dispose()


@pytest.fixture
def db(migrated_url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    monkeypatch.setenv("MLTEAM_DATABASE_URL", migrated_url)
    engine = connect(migrated_url)
    with engine.begin() as connection:
        connection.execute(text("TRUNCATE runs"))
    yield engine
    engine.dispose()


@pytest.fixture
def runs_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "runs"
    monkeypatch.setenv("MLTEAM_RUNS_DIR", str(root))
    return root
