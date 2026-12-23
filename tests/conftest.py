"""Fixtures. Tests use a real Postgres: ``docker compose up -d --wait``.

The server comes from ``MLTEAM_DATABASE_URL``, in the environment or ``.env``.
"""

import os
import socket
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from mlflow import MlflowClient
from sqlalchemy import Engine, make_url, text
from typer.testing import CliRunner

from agentic_ml_team.cli import app
from agentic_ml_team.config import load_settings
from agentic_ml_team.store import connect
from fake_claude import FakeClaude, serve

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


@pytest.fixture(scope="session")
def claude_server() -> Iterator[FakeClaude]:
    fake, server = serve()
    yield fake
    server.shutdown()


@pytest.fixture
def claude(claude_server: FakeClaude, monkeypatch: pytest.MonkeyPatch) -> FakeClaude:
    """Scripted Claude replies. Commands started from a test, in any process, get them too."""
    claude_server.reset()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", claude_server.url)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    for name in ("ANTHROPIC_API_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    return claude_server


@pytest.fixture
def db(migrated_url: str, claude: FakeClaude, monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    monkeypatch.setenv("MLTEAM_DATABASE_URL", migrated_url)
    # Nothing listens here; tests that need MLflow use the mlflow fixture.
    monkeypatch.setenv("MLTEAM_MLFLOW_URL", "http://127.0.0.1:1")
    engine = connect(migrated_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "TRUNCATE runs, scores, evaluation_rules, costs, decisions, experiments, "
                "logical_jobs, attempts, results, reservations"
            )
        )
    yield engine
    with engine.connect() as connection:
        built = connection.execute(text("SELECT id, attempt FROM runs WHERE package IS NOT NULL"))
        tags = [f"mlteam-package:{run.id}-{run.attempt}" for run in built]
    if tags:
        subprocess.run(["docker", "image", "rm", "--force", *tags], capture_output=True)
    engine.dispose()


@pytest.fixture
def runs_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "runs"
    monkeypatch.setenv("MLTEAM_RUNS_DIR", str(root))
    monkeypatch.setenv("MLTEAM_EVALUATION_DIR", str(tmp_path / "evaluation"))
    return root


@pytest.fixture
def freeze(db: Engine, runs_root: Path) -> Callable[[Path, str], None]:
    """Freezes a data file's evaluation rules, which a run needs before it can start."""

    def freeze(data: Path, target: str) -> None:
        args = ["freeze", "--data", str(data), "--target", target, "--metric", "accuracy"]
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output

    return freeze


@pytest.fixture(scope="session")
def mlflow_server() -> Iterator[str]:
    """A throwaway MLflow from compose.yaml, so tests never add to the real one."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    compose = ["docker", "compose", "--project-name", f"mlteam-test-{uuid4().hex[:8]}"]
    env = {**os.environ, "MLFLOW_PORT": str(port)}
    try:
        subprocess.run([*compose, "up", "-d", "--wait", "mlflow"], cwd=ROOT, env=env, check=True)
        yield f"http://127.0.0.1:{port}"
    finally:
        subprocess.run([*compose, "down", "--volumes"], cwd=ROOT, env=env, check=True)


@pytest.fixture
def mlflow(db: Engine, mlflow_server: str, monkeypatch: pytest.MonkeyPatch) -> MlflowClient:
    monkeypatch.setenv("MLTEAM_MLFLOW_URL", mlflow_server)
    return MlflowClient(tracking_uri=mlflow_server)
