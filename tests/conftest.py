"""Fixtures. Tests use a real Postgres: a native server, or ``docker compose up -d --wait``.

The server comes from ``MLTEAM_DATABASE_URL``, in the environment or ``.env``. Nothing else does:
tests get the default settings, wherever they run (``no_developer_settings``).

``uv run pytest`` is the quick set: tests marked ``slow`` are left out. Naming tests, files or a
``-m`` expression runs what is named, slow or not. ``uv run pytest --full`` runs every test, as
CI does. Both run in parallel with pytest-xdist; ``quick_workers`` and ``full_workers`` in
pyproject.toml set how many workers, and ``-n`` overrides them.
"""

import os
import socket
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NoReturn
from uuid import uuid4

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from dotenv import dotenv_values
from mlflow import MlflowClient
from sqlalchemy import URL, Engine, make_url, text
from typer.testing import CliRunner

from agentic_ml_team.cli import app
from agentic_ml_team.store import connect
from fake_claude import FakeClaude, serve
from fake_openai import FakeOpenAi
from fake_openai import serve as serve_openai

ROOT = Path(__file__).parent.parent

# A test that uses these needs Postgres, or MLflow in Docker, so it is slow without saying so.
SLOW_FIXTURES = {"migrated_url", "mlflow_server"}
DEFAULT_MARKS = "not gate and not gpu"  # addopts in pyproject.toml

# Settings and keys that a developer may have in the shell.
DEVELOPER_SETTINGS = (
    "MLTEAM_", "MLFLOW_", "ANTHROPIC_", "OPENAI_", "KAGGLE_", "MODAL_", "LANGSMITH_", "LANGCHAIN_",
)  # fmt: skip


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--full",
        action="store_true",
        help="run every test, slow ones included, as CI does (gate and gpu tests still need -m)",
    )
    parser.addini("quick_workers", "pytest-xdist workers for the quick set", default="8")
    parser.addini("full_workers", "pytest-xdist workers when slow tests run", default="4")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: uses Docker, Postgres or the network; left out of a bare `uv run pytest`",
    )


def _quick(config: pytest.Config) -> bool:
    """True for a bare ``uv run pytest``: no --full, no tests named, no -m of its own."""
    named = config.args_source is pytest.Config.ArgsSource.ARGS
    return not config.getoption("full") and not named and config.option.markexpr == DEFAULT_MARKS


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config: pytest.Config) -> None:
    """Leaves slow tests out of the quick set, and picks the number of workers.

    Workers are kept apart: each has its own throwaway database (``migrated_url``), every
    container and image is named after a run ID or a fresh UUID, and the tests that need
    MLflow share one worker, so the session starts MLflow once.
    """
    # pytest-xdist workers parse the same command line, so they leave out the same tests.
    quick = _quick(config)
    if quick:
        config.option.markexpr = f"{DEFAULT_MARKS} and not slow"
    if hasattr(config, "workerinput") or not hasattr(config.option, "numprocesses"):
        return  # a worker, which the controller set up, or pytest-xdist off (-p no:xdist)
    if config.option.numprocesses is None:
        workers = str(config.getini("quick_workers" if quick else "full_workers"))
        config.option.numprocesses = workers if workers == "auto" else int(workers)
    if config.option.dist == "no" and config.option.numprocesses:
        config.option.dist = "loadgroup"


def _quick_run(config: pytest.Config) -> bool:
    return "not slow" in config.option.markexpr  # set by pytest_cmdline_main


def pytest_report_header(config: pytest.Config) -> str:
    if _quick_run(config):
        return "quick run: tests marked slow are left out; uv run pytest --full runs them too"
    return "full run: slow tests included"


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Marks tests slow by the fixtures they use, before ``-m`` picks tests."""
    for item in items:
        fixtures = set(getattr(item, "fixturenames", ()))
        if SLOW_FIXTURES & fixtures:
            item.add_marker(pytest.mark.slow)
        if "mlflow_server" in fixtures:
            item.add_marker(pytest.mark.xdist_group("mlflow"))


def postgres_address() -> str | None:
    """The one setting tests take from the developer: the server for the throwaway databases."""
    name = "MLTEAM_DATABASE_URL"
    return os.environ.get(name) or dotenv_values(".env", encoding="utf-8").get(name) or None


@pytest.fixture(scope="session", autouse=True)
def no_developer_settings(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str | None]:
    """Tests, and the commands they start, see neither ``.env`` nor the shell's settings and keys.

    ``.env`` is read from the current folder, so the session runs in an empty one. Relative paths
    (``runs``, ``data``) end up there too. Without an address for MLflow, nothing is sent to one.
    """
    address = postgres_address()
    with pytest.MonkeyPatch.context() as patch:
        for name in list(os.environ):
            if name.upper().startswith(DEVELOPER_SETTINGS):
                patch.delenv(name)
        patch.chdir(tmp_path_factory.mktemp("no-dotenv"))
        yield address


@pytest.fixture(scope="session")
def postgres_server(no_developer_settings: str | None) -> URL:
    if no_developer_settings is None:
        pytest.fail("set MLTEAM_DATABASE_URL in .env; .env.example shows how", pytrace=False)
    return make_url(no_developer_settings)


@pytest.fixture(autouse=True)
def quick_tests_stay_quick(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """In a quick run, a test that starts Docker or connects to Postgres fails at once."""
    if not _quick_run(request.config):
        return

    def refuse(what: str) -> NoReturn:
        # pytest.fail raises BaseException, which ``except Exception`` in the code cannot hide.
        pytest.fail(f"{what} in the quick set: mark the test @pytest.mark.slow", pytrace=False)

    class Popen(subprocess.Popen):  # type: ignore[type-arg]
        def __init__(self, args: Any, *rest: Any, **options: Any) -> None:
            program = args if isinstance(args, str) else str(next(iter(args), ""))
            if Path(program.split(" ")[0]).stem == "docker":
                refuse("Docker")
            super().__init__(args, *rest, **options)

    def connect(*args: Any, **options: Any) -> NoReturn:
        refuse("Postgres")

    monkeypatch.setattr(subprocess, "Popen", Popen)
    monkeypatch.setattr(psycopg, "connect", connect)


@pytest.fixture(autouse=True)
def docker_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests use the Docker backend unless they ask for another."""
    monkeypatch.setenv("MLTEAM_WORKER_BACKEND", "docker")


@pytest.fixture(autouse=True)
def constant_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    """The baseline is a constant unless a test asks for AutoGluon, which takes minutes to install
    and train. Tests of runs, spend and scoring need a baseline, whichever it is.
    """
    monkeypatch.setenv("MLTEAM_BASELINE", "constant")


@pytest.fixture(scope="session")
def migrated_url(postgres_server: URL) -> Iterator[str]:
    """A throwaway database, so tests never touch recorded runs."""
    server = postgres_server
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


@pytest.fixture(scope="session")
def openai_server() -> Iterator[FakeOpenAi]:
    fake, server = serve_openai()
    yield fake
    server.shutdown()


@pytest.fixture
def openai_api(openai_server: FakeOpenAi, monkeypatch: pytest.MonkeyPatch) -> FakeOpenAi:
    """Scripted OpenAI replies, as for Claude."""
    openai_server.reset()
    monkeypatch.setenv("OPENAI_BASE_URL", openai_server.url)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    for name in ("OPENAI_API_BASE", "OPENAI_ORG_ID", "OPENAI_ORGANIZATION", "OPENAI_PROXY"):
        monkeypatch.delenv(name, raising=False)
    return openai_server


@pytest.fixture
def db(
    migrated_url: str,
    claude: FakeClaude,
    openai_api: FakeOpenAi,  # so that no test with a database can reach the real API
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Engine]:
    monkeypatch.setenv("MLTEAM_DATABASE_URL", migrated_url)
    # Nothing listens here; tests that need MLflow use the mlflow fixture.
    monkeypatch.setenv("MLTEAM_MLFLOW_URL", "http://127.0.0.1:1")
    engine = connect(migrated_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "TRUNCATE runs, scores, evaluation_rules, costs, decisions, experiments, "
                "logical_jobs, attempts, results, reservations, trainings, "
                "steps, llm_calls, fold_predictions, row_losses, champions, "
                "notebook_entries, proposals, builds, dataset_thresholds, test_openings"
            )
        )
    yield engine
    with engine.connect() as connection:
        built = connection.execute(
            text("SELECT id, attempt FROM runs WHERE package LIKE 'sha256:%'")
        )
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
def mlflow_server(no_developer_settings: str | None) -> Iterator[str]:
    """A throwaway MLflow from compose.yaml, so tests never add to the real one."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    # The example's placeholders, or Compose would read .env.
    compose = ["docker", "compose", "--env-file", str(ROOT / ".env.example")]
    compose += ["--project-name", f"mlteam-test-{uuid4().hex[:8]}"]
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
