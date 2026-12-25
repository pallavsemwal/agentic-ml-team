"""``mlteam run``, driven through the CLI against a real Postgres."""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text
from typer.testing import CliRunner, Result

from agentic_ml_team.cli import app
from agentic_ml_team.run_key import dataset_name, hash_data

pytestmark = pytest.mark.slow  # uses Postgres

Freeze = Callable[[Path, str], None]


@pytest.fixture
def data(tmp_path: Path, freeze: Freeze) -> Path:
    path = tmp_path / "Titanic Train.csv"
    path.write_bytes(b"age,survived\n" + b"22,0\n38,1\n" * 5)
    freeze(path, "survived")
    return path


def mlteam_run(data: Path, *extra: str) -> Result:
    args = ["run", "--data", str(data), "--brief", "Predict survival", *extra]
    return CliRunner().invoke(app, args)


def rows(db: Engine) -> list[dict[str, Any]]:
    with db.connect() as connection:
        return [dict(row) for row in connection.execute(text("SELECT * FROM runs")).mappings()]


def set_status(db: Engine, status: str) -> None:
    with db.begin() as connection:
        connection.execute(text("UPDATE runs SET status = :status"), {"status": status})


def git(directory: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=directory, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def test_creates_row_directory_and_branch(db: Engine, runs_root: Path, data: Path) -> None:
    result = mlteam_run(data, "--refs", "paper.pdf", "--refs", "repo", "--budget", "2.5")

    assert result.exit_code == 0, result.output
    [row] = rows(db)
    assert isinstance(row["id"], UUID)
    assert row["run_key"] == f"titanic-train@{row['data_hash'][:8]}/h000/s42/full"
    assert (row["attempt"], row["status"], row["cost_usd"]) == (1, "succeeded", 0)
    assert (row["brief"], row["budget_usd"]) == ("Predict survival", 2.5)
    assert row["run_key"] in result.output
    assert str(row["id"]) in result.output

    directory = runs_root / str(row["id"])
    assert Path(git(directory, "rev-parse", "--show-toplevel")).samefile(directory)
    assert git(directory, "branch", "--show-current") == f"run/{row['run_key']}"
    assert git(directory, "status", "--porcelain") == ""
    manifest = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    assert manifest["refs"] == ["paper.pdf", "repo"]
    assert manifest["data"] == str(data.resolve())


def test_same_key_reports_the_existing_run(db: Engine, runs_root: Path, data: Path) -> None:
    mlteam_run(data)
    before = rows(db)

    result = mlteam_run(data, "--budget", "3")

    assert result.exit_code == 0
    assert "already exists" in result.output
    assert "keeps its original brief and budget" in result.output
    assert str(before[0]["id"]) in result.output
    assert rows(db) == before
    assert len(list(runs_root.iterdir())) == 1


def test_racing_commands_create_one_run(db: Engine, runs_root: Path, data: Path) -> None:
    code = "from agentic_ml_team.cli import app; app()"
    args = [sys.executable, "-c", code, "run", "--data", str(data), "--brief", "Predict survival"]
    racers = [
        subprocess.Popen(args, stdout=subprocess.PIPE, text=True, env=os.environ.copy())
        for _ in range(4)
    ]
    outputs = [racer.communicate(timeout=60)[0] for racer in racers]

    assert [racer.returncode for racer in racers] == [0] * 4
    assert sum("Created run" in output for output in outputs) == 1
    [row] = rows(db)
    assert all(str(row["id"]) in output for output in outputs)
    assert len(list(runs_root.iterdir())) == 1


def test_key_follows_content_not_location(
    db: Engine, runs_root: Path, data: Path, tmp_path: Path, freeze: Freeze
) -> None:
    mlteam_run(data)
    copy = tmp_path / "elsewhere" / data.name
    copy.parent.mkdir()
    copy.write_bytes(data.read_bytes())
    assert "already exists" in mlteam_run(copy).output

    data.write_bytes(data.read_bytes() + b"26,1\n")
    freeze(data, "survived")
    assert "Created run" in mlteam_run(data).output
    assert len({row["run_key"] for row in rows(db)}) == 2


def test_folder_of_tables_is_one_dataset(db: Engine, runs_root: Path, tmp_path: Path) -> None:
    folder = tmp_path / "home.credit"
    folder.mkdir()
    assert mlteam_run(folder).exit_code == 1

    (folder / "a.csv").write_text("x\n1\n")
    assert dataset_name(folder) == "home-credit"
    before = hash_data(folder)
    (folder / "a.csv").rename(folder / "b.csv")
    assert hash_data(folder) != before

    # Folders cannot be frozen yet, so they cannot be run either.
    refused = mlteam_run(folder)
    assert refused.exit_code == 1
    assert "folders of tables are not supported yet" in " ".join(refused.output.split())
    assert rows(db) == []


def test_a_fetched_file_is_named_after_its_dataset(tmp_path: Path) -> None:
    folder = tmp_path / "house-prices"
    folder.mkdir()
    # Not fetched by mlteam, so nothing says the folder is a dataset.
    assert dataset_name(folder / "train.csv") == "train"

    (tmp_path / "house-prices.mlteam.json").write_text("{}")
    assert dataset_name(folder / "train.csv") == "house-prices"
    assert dataset_name(folder / "house-prices.csv") == "house-prices"
    assert dataset_name(folder / "Clean 2.csv") == "house-prices-clean-2"


def test_retry_keeps_the_key_and_counts_the_attempt(
    db: Engine, runs_root: Path, data: Path
) -> None:
    assert mlteam_run(data, "--retry").exit_code == 1
    mlteam_run(data)
    [first] = rows(db)
    refused = mlteam_run(data, "--retry")
    assert refused.exit_code == 1
    assert "no failed or cancelled run" in refused.output

    set_status(db, "failed")
    result = mlteam_run(data, "--retry")

    assert result.exit_code == 0, result.output
    [row] = rows(db)
    assert (row["id"], row["run_key"]) == (first["id"], first["run_key"])
    assert (row["attempt"], row["status"]) == (2, "succeeded")
    assert "attempt 2" in result.output


def test_different_data_with_the_same_short_hash_is_refused(
    db: Engine, runs_root: Path, data: Path
) -> None:
    mlteam_run(data)
    with db.begin() as connection:
        connection.execute(text("UPDATE runs SET data_hash = left(data_hash, 8) || 'other'"))

    result = mlteam_run(data)

    assert result.exit_code == 1
    assert "different data" in result.output


def test_failing_to_create_the_directory_records_nothing(
    db: Engine, runs_root: Path, data: Path
) -> None:
    runs_root.write_text("not a folder")

    assert mlteam_run(data).exit_code == 1
    assert rows(db) == []


@pytest.mark.parametrize("budget", ["0", "-1", "nan", "lots"])
def test_bad_budget_is_refused(db: Engine, runs_root: Path, data: Path, budget: str) -> None:
    assert mlteam_run(data, "--budget", budget).exit_code == 2
    assert rows(db) == []


def test_unreachable_postgres_is_explained(
    runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql+psycopg://127.0.0.1:1/x")

    result = mlteam_run(data)

    assert result.exit_code == 1
    assert "docker compose up" in result.output
    assert not runs_root.exists()


def test_missing_database_url_is_explained(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MLTEAM_DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here

    result = mlteam_run(data)

    assert result.exit_code == 1
    assert "MLTEAM_DATABASE_URL" in result.output
    assert ".env.example" in result.output


def test_models_match_migrations(db: Engine) -> None:
    command.check(Config(Path(__file__).parent.parent / "alembic.ini"))


def test_commands_leave_no_connections_open(db: Engine, runs_root: Path, data: Path) -> None:
    def connections() -> int:
        with db.connect() as connection:
            count = "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()"
            return int(connection.execute(text(count)).scalar_one())

    before = connections()
    assert mlteam_run(data).exit_code == 0
    for _ in range(5):
        assert CliRunner().invoke(app, ["status", rows(db)[0]["run_key"]]).exit_code == 0

    # Only the connection counting them is open, as before the commands ran.
    assert connections() == before
