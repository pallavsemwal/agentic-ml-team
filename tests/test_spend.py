"""Spend caps, driven through the CLI. Compute is priced at $1 a second to keep tests short."""

import os
import subprocess
import sys
import time
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, text
from typer.testing import CliRunner, Result

from agentic_ml_team import execution, worker
from agentic_ml_team.cli import app
from agentic_ml_team.spend import record_llm_cost

pytestmark = pytest.mark.slow  # uses Postgres and Docker

SLEEP = ("python", "-c", "import time; time.sleep(300)")


@pytest.fixture
def data(tmp_path: Path, freeze: Callable[[Path, str], None]) -> Path:
    path = tmp_path / "titanic.csv"
    path.write_bytes(b"x\n" + b"1\n" * 10)
    freeze(path, "x")
    return path


@pytest.fixture
def dollar_a_second(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLTEAM_DOCKER_USD_PER_HOUR", "3600")


@pytest.fixture
def endless(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(execution, "PLACEHOLDER_STEP", SLEEP)


def mlteam_run(data: Path, *extra: str) -> Result:
    return CliRunner().invoke(app, ["run", "--data", str(data), "--brief", "b", *extra])


def start_endless(data: Path) -> subprocess.Popen[bytes]:
    script = (
        "from agentic_ml_team import cli, execution\n"
        f"execution.PLACEHOLDER_STEP = {SLEEP!r}\n"
        "cli.app()"
    )
    return subprocess.Popen(
        [sys.executable, "-c", script, "run", "--data", str(data), "--brief", "b", "--budget", "3"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=os.environ.copy(),
    )


def rows(db: Engine) -> list[dict[str, Any]]:
    with db.connect() as connection:
        found = connection.execute(text("SELECT * FROM runs ORDER BY created_at")).mappings()
        return [dict(row) for row in found]


def containers(db: Engine, *extra: str) -> str:
    command = ["docker", "ps", "-q", "--filter", f"name=mlteam-{rows(db)[0]['id']}", *extra]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 60
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.2)


def is_running(db: Engine) -> bool:
    return [row["status"] for row in rows(db)] == ["running"]


def test_local_docker_is_free(db: Engine, runs_root: Path, data: Path) -> None:
    result = mlteam_run(data)

    assert result.exit_code == 0
    assert "Cost: $0.00" in result.output
    assert rows(db)[0]["cost_usd"] == 0


@pytest.mark.usefixtures("dollar_a_second", "endless")
def test_budget_stops_the_run(db: Engine, runs_root: Path, data: Path) -> None:
    result = mlteam_run(data, "--budget", "2")

    assert result.exit_code == 1
    [run] = rows(db)
    assert (run["status"], run["status_reason"]) == ("failed", "reached the run cap of $2.00")
    assert 2 <= run["cost_usd"] < 10
    assert containers(db, "--all") == ""

    retried = mlteam_run(data, "--budget", "2", "--retry")
    assert retried.exit_code == 1
    assert "not started: reached the run cap of $2.00" in retried.output
    assert rows(db) == [run]


@pytest.mark.usefixtures("dollar_a_second", "endless")
def test_higher_budget_does_not_raise_the_cap(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_RUN_CAP_USD", "2")
    result = mlteam_run(data, "--budget", "50")

    assert "the run cap of $2.00 applies" in result.output
    assert rows(db)[0]["status_reason"] == "reached the run cap of $2.00"


@pytest.mark.usefixtures("dollar_a_second", "endless")
def test_monthly_cap_stops_runs_and_refuses_new_ones(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_MONTH_CAP_USD", "2")
    mlteam_run(data)
    assert rows(db)[0]["status_reason"] == "reached the monthly cap of $2.00"

    refused = mlteam_run(data, "--seed", "1")
    assert refused.exit_code == 1
    assert "not started: reached the monthly cap of $2.00" in refused.output
    assert len(rows(db)) == 1
    assert len(list(runs_root.iterdir())) == 1

    with db.begin() as connection:
        connection.execute(text("UPDATE costs SET month = month - interval '1 month'"))
    monkeypatch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-c", "pass"))
    assert mlteam_run(data, "--seed", "1").exit_code == 0


def test_llm_cost_counts_and_stops_the_run(db: Engine, runs_root: Path, data: Path) -> None:
    process = start_endless(data)
    try:
        wait_until(lambda: is_running(db))
        run_id = rows(db)[0]["id"]
        record_llm_cost(db, run_id, Decimal("1.25"))
        record_llm_cost(db, run_id, Decimal("0.5"))
        time.sleep(2)
        assert is_running(db)
        record_llm_cost(db, run_id, Decimal("1.25"))
        assert process.wait(timeout=60) == 1
    finally:
        process.kill()
    [run] = rows(db)
    assert run["cost_usd"] == 3
    assert run["status_reason"] == "reached the run cap of $3.00"
    with db.connect() as connection:
        assert connection.execute(text("SELECT kind, usd FROM costs")).all() == [("llm", 3)]


@pytest.mark.usefixtures("dollar_a_second")
def test_spend_is_bounded_when_mlteam_dies(db: Engine, runs_root: Path, data: Path) -> None:
    process = start_endless(data)
    try:
        wait_until(lambda: is_running(db))
    finally:
        process.kill()
        process.wait()

    wait_until(lambda: containers(db) == "")
    status = CliRunner().invoke(app, ["status", rows(db)[0]["run_key"]])

    assert "reached the run cap of $3.00" in status.output
    assert 3 <= rows(db)[0]["cost_usd"] < 15


@pytest.mark.usefixtures("dollar_a_second")
def test_cost_adds_up_over_attempts(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = "import time; time.sleep(1); raise SystemExit(1)"
    monkeypatch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-c", code))
    mlteam_run(data)
    first = rows(db)[0]["cost_usd"]
    mlteam_run(data, "--retry")

    [run] = rows(db)
    assert first >= 1
    assert run["cost_usd"] >= first + 1
    with db.connect() as connection:
        total = connection.execute(text("SELECT sum(usd), count(*) FROM costs")).one()
    assert tuple(total) == (run["cost_usd"], 2)


@pytest.mark.usefixtures("dollar_a_second", "endless")
def test_cancel_after_an_interrupted_submit_charges_the_job(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker = worker.docker

    def interrupted_docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        result = docker(*args, check=check)
        if args[0] == "start":
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as patch:
        patch.setattr(worker, "docker", interrupted_docker)
        assert mlteam_run(data).exit_code == 130
    assert rows(db)[0]["status"] == "created"
    time.sleep(2)

    cancelled = CliRunner().invoke(app, ["cancel", rows(db)[0]["run_key"]])

    assert cancelled.exit_code == 0, cancelled.output
    assert rows(db)[0]["status"] == "cancelled"
    assert 2 <= rows(db)[0]["cost_usd"] < 30
