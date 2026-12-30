"""Spend caps, driven through the CLI. Compute is priced at $1 a second to keep tests short.

Those of reservations, at the end, drive the executor with a worker that runs nothing.
"""

import os
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner, Result

from agentic_ml_team import execution, graph, jobs, spend, worker
from agentic_ml_team.cli import app
from agentic_ml_team.execution import Executor, Fit
from agentic_ml_team.run_key import Rung, RunKey, hash_data
from agentic_ml_team.runs import RunRequest, start_run
from agentic_ml_team.spec import TrainingSettings
from agentic_ml_team.spend import CapError, Caps, record_llm_cost
from agentic_ml_team.store import Run
from agentic_ml_team.worker import Job, JobState, JobStatus, Limits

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


# Reservations: what jobs that have not ended may still cost.


class StubWorker:
    """Runs nothing: a test says how long each job has run, in seconds, and how it ends."""

    sandboxed = True

    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.runtime: dict[str, float] = {}
        self.ended: dict[str, JobState] = {}
        self.cancelled: list[str] = []
        self.unreachable = False
        self.submitting = Event()
        self.may_submit = Event()
        self.may_submit.set()

    def submit(self, job: Job) -> str:
        self.submitting.set()
        assert self.may_submit.wait(30)
        self.jobs[job.name] = job
        return job.name

    def status(self, job_id: str) -> JobStatus:
        if self.unreachable:
            raise ConnectionError("the backend cannot be reached")
        state = self.ended.get(job_id, JobState.RUNNING)
        reason = "exited with code 1" if state is JobState.FAILED else None
        return JobStatus(state, reason, self.runtime.get(job_id, 0))

    def logs(self, job_id: str) -> str:
        return ""

    def cancel(self, job_id: str) -> None:
        self.cancelled.append(job_id)

    def remove(self, job_id: str) -> None: ...


class Desk:
    """Runs whose jobs cost $1 a second, under the given caps."""

    def __init__(self, db: Engine, data: Path, run_cap: int, month_cap: int, price: int = 1):
        self.db, self.data = db, data
        self.caps = Caps(Decimal(run_cap), Decimal(month_cap))
        self.worker = StubWorker()
        self.executor = Executor(
            db, self.worker, None, data.parent / "runs", self.caps, Decimal(3600 * price),
            Limits(512, 1, 60), warn=print, prepare=lambda *_: "image",
        )  # fmt: skip

    def run(self, seed: int) -> UUID:
        key = RunKey("d", hash_data(self.data), "h", seed, Rung.FULL)
        request = RunRequest(key, self.data, "b", (), Decimal(1000))
        return start_run(self.db, self.data.parent / "runs", request, self.caps).run.id

    def submit(self, run_id: UUID, timeout_s: int = 1800) -> str:
        """Start the run's own job, and return its name."""
        self.executor.submit(run_id, self.data, Limits(512, 1, timeout_s))
        return next(name for name in self.worker.jobs if str(run_id) in name)

    def fit(self, run_id: UUID, fold: int = 0, timeout_s: int = 1800) -> Fit:
        with Session(self.db) as session:
            config_hash = jobs.current(session, run_id).experiment.config_hash
        training = TrainingSettings(
            preset="medium_quality", time_limit_s=60, drop_columns=[], reason="r"
        )
        files = {"requirements.txt": "", "train.py": ""}
        limits = Limits(512, 1, timeout_s)
        return self.executor.fit(
            run_id, fold, 0, self.data, files, limits, training, cast(str, config_hash), poll_s=0
        )

    def remaining(self, run_id: UUID) -> Decimal:
        with Session(self.db) as session:
            return spend.remaining(session, session.get_one(Run, run_id), self.caps)

    def reserved(self) -> list[Decimal]:
        with self.db.connect() as connection:
            found = connection.execute(text("SELECT usd FROM reservations ORDER BY id"))
            return [usd for (usd,) in found]


def test_two_runs_cannot_both_reserve_the_month(db: Engine, data: Path) -> None:
    desk = Desk(db, data, run_cap=150, month_cap=150)
    one, two = desk.run(1), desk.run(2)
    first = desk.submit(one)

    with pytest.raises(CapError, match=r"not started: .* monthly cap of \$150.00 is reserved"):
        desk.submit(two)

    assert desk.reserved() == [150]
    assert list(desk.worker.jobs) == [first]
    # A new run is refused before it is recorded, and so is a call to a model.
    with pytest.raises(CapError, match="reserved"):
        desk.run(3)
    with pytest.raises(CapError, match="reserved"):
        desk.executor.check_caps(two)

    # What the first job did not need is free again once it has ended.
    desk.worker.runtime[first] = 30
    desk.worker.ended[first] = JobState.FAILED
    desk.executor.refresh(one)
    assert desk.remaining(two) == 120
    second = desk.submit(two)
    assert desk.reserved() == [150, 120]
    assert desk.worker.jobs[second].limits.timeout_s == 125  # With 5 s for a job nobody watches.


def test_a_job_gets_the_time_that_other_reservations_leave(db: Engine, data: Path) -> None:
    desk = Desk(db, data, run_cap=100, month_cap=150)
    one, two = desk.run(1), desk.run(2)
    desk.submit(one)
    assert desk.remaining(two) == 50

    second = desk.submit(two)

    assert desk.worker.jobs[second].limits.timeout_s == 55
    assert desk.reserved() == [100, 50]


def test_two_commands_cannot_reserve_the_same_money_at_once(db: Engine, data: Path) -> None:
    desk = Desk(db, data, run_cap=150, month_cap=150)
    one, two = desk.run(1), desk.run(2)
    waiting = text(
        "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
        "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
    )

    def lock_is_waited_for() -> bool:
        with db.connect() as connection:
            return bool(connection.execute(waiting).scalar_one())

    desk.worker.may_submit.clear()  # The first command stops between its check and its commit.
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(desk.submit, one)
        try:
            assert desk.worker.submitting.wait(30)
            second = pool.submit(desk.submit, two)
            wait_until(lambda: lock_is_waited_for() or second.done())
            assert not second.done()
        finally:
            desk.worker.may_submit.set()
        first.result(timeout=30)
        with pytest.raises(CapError, match="monthly cap"):
            second.result(timeout=30)
    assert desk.reserved() == [150]


def test_a_job_is_not_counted_twice_or_against_itself(db: Engine, data: Path) -> None:
    desk = Desk(db, data, run_cap=10, month_cap=100)
    run_id, other = desk.run(1), desk.run(2)
    name = desk.submit(run_id, timeout_s=8)
    assert desk.remaining(run_id) == 2

    for seconds in (3, 7):  # Charged while it runs, out of its reservation.
        desk.worker.runtime[name] = seconds
        assert desk.executor.refresh(run_id).cost_usd == seconds
        assert desk.remaining(run_id) == 2
    record_llm_cost(db, other, Decimal(91))
    assert desk.remaining(run_id) == 1  # Of the month: 100 - 91 - 8.

    desk.worker.runtime[name] = 8.5  # Longer than was reserved: that counts too.
    assert desk.executor.refresh(run_id).status == "running"
    assert desk.remaining(run_id) == Decimal("0.5")
    desk.worker.ended[name] = JobState.SUCCEEDED
    assert desk.executor.refresh(run_id).status == "succeeded"
    assert desk.remaining(run_id) == Decimal("0.5")


def test_only_real_spend_stops_a_job_that_runs(db: Engine, data: Path) -> None:
    desk = Desk(db, data, run_cap=10, month_cap=10)
    run_id = desk.run(1)
    name = desk.submit(run_id)
    team = cast(graph.Team, SimpleNamespace(
        engine=db, executor=desk.executor, run_id=run_id, caps=desk.caps
    ))  # fmt: skip
    assert desk.remaining(run_id) == 0

    desk.worker.runtime[name] = 9.5
    assert desk.executor.refresh(run_id).status == "running"
    graph._check_active(team)  # A command that is repeated goes on waiting for the job.
    assert desk.worker.cancelled == []

    desk.worker.runtime[name] = 10
    run = desk.executor.refresh(run_id)
    assert (run.status, run.status_reason) == ("failed", "reached the run cap of $10.00")
    assert desk.worker.cancelled == [name]


def test_a_run_not_started_stops_when_the_rest_is_reserved(db: Engine, data: Path) -> None:
    desk = Desk(db, data, run_cap=10, month_cap=10)
    one, two = desk.run(1), desk.run(2)
    desk.submit(one)
    team = cast(graph.Team, SimpleNamespace(
        engine=db, executor=desk.executor, run_id=two, caps=desk.caps
    ))  # fmt: skip

    with pytest.raises(graph.RunEnded, match=r"monthly cap of \$10.00 is reserved"):
        graph._check_active(team)

    assert desk.executor.refresh(two).status == "failed"


def test_an_open_fold_counts_towards_the_run_cap(db: Engine, data: Path) -> None:
    desk = Desk(db, data, run_cap=20, month_cap=100)
    run_id = desk.run(1)
    own = desk.submit(run_id, timeout_s=5)
    desk.worker.ended[own], desk.worker.runtime[own] = JobState.SUCCEEDED, 5
    desk.executor.refresh(run_id)
    with Session(db) as session, session.begin():
        jobs.add_folds(session, jobs.current(session, run_id).experiment, 2, [0])
    assert desk.remaining(run_id) == 15

    desk.worker.unreachable = True  # Its command ends, but the job runs on.
    with pytest.raises(ConnectionError):
        desk.fit(run_id, fold=0)
    desk.worker.unreachable = False
    [fold] = set(desk.worker.jobs) - {own}
    assert desk.reserved() == [5, 15]
    assert desk.remaining(run_id) == 0
    with pytest.raises(CapError, match=r"not started: .* run cap of \$20.00 is reserved"):
        desk.fit(run_id, fold=1)

    # The next command goes on with that job: its own reservation does not refuse it.
    desk.worker.ended[fold], desk.worker.runtime[fold] = JobState.SUCCEEDED, 4
    assert desk.fit(run_id, fold=0).train_s == 4
    assert desk.remaining(run_id) == 11
    assert len(desk.worker.jobs) == 2


def test_a_job_that_runs_into_a_new_month_counts_there(db: Engine, data: Path) -> None:
    desk = Desk(db, data, run_cap=100, month_cap=100)
    one, two = desk.run(1), desk.run(2)
    name = desk.submit(one, timeout_s=60)
    desk.worker.runtime[name] = 20
    desk.executor.refresh(one)
    with db.begin() as connection:
        connection.execute(text("UPDATE costs SET month = month - interval '1 month'"))
        connection.execute(text("UPDATE reservations SET created_at = now() - interval '1 month'"))

    assert desk.remaining(two) == 60  # The 40 that the job may still cost are of this month.

    with db.begin() as connection:
        connection.execute(
            text(
                "UPDATE reservations SET state = 'reconciled', settled_usd = 20, "
                "closed_at = now(), closed_by = 'me', reason = 'lost'"
            )
        )
    assert desk.remaining(two) == 100


def test_free_compute_reserves_nothing_and_takes_no_turns(db: Engine, data: Path) -> None:
    desk = Desk(db, data, run_cap=10, month_cap=10, price=0)
    one, two = desk.run(1), desk.run(2)
    with Session(db) as other, other.begin():
        spend.lock_budget(other)
        names = [desk.submit(one), desk.submit(two)]
    assert desk.reserved() == [0, 0]
    assert desk.remaining(one) == 10
    assert {desk.worker.jobs[name].limits.timeout_s for name in names} == {1800}
