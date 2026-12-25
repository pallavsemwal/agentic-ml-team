"""Executing a run in a Docker worker, driven through the CLI."""

import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, event, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from typer.testing import CliRunner, Result

from agentic_ml_team import execution, worker
from agentic_ml_team.cli import app
from agentic_ml_team.store import Run

pytestmark = pytest.mark.slow  # uses Postgres and Docker

DATA = b"x\n" + b"1\n" * 10


@pytest.fixture
def data(
    tmp_path: Path, freeze: Callable[[Path, str], None], monkeypatch: pytest.MonkeyPatch
) -> Path:
    path = tmp_path / "odd, name.csv"
    path.write_bytes(DATA)
    # The worker mounts the training rows from here, so the odd name matters here too.
    monkeypatch.setenv("MLTEAM_EVALUATION_DIR", str(tmp_path / "odd, evaluation"))
    freeze(path, "x")
    return path


def training_file(data: Path) -> Path:
    [path] = (data.parent / "odd, evaluation").rglob("train.parquet")
    return path


def mlteam(*args: str) -> Result:
    return CliRunner().invoke(app, args)


def run_step(monkeypatch: pytest.MonkeyPatch, data: Path, code: str) -> Result:
    """``mlteam run`` with the placeholder step replaced by the given Python code."""
    monkeypatch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-u", "-c", code))
    return mlteam("run", "--data", str(data), "--brief", "b")


def start_step(data: Path, code: str) -> subprocess.Popen[str]:
    """The same in another process, without waiting for it."""
    script = (
        "from agentic_ml_team import cli, execution\n"
        f"execution.PLACEHOLDER_STEP = ('python', '-u', '-c', {code!r})\n"
        "cli.app()"
    )
    return subprocess.Popen(
        [sys.executable, "-c", script, "run", "--data", str(data), "--brief", "b"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=os.environ.copy(),
    )


def row(db: Engine) -> dict[str, Any]:
    with db.connect() as connection:
        return dict(connection.execute(text("SELECT * FROM runs")).mappings().one())


def running(db: Engine) -> bool:
    with db.connect() as connection:
        return connection.execute(text("SELECT status FROM runs")).scalar() == "running"


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 60
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.2)


def containers(db: Engine) -> list[str]:
    command = ["docker", "ps", "-aq", "--filter", f"name=mlteam-{row(db)['id']}"]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.split()


def test_step_runs_and_keeps_its_logs(db: Engine, runs_root: Path, data: Path) -> None:
    result = mlteam("run", "--data", str(data), "--brief", "b")

    assert result.exit_code == 0, result.output
    assert "Status: succeeded" in result.output
    run = row(db)
    assert (run["status"], run["status_reason"]) == ("succeeded", None)
    size = training_file(data).stat().st_size
    assert f"Read 1 data file(s), {size} bytes" in mlteam("logs", run["run_key"]).output
    assert "succeeded" in mlteam("status", str(run["id"])).output
    assert containers(db) == []


def test_failing_step_fails_the_run(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = run_step(monkeypatch, data, "raise SystemExit(3)")

    assert result.exit_code == 1
    assert (row(db)["status"], row(db)["status_reason"]) == ("failed", "exited with code 3")


def test_memory_limit(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_WORKER_MEMORY_MB", "64")
    result = run_step(monkeypatch, data, "x = b'x' * 500_000_000")

    assert result.exit_code == 1
    # The second is for Docker versions that do not say a job ran out of memory.
    assert row(db)["status_reason"] in (
        "exceeded the memory limit of 64 MB",
        "was killed; it most likely exceeded the memory limit of 64 MB",
    )


def test_time_limit_cannot_be_dodged(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_WORKER_TIMEOUT_S", "3")
    code = """
import os, signal, time
for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
    signal.signal(s, signal.SIG_IGN)
for s in (signal.SIGKILL, signal.SIGSTOP, signal.SIGTERM):
    os.kill(1, s)
if os.fork() == 0:
    os.setsid()
time.sleep(300)
"""
    started = time.monotonic()
    result = run_step(monkeypatch, data, code)

    assert time.monotonic() - started < 60
    assert result.exit_code == 1
    assert row(db)["status_reason"] == "exceeded the time limit of 3 seconds"


def test_sandbox_has_read_only_data_and_no_network(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = """
import os, socket
from pathlib import Path
[file] = Path('/data').iterdir()
def attempt(name, action):
    try:
        action()
    except OSError:
        print(name, 'blocked')
    else:
        print(name, 'ALLOWED')
attempt('overwrite', lambda: file.write_text('tampered'))
attempt('delete', file.unlink)
attempt('create', lambda: Path('/data/new').write_text('x'))
attempt('connect', lambda: socket.create_connection(('1.1.1.1', 443), 3))
attempt('host', lambda: socket.create_connection(('host.docker.internal', 5433), 3))
attempt('resolve', lambda: socket.getaddrinfo('pypi.org', 443))
print('root' if os.getuid() == 0 else 'not root')
"""
    training = training_file(data).read_bytes()
    result = run_step(monkeypatch, data, code)

    assert result.exit_code == 0, result.output
    output = mlteam("logs", row(db)["run_key"]).output
    assert "ALLOWED" not in output
    assert output.count("blocked") == 6
    assert "not root" in output
    assert data.read_bytes() == DATA
    assert training_file(data).read_bytes() == training


def test_follow_and_cancel_from_another_terminal(db: Engine, runs_root: Path, data: Path) -> None:
    process = start_step(data, "print('step started'); import time; time.sleep(300)")
    try:
        wait_until(lambda: running(db))
        key = row(db)["run_key"]
        assert "Status: running" in mlteam("status", key).output
        wait_until(lambda: "step started" in mlteam("logs", key).output)

        cancelled = mlteam("cancel", key)

        assert cancelled.exit_code == 0, cancelled.output
        output = process.communicate(timeout=60)[0]
    finally:
        process.kill()
    assert process.returncode == 1
    assert "Status: cancelled" in output
    assert row(db)["status"] == "cancelled"
    assert "step started" in mlteam("logs", key).output
    assert containers(db) == []
    assert "already ended" in mlteam("cancel", key).output

    retried = mlteam("run", "--data", str(data), "--brief", "b", "--retry")
    assert retried.exit_code == 0, retried.output
    assert row(db)["attempt"] == 2


def test_repeating_the_command_rejoins_a_run_whose_process_died(
    db: Engine, runs_root: Path, data: Path
) -> None:
    process = start_step(data, "import time; time.sleep(5); print('finished once')")
    try:
        wait_until(lambda: running(db))
    finally:
        process.kill()
        process.wait()

    result = mlteam("run", "--data", str(data), "--brief", "b")

    assert result.exit_code == 0, result.output
    assert row(db)["attempt"] == 1
    assert mlteam("logs", row(db)["run_key"]).output == "finished once\n"


def test_run_state_has_no_local_paths(db: Engine, runs_root: Path, data: Path) -> None:
    mlteam("run", "--data", str(data), "--brief", "b", "--refs", str(data))

    recorded = " ".join(str(value) for value in row(db).values())
    assert str(data.parent) not in recorded
    assert data.parent.as_posix() not in recorded


def test_unknown_run(db: Engine) -> None:
    result = mlteam("status", "nope")

    assert result.exit_code == 1
    assert "there is no run" in result.output


def test_docker_unavailable_leaves_the_run_ready_to_start(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        patch.setenv("DOCKER_HOST", "tcp://127.0.0.1:1")
        result = mlteam("run", "--data", str(data), "--brief", "b")
        assert result.exit_code == 1
        assert "Docker" in result.output
    assert row(db)["status"] == "created"

    assert mlteam("run", "--data", str(data), "--brief", "b").exit_code == 0
    assert row(db)["attempt"] == 1


def test_container_outlives_a_failed_commit(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_when_recording_the_end(session: Session) -> None:
        if any(isinstance(item, Run) and item.status == "succeeded" for item in session.dirty):
            raise OperationalError("COMMIT", {}, Exception("connection lost"))

    event.listen(Session, "before_commit", fail_when_recording_the_end)
    try:
        result = run_step(monkeypatch, data, "print('done')")
    finally:
        event.remove(Session, "before_commit", fail_when_recording_the_end)
    assert result.exit_code == 1
    assert row(db)["status"] == "running"
    assert len(containers(db)) == 1

    assert "Status: succeeded" in mlteam("status", row(db)["run_key"]).output
    assert containers(db) == []


@pytest.mark.parametrize("rm_reports_missing", [False, True])
def test_missing_container_ends_the_run_and_keeps_saved_logs(
    db: Engine,
    runs_root: Path,
    data: Path,
    monkeypatch: pytest.MonkeyPatch,
    rm_reports_missing: bool,
) -> None:
    process = start_step(data, "import time; time.sleep(300)")
    try:
        wait_until(lambda: running(db))
    finally:
        process.kill()
        process.wait()
    log = runs_root / str(row(db)["id"]) / "logs" / "attempt-1.log"
    log.parent.mkdir()
    log.write_text("saved earlier\n")
    subprocess.run(["docker", "rm", "-f", *containers(db)], check=True, capture_output=True)
    if rm_reports_missing:  # as some Docker versions do, even with --force
        docker = worker.docker

        def strict_docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
            if args[0] != "rm":
                return docker(*args, check=check)
            output = f"Error: No such container: {args[-1]}"
            if check:
                raise worker.WorkerError(output)
            return subprocess.CompletedProcess(args, 1, output)

        monkeypatch.setattr(worker, "docker", strict_docker)

    for _ in range(2):
        result = mlteam("status", row(db)["run_key"])
        assert result.exit_code == 0, result.output
        assert "Status: failed: the job's container no longer exists" in result.output
    assert mlteam("logs", row(db)["run_key"]).output == "saved earlier\n"
    with db.connect() as connection:
        ends = connection.execute(
            text(
                "SELECT a.state::text, j.status::text, e.status::text, r.state::text "
                "FROM attempts a JOIN logical_jobs j ON j.id = a.logical_job_id "
                "JOIN experiments e ON e.id = j.experiment_id "
                "JOIN reservations r ON r.attempt_id = a.id"
            )
        ).all()
    # Docker's fault, not the agent's.
    assert ends == [("lost", "infrastructure_failed", "infrastructure_failed", "settled")]


@pytest.mark.parametrize("started", [False, True])
def test_cancel_after_an_interrupted_submit_removes_the_container(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch, started: bool
) -> None:
    docker = worker.docker

    def interrupted_docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        if args[0] == "start":
            if started:
                docker(*args, check=check)
            raise KeyboardInterrupt
        return docker(*args, check=check)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "docker", interrupted_docker)
        result = run_step(patch, data, "import time; time.sleep(300)")
    assert result.exit_code == 130
    assert "mlteam cancel" in result.output
    assert row(db)["status"] == "created"
    with db.connect() as connection:
        attempts = connection.execute(text("SELECT state, backend_id FROM attempts")).all()
    assert [tuple(attempt) for attempt in attempts] == [("queued", None)]
    assert len(containers(db)) == 1

    cancelled = mlteam("cancel", row(db)["run_key"])

    assert cancelled.exit_code == 0, cancelled.output
    assert row(db)["status"] == "cancelled"
    assert containers(db) == []
