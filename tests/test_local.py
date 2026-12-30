"""The local backend, which runs jobs and model packages without Docker."""

import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn
from uuid import UUID

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, text
from typer.testing import CliRunner

from agentic_ml_team import local_job, packages, worker
from agentic_ml_team.cli import app
from agentic_ml_team.config import Settings
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.evaluator import Evaluator
from agentic_ml_team.execution import Executor
from agentic_ml_team.local import LocalPackages, LocalWorker
from agentic_ml_team.packages import PackageError
from agentic_ml_team.store import Run
from agentic_ml_team.worker import Job, JobState, JobStatus, Limits, run_job

# Predicts x > 0, which is wrong for every tenth row of the data.
PREDICT = """
import argparse, pyarrow as pa, pyarrow.parquet as pq
parser = argparse.ArgumentParser()
parser.add_argument('--input'); parser.add_argument('--output')
args = parser.parse_args()
table = pq.read_table(args.input)
assert table.column_names == ['x', 'mlteam_row_id'], table.column_names
predictions = [int(x > 0) for x in table.column('x').to_pylist()]
ids = table.column('mlteam_row_id')
pq.write_table(pa.table({'mlteam_row_id': ids, 'prediction': predictions}), args.output)
"""


@pytest.fixture(autouse=True)
def no_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: str, check: bool = True) -> NoReturn:
        pytest.fail(f"docker {args[0]} was called in local mode")

    monkeypatch.setattr(worker, "docker", refuse)
    monkeypatch.setattr(packages, "docker", refuse)


@pytest.fixture
def table() -> pa.Table:
    x = np.arange(50) - 25
    y = (x > 0).astype(int)
    y[::10] = 1 - y[::10]
    return pa.table({"x": x, "survived": y})


@pytest.fixture
def package(tmp_path: Path) -> Path:
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "predict.py").write_text(PREDICT, encoding="utf-8")
    (folder / "requirements.txt").write_text(f"pyarrow=={pa.__version__}\n", encoding="utf-8")
    return folder


@pytest.fixture
def local(tmp_path: Path) -> LocalWorker:
    return LocalWorker(tmp_path / "l", LocalPackages(tmp_path / "l"))


def job(tmp_path: Path, code: str, timeout_s: int = 30) -> Job:
    data = tmp_path / "train.csv"
    data.write_text("x\n1\n")
    (tmp_path / "test.csv").write_text("sealed")
    command = ("python", "-c", code, "/data/train.csv", "not/data")
    return Job("job", "unused", command, data, tmp_path / "out", Limits(512, 1, timeout_s))


@pytest.mark.slow  # installs pyarrow from PyPI
def test_tiny_package_is_scored(tmp_path: Path, package: Path, table: pa.Table) -> None:
    built = LocalPackages(tmp_path / "l")
    image = built.build(package, "unused")
    evaluator = Evaluator(
        LocalWorker(tmp_path / "l", built), tmp_path / "work", Limits(512, 1, 60), built.resolve
    )

    assert evaluator.resolve(image) == image
    assert evaluator.score(image, table, np.arange(50), "survived", "accuracy") == 0.9

    # The ID names the exact files, so a package that changed is not scored under it.
    [kept] = (tmp_path / "l" / "packages").iterdir()
    (kept / "predict.py").write_text(PREDICT + "# changed", encoding="utf-8")
    with pytest.raises(PackageError, match="have changed"):
        evaluator.resolve(image)


@pytest.mark.slow  # installs pyarrow from PyPI
def test_data_with_only_a_target_is_scored(tmp_path: Path, package: Path) -> None:
    """Every row reaches the package, though it has nothing but its ID."""
    code = PREDICT.replace("['x', 'mlteam_row_id']", "['mlteam_row_id']")
    code = code.replace("int(x > 0) for x in table.column('x')", "1 for _ in table.column(0)")
    (package / "predict.py").write_text(code, encoding="utf-8")
    built = LocalPackages(tmp_path / "l")
    image = built.build(package, "unused")
    evaluator = Evaluator(
        LocalWorker(tmp_path / "l", built), tmp_path / "work", Limits(512, 1, 60), built.resolve
    )
    only_target = pa.table({"survived": [1, 1, 1, 0]})

    assert evaluator.score(image, only_target, np.arange(4), "survived", "accuracy") == 0.75


def test_run_is_recorded_without_docker_or_mlflow(
    db: Engine,
    runs_root: Path,
    tmp_path: Path,
    table: pa.Table,
    freeze: Callable[[Path, str], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLTEAM_WORKER_BACKEND", "local")
    monkeypatch.delenv("MLTEAM_MLFLOW_URL")
    monkeypatch.chdir(tmp_path)  # no .env here, which could turn MLflow on
    data = tmp_path / "titanic.parquet"
    pq.write_table(table, data)
    freeze(data, "survived")

    result = CliRunner().invoke(app, ["run", "--data", str(data), "--brief", "b"])

    assert result.exit_code == 0, result.output
    assert "no sandbox and no network block" in result.output
    assert result.output.count("MLflow is off") == 1
    assert "Validation: accuracy" in result.output
    with db.connect() as connection:
        run = connection.execute(text("SELECT * FROM runs")).one()
        score = connection.execute(text("SELECT * FROM scores")).one()
    assert (run.status, score.run_id, score.package) == ("succeeded", run.id, run.package)
    assert run.package.startswith("local:")
    assert list((runs_root / ".local" / "jobs").iterdir()) == []
    logs = CliRunner().invoke(app, ["logs", str(run.id)])
    assert "Read 1 data file(s)" in logs.output
    published = CliRunner().invoke(app, ["publish", str(run.id)])
    assert published.exit_code == 1
    assert "MLflow is off" in published.output

    # Its code is mlteam's own, so the final test needs no sandbox either.
    final = ["final-test", str(run.id)]
    assert "needs your approval" in CliRunner().invoke(app, final).output
    assert CliRunner().invoke(app, ["approve", str(run.id)]).exit_code == 0
    tested = CliRunner().invoke(app, final)
    assert tested.exit_code == 0, tested.output
    assert "accuracy on test" in tested.output


def test_job_gets_its_files_and_no_secrets(
    tmp_path: Path, local: LocalWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "secret-key")
    code = """
import os, sys
from pathlib import Path
data = Path(os.environ['MLTEAM_JOB_DATA'])
print([p.name for p in data.iterdir()], Path(sys.argv[1]).read_text().split(), sys.argv[2])
print('secret-key' in os.environ.values())
Path(sys.argv[1]).write_text('changed')
(Path(os.environ['MLTEAM_JOB_OUTPUT']) / 'made').write_text('here')
"""

    status, logs = run_job(local, job(tmp_path, code))

    assert status.state is JobState.SUCCEEDED, logs
    assert logs.splitlines() == ["['train.csv'] ['x', '1'] not/data", "False"]
    assert (tmp_path / "out" / "made").read_text() == "here"
    assert (tmp_path / "train.csv").read_text() == "x\n1\n"
    assert local.logs("job") is None


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("raise SystemExit(3)", "exited with code 3"),
        ("import time; time.sleep(60)", "exceeded the time limit of 1 seconds"),
    ],
)
def test_failures_are_reported(tmp_path: Path, local: LocalWorker, code: str, reason: str) -> None:
    status, _ = run_job(local, job(tmp_path, code, timeout_s=1 if "sleep" in code else 30))

    assert (status.state, status.reason) == (JobState.FAILED, reason)
    assert status.runtime_s < 20


def test_job_is_submitted_once_and_can_be_cancelled_by_another_worker(
    tmp_path: Path, local: LocalWorker
) -> None:
    started = job(tmp_path, "import time; print('started'); time.sleep(60)")
    assert local.submit(started) == local.submit(started) == "job"
    assert local.status("job").state is JobState.RUNNING

    other = LocalWorker(tmp_path / "l", LocalPackages(tmp_path / "l"))
    other.cancel("job")

    status = local.status("job")
    assert (status.state, status.reason) == (JobState.FAILED, "was cancelled")
    local.remove("job")
    gone = JobStatus(JobState.FAILED, "the job's process no longer exists", lost=True)
    assert local.status("job") == gone


def test_removed_job_leaves_no_folder_while_its_supervisor_exits(
    tmp_path: Path, local: LocalWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    supervisors: list[subprocess.Popen[bytes]] = []
    start = subprocess.Popen

    def slow_to_exit(command: list[str], **options: Any) -> subprocess.Popen[bytes]:
        code = (
            "import sys, time; from pathlib import Path; from agentic_ml_team import local_job; "
            "local_job.supervise(Path(sys.argv[1])); time.sleep(60)"
        )
        supervisors.append(start([sys.executable, "-c", code, command[-1]], **options))
        return supervisors[-1]

    monkeypatch.setattr(subprocess, "Popen", slow_to_exit)
    try:
        status, logs = run_job(local, job(tmp_path, "print(1)"))

        assert status.state is JobState.SUCCEEDED, logs
        assert supervisors[0].poll() is None
        assert not (tmp_path / "l" / "jobs" / "job").exists()
    finally:
        for supervisor in supervisors:
            supervisor.kill()
            supervisor.wait()


# Windows refuses to open a file while it is being swapped in, and to swap one that is open.


def deny(monkeypatch: pytest.MonkeyPatch, method: str, name: str, times: int) -> list[Path]:
    """Refuse the first ``times`` uses of a Path method on a file. Returns the refused ones."""
    refused: list[Path] = []
    real = getattr(Path, method)

    def flaky(self: Path, *args: Any, **options: Any) -> Any:
        if self.name == name and len(refused) < times:
            refused.append(self)
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **options)

    monkeypatch.setattr(Path, method, flaky)
    return refused


def test_result_that_windows_is_still_putting_in_place_is_read_after_a_moment(
    tmp_path: Path, local: LocalWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = deny(monkeypatch, "read_text", local_job.RESULT, times=3)
    status, logs = run_job(local, job(tmp_path, "print(1)"))
    assert status.state is JobState.SUCCEEDED, logs
    assert len(refused) == 3


def test_state_is_written_once_nobody_has_the_file_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = deny(monkeypatch, "replace", "result.partial", times=3)
    local_job.write_json(tmp_path / local_job.RESULT, {"code": 0})
    assert len(refused) == 3
    assert local_job.read_json(tmp_path / local_job.RESULT) == {"code": 0}


@pytest.mark.parametrize("method", ["read_text", "replace"])
def test_file_that_stays_out_of_reach_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    path = tmp_path / local_job.RESULT
    local_job.write_json(path, {"code": 0})
    monkeypatch.setattr(local_job, "FILE_WAIT_S", 0.1)
    name = path.name if method == "read_text" else "result.partial"
    refused = deny(monkeypatch, method, name, times=1000)
    with pytest.raises(PermissionError):
        if method == "read_text":
            local_job.read_json(path)
        else:
            local_job.write_json(path, {"code": 1})
    assert len(refused) > 1


def test_state_can_be_read_while_it_is_written(tmp_path: Path) -> None:
    """The real race. Without the wait it fails on Windows, within a few of these."""
    path = tmp_path / local_job.RESULT
    local_job.write_json(path, {"at": 0})
    errors: list[OSError] = []

    def write() -> None:
        try:
            for number in range(200):
                local_job.write_json(path, {"at": number})
        except OSError as error:
            errors.append(error)

    writer = threading.Thread(target=write)
    writer.start()
    try:
        while writer.is_alive():
            assert local_job.read_json(path)["at"] in range(200)
    finally:
        writer.join()
    assert errors == []


def stage(runs_dir: Path, files: dict[str, str]) -> Path:
    """What a submit does with the files of its job, without the database."""
    executor = Executor.__new__(Executor)
    executor._runs_dir = runs_dir
    return executor._stage(Run(id=UUID(int=1), attempt=1), files)


def test_resubmitted_files_are_reused_and_never_replaced(tmp_path: Path) -> None:
    files = {"predict.py": "print(1)\n", "requirements.txt": ""}
    folder = stage(tmp_path, files)
    before = {path.name: path.stat() for path in [folder, *folder.iterdir()]}

    assert stage(tmp_path, files) == folder

    for changed in ({**files, "predict.py": "print(2)\n"}, {"predict.py": "print(1)\n"}):
        with pytest.raises(MlteamError, match="mlteam cancel"):
            stage(tmp_path, changed)
    after = {path.name: path.stat() for path in [folder, *folder.iterdir()]}
    assert {name: (s.st_ino, s.st_mtime_ns) for name, s in after.items()} == {
        name: (s.st_ino, s.st_mtime_ns) for name, s in before.items()
    }
    assert (folder / "predict.py").read_text() == "print(1)\n"


def test_submit_interrupted_while_writing_files_can_be_repeated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {"predict.py": "print(1)\n", "requirements.txt": ""}
    write = Path.write_bytes

    def interrupted(path: Path, content: bytes) -> int:
        if path.name == "requirements.txt":
            raise KeyboardInterrupt
        return write(path, content)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", interrupted)
        with pytest.raises(KeyboardInterrupt):
            stage(tmp_path, files)

    folder = stage(tmp_path, files)
    assert {path.name: path.read_text() for path in folder.iterdir()} == files


@pytest.mark.parametrize("vanished", ["training", "scoring"])
def test_vanished_job_is_an_infrastructure_failure(
    db: Engine,
    runs_root: Path,
    tmp_path: Path,
    table: pa.Table,
    freeze: Callable[[Path, str], None],
    monkeypatch: pytest.MonkeyPatch,
    vanished: str,
) -> None:
    monkeypatch.setenv("MLTEAM_WORKER_BACKEND", "local")
    data = tmp_path / "titanic.parquet"
    pq.write_table(table, data)
    freeze(data, "survived")
    submit = LocalWorker.submit

    def submit_and_vanish(self: LocalWorker, job: Job) -> str:
        job_id = submit(self, job)
        if job.name.startswith("mlteam-evaluation-") == (vanished == "scoring"):
            self.remove(job_id)
        return job_id

    monkeypatch.setattr(LocalWorker, "submit", submit_and_vanish)

    result = CliRunner().invoke(app, ["run", "--data", str(data), "--brief", "b"])

    assert result.exit_code == 1, result.output
    assert "no longer exists" in result.output
    with db.connect() as connection:
        ends = connection.execute(
            text(
                "SELECT a.state::text, j.status::text, e.status::text, r.state::text "
                "FROM attempts a JOIN logical_jobs j ON j.id = a.logical_job_id "
                "JOIN experiments e ON e.id = j.experiment_id "
                "JOIN reservations r ON r.attempt_id = a.id"
            )
        ).all()
    trained = ("lost", "infrastructure_failed") if vanished == "training" else ("finished",) * 2
    assert ends == [(*trained, "infrastructure_failed", "settled")]


def test_docker_is_the_default_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLTEAM_WORKER_BACKEND")
    monkeypatch.delenv("MLTEAM_MLFLOW_URL", raising=False)
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql+psycopg://unused")
    settings = Settings(_env_file=None)

    assert (settings.worker_backend, settings.mlflow_url) == ("docker", None)


def test_docker_images_are_refused(tmp_path: Path) -> None:
    with pytest.raises(PackageError, match="MLTEAM_WORKER_BACKEND=docker"):
        LocalPackages(tmp_path).resolve("sha256:" + "0" * 64)
