"""The cap on a run's GPU hours and the time limit of one GPU job. Nothing here has a GPU: a stub
says how long each job has run.
"""

from collections.abc import Callable
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from agentic_ml_team import cli, jobs
from agentic_ml_team.execution import Executor, FitError
from agentic_ml_team.spend import CapError, Caps, GpuCapError
from agentic_ml_team.store import RunStatus
from agentic_ml_team.worker import JobState, JobStatus, Limits
from test_loop import BETTER, Bench, bench, mlteam  # noqa: F401
from test_spend import Desk, StubWorker

pytestmark = pytest.mark.slow  # uses Postgres

HOUR = 3600


@pytest.fixture
def data(tmp_path: Path, freeze: Callable[[Path, str], None]) -> Path:
    path = tmp_path / "titanic.csv"
    path.write_bytes(b"x\n" + b"1\n" * 10)
    freeze(path, "x")
    return path


class Timed(StubWorker):
    """Every job has run for the next of these times when it is first asked about, and has ended by
    then, unless ``endless``.
    """

    def __init__(self, *seconds: float, endless: bool = False) -> None:
        super().__init__()
        self.seconds, self.endless = list(seconds), endless

    def status(self, job_id: str) -> JobStatus:
        if job_id not in self.runtime and self.seconds:
            self.runtime[job_id] = self.seconds.pop(0)
            if not self.endless:
                self.ended.setdefault(job_id, JobState.SUCCEEDED)
        return super().status(job_id)


class GpuDesk(Desk):
    """Runs whose training jobs have the GPU, and are free."""

    def __init__(self, db: Engine, data: Path, worker: StubWorker, hours: float, fit_s: int = 1800):
        super().__init__(db, data, run_cap=10, month_cap=100)
        self.worker = worker
        self.use(hours, fit_s)

    def use(self, hours: float, fit_s: int = 1800, gpu: bool = True) -> None:
        """What a new command has after the settings changed."""
        self.caps = Caps(self.caps.run_usd, self.caps.month_usd, hours, fit_s)
        self.executor = Executor(
            self.db, self.worker, None, self.data.parent / "runs", self.caps, Decimal(0),
            Limits(512, 1, 60), warn=print, prepare=lambda *_: "image", gpu=gpu,
        )  # fmt: skip

    def trained(self, seed: int = 1) -> UUID:
        """A run whose own job, which had no GPU, has succeeded, with three folds to train."""
        run_id = self.run(seed)
        self.worker.ended[self.submit(run_id)] = JobState.SUCCEEDED
        assert self.executor.refresh(run_id).status == RunStatus.SUCCEEDED
        with Session(self.db) as session, session.begin():
            jobs.plan_folds(session, jobs.current(session, run_id).experiment, 3, 1)
        return run_id

    def query(self, sql: str) -> list[dict[str, Any]]:
        with self.db.connect() as connection:
            return [dict(row) for row in connection.execute(text(sql)).mappings()]

    def fits(self) -> list[dict[str, Any]]:
        return self.query(
            "SELECT a.gpu_s, a.state, a.reason, j.fold, j.status FROM attempts a "
            "JOIN logical_jobs j ON j.id = a.logical_job_id WHERE j.split = 'cv' "
            "ORDER BY a.created_at"
        )


def test_hours_add_up_and_then_no_fit_starts(db: Engine, data: Path) -> None:
    worker = Timed()
    desk = GpuDesk(db, data, worker, hours=1)
    run_id, other = desk.trained(1), desk.trained(2)
    worker.seconds = [1200, 2400, 60]

    desk.fit(run_id, fold=0)
    desk.fit(run_id, fold=1)
    before = len(worker.jobs)
    with pytest.raises(GpuCapError, match="not started: used all 1 GPU hours") as refused:
        desk.fit(run_id, fold=2)

    assert "MLTEAM_GPU_CAP_H" in str(refused.value)
    assert not isinstance(refused.value, CapError)  # That one would end the campaign.
    assert len(worker.jobs) == before
    assert [fit["gpu_s"] for fit in desk.fits()] == [1200, 2400]
    with pytest.raises(GpuCapError):
        desk.executor.check_gpu_hours(run_id)
    # Each run has hours of its own.
    desk.executor.check_gpu_hours(other)
    desk.fit(other)


def test_running_out_stops_the_fit_and_a_higher_cap_goes_on(db: Engine, data: Path) -> None:
    worker = Timed()
    desk = GpuDesk(db, data, worker, hours=0.5)
    run_id = desk.trained()
    worker.seconds, worker.endless = [1800], True

    with pytest.raises(GpuCapError, match=r"used all 0\.5 GPU hours"):
        desk.fit(run_id)

    [fit] = desk.fits()
    assert (fit["state"], fit["status"]) == ("failed", "stopped")
    assert fit["reason"] == "used all 0.5 GPU hours of this campaign"
    assert len(worker.cancelled) == 1
    [run] = desk.query("SELECT * FROM runs")
    assert run["status"] == "succeeded"

    desk.use(hours=1)
    worker.seconds, worker.endless = [600], False
    assert desk.fit(run_id).train_s == 600
    assert [fit["gpu_s"] for fit in desk.fits()] == [1800, 600]


def test_scoring_on_the_gpu_counts_too(db: Engine, data: Path) -> None:
    worker = Timed()
    desk = GpuDesk(db, data, worker, hours=0.1)
    run_id = desk.trained()
    worker.seconds = [65, 65]

    desk.executor.count_gpu(run_id, desk.fit(run_id, fold=0).attempt_id, 100)
    desk.executor.check_gpu_hours(run_id)
    second = desk.fit(run_id, fold=1).attempt_id
    desk.executor.count_gpu(run_id, second, 100)
    desk.executor.count_gpu(run_id, second, 30)

    assert [fit["gpu_s"] for fit in desk.fits()] == [165, 195]
    with pytest.raises(GpuCapError, match="not started"):
        desk.fit(run_id, fold=2)


def test_a_gpu_job_gets_its_own_limit_and_no_more_than_is_left(db: Engine, data: Path) -> None:
    worker = Timed()
    desk = GpuDesk(db, data, worker, hours=1, fit_s=1500)
    run_id = desk.trained()
    assert [job.gpu for job in worker.jobs.values()] == [False]
    worker.seconds = [1400, 1400, 10]

    for fold in range(3):
        desk.fit(run_id, fold=fold)

    given = list(worker.jobs.values())[1:]
    assert all(job.gpu for job in given)
    # The last has what is left, and 5 s for a job that nobody watches.
    assert [job.limits.timeout_s for job in given] == [1500, 1500, 805]


def test_a_fit_over_its_limit_is_recorded(db: Engine, data: Path) -> None:
    class Slow(Timed):
        """Stops a job at its limit, as Docker's worker does."""

        def status(self, job_id: str) -> JobStatus:
            limit = self.jobs[job_id].limits.timeout_s
            if self.jobs[job_id].gpu:
                reason = f"exceeded the time limit of {limit} seconds"
                return JobStatus(JobState.FAILED, reason, limit)
            return super().status(job_id)

    desk = GpuDesk(db, data, Slow(), hours=24, fit_s=900)
    run_id = desk.trained()

    with pytest.raises(FitError, match="exceeded the time limit of 900 seconds"):
        desk.fit(run_id)

    [fit] = desk.fits()
    assert (fit["gpu_s"], fit["state"]) == (900, "failed")
    assert fit["status"] == "implementation_failed"
    assert fit["reason"] == "exceeded the time limit of 900 seconds"
    notes = desk.query("SELECT summary FROM notebook_entries WHERE step = 'cross_validate'")
    assert any("exceeded the time limit of 900 seconds" in note["summary"] for note in notes)


def test_jobs_without_the_gpu_use_no_hours(db: Engine, data: Path) -> None:
    worker = Timed()
    desk = GpuDesk(db, data, worker, hours=1)
    run_id = desk.trained()
    worker.seconds = [3600, 9 * HOUR]
    desk.fit(run_id, fold=0)

    desk.use(hours=1, gpu=False)
    desk.executor.check_gpu_hours(run_id)
    desk.fit(run_id, fold=1)

    assert [fit["gpu_s"] for fit in desk.fits()] == [3600, None]


def test_a_job_that_disappears_keeps_the_time_it_had(db: Engine, data: Path) -> None:
    class Vanishing(Timed):
        asked = 0

        def status(self, job_id: str) -> JobStatus:
            if not self.jobs[job_id].gpu:
                return super().status(job_id)
            self.asked += 1
            if self.asked == 1:
                return JobStatus(JobState.RUNNING, None, 700)
            return JobStatus(JobState.FAILED, "the job's container no longer exists", lost=True)

    desk = GpuDesk(db, data, Vanishing(), hours=1)
    run_id = desk.trained()

    with pytest.raises(FitError, match="no longer exists"):
        desk.fit(run_id)

    assert [(fit["gpu_s"], fit["state"]) for fit in desk.fits()] == [(700, "lost")]


# A whole campaign, with the stand-ins of ``test_loop``: each of its jobs takes a second.


def test_a_campaign_out_of_hours_pauses_and_goes_on(
    bench: Bench,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "Executor", partial(Executor, gpu=True))
    monkeypatch.setenv("MLTEAM_MAX_PROPOSALS", "1")
    bench.claude.script("engineer", BETTER)

    def seconds(count: float) -> None:
        monkeypatch.setenv("MLTEAM_GPU_CAP_H", str(count / HOUR))

    # Time for the build on a sample and for one fold.
    seconds(1.5)
    paused = bench.improve()
    assert paused.exit_code == 1, paused.output
    said = " ".join(paused.output.split())
    assert "Paused: not started: used all" in said and "raise MLTEAM_GPU_CAP_H" in said
    first = list(bench.stub.trained)
    assert len(first) == 2 and first[1].startswith("cv-")
    assert bench.outcomes() == ["running"]  # Neither rejected nor counted.
    assert bench.champions() == 1
    asked = bench.claude.nodes()

    # With the same cap it stays paused.
    assert bench.improve().exit_code == 1
    assert bench.stub.trained == first

    seconds(3600)
    ended = bench.improve()
    assert ended.exit_code == 0, ended.output
    assert "The campaign has ended: evaluated all 1 proposals" in ended.output
    assert bench.outcomes() == ["accepted"]
    assert bench.stub.trained[:2] == first
    folds = [name.rsplit("-a", 1)[0] for name in bench.stub.trained]
    assert len(set(folds)) == len(folds)  # Nothing was trained twice.
    assert bench.claude.nodes()[len(asked) :] == ["critique"]
    assert "GPU hours: 0.00" in mlteam("status", bench.key).output


def test_no_model_is_asked_for_ideas_without_hours(
    bench: Bench,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "Executor", partial(Executor, gpu=True))
    with bench.db.begin() as connection:
        connection.execute(text("UPDATE attempts SET gpu_s = 21600 WHERE number = 1"))

    paused = bench.improve()

    assert paused.exit_code == 1, paused.output
    assert "used all 6 GPU hours" in " ".join(paused.output.split())
    assert not set(bench.claude.nodes()) & {"diagnose", "propose", "lead"}
    assert bench.stub.trained == []
