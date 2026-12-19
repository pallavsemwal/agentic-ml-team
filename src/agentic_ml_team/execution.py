"""Executing runs: submit a run's job, follow it, and record how it ended.

Each change to a run happens while holding its row lock, so commands working on the same run
at the same time submit its job once and record its end once.
"""

import time
from collections.abc import Callable
from pathlib import Path
from uuid import UUID

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from agentic_ml_team.packages import PackageError, build_package
from agentic_ml_team.store import ACTIVE, Run, RunStatus, lock_run
from agentic_ml_team.tracking import Tracker, TrackingError
from agentic_ml_team.worker import Job, JobState, Limits, Worker

IMAGE = "python:3.12-slim-bookworm"

# Stands in for real work until the agent nodes exist.
PLACEHOLDER_STEP = (
    "python",
    "-c",
    "import json\n"
    "from pathlib import Path\n"
    "files = [p for p in Path('/data').rglob('*') if p.is_file()]\n"
    "size = sum(p.stat().st_size for p in files)\n"
    "print(f'Read {len(files)} data file(s), {size} bytes')\n"
    "metrics = {'data_files': len(files), 'data_bytes': size}\n"
    "Path('/output/metrics.json').write_text(json.dumps(metrics))\n"
    "Path('/output/artifacts').mkdir()\n"
    "names = sorted(p.relative_to('/data').as_posix() for p in files)\n"
    "Path('/output/artifacts/data_files.txt').write_text('\\n'.join(names) + '\\n')\n",
)


class Executor:
    def __init__(
        self,
        engine: Engine,
        worker: Worker,
        tracker: Tracker,
        runs_dir: Path,
        warn: Callable[[str], None],
    ) -> None:
        self._engine = engine
        self._worker = worker
        self._tracker = tracker
        self._runs_dir = runs_dir
        self._warn = warn

    def submit(self, run_id: UUID, data: Path, limits: Limits) -> Run:
        """Start the run's job, unless that already happened.

        ``data`` must hold the frozen training rows only; see ``frozen.training_rows``.
        """

        def change(run: Run) -> None:
            if run.status != RunStatus.CREATED:
                return
            job = Job(_job_name(run), IMAGE, PLACEHOLDER_STEP, data, self._output(run), limits)
            run.job_id = self._worker.submit(job)
            run.status = RunStatus.RUNNING

        return self._update(run_id, change)

    def refresh(self, run_id: UUID) -> Run:
        """Bring the recorded status up to date with the worker."""
        return self._update(run_id, self._record_end)

    def wait(self, run_id: UUID, poll_s: float = 0.5) -> Run:
        while (run := self.refresh(run_id)).status in ACTIVE:
            time.sleep(poll_s)
        return run

    def cancel(self, run_id: UUID) -> Run:
        """Stop the run, unless it has already ended."""

        def change(run: Run) -> None:
            self._record_end(run)
            if run.status not in ACTIVE:
                return
            # Even without a recorded job ID, an interrupted submit may have started the job.
            self._worker.cancel(_job_ref(run))
            self._save_logs(run)
            run.status = RunStatus.CANCELLED
            run.status_reason = "cancelled by the user"

        return self._update(run_id, change)

    def logs(self, run: Run) -> str:
        """Return the logs of the run's current attempt."""
        if run.status == RunStatus.RUNNING:
            output = self._worker.logs(_job_ref(run))
            if output is not None:
                return output
        path = self._log_path(run)
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def publish(self, run: Run) -> None:
        """Copy an ended run's results to MLflow."""
        self._tracker.publish(run, self._output(run))

    def _record_end(self, run: Run) -> None:
        if run.status != RunStatus.RUNNING:
            return
        job = self._worker.status(_job_ref(run))
        if job.state is JobState.RUNNING:
            return
        self._save_logs(run)
        run.status = RunStatus(job.state.value)
        run.status_reason = job.reason
        if job.state is JobState.SUCCEEDED:
            self._record_package(run)

    def _record_package(self, run: Run) -> None:
        """Build the package the run left in its output, if any, and tie it to the run."""
        folder = self._output(run) / "package"
        if not folder.exists(follow_symlinks=False):
            return
        try:
            run.package = build_package(folder, f"mlteam-package:{run.id}-{run.attempt}")
        except PackageError as error:
            run.status, run.status_reason = RunStatus.FAILED, error.summary
            with self._log_path(run).open("a", encoding="utf-8", newline="\n") as log:
                log.write(f"\n{error}\n")

    def _update(self, run_id: UUID, change: Callable[[Run], None]) -> Run:
        with Session(self._engine, expire_on_commit=False) as session, session.begin():
            run = lock_run(session, run_id)
            was_active = run.status in ACTIVE
            change(run)
        # The transaction is committed here. Until then, the job is the only record of its end.
        if was_active and run.status not in ACTIVE:
            self._worker.remove(_job_ref(run))
            try:
                self.publish(run)
            except TrackingError as error:
                # The run's end is already recorded, and its results are safe on disk.
                self._warn(f"{error}. To copy the results later: mlteam publish {run.id}")
        return run

    def _save_logs(self, run: Run) -> None:
        output = self._worker.logs(_job_ref(run))
        if output is None:
            return  # Keep whatever was saved before the job disappeared.
        path = self._log_path(run)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output, encoding="utf-8", newline="\n")

    def _output(self, run: Run) -> Path:
        return self._runs_dir / str(run.id) / "outputs" / f"attempt-{run.attempt}"

    def _log_path(self, run: Run) -> Path:
        return self._runs_dir / str(run.id) / "logs" / f"attempt-{run.attempt}.log"


def _job_name(run: Run) -> str:
    return f"mlteam-{run.id}-{run.attempt}"


def _job_ref(run: Run) -> str:
    return run.job_id or _job_name(run)
