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

from agentic_ml_team.store import ACTIVE, Run, RunStatus, lock_run
from agentic_ml_team.worker import Job, JobState, Limits, Worker

IMAGE = "python:3.12-slim-bookworm"

# Stands in for real work until the agent nodes exist.
PLACEHOLDER_STEP = (
    "python",
    "-c",
    "from pathlib import Path\n"
    "files = [p for p in Path('/data').rglob('*') if p.is_file()]\n"
    "size = sum(p.stat().st_size for p in files)\n"
    "print(f'Read {len(files)} data file(s), {size} bytes')\n",
)


class Executor:
    def __init__(self, engine: Engine, worker: Worker, runs_dir: Path) -> None:
        self._engine = engine
        self._worker = worker
        self._runs_dir = runs_dir

    def submit(self, run_id: UUID, data: Path, limits: Limits) -> Run:
        """Start the run's job, unless that already happened."""

        def change(run: Run) -> None:
            if run.status != RunStatus.CREATED:
                return
            job = Job(_job_name(run), IMAGE, PLACEHOLDER_STEP, data, limits)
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

    def _record_end(self, run: Run) -> None:
        if run.status != RunStatus.RUNNING:
            return
        job = self._worker.status(_job_ref(run))
        if job.state is JobState.RUNNING:
            return
        self._save_logs(run)
        run.status = RunStatus(job.state.value)
        run.status_reason = job.reason

    def _update(self, run_id: UUID, change: Callable[[Run], None]) -> Run:
        with Session(self._engine, expire_on_commit=False) as session, session.begin():
            run = lock_run(session, run_id)
            was_active = run.status in ACTIVE
            change(run)
        # The transaction is committed here. Until then, the job is the only record of its end.
        if was_active and run.status not in ACTIVE:
            self._worker.remove(_job_ref(run))
        return run

    def _save_logs(self, run: Run) -> None:
        output = self._worker.logs(_job_ref(run))
        if output is None:
            return  # Keep whatever was saved before the job disappeared.
        path = self._log_path(run)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output, encoding="utf-8", newline="\n")

    def _log_path(self, run: Run) -> Path:
        return self._runs_dir / str(run.id) / "logs" / f"attempt-{run.attempt}.log"


def _job_name(run: Run) -> str:
    return f"mlteam-{run.id}-{run.attempt}"


def _job_ref(run: Run) -> str:
    return run.job_id or _job_name(run)
