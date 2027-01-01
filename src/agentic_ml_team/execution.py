"""Executing runs: submit a run's job, follow it, and record how it ended.

Each change to a run happens while holding its row lock, so commands working on the same run
at the same time submit its job once and record its end once. The job is the run's current
attempt (see ``jobs``): its state, backend ID, cost and reservation are kept on that attempt.
"""

import math
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from uuid import UUID

from sqlalchemy import Engine, or_, select
from sqlalchemy.orm import Session

from agentic_ml_team import baseline, jobs, neural, notebook
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.neural import NeuralTraining
from agentic_ml_team.packages import PackageError, build_package, prepare_environment
from agentic_ml_team.renaming import rename
from agentic_ml_team.spec import TrainingSettings
from agentic_ml_team.spend import (
    CapError,
    Caps,
    GpuCapError,
    add_compute,
    cap_reached,
    charge_compute,
    check_caps,
    gpu_cap_reached,
    gpu_seconds_left,
    lock_budget,
    remaining,
)
from agentic_ml_team.store import (
    ACTIVE,
    ATTEMPT_ACTIVE,
    Attempt,
    AttemptState,
    Build,
    Experiment,
    JobSplit,
    LogicalJob,
    Outcome,
    Run,
    RunStatus,
    Score,
    Step,
    Training,
    lock_run,
)
from agentic_ml_team.tracking import Tracker, TrackingError
from agentic_ml_team.worker import Job, JobState, JobStatus, Limits, Worker

IMAGE = "python:3.12-slim-bookworm"

# The step of a run that trains nothing. Given the baseline builder's constant, it leaves a model
# package that makes that one prediction for every row.
# Given a hand-built package (`mlteam run --package`), mounted read-only at /package, it leaves
# a copy of that instead. The local backend has other paths, which it gives in the environment.
_PREDICT = """
import argparse, pyarrow as pa, pyarrow.parquet as pq
parser = argparse.ArgumentParser()
parser.add_argument('--input'); parser.add_argument('--output')
args = parser.parse_args()
ids = pq.read_table(args.input).column('mlteam_row_id')
predictions = pa.array([PREDICTION] * len(ids))
pq.write_table(pa.table({'mlteam_row_id': ids, 'prediction': predictions}), args.output)
"""
PLACEHOLDER_STEP = (
    "python",
    "-c",
    "import json, os, sys\n"
    "from pathlib import Path\n"
    "data = Path(os.environ.get('MLTEAM_JOB_DATA', '/data'))\n"
    "output = Path(os.environ.get('MLTEAM_JOB_OUTPUT', '/output'))\n"
    "files = [p for p in data.rglob('*') if p.is_file()]\n"
    "size = sum(p.stat().st_size for p in files)\n"
    "print(f'Read {len(files)} data file(s), {size} bytes')\n"
    "metrics = {'data_files': len(files), 'data_bytes': size}\n"
    "(output / 'metrics.json').write_text(json.dumps(metrics))\n"
    "(output / 'artifacts').mkdir()\n"
    "names = sorted(p.relative_to(data).as_posix() for p in files)\n"
    "(output / 'artifacts' / 'data_files.txt').write_text('\\n'.join(names) + '\\n')\n"
    "if sys.argv[1:2] == ['--package']:\n"
    "    import shutil\n"
    "    shutil.copytree(os.environ.get('MLTEAM_JOB_PACKAGE', '/package'), output / 'package')\n"
    "elif len(sys.argv) > 1:\n"
    "    model = json.loads(sys.argv[1])\n"
    "    package = output / 'package'\n"
    "    package.mkdir()\n"
    "    (package / 'requirements.txt').write_text(f\"pyarrow=={model['pyarrow']}\\n\")\n"
    f"    predict = {_PREDICT!r}\n"
    "    value = repr(model['prediction'])\n"
    "    (package / 'predict.py').write_text(predict.replace('PREDICTION', value))\n",
)

# How far past the caps a job may run if nothing is watching it.
_UNWATCHED_GRACE_S = 5


class FitError(MlteamError):
    """Training on a cross-validation fold failed."""


class StaleAttempt(FitError):
    """Another command replaced or ended this attempt, so nothing it leaves counts."""


@dataclass(frozen=True)
class Fit:
    """A fold's finished training job."""

    attempt_id: UUID
    config_hash: str  # Of the settings it trained with.
    output: Path
    train_s: float


@dataclass(frozen=True)
class Refitted:
    """A champion's finished training on every development row."""

    attempt_id: UUID
    number: int
    output: Path
    train_s: float


@dataclass(frozen=True)
class Tried:
    """How a candidate's code did as a job on the sample."""

    attempt_id: UUID
    number: int
    status: JobStatus
    output: Path
    log: str  # As the job wrote it, so not for agents.


class Executor:
    def __init__(
        self,
        engine: Engine,
        worker: Worker,
        tracker: Tracker | None,
        runs_dir: Path,
        caps: Caps,
        usd_per_hour: Decimal,
        build_limits: Limits,
        warn: Callable[[str], None],
        build: Callable[[Path, str, Limits], str] = build_package,
        prepare: Callable[[str, Limits], str] = prepare_environment,
        gpu: bool = False,
        models: Path | None = None,
        gpu_usd_per_hour: Decimal | None = None,
    ) -> None:
        """Without a ``tracker``, results stay in Postgres and the run's directory. ``build`` turns
        a folder into a model package for the worker's backend, and returns its ID. ``prepare``
        installs requirements, and returns the image of a job that runs with them. With ``gpu``,
        every training job gets the GPU, and counts towards the run's GPU hours (``Caps``).
        ``models`` is the model cache that they all see. A job with the GPU costs
        ``gpu_usd_per_hour``, if that is given, and any other job ``usd_per_hour``.
        """
        self._engine = engine
        self._worker = worker
        self._tracker = tracker
        self._runs_dir = runs_dir
        self._caps = caps
        self._usd_per_hour = usd_per_hour
        self._gpu_usd_per_hour = usd_per_hour if gpu_usd_per_hour is None else gpu_usd_per_hour
        self._build_limits = build_limits
        self._warn = warn
        self._build = build
        self._prepare = prepare
        self._gpu = gpu
        self._models = models

    def submit(
        self,
        run_id: UUID,
        data: Path,
        limits: Limits,
        arguments: tuple[str, ...] = (),
        package: dict[str, str] | None = None,
        training: TrainingSettings | None = None,
    ) -> Run:
        """Start the run's job, unless that already happened.

        ``data`` must hold the frozen training rows only; see ``frozen.training_rows``.
        ``arguments`` are added to the step's command. ``package`` holds a hand-built package's
        files; they are written to the run's directory and mounted read-only at ``/package``,
        so the command line stays short whatever their size. With ``training``, ``package`` holds
        the files of the training job instead (``baseline.job_files``), and the settings are
        recorded with the attempt.
        """
        image = IMAGE
        step: tuple[str, ...] = PLACEHOLDER_STEP
        if training is not None:
            step = baseline.COMMAND
            if self.refresh(run_id).status == RunStatus.CREATED:
                # Before the run is locked, as installing AutoGluon can take minutes.
                image = self._prepare(baseline.requirements(), self._build_limits)

        def change(session: Session, run: Run) -> None:
            if run.status != RunStatus.CREATED:
                return
            records = jobs.current(session, run.id)
            attempt = records.attempt
            gpu = self._gpu and training is not None
            allowed = self._reserve(session, run, attempt, limits, gpu)
            command = (*step, *arguments)
            files = package
            if package is not None and training is not None:
                files = baseline.with_runner(package)
            staged = None if files is None else self._stage(run, files)
            job = Job(
                attempt.submission_id,
                image,
                command,
                data,
                self._output(run),
                allowed,
                package=staged,
                gpu=gpu,
                models=None if training is None else self._models,
            )
            if training is not None:
                session.add(_training_record(attempt, training))
            attempt.backend_id = self._worker.submit(job)
            attempt.state = AttemptState.RUNNING
            jobs.set_outcome(records, Outcome.RUNNING)
            run.status = RunStatus.RUNNING

        return self._update(run_id, change)

    def refresh(self, run_id: UUID) -> Run:
        """Bring the recorded status and cost up to date, and stop the run at a spend cap."""
        return self._update(run_id, self._record_progress)

    def wait(self, run_id: UUID, poll_s: float = 0.5) -> Run:
        while (run := self.refresh(run_id)).status in ACTIVE:
            time.sleep(poll_s)
        return run

    def cancel(self, run_id: UUID) -> Run:
        """Stop the run, unless it has already ended."""

        def change(session: Session, run: Run) -> None:
            self._record_progress(session, run)
            if run.status not in ACTIVE:
                return
            records = jobs.current(session, run.id)
            attempt = records.attempt
            # Even without a recorded backend ID, an interrupted submit may have started the job.
            self._worker.cancel(_job_ref(attempt))
            status = self._worker.status(_job_ref(attempt))
            self._charge(session, run, attempt, status)
            self._save_logs(run, attempt)
            reason = "cancelled by the user"
            jobs.end_attempt(session, attempt, AttemptState.FAILED, reason)
            jobs.set_outcome(records, Outcome.CANCELLED, reason)
            run.status, run.status_reason = RunStatus.CANCELLED, reason

        return self._update(run_id, change)

    def fail(self, run_id: UUID, reason: str, outcome: Outcome) -> Run:
        """Mark a run failed that has no job running: one not started yet, or one whose package
        could not be scored. ``outcome`` says why, for its experiment.
        """

        def change(session: Session, run: Run) -> None:
            if run.status not in (RunStatus.CREATED, RunStatus.SUCCEEDED):
                return
            records = jobs.current(session, run.id)
            if run.status == RunStatus.CREATED:
                # The attempt was never submitted.
                jobs.end_attempt(session, records.attempt, AttemptState.FAILED, reason)
                jobs.set_outcome(records, outcome, reason)
            else:
                # The job did its part; what failed is the experiment.
                records.experiment.status, records.experiment.status_reason = outcome, reason
            run.status, run.status_reason = RunStatus.FAILED, reason

        return self._update(run_id, change)

    def fit(
        self,
        run_id: UUID,
        fold: int,
        seed: int,
        data: Path,
        files: dict[str, str],
        limits: Limits,
        training: TrainingSettings | NeuralTraining,
        config_hash: str,
        poll_s: float = 0.5,
        experiment_id: UUID | None = None,
    ) -> Fit:
        """Train on one cross-validation fold and seed, and wait for it.

        The run itself has succeeded by then and stays so: a fold that fails raises ``FitError``,
        and its next call makes a new attempt. Ctrl+C stops the job. If this process is killed
        instead, the next call goes on with the same job. ``config_hash`` must be that of the
        experiment, or another command has changed its settings since. Without ``experiment_id``,
        the experiment is the run's own, the baseline.

        With ``NeuralTraining`` the job is a neural one: ``files`` and ``data``, then a folder, are
        as in ``neural``, and ``prepare`` must give the neural base image.
        """
        image = self._prepare(files.get("requirements.txt", ""), self._build_limits)
        attempt_id, name = self._submit_fit(
            run_id, fold, seed, data, files, limits, training, config_hash, image, experiment_id
        )
        output = self._runs_dir / str(run_id) / "outputs" / name
        what = f"training on fold {fold + 1} with seed {seed}"
        try:
            while (status := self._follow_fit(run_id, attempt_id, name)) is None:
                time.sleep(poll_s)
        except KeyboardInterrupt:
            self._follow_fit(run_id, attempt_id, name, stop="stopped with Ctrl+C")
            raise
        if status.state is not JobState.SUCCEEDED:
            log = _log_named(self._runs_dir, run_id, name)
            raise FitError(f"{what} {status.reason}. Its log: {log}")
        return Fit(attempt_id, config_hash, output, status.runtime_s)

    @property
    def sandboxed(self) -> bool:
        """Whether jobs run in a sandbox, as code that an agent wrote must (ADR 0011)."""
        return self._worker.sandboxed

    def check_caps(self, run_id: UUID) -> None:
        """Raise ``CapError`` if a spend cap leaves nothing for new work of the run."""
        with Session(self._engine) as session:
            check_caps(session, session.get_one(Run, run_id), self._caps)

    def check_gpu_hours(self, run_id: UUID) -> None:
        """Raise ``GpuCapError`` if the run's training needs the GPU and has no hours left."""
        with Session(self._engine) as session:
            if self._gpu and (reason := gpu_cap_reached(session, run_id, self._caps)) is not None:
                raise GpuCapError(f"not started: {reason}")

    def count_gpu(self, run_id: UUID, attempt_id: UUID, seconds: float) -> None:
        """Count GPU time that scoring an attempt's model took, such as encoding a corpus, towards
        the run's GPU hours. Call it once for each such job, also for one that failed. It stops
        nothing: hours that are used up refuse the next training job.
        """
        with Session(self._engine) as session, session.begin():
            lock_run(session, run_id)
            attempt = session.get_one(Attempt, attempt_id)
            attempt.gpu_s = (attempt.gpu_s or 0) + seconds

    def build(
        self,
        run_id: UUID,
        experiment_id: UUID,
        data: Path,
        files: dict[str, str],
        limits: Limits,
        code: Build,
        poll_s: float = 0.5,
        training: NeuralTraining | None = None,
    ) -> Tried:
        """Run a candidate's training on a sample, and wait for it.

        ``files`` are the job's, with the sample's settings. ``code`` is recorded with the attempt.
        ``training`` is for a neural job, as with ``fit``.
        If this process is killed, the next call goes on with the same job, whatever it is given.
        A job that fails is not an error here, and what it left is judged by the caller.
        """
        image = self._prepare(files.get("requirements.txt", ""), self._build_limits)
        with Session(self._engine) as session, session.begin():
            run = lock_run(session, run_id)
            if run.status != RunStatus.SUCCEEDED:
                raise FitError(f"the run is {run.status}")
            experiment = session.get_one(Experiment, experiment_id)
            records = jobs.build_job(session, run, experiment)
            attempt = records.attempt
            attempt_id, number = attempt.id, attempt.number
            name = _fit_name(records.job, attempt, experiment)
            if attempt.state == AttemptState.QUEUED:
                code.attempt_id = attempt.id
                session.add(code)
                self._start_fit(session, run, records, data, files, limits, image, name, training)
        try:
            while (status := self._follow_fit(run_id, attempt_id, name)) is None:
                time.sleep(poll_s)
        except KeyboardInterrupt:
            self._follow_fit(run_id, attempt_id, name, stop="stopped with Ctrl+C")
            raise
        log = _log_named(self._runs_dir, run_id, name)
        return Tried(
            attempt_id,
            number,
            status,
            self._runs_dir / str(run_id) / "outputs" / name,
            log.read_text(encoding="utf-8") if log.exists() else "",
        )

    def refit(
        self,
        run_id: UUID,
        experiment_id: UUID,
        data: Path,
        files: dict[str, str],
        limits: Limits,
        training: TrainingSettings | NeuralTraining,
        poll_s: float = 0.5,
    ) -> Refitted:
        """Train a champion on every development row, and wait for it.

        As with ``fit``, a job that fails raises ``FitError`` and its next call makes a new
        attempt, and if this process is killed, the next call goes on with the same job.
        """
        image = self._prepare(files.get("requirements.txt", ""), self._build_limits)
        with Session(self._engine) as session, session.begin():
            run = lock_run(session, run_id)
            if run.status != RunStatus.SUCCEEDED:
                raise FitError(f"the run is {run.status}")
            records = jobs.refit_job(session, run, session.get_one(Experiment, experiment_id))
            attempt = records.attempt
            attempt_id, number = attempt.id, attempt.number
            name = _fit_name(records.job, attempt, records.experiment)
            if attempt.state == AttemptState.QUEUED:
                session.add(_training_record(attempt, training))
                self._start_fit(session, run, records, data, files, limits, image, name, training)
        try:
            while (status := self._follow_fit(run_id, attempt_id, name)) is None:
                time.sleep(poll_s)
        except KeyboardInterrupt:
            self._follow_fit(run_id, attempt_id, name, stop="stopped with Ctrl+C")
            raise
        if status.state is not JobState.SUCCEEDED:
            log = _log_named(self._runs_dir, run_id, name)
            raise FitError(
                f"training on all the development rows {status.reason}. Its log: {log}\n"
                "The test set is still sealed. Repeat the command to try again"
            )
        output = self._runs_dir / str(run_id) / "outputs" / name
        return Refitted(attempt_id, number, output, status.runtime_s)

    def refit_output(self, run_id: UUID, records: jobs.Current) -> Path:
        """Where an attempt at a refit left its files, if they are still there."""
        name = _fit_name(records.job, records.attempt, records.experiment)
        return self._runs_dir / str(run_id) / "outputs" / name

    def package(self, folder: Path, tag: str) -> str:
        """Build the model package that a job left in ``folder``, and return its ID."""
        return self._build(folder, tag, self._build_limits)

    def stop_folds(self, session: Session, run: Run, reason: str) -> int:
        """Stop the training of the run's folds, and return how many were in progress. The caller
        must hold the run's row lock.
        """
        attempts = jobs.active_folds(session, jobs.current(session, run.id).experiment)
        return self._stop(session, run, attempts, reason)

    def cancel_folds(self, run_id: UUID) -> int:
        """Stop the folds and builds of a run that has itself succeeded, a proposal's included, and
        return how many were in progress.
        """
        with Session(self._engine) as session, session.begin():
            run = lock_run(session, run_id)
            attempts = jobs.active_jobs(session, run.id)
            return self._stop(session, run, attempts, "cancelled by the user")

    def _stop(self, session: Session, run: Run, attempts: list[Attempt], reason: str) -> int:
        for attempt in attempts:
            self._advance_fit(session, run, attempt, reason, Outcome.CANCELLED)
            self._worker.remove(_job_ref(attempt))
        return len(attempts)

    def price(self, seconds: float) -> Decimal:
        """What a training job that runs this long costs."""
        return self._cost(seconds, self._gpu)

    def _submit_fit(
        self,
        run_id: UUID,
        fold: int,
        seed: int,
        data: Path,
        files: dict[str, str],
        limits: Limits,
        training: TrainingSettings | NeuralTraining,
        config_hash: str,
        image: str,
        experiment_id: UUID | None,
    ) -> tuple[UUID, str]:
        with Session(self._engine) as session, session.begin():
            run = lock_run(session, run_id)
            if run.status != RunStatus.SUCCEEDED:
                raise FitError(f"the run is {run.status}")
            own = jobs.current(session, run.id)
            experiment = own.experiment
            if experiment_id is not None:
                experiment = session.get_one(Experiment, experiment_id)
            if experiment.config_hash != config_hash:
                raise FitError("another command changed the training settings meanwhile")
            records = jobs.fold_job(session, run, fold, seed, experiment)
            if jobs.has_result(session, records.job):
                raise FitError("another command has scored this fold meanwhile")
            if records.attempt.created_at < own.attempt.created_at:
                # Left active by a killed command before the run was retried: other settings.
                self._worker.remove(_job_ref(records.attempt))
                reason = "replaced when the run was retried"
                jobs.end_attempt(session, records.attempt, AttemptState.FAILED, reason)
                records = jobs.fold_job(session, run, fold, seed, experiment)
            attempt = records.attempt
            name = _fit_name(records.job, attempt, records.experiment)
            if attempt.state != AttemptState.QUEUED:
                return attempt.id, name
            session.add(_training_record(attempt, training))
            self._start_fit(session, run, records, data, files, limits, image, name, training)
            return attempt.id, name

    def _start_fit(
        self,
        session: Session,
        run: Run,
        records: jobs.Current,
        data: Path,
        files: dict[str, str],
        limits: Limits,
        image: str,
        name: str,
        training: TrainingSettings | NeuralTraining | None = None,
    ) -> None:
        """Submit a new attempt's training job, unless a cap leaves nothing for it: that raises
        ``CapError``, or ``GpuCapError``. The caller must hold the run's row lock.

        A job that already runs is not checked: its cost is reserved, and ``_follow_fit`` stops it
        if a cap is reached.
        """
        attempt = records.attempt
        allowed = self._reserve(session, run, attempt, limits, self._gpu)
        # This attempt is new, so any job or files under its name are from a submit that was
        # killed before it was recorded, perhaps with other settings. Nothing waits for it.
        output = self._runs_dir / str(run.id) / "outputs" / name
        self._worker.remove(attempt.submission_id)
        label = _fit_label(records.job, attempt, records.experiment)
        for kind in ("inputs", "outputs"):
            for left in (self._runs_dir / str(run.id) / kind).glob(f"{label}-*"):
                shutil.rmtree(left, ignore_errors=True)  # In use if a process outlived it.
        command, started = _runs(training, files)
        job = Job(
            attempt.submission_id,
            image,
            command,
            data,
            output,
            allowed,
            package=self._stage(run, started, name),
            gpu=self._gpu,
            models=self._models,
        )
        try:
            attempt.backend_id = self._worker.submit(job)
        except KeyboardInterrupt:
            self._worker.remove(attempt.submission_id)  # It would run on, with no record.
            raise
        attempt.state = AttemptState.RUNNING
        records.job.status, records.job.status_reason = Outcome.RUNNING, None

    def _follow_fit(
        self, run_id: UUID, attempt_id: UUID, name: str, stop: str | None = None
    ) -> JobStatus | None:
        """Bring the attempt's cost up to date, and once its job ends, record that and return how.
        ``stop`` ends it now, for that reason.
        """
        with Session(self._engine) as session, session.begin():
            run = lock_run(session, run_id)
            attempt = session.get_one(Attempt, attempt_id)
            if attempt.state not in ATTEMPT_ACTIVE:
                if stop is not None:
                    return None
                why = attempt.reason or "it finished"
                raise StaleAttempt(f"another command ended attempt {attempt_id}: {why}")
            ref = _job_ref(attempt)
            status = self._advance_fit(session, run, attempt, stop, Outcome.STOPPED)
            if status is None:
                return None
            cap = self._cap_reached(session, run, attempt)
        self._worker.remove(ref)
        if cap is not None and status.state is not JobState.SUCCEEDED:
            raise cap
        return status

    def _advance_fit(
        self, session: Session, run: Run, attempt: Attempt, stop: str | None, stopped: Outcome
    ) -> JobStatus | None:
        """What ``_follow_fit`` does to the records. ``stopped`` is the fold's outcome if ``stop``
        or a cap ends it.
        """
        job = session.get_one(LogicalJob, attempt.logical_job_id)
        ref = _job_ref(attempt)
        status = self._worker.status(ref)
        cost = self._cost(status.runtime_s, attempt.gpu_s is not None)
        add_compute(session, run, cost - attempt.cost_usd)
        attempt.cost_usd = max(attempt.cost_usd, cost)
        _count_gpu(attempt, status)
        cap = self._cap_reached(session, run, attempt)
        if status.state is JobState.RUNNING:
            if (reason := stop or _reason(cap)) is None:
                return None
            self._worker.cancel(ref)
            status = JobStatus(JobState.FAILED, reason, status.runtime_s)
        output = self._worker.logs(ref)
        if output is not None:
            experiment = session.get_one(Experiment, job.experiment_id)
            path = _log_named(self._runs_dir, run.id, _fit_name(job, attempt, experiment))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(output, encoding="utf-8", newline="\n")
        succeeded = status.state is JobState.SUCCEEDED
        state = AttemptState.FINISHED if succeeded else AttemptState.FAILED
        failed = stopped if stop or cap else Outcome.IMPLEMENTATION_FAILED
        if status.lost:
            state, failed = AttemptState.LOST, Outcome.INFRASTRUCTURE_FAILED
        jobs.end_attempt(session, attempt, state, status.reason)
        if (training := session.get(Training, attempt.id)) is not None:
            training.train_s = status.runtime_s or None
        job.status = Outcome.FINISHED if succeeded else failed
        job.status_reason = status.reason
        if not succeeded and job.split == JobSplit.CV:  # A build's caller says more about it.
            notebook.record(
                session,
                job.experiment_id,
                notebook.EntryKind.RESULT,
                "cross_validate",
                f"Fold {job.fold + 1}, seed {job.seed}, try {attempt.number}: "
                f"training ended early: {status.reason}",
                status=job.status,
            )
        return status

    def note_cut_off(self, run: Run) -> bool:
        """Whether the time limit cut off the training of the run's own model. If so, note it."""
        with Session(self._engine) as session, session.begin():
            lock_run(session, run.id)
            attempt = jobs.current(session, run.id).attempt
            training = session.get_one(Training, attempt.id)
            limit_s = training.time_limit_s
            if not baseline.hit_time_limit(self._output(run), training.train_s or 0, limit_s):
                return False
            notebook.record_cut_off(session, attempt, "run", "The run's own model", limit_s)
        return True

    def logs(self, run: Run) -> str:
        """Return the logs of the run's current attempt."""
        with Session(self._engine) as session:
            attempt = jobs.current(session, run.id).attempt
        return read_logs(self._worker, self._runs_dir, run.id, attempt)

    def publish(self, run: Run) -> None:
        """Copy an ended run's results to MLflow, with the scores of its model package."""
        if self._tracker is None:
            raise TrackingError("MLflow is off. Set MLTEAM_MLFLOW_URL in .env to use it")
        with Session(self._engine) as session:
            # Test scores may be of the champion's own package, and are of one opening only.
            counts = or_(Score.package == run.package, Score.split == "test")
            # Without the losses of the test rows, which stay in Postgres.
            columns = select(Score.split, Score.metric, Score.value, Score.of_baseline)
            recorded = session.execute(columns.where(Score.run_id == run.id, counts))
            scores = {}
            for score in recorded:
                whose = "baseline_" if score.of_baseline else ""
                scores[f"{score.split}_{whose}{score.metric}"] = score.value
        self._tracker.publish(run, self._output(run), scores)

    def try_publish(self, run: Run) -> None:
        """Publish, and if MLflow does not take the results, warn instead of failing: the run
        is recorded in Postgres either way, and ``mlteam publish`` can copy them later.
        Does nothing if MLflow is off.
        """
        if self._tracker is None:
            return
        try:
            self.publish(run)
        except TrackingError as error:
            self._warn(f"{error}. To copy the results later: mlteam publish {run.id}")

    def _record_progress(self, session: Session, run: Run) -> None:
        if run.status != RunStatus.RUNNING:
            return
        records = jobs.current(session, run.id)
        attempt = records.attempt
        job = self._worker.status(_job_ref(attempt))
        self._charge(session, run, attempt, job)
        cap = self._cap_reached(session, run, attempt)
        if job.state is JobState.RUNNING:
            if cap is None:
                return
            self._worker.cancel(_job_ref(attempt))
        self._save_logs(run, attempt)
        if job.state is JobState.SUCCEEDED:
            jobs.end_attempt(session, attempt, AttemptState.FINISHED, None)
            run.status, run.status_reason = RunStatus.SUCCEEDED, None
            jobs.set_outcome(records, Outcome.FINISHED)
            self._record_package(session, run, records)
        else:
            state, reason = AttemptState.FAILED, _reason(cap) or job.reason
            if job.lost:
                state, reason = AttemptState.LOST, job.reason
                outcome = Outcome.INFRASTRUCTURE_FAILED
            elif cap:
                outcome = Outcome.STOPPED
            else:
                # A job that fails on its own runs code the agents chose.
                outcome = Outcome.IMPLEMENTATION_FAILED
            jobs.end_attempt(session, attempt, state, reason)
            jobs.set_outcome(records, outcome, reason)
            run.status, run.status_reason = RunStatus.FAILED, reason

    def _record_package(self, session: Session, run: Run, records: jobs.Current) -> None:
        """Build the package the attempt left in its output, if any, and record it as the
        attempt's result.
        """
        folder = self._output(run) / "package"
        if not folder.exists(follow_symlinks=False):
            return
        try:
            tag = f"mlteam-package:{run.id}-{run.attempt}"
            package = self._build(folder, tag, self._build_limits)
        except PackageError as error:
            run.status, run.status_reason = RunStatus.FAILED, error.summary
            jobs.set_outcome(records, Outcome.INVALID_PACKAGE, error.summary)
            with self._log_path(run).open("a", encoding="utf-8", newline="\n") as log:
                log.write(f"\n{error}\n")
            return
        if jobs.record_result(session, records.attempt, package).authoritative:
            run.package = package

    def _charge(self, session: Session, run: Run, attempt: Attempt, job: JobStatus) -> None:
        """Bring the compute charged for the attempt up to what it has cost so far, and its GPU
        time. Once its job has ended, also record how long a training took.
        """
        _count_gpu(attempt, job)
        cost = self._cost(job.runtime_s, attempt.gpu_s is not None)
        charge_compute(session, run, cost)
        attempt.cost_usd = max(attempt.cost_usd, cost)
        if job.state is not JobState.RUNNING:
            training = session.get(Training, attempt.id)
            if training is not None:
                training.train_s = job.runtime_s or None  # None if the job disappeared

    def _rate(self, gpu: bool) -> Decimal:
        return self._gpu_usd_per_hour if gpu else self._usd_per_hour

    def _cost(self, seconds: float, gpu: bool) -> Decimal:
        hours = Decimal(seconds) / 3600
        return (self._rate(gpu) * hours).quantize(Decimal("0.000001"))

    def _cap_reached(
        self, session: Session, run: Run, attempt: Attempt
    ) -> CapError | GpuCapError | None:
        """Which cap stops the attempt's job, if any. GPU hours stop only a job with the GPU."""
        if (reason := cap_reached(session, run, self._caps)) is not None:
            return CapError(reason)
        if attempt.gpu_s is None:
            return None
        reason = gpu_cap_reached(session, run.id, self._caps)
        return None if reason is None else GpuCapError(reason)

    def _reserve(
        self, session: Session, run: Run, attempt: Attempt, limits: Limits, gpu: bool
    ) -> Limits:
        """Set aside the most that a new attempt's job may cost, and return the job's limits. Raises
        ``CapError`` if nothing is left, or ``GpuCapError`` if it needs the GPU and no hours are
        left. The caller must hold the run's row lock, and submits the job in the same transaction.
        """
        if self._rate(gpu) > 0:  # Free jobs reserve nothing, so they need not take turns.
            lock_budget(session)
        check_caps(session, run, self._caps)
        # An LLM call of another run may have been charged since the check.
        left = max(remaining(session, run, self._caps), Decimal(0))
        if gpu:
            limits = self._gpu_limits(session, run, limits)
            attempt.gpu_s = 0
        allowed = replace(limits, timeout_s=self._affordable_s(left, limits, gpu))
        # Never more than is left: a job that is watched is stopped at the cap, before the grace.
        jobs.reserve(session, run, attempt, min(self._cost(allowed.timeout_s, gpu), left))
        return allowed

    def _gpu_limits(self, session: Session, run: Run, limits: Limits) -> Limits:
        """Hold a job with the GPU to the limit for one, and to the hours that are left. As in
        ``_affordable_s``, the latter only matters if nothing watches the job.
        """
        if (reason := gpu_cap_reached(session, run.id, self._caps)) is not None:
            raise GpuCapError(f"not started: {reason}")
        timeout_s = min(limits.timeout_s, self._caps.gpu_fit_s or limits.timeout_s)
        left_s = gpu_seconds_left(session, run.id, self._caps)
        if left_s < timeout_s:
            timeout_s = min(timeout_s, math.ceil(left_s) + _UNWATCHED_GRACE_S)
        return replace(limits, timeout_s=timeout_s)

    def _affordable_s(self, left: Decimal, limits: Limits, gpu: bool) -> int:
        """Shorten the time limit to what is left under the caps.

        Normally ``refresh`` stops the job at a cap. This bounds the spend if mlteam dies.
        """
        if self._rate(gpu) == 0:
            return limits.timeout_s
        affordable = left / self._rate(gpu) * 3600
        return min(limits.timeout_s, math.ceil(affordable) + _UNWATCHED_GRACE_S)

    def _update(self, run_id: UUID, change: Callable[[Session, Run], None]) -> Run:
        with Session(self._engine, expire_on_commit=False) as session, session.begin():
            run = lock_run(session, run_id)
            was_active = run.status in ACTIVE
            before = jobs.current(session, run.id).experiment.status
            change(session, run)
            # Everything the change wrote is flushed by the commit, together.
            with session.no_autoflush:
                records = jobs.current(session, run.id)
                job_ref = _job_ref(records.attempt)
                if records.experiment.status not in (before, Outcome.PENDING, Outcome.RUNNING):
                    _note_end(session, run, records.experiment, before)
        # The transaction is committed here. Until then, the job is the only record of its end.
        if was_active and run.status not in ACTIVE:
            self._worker.remove(job_ref)
            # The run's end is already recorded, and its results are safe on disk.
            self.try_publish(run)
        return run

    def _save_logs(self, run: Run, attempt: Attempt) -> None:
        output = self._worker.logs(_job_ref(attempt))
        if output is None:
            return  # Keep whatever was saved before the job disappeared.
        path = self._log_path(run)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output, encoding="utf-8", newline="\n")

    def _stage(self, run: Run, files: dict[str, str], name: str | None = None) -> Path:
        """Write a hand-built package's or a training's files where the job can mount them.

        An interrupted submit may have started the job, which then has the folder mounted. So a
        folder that is there is never changed: it is used again if it holds the same files.
        """
        folder = self._inputs(run, name or f"attempt-{run.attempt}")
        wanted = {Path(name).name: content.encode("utf-8") for name, content in files.items()}
        if folder.exists():
            if {path.name: path.read_bytes() for path in folder.iterdir()} != wanted:
                raise MlteamError(
                    f"the files of this attempt's job have changed since it was first submitted, "
                    f"and it may be running with those in {folder}. Undo the change, or cancel "
                    f"the run: mlteam cancel {run.id}"
                )
            return folder
        # Renamed once complete, so that an interrupted write is never taken for the real one.
        partial = folder.with_name("package.partial")
        if partial.exists():
            shutil.rmtree(partial)  # No job is ever given this one.
        partial.mkdir(parents=True)
        for name, content in wanted.items():
            (partial / name).write_bytes(content)
        rename(partial, folder)
        return folder

    def _inputs(self, run: Run, name: str) -> Path:
        return self._runs_dir / str(run.id) / "inputs" / name / "package"

    def _output(self, run: Run) -> Path:
        return self._runs_dir / str(run.id) / "outputs" / f"attempt-{run.attempt}"

    def _log_path(self, run: Run) -> Path:
        return _log_file(self._runs_dir, run.id, run.attempt)


def _reason(cap: CapError | GpuCapError | None) -> str | None:
    """What the records say about work that a cap stopped."""
    if cap is None:
        return None
    return cap.reason if isinstance(cap, GpuCapError) else str(cap)


def _count_gpu(attempt: Attempt, job: JobStatus) -> None:
    """Bring the attempt's GPU time up to date. A job that disappeared reports none, and what was
    counted before then stays.
    """
    if attempt.gpu_s is not None:
        attempt.gpu_s = max(attempt.gpu_s, job.runtime_s)


def _note_end(session: Session, run: Run, experiment: Experiment, before: Outcome) -> None:
    """Put how the experiment ended, or that its job finished, in the notebook. ``before`` is its
    status until now.
    """
    outcome, reason = experiment.status, experiment.status_reason or "no reason was recorded"
    note = None
    if outcome == Outcome.FINISHED:
        left = "left no model package" if run.package is None else "left a model package"
        summary = f"The job finished and {left}"
    elif before in (Outcome.FINISHED, Outcome.EVALUATED) and outcome != Outcome.STOPPED:
        # It failed in scoring, so the reason is the evaluator's, which agents never see.
        summary, note = "Scoring the model package failed", reason
    else:
        summary = reason
    step = session.scalar(
        select(Step.name).where(Step.run_id == run.id).order_by(Step.started_at.desc()).limit(1)
    )
    notebook.record(
        session,
        experiment.id,
        notebook.EntryKind.RESULT,
        step or "start",
        summary,
        status=outcome,
        private_note=note,
    )


def read_logs(worker: Worker, runs_dir: Path, run_id: UUID, attempt: Attempt) -> str:
    """The logs of one attempt of a run: from the worker while its job runs, then as saved."""
    if attempt.state == AttemptState.RUNNING:
        output = worker.logs(_job_ref(attempt))
        if output is not None:
            return output
    path = _log_file(runs_dir, run_id, attempt.number)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def read_job_logs(
    worker: Worker, runs_dir: Path, run_id: UUID, job: LogicalJob, attempt: Attempt,
    experiment: Experiment,
) -> str:  # fmt: skip
    """The same for any of the run's jobs, such as a fold or a candidate's code on a sample."""
    if job.split == JobSplit.HOLDOUT:
        return read_logs(worker, runs_dir, run_id, attempt)
    if attempt.state in ATTEMPT_ACTIVE and (output := worker.logs(_job_ref(attempt))) is not None:
        return output
    path = _log_named(runs_dir, run_id, _fit_name(job, attempt, experiment))
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _log_file(runs_dir: Path, run_id: UUID, number: int) -> Path:
    return _log_named(runs_dir, run_id, f"attempt-{number}")


def _log_named(runs_dir: Path, run_id: UUID, name: str) -> Path:
    return runs_dir / str(run_id) / "logs" / f"{name}.log"


def _fit_label(job: LogicalJob, attempt: Attempt, experiment: Experiment) -> str:
    if job.split in (JobSplit.BUILD, JobSplit.FINAL):
        return f"{job.split}-x{experiment.number}-a{attempt.number}"
    # The baseline's names have no number. A proposal's do, as they share the run's folders.
    of = "" if experiment.number == 1 else f"x{experiment.number}-"
    return f"cv-{of}f{job.fold}-s{job.seed}-a{attempt.number}"


def _fit_name(job: LogicalJob, attempt: Attempt, experiment: Experiment) -> str:
    """What a fold's files are named after. It has the attempt's own ID, as its number is used
    again if a submit is killed before the attempt is recorded. A process that such a submit left
    behind then never shares a folder with the attempt that replaces it.
    """
    return f"{_fit_label(job, attempt, experiment)}-{attempt.id.hex[:8]}"


def _runs(
    training: TrainingSettings | NeuralTraining | None, files: dict[str, str]
) -> tuple[tuple[str, ...], dict[str, str]]:
    """The command of a training job with these settings, and its files with mlteam's runner."""
    if isinstance(training, NeuralTraining):
        return neural.command(training.time_limit_s), neural.with_runner(files)
    return baseline.COMMAND, baseline.with_runner(files)


def _training_record(attempt: Attempt, training: TrainingSettings | NeuralTraining) -> Training:
    if isinstance(training, NeuralTraining):
        return Training(
            attempt_id=attempt.id,
            preset="fine-tune",
            time_limit_s=training.time_limit_s,
            dropped_columns=[],
            reason=training.reason,
            settings=training.settings,
        )
    return Training(
        attempt_id=attempt.id,
        preset=training.preset,
        time_limit_s=training.time_limit_s,
        dropped_columns=[c.model_dump() for c in training.drop_columns],
        reason=training.reason,
    )


def _job_ref(attempt: Attempt) -> str:
    return attempt.backend_id or attempt.submission_id
