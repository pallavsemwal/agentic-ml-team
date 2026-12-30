"""Job records: experiments, logical jobs, attempts, results and spend reservations (ADR 0009).

A run tests experiments. An experiment's logical jobs are keyed by (experiment, fold, seed), and
each try at one is an attempt row under it, so a retry never changes the job's key. The first
experiment is the run key's hypothesis. It has one logical job on the frozen holdout split, which
the run's own attempts and status follow, and, if its model gives probabilities, one for each fold
and seed of cross-validation (``cross_validation``). The others are proposals (``loop``): they have
folds and a build, but no holdout job, so ``current`` never returns one.

Callers hold the run's row lock (``store.lock_run``), so changes to a run's jobs happen one at a
time. Postgres still refuses a second authoritative result for a logical job on its own.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import ColumnElement, func, select, update
from sqlalchemy.orm import Session

from agentic_ml_team import notebook
from agentic_ml_team.store import (
    ATTEMPT_ACTIVE,
    Attempt,
    AttemptState,
    Champion,
    EvaluationRules,
    Experiment,
    JobSplit,
    LogicalJob,
    Outcome,
    Reservation,
    ReservationState,
    Result,
    Run,
)

# The one fold of the holdout split.
HOLDOUT_FOLD = 0


@dataclass(frozen=True)
class Current:
    """A run's experiment, one of its logical jobs and that job's latest attempt."""

    experiment: Experiment
    job: LogicalJob
    attempt: Attempt


def submission_id(run_id: UUID, experiment: Experiment, job: LogicalJob, number: int) -> str:
    """The attempt's deterministic name at the backend. Its run comes first, so the backend's
    jobs for a run are easy to find.
    """
    split = "" if job.split == JobSplit.HOLDOUT else f"-{job.split}"
    return f"mlteam-{run_id}-x{experiment.number}{split}-f{job.fold}-s{job.seed}-a{number}"


def record_experiment(session: Session, run: Run, *, hypothesis: str, seed: int) -> Current:
    """Record a new run's one experiment, its logical job and the job's first attempt."""
    rules = session.get_one(EvaluationRules, run.data_hash)
    experiment = Experiment(
        id=uuid4(),
        run_id=run.id,
        number=1,
        hypothesis=hypothesis,
        data_hash=run.data_hash,
        folds_hash=rules.folds_hash,
        test_hash=rules.test_hash,
    )
    job = LogicalJob(
        id=uuid4(),
        experiment_id=experiment.id,
        split=JobSplit.HOLDOUT.value,
        fold=HOLDOUT_FOLD,
        seed=seed,
    )
    attempt = Attempt(
        id=uuid4(),
        logical_job_id=job.id,
        number=1,
        submission_id=submission_id(run.id, experiment, job, 1),
    )
    session.add(experiment)
    session.flush()
    session.add(job)
    session.flush()
    session.add(attempt)
    session.flush()
    notebook.record(session, experiment.id, notebook.EntryKind.HYPOTHESIS, "start", hypothesis)
    return Current(experiment, job, attempt)


def current(session: Session, run_id: UUID) -> Current:
    """The run's experiment, its holdout job and that job's latest attempt."""
    row = session.execute(
        select(Experiment, LogicalJob, Attempt)
        .join(LogicalJob, LogicalJob.experiment_id == Experiment.id)
        .join(Attempt, Attempt.logical_job_id == LogicalJob.id)
        .where(Experiment.run_id == run_id, LogicalJob.split == JobSplit.HOLDOUT)
        .order_by(Experiment.number.desc(), Attempt.number.desc())
        .limit(1)
    ).one()
    return Current(*row)


def add_attempt(session: Session, run: Run) -> Current:
    """Add the next attempt of the run's holdout job, for a retry.

    The latest attempt must have ended. A result that failed to score stops counting, so that
    the new attempt's result can be the authoritative one. So do the results of any folds: the
    agents choose settings again, and folds with other settings are not the same experiment.
    """
    latest = current(session, run.id)
    if latest.attempt.state in ATTEMPT_ACTIVE:
        raise ValueError(f"attempt {latest.attempt.number} has not ended")
    _supersede(session, LogicalJob.id == latest.job.id)
    supersede_folds(session, latest.experiment)
    number = latest.attempt.number + 1
    attempt = Attempt(
        id=uuid4(),
        logical_job_id=latest.job.id,
        number=number,
        submission_id=submission_id(run.id, latest.experiment, latest.job, number),
    )
    session.add(attempt)
    for record in (latest.experiment, latest.job):
        record.status, record.status_reason = Outcome.PENDING, None
    session.flush()
    return Current(latest.experiment, latest.job, attempt)


def supersede_folds(session: Session, experiment: Experiment) -> None:
    """Stop counting the results of the experiment's folds, so that they are all done again. If
    they had made it a champion, it no longer is one, and its refit does not count either.
    """
    of_experiment = LogicalJob.experiment_id == experiment.id
    folds = of_experiment & (LogicalJob.split == JobSplit.CV)
    _supersede(session, folds)
    _supersede(session, of_experiment & (LogicalJob.split == JobSplit.FINAL))
    session.execute(
        update(LogicalJob)
        .where(folds)
        .values(status=Outcome.PENDING, status_reason=None)
        .execution_options(synchronize_session=False)
    )
    champion = session.scalars(
        select(Champion).where(Champion.experiment_id == experiment.id)
    ).one_or_none()
    if champion is not None:
        notebook.record(
            session,
            experiment.id,
            notebook.EntryKind.DECISION,
            "cross_validate",
            f"No longer champion {champion.number}: its folds are to be done again",
            details={"champion_since": champion.created_at.isoformat()},
        )
        session.delete(champion)
        session.flush()


def _supersede(session: Session, which: ColumnElement[bool]) -> None:
    session.execute(
        update(Result)
        .where(Result.logical_job_id.in_(select(LogicalJob.id).where(which)), Result.authoritative)
        .values(authoritative=False, superseded_at=func.now())
        .execution_options(synchronize_session=False)
    )


def plan_folds(session: Session, experiment: Experiment, n_folds: int, n_seeds: int) -> int:
    """Record the logical job of every fold and seed, once. Returns how many seeds they have: the
    number given, or the one from when they were first recorded.
    """
    last = session.scalar(
        select(func.max(LogicalJob.seed)).where(
            LogicalJob.experiment_id == experiment.id, LogicalJob.split == JobSplit.CV
        )
    )
    if last is not None:
        return last + 1
    session.add_all(
        LogicalJob(
            id=uuid4(), experiment_id=experiment.id, split=JobSplit.CV.value, fold=fold, seed=seed
        )
        for seed in range(n_seeds)
        for fold in range(n_folds)
    )
    session.flush()
    return n_seeds


def add_folds(session: Session, experiment: Experiment, n_folds: int, seeds: Sequence[int]) -> None:
    """Record the logical jobs of a candidate's folds for these seeds, unless they are there. Its
    later seeds are added only once the first ones gained, so none is left waiting for nothing.
    """
    of_experiment = select(LogicalJob.seed).where(
        LogicalJob.experiment_id == experiment.id, LogicalJob.split == JobSplit.CV
    )
    known = set(session.scalars(of_experiment))
    session.add_all(
        LogicalJob(
            id=uuid4(), experiment_id=experiment.id, split=JobSplit.CV.value, fold=fold, seed=seed
        )
        for seed in seeds
        if seed not in known
        for fold in range(n_folds)
    )
    session.flush()


def fold_job(
    session: Session, run: Run, fold: int, seed: int, experiment: Experiment | None = None
) -> Current:
    """The logical job of one cross-validation fold and seed, with the attempt to work on.

    That is its latest attempt if it is still active, because its command was killed, and
    otherwise a new one. Without an ``experiment``, it is the run's own, the baseline.
    """
    if experiment is None:
        experiment = current(session, run.id).experiment
    job = session.scalars(
        select(LogicalJob).where(
            LogicalJob.experiment_id == experiment.id,
            LogicalJob.split == JobSplit.CV,
            LogicalJob.fold == fold,
            LogicalJob.seed == seed,
        )
    ).one()
    return _working_attempt(session, run, experiment, job)


def build_job(session: Session, run: Run, experiment: Experiment) -> Current:
    """The logical job that tries a candidate's code on a sample, with the attempt to work on, as
    for ``fold_job``.
    """
    return _only_job(session, run, experiment, JobSplit.BUILD)


def refit_job(session: Session, run: Run, experiment: Experiment) -> Current:
    """The logical job that trains a champion on every development row, with the attempt to work
    on, as for ``fold_job``.
    """
    return _only_job(session, run, experiment, JobSplit.FINAL)


def refuse_refit(session: Session, attempt: Attempt, outcome: Outcome, reason: str) -> None:
    """Record that what a finished refit left may not be used. A result that it has stops counting,
    so the next attempt's can. The attempt keeps the reason, as that attempt changes the job's.
    """
    job = session.get_one(LogicalJob, attempt.logical_job_id)
    _supersede(session, LogicalJob.id == job.id)
    job.status, job.status_reason = outcome, reason
    attempt.reason = reason


def _only_job(session: Session, run: Run, experiment: Experiment, split: JobSplit) -> Current:
    """For a split of which an experiment has one logical job, recorded when it is first needed."""
    job = session.scalars(
        select(LogicalJob).where(
            LogicalJob.experiment_id == experiment.id, LogicalJob.split == split
        )
    ).one_or_none()
    if job is None:
        job = LogicalJob(id=uuid4(), experiment_id=experiment.id, split=split.value, fold=0, seed=0)
        session.add(job)
        session.flush()
    return _working_attempt(session, run, experiment, job)


def _working_attempt(
    session: Session, run: Run, experiment: Experiment, job: LogicalJob
) -> Current:
    """The job's latest attempt if it is still active, and otherwise a new one."""
    latest = session.scalars(
        select(Attempt)
        .where(Attempt.logical_job_id == job.id)
        .order_by(Attempt.number.desc())
        .limit(1)
    ).one_or_none()
    if latest is not None and latest.state in ATTEMPT_ACTIVE:
        return Current(experiment, job, latest)
    number = 1 if latest is None else latest.number + 1
    attempt = Attempt(
        id=uuid4(),
        logical_job_id=job.id,
        number=number,
        submission_id=submission_id(run.id, experiment, job, number),
    )
    session.add(attempt)
    session.flush()
    return Current(experiment, job, attempt)


def active_jobs(session: Session, run_id: UUID) -> list[Attempt]:
    """The attempts at any experiment's folds, builds or refit that have not ended."""
    found = session.scalars(
        select(Attempt)
        .join(LogicalJob, LogicalJob.id == Attempt.logical_job_id)
        .join(Experiment, Experiment.id == LogicalJob.experiment_id)
        .where(
            Experiment.run_id == run_id,
            LogicalJob.split.in_((JobSplit.CV, JobSplit.BUILD, JobSplit.FINAL)),
            Attempt.state.in_(ATTEMPT_ACTIVE),
        )
    )
    return list(found)


def active_folds(session: Session, experiment: Experiment) -> list[Attempt]:
    """The attempts at the experiment's folds that have not ended."""
    found = session.scalars(
        select(Attempt)
        .join(LogicalJob, LogicalJob.id == Attempt.logical_job_id)
        .where(
            LogicalJob.experiment_id == experiment.id,
            LogicalJob.split == JobSplit.CV,
            Attempt.state.in_(ATTEMPT_ACTIVE),
        )
    )
    return list(found)


def is_current(session: Session, run_id: UUID, attempt: Attempt, config_hash: str) -> bool:
    """Whether a fold's attempt may still change its logical job: it is the job's latest, the run
    was not retried since it began, and its experiment still has the settings it trained with.
    """
    latest = session.scalar(
        select(func.max(Attempt.number)).where(Attempt.logical_job_id == attempt.logical_job_id)
    )
    job = session.get_one(LogicalJob, attempt.logical_job_id)
    return (
        attempt.number == latest
        and attempt.created_at >= current(session, run_id).attempt.created_at
        and session.get_one(Experiment, job.experiment_id).config_hash == config_hash
    )


def has_result(session: Session, job: LogicalJob) -> bool:
    """Whether the logical job has a result that counts."""
    found = select(Result.id).where(Result.logical_job_id == job.id, Result.authoritative)
    return session.scalar(found) is not None


def set_outcome(records: Current, outcome: Outcome, reason: str | None = None) -> None:
    """Record where the logical job and its experiment stand."""
    for record in (records.experiment, records.job):
        record.status, record.status_reason = outcome, reason


def end_attempt(
    session: Session, attempt: Attempt, state: AttemptState, reason: str | None
) -> None:
    """Record that the attempt ended, and settle its reservation."""
    attempt.state, attempt.reason, attempt.ended_at = state, reason, func.now()
    settle(session, attempt)


def record_result(session: Session, attempt: Attempt, package: str) -> Result:
    """Record what the attempt left. It counts only if the attempt is still its logical job's
    latest and no other result counts yet; otherwise it is kept for audit.
    """
    latest = session.scalar(
        select(func.max(Attempt.number)).where(Attempt.logical_job_id == attempt.logical_job_id)
    )
    counted = session.scalar(
        select(Result.id).where(
            Result.logical_job_id == attempt.logical_job_id, Result.authoritative
        )
    )
    result = Result(
        logical_job_id=attempt.logical_job_id,
        attempt_id=attempt.id,
        package=package,
        authoritative=attempt.number == latest and counted is None,
    )
    session.add(result)
    session.flush()
    return result


def reserve(session: Session, run: Run, attempt: Attempt, usd: Decimal) -> Reservation:
    """Set spend aside for the attempt before it is submitted, once."""
    reservation = session.scalars(
        select(Reservation).where(Reservation.attempt_id == attempt.id)
    ).one_or_none()
    if reservation is None:
        reservation = Reservation(attempt_id=attempt.id, run_id=run.id, usd=usd)
        session.add(reservation)
        session.flush()
    return reservation


def settle(session: Session, attempt: Attempt) -> None:
    """Close the attempt's open reservation with what the attempt cost."""
    session.execute(
        update(Reservation)
        .where(Reservation.attempt_id == attempt.id, Reservation.state == ReservationState.OPEN)
        .values(state=ReservationState.SETTLED, settled_usd=attempt.cost_usd, closed_at=func.now())
    )
