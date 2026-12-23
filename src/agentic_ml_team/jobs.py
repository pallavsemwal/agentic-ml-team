"""Job records: experiments, logical jobs, attempts, results and spend reservations (ADR 0009).

A run tests experiments. An experiment's logical jobs are keyed by (experiment, fold, seed), and
each try at one is an attempt row under it, so a retry never changes the job's key. Today a run
tests one experiment, its run key's hypothesis, with one logical job on the frozen holdout split.

Callers hold the run's row lock (``store.lock_run``), so changes to a run's jobs happen one at a
time. Postgres still refuses a second authoritative result for a logical job on its own.
"""

from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from agentic_ml_team.store import (
    ATTEMPT_ACTIVE,
    Attempt,
    AttemptState,
    Experiment,
    LogicalJob,
    Outcome,
    Reservation,
    ReservationState,
    Result,
    Run,
)

# Until folds exist, every logical job is on the frozen holdout split.
HOLDOUT_FOLD = 0


@dataclass(frozen=True)
class Current:
    """A run's experiment, logical job and latest attempt."""

    experiment: Experiment
    job: LogicalJob
    attempt: Attempt


def submission_id(run_id: UUID, experiment: Experiment, job: LogicalJob, number: int) -> str:
    """The attempt's deterministic name at the backend. Its run comes first, so the backend's
    jobs for a run are easy to find.
    """
    return f"mlteam-{run_id}-x{experiment.number}-f{job.fold}-s{job.seed}-a{number}"


def record_experiment(session: Session, run: Run, *, hypothesis: str, seed: int) -> Current:
    """Record a new run's one experiment, its logical job and the job's first attempt."""
    experiment = Experiment(id=uuid4(), run_id=run.id, number=1, hypothesis=hypothesis)
    job = LogicalJob(id=uuid4(), experiment_id=experiment.id, fold=HOLDOUT_FOLD, seed=seed)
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
    return Current(experiment, job, attempt)


def current(session: Session, run_id: UUID) -> Current:
    """The run's experiment, its logical job and the job's latest attempt."""
    row = session.execute(
        select(Experiment, LogicalJob, Attempt)
        .join(LogicalJob, LogicalJob.experiment_id == Experiment.id)
        .join(Attempt, Attempt.logical_job_id == LogicalJob.id)
        .where(Experiment.run_id == run_id)
        .order_by(Experiment.number.desc(), Attempt.number.desc())
        .limit(1)
    ).one()
    return Current(*row)


def add_attempt(session: Session, run: Run) -> Current:
    """Add the next attempt of the run's logical job, for a retry.

    The latest attempt must have ended. A result that failed to score stops counting, so that
    the new attempt's result can be the authoritative one.
    """
    latest = current(session, run.id)
    if latest.attempt.state in ATTEMPT_ACTIVE:
        raise ValueError(f"attempt {latest.attempt.number} has not ended")
    session.execute(
        update(Result)
        .where(Result.logical_job_id == latest.job.id, Result.authoritative)
        .values(authoritative=False, superseded_at=func.now())
    )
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
