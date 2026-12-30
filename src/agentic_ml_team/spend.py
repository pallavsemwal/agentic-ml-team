"""Spend: what runs cost, and the caps that stop them.

Costs are kept per run attempt, kind and calendar month (UTC). The caps are enforced here and
in the executor, outside any model's control.

They answer two questions. May new work start, and how much is left for it? ``check_caps`` and
``remaining`` count what is spent and what open reservations still hold. Must running work stop?
``cap_reached`` counts only what is spent, so a job is never stopped because of money set aside,
and work that is reserved can finish.

GPU time on the user's own machine costs no money, so it has a cap of its own, in hours for each
run. Only jobs with the GPU use it up and are stopped by it. A run out of hours can go on once the
user raises the cap, so that is ``GpuCapError`` and not ``CapError``, which ends a campaign.
"""

import math
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import StrEnum
from uuid import UUID

from sqlalchemy import ColumnElement, Engine, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.store import (
    Attempt,
    Cost,
    Experiment,
    LogicalJob,
    Reservation,
    ReservationState,
    Run,
    lock_run,
)

# One for all runs. The locks that commands hold on a run are numbered by a hash of its ID.
_BUDGET_LOCK = 7_461_302_137


class CapError(MlteamError):
    """Starting this work would go past a spend cap."""


class GpuCapError(MlteamError):
    """The run has used its GPU hours. Nothing is wrong with the work that was stopped."""

    def __init__(self, reason: str) -> None:
        super().__init__(
            f"{reason}. Finished folds are kept. To go on, raise MLTEAM_GPU_CAP_H in .env and "
            "repeat the command"
        )
        self.reason = reason  # For the records, where the advice would soon be out of date.


class CostKind(StrEnum):
    COMPUTE = "compute"
    LLM = "llm"


@dataclass(frozen=True)
class Caps:
    run_usd: Decimal
    month_usd: Decimal
    # For each run, over all its jobs that have the GPU. None: no cap.
    gpu_hours: float | None = None
    # The longest that one job may hold the GPU. None: as long as any other job.
    gpu_fit_s: int | None = None

    def for_run(self, run: Run) -> Decimal:
        """A run's budget can lower the run cap but not raise it. Only a top-up that the user
        approved adds to it, for this run (``approvals.apply_top_up``).
        """
        return min(run.budget_usd, self.run_usd) + run.top_up_usd


def record_llm_cost(engine: Engine, run_id: UUID, usd: Decimal) -> None:
    """Add the cost of an LLM call to a run."""
    with Session(engine) as session, session.begin():
        _add(session, lock_run(session, run_id), CostKind.LLM, usd)


def charge_compute(session: Session, run: Run, attempt_total: Decimal) -> None:
    """Bring the compute cost of the run's current attempt up to the given total.

    The caller must hold the run's row lock.
    """
    charged = session.scalar(
        select(func.coalesce(func.sum(Cost.usd), 0)).where(
            Cost.run_id == run.id, Cost.attempt == run.attempt, Cost.kind == CostKind.COMPUTE
        )
    )
    _add(session, run, CostKind.COMPUTE, attempt_total - (charged or Decimal(0)))


def add_compute(session: Session, run: Run, usd: Decimal) -> None:
    """Add compute to the run's current attempt. The caller must hold the run's row lock."""
    _add(session, run, CostKind.COMPUTE, usd)


def month_total(session: Session) -> Decimal:
    total = session.scalar(
        select(func.coalesce(func.sum(Cost.usd), 0)).where(Cost.month == _this_month())
    )
    return total or Decimal(0)


def cap_reached(session: Session, run: Run, caps: Caps) -> str | None:
    """Return which cap the run's spend has reached, if any. It stops work that is running."""
    if run.cost_usd >= caps.for_run(run):
        return f"reached the run cap of ${caps.for_run(run):.2f}"
    if month_total(session) >= caps.month_usd:
        return f"reached the monthly cap of ${caps.month_usd:.2f}"
    return None


def gpu_seconds(session: Session, run_id: UUID) -> float:
    """How long the run's jobs have held the GPU, those of every attempt."""
    total = session.scalar(
        select(func.sum(Attempt.gpu_s))
        .join(LogicalJob, LogicalJob.id == Attempt.logical_job_id)
        .join(Experiment, Experiment.id == LogicalJob.experiment_id)
        .where(Experiment.run_id == run_id)
    )
    return total or 0.0


def gpu_seconds_left(session: Session, run_id: UUID, caps: Caps) -> float:
    if caps.gpu_hours is None:
        return math.inf
    return caps.gpu_hours * 3600 - gpu_seconds(session, run_id)


def gpu_cap_reached(session: Session, run_id: UUID, caps: Caps) -> str | None:
    """Say so if the run has used its GPU hours."""
    if gpu_seconds_left(session, run_id, caps) > 0:
        return None
    return f"used all {caps.gpu_hours:g} GPU hours of this campaign"


def check_caps(session: Session, run: Run, caps: Caps) -> None:
    """Refuse to start work for a run once nothing is left for it."""
    reason = nothing_left(session, run, caps)
    if reason is not None:
        raise CapError(f"not started: {reason}")


def nothing_left(session: Session, run: Run, caps: Caps) -> str | None:
    """Return which cap leaves nothing for new work of the run, if any."""
    if (reason := cap_reached(session, run, caps)) is not None:
        return reason
    if run_left(session, run, caps) <= 0:
        cap = f"run cap of ${caps.for_run(run):.2f}"
    elif month_left(session, caps) <= 0:
        cap = f"monthly cap of ${caps.month_usd:.2f}"
    else:
        return None
    return f"what is left of the {cap} is reserved for jobs that have not ended"


def remaining(session: Session, run: Run, caps: Caps) -> Decimal:
    """What new work of the run may cost under both caps."""
    return min(run_left(session, run, caps), month_left(session, caps))


def run_left(session: Session, run: Run, caps: Caps) -> Decimal:
    """What the run's cap leaves, with what the run's open reservations hold counted as spent."""
    held = session.scalar(select(_held()).where(Reservation.run_id == run.id, *_open()))
    return caps.for_run(run) - run.cost_usd - (held or Decimal(0))


def month_left(session: Session, caps: Caps) -> Decimal:
    """What the monthly cap leaves, with what every open reservation holds counted as spent in this
    month, whenever its job began.
    """
    # One statement, so that a charge committed meanwhile is seen in both sums or in neither.
    taken = session.scalar(
        select(
            select(func.coalesce(func.sum(Cost.usd), 0))
            .where(Cost.month == _this_month())
            .scalar_subquery()
            + select(_held()).where(*_open()).scalar_subquery()
        )
    )
    return caps.month_usd - (taken or Decimal(0))


def lock_budget(session: Session) -> None:
    """Keep other runs from reserving until the transaction ends, so that what is left is still
    left when it is reserved.

    Take it while holding the run's row lock, never before, and lock no other run after it: every
    command then takes the two in the same order, and none can wait for another in a circle.
    """
    session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _BUDGET_LOCK})


def _held() -> ColumnElement[Decimal]:
    """The sum of what reservations still hold: a job is charged while it runs, and what it was
    charged is in the costs.
    """
    return func.coalesce(func.sum(func.greatest(Reservation.usd - Attempt.cost_usd, 0)), 0)


def _open() -> tuple[ColumnElement[bool], ...]:
    return Attempt.id == Reservation.attempt_id, Reservation.state == ReservationState.OPEN


def _add(session: Session, run: Run, kind: CostKind, usd: Decimal) -> None:
    if usd <= 0:
        return
    statement = insert(Cost).values(
        run_id=run.id, attempt=run.attempt, month=_this_month(), kind=kind.value, usd=usd
    )
    session.execute(
        statement.on_conflict_do_update(
            constraint="pk_costs", set_={"usd": Cost.usd + statement.excluded.usd}
        )
    )
    run.cost_usd += usd


def _this_month() -> date:
    return datetime.now(UTC).date().replace(day=1)
