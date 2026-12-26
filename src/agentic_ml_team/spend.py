"""Spend: what runs cost, and the caps that stop them.

Costs are kept per run attempt, kind and calendar month (UTC). The caps are enforced here and
in the executor, outside any model's control.
"""

from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import StrEnum
from uuid import UUID

from sqlalchemy import Engine, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.store import Cost, Run, lock_run


class CapError(MlteamError):
    """Starting this work would go past a spend cap."""


class CostKind(StrEnum):
    COMPUTE = "compute"
    LLM = "llm"


@dataclass(frozen=True)
class Caps:
    run_usd: Decimal
    month_usd: Decimal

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
    """Return which cap the run has reached, if any."""
    if run.cost_usd >= caps.for_run(run):
        return f"reached the run cap of ${caps.for_run(run):.2f}"
    if month_total(session) >= caps.month_usd:
        return f"reached the monthly cap of ${caps.month_usd:.2f}"
    return None


def check_caps(session: Session, run: Run, caps: Caps) -> None:
    """Refuse to start work for a run once a cap is reached."""
    reason = cap_reached(session, run, caps)
    if reason is not None:
        raise CapError(f"not started: {reason}")


def remaining(session: Session, run: Run, caps: Caps) -> Decimal:
    """What the run may still spend under both caps."""
    return min(caps.for_run(run) - run.cost_usd, caps.month_usd - month_total(session))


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
