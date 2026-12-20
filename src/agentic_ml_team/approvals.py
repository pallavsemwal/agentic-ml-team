"""Approval gates: steps that wait for the user, and what the user decided.

A request and its decision are one row in Postgres. A run has at most one request waiting.
"""

from enum import StrEnum
from uuid import UUID

from sqlalchemy import Engine, Select, func, select
from sqlalchemy.orm import Session

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.store import Decision, lock_run


class ApprovalError(MlteamError):
    """A step needs an approval it does not have, or there is nothing to decide."""


class Gate(StrEnum):
    OPEN_TEST_SET = "open_test_set"


class Verdict(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"


DESCRIPTIONS = {
    Gate.OPEN_TEST_SET: "open the sealed test set and score model package {subject} on it, once",
}


def describe(decision: Decision) -> str:
    return DESCRIPTIONS[Gate(decision.gate)].format(subject=decision.subject)


def require_approval(engine: Engine, run_id: UUID, gate: Gate, subject: str) -> None:
    """Return if the user approved exactly this. Otherwise make sure they are asked, and refuse.

    After a rejection, asking again makes a new request; the rejection stays on record.
    """
    with Session(engine, expire_on_commit=False) as session, session.begin():
        run = lock_run(session, run_id)
        latest = session.scalars(
            select(Decision)
            .where(
                Decision.run_id == run_id, Decision.gate == gate.value, Decision.subject == subject
            )
            .order_by(Decision.id.desc())
            .limit(1)
        ).one_or_none()
        if latest is not None and latest.verdict == Verdict.APPROVED:
            return
        if latest is None or latest.verdict is not None:
            latest = Decision(run_id=run_id, gate=gate.value, subject=subject)
            session.add(latest)
    raise ApprovalError(
        f"this needs your approval to {describe(latest)}\n"
        f"To approve: mlteam approve {run.run_key}\n"
        f"To reject:  mlteam reject {run.run_key}"
    )


def waiting_request(engine: Engine, run_id: UUID) -> Decision | None:
    with Session(engine) as session:
        return session.scalars(_waiting(run_id)).one_or_none()


def decide(engine: Engine, run_id: UUID, verdict: Verdict, by: str) -> Decision:
    """Record the user's answer to the request the run is waiting on."""
    with Session(engine, expire_on_commit=False) as session, session.begin():
        lock_run(session, run_id)
        decision = session.scalars(_waiting(run_id)).one_or_none()
        if decision is None:
            raise ApprovalError("this run is not waiting for an approval")
        decision.verdict, decision.decided_by = verdict.value, by
        decision.decided_at = func.now()
        session.flush()
        session.refresh(decision)
    return decision


def _waiting(run_id: UUID) -> Select[Decision]:
    return select(Decision).where(Decision.run_id == run_id, Decision.verdict.is_(None))
