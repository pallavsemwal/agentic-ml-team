"""Records of what a run did: its steps and its LLM calls, for the debug page (``mlteam ui``).

A row is written when a step or call starts and again when it ends, so the page can follow a run.
Errors are kept whole, which can include output of the evaluator: never show them to an agent.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.store import LlmCall, Run, Step


def now() -> datetime:
    return datetime.now(UTC)


def describe_error(error: BaseException) -> str:
    if isinstance(error, KeyboardInterrupt):
        return "stopped with Ctrl+C"
    text = str(error) if isinstance(error, MlteamError) else f"{type(error).__name__}: {error}"
    return _storable(text)


@contextmanager
def step(engine: Engine, run_id: UUID, name: str) -> Iterator[None]:
    """Record a step of the run's current attempt while it runs, and the error if it fails."""
    record = Step(id=uuid4(), run_id=run_id, name=name, started_at=now())
    _save(engine, record)
    try:
        yield
    except BaseException as error:
        record.error = describe_error(error)
        raise
    finally:
        record.ended_at = now()
        _save(engine, record)


def save_call(engine: Engine, call: LlmCall) -> None:
    """Write the call as it stands now. It belongs to the attempt that is current at its start."""
    call.prompt = _storable(call.prompt)
    call.reply = None if call.reply is None else _storable(call.reply)
    call.problem = None if call.problem is None else _storable(call.problem)
    _save(engine, call)


def _save(engine: Engine, record: Step | LlmCall) -> None:
    with Session(engine) as session, session.begin():
        if record.attempt is None:
            record.attempt = session.scalars(
                select(Run.attempt).where(Run.id == record.run_id)
            ).one()
        session.merge(record)


def _storable(text: str) -> str:
    """Postgres text cannot hold NUL, which output of a job or a model could contain."""
    return text.replace("\0", "\\0")
