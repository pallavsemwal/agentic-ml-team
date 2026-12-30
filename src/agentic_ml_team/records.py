"""Records of what a run did: its steps and its LLM calls, for the debug page (``mlteam ui``).

A row is written when a step or call starts and again when it ends, so the page can follow a run.
Errors can include output of the evaluator: never show them to an agent.

What is kept is a copy for a person to read. Secrets are taken out of it and long texts are cut
(``clean``), so nothing may be decided from what they say. That a step ran is reliable:
``scoring.require_audit_settled`` goes by that.
"""

import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.store import LlmCall, Run, Step

# The most characters kept of one text. The rest is cut from its middle.
MAX_CHARS = 100_000
REDACTED = "[redacted]"

_SECRETS = [
    re.compile(pattern, re.DOTALL)
    for pattern in (
        r"\bsk-[A-Za-z0-9_-]{16,}",  # Anthropic and OpenAI.
        r"\b(?:gh[pousr]_|github_pat_|hf_|KGAT_)[A-Za-z0-9_]{16,}",
        r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
        r"\bAIza[A-Za-z0-9_-]{30,}",
        r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+",  # A JSON web token.
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
        r"(?i)(?<=\bbearer )[A-Za-z0-9._~+/=-]{16,}",
        r"(?<=://)[^\s/:@]*:[^\s/@]+(?=@)",  # The user and password in a URL.
        # NAME_API_KEY=value, as in a .env file.
        r"(?<=_KEY=)[^\s\"']{8,}|(?<=_TOKEN=)[^\s\"']{8,}"
        r"|(?<=_SECRET=)[^\s\"']{8,}|(?<=PASSWORD=)[^\s\"']{8,}",
    )
]
# The step that is running here, for the calls that it makes.
_step: ContextVar[UUID | None] = ContextVar("step", default=None)


def now() -> datetime:
    return datetime.now(UTC)


def describe_error(error: BaseException) -> str:
    if isinstance(error, KeyboardInterrupt):
        return "stopped with Ctrl+C"
    text = str(error) if isinstance(error, MlteamError) else f"{type(error).__name__}: {error}"
    return storable(text)


@contextmanager
def step(engine: Engine, run_id: UUID, name: str, round: int | None = None) -> Iterator[None]:
    """Record a step of the run's current attempt while it runs, and the error if it fails.
    ``round`` is that of the proposal loop.
    """
    record = Step(id=uuid4(), run_id=run_id, name=name, round=round, started_at=now())
    _save(engine, record)
    outer = _step.set(record.id)
    try:
        yield
    except BaseException as error:
        record.error = clean(describe_error(error))
        raise
    finally:
        _step.reset(outer)
        record.ended_at = now()
        _save(engine, record)


def save_call(engine: Engine, call: LlmCall, secrets: Sequence[str] = ()) -> None:
    """Write the call as it stands now. It belongs to the attempt that is current at its start,
    and to the step that is running. ``secrets`` are the keys in use, to take out of its texts.
    """
    if call.step_id is None:
        call.step_id = _step.get()
    call.prompt = clean(call.prompt, secrets)
    for name in ("reply", "reasoning", "problem", "error"):
        if (found := getattr(call, name)) is not None:
            setattr(call, name, clean(found, secrets))
    _save(engine, call)


def clean(text: str, secrets: Sequence[str] = ()) -> str:
    """The text as it may be kept: without secrets, and cut if it is long. Cleaning it again
    changes nothing.
    """
    text = storable(text)
    for secret in secrets:
        if len(secret) >= 8:  # A shorter one is no real key, and could be part of any word.
            text = text.replace(secret, REDACTED)
    for pattern in _SECRETS:
        text = pattern.sub(REDACTED, text)
    if len(text) <= MAX_CHARS:  # Only now: a key that was cut in two could not be found.
        return text
    note = f"\n\n[... {len(text) - MAX_CHARS} or more characters left out ...]\n\n"
    kept = MAX_CHARS - len(note)
    return text[: kept - kept // 2] + note + text[len(text) - kept // 2 :]


def _save(engine: Engine, record: Step | LlmCall) -> None:
    with Session(engine) as session, session.begin():
        if record.attempt is None:
            record.attempt = session.scalars(
                select(Run.attempt).where(Run.id == record.run_id)
            ).one()
        session.merge(record)


def storable(text: str) -> str:
    """Postgres text cannot hold NUL, which output of a job or a model could contain."""
    return text.replace("\0", "\\0")
