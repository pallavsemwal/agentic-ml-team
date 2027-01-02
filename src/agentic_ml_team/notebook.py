"""Lab notebook: what each experiment tried, what came of it and what was decided.

**Writing.** ``record`` adds one entry. Call it in the transaction that changes the records the
entry describes, so that one never lacks the other. A graph step with nothing else to write opens
its own::

    with Session(engine) as session, session.begin():
        notebook.record(session, experiment_id, EntryKind.RESULT, "diagnose",
                        "Errors are highest where age is missing", details={"slices": [...]})

An experiment's ID is ``jobs.current(session, run_id).experiment.id``. An entry is one of:

- ``HYPOTHESIS``: what is tested. It has no status.
- ``RESULT``: what a step found or how it failed. Its status, if any, is the outcome of what the
  entry describes, which may be a single fold.
- ``DECISION``: what was chosen, and why. Only a decision can be ``ACCEPTED`` or ``REJECTED``, so
  a broken implementation is never recorded as a rejected hypothesis (planning doc 8.3).

**What agents may see.** Agents read ``summary`` and ``details``, so neither may hold evaluator
errors, values or labels of single rows, or anything about the sealed test set. Text like that
goes in ``private_note``, which only the user sees.

**Reading.** Agents get ``compact_view`` and ``search_run``: fixed queries, for one run, over
database views without the private notes (planning doc 10.2). ``search`` is for the user. Which
agent may read the notebook at all is up to whoever builds its input: the critic may not
(planning doc 9.2).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from sqlalchemy import (
    Column,
    ColumnElement,
    MetaData,
    Table,
    Text,
    func,
    literal_column,
    select,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session

from agentic_ml_team.records import storable
from agentic_ml_team.store import (
    Attempt,
    Experiment,
    JobSplit,
    LogicalJob,
    NotebookEntry,
    Outcome,
    Run,
)


class Execution(StrEnum):
    """Why a build ended without scientific evidence."""

    ALREADY_IMPLEMENTED = "already_implemented"
    NO_EFFECTIVE_CHANGE = "no_effective_change"
    IMPLEMENTATION_FAILED = "implementation_failed"


class EntryKind(StrEnum):
    HYPOTHESIS = "hypothesis"
    RESULT = "result"
    DECISION = "decision"


# How a reader should take each status. Only ACCEPTED and REJECTED say anything about the idea.
MEANING = {
    Outcome.PENDING: "not run yet",
    Outcome.RUNNING: "running",
    Outcome.FINISHED: "trained, not scored yet",
    Outcome.EVALUATED: "scored, not judged",
    Outcome.ACCEPTED: "tested: it beat the champion",
    Outcome.REJECTED: "tested: it did not beat the champion",
    Outcome.IMPLEMENTATION_FAILED: "untested: its code did not work",
    Outcome.INVALID_PACKAGE: "untested: its model package was not valid",
    Outcome.INFRASTRUCTURE_FAILED: "untested: the infrastructure failed",
    Outcome.EVALUATION_FAILED: "untested: the evaluation failed",
    Outcome.UNDETERMINED: "untested: scoring failed, and the cause is not known",
    Outcome.CANCELLED: "untested: cancelled",
    Outcome.STOPPED: "untested: stopped at a spend cap",
}


def execution(session: Session, experiment: Experiment) -> Execution | None:
    """Read the structured disposition. Legacy failures cannot prove existing behavior."""
    if experiment.status != Outcome.IMPLEMENTATION_FAILED:
        return None
    details = session.scalar(
        select(NotebookEntry.details)
        .where(
            NotebookEntry.experiment_id == experiment.id, NotebookEntry.status == experiment.status
        )
        .order_by(NotebookEntry.id.desc())
        .limit(1)
    )
    if details and details.get("execution") in Execution:
        kind = Execution(details["execution"])
        if kind == Execution.ALREADY_IMPLEMENTED and details.get("verified") is not True:
            return Execution.IMPLEMENTATION_FAILED
        return kind
    # Only recognize the old validator's exact messages on an initial submission.
    # An unchanged repair could instead have repeated a broken candidate.
    if re.fullmatch(
        r"the ML engineer gave no valid reply in \d+ (?:try|tries): files changes nothing"
        r"(?:: the code is the same as before| but comments: the code does the same as before)",
        experiment.status_reason or "",
    ) and not session.scalar(
        select(LogicalJob.id)
        .where(LogicalJob.experiment_id == experiment.id, LogicalJob.split == JobSplit.BUILD)
        .limit(1)
    ):
        return Execution.NO_EFFECTIVE_CHANGE
    return Execution.IMPLEMENTATION_FAILED


def meaning(status: Outcome, reason: str | None) -> str:
    """Keep technical stops out of the scientific verdict in agent history."""
    if status == Outcome.IMPLEMENTATION_FAILED and reason:
        if reason.startswith(f"{Execution.ALREADY_IMPLEMENTED}: "):
            return "untested: the engineer reports existing behavior"
        if reason.startswith(f"{Execution.NO_EFFECTIVE_CHANGE}: "):
            return "untested: no effective code change"
    return MEANING[status]


# How Postgres splits text into words and matches their forms.
_ENGLISH: ColumnElement[Any] = literal_column("'english'::regconfig")

# Kept out of the models' metadata, which Alembic compares with the database's tables.
_views = MetaData()
_STATUS = NotebookEntry.__table__.c.status.type
_ENTRIES = Table(
    "notebook_for_agents",
    _views,
    *(Column(name) for name in ("id", "run_id", "experiment", "attempt")),
    Column("kind", Text),
    Column("step", Text),
    Column("status", _STATUS),
    Column("summary", Text),
    Column("details", JSONB),
    Column("created_at"),
)
_COMPACT = Table(
    "notebook_compact",
    _views,
    *(Column(name) for name in ("run_id", "experiment", "hypothesis", "proposal_type")),
    Column("status", _STATUS),
    *(Column(name) for name in ("key_result", "reason")),
)


def record(
    session: Session,
    experiment_id: UUID,
    kind: EntryKind,
    step: str,
    summary: str,
    *,
    status: Outcome | None = None,
    details: dict[str, Any] | None = None,
    private_note: str | None = None,
) -> None:
    """Add an entry to the experiment's current attempt.

    A repeat of an entry of that attempt adds nothing, so a step that is resumed and does its work
    again can record it again. ``details`` is JSON: numbers to look up later.
    """
    if not summary.strip():
        raise ValueError("a notebook entry needs a summary")
    if status in (Outcome.PENDING, Outcome.RUNNING):
        raise ValueError(f"nothing has come of it yet: it is {status}")
    if status is not None and kind == EntryKind.HYPOTHESIS:
        raise ValueError("a hypothesis has no status; record the outcome as a result or decision")
    if status in (Outcome.ACCEPTED, Outcome.REJECTED) and kind != EntryKind.DECISION:
        raise ValueError(f"only a decision can be {status}")
    attempt = session.scalar(
        select(func.max(Attempt.number))
        .join(LogicalJob, LogicalJob.id == Attempt.logical_job_id)
        .where(LogicalJob.experiment_id == experiment_id, LogicalJob.split == JobSplit.HOLDOUT)
    )
    entry = NotebookEntry(
        experiment_id=experiment_id,
        attempt=attempt or 1,
        kind=kind.value,
        step=step,
        status=status,
        summary=storable(summary.strip()),
        details=details or {},
        private_note=None if private_note is None else storable(private_note),
    )
    same = select(NotebookEntry.id).where(
        *(
            getattr(NotebookEntry, name).is_not_distinct_from(getattr(entry, name))
            for name in (
                "experiment_id", "attempt", "kind", "step", "status", "summary", "details",
                "private_note",
            )
        )
    )  # fmt: skip
    if session.scalar(same.limit(1)) is None:
        session.add(entry)  # Written by the caller's commit, with what it describes.


def record_cut_off(
    session: Session, attempt: Attempt, step: str, fit: str, time_limit_s: int
) -> None:
    """Note that an attempt's training was cut off by AutoGluon's time limit (#113)."""
    job = session.get_one(LogicalJob, attempt.logical_job_id)
    record(
        session,
        job.experiment_id,
        EntryKind.RESULT,
        step,
        f"{fit}: training was cut off by the time limit of {time_limit_s} s, so its score does "
        "not count as complete",
        details={"cut_off_attempt": str(attempt.id)},
    )


def cut_off_attempts(session: Session, run_id: UUID) -> set[UUID]:
    """The run's attempts whose training the time limit cut off, retried ones included. Attempts
    from before #113 were not checked.
    """
    named = NotebookEntry.details["cut_off_attempt"].astext
    found = session.scalars(
        select(named)
        .join(Experiment, Experiment.id == NotebookEntry.experiment_id)
        .where(Experiment.run_id == run_id, named.is_not(None))
    )
    return {UUID(attempt) for attempt in found}


@dataclass(frozen=True)
class CompactEntry:
    """One experiment, as agents see it."""

    experiment: int
    proposal_type: str
    hypothesis: str
    status: Outcome
    key_result: str | None
    reason: str | None


def compact_view(session: Session, run_id: UUID) -> list[CompactEntry]:
    """The run's whole notebook in short: one entry per experiment, oldest first."""
    names = CompactEntry.__dataclass_fields__
    query = (
        select(*(_COMPACT.c[name] for name in names))
        .where(_COMPACT.c.run_id == run_id)
        .order_by(_COMPACT.c.experiment)
    )
    return [CompactEntry(**row) for row in session.execute(query).mappings()]


def render(entries: Sequence[CompactEntry]) -> str:
    """The compact view as text for a prompt. Nothing is cut."""
    if not entries:
        return "The notebook is empty."
    lines = []
    for entry in entries:
        lines.append(f"Experiment {entry.experiment} ({entry.proposal_type}): {entry.hypothesis}")
        lines.append(f"  Status: {entry.status} ({meaning(entry.status, entry.reason)})")
        if entry.key_result is not None:
            lines.append(f"  Result: {entry.key_result}")
        if entry.reason is not None:
            lines.append(f"  Reason: {entry.reason}")
    return "\n".join(lines)


@dataclass(frozen=True)
class Chosen:
    """Why an agent chose what it did."""

    round: int
    agent: str
    what: str  # The proposal, or "stop".
    reason: str


def choices(session: Session, run_id: UUID) -> list[Chosen]:
    """The reasons that the proposer, the lead and the ML engineer gave, by round: for the user.

    An engineer's entry does not name its round, as a proposal may run in a later one than its own.
    It is that of the lead's pick before it. Rounds from before agents gave reasons have the lead's.
    """
    entries = session.execute(
        select(NotebookEntry.step, NotebookEntry.details)
        .join(Experiment, Experiment.id == NotebookEntry.experiment_id)
        .where(
            Experiment.run_id == run_id,
            NotebookEntry.kind == EntryKind.DECISION.value,
            NotebookEntry.step.in_(("propose", "lead", "build")),
        )
        .order_by(NotebookEntry.id)
    )
    found: list[Chosen] = []
    current = 1
    for step, details in entries:
        if step == "propose" and "reasons" in details:
            current = details["round"]
            for name, reason in _in_order(details["reasons"]):
                found.append(Chosen(current, "Proposer", name, reason))
        elif step == "lead" and "lead" in details:
            current, lead = details["round"], details["lead"]
            what = lead["proposal_id"] or "stop"
            if lead.get("action") == "nominate":
                what = f"nominate {what}"
            found.append(Chosen(current, "Lead", what, lead["reason"]))
        elif step == "build" and "reason" in details:
            found.append(Chosen(current, "ML engineer", details["proposal"], details["reason"]))
    return found


def _in_order(reasons: dict[str, str]) -> list[tuple[str, str]]:
    """By number: Postgres does not keep the order of a JSON object, and P10 comes after P9."""
    return sorted(reasons.items(), key=lambda item: int(item[0][1:]))


def render_choices(chosen: Sequence[Chosen]) -> str:
    lines: list[str] = []
    last = None
    for one in chosen:
        if one.round != last:
            lines.append(f"Round {one.round}")
            last = one.round
        lines.append(f"  {one.agent}, {one.what}: {' '.join(one.reason.split())}")
    return "\n".join(lines)


@dataclass(frozen=True)
class AgentEntry:
    """One entry, as agents see it."""

    experiment: int
    attempt: int
    kind: str
    step: str
    status: Outcome | None
    summary: str
    details: dict[str, Any]
    created_at: datetime


def search_run(
    session: Session,
    run_id: UUID,
    *,
    limit: int,
    words: str = "",
    kind: EntryKind | None = None,
    status: Outcome | None = None,
) -> list[AgentEntry]:
    """The run's latest entries that match everything given, newest first: for agents."""
    entries = _ENTRIES.c
    query = select(*(entries[name] for name in AgentEntry.__dataclass_fields__)).where(
        entries.run_id == run_id
    )
    text = entries.step + " " + entries.summary
    query = query.where(*_matching(text, entries.kind, entries.status, words, kind, status))
    found = session.execute(query.order_by(entries.id.desc()).limit(limit)).mappings()
    return [AgentEntry(**row) for row in found]


@dataclass(frozen=True)
class Found:
    """One entry, as the user sees it, with where it belongs."""

    entry: NotebookEntry
    experiment: int
    run_key: str


def search(
    session: Session,
    *,
    limit: int | None,
    words: str = "",
    run_id: UUID | None = None,
    kind: EntryKind | None = None,
    status: Outcome | None = None,
) -> list[Found]:
    """The latest entries that match everything given, newest first: for the user.

    ``words`` is a web-style search: every word must appear in some form, ``"..."`` is a phrase and
    ``or`` gives a choice. It covers private notes, so agents must not get this function.
    """
    query = (
        select(NotebookEntry, Experiment.number, Run.run_key)
        .join(Experiment, Experiment.id == NotebookEntry.experiment_id)
        .join(Run, Run.id == Experiment.run_id)
    )
    if run_id is not None:
        query = query.where(Run.id == run_id)
    note = func.coalesce(NotebookEntry.private_note, "")
    text = NotebookEntry.step + " " + NotebookEntry.summary + " " + note
    conditions = _matching(text, NotebookEntry.kind, NotebookEntry.status, words, kind, status)
    query = query.where(*conditions).order_by(NotebookEntry.id.desc()).limit(limit)
    return [Found(entry, number, key) for entry, number, key in session.execute(query)]


def _matching(
    text: ColumnElement[Any],
    kind_column: Any,
    status_column: Any,
    words: str,
    kind: EntryKind | None,
    status: Outcome | None,
) -> list[ColumnElement[bool]]:
    """The conditions both searches share. Everything given is a bound parameter."""
    conditions: list[ColumnElement[bool]] = []
    if words.strip():
        wanted = func.websearch_to_tsquery(_ENGLISH, storable(words))
        conditions.append(func.to_tsvector(_ENGLISH, text).bool_op("@@")(wanted))
    if kind is not None:
        conditions.append(kind_column == kind.value)
    if status is not None:
        conditions.append(status_column == status)
    return conditions
