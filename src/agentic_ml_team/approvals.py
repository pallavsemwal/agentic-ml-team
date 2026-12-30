"""Approval gates and budget requests: what waits for the user, and what the user decided.

Code files a request here, for what an agent wants to do. Only the user answers it, with
``mlteam approve`` or ``mlteam reject``, or with a click on the page of ``mlteam ui``: ``decide`` is
the one function that does, and ``tools`` keeps it from agents.

**What an answer covers.** A request holds the gate, its subject and a hash of exactly what would
be done: the change, the code and settings it starts from and leads to, and its cost. An approval
counts only while that hash is the same. If anything in it changes, the user is asked again.

**While a request waits**, whatever needs no approval goes on. When nothing else may run, the
campaign pauses instead of stopping (``policy``). In the graph a paused run raises ``Paused``
before the step that needs the answer. Postgres holds everything, so repeating the command goes on
from there, in a new process too.

**More budget.** A run may ask once, for one proposal it cannot afford. No answer in time counts as
a no. ``apply_top_up`` adds an approved amount to the run's own cap, once; it counts towards the
monthly cap, which it never raises.

Each time the lead is to pick, ``loop`` does this: ``apply_top_up``; ``policy.review`` with
``standing``; ``request_approvals``; then ``policy.after_review`` with a fresh ``standing``.

Requests and answers are in the lab notebook, on the champion they are about and without a status:
they say nothing about an idea. The sealed test set is the exception: agents read the notebook, so
opening it leaves no trace there. Postgres has that request and its answer.

**One opening for several runs.** The test set is opened once for each data version, so
``mlteam final-test`` can score several runs then. Each run has its own request, whose hash covers
the whole list: every run and its package. So no approval counts for another list, or for a run on
its own, and one for a run on its own counts for no list.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from enum import StrEnum
from typing import Any
from uuid import UUID

from sqlalchemy import ColumnElement, Engine, func, or_, select
from sqlalchemy.orm import Session

from agentic_ml_team import jobs, notebook, proposals
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.policy import BlockReason, Review
from agentic_ml_team.proposals import GatedAction
from agentic_ml_team.spec import TrainingSettings
from agentic_ml_team.spend import Caps, month_left, remaining
from agentic_ml_team.store import (
    Champion,
    Decision,
    Experiment,
    Outcome,
    ProposalRecord,
    Run,
    lock_run,
)

# The step that requests and answers have in the lab notebook.
STEP = "approval"
# The subject of a request about the baseline, which is not a proposal.
BASELINE = "baseline"
# What begins the subject of one about a column that the leakage audit flagged (``audit``).
_COLUMN = "column: "


class ApprovalError(MlteamError):
    """A step needs an approval it does not have, or there is nothing to decide."""


class Paused(MlteamError):
    """The run waits for the user's answer. It is not over, and nothing failed."""


class Gate(StrEnum):
    OPEN_TEST_SET = "open_test_set"
    # The same names as in ``proposals.GatedAction``.
    FULL_GPU_RUN = "full_gpu_run"
    DROP_COLUMN = "drop_column"
    CHANGE_SPLIT = "change_split"
    RAISE_BUDGET = "raise_budget"


class Verdict(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"
    # Nobody answered in time, which counts as a no.
    EXPIRED = "expired"


@dataclass(frozen=True)
class Standing:
    """What the user has decided so far, for ``policy.Campaign``."""

    approved: frozenset[tuple[str, GatedAction]]
    # A request that could let the campaign go on. The test set is opened after it has ended.
    request_waiting: bool


def describe(decision: Decision) -> str:
    """What the user is asked to approve, after "approve" or "your approval to"."""
    return decision.what


def how_to_answer(run_key: str, decision: Decision) -> str:
    return (
        f"To approve: mlteam approve {run_key} --request {decision.id}\n"
        f"To reject:  mlteam reject {run_key} --request {decision.id}"
    )


# Asking.


@dataclass(frozen=True)
class Scoring:
    """A model package to be scored on the sealed test set. It is named by its image ID, which is
    its hash. ``why`` tells the user more about it.
    """

    run_id: UUID
    package: str
    why: str | None = None


def require_opening(engine: Engine, scorings: Sequence[Scoring]) -> None:
    """Return if the user approved opening the sealed test set for exactly these packages, for
    each of their runs. Otherwise make sure they are asked for every one that is missing, and
    refuse.

    After a rejection, asking again makes a new request; the rejection stays on record.
    """
    gate, missing = Gate.OPEN_TEST_SET, []
    with Session(engine, expire_on_commit=False) as session, session.begin():
        # In the order of their IDs, so that two commands cannot wait for each other.
        runs = {run_id: lock_run(session, run_id) for run_id in sorted(s.run_id for s in scorings)}
        packages = {str(scoring.run_id): scoring.package for scoring in scorings}
        for scoring in scorings:
            run_id, package = scoring.run_id, scoring.package
            what = f"open the sealed test set and score model package {package} on it, once"
            artifact = package
            if len(scorings) > 1:
                artifact = _hash({"gate": gate, "packages": packages})
                others = ", ".join(
                    f"{runs[other.run_id].run_key} (model package {other.package})"
                    for other in scorings
                    if other.run_id != run_id
                )
                what += f", together with {others}"
            latest = _latest(session, run_id, gate, package, artifact)
            if latest is not None and latest.verdict == Verdict.APPROVED:
                continue
            if latest is None or latest.verdict is not None:
                _replace_waiting(session, run_id, gate, package)
                latest = _file(session, run_id, gate, package, artifact, what=what, why=scoring.why)
            missing.append((runs[run_id].run_key, latest))
    if not missing:
        return
    asked = "\n".join(
        f"this needs your approval to {describe(request)}\n"
        + ("" if request.why is None else f"{request.why}\n")
        + how_to_answer(run_key, request)
        for run_key, request in missing
    )
    if len(scorings) > 1:
        asked += (
            f"\n{len(scorings) - len(missing)} of {len(scorings)} runs are approved for this list. "
            "The test set stays sealed until all are. Then repeat the command"
        )
    raise ApprovalError(asked)


def baseline_drops(session: Session, run_id: UUID, settings: TrainingSettings) -> Decision:
    """The request for the columns a baseline leaves out. It is filed if it was not before."""
    run = lock_run(session, run_id)
    names = sorted(column.name for column in settings.drop_columns)
    artifact = _hash(
        {
            "gate": Gate.DROP_COLUMN,
            "data": run.data_hash,
            "preset": settings.preset,
            "time_limit_s": settings.time_limit_s,
            "drop_columns": names,
        }
    )
    why = "; ".join(f"{column.name}: {column.reason}" for column in settings.drop_columns)
    what = f"drop {_columns(names)} from the baseline"
    return _ask(session, run_id, Gate.DROP_COLUMN, BASELINE, artifact, what=what, why=why)


def audited_drop(session: Session, run_id: UUID, column: str, why: str) -> Decision:
    """The request to drop a column that the leakage audit flagged. It is filed if it was not
    before. Each column has its own, so that the user can keep one and drop another.
    """
    run = lock_run(session, run_id)
    champion = proposals.load_parent(session, run)
    artifact = _hash(
        {
            "gate": Gate.DROP_COLUMN,
            "parent": str(champion.experiment_id),
            "parent_config": champion.config_hash,
            "column": column,
        }
    )
    what = (
        f"drop {_columns([column])}, which may leak the target, and score the champion without it"
    )
    subject = f"{_COLUMN}{column}"
    return _ask(session, run_id, Gate.DROP_COLUMN, subject, artifact, what=what, why=why)


def audited(session: Session, run_id: UUID) -> dict[str, Decision]:
    """The latest request about each column that the leakage audit flagged, answered or not. The
    subject tells them from a baseline's or a proposal's. One withdrawn counts too: it says that the
    column was flagged, and has no answer.
    """
    found = session.scalars(
        select(Decision)
        .where(
            Decision.run_id == run_id,
            Decision.gate == Gate.DROP_COLUMN,
            Decision.subject.startswith(_COLUMN),
        )
        .order_by(Decision.id)
    )
    return {decision.subject.removeprefix(_COLUMN): decision for decision in found}


def request_approvals(session: Session, run_id: UUID, reviewed: Review) -> None:
    """Ask for every approval that is all a proposal still needs. What was answered is not asked
    again, unless what it covered has changed.
    """
    lock_run(session, run_id)
    for item in reviewed.blocked:
        if {block.reason for block in item.blocks} != {BlockReason.NEEDS_APPROVAL}:
            continue
        record = proposals.find(session, run_id, item.proposal.id)
        for action in sorted(item.proposal.gated_actions):
            _ask(
                session,
                run_id,
                Gate(action.value),
                item.proposal.id,
                _proposal_hash(session, record, Gate(action.value)),
                what=_describe_action(record, action),
                why=record.hypothesis,
            )


def request_budget(
    session: Session,
    run_id: UUID,
    proposal: str,
    *,
    evidence: int,
    reason: str,
    caps: Caps,
    expires_after: timedelta,
) -> Decision:
    """Ask the user to pay for a proposal the run cannot afford. A run may do this once.

    ``evidence`` is the number of a cheaper experiment of the run that already points this way, and
    ``reason`` says how. The amount is what the proposal costs, whatever is left of the budget: the
    run may go on spending that while the request waits. A resumed step gets the request it filed.

    Raises ValueError, in words an agent can act on, if there is no ground for a request.
    """
    run = lock_run(session, run_id)
    record = proposals.find(session, run_id, proposal)
    artifact = _proposal_hash(session, record, Gate.RAISE_BUDGET)
    earlier = session.scalar(
        select(Decision).where(Decision.run_id == run_id, Decision.gate == Gate.RAISE_BUDGET)
    )
    if earlier is not None:
        if (earlier.subject, earlier.artifact_hash) == (proposal, artifact):
            return earlier
        raise ValueError("a run may make one budget request, and this one has made it")
    if not reason.strip():
        raise ValueError("a budget request needs a reason")
    if record.repeats_id is not None:
        raise ValueError(f"{proposal} repeats an earlier proposal, so it may not run")
    if proposals.load_parent(session, run).experiment_id != record.parent_id:
        raise ValueError(f"{proposal} changes an experiment that is no longer the champion")
    if record.cost_usd <= remaining(session, run, caps):
        raise ValueError(f"{proposal} is within the budget: it needs no request")
    if record.cost_usd > month_left(session, caps):
        raise ValueError(f"{proposal} does not fit the monthly cap, which no request can raise")
    _check_evidence(session, record, evidence)
    return _file(
        session,
        run_id,
        Gate.RAISE_BUDGET,
        proposal,
        artifact,
        what=f"add ${record.cost_usd:.2f} to this run's budget, once, for {proposal}",
        why=f"{reason} (evidence: experiment {evidence}). {proposal}: {record.hypothesis}",
        usd=record.cost_usd,
        expires_after=expires_after,
    )


def _check_evidence(session: Session, record: ProposalRecord, number: int) -> None:
    experiment = session.scalar(
        select(Experiment).where(Experiment.run_id == record.run_id, Experiment.number == number)
    )
    if experiment is None:
        raise ValueError(f"the run has no experiment {number}")
    cost = session.scalar(
        select(ProposalRecord.cost_usd).where(ProposalRecord.experiment_id == experiment.id)
    )
    if cost is None or cost >= record.cost_usd:
        raise ValueError(f"experiment {number} is not a cheaper test of a proposal")
    if experiment.status not in (Outcome.EVALUATED, Outcome.ACCEPTED, Outcome.REJECTED):
        raise ValueError(f"experiment {number} was not scored, so it is no evidence")


# Answering: for the user's commands only.


def waiting_requests(engine: Engine, run_id: UUID) -> Sequence[Decision]:
    """What the run waits for, oldest first."""
    with Session(engine) as session:
        return session.scalars(
            select(Decision).where(Decision.run_id == run_id, *_waiting()).order_by(Decision.id)
        ).all()


def waiting_request(engine: Engine, run_id: UUID) -> Decision | None:
    """The oldest of them."""
    return next(iter(waiting_requests(engine, run_id)), None)


@dataclass(frozen=True)
class Pending:
    """A request that waits, with what the user needs to know to answer it."""

    run_id: UUID
    run_key: str
    request: Decision
    champion: int | None  # The run's latest, by its number. None if it has none yet.
    hypothesis: str | None  # What the champion changed.
    cost_usd: Decimal | None  # Of the proposal it is about. None if it is about something else.


def all_waiting(engine: Engine) -> list[Pending]:
    """What every run waits for, oldest first."""
    latest = (
        select(Champion.run_id, func.max(Champion.number).label("number"))
        .group_by(Champion.run_id)
        .subquery()
    )
    query = (
        select(
            Decision, Run.run_key, Champion.number, Experiment.hypothesis, ProposalRecord.cost_usd
        )
        .join(Run, Run.id == Decision.run_id)
        .outerjoin(latest, latest.c.run_id == Run.id)
        .outerjoin(Champion, (Champion.run_id == Run.id) & (Champion.number == latest.c.number))
        .outerjoin(Experiment, Experiment.id == Champion.experiment_id)
        .outerjoin(
            ProposalRecord,
            (ProposalRecord.run_id == Run.id)
            & (func.concat("P", ProposalRecord.number) == Decision.subject),
        )
        .where(*_waiting())
        .order_by(Decision.id)
    )
    with Session(engine) as session:
        return [
            Pending(request.run_id, run_key, request, champion, hypothesis, cost)
            for request, run_key, champion, hypothesis, cost in session.execute(query)
        ]


def decide(
    engine: Engine, run_id: UUID, verdict: Verdict, by: str, request: int | None = None
) -> Decision:
    """Record the user's answer to a request. ``request`` may be left out if only one waits."""
    with Session(engine, expire_on_commit=False) as session, session.begin():
        run = lock_run(session, run_id)
        waiting = session.scalars(
            select(Decision).where(Decision.run_id == run_id, *_waiting()).order_by(Decision.id)
        ).all()
        if not waiting:
            raise ApprovalError("this run is not waiting for an approval")
        if request is None and len(waiting) > 1:
            choices = "\n".join(
                f"To {describe(one)}:\n{how_to_answer(run.run_key, one)}" for one in waiting
            )
            raise ApprovalError(f"this run has {len(waiting)} requests. Name one:\n{choices}")
        chosen = [one for one in waiting if request in (None, one.id)]
        if not chosen:
            raise ApprovalError(f"request {request} is not waiting for an answer from this run")
        [decision] = chosen
        _answer(session, decision, verdict, by)
        _note(session, decision, f"The user {verdict}")
        session.flush()
        session.refresh(decision)
    return decision


# What the answers lead to.


def standing(session: Session, run_id: UUID) -> Standing:
    """What is approved as it stands now, and whether an answer could still change anything."""
    approved = set()
    for record in session.scalars(select(ProposalRecord).where(ProposalRecord.run_id == run_id)):
        for action in map(GatedAction, record.gated_actions):
            gate, name = Gate(action.value), f"P{record.number}"
            artifact = _proposal_hash(session, record, gate)
            latest = _latest(session, run_id, gate, name, artifact)
            if latest is not None and latest.verdict == Verdict.APPROVED:
                approved.add((name, action))
    waiting = session.scalar(
        select(func.count())
        .select_from(Decision)
        .where(Decision.run_id == run_id, Decision.gate != Gate.OPEN_TEST_SET, *_waiting())
    )
    return Standing(frozenset(approved), bool(waiting))


def declined(session: Session, run_id: UUID) -> frozenset[str]:
    """The proposals that the user said no to, as they stand now."""
    found = set()
    for record in session.scalars(select(ProposalRecord).where(ProposalRecord.run_id == run_id)):
        for gate in map(Gate, record.gated_actions):
            name = f"P{record.number}"
            latest = _latest(session, run_id, gate, name, _proposal_hash(session, record, gate))
            if latest is not None and latest.verdict not in (None, Verdict.APPROVED):
                found.add(name)
    return frozenset(found)


def apply_top_up(session: Session, run_id: UUID) -> Decimal:
    """Add an approved top-up to the run's budget, unless that was done. Returns what was added.

    First it closes the requests that have no answer in time, and withdraws those about something
    that has changed, or about a champion that no longer is: an approved top-up among them is not
    applied. The run's row lock makes this happen once, however many commands do it.
    """
    run = lock_run(session, run_id)
    unused = select(Decision).where(
        Decision.run_id == run_id,
        Decision.withdrawn_at.is_(None),
        Decision.applied_at.is_(None),
        or_(
            Decision.verdict.is_(None),
            (Decision.gate == Gate.RAISE_BUDGET) & (Decision.verdict == Verdict.APPROVED),
        ),
    )
    expired = set(session.scalars(select(Decision.id).where(Decision.expires_at <= func.now())))
    added = Decimal(0)
    for decision in session.scalars(unused.order_by(Decision.id)).all():
        if decision.verdict is None and decision.id in expired:
            _answer(session, decision, Verdict.EXPIRED, "mlteam")
            _note(session, decision, "No answer in time, which counts as a no")
        elif _outdated(session, run, decision):
            _withdraw(session, decision, "what it was about has changed since")
        elif decision.verdict == Verdict.APPROVED:
            assert decision.usd is not None  # As Postgres makes sure for this gate.
            run.top_up_usd += decision.usd
            decision.applied_at = func.now()
            added += decision.usd
            _note(session, decision, "The run's budget was raised")
    session.flush()
    return added


def withdraw_budget_request(session: Session, run_id: UUID, reason: str) -> None:
    """Give up the run's budget request, for example because a cheaper test settled the question.
    Possible until it is used, even if the user has approved it.
    """
    lock_run(session, run_id)
    decision = session.scalar(
        select(Decision).where(Decision.run_id == run_id, Decision.gate == Gate.RAISE_BUDGET)
    )
    if decision is None:
        raise ApprovalError("the run has made no budget request")
    if decision.applied_at is not None:
        raise ApprovalError("the top-up was already added to the run's budget")
    if decision.withdrawn_at is None:
        _withdraw(session, decision, reason)


def withdraw_waiting(
    engine: Engine, run_id: UUID, reason: str, *, keep_test_set: bool = False
) -> None:
    """Close every request of a run that has ended without an answer. The test set is opened after
    a campaign, so a request for that is kept with ``keep_test_set``.
    """
    with Session(engine) as session, session.begin():
        lock_run(session, run_id)
        waiting = select(Decision).where(Decision.run_id == run_id, *_waiting())
        if keep_test_set:
            waiting = waiting.where(Decision.gate != Gate.OPEN_TEST_SET)
        for decision in session.scalars(waiting).all():
            _withdraw(session, decision, reason)


# Records.


def _waiting() -> tuple[ColumnElement[bool], ...]:
    return (
        Decision.verdict.is_(None),
        Decision.withdrawn_at.is_(None),
        or_(Decision.expires_at.is_(None), Decision.expires_at > func.now()),
    )


def _latest(
    session: Session, run_id: UUID, gate: Gate, subject: str, artifact: str
) -> Decision | None:
    """The latest request for exactly this."""
    return session.scalar(
        select(Decision)
        .where(
            Decision.run_id == run_id,
            Decision.gate == gate,
            Decision.subject == subject,
            Decision.artifact_hash == artifact,
            Decision.withdrawn_at.is_(None),
        )
        .order_by(Decision.id.desc())
        .limit(1)
    )


def _ask(
    session: Session,
    run_id: UUID,
    gate: Gate,
    subject: str,
    artifact: str,
    *,
    what: str,
    why: str,
) -> Decision:
    """The latest request for exactly this, answered or not, or else a new one. It replaces one
    that waits about the same subject as it was before.
    """
    if (latest := _latest(session, run_id, gate, subject, artifact)) is not None:
        return latest
    _replace_waiting(session, run_id, gate, subject)
    return _file(session, run_id, gate, subject, artifact, what=what, why=why)


def _replace_waiting(session: Session, run_id: UUID, gate: Gate, subject: str) -> None:
    """Withdraw a request that waits about this subject, as another takes its place."""
    same_subject = select(Decision).where(
        Decision.run_id == run_id, Decision.gate == gate, Decision.subject == subject, *_waiting()
    )
    for decision in session.scalars(same_subject).all():
        _withdraw(session, decision, "what it was about has changed since")
    session.flush()


def _file(
    session: Session,
    run_id: UUID,
    gate: Gate,
    subject: str,
    artifact: str,
    *,
    what: str,
    why: str | None = None,
    usd: Decimal | None = None,
    expires_after: timedelta | None = None,
) -> Decision:
    decision = Decision(
        run_id=run_id,
        gate=gate.value,
        subject=subject,
        artifact_hash=artifact,
        what=_one_line(what),
        why=None if why is None else _one_line(why),
        usd=usd,
        expires_at=None if expires_after is None else func.now() + expires_after,
    )
    session.add(decision)
    session.flush()
    session.refresh(decision)
    _note(session, decision, "Asked the user")
    return decision


def _answer(session: Session, decision: Decision, verdict: Verdict, by: str) -> None:
    decision.verdict, decision.decided_by = verdict.value, by
    decision.decided_at = func.now()


def _withdraw(session: Session, decision: Decision, reason: str) -> None:
    decision.withdrawn_at = func.now()
    _note(session, decision, "Withdrew the request", reason)


def _note(session: Session, decision: Decision, event: str, reason: str | None = None) -> None:
    """Put it in the lab notebook, except about the sealed test set: agents read the notebook."""
    if decision.gate == Gate.OPEN_TEST_SET:
        return
    text = f"{event}: {describe(decision)}"
    if reason is not None:
        text += f". Reason: {_one_line(reason)}"
    # The request's ID keeps two alike apart.
    details = {"request": decision.id, "gate": decision.gate, "subject": decision.subject}
    experiment_id = jobs.current(session, decision.run_id).experiment.id
    if decision.subject != BASELINE and not decision.subject.startswith(_COLUMN):
        experiment_id = proposals.find(session, decision.run_id, decision.subject).parent_id
    kind = notebook.EntryKind.DECISION
    notebook.record(session, experiment_id, kind, STEP, text, details=details)


def _outdated(session: Session, run: Run, decision: Decision) -> bool:
    """Whether a request about a proposal no longer fits it. The graph checks the baseline's, and
    the loop goes past the audit only once all of the audit's have an answer.
    """
    about_proposal = decision.subject != BASELINE and not decision.subject.startswith(_COLUMN)
    if not about_proposal or decision.gate == Gate.OPEN_TEST_SET:
        return False
    record = proposals.find(session, run.id, decision.subject)
    if _proposal_hash(session, record, Gate(decision.gate)) != decision.artifact_hash:
        return True
    return proposals.load_parent(session, run).experiment_id != record.parent_id


def _proposal_hash(session: Session, record: ProposalRecord, gate: Gate) -> str:
    """Covers all that an approval is for: the action, the champion's code, the change to it, the
    configuration it leads to and the cost.
    """
    return _hash(
        {
            "gate": gate,
            "parent": str(record.parent_id),
            "parent_config": session.get_one(Experiment, record.parent_id).config_hash,
            "change": record.draft["change"],
            "config": record.config,
            "cost_usd": f"{record.cost_usd:.6f}",
        }
    )


def _hash(content: dict[str, Any]) -> str:
    text = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _describe_action(record: ProposalRecord, action: GatedAction) -> str:
    change, name = record.draft["change"], f"P{record.number}"
    match action:
        case GatedAction.DROP_COLUMN:
            return f"run {name}, which drops {_columns(change['columns'])}"
        case GatedAction.CHANGE_SPLIT:
            column = change["group_column"]
            return f"run {name}, which changes the split: rows with the same {column} share a fold"
        case GatedAction.FULL_GPU_RUN:
            return f"run {name} as a full GPU run, for about ${record.cost_usd:.2f}"


def _columns(names: Sequence[str]) -> str:
    return f"column{'s' if len(names) > 1 else ''} {', '.join(names)}"


def _one_line(text: str) -> str:
    """Agents and data wrote parts of it, and it is shown in a terminal: no control characters, and
    no new line that could pass for mlteam's own.
    """
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())
