"""What the debug page's views of the proposal loop show, worked out from the records.

Nothing here reads the database: ``queries`` does, and ``charts`` and ``page`` draw the result.

Older rows of steps do not name their round, nor those of calls their step. ``split_rounds`` works
the first out from the order of the steps and the rounds that the proposals were recorded in, and
``_during`` the second from the times. All else is found by what it is about, such as
the experiment, and not by when it was written: the clocks of Postgres and the command may differ.
"""

import math
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from pydantic import ValidationError

from agentic_ml_team.diagnostician import Diagnosis
from agentic_ml_team.noise import Noise
from agentic_ml_team.notebook import Found
from agentic_ml_team.policy import has_ended
from agentic_ml_team.store import (
    Build,
    Champion,
    Decision,
    Experiment,
    LlmCall,
    NotebookEntry,
    Outcome,
    ProposalRecord,
    Step,
)

METRIC_NAMES = {
    "log_loss": "Log loss",
    "brier": "Brier score",
    "accuracy": "Error rate",
    "ndcg_at_10": "nDCG@10 loss",
    "recall_at_100": "Recall@100 loss",
}


def in_a_sentence(name: str) -> str:
    """A metric's name without its capital, unless that is part of it, as in nDCG."""
    return name[:1].lower() + name[1:]


# The steps of a round, and the policy's gates, which are part of the lead's step.
NODES = ("diagnose", "propose", "lead", "gates", "build", "score", "decide", "critique")
# What each does, for a reader who does not know the loop.
PLAIN = {
    "diagnose": "Find weak spots",
    "propose": "Suggest ideas",
    "lead": "Pick an idea",
    "gates": "Check the limits",
    "build": "Write the code",
    "score": "Train and score",
    "decide": "Keep or drop",
    "critique": "Review the work",
}

# The notebook steps that belong to a node, for entries on the experiment that the round ran.
_ENTRIES = {
    "build": ("build",),
    "score": ("score", "cross_validate"),
    "decide": ("decide",),
    "critique": ("critique",),
}


@dataclass(frozen=True)
class Tried:
    """One try at a candidate's code."""

    experiment_id: UUID
    number: int
    build: Build


@dataclass(frozen=True)
class Records:
    """All that Postgres has on a run's proposal loop."""

    steps: Sequence[Step]  # Those of the loop, oldest first.
    calls: Sequence[LlmCall]
    entries: Sequence[Found]
    proposals: Sequence[ProposalRecord]
    experiments: Mapping[UUID, Experiment]
    builds: Sequence[Tried]
    champions: Sequence[Champion]
    requests: Sequence[Decision]
    waiting: Collection[int]  # The requests that can still be answered.
    # What an experiment's jobs cost, by the node that ran them: "build" or "score".
    compute: Mapping[tuple[UUID, str], Decimal]


@dataclass(frozen=True)
class Pick:
    proposal: str | None  # None: the lead chose to stop.
    reason: str
    nominates: bool = False


@dataclass(frozen=True)
class NodeView:
    """One node of a round, with everything that it left."""

    name: str
    status: str
    note: str = ""  # In a few words, what came of it. Never text of an agent.
    seconds: float | None = None
    cost: Decimal | None = None  # None if it neither asked a model nor ran a job.
    times: int = 0
    errors: Sequence[str] = ()
    entries: Sequence[NotebookEntry] = ()  # Oldest first.
    calls: Sequence[LlmCall] = ()
    proposals: Sequence[ProposalRecord] = ()
    tries: Sequence[Tried] = ()
    requests: Sequence[Decision] = ()


@dataclass(frozen=True)
class RoundView:
    number: int
    nodes: Sequence[NodeView]  # One for each of NODES, in order.
    lead: Pick | None = None
    shadow: Pick | None = None
    allowed: Sequence[str] = ()
    blocked: Mapping[str, Sequence[str]] = field(default_factory=dict)  # Why, by proposal.
    reasons: Mapping[str, str] = field(default_factory=dict)  # The proposer's, by proposal.
    proposal: ProposalRecord | None = None  # The one that ran.
    outcome: Outcome | None = None

    def node(self, name: str) -> NodeView:
        return self.nodes[NODES.index(name)]


def proposal_name(record: ProposalRecord) -> str:
    return f"P{record.number}"


# The timeline.


def split_rounds(
    steps: Sequence[Step], proposals: Iterable[ProposalRecord]
) -> dict[int, list[Step]]:
    """The loop's steps, oldest first, by round.

    A round begins with a diagnosis, or with the lead if the campaign waited for the user before
    one. A step that failed or was killed runs again in the same round. Each step of the proposer
    that finished recorded one turn of proposals, and those name their round, so a round that was
    told apart wrongly does not shift the numbers of the later ones.
    """
    groups: list[list[Step]] = []
    for step in steps:
        last = groups[-1][-1] if groups else None
        if last is None:
            begins = True
        elif step.round is not None and last.round is not None:
            begins = step.round != last.round
        elif step.name == "diagnose":
            begins = last.name != "diagnose" or _finished(last)
        else:
            begins = step.name == "lead" and last.name in ("score", "decide", "critique")
        if begins:
            groups.append([])
        groups[-1].append(step)

    turns = iter(sorted({(record.round, record.turn) for record in proposals}))
    rounds: dict[int, list[Step]] = {}
    number = 0
    for group in groups:
        proposed = [step for step in group if step.name == "propose" and _finished(step)]
        known = [turn[0] for _, turn in zip(proposed, turns, strict=False)]
        recorded = [step.round for step in group if step.round is not None]
        number = next(iter(recorded or known), number + 1)
        rounds.setdefault(number, []).extend(group)
    return rounds


def _finished(step: Step) -> bool:
    return step.ended_at is not None and step.error is None


def rounds(records: Records, *, driven: bool, now: datetime) -> list[RoundView]:
    """Every round, newest first. ``driven``: a command is running the loop now."""
    split = split_rounds(records.steps, records.proposals)
    latest = max(split, default=0)
    return [
        _round(records, number, steps, driven=driven and number == latest, now=now)
        for number, steps in sorted(split.items(), reverse=True)
    ]


def _round(
    records: Records, number: int, steps: Sequence[Step], *, driven: bool, now: datetime
) -> RoundView:
    entries = [found.entry for found in reversed(records.entries)]
    proposed = [record for record in records.proposals if record.round == number]
    chose = [e for e in entries if e.step == "lead" and e.details.get("round") == number]
    choice = chose[-1].details if chose else {}
    reasons = {
        name: reason
        for entry in entries
        if entry.step == "propose" and entry.details.get("round") == number
        for name, reason in entry.details.get("reasons", {}).items()
    }
    lead, shadow = _pick(choice.get("lead")), _pick(choice.get("shadow"))
    picked = None if lead is None else lead.proposal
    ran = next((r for r in records.proposals if proposal_name(r) == picked), None)
    experiment_id = None if ran is None else ran.experiment_id
    experiment = None if experiment_id is None else records.experiments[experiment_id]
    outcome = None if experiment is None else experiment.status
    ruled = [e for e in entries if e.experiment_id == experiment_id and e.step == "decide"]
    # A try and its nomination are one experiment in two rounds.
    mine = next((e for e in ruled if e.details.get("round") == number), None)
    after = None if mine is None else next((e for e in ruled if e.id > mine.id), None)
    if mine is not None and mine.status is not None:
        outcome = mine.status
    champion = _champion_of(records, proposed, ran)
    own = {proposal_name(record) for record in proposed}
    requests = [request for request in records.requests if request.subject in own]
    tries = [tried for tried in records.builds if tried.experiment_id == experiment_id]
    names = {step.name for step in steps}
    # A step that hands over a failure ends as it should, so its row has no error.
    broke = None
    if outcome is not None and _untested(outcome):
        broke = "score" if "score" in names else "build"

    def about(name: str) -> list[NotebookEntry]:
        if name == "diagnose":
            return [e for e in entries if e.step == name and e.experiment_id == champion]
        if name == "lead":
            ended = f"Round {number} ended "
            return chose + [
                e for e in entries if e.step == "end_round" and e.summary.startswith(ended)
            ]
        if experiment_id is None:
            return []
        kinds = _ENTRIES.get(name, ())
        found = [e for e in entries if e.experiment_id == experiment_id and e.step in kinds]
        if name == "critique" and mine is not None:
            return [e for e in found if e.id > mine.id and (after is None or e.id < after.id)]
        return [e for e in found if e.details.get("round", number) == number]

    def view(name: str) -> NodeView:
        if name == "gates":
            asked = _status([step for step in steps if step.name == "lead"], driven=driven)
            return _gates(records, requests, choice, lead=asked, driven=driven)
        mine = [step for step in steps if step.name == name]
        calls = [c for c in records.calls if any(_during(c, step, steps) for step in mine)]
        found = about(name)
        costs = [call.cost_usd for call in calls if call.cost_usd is not None]
        if experiment_id is not None and (experiment_id, name) in records.compute:
            costs.append(records.compute[experiment_id, name])
        status = _status(mine, driven=driven)
        if name == broke and status == "done":
            status = "failed"
        return NodeView(
            name=name,
            status=status,
            note=_note(name, status, found, calls, proposed, tries, lead, shadow, outcome),
            seconds=_seconds(mine, now if driven else None),
            cost=sum(costs, Decimal(0)) if costs else None,
            times=len(mine),
            errors=[step.error for step in mine if step.error is not None],
            entries=found,
            calls=calls,
            proposals=proposed if name == "propose" else (),
            tries=tries if name == "build" else (),
        )

    return RoundView(
        number=number,
        nodes=[view(name) for name in NODES],
        lead=lead,
        shadow=shadow,
        allowed=choice.get("allowed", []),
        blocked=choice.get("blocked", {}),
        reasons=reasons,
        proposal=ran,
        outcome=outcome,
    )


def _untested(outcome: Outcome) -> bool:
    """It ended without a ruling, because something failed."""
    return has_ended(outcome) and outcome not in (Outcome.ACCEPTED, Outcome.REJECTED)


def _pick(details: dict[str, Any] | None) -> Pick | None:
    if details is None:
        return None
    nominates = details.get("action") == "nominate"
    return Pick(details["proposal_id"], details["reason"], nominates)


def _champion_of(
    records: Records, proposed: Sequence[ProposalRecord], ran: ProposalRecord | None
) -> UUID | None:
    """The champion that the round set out to improve. Before it has proposals, the latest one."""
    if proposed:
        return proposed[0].parent_id
    if ran is not None:
        return ran.parent_id
    return (
        max(records.champions, key=lambda c: c.number).experiment_id if records.champions else None
    )


def _status(steps: Sequence[Step], *, driven: bool) -> str:
    if not steps:
        return "waiting" if driven else "not run"
    latest = steps[-1]
    if latest.ended_at is None:
        return "running" if driven else "interrupted"
    return "done" if latest.error is None else "failed"


def _seconds(steps: Sequence[Step], now: datetime | None) -> float | None:
    """How long the steps took together. One that was killed has no end, so it is left out."""
    spans = [(s.started_at, s.ended_at) for s in steps if s.ended_at is not None]
    if now is not None and steps and steps[-1].ended_at is None:
        spans.append((steps[-1].started_at, now))
    if not spans:
        return None
    return sum(max(0.0, (end - start).total_seconds()) for start, end in spans)


def _during(call: LlmCall, step: Step, steps: Sequence[Step]) -> bool:
    """Whether the step made the call. One clock wrote both: that of the command."""
    if call.step_id is not None:
        return call.step_id == step.id
    if call.started_at < step.started_at:
        return False
    if step.ended_at is not None:
        return call.started_at <= step.ended_at
    # Killed: its calls are those before the next step, here or in the next round.
    later = [other.started_at for other in steps if other.started_at > step.started_at]
    return not later or call.started_at < min(later)


def _gates(
    records: Records,
    requests: Sequence[Decision],
    choice: dict[str, Any],
    *,
    lead: str,  # The status of its step, which begins with the gates.
    driven: bool,
) -> NodeView:
    waiting = sum(request.id in records.waiting for request in requests)
    allowed, blocked = len(choice.get("allowed", [])), len(choice.get("blocked", {}))
    notes = []
    if choice:
        status = "done"
        notes.append(f"{allowed} allowed, {blocked} blocked")
    elif waiting:
        status = "waiting for you"
    elif lead == "done":
        status = "blocked"
        notes.append("nothing may run")
    else:
        status = "waiting" if driven else "not run"
    if waiting:
        notes.append(f"{_count(waiting, 'request')} waiting")
    # Only the user's time: the policy itself takes none. Both ends are on the clock of Postgres.
    answered = [
        (request.decided_at - request.requested_at).total_seconds()
        for request in requests
        if request.decided_at is not None
    ]
    return NodeView(
        name="gates",
        status=status,
        note=", ".join(notes),
        seconds=max(answered) if answered else None,
        times=int(lead not in ("not run", "waiting")),
        requests=requests,
    )


def _note(
    name: str,
    status: str,
    entries: Sequence[NotebookEntry],
    calls: Sequence[LlmCall],
    proposed: Sequence[ProposalRecord],
    tries: Sequence[Tried],
    lead: Pick | None,
    shadow: Pick | None,
    outcome: Outcome | None,
) -> str:
    if status in ("not run", "waiting"):
        return ""
    match name:
        case "diagnose" if entries:
            if status == "done" and not calls and _findings(entries[-1]):
                return "as before: same champion"
            return _count(_findings(entries[-1]), "finding")
        case "propose" if proposed:
            repeats = sum(record.repeats_id is not None for record in proposed)
            refused = f", {_count(repeats, 'repeat')} refused" if repeats else ""
            return _count(len(proposed), "proposal") + refused
        case "lead" if lead is not None and shadow is not None:
            agrees = "agrees" if lead.proposal == shadow.proposal else "differs"
            return f"{lead.proposal or 'stop'}; shadow rule: {shadow.proposal}, {agrees}"
        case "lead" if lead is not None:
            return f"nominated {lead.proposal}" if lead.nominates else f"{lead.proposal or 'stop'}"
        case "build" if tries:
            return _count(repairs(tries), "repair")
        case "decide" if outcome is not None and entries:
            ruling = entries[-1].details.get("decision")
            if ruling == "keep":
                return f"alive, {entries[-1].details['flag']} the bar"
            return "dropped after the first seeds" if ruling == "drop" else str(outcome)
        case "score" if entries and "seeds" in entries[-1].details:
            return _count(len(entries[-1].details["seeds"]), "seed")
        case "critique" if entries:
            return _count(len(entries[-1].details.get("concerns", [])), "concern")
    return ""


def _findings(entry: NotebookEntry) -> int:
    return len(entry.details.get("report", {}).get("findings", []))


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def repairs(tries: Sequence[Tried]) -> int:
    """How often the code went back to the engineer: each failure but one that ended the build."""
    failed = sum(tried.build.problem is not None for tried in tries)
    return failed - int(bool(tries) and tries[-1].build.problem is not None)


# Scores.


@dataclass(frozen=True)
class FoldScore:
    """One experiment on one fold with one seed: the mean loss of the fold's rows, by metric."""

    experiment: int
    fold: int
    seed: int
    losses: Mapping[str, float]


@dataclass(frozen=True)
class Pair:
    fold: int
    seed: int
    champion: float
    candidate: float

    @property
    def label(self) -> str:
        return f"Fold {self.fold + 1}, seed {self.seed}"

    @property
    def gain(self) -> float:
        """As the acceptance rule counts it. Losses, so positive is better."""
        return self.champion - self.candidate


@dataclass(frozen=True)
class Spread:
    """A candidate beside the champion that it was compared with."""

    candidate: Experiment
    champion: Experiment
    champion_number: int
    proposal: ProposalRecord
    pairs: Sequence[Pair]  # By seed, then fold.
    seeds: tuple[int, ...]  # Those with every fold done, so that a mean says something.
    ruling: NotebookEntry | None  # None until it was decided.

    def gain(self, metric: str) -> dict[str, float | None] | None:
        """The paired gain that the ruling was based on."""
        if self.ruling is None:
            return None
        found: dict[str, float | None] | None = self.ruling.details.get("gains", {}).get(metric)
        return found


def criteria(entries: Iterable[Found]) -> dict[str, str]:
    """The metric and the smallest gain that were fixed when the campaign began.

    The loop records them as text: "The criteria are fixed: min_gain 0.01, ...".
    """
    for found in entries:
        if found.entry.step == "begin":
            pairs = re.findall(r"\b(min_gain|primary_metric) ([^\s,]+)", found.entry.summary)
            return dict(pairs)
    return {}


def min_gain(fixed: Mapping[str, str]) -> float | None:
    try:
        return float(fixed["min_gain"])
    except (KeyError, ValueError):
        return None


def spreads(
    records: Records, scores: Sequence[FoldScore], metric: str, n_folds: int
) -> list[Spread]:
    """Every candidate with a scored fold, newest first."""
    by_number: dict[int, dict[tuple[int, int], float]] = {}
    for score in scores:
        if metric in score.losses:
            folds = by_number.setdefault(score.experiment, {})
            folds[score.seed, score.fold] = score.losses[metric]
    numbers = {champion.experiment_id: champion.number for champion in records.champions}
    rulings = {
        found.entry.experiment_id: found.entry
        for found in records.entries
        if found.entry.step == "decide"
    }
    made = []
    for proposal in records.proposals:
        if proposal.experiment_id is None or proposal.parent_id not in numbers:
            continue
        candidate = records.experiments[proposal.experiment_id]
        champion = records.experiments[proposal.parent_id]
        theirs = by_number.get(champion.number, {})
        pairs = [
            Pair(fold, seed, theirs[seed, fold], loss)
            for (seed, fold), loss in sorted(by_number.get(candidate.number, {}).items())
            if (seed, fold) in theirs
        ]
        if not pairs:
            continue
        done = [pair.seed for pair in pairs]
        made.append(
            Spread(
                candidate=candidate,
                champion=champion,
                champion_number=numbers[champion.id],
                proposal=proposal,
                pairs=pairs,
                seeds=tuple(s for s in sorted(set(done)) if done.count(s) == n_folds),
                ruling=rulings.get(candidate.id),
            )
        )
    return sorted(made, key=lambda spread: spread.candidate.number, reverse=True)


def error_bar(noise: Noise) -> float:
    """The standard error. With one seed it comes from the rows alone, as the seeds' part is not
    known, so then it is smaller than the real one.
    """
    return noise.s_row / math.sqrt(noise.rows) if noise.se is None else noise.se


# Where a champion fails.


@dataclass(frozen=True)
class Diagnosed:
    champion: int  # Its number.
    experiment: int
    diagnosis: Diagnosis

    @property
    def causes(self) -> dict[str, str]:
        """What the agent said of the findings that it named, by finding."""
        return {f.evidence.id: f.likely_cause for f in self.diagnosis.failures}


def diagnoses(records: Records) -> list[Diagnosed]:
    """The latest diagnosis of each champion, newest champion first."""
    numbers = {champion.experiment_id: champion.number for champion in records.champions}
    found: dict[int, Diagnosed] = {}
    for item in records.entries:  # Newest first.
        number = numbers.get(item.entry.experiment_id)
        if item.entry.step != "diagnose" or number is None or number in found:
            continue
        try:
            diagnosis = Diagnosis.model_validate(item.entry.details)
        except ValidationError:
            continue  # From another version of mlteam. The Notebook tab still has its summary.
        found[number] = Diagnosed(number, item.experiment, diagnosis)
    return [found[number] for number in sorted(found, reverse=True)]
