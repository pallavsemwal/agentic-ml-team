"""A campaign's experiments in the order they ran: the baseline, then each try and each nomination.

A try and its nomination are one experiment in the records, but two rows here, as each had its own
fits and its own ruling. Nothing here reads the database, and nothing is decided.
"""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from agentic_ml_team.notebook import Found
from agentic_ml_team.store import Outcome
from agentic_ml_team.ui.rounds import FoldScore, Records, RoundView, proposal_name


@dataclass(frozen=True)
class Criteria:
    """What was fixed when the campaign began, as far as this page needs it."""

    metric: str = "log_loss"
    seeds: tuple[int, ...] = ()
    screen_seeds: int = 1
    min_gain: float | None = None
    explores: bool = False
    # How much worse than the champion a try may be. None without tries.
    bar: float | None = None


def criteria(entries: Iterable[Found]) -> Criteria:
    """The campaign's, or the defaults if it has not begun, or began before they were kept."""
    begun = next((found.entry for found in entries if found.entry.step == "begin"), None)
    fixed: dict[str, Any] = {} if begun is None else (begun.details or {}).get("criteria", {})
    explores = bool(fixed.get("explore"))
    return Criteria(
        metric=fixed.get("primary_metric", "log_loss"),
        seeds=tuple(fixed.get("seeds", ())),
        screen_seeds=fixed.get("screen_seeds", 1),
        min_gain=fixed.get("min_gain"),
        explores=explores,
        bar=fixed.get("explore_margin") if explores else None,
    )


@dataclass(frozen=True)
class Item:
    """One row of the sequence."""

    round: int | None  # None for the baseline.
    name: str
    what: str
    state: str
    experiment_id: UUID
    # Those with every fold done, in this stage.
    seeds: tuple[int, ...]
    fits: int
    planned: int
    gain: float | None = None
    builds_on: str = ""
    idea: str = ""  # Text of an agent.


def sequence(
    records: Records,
    views: Sequence[RoundView],
    scores: Sequence[FoldScore],
    fixed: Criteria,
    n_folds: int,
) -> list[Item]:
    """Oldest first. ``views`` are newest first, as ``rounds.rounds`` gives them."""

    def fits(number: int, wanted: Collection[int] | None) -> tuple[tuple[int, ...], int]:
        done = [
            s.seed
            for s in scores
            if s.experiment == number and (wanted is None or s.seed in wanted)
        ]
        return tuple(s for s in sorted(set(done)) if done.count(s) == n_folds), len(done)

    numbers = {champion.experiment_id: champion.number for champion in records.champions}
    current = max(numbers.values(), default=0)
    items = []
    if records.champions:
        first = records.champions[0].experiment_id
        seeds, done = fits(records.experiments[first].number, None)
        state = "champion" if current == 1 else "earlier champion"
        items.append(Item(None, "Baseline", "baseline", state, first, seeds, done, done))
    names = {r.experiment_id: proposal_name(r) for r in records.proposals if r.experiment_id}
    first_seeds = fixed.seeds[: fixed.screen_seeds]
    later = max(fixed.seeds, default=-1) + 1
    fresh = tuple(range(later, later + len(fixed.seeds)))
    nominated_in = {
        one.proposal.id: one.number
        for one in views
        if one.proposal is not None and one.lead is not None and one.lead.nominates
    }
    for one in reversed(views):
        record = one.proposal
        if record is None or record.experiment_id is None:
            continue
        experiment = records.experiments[record.experiment_id]
        nominated = nominated_in.get(record.id) == one.number
        stage = fresh if nominated else first_seeds if fixed.explores else fixed.seeds
        what = "nomination" if nominated else "try" if fixed.explores else "proposal"
        seeds, done = fits(experiment.number, stage)
        ruling = one.node("decide").entries
        details = ruling[-1].details if ruling else {}
        gain = details.get("gains", {}).get(fixed.metric, {}).get("mean")
        items.append(
            Item(
                round=one.number,
                name=proposal_name(record),
                what=what,
                state=_state(
                    details.get("decision"),
                    one.outcome,
                    nominated=nominated,
                    number=numbers.get(experiment.id),
                    current=current,
                    later_nominated=nominated_in.get(record.id),
                    outdated=numbers.get(record.parent_id) != current,
                ),
                experiment_id=experiment.id,
                seeds=seeds,
                fits=done,
                planned=n_folds * len(stage),
                gain=gain,
                builds_on="champion" if record.base_id is None else names[record.base_id],
                idea=record.hypothesis,
            )
        )
    return items


def headline(items: Sequence[Item], number: int) -> str:
    """Where the campaign stands, in a sentence or two. Only words of our own."""
    tried = [item for item in items if item.round is not None]
    said = [f"Round {number}."]
    running = [item for item in tried if item.state == "running"]
    if running:
        last = running[-1]
        doing = "Testing the nominated" if last.what == "nomination" else "Trying"
        said.append(f"{doing} {last.name}: {last.fits} of {last.planned} fits scored.")
    states = ("champion", "passed the gate: champion", "accepted: champion")
    champion = next((item for item in items if item.state in states), None)
    if champion is not None:
        best = "the baseline" if champion.round is None else champion.name
        said.append(f"The best model so far is {best}.")
    counts = {
        "dropped": sum(item.state in ("dropped", "rejected") for item in tried),
        "still alive": sum(item.state == "live" for item in tried),
    }
    if any(counts.values()):
        said.append(f"Tries: {', '.join(f'{n} {what}' for what, n in counts.items() if n)}.")
    return " ".join(said)


def _state(
    decision: str | None,
    outcome: Outcome | None,
    *,
    nominated: bool,
    number: int | None,  # The champion that it became.
    current: int,
    later_nominated: int | None,
    outdated: bool,  # The champion that it was compared with is no longer the champion.
) -> str:
    match decision:
        case "accept":
            passed = "passed the gate" if nominated else "accepted"
            return f"{passed}: " + ("champion" if number == current else "earlier champion")
        case "reject":
            return "failed the gate" if nominated else "rejected"
        case "drop":
            return "dropped"
        case "keep" if later_nominated is not None:
            return f"nominated in round {later_nominated}"
        case "keep":
            return "ended: there is a new champion" if outdated else "live"
    if outcome in (None, Outcome.PENDING, Outcome.RUNNING):
        return "running"
    return str(outcome).replace("_", " ")
