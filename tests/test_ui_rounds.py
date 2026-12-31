"""How the debug page works out its views of the proposal loop, on records made by hand.

``test_loop`` opens the page over a round that the loop itself recorded.
"""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest

from agentic_ml_team.diagnostics import SliceFinding
from agentic_ml_team.noise import Noise
from agentic_ml_team.notebook import Found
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
from agentic_ml_team.ui import charts, rounds
from agentic_ml_team.ui.rounds import FoldScore, Pair, Records, Tried

START = datetime(2026, 1, 1, tzinfo=UTC)
RUN = uuid4()
BASELINE, CANDIDATE = uuid4(), uuid4()
ROUND = ("diagnose", "propose", "lead", "build", "score", "decide", "critique")


def at(second: float) -> datetime:
    return START + timedelta(seconds=second)


def step(name: str, *, second: float = 0, took: float | None = 5, error: str | None = None) -> Step:
    """``took`` is None for a step that is running or was killed."""
    return Step(
        id=uuid4(),
        run_id=RUN,
        attempt=1,
        name=name,
        started_at=at(second),
        ended_at=None if took is None else at(second + took),
        error=error,
    )


def in_order(*steps: Step) -> list[Step]:
    """One every 10 seconds."""
    for index, one in enumerate(steps):
        length = None if one.ended_at is None else one.ended_at - one.started_at
        one.started_at = at(10 * index)
        one.ended_at = None if length is None else one.started_at + length
    return list(steps)


def proposal(
    number: int, *, round: int = 1, turn: int = 1, experiment: UUID | None = None, **more: Any
) -> ProposalRecord:
    return ProposalRecord(
        id=uuid4(),
        run_id=RUN,
        number=number,
        round=round,
        turn=turn,
        parent_id=BASELINE,
        type="other",
        hypothesis=f"Idea {number}",
        experiment_id=experiment,
        **more,
    )


def entry(step: str, experiment: UUID = CANDIDATE, text: str = "s", **details: Any) -> Found:
    made = NotebookEntry(
        experiment_id=experiment, step=step, summary=text, details=details, created_at=START
    )
    return Found(made, 1 if experiment == BASELINE else 2, "key")


def picked(
    lead: str | None,
    shadow: str = "P1",
    *,
    round: int = 1,
    blocked: dict[str, list[str]] | None = None,
) -> Found:
    return entry(
        "lead",
        BASELINE,
        round=round,
        lead={"action": "run", "proposal_id": lead, "reason": "r"},
        shadow={"proposal_id": shadow, "reason": "it is the cheapest"},
        allowed=["P1", "P2"],
        blocked=blocked or {},
    )


def tried(number: int, problem: str | None = None) -> Tried:
    package = "sha256:x" if problem is None else None
    build = Build(attempt_id=uuid4(), summary="s", diff="", problem=problem, package=package)
    return Tried(CANDIDATE, number, build)


def records(
    steps: Sequence[Step],
    *,
    status: Outcome = Outcome.ACCEPTED,
    entries: Sequence[Found] = (),  # Oldest first.
    proposals: Sequence[ProposalRecord] | None = None,
    **more: Any,
) -> Records:
    given: dict[str, Any] = {
        "calls": [],
        "builds": [],
        "requests": [],
        "waiting": set(),
        "compute": {},
        "champions": [champion(1, BASELINE)],
    }
    return Records(
        steps=steps,
        entries=list(reversed(entries)),
        proposals=[proposal(1, experiment=CANDIDATE)] if proposals is None else proposals,
        experiments={
            BASELINE: Experiment(id=BASELINE, number=1, status=Outcome.EVALUATED),
            CANDIDATE: Experiment(id=CANDIDATE, number=2, status=status),
        },
        **given | more,
    )


def champion(number: int, experiment: UUID) -> Champion:
    return Champion(run_id=RUN, number=number, experiment_id=experiment, created_at=START)


def only_round(found: Records, *, driven: bool = False, second: float = 1000) -> rounds.RoundView:
    [one] = rounds.rounds(found, driven=driven, now=at(second))
    return one


# Which round a step belongs to.


def shape(steps: Sequence[Step], *proposals: ProposalRecord) -> dict[int, list[str]]:
    found = rounds.split_rounds(steps, proposals)
    return {number: [one.name for one in ours] for number, ours in found.items()}


def test_each_diagnosis_begins_a_round() -> None:
    steps = [step(name) for name in ROUND * 2]
    assert shape(steps, proposal(1), proposal(2, round=2)) == {1: list(ROUND), 2: list(ROUND)}


def test_turns_and_repeated_steps_stay_in_their_round() -> None:
    steps = [
        step("diagnose", error="overloaded"),
        step("diagnose", took=None),  # Killed.
        step("diagnose"),
        step("propose", error="overloaded"),
        step("propose"),
        step("lead"),
        step("propose"),  # Everything was a repeat, so others were asked for.
        step("lead"),
        step("diagnose"),
        step("propose"),
    ]
    found = shape(steps, proposal(1), proposal(2, turn=2), proposal(3, round=2))
    assert {number: len(names) for number, names in found.items()} == {1: 8, 2: 2}


def test_lead_begins_a_round_that_waited_for_the_user_first() -> None:
    steps = [step(name) for name in (*ROUND, "lead", "build")]
    assert shape(steps, proposal(1)) == {1: list(ROUND), 2: ["lead", "build"]}


def test_proposals_put_the_round_numbers_right() -> None:
    """After a failed build, a lead without a diagnosis looks like the same round. It was round 2,
    so what follows is round 3.
    """
    names = ("diagnose", "propose", "lead", "build", "lead", "build", "diagnose", "propose")
    found = shape([step(name) for name in names], proposal(1), proposal(2, round=3))
    assert {number: len(steps) for number, steps in found.items()} == {1: 6, 3: 2}


def test_no_steps_no_rounds() -> None:
    assert rounds.rounds(records([], proposals=[]), driven=False, now=START) == []


# The timeline.


def test_round_shows_every_node_in_order_with_time_and_cost() -> None:
    steps = in_order(*(step(name) for name in ROUND))
    calls = [
        LlmCall(id=uuid4(), agent="lead", started_at=at(21), cost_usd=Decimal("0.25")),
        LlmCall(id=uuid4(), agent="ML engineer", started_at=at(31), cost_usd=Decimal("0.5")),
        LlmCall(id=uuid4(), agent="critic", started_at=at(61), cost_usd=None),
    ]
    one = only_round(
        records(
            steps,
            calls=calls,
            compute={(CANDIDATE, "build"): Decimal(1), (CANDIDATE, "score"): Decimal(3)},
            builds=[tried(1, "it broke"), tried(2)],
            entries=[
                entry("diagnose", BASELINE, report={"findings": [{}, {}]}),
                picked("P1", "P2", blocked={"P3": ["needs_approval"]}),
                entry("score", seeds=[0, 1]),
                entry("decide", decision="accept"),
                entry("critique", concerns=[{}]),
            ],
        )
    )
    assert [node.name for node in one.nodes] == [
        "diagnose", "propose", "lead", "gates", "build", "score", "decide", "critique",
    ]  # fmt: skip
    assert {node.status for node in one.nodes} == {"done"}
    assert [node.seconds for node in one.nodes] == [5, 5, 5, None, 5, 5, 5, 5]
    costs = {node.name: node.cost for node in one.nodes if node.cost is not None}
    assert costs == {"lead": Decimal("0.25"), "build": Decimal("1.5"), "score": Decimal(3)}
    assert {node.name: node.note for node in one.nodes} == {
        "diagnose": "as before: same champion",  # No model was asked.
        "propose": "1 proposal",
        "lead": "P1; shadow rule: P2, differs",
        "gates": "2 allowed, 1 blocked",
        "build": "1 repair",
        "score": "2 seeds",
        "decide": "accepted",
        "critique": "1 concern",
    }
    assert one.proposal is not None and one.proposal.number == 1
    assert one.outcome == Outcome.ACCEPTED


def test_times_of_a_repeated_step_add_up_and_a_killed_one_has_none() -> None:
    steps = in_order(
        step("diagnose", took=None), step("diagnose", took=4, error="e"), step("diagnose")
    )
    node = only_round(records(steps, proposals=[])).node("diagnose")
    assert (node.status, node.seconds, node.times, node.errors) == ("done", 9, 3, ["e"])

    [killed] = in_order(step("diagnose", took=None))
    node = only_round(records([killed], proposals=[])).node("diagnose")
    assert (node.status, node.seconds) == ("interrupted", None)


def test_running_round_counts_the_time_so_far_and_waits_for_the_rest() -> None:
    steps = in_order(step("diagnose"), step("propose", took=None))
    one = only_round(records(steps, proposals=[]), driven=True, second=17)
    assert [node.status for node in one.nodes] == ["done", "running"] + ["waiting"] * 6
    assert one.node("propose").seconds == 7


def test_only_the_latest_round_can_be_running() -> None:
    steps = in_order(step("diagnose"), step("propose"), step("diagnose", took=None))
    newest, oldest = rounds.rounds(records(steps, proposals=[]), driven=True, now=at(30))
    assert newest.node("diagnose").status == "running"
    assert oldest.node("lead").status == "not run"


@pytest.mark.parametrize(
    ("status", "names", "broken"),
    [
        (Outcome.IMPLEMENTATION_FAILED, ROUND[:4], "build"),
        (Outcome.INFRASTRUCTURE_FAILED, ROUND[:4], "build"),
        (Outcome.UNDETERMINED, ROUND[:5], "score"),
        (Outcome.REJECTED, ROUND, None),
    ],
)
def test_node_that_left_the_idea_untested_shows_as_failed(
    status: Outcome, names: Sequence[str], broken: str | None
) -> None:
    """Its step ended as it should, so the step's own row has no error."""
    steps = in_order(*(step(name) for name in names))
    one = only_round(records(steps, status=status, entries=[picked("P1")]))
    failed = [node.name for node in one.nodes if node.status == "failed"]
    assert failed == ([] if broken is None else [broken])


def test_each_round_has_its_own_pick() -> None:
    """An idea of round 1 may run in round 2."""
    steps = in_order(*(step(name) for name in (*ROUND[:3], *ROUND)))
    proposals = [proposal(1), proposal(2, experiment=CANDIDATE), proposal(3, round=2)]
    entries = [picked(None), picked("P2", "P3", round=2), entry("decide", decision="drop")]
    second, first = rounds.rounds(
        records(steps, proposals=proposals, entries=entries, status=Outcome.REJECTED),
        driven=False,
        now=at(1000),
    )
    assert (first.proposal, first.outcome) == (None, None)
    assert first.node("lead").note == "stop; shadow rule: P1, differs"
    assert not first.node("decide").entries
    assert second.proposal is proposals[1]
    assert second.node("decide").note == "dropped after the first seeds"
    assert [record.number for record in second.node("propose").proposals] == [3]


def test_repairs_are_counted_without_the_failure_that_ended_the_build() -> None:
    assert rounds.repairs([]) == 0
    assert rounds.repairs([tried(1)]) == 0
    assert rounds.repairs([tried(1, "a"), tried(2, "b"), tried(3)]) == 2
    assert rounds.repairs([tried(1, "a"), tried(2, "b")]) == 1


def test_gates_say_when_the_round_waits_for_the_user() -> None:
    request = Decision(id=7, run_id=RUN, subject="P1", what="drop z", requested_at=START)
    other = Decision(id=8, run_id=RUN, subject="baseline", what="drop x", requested_at=START)
    steps = in_order(*(step(name) for name in ROUND[:3]))
    asked = records(steps, proposals=[proposal(1)], requests=[request, other], waiting={7, 8})
    gates = only_round(asked).node("gates")
    assert (gates.status, gates.note) == ("waiting for you", "1 request waiting")
    assert gates.requests == [request]
    assert gates.seconds is None  # Nobody has answered.

    # Something else could run meanwhile.
    asked = records(steps, requests=[request], waiting={7}, entries=[picked("P1")])
    gates = only_round(asked).node("gates")
    assert (gates.status, gates.note) == ("done", "2 allowed, 0 blocked, 1 request waiting")


def test_gates_have_no_ruling_until_the_lead_has_finished() -> None:
    steps = in_order(step("diagnose"), step("propose"), step("lead", took=None))
    assert only_round(records(steps), driven=True).node("gates").status == "waiting"
    assert only_round(records(steps)).node("gates").status == "not run"


# Scores.


def test_criteria_are_read_from_the_notebook() -> None:
    text = (
        "The criteria are fixed: accept_policy statistical, primary_metric brier, "
        "guard_hard_limits {'accuracy': 0.05}, min_gain 0.017, seeds [0, 1]"
    )
    fixed = rounds.criteria([entry("propose", BASELINE), entry("begin", BASELINE, text)])
    assert fixed == {"primary_metric": "brier", "min_gain": "0.017"}
    assert rounds.min_gain(fixed) == 0.017
    assert rounds.min_gain(rounds.criteria([])) is None


def scores(experiment: int, *losses: tuple[int, int, float]) -> list[FoldScore]:
    return [FoldScore(experiment, fold, seed, {"log_loss": loss}) for fold, seed, loss in losses]


def test_candidate_is_paired_with_its_champion() -> None:
    champions = scores(1, (0, 0, 0.5), (1, 0, 0.6), (0, 1, 0.52), (1, 1, 0.61))
    candidate = scores(2, (1, 0, 0.5), (0, 0, 0.45), (0, 1, 0.5))
    ruling = entry("decide", gains={"log_loss": {"mean": 0.07}})
    [spread] = rounds.spreads(
        records([], entries=[ruling]), [*champions, *candidate], "log_loss", n_folds=2
    )
    assert [pair.label for pair in spread.pairs] == [
        "Fold 1, seed 0", "Fold 2, seed 0", "Fold 1, seed 1",
    ]  # fmt: skip
    assert [pair.gain for pair in spread.pairs] == pytest.approx([0.05, 0.1, 0.02])
    assert spread.seeds == (0,)  # The other seed lacks a fold, so a mean over it would mislead.
    assert spread.champion_number == 1
    assert spread.gain("log_loss") == {"mean": 0.07}
    assert spread.gain("brier") is None


def test_candidate_without_a_scored_fold_has_no_spread() -> None:
    assert rounds.spreads(records([]), scores(1, (0, 0, 0.5)), "log_loss", 2) == []


def test_error_bar_of_one_seed_comes_from_the_rows() -> None:
    assert rounds.error_bar(Noise(0.5, 0.2, None, rows=100, seeds=1)) == pytest.approx(0.02)
    both = Noise(0.5, 0.2, 0.01, rows=100, seeds=2)
    assert rounds.error_bar(both) == both.se


# Where a champion fails.


def finding(number: int) -> SliceFinding:
    return SliceFinding(
        id=f"F{number}", kind="weak_slice", where="Sex = female", columns=["Sex"], rows=50,
        share_of_rows=0.1, share_of_loss=0.3, loss=0.9, loss_elsewhere=0.4, error_rate=0.4,
        error_rate_elsewhere=0.2, expected_error_rate=0.3, calibration_gap=None, z=5.0,
    )  # fmt: skip


def diagnosis(summary: str) -> dict[str, Any]:
    findings = [finding(1).model_dump(), finding(2).model_dump()]
    return {
        "summary": summary,
        "failures": [{"likely_cause": "Few rows", "evidence": findings[1]}],
        "report": {
            "metric": "log_loss", "rows": 500, "seeds": 2, "loss": 0.45, "error_rate": 0.22,
            "expected_error_rate": 0.21, "gap_of": "g", "tests": 9, "z_needed": 3.0,
            "min_rows": 30, "findings": findings, "not_covered": [], "notes": [],
        },
    }  # fmt: skip


def test_latest_diagnosis_of_each_champion_newest_first() -> None:
    entries = [
        entry("diagnose", BASELINE, **diagnosis("old")),
        entry("diagnose", BASELINE, **diagnosis("new")),
        entry("diagnose", CANDIDATE, **diagnosis("second")),
        entry("diagnose", CANDIDATE, anything="that this version cannot read"),
    ]
    crowned = [champion(1, BASELINE), champion(2, CANDIDATE)]
    found = rounds.diagnoses(records([], entries=entries, champions=crowned))
    assert [(d.champion, d.diagnosis.summary) for d in found] == [(2, "second"), (1, "new")]
    assert found[0].causes == {"F2": "Few rows"}


# The charts, by the rows that they hand to Vega-Lite.


def values(spec: charts.Spec) -> list[dict[str, Any]]:
    """The rows of every layer."""
    found = []

    def walk(part: dict[str, Any]) -> None:
        found.extend(part.get("data", {}).get("values", []))
        for layer in part.get("layer", []):
            walk(layer)

    walk(spec)
    for rows in spec.get("datasets", {}).values():  # Where Altair may gather them.
        found.extend(rows)
    return found


PAIRS = [Pair(0, 0, 0.5, 0.45), Pair(1, 0, 0.6, 0.62)]


def test_spread_chart_has_both_means_with_their_error_bars() -> None:
    bars = charts.Bar(0.55, 0.01), charts.Bar(0.535, 0.02)
    rows = values(charts.spread(PAIRS, *bars, "log_loss", charts.LIGHT))
    means = {row["who"]: (row["low"], row["high"]) for row in rows if "se" in row}
    assert means["Champion"] == pytest.approx((0.54, 0.56))
    assert means["Candidate"] == pytest.approx((0.515, 0.555))
    assert len([row for row in rows if "who" in row and "se" not in row]) == 4
    assert not [
        r for r in values(charts.spread(PAIRS, None, None, "brier", charts.DARK)) if "se" in r
    ]


def test_gain_chart_has_the_min_gain_line() -> None:
    rows = values(charts.gains(PAIRS, charts.Bar(0.015, 0.01), 0.017, "log_loss", charts.LIGHT))
    assert {"at": 0.017, "name": "min_gain 0.017"} in rows
    assert {"at": 0} in rows
    assert [row["value"] for row in rows if "Fold" in row.get("label", "")] == pytest.approx(
        [0.05, -0.02]
    )
    without = values(charts.gains(PAIRS, None, None, "log_loss", charts.LIGHT))
    assert not [row for row in without if "name" in row]


def test_group_and_champion_charts() -> None:
    rows = values(charts.error_groups([finding(1)], 0.22, charts.LIGHT))
    assert {"at": 0.22, "name": "All rows: 22.0%"} in rows
    assert [row["rate"] for row in rows if "rate" in row] == [0.4]
    crowned = [(1, at(0), charts.Bar(0.5, 0.01)), (2, at(60), charts.Bar(0.45, 0.01))]
    rows = values(charts.champions(crowned, "log_loss", charts.LIGHT))
    assert [row["label"] for row in rows[:2]] == ["Champion 1", "Champion 2"]


def test_a_try_and_its_nomination_are_two_rounds_of_one_experiment() -> None:
    def numbered(id: int, found: Found) -> Found:
        found.entry.id = id
        return found

    kept, accepted = (
        entry("decide", round=1, decision="keep", flag="above", margin=0.01),
        entry("decide", round=2, decision="accept"),
    )
    kept.entry.status, accepted.entry.status = Outcome.EVALUATED, Outcome.ACCEPTED
    nominated = picked("P1", round=2)
    nominated.entry.details |= {
        "lead": {"action": "nominate", "proposal_id": "P1", "reason": "r"}, "shadow": None,
    }  # fmt: skip
    entries = [
        numbered(1, picked("P1")),
        numbered(2, entry("score", round=1, seeds=[0])),
        numbered(3, kept),
        numbered(4, entry("critique", concerns=[])),
        numbered(5, nominated),
        numbered(6, entry("score", round=2, seeds=[5, 6])),
        numbered(7, accepted),
        numbered(8, entry("critique", concerns=[{}])),
    ]
    steps = in_order(*(step(name) for name in (*ROUND, "lead", "score", "decide", "critique")))
    second, first = rounds.rounds(records(steps, entries=entries), driven=False, now=at(1000))
    assert (first.outcome, second.outcome) == (Outcome.EVALUATED, Outcome.ACCEPTED)
    assert first.node("decide").note == "alive, above the bar"
    assert second.node("decide").note == "accepted"
    assert (first.node("score").note, second.node("score").note) == ("1 seed", "2 seeds")
    assert (first.node("critique").note, second.node("critique").note) == (
        "0 concerns", "1 concern",
    )  # fmt: skip
    assert second.node("lead").note == "nominated P1"
