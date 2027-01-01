"""The views of a campaign on the dashboard: its actions, experiments, logs and notebook."""

from itertools import pairwise
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.store import Champion, Experiment, Outcome, ProposalRecord, Step
from agentic_ml_team.ui import charts, explain, live, reads, rounds, views
from agentic_ml_team.ui.rounds import FoldScore
from agentic_ml_team.ui.sequence import Criteria, Item, criteria, headline, sequence
from test_exploring import GOOD, explorer, says  # noqa: F401
from test_neural_agents import LONGER, MINED, SEEDS, Lab, lab  # noqa: F401
from test_retrieval_cv import FOLDS, data, worker  # noqa: F401
from test_ui_rounds import (
    BASELINE,
    CANDIDATE,
    at,
    champion,
    entry,
    in_order,
    picked,
    proposal,
    records,
    step,
    values,
)
from ui_client import get, tab, texts

METRIC = "ndcg_at_10"
FIXED = Criteria(
    metric=METRIC, seeds=(0, 1), screen_seeds=1, min_gain=0.01, explores=True, bar=0.01
)
FOLD_COUNT = 2


def scored(experiment: int, *seeds: int, folds: int = FOLD_COUNT) -> list[FoldScore]:
    return [FoldScore(experiment, fold, seed, {METRIC: 0.5}) for seed in seeds for fold in range(folds)]  # fmt: skip  # noqa: E501


def ruled(decision: str, number: int = 1, mean: float = 0.02, experiment: Any = CANDIDATE) -> Any:
    gains = {METRIC: {"mean": mean, "se": 0.001}}
    return entry("decide", experiment, round=number, decision=decision, flag="above", gains=gains)


def chosen(action: str, number: int) -> Any:
    found = picked("P1", round=number)
    found.entry.details["lead"]["action"] = action
    return found


def steps(*numbered: tuple[str, int]) -> list[Step]:
    made = in_order(*(step(name) for name, _ in numbered))
    for one, (_, number) in zip(made, numbered, strict=True):
        one.round = number
    return made


def listed(
    entries: list[Any],
    scores: list[FoldScore],
    *,
    last_round: int = 1,
    status: Outcome = Outcome.EVALUATED,
    champions: list[Champion] | None = None,
    fixed: Criteria = FIXED,
    proposals: list[ProposalRecord] | None = None,
    experiments: dict[Any, Experiment] | None = None,
) -> list[Item]:
    for index, one in enumerate(entries):
        one.entry.id = index  # As the database gives them.
    numbers = range(1, last_round + 1)
    ran = steps(*((name, n) for n in numbers for name in ("lead", "score", "decide")))
    found = records(
        ran,
        status=status,
        entries=entries,
        proposals=proposals,
        champions=champions or [champion(1, BASELINE)],
    )
    found.experiments.update(experiments or {})  # type: ignore[attr-defined]
    return sequence(found, rounds.rounds(found, driven=True, now=at(99)), scores, fixed, FOLD_COUNT)


def test_the_baseline_comes_first_and_a_live_try_after_it() -> None:
    first, tried = listed([chosen("run", 1), ruled("keep")], [*scored(1, 0, 1), *scored(2, 0)])
    assert (first.name, first.state, first.seeds, first.gain) == ("Baseline", "champion", (0, 1), None)  # fmt: skip  # noqa: E501
    assert (tried.round, tried.name, tried.what, tried.state) == (1, "P1", "try", "live")
    assert (tried.seeds, tried.fits, tried.planned, tried.gain) == ((0,), 2, 2, 0.02)
    assert (tried.builds_on, tried.idea) == ("champion", "Idea 1")


def test_a_running_try_says_how_many_of_its_fits_are_done() -> None:
    half = scored(2, 0, folds=1)
    _, tried = listed([chosen("run", 1)], half, status=Outcome.RUNNING)
    assert (tried.state, tried.fits, tried.planned) == ("running", 1, 2)
    assert tried.seeds == ()  # So no score is shown yet.


def test_a_try_and_its_nomination_are_two_rows_with_their_own_fits() -> None:
    both = [chosen("run", 1), ruled("keep"), chosen("nominate", 2), ruled("accept", 2, 0.03)]
    scores = [*scored(1, 0, 1), *scored(2, 0, 2, 3)]
    champions = [champion(1, BASELINE), champion(2, CANDIDATE)]
    first, tried, nominated = listed(
        both, scores, last_round=2, status=Outcome.ACCEPTED, champions=champions
    )
    assert first.state == "earlier champion"
    assert (tried.what, tried.state, tried.seeds) == ("try", "nominated in round 2", (0,))
    assert (nominated.what, nominated.state) == ("nomination", "passed the gate: champion")
    # On the fresh seeds, which come after the campaign's own.
    assert (nominated.seeds, nominated.fits, nominated.planned) == ((2, 3), 4, 4)
    assert (tried.gain, nominated.gain) == (0.02, 0.03)


@pytest.mark.parametrize(
    ("decision", "action", "state"),
    [("drop", "run", "dropped"), ("reject", "nominate", "failed the gate")],
)
def test_what_became_of_it(decision: str, action: str, state: str) -> None:
    entries = [chosen(action, 1), ruled(decision, mean=-0.02)]
    [_, found] = listed(entries, [], status=Outcome.REJECTED)
    assert (found.state, found.gain) == (state, -0.02)


def test_a_live_try_ends_when_another_becomes_champion() -> None:
    champions = [champion(1, BASELINE), champion(2, uuid4())]
    [_, tried] = listed([chosen("run", 1), ruled("keep")], [], champions=champions)
    assert tried.state == "ended: there is a new champion"


def test_a_try_can_build_on_another() -> None:
    other = uuid4()
    first = proposal(1, experiment=CANDIDATE)
    second = proposal(2, round=2, experiment=other, base_id=CANDIDATE)
    second_lead = picked("P2", round=2)
    found = listed(
        [chosen("run", 1), ruled("keep"), second_lead, ruled("keep", 2, experiment=other)],
        [],
        last_round=2,
        proposals=[first, second],
        experiments={other: Experiment(id=other, number=3, status=Outcome.EVALUATED)},
    )
    assert [item.builds_on for item in found] == ["", "champion", "P1"]


def test_without_tries_every_proposal_is_scored_on_all_seeds() -> None:
    plain = Criteria(metric=METRIC, seeds=(0, 1))
    [_, found] = listed([chosen("run", 1), ruled("accept")], scored(2, 0, 1), fixed=plain)
    assert (found.what, found.state, found.planned) == ("proposal", "accepted: earlier champion", 4)


def test_the_criteria_are_those_that_the_campaign_began_with() -> None:
    fixed = {
        "primary_metric": METRIC, "seeds": [0, 1], "screen_seeds": 1, "min_gain": 0.01,
        "explore": True, "explore_margin": 0.02,
    }  # fmt: skip
    begun = entry("begin", BASELINE, criteria=fixed)
    assert criteria([begun]) == Criteria(METRIC, (0, 1), 1, 0.01, True, 0.02)
    without = entry("begin", BASELINE, criteria=fixed | {"explore": False})
    assert criteria([without]).bar is None
    assert criteria([]) == Criteria()


def test_the_headline_says_where_the_campaign_stands() -> None:
    def item(name: str, state: str, number: int | None, what: str = "try") -> Item:
        return Item(number, name, what, state, uuid4(), (), 2, 5)

    base = item("Baseline", "champion", None, "baseline")
    tried = [item("P2", "dropped", 1), item("P1", "live", 2), item("P8", "running", 3)]
    assert headline([base, *tried], 3) == (
        "Round 3. Trying P8: 2 of 5 fits scored. The best model so far is the baseline. "
        "Tries: 1 dropped, 1 still alive."
    )
    won = [
        item("Baseline", "earlier champion", None, "baseline"),
        item("P1", "passed the gate: champion", 2, "nomination"),
        item("P3", "ended: there is a new champion", 1),
    ]
    assert headline(won, 3) == "Round 3. The best model so far is P1."
    again = item("P4", "running", 4, "nomination")
    assert "Testing the nominated P4: 2 of 5 fits scored." in headline([base, again], 4)
    assert headline([], 1) == "Round 1."


# The graph and the chart.


def test_the_graph_has_the_steps_in_order_and_marks_the_running_one() -> None:
    ran = in_order(step("diagnose"), step("propose"), step("lead", took=None))
    idea = proposal(1, experiment=CANDIDATE)
    idea.hypothesis = '"]; evil [label="<b>x'
    found = records(ran, proposals=[idea])
    [one] = rounds.rounds(found, driven=True, now=at(99))
    drawn = charts.flow(one.nodes)
    looks = {node["id"]: node for node in drawn["nodes"]}
    assert list(looks) == list(rounds.NODES)
    ways = [(edge["source"], edge["target"]) for edge in drawn["edges"]]
    assert ways == list(pairwise(rounds.NODES))
    assert (looks["diagnose"]["seconds"], looks["diagnose"]["title"]) == (5, "Find weak spots")
    assert [looks[name]["status"] for name in ("propose", "lead")] == ["done", "running"]
    assert "evil" not in str(drawn)


def test_a_running_step_is_told_apart_and_a_note_stays_as_it_is() -> None:
    nodes = [
        rounds.NodeView("propose", "done", 'say "hi" \\', seconds=5),
        rounds.NodeView("lead", "running"),
        rounds.NodeView("build", "not run"),
    ]
    done, running, waiting = charts.flow(nodes)["nodes"]
    states = [node["status"] for node in (done, running, waiting)]
    assert states == ["done", "running", "not run"]
    # The app gives the three another look, which ``AgentGraph.test.tsx`` checks.
    assert done["note"] == 'say "hi" \\'


def test_the_chart_of_tries_has_both_lines_and_shows_live_tries() -> None:
    made = [
        explain.Ruled("Round 1, P1", Outcome.EVALUATED, 0.005, 0.001),
        explain.Ruled("Round 2, P2", Outcome.REJECTED, -0.02, 0.001),
    ]
    rows = values(charts.tries(made, 0.01, METRIC))
    assert {"at": 0.01, "name": "bar 0.01"} in rows
    assert {"at": -0.01, "name": "dropped below -0.01"} in rows
    assert "Round 1, P1: evaluated" in [row.get("label") for row in rows]
    assert "Gain in nDCG@10 loss" in str(charts.tries(made, 0.01, METRIC))


def test_the_last_ruling_is_not_the_round_that_still_runs() -> None:
    def one(number: int, outcome: Outcome) -> Any:
        return SimpleNamespace(number=number, outcome=outcome, proposal=None)

    view: Any = SimpleNamespace(
        rounds=[one(2, Outcome.RUNNING), one(1, Outcome.REJECTED)],
        loop=SimpleNamespace(champions=[]), current=None, jobs=[], fits=[],
        row=SimpleNamespace(score=None),
    )  # fmt: skip
    assert ("Last ruling", "round 1: rejected") in views.facts(view)


def test_scoring_is_said_when_no_job_runs() -> None:
    ran = steps(("score", 1))
    ran[0].ended_at = None
    waiting = live.live(ran, [], [], latest_round=1, scoring="experiment 2, fold 1", now=at(9))
    assert waiting.doing == "Trained, now scoring: experiment 2, fold 1"
    ran[0].name = "build"
    other = live.live(ran, [], [], latest_round=1, scoring="experiment 2, fold 1", now=at(9))
    assert other.doing == "Working"


# On the page, over a campaign that the loop itself recorded.


@pytest.mark.slow
def test_the_views_of_a_campaign(explorer: Lab) -> None:  # noqa: F811
    explorer.claude.script("lead", says("run", "P1"), says("nominate", "P1"))
    assert explorer.improve(MINED, LONGER, code=(GOOD,)).exit_code == 0
    run_id = get("/home")["latest"]["id"]

    page = get(f"/runs/{run_id}")
    assert not page["waiting"]  # Only the approvals have buttons of their own.
    assert "The best model so far is P1." in page["headline"]
    newest = page["rounds"][0]
    assert "Review the work" in [node["title"] for node in newest["graph"]["nodes"]]
    assert (newest["proposal"], newest["nomination"]) == ("P1", True) and newest["hypothesis"]
    table = page["experiments"]
    assert [row["what"] for row in table] == ["baseline", "try", "nomination"]
    assert [row["state"] for row in table] == [
        "earlier champion", "nominated in round 2", "passed the gate: champion",
    ]  # fmt: skip
    every = FOLDS * SEEDS
    assert [(row["fits"], row["planned"]) for row in table[1:]] == [(FOLDS, FOLDS), (every, every)]
    assert all(0 < row["score"] <= 1 for row in table) and page["metric"]["name"] == METRIC
    assert (
        page["bar"] == 0.01
        and {"at": -0.01, "name": "dropped below -0.01"} in (page["chart"]["lines"])
    )
    # What an agent said is not in it: only what a step did has that.
    assert "A reason of the lead" not in texts(page)
    lead = get(f"/runs/{run_id}/rounds/{newest['number']}/nodes/lead")
    assert "A reason of the lead" in texts(lead)

    assert page["activity"]  # Closed at first, with the log: ``Run.test.tsx``.
    log = get(f"/runs/{run_id}/log")
    assert log["job"] is None and "No job of the run has a log now." in log["text"]
    assert all(entry["summary"] for entry in tab(run_id, "notebook")["entries"])


def test_a_log_that_cannot_be_read_is_said_in_its_place(monkeypatch: pytest.MonkeyPatch) -> None:
    def unreadable(*_: Any) -> str:
        raise MlteamError("Docker is off")

    monkeypatch.setattr(reads, "live_text", unreadable)
    settings: Any = SimpleNamespace(ui_live_log_chars=100)
    view: Any = SimpleNamespace(
        activity=[], jobs=[SimpleNamespace(label="experiment 2, fold 1")], current=None
    )
    assert reads.job_log(settings, view) == {
        "job": "experiment 2, fold 1",
        "text": "The log cannot be read: Docker is off",
        "cut": False,
    }
