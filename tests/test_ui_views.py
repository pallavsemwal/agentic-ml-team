"""The debug page's live panel and its explanations: why a change was accepted, what the critic
checked, and each fix to the code. ``test_ui_rounds`` has the timeline and the charts.
"""

from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session
from streamlit.testing.v1 import AppTest

from agentic_ml_team.critic import QUESTIONS
from agentic_ml_team.records import now
from agentic_ml_team.store import (
    Attempt,
    AttemptState,
    Experiment,
    LlmCall,
    LogicalJob,
    Outcome,
    Step,
)
from agentic_ml_team.ui import charts, explain, live, page
from fake_claude import DEFAULT_REPLIES
from test_loop import BETTER, WORSE, Bench, bench, code, other, picks, proposed  # noqa: F401
from test_ui_rounds import (
    CANDIDATE,
    ROUND,
    at,
    entry,
    in_order,
    only_round,
    picked,
    proposal,
    records,
    shape,
    step,
    values,
)

FIXED = (
    "The criteria are fixed: accept_policy statistical, primary_metric log_loss, screen_seeds 1, "
    "family_alpha 0.05, min_gain 0.01, guard_metrics ['accuracy'], guard_t 2.0, "
    "guard_hard_limits {'accuracy': 0.05}, max_proposals 10, no_progress_limit 5, seeds [0, 1]"
)


# Rounds and steps that are recorded, not worked out.


def test_recorded_round_and_step_are_used_as_they_are() -> None:
    steps = [step(name) for name in ("diagnose", "lead", "build", "lead")]
    for one, number in zip(steps, (4, 4, 4, 5), strict=True):
        one.round = number
    assert shape(steps, proposal(1)) == {4: ["diagnose", "lead", "build"], 5: ["lead"]}

    # The call was made in the critic's step, whatever the clock says.
    steps = in_order(*(step(name) for name in ROUND))
    call = LlmCall(id=uuid4(), agent="critic", started_at=at(1), step_id=steps[-1].id)
    found = only_round(records(steps, calls=[call]))
    assert [node.name for node in found.nodes if node.calls] == ["critique"]


# Why a change was accepted or not.


def decided(ruled: str, mean: float, t: float | None, worse: float = 0, guard_t: float = 0) -> Any:
    gains = {
        "log_loss": {"mean": mean, "se": 0.01, "t": t},
        "accuracy": {"mean": -worse, "se": 0.01, "t": guard_t},
    }
    made = entry("decide", decision=ruled, seeds=[0, 1], gains=gains)
    return explain.decision(made.entry, explain.rule([entry("begin", text=FIXED)]), "log_loss")


def test_the_rule_is_read_back_from_the_notebook() -> None:
    rule = explain.rule([entry("propose"), entry("begin", text=FIXED)])
    assert rule is not None
    assert (rule.min_gain, rule.guard_t, rule.max_proposals) == (0.01, 2.0, 10)
    assert [(guard.metric, guard.hard_limit) for guard in rule.guards] == [("accuracy", 0.05)]
    assert rule.accept_t == pytest.approx(2.576, abs=0.001)

    assert explain.rule([]) is None
    assert explain.rule([entry("begin", text="The criteria are fixed: min_gain 0.01")]) is None
    assert explain.rule([entry("begin", text=FIXED.replace("statistical", "judge"))]) is None


def test_accepted_change_passed_every_check() -> None:
    found = decided("accept", 0.07, 5.1)
    assert found.headline.startswith("Accepted: log loss fell by 0.07")
    assert [check.passed for check in found.checks] == [True] * 4
    assert [(check.measured, check.needed) for check in found.checks[:2]] == [
        ("better by 0.07", "at least 0.01 (min_gain)"),
        ("t 5.10", "t above 2.58"),
    ]


@pytest.mark.parametrize(
    ("numbers", "failed"),
    [
        ((0.005, 5.0), ["Gain is big enough"]),
        ((0.02, 1.5), ["Gain is clear of the noise"]),
        ((0.02, None), ["Gain is clear of the noise"]),
        ((0.07, 5.0, 0.01, -2.5), ["Error rate is not clearly worse"]),
        ((0.07, 5.0, 0.06, -1.0), ["Error rate is within its limit"]),
        ((-0.03, -2.0), ["Gain is big enough", "Gain is clear of the noise"]),
    ],
)
def test_rejection_names_what_failed(numbers: tuple[Any, ...], failed: list[str]) -> None:
    found = decided("reject", *numbers)
    assert [check.name for check in found.checks if not check.passed] == failed
    assert found.headline.startswith("Rejected: log loss ")
    assert all(name.lower() in found.headline for name in failed)


def test_dropped_change_was_measured_on_the_first_seeds_only() -> None:
    made = entry("decide", decision="drop", seeds=[0], gains={"log_loss": {"mean": -0.02}})
    found = explain.decision(made.entry, None, "log_loss")
    assert found.headline == (
        "Dropped early: log loss rose by 0.02 on the first seed, so the other seeds were not run."
    )
    assert [check.passed for check in found.checks] == [False]


@pytest.mark.parametrize(
    ("ruled", "flag", "mean", "headline"),
    [
        ("keep", "within", -0.001, "A live try, within the bar of 0.0026: log loss rose by 0.001"),
        ("keep", "above", 0.02, "A live try, above the bar of 0.0026: log loss fell by 0.02"),
        ("drop", "below", -0.02, "Dropped early: log loss rose by 0.02 on the first seed."),
    ],
)
def test_a_try_is_explained_against_its_bar(
    ruled: str, flag: str, mean: float, headline: str
) -> None:
    gains = {"log_loss": {"mean": mean}}
    made = entry("decide", decision=ruled, flag=flag, margin=0.0026, seeds=[0], gains=gains)
    found = explain.decision(made.entry, None, "log_loss")
    assert found.headline.startswith(headline)
    [check] = found.checks
    assert (check.passed, check.needed) == (ruled == "keep", "worse by 0.0026 at most")


def test_ruling_that_cannot_be_explained_says_so() -> None:
    found = explain.decision(entry("decide", decision="accept").entry, None, "log_loss")
    assert "no numbers" in found.headline and not found.checks
    without_rule = entry("decide", decision="reject", gains={"log_loss": {"mean": 0.02}})
    found = explain.decision(without_rule.entry, None, "log_loss")
    assert (found.headline, found.checks) == ("Rejected: log loss fell by 0.02.", [])


# The campaign's chart.


def test_campaign_shows_each_ruling_with_its_outcome_in_words() -> None:
    gain = {"log_loss": {"mean": 0.07, "se": 0.01}}
    steps = in_order(*(step(name) for name in ROUND))
    found = records(steps, entries=[picked("P1"), entry("decide", gains=gain)])
    ruled = explain.campaign([only_round(found)], "log_loss")
    assert ruled == [explain.Ruled("Round 1, P1", Outcome.ACCEPTED, 0.07, 0.01)]
    assert explain.campaign([only_round(found)], "brier") == []

    ruled.append(explain.Ruled("Round 2, P2", Outcome.REJECTED, -0.01, 0.01))
    rows = values(charts.campaign(ruled, 0.01, "log_loss", charts.LIGHT))
    labels = [row["label"] for row in rows if "label" in row]
    assert labels[:2] == ["Round 1, P1: accepted", "Round 2, P2: rejected"]
    assert {"at": 0.01, "name": "min_gain 0.01"} in rows


# The critic.


def test_critic_answers_every_question() -> None:
    found = explain.review(entry("critique", **DEFAULT_REPLIES["critique"]).entry)
    assert found is not None
    rows = explain.answers(found)
    assert [question for _, question, _, _ in rows] == list(QUESTIONS.values())
    assert {answer for _, _, answer, _ in rows} == {"clear"}
    assert explain.review(entry("critique", other="version").entry) is None


# What runs now.


def job(split: str, state: AttemptState = AttemptState.RUNNING, ended: float | None = None) -> Any:
    return live.RunningJob(
        LogicalJob(split=split, fold=1, seed=0),
        Attempt(number=2, state=state, ended_at=None if ended is None else at(ended)),
        Experiment(id=CANDIDATE, number=3),
    )


def test_live_names_the_step_and_what_it_waits_for() -> None:
    steps = in_order(step("lead"), step("build", took=None))
    call = LlmCall(agent="ML engineer", model="m", number=2, started_at=at(11), ended_at=None)

    def found(*calls: LlmCall, jobs: Any = (), latest: int | None = 7) -> live.Live:
        return live.live(steps, calls, jobs, latest_round=latest, now=at(30))

    assert found(call) == live.Live("build", 7, 20, "Waiting for the ML engineer (m), try 2")
    assert found(jobs=[job("build")]).doing == "Running experiment 3, code on a sample, try 2"
    assert found(jobs=[job("cv")]).doing == "Running experiment 3, fold 2, seed 0, try 2"
    killed = LlmCall(agent="lead", model="m", number=1, started_at=at(1), ended_at=None)
    assert found(killed).doing == "Working"  # It belongs to an earlier step.
    steps[-1].round = 2
    assert found().round == 2


def test_nothing_is_running_between_two_steps() -> None:
    for steps in ([], [step("lead")], in_order(step("lead", took=None), step("lead"))):
        assert live.live(steps, [], [], latest_round=1, now=at(99)).step is None


def test_activity_is_the_latest_in_order() -> None:
    steps = in_order(step("lead"), step("build", error="e"), step("score", took=None))
    call = LlmCall(agent="lead", number=1, started_at=at(1), ended_at=at(3), problem="p")
    ended, going = job("cv", AttemptState.FINISHED, 22), job("cv")
    fits = [(one.job, one.attempt, 3) for one in (ended, going)]
    found = [event.text for event in live.activity(steps, [call], fits, limit=100)]
    assert found == [
        "lead: started",
        "lead, try 1: asked",
        "lead, try 1: refused after 2.0 s",
        "lead: finished after 5.0 s",
        "build: started",
        "build: failed after 5.0 s",
        "score: started",
        "experiment 3, fold 2, seed 0, try 2: finished",
    ]
    assert len(live.activity(steps, [call], fits, limit=3)) == 3


# The page, over a campaign that the loop recorded.


def test_page_explains_two_rounds_and_follows_a_third(
    bench: Bench,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLTEAM_MAX_PROPOSALS", "2")
    monkeypatch.setenv("MLTEAM_NO_PROGRESS_LIMIT", "3")
    unsafe = "![x](http://example.com/x.png)"
    bench.claude.script(
        "propose", proposed(other(unsafe), other("b")), proposed(other("c"), other("d"))
    )
    bench.claude.script("lead", picks("P1"), picks("P3"))
    bench.claude.script("engineer", code('raise ValueError("no z")'), BETTER, WORSE)
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["accepted", "rejected"]

    # A third round, as it is while a command runs it.
    running = Step(
        id=uuid4(), run_id=bench.run_id, attempt=1, name="diagnose", round=3, started_at=now()
    )
    with Session(bench.db) as session, session.begin():
        session.add(running)
    with bench.db.connect() as command:
        key = {"id": bench.run_id}
        command.execute(text("SELECT pg_advisory_lock(hashtextextended(:id, 0))"), key)
        test = AppTest.from_file(str(Path(page.__file__)), default_timeout=90)
        test.query_params["run"] = bench.run_id
        test.run()
        command.execute(text("SELECT pg_advisory_unlock(hashtextextended(:id, 0))"), key)
    assert not test.exception
    assert "Round 3: diagnose" in [found.value for found in test.subheader]
    assert any("critique: finished after" in block.value for block in test.code)

    assert len(test.get("vega_lite_chart")) == 5  # With one for the campaign.
    said = "\n".join(found.value for found in test.text)
    assert "Accepted: log loss fell by" in said and "Dropped early: log loss" in said

    def opened(name: str) -> str:
        test.button(key=f"node-1-{name}").click().run()
        assert not test.exception
        return "\n".join(str(found.value) for kind in (test.text, test.code) for found in kind)

    build = opened("build")
    assert '-    raise ValueError("no z")\n+    return ["x", "z"]' in build  # The fix.
    assert "no z" in build
    opened("decide")
    [checks] = [table.value for table in test.dataframe if "Check" in table.value.columns]
    assert checks["Result"].tolist() == ["✓ passed"] * 4
    critique = opened("critique")
    assert "Target leakage" in critique and "The code shows no sign of it." in critique

    # Text of an agent is never drawn as Markdown.
    assert unsafe in opened("propose")
    markdown = (test.markdown, test.caption, test.subheader, test.title)
    assert not [found for kind in markdown for found in kind if unsafe in str(found.value)]


def test_every_state_has_a_look() -> None:
    states = {str(outcome).replace("_", " ") for outcome in Outcome}
    plain = {"pending", "evaluated", "finished", "stopped", "cancelled"}
    assert states - set(page.LOOKS) <= plain
    assert page.LOOKS["accepted"][1] != page.LOOKS["rejected"][1] != page.LOOKS["failed"][1]
