"""Proposals: what an agent may propose, when two are the same, and how refusals are counted."""

import json
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import anthropic
import openai
import pytest
from pydantic import ValidationError
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from agentic_ml_team import notebook, proposals
from agentic_ml_team.baseline import Options
from agentic_ml_team.cli import app
from agentic_ml_team.policy import Action, Campaign, Limits, after_review, before_round, review
from agentic_ml_team.proposals import (
    OPERATIONS,
    Config,
    GatedAction,
    Parent,
    ProposalDraft,
    Rules,
    fingerprint,
    gated_actions,
)
from agentic_ml_team.store import (
    Attempt,
    AttemptState,
    Champion,
    EvaluationRules,
    Experiment,
    JobSplit,
    LogicalJob,
    Outcome,
    ProposalRecord,
    Run,
    Training,
)

RULES = Rules(
    columns=frozenset({"age", "fare", "name", "sibsp", "parch", "ticket", "id"}),
    target="survived",
    options=Options(("medium_quality", "good_quality"), 120),
    findings=frozenset({"F1"}),
)
PARENT = Parent(
    UUID(int=1),
    "code-and-settings",
    Config(preset="medium_quality", time_limit_s=60, drop_columns=["id"]),
)
LIMITS = Limits(max_proposals=10, no_progress_limit=5, max_refusals_in_a_row=3, max_refusals=10)


def add(name: str, operation: str, *columns: str, **more: Any) -> dict[str, Any]:
    empty: dict[str, Any] = {"group_by": [], "bins": None, "pattern": None}
    step = {"kind": "add_feature", "name": name, "operation": operation, "columns": list(columns)}
    return step | empty | more


def fill(column: str, method: str, *group_by: str) -> dict[str, Any]:
    return {
        "kind": "fill_missing", "column": column, "method": method, "group_by": list(group_by),
    }  # fmt: skip


def features(*steps: dict[str, Any]) -> dict[str, Any]:
    return {"type": "features", "steps": list(steps)}


def settings(preset: str | None = None, time_limit_s: int | None = None) -> dict[str, Any]:
    return {"type": "training_settings", "preset": preset, "time_limit_s": time_limit_s}


def drop(*columns: str) -> dict[str, Any]:
    return {"type": "drop_columns", "columns": list(columns)}


def other(description: str, *columns: str) -> dict[str, Any]:
    return {"type": "other", "description": description, "columns": list(columns)}


FAMILY = features(add("family", "sum", "sibsp", "parch"))
OTHER = other("Stack a linear model on top")
SIGMOID = other("Fit a sigmoid calibrator on out-of-fold predictions")
ISOTONIC = other("Correct the probabilities by isotonic regression")


def content(change: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {
        "hypothesis": "Families travel and survive together",
        "change": change,
        "competing_explanation": "It is only a proxy for fare",
        "explanation_kind": "other",
        "disproof": "No gain for passengers with relatives",
        "finding_ids": [],
    } | more


def draft(change: dict[str, Any], **more: Any) -> ProposalDraft:
    # As a reply arrives: as JSON.
    return ProposalDraft.model_validate_json(json.dumps(content(change, **more)))


def key(change: dict[str, Any], parent: Parent = PARENT, **more: Any) -> str | None:
    return fingerprint(draft(change, **more), parent, RULES)


# The schema.


def test_both_providers_accept_the_schema() -> None:
    for schema in (
        anthropic.transform_schema(ProposalDraft),
        openai.pydantic_function_tool(ProposalDraft)["function"]["parameters"],
    ):
        assert "oneOf" not in json.dumps(schema)
        assert "discriminator" not in json.dumps(schema)


def test_models_must_give_the_columns_of_a_change_in_words() -> None:
    """They are optional only for old records."""
    schema: Any
    for schema in (
        anthropic.transform_schema(ProposalDraft),
        openai.pydantic_function_tool(ProposalDraft)["function"]["parameters"],
    ):
        form = schema["$defs"]["OtherChange"]
        assert form["required"] == ["type", "description", "columns"]
        assert form["properties"]["columns"]["type"] == "array"
        assert form["properties"]["columns"]["items"] == {"type": "string"}
        assert "null" not in json.dumps(form)


def test_models_are_asked_only_for_what_an_operation_takes() -> None:
    """Having to write out unused fields made models run on until they were cut off (#119)."""
    schema: Any
    for schema in (
        anthropic.transform_schema(ProposalDraft),
        openai.pydantic_function_tool(ProposalDraft)["function"]["parameters"],
    ):
        asked = {}
        for form in schema["$defs"]["AddFeature"]["anyOf"]:
            assert form["additionalProperties"] is False
            assert form["required"] == list(form["properties"])
            assert "null" not in json.dumps(form)
            for operation in form["properties"]["operation"]["enum"]:
                assert operation not in asked
                asked[operation] = set(form["required"]) - {"kind", "name", "operation", "columns"}
        assert asked == {name: set(takes.options) for name, takes in OPERATIONS.items()}
        assert asked["sum"] == set() and asked["bin"] == {"bins"}


def test_the_short_form_of_a_feature_is_the_same_as_the_recorded_one() -> None:
    recorded = add("both", "sum", "sibsp", "parch")
    short = {name: value for name, value in recorded.items() if value not in ([], None)}
    assert "bins" not in short
    assert draft(features(short)).model_dump() == draft(features(recorded)).model_dump()
    assert key(features(short)) == key(features(recorded))


@pytest.mark.parametrize("name", ["hypothesis", "competing_explanation", "disproof"])
def test_a_proposal_says_why_and_how_it_could_be_wrong(name: str) -> None:
    for bad in (" ", "a\0b", None):
        with pytest.raises(ValidationError, match=name):
            draft(FAMILY, **{name: bad})


def test_only_a_possible_leak_is_still_open() -> None:
    kinds = ("leak", "luck", "other")
    assert [draft(FAMILY, explanation_kind=kind).explanation_open for kind in kinds] == [
        True, False, False,
    ]  # fmt: skip
    for bad in ("none", None):
        with pytest.raises(ValidationError, match="explanation_kind"):
            draft(FAMILY, explanation_kind=bad)
    with pytest.raises(ValidationError, match="explanation_open"):
        draft(FAMILY, explanation_open=False)
    # It is wording, not part of the change.
    assert key(FAMILY, explanation_kind="leak") == key(FAMILY, explanation_kind="luck")


def test_an_agent_cannot_claim_what_code_works_out() -> None:
    for claim in ("cost_usd", "gated_actions", "fingerprint", "id"):
        with pytest.raises(ValidationError, match=claim):
            draft(FAMILY, **{claim: "0"})


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (features(), "at least one step"),
        (features(add("x", "sum", "sibsp", "cabin")), "no column cabin"),
        (features(add("x", "ratio", "fare", "survived")), "target"),
        (features(add("x", "group_mean", "survived", group_by=["ticket"])), "target"),
        (features(add("x", "log", "id")), "champion drops id"),
        (features(add("age", "log", "fare")), "age is taken"),
        (features(add("survived", "log", "fare")), "survived is taken"),
        (features(add("x", "log", "fare"), add("y", "log", "fare")), "y is the same as x"),
        (features(add("x", "ratio", "fare")), "ratio takes 2 columns"),
        (features(add("x", "sum", "fare")), "sum takes at least 2 columns"),
        (features(add("x", "log", "fare", group_by=["ticket"])), "log takes no group_by"),
        (features(add("x", "group_mean", "fare")), "group_mean needs group_by"),
        (features(add("x", "bin", "fare")), "bin needs bins"),
        (features(add("x", "bin", "fare", bins=1)), "at least 2"),
        (features(add("x", "log", "fare", bins=4)), "log takes no bins"),
        (features(add("x", "extract", "name")), "extract needs pattern"),
        (features(add("x", "extract", "name", pattern="(")), "not a valid regular expression"),
        (features(add("x", "group_count", group_by=["ticket", "ticket"])), "ticket twice"),
        (features(add("x", "sqrt", "fare")), "operation"),
        (features(fill("age", "mean", "age")), "age by itself"),
        (drop(), "at least one column"),
        (drop("fare", "fare"), "fare twice"),
        (drop("id"), "champion drops id"),
        (drop("survived"), "target"),
        (drop("age", "fare", "name", "sibsp", "parch", "ticket"), "no features"),
        (settings(), "changes nothing"),
        (settings("medium_quality", 60), "changes nothing"),
        (settings("best_quality"), "preset must be one of"),
        (settings(time_limit_s=121), "from 1 to 120"),
        ({"type": "change_split", "group_column": "cabin"}, "no column cabin"),
        (other(" "), "description"),
        (other("Calibrate", "cabin"), "no column cabin"),
        (other("Calibrate", "survived"), "target"),
        (other("Calibrate", "id"), "champion drops id"),
        (other("Calibrate", "fare", "fare"), "fare twice"),
        ({"type": "other", "description": "Calibrate"}, "columns is missing"),
        ({"type": "magic"}, "change"),
    ],
)
def test_a_change_must_be_possible_and_change_something(
    change: dict[str, Any], problem: str
) -> None:
    with pytest.raises(ValueError, match=problem):
        proposals.check(PARENT, RULES)(draft(change))


def test_evidence_names_findings_of_the_scripts() -> None:
    check = proposals.check(PARENT, RULES)
    check(draft(FAMILY, finding_ids=["F1"]))
    with pytest.raises(ValueError, match="F9"):
        check(draft(FAMILY, finding_ids=["F9"]))


def test_approvals_follow_from_the_change() -> None:
    assert gated_actions(draft(drop("fare"))) == {GatedAction.DROP_COLUMN}
    split = {"type": "change_split", "group_column": "ticket"}
    assert gated_actions(draft(split)) == {GatedAction.CHANGE_SPLIT}
    for change in (FAMILY, settings("good_quality"), OTHER):
        assert gated_actions(draft(change)) == frozenset()


# The fingerprint.


@pytest.mark.parametrize(
    ("one", "same"),
    [
        (FAMILY, features(add("relatives", "sum", "parch", "sibsp"))),
        (
            features(add("a", "log", "fare"), add("b", "text_length", "name")),
            features(add("x", "text_length", "name"), add("y", "log", "fare")),
        ),
        (
            features(
                add("title", "extract", "name", pattern=r" (\w+)\."), fill("age", "median", "title")
            ),
            features(add("t", "extract", "name", pattern=r" (\w+)\."), fill("age", "median", "t")),
        ),
        (
            features(add("g", "group_mean", "fare", group_by=["ticket", "parch"])),
            features(add("g", "group_mean", "fare", group_by=["parch", "ticket"])),
        ),
        (drop("fare", "age"), drop("age", "fare")),
        # Models write an option that is not used as null or as empty text.
        (features(add("x", "log", "fare")), features(add("x", "log", "fare", pattern=""))),
        # What it leaves as it is does not matter.
        (settings("good_quality"), settings("good_quality", 60)),
    ],
)
def test_the_same_change_in_another_form_is_the_same(
    one: dict[str, Any], same: dict[str, Any]
) -> None:
    assert key(one) is not None
    assert key(one) == key(same, hypothesis="Put another way", finding_ids=["F1"])


@pytest.mark.parametrize(
    ("one", "other"),
    [
        (features(add("x", "ratio", "fare", "age")), features(add("x", "ratio", "age", "fare"))),
        (features(add("x", "sum", "fare", "age")), features(add("x", "product", "fare", "age"))),
        (features(add("x", "bin", "fare", bins=4)), features(add("x", "bin", "fare", bins=5))),
        (features(fill("age", "median")), features(fill("age", "median", "parch"))),
        (FAMILY, features(add("a", "sum", "sibsp", "parch"), add("b", "log", "fare"))),
        # Filling a column before or after it is used is not the same.
        (
            features(fill("age", "mean"), add("x", "is_missing", "age")),
            features(add("x", "is_missing", "age"), fill("age", "mean")),
        ),
        # Nor is a group's mean by one column the mean of that column by the other.
        (
            features(add("x", "group_mean", "fare", group_by=["age"])),
            features(add("x", "group_mean", "age", group_by=["fare"])),
        ),
        (drop("fare"), drop("age")),
        (settings("good_quality"), settings("good_quality", 90)),
    ],
)
def test_any_real_difference_is_another_change(one: dict[str, Any], other: dict[str, Any]) -> None:
    assert None not in (key(one), key(other))
    assert key(one) != key(other)


def test_the_parent_and_its_configuration_are_part_of_the_fingerprint() -> None:
    config = PARENT.config
    others = [
        Parent(UUID(int=2), PARENT.config_hash, config),
        Parent(PARENT.experiment_id, "other-code", config),
        Parent(
            PARENT.experiment_id,
            PARENT.config_hash,
            config.model_copy(update={"time_limit_s": 90}),
        ),
    ]
    assert len({key(FAMILY), *(key(FAMILY, parent) for parent in others)}) == 4


def test_a_change_in_words_only_has_no_fingerprint_for_the_policy_to_compare() -> None:
    assert key(OTHER) is None
    one, two = (proposals.Proposal(name, None, Decimal(1)) for name in ("P1", "P2"))
    campaign = Campaign(remaining_usd=Decimal(5))
    assert review([one, two], campaign, LIMITS).allowed == (one, two)


def test_a_change_builds_on_what_the_champion_already_has() -> None:
    config = proposals.apply(draft(FAMILY), PARENT, RULES)
    assert config.features.keys() == {"family"}
    assert (config.preset, config.drop_columns) == ("medium_quality", ["id"])
    champion = Parent(UUID(int=2), "c", config)
    check = proposals.check(champion, RULES)
    check(draft(features(add("each", "ratio", "fare", "family"))))
    with pytest.raises(ValueError, match="n is the same as family"):
        check(draft(features(add("n", "sum", "parch", "sibsp"))))
    with pytest.raises(ValueError, match="family is taken"):
        check(draft(features(add("family", "log", "fare"))))
    # Its approvals and unclear changes carry over, too.
    later = proposals.apply(draft(OTHER), champion, RULES)
    assert later.features == config.features
    assert later.other == ["Stack a linear model on top"]


# Refusals, kept in Postgres.


@pytest.fixture
def run(db: Engine) -> Run:
    """A run whose baseline is its champion."""
    run = Run(
        id=uuid4(), run_key="titanic/made-up", data_hash="d", brief="b",
        budget_usd=Decimal(1), status="succeeded",
    )  # fmt: skip
    experiment = Experiment(
        id=uuid4(), run_id=run.id, number=1, hypothesis="baseline", config_hash="c",
        status=Outcome.EVALUATED,
    )  # fmt: skip
    job = LogicalJob(
        id=uuid4(), experiment_id=experiment.id, split=JobSplit.HOLDOUT, fold=0, seed=0
    )
    attempt = Attempt(
        id=uuid4(), logical_job_id=job.id, number=1, submission_id="s",
        state=AttemptState.FINISHED,
    )  # fmt: skip
    rules = EvaluationRules(
        data_hash="d", target="survived", metric="accuracy", seed=0, manifest_hash="m",
        training_hash="t",
    )  # fmt: skip
    training = Training(
        attempt_id=attempt.id, preset="medium_quality", time_limit_s=60,
        dropped_columns=[{"name": "id", "reason": "an identifier"}], reason="r",
    )  # fmt: skip
    champion = Champion(run_id=run.id, number=1, experiment_id=experiment.id)
    with Session(db, expire_on_commit=False) as session, session.begin():
        for row in (rules, run, experiment, job, attempt, training, champion):
            session.add(row)
            session.flush()
    return run


def propose(
    db: Engine,
    run: Run,
    *changes: dict[str, Any],
    round: int = 1,
    turn: int = 1,
    new_method: bool = False,
) -> list[proposals.Proposal]:
    with Session(db) as session, session.begin():
        return proposals.record(
            session,
            run.id,
            [draft(change) for change in changes],
            round=round,
            turn=turn,
            rules=RULES,
            price=lambda config: Decimal(config.time_limit_s) / 60,
            new_method=new_method,
        )


def refusals(db: Engine, run: Run, round: int = 1) -> tuple[int, int]:
    with Session(db) as session:
        counted = proposals.refusals(session, run.id, round)
    return counted.in_a_row, counted.total


def test_a_repeat_is_refused_counted_and_in_the_notebook(db: Engine, run: Run) -> None:
    first, longer = propose(db, run, FAMILY, settings(time_limit_s=120))
    assert (first.id, first.repeats, first.cost_usd) == ("P1", None, Decimal(1))
    assert longer.cost_usd == 2
    assert refusals(db, run) == (0, 0)

    [again] = propose(db, run, features(add("relatives", "sum", "parch", "sibsp")), turn=2)
    assert (again.id, again.repeats) == ("P3", "P1")
    assert again.fingerprint == first.fingerprint
    assert refusals(db, run) == (1, 1)

    # The policy blocks it, even without being given the first.
    campaign = Campaign(remaining_usd=Decimal(5), refusals_in_a_row=1, refusals=1)
    reviewed = review([again], campaign, LIMITS)
    [blocked] = reviewed.blocked
    assert [(b.reason, b.detail) for b in blocked.blocks] == [("repeat", "it repeats P1")]
    assert after_review(reviewed, campaign, LIMITS).action == Action.PROPOSE_AGAIN

    with Session(db) as session:
        [entry] = notebook.search_run(session, run.id, words="repeats", limit=9)
        [compact] = notebook.compact_view(session, run.id)
    assert (entry.kind, entry.step, entry.status) == ("decision", "propose", None)
    assert entry.summary == (
        "Refused P3 without evaluating it: it repeats P1 (not run yet). "
        "Its hypothesis: Families travel and survive together"
    )
    assert entry.details["repeats"] == "P1"
    assert entry.details["refusals"] == {"in_a_row": 1, "total": 1}
    assert compact.status == Outcome.EVALUATED and compact.reason is None
    shown = CliRunner().invoke(app, ["notebook", "search", "refused"]).output
    assert "Refused P3 without evaluating it" in shown


def test_two_equal_proposals_in_one_reply_are_a_repeat(db: Engine, run: Run) -> None:
    assert [p.repeats for p in propose(db, run, FAMILY, FAMILY, OTHER, OTHER)] == [
        None, "P1", None, "P3",
    ]  # fmt: skip
    assert refusals(db, run) == (1, 2)  # P3 was let through between the two.


def test_recording_a_reply_again_counts_once(db: Engine, run: Run) -> None:
    propose(db, run, FAMILY)
    first = propose(db, run, FAMILY, turn=2)
    # A step that was killed asks again, and gets another reply: the recorded one stands.
    assert propose(db, run, drop("age"), turn=2) == first
    assert refusals(db, run) == (1, 1)
    with Session(db) as session:
        assert proposals.recorded(session, run.id, round=1, turn=2) == first
        assert proposals.recorded(session, run.id, round=1, turn=3) == []
        assert len(notebook.search_run(session, run.id, limit=9)) == 1


def test_refusals_are_counted_in_a_row_within_a_round_and_in_all(db: Engine, run: Run) -> None:
    propose(db, run, FAMILY)
    for turn in (2, 3, 4):
        propose(db, run, FAMILY, turn=turn)
    assert refusals(db, run) == (3, 3)
    campaign = Campaign(Decimal(5), refusals_in_a_row=3, refusals=3)
    reviewed = review(propose(db, run, FAMILY, turn=4), campaign, LIMITS)
    assert after_review(reviewed, campaign, LIMITS).action == Action.END_ROUND

    # The next round starts its own streak; the total goes on.
    assert refusals(db, run, round=2) == (0, 3)
    propose(db, run, FAMILY, round=2)
    assert refusals(db, run, round=2) == (1, 4)
    propose(db, run, drop("age"), round=2, turn=2)
    assert refusals(db, run, round=2) == (0, 4)
    propose(db, run, *[FAMILY] * 6, round=2, turn=3)
    assert refusals(db, run, round=2) == (6, 10)
    stopped = before_round(Campaign(Decimal(5), refusals=10), LIMITS)
    assert (stopped.action, stopped.reason) == (Action.STOP, "refused 10 repeated proposals")


@pytest.mark.parametrize("outcome", list(Outcome))
@pytest.mark.parametrize("new_method", [False, True])
def test_only_an_idea_that_was_never_tested_may_be_proposed_again(
    db: Engine, run: Run, outcome: Outcome, new_method: bool
) -> None:
    propose(db, run, FAMILY)
    with Session(db) as session, session.begin():
        parent = proposals.load_parent(session, run)
        record = session.query(ProposalRecord).one()
        experiment = Experiment(
            id=uuid4(), run_id=run.id, number=2, hypothesis=record.hypothesis,
            parent_id=parent.experiment_id, status=outcome,
        )  # fmt: skip
        session.add(experiment)
        session.flush()
        record.experiment_id = experiment.id
    [again] = propose(db, run, FAMILY, turn=2, new_method=new_method)
    retryable = notebook.MEANING[outcome].startswith("untested") and not (
        new_method and outcome == Outcome.IMPLEMENTATION_FAILED
    )
    assert again.repeats == (None if retryable else "P1")
    # A third repeats the second, which is still open, whatever came of the first.
    [third] = propose(db, run, FAMILY, turn=3, new_method=new_method)
    assert third.repeats == ("P2" if retryable else "P1")
    with Session(db) as session:
        _, compact = notebook.compact_view(session, run.id)
        entries = notebook.search_run(session, run.id, limit=9)
    assert compact.proposal_type == "features"
    if not retryable:
        assert f"P1 ({notebook.MEANING[outcome]})" in entries[-1].summary


def test_a_near_repeat_is_refused_with_the_earlier_idea_named(db: Engine, run: Run) -> None:
    [first] = propose(db, run, SIGMOID)
    [again] = propose(db, run, ISOTONIC, turn=2)
    assert (again.repeats, again.fingerprint) == ("P1", None)
    assert refusals(db, run) == (1, 1)  # It counts as an exact repeat does.
    campaign = Campaign(remaining_usd=Decimal(5), refusals_in_a_row=1, refusals=1)
    assert review([first, again], campaign, LIMITS).allowed == (first,)
    with Session(db) as session:
        [entry] = notebook.search_run(session, run.id, limit=9)
    assert entry.summary == (
        "Refused P2 without evaluating it: it nearly repeats P1 (not run yet), as both are "
        "probability calibration. The hypothesis of P1: Families travel and survive together. "
        "Its hypothesis: Families travel and survive together"
    )
    assert entry.details["repeats"] == "P1"
    assert entry.details["nearly_because"] == "both are probability calibration"


@pytest.mark.parametrize(
    ("one", "near", "different"),
    [
        (SIGMOID, ISOTONIC, other("Calibrate by ticket", "ticket")),
        (
            features(add("x", "bin", "fare", bins=4)),
            features(add("y", "bin", "fare", bins=5)),
            features(add("y", "bin", "age", bins=4)),
        ),
        (settings(time_limit_s=100), settings(time_limit_s=105), settings(time_limit_s=50)),
        # Every different column counts, so only an exact repeat is one here.
        (drop("fare"), drop("fare"), drop("fare", "age")),
        (
            features(fill("age", "mean")),
            features(fill("age", "mean")),
            features(fill("age", "median")),
        ),
    ],
)  # fmt: skip
def test_near_repeats_of_each_type(
    db: Engine, run: Run, one: dict[str, Any], near: dict[str, Any], different: dict[str, Any]
) -> None:
    # In one reply, too.
    assert [p.repeats for p in propose(db, run, one, near, different)] == [None, "P1", None]


def test_a_column_that_the_champion_drops_does_not_tell_ideas_apart(db: Engine, run: Run) -> None:
    without = other("Calibrate with isotonic regression. Never use id")
    assert [p.repeats for p in propose(db, run, SIGMOID, without)] == [None, "P1"]


def test_a_column_name_used_as_a_word_does_not_tell_ideas_apart(db: Engine, run: Run) -> None:
    """In Bank Marketing, `previous`, `default` and `campaign` are columns (#140)."""
    wordy = ISOTONIC | {"description": f"{ISOTONIC['description']}. Name it as before, at any age"}
    assert [p.repeats for p in propose(db, run, SIGMOID, wordy)] == [None, "P1"]


def test_other_columns_do_not_let_the_same_text_through(db: Engine, run: Run) -> None:
    again = SIGMOID | {"columns": ["age"]}
    assert [p.repeats for p in propose(db, run, SIGMOID, again)] == [None, "P1"]


def test_a_change_recorded_without_its_columns_still_counts(db: Engine, run: Run) -> None:
    propose(db, run, other("Calibrate over 5 folds by ticket", "ticket"))
    with db.begin() as connection:  # As it was recorded before the field existed.
        connection.execute(text("UPDATE proposals SET draft = draft #- '{change,columns}'"))
    with Session(db) as session:
        old = ProposalDraft.model_validate(session.query(ProposalRecord).one().draft)
        [idea] = proposals.ideas(session, run.id)
    assert old.change == proposals.OtherChange(
        type="other", description="Calibrate over 5 folds by ticket"
    )
    assert "columns" not in idea.change
    more_folds = other("Calibrate over 10 folds by ticket", "ticket")
    # The technique alone is not enough: the old one may be for other columns.
    assert [p.repeats for p in propose(db, run, more_folds, ISOTONIC, turn=2)] == ["P1", None]


def finish(db: Engine, run: Run, status: Outcome, *, champion: bool = False) -> None:
    """End the experiment of the run's last proposal, or the champion that another one made."""
    with Session(db) as session, session.begin():
        record = session.query(ProposalRecord).order_by(ProposalRecord.number.desc()).first()
        assert record is not None
        experiment = Experiment(
            id=uuid4(), run_id=run.id, number=record.number + 1, hypothesis="h", config_hash="c2",
            parent_id=record.parent_id, status=status,
        )  # fmt: skip
        session.add(experiment)
        session.flush()
        record.experiment_id = experiment.id
        if champion:
            session.add(Champion(run_id=run.id, number=2, experiment_id=experiment.id))


@pytest.mark.parametrize("outcome", list(Outcome))
@pytest.mark.parametrize("new_method", [False, True])
def test_retry_policy_for_near_repeats(
    db: Engine, run: Run, outcome: Outcome, new_method: bool
) -> None:
    propose(db, run, SIGMOID)
    finish(db, run, outcome)
    retryable = notebook.MEANING[outcome].startswith("untested") and not (
        new_method and outcome == Outcome.IMPLEMENTATION_FAILED
    )
    [again] = propose(db, run, ISOTONIC, turn=2, new_method=new_method)
    assert again.repeats == (None if retryable else "P1")
    with Session(db) as session:
        listed = [idea.id for idea in proposals.ideas(session, run.id)]
    if new_method and outcome == Outcome.IMPLEMENTATION_FAILED:
        assert listed == []  # No scientific finding. Retry guidance is in earlier_proposals.
    else:
        assert listed == (["P2"] if retryable else ["P1"])


def test_ideas_after_a_new_champion(db: Engine, run: Run) -> None:
    bags = other("Bag five models")
    propose(db, run, FAMILY, SIGMOID)
    finish(db, run, Outcome.REJECTED)
    propose(db, run, bags, turn=2)
    finish(db, run, Outcome.ACCEPTED, champion=True)
    with Session(db) as session:
        listed = proposals.ideas(session, run.id)
    # P1 was never picked, and the lead does not get it any more.
    assert [(idea.id, idea.queued, idea.earlier_champion) for idea in listed] == [
        ("P2", False, True),
        ("P3", False, False),
    ]
    # What was rejected may work on this champion. What was accepted is already in it.
    more_bags = other("Use bagging with ten models")
    made = propose(db, run, FAMILY, ISOTONIC, more_bags, round=2)
    assert [p.repeats for p in made] == [None, None, "P3"]
    with Session(db) as session:
        queued = [idea.id for idea in proposals.ideas(session, run.id) if idea.queued]
    assert queued == ["P4", "P5"]


def test_an_accepted_proposal_is_the_next_parent(db: Engine, run: Run) -> None:
    propose(db, run, FAMILY)
    with Session(db) as session, session.begin():
        first = proposals.load_parent(session, run)
        assert first.config == PARENT.config
        record = session.query(ProposalRecord).one()
        experiment = Experiment(
            id=uuid4(), run_id=run.id, number=2, hypothesis="h", config_hash="c2",
            parent_id=first.experiment_id, status=Outcome.ACCEPTED,
        )  # fmt: skip
        session.add(experiment)
        session.flush()
        record.experiment_id = experiment.id
        session.add(Champion(run_id=run.id, number=2, experiment_id=experiment.id))
        session.flush()
        parent = proposals.load_parent(session, run)
        assert parent.experiment_id == experiment.id
    assert parent.config.features.keys() == {"family"}
    # The same change to another champion is another proposal, if it still changes anything.
    longer = settings(time_limit_s=90)
    assert propose(db, run, longer, turn=2)[0].repeats is None
    with pytest.raises(ValueError, match="the same as family"):
        propose(db, run, features(add("n", "sum", "sibsp", "parch")), turn=3)


def test_nothing_is_recorded_if_one_of_a_reply_is_not_valid(db: Engine, run: Run) -> None:
    with pytest.raises(ValueError, match="no column cabin"):
        propose(db, run, FAMILY, drop("cabin"))
    with db.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM proposals")).scalar_one() == 0


def test_a_run_without_a_champion_takes_no_proposals(db: Engine, run: Run) -> None:
    with db.begin() as connection:
        connection.execute(text("DELETE FROM champions"))
    with pytest.raises(proposals.NoChampion, match="no champion"):
        propose(db, run, FAMILY)


def test_legacy_no_change_blocks_near_repeats_only_on_the_same_base(db: Engine, run: Run) -> None:
    propose(db, run, SIGMOID)
    finish(db, run, Outcome.IMPLEMENTATION_FAILED)
    with Session(db) as session, session.begin():
        experiment = session.query(Experiment).filter_by(number=2).one()
        experiment.status_reason = (
            "the ML engineer gave no valid reply in 3 tries: files changes nothing: "
            "the code is the same as before"
        )
        assert notebook.execution(session, experiment) == notebook.Execution.NO_EFFECTIVE_CHANGE
    assert propose(db, run, ISOTONIC, turn=2, new_method=True)[0].repeats == "P1"
    assert refusals(db, run) == (1, 1)
    propose(db, run, FAMILY, turn=3, new_method=True)
    finish(db, run, Outcome.ACCEPTED, champion=True)
    assert propose(db, run, ISOTONIC, round=2, new_method=True)[0].repeats is None
