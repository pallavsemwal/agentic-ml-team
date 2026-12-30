"""The proposer: what it may hand back, what it sees, and what is recorded."""

import json
from collections.abc import Callable
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import anthropic
import openai
import pytest
from pydantic import ValidationError
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session

from agentic_ml_team import notebook, proposals, proposer
from agentic_ml_team.baseline import Options
from agentic_ml_team.config import ConfigError, load_settings
from agentic_ml_team.diagnostician import Diagnosis, NamedFailure
from agentic_ml_team.diagnostics import Report, SliceFinding
from agentic_ml_team.llm import InvalidOutput, Llm, LlmAccess
from agentic_ml_team.proposals import LONGEST_REASON, Config, Parent, Proposal, Rules
from agentic_ml_team.proposer import ProposerReply, Size
from agentic_ml_team.spec import Column
from agentic_ml_team.store import (
    Attempt,
    AttemptState,
    Champion,
    EvaluationRules,
    Experiment,
    JobSplit,
    LogicalJob,
    NotebookEntry,
    Opening,
    Outcome,
    ProposalRecord,
    Run,
    Score,
    Training,
)
from fake_claude import FakeClaude, Reply

MODEL = "claude-sonnet-5-5"
SIZE = Size(2, 4)
OPTIONS = Options(("medium_quality", "good_quality"), 120)
RULES = Rules(
    columns=frozenset({"age", "title", "sibsp", "parch", "id"}),
    target="survived",
    options=OPTIONS,
    findings=frozenset({"F1", "F2"}),
)
PARENT = Parent(
    UUID(int=1), "c", Config(preset="medium_quality", time_limit_s=60, drop_columns=["id"])
)


def item(change: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {
        "hypothesis": "Age by title fixes missing ages",
        "change": change,
        "competing_explanation": "It may be luck",
        "explanation_kind": "luck",
        "disproof": "No gain where age is missing",
        "finding_ids": ["F1"],
        "reason": "Age is the strongest feature",
    } | more


def fill(*group_by: str) -> dict[str, Any]:
    step = {
        "kind": "fill_missing", "column": "age", "method": "median", "group_by": list(group_by),
    }  # fmt: skip
    return {"type": "features", "steps": [step]}


def drop(*columns: str) -> dict[str, Any]:
    return {"type": "drop_columns", "columns": list(columns)}


def other(description: str) -> dict[str, Any]:
    return {"type": "other", "columns": [], "description": description}


AGE = item(fill("title"))
STACK = item(
    other("Stack a linear model"),
    hypothesis="Stacking helps",
    finding_ids=["F2"],
    reason="It is cheap",
)
SETTINGS = item({"type": "training_settings", "preset": "good_quality", "time_limit_s": None})


def reply(*items: dict[str, Any]) -> dict[str, Any]:
    return {"proposals": list(items)}


# What it may hand back.


def test_both_providers_accept_the_schema() -> None:
    for schema in (
        anthropic.transform_schema(ProposerReply),
        openai.pydantic_function_tool(ProposerReply)["function"]["parameters"],
    ):
        assert "oneOf" not in json.dumps(schema)
        assert "discriminator" not in json.dumps(schema)


def check(*items: dict[str, Any], size: Size = SIZE) -> None:
    content = ProposerReply.model_validate_json(json.dumps(reply(*items)))
    proposer.check_reply(PARENT, RULES, size)(content)


def test_two_to_four_proposals() -> None:
    for count in (2, 3, 4):
        check(*[AGE] * count)  # Repeats are for the fingerprint check to refuse and count.
    for count in (0, 1, 5):
        with pytest.raises(ValueError, match=f"from 2 to 4 proposals, not {count}"):
            check(*[AGE] * count)
    check(AGE, size=Size(1, 1))


@pytest.mark.parametrize("bounds", [(0, 4), (3, 2)])
def test_size_must_make_sense(bounds: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="at least"):
        Size(*bounds)


def test_every_problem_is_named_with_its_proposal() -> None:
    with pytest.raises(ValueError) as error:
        check(
            item(drop("cabin")),
            AGE,
            item(fill("survived")),
            item(fill(), finding_ids=[]),
        )
    problem = str(error.value)
    assert "proposal 1: there is no column cabin" in problem
    assert "proposal 2" not in problem
    assert "proposal 3: survived is the target" in problem
    assert "proposal 4: finding_ids must name at least one of: F1, F2" in problem


def test_a_finding_must_exist() -> None:
    with pytest.raises(ValueError, match="F9"):
        check(AGE, item(fill(), finding_ids=["F9"]))


def test_a_change_that_cannot_be_built_is_refused() -> None:
    # The ML engineer refuses it: the split is part of the evaluation.
    split = {"type": "change_split", "group_column": "title"}
    with pytest.raises(ValueError, match=r"proposal 2: .*change_split"):
        check(AGE, item(split))


def test_every_proposal_needs_a_short_reason() -> None:
    without = {name: value for name, value in AGE.items() if name != "reason"}
    for bad in (without, AGE | {"reason": " "}, AGE | {"reason": "x" * (LONGEST_REASON + 1)}):
        with pytest.raises(ValidationError, match=r"proposals\.1\.reason"):
            check(AGE, bad)
    check(AGE, AGE | {"reason": "x" * LONGEST_REASON})


def test_a_reply_has_nothing_that_code_works_out() -> None:
    for claim in ("cost_usd", "id", "fingerprint"):
        with pytest.raises(ValidationError, match=claim):
            check(AGE, AGE | {claim: "1"})


def cut(*items: dict[str, Any], more: str = "") -> str:
    """The text of a reply that ends after these proposals, or in the middle of ``more``."""
    return json.dumps(reply(*items)).removesuffix("]}") + more


# How the replies of #119 ended: in an unfinished step, and then only whitespace.
RUNAWAY = (
    ', {"hypothesis": "h", "change": {"type": "features", "steps": [{"bins": null' + " \t\n" * 99
)


def kept(text: str, size: Size = SIZE) -> list[str] | None:
    found = proposer.complete_part(PARENT, RULES, size)(text)
    return None if found is None else [draft.hypothesis for draft in found.proposals]


def test_the_complete_proposals_of_a_cut_off_reply_are_kept() -> None:
    age, stack = AGE["hypothesis"], STACK["hypothesis"]
    assert kept(cut(AGE, STACK, more=RUNAWAY)) == [age, stack]
    assert kept(cut(AGE, more=RUNAWAY)) == [age]  # Fewer than the least.
    assert kept(json.dumps(reply(AGE, STACK), indent=2)[:-20]) == [age]
    assert kept(cut(AGE, STACK, AGE, more=RUNAWAY), Size(1, 2)) == [age, stack]
    tricky = AGE | {"hypothesis": 'Ages in "{[" and }, too'}
    assert kept(cut(tricky, more=RUNAWAY)) == [tricky["hypothesis"]]


def test_what_is_kept_of_a_cut_off_reply_is_checked() -> None:
    impossible = item(drop("cabin"))
    malformed = AGE | {"reason": " "}
    assert kept(cut(impossible, malformed, STACK, more=RUNAWAY)) == [STACK["hypothesis"]]
    assert kept(cut(impossible, more=RUNAWAY)) is None


@pytest.mark.parametrize("text", ["", '{"prop', '{"proposals": [', cut(more=RUNAWAY[2:]), "no"])
def test_a_cut_off_reply_without_a_complete_proposal_has_nothing_to_keep(text: str) -> None:
    assert kept(text) is None


# Settings.


@pytest.fixture
def no_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql://unused")
    for name in ("MODEL", "MIN", "MAX"):
        monkeypatch.setenv(f"MLTEAM_PROPOSE_{name}", "")
    return monkeypatch


def test_model_and_size_are_settings(no_env: pytest.MonkeyPatch) -> None:
    settings = load_settings()
    assert settings.propose_model == MODEL
    assert Size.from_settings(settings) == Size(2, 3)
    no_env.setenv("MLTEAM_PROPOSE_MODEL", "openai:some-model")
    no_env.setenv("MLTEAM_PROPOSE_MIN", "1")
    no_env.setenv("MLTEAM_PROPOSE_MAX", "3")
    settings = load_settings()
    assert settings.propose_model == "openai:some-model"
    assert Size.from_settings(settings) == Size(1, 3)


def test_the_most_cannot_be_below_the_least(no_env: pytest.MonkeyPatch) -> None:
    no_env.setenv("MLTEAM_PROPOSE_MIN", "5")
    with pytest.raises(ConfigError, match="MLTEAM_PROPOSE_MAX"):
        load_settings()


# The node, on Postgres.


def finding(name: str, where: str) -> SliceFinding:
    return SliceFinding(
        id=name, kind="weak_slice", where=where, columns=["age"], rows=100, share_of_rows=0.2,
        share_of_loss=0.4, loss=0.8, loss_elsewhere=0.4, error_rate=0.35,
        error_rate_elsewhere=0.15, expected_error_rate=0.2, calibration_gap=0.1, z=4.5,
    )  # fmt: skip


def diagnosis(*findings: SliceFinding) -> Diagnosis:
    return Diagnosis(
        summary="Missing ages are weak.",
        failures=[NamedFailure(likely_cause="Imputed badly", evidence=f) for f in findings[:1]],
        report=Report(
            metric="log_loss", rows=500, seeds=2, loss=0.5, error_rate=0.2,
            expected_error_rate=0.2, gap_of="the probability of 1", tests=10, z_needed=3,
            min_rows=30, findings=list(findings), not_covered=["title"], notes=[],
        ),
    )  # fmt: skip


DIAGNOSIS = diagnosis(finding("F1", "age is missing"), finding("F2", "age > 60"))
# 7 missing titles are fewer rows than the diagnosis may describe.
COLUMNS = [
    Column(name="age", type="double", missing=177),
    Column(name="title", type="string", missing=7),
    Column(name="sibsp", type="int64", missing=0),
    Column(name="parch", type="int64", missing=0),
    Column(name="id", type="int64", missing=0),
    Column(name="survived", type="int64", missing=0),
]


@pytest.fixture
def run_id(db: Engine) -> UUID:
    """A run whose baseline is its champion."""
    run = Run(
        id=uuid4(), run_key="titanic/made-up", data_hash="d", brief="Who survived?",
        budget_usd=Decimal(5), status="succeeded",
    )  # fmt: skip
    experiment = Experiment(
        id=uuid4(), run_id=run.id, number=1, hypothesis="A simple baseline", config_hash="c",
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
        notebook.record(
            session, experiment.id, notebook.EntryKind.RESULT, "cross_validate",
            "Log loss 0.512 over every fold", status=Outcome.EVALUATED,
            private_note="PRIVATE row 17 was wrong",
        )  # fmt: skip
    return run.id


Ask = Callable[..., list[Proposal]]


@pytest.fixture
def ask(db: Engine, run_id: UUID) -> Ask:
    def ask(**changes: Any) -> list[Proposal]:
        given: dict[str, Any] = {
            "run_id": run_id,
            "round": 1,
            "turn": 1,
            "diagnosis": DIAGNOSIS,
            "columns": COLUMNS,
            "options": OPTIONS,
            "size": SIZE,
            "price": lambda config: Decimal(config.time_limit_s) / 60,
        }
        llm = Llm(db, LlmAccess(), lambda: None)
        return proposer.run_node(db, llm, MODEL, **(given | changes))

    return ask


def count(db: Engine) -> int:
    with db.connect() as connection:
        return int(connection.execute(text("SELECT count(*) FROM proposals")).scalar_one())


def sent(claude: FakeClaude, index: int = -1) -> str:
    [message] = claude.requests[index][1]["messages"]
    body = message["content"]
    return body if isinstance(body, str) else "".join(part["text"] for part in body)


def notes(db: Engine, step: str) -> list[NotebookEntry]:
    with Session(db) as session:
        return list(session.scalars(select(NotebookEntry).where(NotebookEntry.step == step)))


def finish(db: Engine, run_id: UUID, name: str, status: Outcome) -> None:
    """Give a proposal an experiment that ended."""
    with Session(db) as session, session.begin():
        row = proposals.find(session, run_id, name)
        experiment = Experiment(
            id=uuid4(), run_id=run_id, number=row.number + 1, hypothesis=row.hypothesis,
            parent_id=row.parent_id, status=status,
        )  # fmt: skip
        session.add(experiment)
        session.flush()
        row.experiment_id = experiment.id


@pytest.mark.slow
def test_findings_become_recorded_proposals(
    db: Engine, run_id: UUID, ask: Ask, claude: FakeClaude
) -> None:
    claude.script("propose", Reply(reply(AGE, STACK)))
    made = ask()
    assert claude.nodes() == ["propose"]
    assert [(p.id, p.cost_usd, p.repeats) for p in made] == [
        ("P1", Decimal(1), None),
        ("P2", Decimal(1), None),
    ]
    with Session(db) as session:
        row = proposals.find(session, run_id, "P1")
        assert (row.round, row.turn, row.type) == (1, 1, "features")
        # The reason is no part of the proposal, which other agents read, but it is kept.
        assert row.draft == {name: value for name, value in AGE.items() if name != "reason"}
    [entry] = notes(db, "propose")
    assert entry.details["reasons"] == {"P1": AGE["reason"], "P2": "It is cheap"}
    assert (entry.details["round"], entry.details["turn"]) == (1, 1)
    assert "P2: It is cheap" in entry.summary
    ask()  # Resumed: nothing is recorded twice.
    assert len(notes(db, "propose")) == 1


@pytest.mark.slow
def test_unusable_reply_is_asked_for_twice_more_and_then_fails(
    db: Engine, ask: Ask, claude: FakeClaude
) -> None:
    bad = Reply(reply(AGE, item(drop("cabin"))))
    claude.script("propose", bad, Reply("not JSON"), Reply(reply(AGE, STACK)))
    assert len(ask()) == 2
    assert len(claude.requests) == 3
    assert "proposal 2: there is no column cabin" in sent(claude, 1)

    claude.script("propose", bad, bad, bad)
    with pytest.raises(InvalidOutput, match="proposer"):
        ask(round=2)
    assert len(claude.requests) == 6
    assert count(db) == 2


@pytest.mark.slow
def test_a_cut_off_reply_costs_no_second_call_if_it_has_a_proposal(
    db: Engine, ask: Ask, claude: FakeClaude
) -> None:
    empty = Reply(cut(more=RUNAWAY[2:]), stop_reason="max_tokens")
    claude.script("propose", empty, Reply(cut(AGE, more=RUNAWAY), stop_reason="max_tokens"))
    [made] = ask()
    assert (made.id, made.repeats) == ("P1", None)
    assert count(db) == 1
    assert [body["max_tokens"] for _, body in claude.requests] == [16_000] * 2
    assert "cut off at 16000 tokens" in sent(claude)


@pytest.mark.slow
def test_exact_repeats_are_refused_by_their_fingerprint(
    db: Engine, run_id: UUID, ask: Ask, claude: FakeClaude
) -> None:
    claude.script("propose", Reply(reply(AGE, STACK)), Reply(reply(AGE, SETTINGS)))
    ask()
    again, new = ask(turn=2)
    assert (again.repeats, new.repeats) == ("P1", None)
    with Session(db) as session:
        assert proposals.refusals(session, run_id, 1).total == 1


@pytest.mark.slow
def test_it_sees_what_came_of_every_earlier_proposal(
    db: Engine, run_id: UUID, ask: Ask, claude: FakeClaude
) -> None:
    broken = item(fill("sibsp"), hypothesis="Ages differ by siblings")
    claude.script("propose", Reply(reply(AGE, STACK, broken)), Reply(reply(AGE, SETTINGS)))
    ask()
    finish(db, run_id, "P1", Outcome.REJECTED)
    finish(db, run_id, "P3", Outcome.IMPLEMENTATION_FAILED)
    ask(round=2)
    ask(round=3)

    facts, _ = json.JSONDecoder().raw_decode(sent(claude)[sent(claude).index("{\n") :])
    earlier = {one["id"]: one for one in facts["earlier_proposals"]}
    assert {name: one["outcome"] for name, one in earlier.items()} == {
        "P1": "tested: it did not beat the champion",
        "P2": "not run yet",
        "P3": "untested: its code did not work",
        "P4": "refused: it repeats P1",
        "P5": "not run yet",
    }
    assert earlier["P1"]["change"] == AGE["change"]
    assert earlier["P1"]["hypothesis"] == AGE["hypothesis"]
    assert {one["changed_experiment"] for one in earlier.values()} == {1}
    # F1 of an earlier diagnosis is not F1 of this one.
    assert all("finding_ids" not in one for one in earlier.values())


@pytest.mark.slow
def test_it_is_told_what_was_tried_and_what_is_queued(
    db: Engine, run_id: UUID, ask: Ask, claude: FakeClaude
) -> None:
    def told() -> str:
        return sent(claude).split("The ideas that were tried or are queued:\n")[1]

    broken = item(fill("sibsp"), hypothesis="Ages differ by siblings")
    again = item(other("Stack a linear model."))
    claude.script(
        "propose", Reply(reply(AGE, STACK, broken)), Reply(reply(again, SETTINGS)),
        Reply(reply(AGE, AGE)),
    )  # fmt: skip
    ask()
    assert told() == "Already tried:\n- none\nAlready queued:\n- none"
    finish(db, run_id, "P1", Outcome.REJECTED)
    finish(db, run_id, "P3", Outcome.IMPLEMENTATION_FAILED)
    near, _ = ask(round=2)
    assert near.repeats == "P2"
    ask(round=3)
    # Neither the refused P4 nor the untested P3 is an idea of its own to stay away from.
    assert told() == (
        "Already tried:\n"
        f"- P1: {json.dumps(AGE['change'])} (tested: it did not beat the champion)\n"
        "Already queued:\n"
        f"- P2: {json.dumps(STACK['change'])} (not run yet)\n"
        f"- P5: {json.dumps(SETTINGS['change'])} (not run yet)"
    )


@pytest.mark.slow
def test_what_it_sees_is_aggregates_only(
    db: Engine, run_id: UUID, ask: Ask, claude: FakeClaude
) -> None:
    with Session(db) as session, session.begin():
        session.add(Opening(data_hash="d"))
        session.flush()
        session.add(
            Score(
                run_id=run_id, split="test", data_hash="d", metric="accuracy", value=0.98765,
                package="p", row_losses=[0.43219],
            )
        )  # fmt: skip
    ask()
    prompt = sent(claude)
    for part in (
        "Who survived?",
        "Log loss 0.512 over every fold",  # The compact notebook.
        "age is missing",
        "age > 60",  # Found by the scripts, though the diagnostician did not name it.
        "Imputed badly",
        '"time_limit_s": 60',  # The champion's configuration.
        '"good_quality"',
        '"name": "title"',
    ):
        assert part in prompt, part
    # Private notes, the test score and its rows, and counts that no size floor was applied to.
    for part in ("PRIVATE", "0.98765", "0.43219", '"missing"', "177"):
        assert part not in prompt, part


@pytest.mark.slow
def test_no_model_is_asked_without_findings(db: Engine, ask: Ask, claude: FakeClaude) -> None:
    assert ask(diagnosis=diagnosis()) == []
    assert claude.requests == []
    assert count(db) == 0


@pytest.mark.slow
def test_a_resumed_step_gets_what_it_recorded(db: Engine, ask: Ask, claude: FakeClaude) -> None:
    first = ask()
    assert ask() == first
    assert len(claude.requests) == 1
    assert len(ask(turn=2)) == 2
    assert len(claude.requests) == 2


@pytest.mark.slow
def test_a_run_without_a_champion_is_refused_before_a_model_is_asked(
    db: Engine, ask: Ask, claude: FakeClaude
) -> None:
    with db.begin() as connection:
        connection.execute(text("DELETE FROM champions"))
    with pytest.raises(proposals.NoChampion):
        ask()
    assert claude.requests == []


@pytest.mark.slow
def test_recorded_drafts_say_whether_their_explanation_is_open(
    db: Engine, run_id: UUID, ask: Ask, claude: FakeClaude
) -> None:
    claude.script("propose", Reply(reply(AGE | {"explanation_kind": "leak"}, STACK)))
    ask()
    with Session(db) as session:
        rows = session.query(ProposalRecord).order_by(ProposalRecord.number)
        drafts = [proposals.ProposalDraft.model_validate(row.draft) for row in rows]
    assert [draft.explanation_open for draft in drafts] == [True, False]
