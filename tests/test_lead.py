"""The lead: what it may pick, what it sees, and the shadow rule beside it (D-001, 5.1b)."""

import json
from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import anthropic
import openai
import pytest
from pydantic import ValidationError
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from agentic_ml_team import lead, notebook, proposals
from agentic_ml_team.baseline import Options
from agentic_ml_team.config import load_settings
from agentic_ml_team.diagnostician import Diagnosis, NamedFailure
from agentic_ml_team.diagnostics import Report, SliceFinding
from agentic_ml_team.lead import Candidate, Choice, LeadReply, shadow_pick
from agentic_ml_team.llm import InvalidOutput, Llm, LlmAccess
from agentic_ml_team.policy import Action, Campaign, Limits, PickRefused
from agentic_ml_team.proposals import LONGEST_REASON, GatedAction, Proposal, ProposalDraft
from agentic_ml_team.store import (
    Attempt,
    AttemptState,
    Champion,
    EvaluationRules,
    Experiment,
    JobSplit,
    LogicalJob,
    Outcome,
    Run,
    Training,
)
from fake_claude import FakeClaude, Reply

MODEL = "claude-sonnet-5-5"
LIMITS = Limits(max_proposals=10, no_progress_limit=5, max_refusals_in_a_row=3, max_refusals=10)
CAMPAIGN = Campaign(remaining_usd=Decimal(5), evaluated=2, rounds_without_progress=1)
FAILURES = frozenset({"F1"})


def draft(hypothesis: str, change: dict[str, Any], *findings: str) -> ProposalDraft:
    content = {
        "hypothesis": hypothesis,
        "change": change,
        "competing_explanation": f"{hypothesis}: or it is luck",
        "explanation_kind": "luck",
        "disproof": "No gain",
        "finding_ids": list(findings),
    }
    return ProposalDraft.model_validate_json(json.dumps(content))


def other(description: str) -> dict[str, Any]:
    return {"type": "other", "columns": [], "description": description}


def candidate(name: str, cost: str, *findings: str, explained: bool = False) -> Candidate:
    return Candidate(
        Proposal(name, None, Decimal(cost)),
        draft(name, other(name), *findings),
        explanation_open=not explained,
    )


def picked(*candidates: Candidate) -> str | None:
    pick = shadow_pick(candidates, FAILURES)
    return None if pick is None else pick.proposal_id


# The shadow rule.


def test_shadow_rule_picks_p1_on_the_planning_docs_example() -> None:
    # 5.1: P1 imputes age by title, aimed at the diagnosed failure. P2 adds family features; it
    # costs more here, and in the last case less. A leak could explain its gain.
    assert picked(candidate("P1", "0.05", "F1"), candidate("P2", "0.08")) == "P1"
    assert picked(candidate("P2", "0.08"), candidate("P1", "0.05", "F1")) == "P1"
    assert picked(candidate("P2", "0.01"), candidate("P1", "0.05", "F1")) == "P1"


def test_shadow_rule_goes_by_evidence_and_then_by_cost() -> None:
    aimed, aimed_dearer = candidate("a", "3", "F1"), candidate("b", "4", "F1", explained=True)
    settled, settled_dearer = (
        candidate("c", "2", explained=True),
        candidate("d", "3", explained=True),
    )
    cheap, dearer = candidate("e", "0"), candidate("f", "1")
    order = [aimed, aimed_dearer, settled, settled_dearer, cheap, dearer]
    # Whatever is left, the first of the order is picked, in any order of listing.
    for start in range(len(order)):
        left = order[start:]
        assert picked(*left) == picked(*reversed(left)) == left[0].proposal.id


def test_shadow_rule_needs_a_failure_the_diagnostician_named() -> None:
    # F2 was found by the scripts, but the diagnostician did not name it.
    assert picked(candidate("a", "2", "F2"), candidate("b", "1")) == "b"
    assert picked(candidate("a", "2", "F2"), candidate("b", "3", "F2", "F1")) == "b"


def test_shadow_rule_takes_the_first_of_equals_and_none_of_none() -> None:
    assert picked(candidate("P2", "1"), candidate("P3", "1.0")) == "P2"
    assert picked() is None


def test_shadow_rule_says_why() -> None:
    reasons = [
        shadow_pick([one], FAILURES)
        for one in (
            candidate("a", "1", "F1"),
            candidate("a", "1", explained=True),
            candidate("a", "1"),
        )
    ]
    assert [reason and reason.reason for reason in reasons] == [
        "it targets F1, which the diagnostician named",
        "no competing explanation is open",
        "it is the cheapest",
    ]


# What the lead may say.


def reply(proposal_id: str | None, action: str = "run", reason: str = "r") -> dict[str, Any]:
    return {"action": action, "proposal_id": proposal_id, "reason": reason}


STOP = reply(None, "stop")


def test_both_providers_accept_the_schema() -> None:
    anthropic.transform_schema(LeadReply)
    openai.pydantic_function_tool(LeadReply)


@pytest.mark.parametrize(
    ("content", "problem"),
    [
        (reply(None), "proposal_id"),
        (reply("P1", "stop"), "proposal_id"),
        (reply("P1", "request_budget"), "action"),
        (reply("P1", reason=" "), "reason"),
        (reply("P1", reason="x" * (LONGEST_REASON + 1)), "reason"),
        (reply("P1") | {"override": True}, "override"),
    ],
)
def test_malformed_reply_is_refused(content: dict[str, Any], problem: str) -> None:
    with pytest.raises(ValidationError, match=problem):
        LeadReply.model_validate(content)


def test_model_is_a_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql://unused")
    monkeypatch.setenv("MLTEAM_LEAD_MODEL", "")
    assert load_settings().lead_model == MODEL
    monkeypatch.setenv("MLTEAM_LEAD_MODEL", "openai:some-model")
    assert load_settings().lead_model == "openai:some-model"


# The node, on Postgres.

RULES = proposals.Rules(
    columns=frozenset({"age", "title", "sibsp", "parch", "id"}),
    target="survived",
    options=Options(("medium_quality",), 120),
    findings=frozenset({"F1", "F2"}),
)
AGE = draft(
    "Age by title fixes missing ages",
    {
        "type": "features",
        "steps": [
            {"kind": "fill_missing", "column": "age", "method": "median", "group_by": ["title"]}
        ],
    },
    "F1",
)
STACK = draft("Stacking helps", other("Stack a linear model"))
DROP = draft("Titles are noise", {"type": "drop_columns", "columns": ["title"]})


def finding(name: str, where: str) -> SliceFinding:
    return SliceFinding(
        id=name, kind="weak_slice", where=where, columns=["age"], rows=100, share_of_rows=0.2,
        share_of_loss=0.4, loss=0.8, loss_elsewhere=0.4, error_rate=0.35,
        error_rate_elsewhere=0.15, expected_error_rate=0.2, calibration_gap=0.1, z=4.5,
    )  # fmt: skip


FOUND = [finding("F1", "age is missing"), finding("F2", "age > 60")]
DIAGNOSIS = Diagnosis(
    summary="Missing ages are weak.",
    failures=[NamedFailure(likely_cause="Imputed badly", evidence=FOUND[0])],
    report=Report(
        metric="log_loss", rows=500, seeds=2, loss=0.5, error_rate=0.2, expected_error_rate=0.2,
        gap_of="the probability of 1", tests=10, z_needed=3, min_rows=30, findings=FOUND,
        not_covered=[], notes=[],
    ),
)  # fmt: skip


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
        )  # fmt: skip
    return run.id


@pytest.fixture
def kinds() -> tuple[str, str, str]:
    """The kind of explanation that competes with each of P1 to P3. A test may give others."""
    return "luck", "luck", "luck"


@pytest.fixture
def proposed(db: Engine, run_id: UUID, kinds: tuple[str, str, str]) -> list[Proposal]:
    """P1 aims at the diagnosed failure, P2 is cheaper, and P3 needs an approval."""
    prices = iter([Decimal("0.5"), Decimal("0.1"), Decimal("0.2")])
    drafts = [
        ProposalDraft.model_validate(one.model_dump() | {"explanation_kind": kind})
        for one, kind in zip((AGE, STACK, DROP), kinds, strict=True)
    ]
    with Session(db) as session, session.begin():
        return proposals.record(
            session, run_id, drafts, round=1, turn=1, rules=RULES,
            price=lambda _: next(prices),
        )  # fmt: skip


Ask = Callable[..., Choice]


@pytest.fixture
def ask(db: Engine, run_id: UUID, proposed: list[Proposal]) -> Ask:
    def ask(*campaigns: Campaign, **changes: Any) -> Choice:
        """``campaigns`` are the counters at each reading; the last one stays."""
        readings = list(campaigns or (CAMPAIGN,))
        given: dict[str, Any] = {
            "run_id": run_id,
            "round": 1,
            "proposed": proposed,
            "diagnosis": DIAGNOSIS,
            "campaign": lambda: readings.pop(0) if len(readings) > 1 else readings[0],
            "limits": LIMITS,
        }
        return lead.run_node(db, Llm(db, LlmAccess(), lambda: None), MODEL, **(given | changes))

    return ask


def entries(db: Engine) -> list[dict[str, Any]]:
    query = "SELECT * FROM notebook_entries WHERE step = 'lead' ORDER BY id"
    with db.connect() as connection:
        return [dict(row) for row in connection.execute(text(query)).mappings()]


def sent(claude: FakeClaude, index: int = 0) -> str:
    [message] = claude.requests[index][1]["messages"]
    body = message["content"]
    return body if isinstance(body, str) else "".join(part["text"] for part in body)


@pytest.mark.slow
def test_agreement_is_logged_with_both_picks(
    db: Engine, run_id: UUID, ask: Ask, claude: FakeClaude
) -> None:
    claude.script("lead", Reply(reply("P1", reason="It tests the diagnosed error")))
    choice = ask()
    assert choice.proposal is not None
    assert (choice.step.action, choice.proposal.id) == (Action.CONTINUE, "P1")
    assert not choice.disagree
    [entry] = entries(db)
    assert (entry["kind"], entry["status"]) == ("decision", None)
    assert entry["summary"] == (
        "Round 1: the lead picked P1: It tests the diagnosed error. The shadow rule agrees."
    )
    assert entry["details"] == {
        "round": 1,
        "allowed": ["P1", "P2"],
        "blocked": {"P3": ["needs_approval"]},
        "lead": {"action": "run", "proposal_id": "P1", "reason": "It tests the diagnosed error"},
        "shadow": {
            "proposal_id": "P1",
            "reason": "it targets F1, which the diagnostician named",
        },
        "disagree": False,
    }
    # It judges no idea, so the champion's line in the compact view stays as it was.
    with Session(db) as session:
        [compact] = notebook.compact_view(session, run_id)
    assert (compact.status, compact.reason) == (Outcome.EVALUATED, None)


@pytest.mark.slow
def test_disagreement_is_logged_and_the_leads_pick_runs(
    db: Engine, ask: Ask, claude: FakeClaude
) -> None:
    claude.script("lead", Reply(reply("P2", reason="Cheap.")))
    choice = ask()
    assert choice.proposal is not None and choice.proposal.id == "P2"
    assert choice.disagree
    [entry] = entries(db)
    assert entry["details"]["disagree"] is True
    assert entry["summary"] == (
        "Round 1: the lead picked P2: Cheap. The shadow rule disagrees: it would run P1, as it "
        "targets F1, which the diagnostician named."
    )


@pytest.mark.slow
def test_the_lead_may_stop_early(db: Engine, ask: Ask, claude: FakeClaude) -> None:
    claude.script("lead", Reply(STOP))
    choice = ask()
    assert (choice.step.action, choice.proposal) == (Action.STOP, None)
    # The rule never stops while something may run, so a stop is a disagreement.
    assert choice.disagree
    [entry] = entries(db)
    assert entry["summary"].startswith("Round 1: the lead chose to stop: r.")
    assert entry["details"]["lead"]["action"] == "stop"


@pytest.mark.slow
@pytest.mark.parametrize(
    ("pick", "problem"),
    [("P3", "drop_column needs the user's approval"), ("P9", "no proposal P9")],
)
def test_only_an_allowed_id_passes(
    db: Engine, ask: Ask, claude: FakeClaude, pick: str, problem: str
) -> None:
    claude.script("lead", Reply(reply(pick)), Reply("not JSON"), Reply(reply("P2")))
    choice = ask()
    assert choice.proposal is not None and choice.proposal.id == "P2"
    assert problem in sent(claude, 1)
    assert "P1, P2" in sent(claude, 1)

    claude.script("lead", *[Reply(reply(pick))] * 3)
    with pytest.raises(InvalidOutput, match="lead"):
        ask(round=2)
    assert len(claude.requests) == 6
    assert len(entries(db)) == 1


@pytest.mark.slow
def test_the_pick_is_checked_again_after_the_reply(
    db: Engine, ask: Ask, claude: FakeClaude
) -> None:
    # The lead's own call can use up what its pick needed.
    claude.script("lead", Reply(reply("P1")))
    with pytest.raises(PickRefused, match="P1 may not run"):
        ask(CAMPAIGN, replace(CAMPAIGN, remaining_usd=Decimal("0.3")))
    assert entries(db) == []


@pytest.mark.slow
@pytest.mark.parametrize(
    ("campaign", "action"),
    [
        (replace(CAMPAIGN, evaluated=10), Action.STOP),
        (replace(CAMPAIGN, remaining_usd=Decimal(0)), Action.STOP),
        (replace(CAMPAIGN, remaining_usd=Decimal(0), request_waiting=True), Action.PAUSE),
    ],
    ids=["proposal cap", "no budget", "a request waits"],
)
def test_no_model_is_asked_if_nothing_may_run(
    db: Engine, ask: Ask, claude: FakeClaude, campaign: Campaign, action: Action
) -> None:
    choice = ask(campaign)
    assert (choice.step.action, choice.proposal, choice.disagree) == (action, None, False)
    assert claude.requests == []
    assert entries(db) == []


@pytest.mark.slow
def test_an_approved_proposal_can_be_picked(ask: Ask, claude: FakeClaude) -> None:
    claude.script("lead", Reply(reply("P3")))
    choice = ask(replace(CAMPAIGN, approved=frozenset({("P3", GatedAction.DROP_COLUMN)})))
    assert choice.proposal is not None and choice.proposal.id == "P3"


@pytest.mark.slow
def test_what_the_lead_sees(ask: Ask, claude: FakeClaude) -> None:
    ask()
    prompt = sent(claude)
    for part in (
        "Who survived?",
        "Log loss 0.512 over every fold",  # The compact notebook.
        "drop_column needs the user's approval",
        "Age by title fixes missing ages: or it is luck",
        "age is missing",
        '"remaining_usd": "5.00"',
        '"evaluated": 2',
        '"max_proposals": 10',
        '"cost_usd": "0.50"',
        '"time_limit_s": 60',  # The champion's configuration.
    ):
        assert part in prompt, part
    assert "shadow" not in prompt.lower()


@pytest.mark.slow
def test_a_resumed_step_gets_the_choice_it_recorded(
    db: Engine, ask: Ask, claude: FakeClaude
) -> None:
    claude.script("lead", Reply(reply("P2")), Reply(reply("P2", reason="again")))
    first = ask()
    assert ask() == first
    assert len(claude.requests) == 1
    assert len(entries(db)) == 1
    # So does one recorded before reasons had to be short.
    long = "x" * (LONGEST_REASON + 1)
    with db.begin() as connection:
        connection.execute(
            text(
                "UPDATE notebook_entries SET details = "
                "jsonb_set(details, '{lead,reason}', to_jsonb(CAST(:long AS text)))"
            ),
            {"long": long},
        )
    resumed = ask()
    assert resumed.lead is not None and resumed.lead.reason == long
    assert len(claude.requests) == 1
    # Another round, or another list to pick from, is another choice.
    assert ask(replace(CAMPAIGN, remaining_usd=Decimal("0.3")), round=2).proposal is not None
    assert len(claude.requests) == 2


@pytest.mark.slow
@pytest.mark.parametrize(
    ("kinds", "pick", "reason"),
    [
        (("luck", "leak", "luck"), "P1", "no competing explanation is open"),
        (("other", "leak", "luck"), "P1", "no competing explanation is open"),
        (("leak", "luck", "luck"), "P2", "no competing explanation is open"),
        (("leak", "leak", "luck"), "P2", "it is the cheapest"),
    ],
)
def test_only_a_possible_leak_counts_as_open(
    ask: Ask, claude: FakeClaude, pick: str, reason: str
) -> None:
    # P2 is the cheaper one, so P1 is picked only if P2's explanation alone is open.
    claude.script("lead", Reply(reply("P1")))
    shadow = ask(diagnosis=None).shadow
    assert shadow is not None
    assert (shadow.proposal_id, shadow.reason) == (pick, reason)


@pytest.mark.slow
@pytest.mark.parametrize("kinds", [("leak", "leak", "leak")])
def test_an_explanation_ruled_out_moves_a_proposal_up(ask: Ask, claude: FakeClaude) -> None:
    claude.script("lead", Reply(reply("P1")), Reply(reply("P1")))
    unaimed = {"diagnosis": None}
    first = ask(**unaimed)
    assert first.shadow is not None and first.shadow.proposal_id == "P2"  # The cheapest.
    second = ask(**unaimed, round=2, ruled_out=frozenset({"P1"}))
    assert second.shadow is not None and second.shadow.proposal_id == "P1"
