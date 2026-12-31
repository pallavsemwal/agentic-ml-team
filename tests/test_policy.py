"""The policy: allowed and blocked proposals, the pick check and the stop rules (D-001)."""

from dataclasses import replace
from decimal import Decimal

import pytest

from agentic_ml_team.config import Settings
from agentic_ml_team.policy import (
    Action,
    BlockReason,
    Campaign,
    Limits,
    PickRefused,
    Review,
    after_experiment,
    after_refused_round,
    after_review,
    after_try,
    before_round,
    check_pick,
    review,
)
from agentic_ml_team.proposals import GatedAction, Proposal
from agentic_ml_team.store import Outcome

LIMITS = Limits(max_proposals=10, no_progress_limit=5, max_refusals_in_a_row=3, max_refusals=10)
FRESH = Campaign(remaining_usd=Decimal(5))


def proposal(name: str, cost: str = "1", *gated: GatedAction, same_as: str = "") -> Proposal:
    return Proposal(name, same_as or f"change-{name}", Decimal(cost), frozenset(gated))


def reasons(reviewed: Review) -> dict[str, list[BlockReason]]:
    return {b.proposal.id: [block.reason for block in b.blocks] for b in reviewed.blocked}


def test_limits_come_from_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql://unused")
    assert Limits.from_settings(Settings(_env_file=None)) == LIMITS
    monkeypatch.setenv("MLTEAM_MAX_PROPOSALS", "4")
    monkeypatch.setenv("MLTEAM_MAX_REFUSALS_IN_A_ROW", "2")
    changed = Limits.from_settings(Settings(_env_file=None))
    assert changed == replace(LIMITS, max_proposals=4, max_refusals_in_a_row=2)


def test_blocked_proposals_are_listed_with_every_reason() -> None:
    campaign = replace(FRESH, judged=frozenset({"old"}))
    reviewed = review(
        [
            proposal("fine", "5"),
            proposal("dear", "5.01"),
            proposal("repeat", same_as="old"),
            proposal("gpu", "9", GatedAction.FULL_GPU_RUN, GatedAction.DROP_COLUMN),
        ],
        campaign,
        LIMITS,
    )
    assert [p.id for p in reviewed.allowed] == ["fine"]
    assert reasons(reviewed) == {
        "dear": [BlockReason.OVER_BUDGET],
        "repeat": [BlockReason.REPEAT],
        "gpu": [
            BlockReason.OVER_BUDGET,
            BlockReason.NEEDS_APPROVAL,
            BlockReason.NEEDS_APPROVAL,
        ],
    }
    assert reviewed.blocked[0].blocks[0].detail == "it needs $5.01 and $5.00 is left"


def test_an_approval_covers_one_action_of_one_proposal() -> None:
    campaign = replace(FRESH, approved=frozenset({("a", GatedAction.DROP_COLUMN)}))
    reviewed = review(
        [
            proposal("a", "1", GatedAction.DROP_COLUMN),
            proposal("b", "1", GatedAction.DROP_COLUMN),
        ],
        campaign,
        LIMITS,
    )
    assert [p.id for p in reviewed.allowed] == ["a"]
    both = proposal("a", "1", GatedAction.DROP_COLUMN, GatedAction.CHANGE_SPLIT)
    assert reasons(review([both], campaign, LIMITS)) == {"a": [BlockReason.NEEDS_APPROVAL]}


def test_the_second_of_two_equal_proposals_is_a_repeat() -> None:
    reviewed = review([proposal("a", same_as="x"), proposal("b", same_as="x")], FRESH, LIMITS)
    assert [p.id for p in reviewed.allowed] == ["a"]
    assert reasons(reviewed) == {"b": [BlockReason.REPEAT]}


def test_two_proposals_cannot_share_an_id() -> None:
    with pytest.raises(ValueError, match="same ID"):
        review([proposal("a"), proposal("a", same_as="other")], FRESH, LIMITS)


def test_nothing_starts_once_the_budget_is_gone_not_even_free_work() -> None:
    spent = replace(FRESH, remaining_usd=Decimal(0))
    assert reasons(review([proposal("free", "0")], spent, LIMITS)) == {
        "free": [BlockReason.OVER_BUDGET]
    }


def test_only_an_allowed_id_passes_the_pick_check() -> None:
    options = [proposal("a", "2"), proposal("b", "9")]
    assert check_pick("a", options, FRESH, LIMITS).id == "a"
    with pytest.raises(PickRefused, match="b may not run: it needs"):
        check_pick("b", options, FRESH, LIMITS)
    with pytest.raises(PickRefused, match="no proposal c"):
        check_pick("c", options, FRESH, LIMITS)
    # Money was spent since the lead saw the list.
    with pytest.raises(PickRefused, match=r"\$1\.50 is left"):
        check_pick("a", options, replace(FRESH, remaining_usd=Decimal("1.5")), LIMITS)


def test_the_eleventh_proposal_is_refused() -> None:
    campaign = FRESH
    for number in range(10):
        assert before_round(campaign, replace(LIMITS, no_progress_limit=99)).action == (
            Action.CONTINUE
        )
        picked = check_pick(f"p{number}", [proposal(f"p{number}")], campaign, LIMITS)
        # Rejected includes those dropped after their first seed.
        campaign = after_experiment(campaign, picked, Outcome.REJECTED, score_seen=True)
    assert campaign.evaluated == 10
    with pytest.raises(PickRefused, match="all 10 proposals"):
        check_pick("p10", [proposal("p10")], campaign, LIMITS)
    # A waiting request does not lift the cap.
    step = before_round(replace(campaign, request_waiting=True), LIMITS)
    assert (step.action, step.reason) == (Action.STOP, "evaluated all 10 proposals")


def test_five_rounds_without_progress_stop_the_campaign_and_an_accept_resets_them() -> None:
    campaign = FRESH
    for number in range(4):
        campaign = after_experiment(
            campaign, proposal(f"p{number}"), Outcome.REJECTED, score_seen=True
        )
    assert before_round(campaign, LIMITS).action == Action.CONTINUE
    accepted = after_experiment(campaign, proposal("good"), Outcome.ACCEPTED, score_seen=True)
    assert accepted.rounds_without_progress == 0
    # The agent's code failed, so nothing was scored: no slot used, but no progress either.
    failed = after_experiment(
        campaign, proposal("broken"), Outcome.IMPLEMENTATION_FAILED, score_seen=False
    )
    assert failed.evaluated == campaign.evaluated
    assert before_round(failed, LIMITS).reason == "5 rounds without progress"
    assert before_round(failed, LIMITS).action == Action.STOP


@pytest.mark.parametrize(
    "outcome",
    [
        Outcome.INFRASTRUCTURE_FAILED,
        Outcome.EVALUATION_FAILED,
        Outcome.UNDETERMINED,
        Outcome.CANCELLED,
        Outcome.STOPPED,
    ],
)
def test_a_failure_outside_the_agents_is_not_held_against_them(outcome: Outcome) -> None:
    before = replace(FRESH, rounds_without_progress=2)
    tried = proposal("a")
    after = after_experiment(before, tried, outcome, score_seen=False)
    assert after == before
    # The idea was never tested, so it may be proposed again.
    assert review([tried], after, LIMITS).allowed == (tried,)
    # Once a score was seen, the slot is used all the same.
    assert after_experiment(before, tried, outcome, score_seen=True).evaluated == 1


def test_an_experiment_must_have_ended_and_a_verdict_needs_a_score() -> None:
    with pytest.raises(ValueError, match="has not ended"):
        after_experiment(FRESH, proposal("a"), Outcome.EVALUATED, score_seen=True)
    with pytest.raises(ValueError, match="without a score"):
        after_experiment(FRESH, proposal("a"), Outcome.REJECTED, score_seen=False)


def test_a_waiting_request_pauses_instead_of_stopping() -> None:
    nothing_affordable = review([proposal("dear", "9")], FRESH, LIMITS)
    waiting = replace(FRESH, request_waiting=True)
    assert after_review(nothing_affordable, waiting, LIMITS).action == Action.PAUSE
    # Rejected or expired: nothing changed but the request.
    assert after_review(nothing_affordable, FRESH, LIMITS).action == Action.STOP
    # Approved, with a top-up.
    topped_up = replace(FRESH, remaining_usd=Decimal(9))
    again = review([proposal("dear", "9")], topped_up, LIMITS)
    assert after_review(again, topped_up, LIMITS).action == Action.CONTINUE
    # While something else may run, the campaign carries on.
    cheaper = review([proposal("dear", "9"), proposal("cheap")], waiting, LIMITS)
    assert after_review(cheaper, waiting, LIMITS).action == Action.CONTINUE


def test_nothing_proposed_stops_the_campaign() -> None:
    assert after_review(review([], FRESH, LIMITS), FRESH, LIMITS).action == Action.STOP


def test_the_lead_can_stop_early() -> None:
    reviewed = review([proposal("a")], FRESH, LIMITS)
    step = after_review(reviewed, FRESH, LIMITS, lead_stops=True)
    assert (step.action, step.reason) == (Action.STOP, "the lead chose to stop")


def test_a_waiting_request_beats_the_leads_stop_when_nothing_may_run() -> None:
    waiting = replace(FRESH, request_waiting=True, judged=frozenset({"old"}))
    for blocked in ([proposal("dear", "9")], [proposal("again", same_as="old")], []):
        reviewed = review(blocked, waiting, LIMITS)
        assert after_review(reviewed, waiting, LIMITS, lead_stops=True).action == Action.PAUSE
        # Once the request is answered, the lead's stop counts.
        answered = replace(waiting, request_waiting=False)
        step = after_review(reviewed, answered, LIMITS, lead_stops=True)
        assert (step.action, step.reason) == (Action.STOP, "the lead chose to stop")
    # With something to run, the lead may stop early.
    runnable = review([proposal("a")], waiting, LIMITS)
    assert after_review(runnable, waiting, LIMITS, lead_stops=True).action == Action.STOP


@pytest.mark.parametrize(
    ("in_a_row", "total", "action"),
    [
        (1, 1, Action.PROPOSE_AGAIN),
        (2, 9, Action.PROPOSE_AGAIN),
        (3, 3, Action.END_ROUND),
        (1, 10, Action.STOP),
    ],
)
def test_repeats_are_proposed_again_until_a_limit(
    in_a_row: int, total: int, action: Action
) -> None:
    campaign = replace(FRESH, judged=frozenset({"old"}), refusals_in_a_row=in_a_row, refusals=total)
    only_a_repeat = review([proposal("again", same_as="old")], campaign, LIMITS)
    assert after_review(only_a_repeat, campaign, LIMITS).action == action
    assert before_round(campaign, LIMITS).action == (
        Action.STOP if total == 10 else Action.CONTINUE
    )


def test_a_round_that_ends_in_repeats_counts_as_no_progress_and_uses_no_slot() -> None:
    before = replace(FRESH, refusals_in_a_row=3, refusals=7, rounds_without_progress=4)
    after = after_refused_round(before)
    assert after == replace(before, refusals_in_a_row=0, rounds_without_progress=5)
    assert after.evaluated == 0
    assert before_round(after, LIMITS).reason == "5 rounds without progress"


def test_a_live_try_uses_a_slot_and_is_neither_progress_nor_idle() -> None:
    before = Campaign(remaining_usd=Decimal(5), evaluated=2, rounds_without_progress=3)
    after = after_try(before, proposal("P1"))
    assert (after.evaluated, after.rounds_without_progress) == (3, 3)
    # Its idea has a score, so the same again is a repeat.
    assert proposal("P1").fingerprint in after.judged
