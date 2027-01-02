"""The policy: which proposals may run, and when the campaign ends (D-001).

The lead only recommends. It picks from the allowed list and may stop early, but it cannot run a
blocked proposal or keep the campaign going past a limit. Everything here is a pure function of
the proposals, the limits and the campaign's counters, which the caller reads from Postgres.
"""

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import StrEnum
from typing import Self

from agentic_ml_team.config import Settings
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.proposals import GatedAction, Proposal
from agentic_ml_team.store import Outcome


class PickRefused(MlteamError):
    """The lead picked a proposal that may not run."""


@dataclass(frozen=True)
class Limits:
    max_proposals: int
    no_progress_limit: int
    max_refusals_in_a_row: int
    max_refusals: int

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(
            max_proposals=settings.max_proposals,
            no_progress_limit=settings.no_progress_limit,
            max_refusals_in_a_row=settings.max_refusals_in_a_row,
            max_refusals=settings.max_refusals,
        )


@dataclass(frozen=True)
class Campaign:
    """Where the campaign stands."""

    # What it may still spend under every cap (``spend.remaining``).
    remaining_usd: Decimal
    # Proposals that used one of the slots: a validation score was seen, even from one seed.
    evaluated: int = 0
    rounds_without_progress: int = 0
    # Repeats refused (``proposals.refusals``): in this round, since the last proposal that was let
    # through, and in all.
    refusals_in_a_row: int = 0
    refusals: int = 0
    # Fingerprints that already got a valid verdict. One whose code or backend failed is not here:
    # its idea was never tested, so it may be proposed again (planning doc 8.3).
    judged: frozenset[str] = frozenset()
    # Approvals the user gave, each for one action of one proposal.
    approved: frozenset[tuple[str, GatedAction]] = frozenset()
    # A request to the user (an approval or more budget) has no answer yet.
    request_waiting: bool = False


class BlockReason(StrEnum):
    PROPOSAL_CAP = "proposal_cap"
    OVER_BUDGET = "over_budget"
    NEEDS_APPROVAL = "needs_approval"
    REPEAT = "repeat"


@dataclass(frozen=True)
class Block:
    reason: BlockReason
    detail: str


@dataclass(frozen=True)
class Blocked:
    proposal: Proposal
    blocks: tuple[Block, ...]


@dataclass(frozen=True)
class Review:
    """What the lead sees: it picks from ``allowed``, and ``blocked`` is only for reading."""

    allowed: tuple[Proposal, ...]
    blocked: tuple[Blocked, ...]


class Action(StrEnum):
    CONTINUE = "continue"
    # Everything proposed was a repeat: ask for other proposals in the same round.
    PROPOSE_AGAIN = "propose_again"
    # The round is over without progress.
    END_ROUND = "end_round"
    # Wait for the user's answer.
    PAUSE = "pause"
    STOP = "stop"


@dataclass(frozen=True)
class Step:
    action: Action
    reason: str


def review(proposals: Sequence[Proposal], campaign: Campaign, limits: Limits) -> Review:
    """Sort proposals into allowed and blocked, with every reason a proposal is blocked."""
    if len({proposal.id for proposal in proposals}) != len(proposals):
        raise ValueError("two proposals have the same ID")
    allowed: list[Proposal] = []
    blocked: list[Blocked] = []
    seen = set(campaign.judged)
    for proposal in proposals:
        blocks = _blocks(proposal, campaign, limits, seen)
        if proposal.fingerprint is not None:
            seen.add(proposal.fingerprint)
        if blocks:
            blocked.append(Blocked(proposal, blocks))
        else:
            allowed.append(proposal)
    return Review(tuple(allowed), tuple(blocked))


def check_pick(
    pick: str, proposals: Sequence[Proposal], campaign: Campaign, limits: Limits
) -> Proposal:
    """Return the picked proposal if it may run now. Call it with fresh counters, just before."""
    checked = review(proposals, campaign, limits)
    for proposal in checked.allowed:
        if proposal.id == pick:
            return proposal
    for item in checked.blocked:
        if item.proposal.id == pick:
            details = "; ".join(block.detail for block in item.blocks)
            raise PickRefused(f"proposal {pick} may not run: {details}")
    raise PickRefused(f"there is no proposal {pick}")


def before_round(campaign: Campaign, limits: Limits) -> Step:
    """Whether to ask for more proposals."""
    if campaign.evaluated >= limits.max_proposals:
        return Step(Action.STOP, f"evaluated all {limits.max_proposals} proposals")
    if campaign.rounds_without_progress >= limits.no_progress_limit:
        return Step(Action.STOP, f"{campaign.rounds_without_progress} rounds without progress")
    if campaign.refusals >= limits.max_refusals:
        return _nothing_to_run(campaign, f"refused {campaign.refusals} repeated proposals")
    return Step(Action.CONTINUE, "within every limit")


def after_review(
    reviewed: Review, campaign: Campaign, limits: Limits, *, lead_stops: bool = False
) -> Step:
    """Whether a proposal runs next. Count this review's refusals in ``campaign`` first."""
    if lead_stops:
        reason = "the lead chose to stop"
        # A pending request comes first if nothing may run now (D-001).
        return Step(Action.STOP, reason) if reviewed.allowed else _nothing_to_run(campaign, reason)
    if reviewed.allowed:
        return Step(Action.CONTINUE, f"{len(reviewed.allowed)} proposals may run")
    if not reviewed.blocked:
        return _nothing_to_run(campaign, "nothing was proposed")
    if any(
        block.reason != BlockReason.REPEAT for item in reviewed.blocked for block in item.blocks
    ):
        return _nothing_to_run(campaign, "every proposal is blocked")
    if campaign.refusals >= limits.max_refusals:
        return _nothing_to_run(campaign, f"refused {campaign.refusals} repeated proposals")
    if campaign.refusals_in_a_row >= limits.max_refusals_in_a_row:
        return Step(Action.END_ROUND, f"{campaign.refusals_in_a_row} repeats in a row")
    return Step(Action.PROPOSE_AGAIN, "every proposal repeats one already judged")


# Failures that say nothing about the proposal or the agents (planning doc 8.3).
_NOT_THE_AGENTS = frozenset(
    {
        Outcome.INFRASTRUCTURE_FAILED,
        Outcome.EVALUATION_FAILED,
        Outcome.UNDETERMINED,
        Outcome.CANCELLED,
        Outcome.STOPPED,
    }
)
_UNFINISHED = frozenset({Outcome.PENDING, Outcome.RUNNING, Outcome.FINISHED, Outcome.EVALUATED})


def has_ended(outcome: Outcome) -> bool:
    """Whether an experiment with this outcome counts in ``after_experiment``."""
    return outcome not in _UNFINISHED


def after_experiment(
    campaign: Campaign, proposal: Proposal, outcome: Outcome, *, score_seen: bool
) -> Campaign:
    """The counters once a proposal's experiment has ended.

    ``score_seen`` says that a validation score came back, which uses up a slot even if the
    experiment failed later: that score can shape the lead's next pick (planning doc 8.2).
    """
    if not has_ended(outcome):
        raise ValueError(f"the experiment has not ended: it is {outcome}")
    judged = outcome in (Outcome.ACCEPTED, Outcome.REJECTED)
    if judged and not score_seen:
        raise ValueError(f"an experiment without a score cannot be {outcome}")
    tested = {proposal.fingerprint} if judged and proposal.fingerprint is not None else set()
    idle = campaign.rounds_without_progress
    if outcome == Outcome.ACCEPTED:
        idle = 0
    elif outcome not in _NOT_THE_AGENTS:
        idle += 1
    return replace(
        campaign,
        evaluated=campaign.evaluated + score_seen,
        rounds_without_progress=idle,
        judged=campaign.judged | tested,
    )


def after_try(campaign: Campaign, proposal: Proposal) -> Campaign:
    """The counters once a proposal was tried and is alive. Its score was seen, so it used a slot.
    That is neither progress, which only a new champion is, nor a round without any.
    """
    tested = set() if proposal.fingerprint is None else {proposal.fingerprint}
    return replace(campaign, evaluated=campaign.evaluated + 1, judged=campaign.judged | tested)


def after_refused_round(campaign: Campaign) -> Campaign:
    """The counters once repeats (``END_ROUND``) or a proposer without a valid reply have ended a
    round: it made no progress, and used no slot. The next round counts its refusals in a row
    afresh.
    """
    idle = campaign.rounds_without_progress + 1
    return replace(campaign, rounds_without_progress=idle, refusals_in_a_row=0)


def _blocks(
    proposal: Proposal, campaign: Campaign, limits: Limits, seen: AbstractSet[str]
) -> tuple[Block, ...]:
    blocks = []
    if campaign.evaluated >= limits.max_proposals:
        detail = f"all {limits.max_proposals} proposals of this campaign are used"
        blocks.append(Block(BlockReason.PROPOSAL_CAP, detail))
    # With nothing left, not even free work starts, as in ``spend.check_caps``.
    if campaign.remaining_usd <= 0 or proposal.cost_usd > campaign.remaining_usd:
        detail = f"it needs ${proposal.cost_usd:.2f} and ${campaign.remaining_usd:.2f} is left"
        blocks.append(Block(BlockReason.OVER_BUDGET, detail))
    for action in sorted(proposal.gated_actions):
        if (proposal.id, action) not in campaign.approved:
            detail = f"{action} needs the user's approval"
            blocks.append(Block(BlockReason.NEEDS_APPROVAL, detail))
    if proposal.repeats is not None:
        blocks.append(Block(BlockReason.REPEAT, f"it repeats {proposal.repeats}"))
    elif proposal.fingerprint in seen:
        detail = "the same change to the same champion was already proposed"
        blocks.append(Block(BlockReason.REPEAT, detail))
    return tuple(blocks)


def _nothing_to_run(campaign: Campaign, reason: str) -> Step:
    """A waiting request beats stopping: its answer may let a blocked proposal run."""
    if campaign.request_waiting:
        return Step(Action.PAUSE, f"{reason}, and a request waits for the user's answer")
    return Step(Action.STOP, reason)
