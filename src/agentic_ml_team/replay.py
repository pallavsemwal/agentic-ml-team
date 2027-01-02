"""Replay the proposer on a past campaign, to compare what different context does for it (#203).

The proposer is asked for a batch of ideas on the notebook of a campaign's dataset as that campaign
left it: runs that began later are left out. Each variant gets the same number of ideas
(``MLTEAM_REPLAY_IDEAS``), in several calls that do not know of each other, so that there are enough
to compare and each call is about as large as in a campaign. Each variant has what
the one before it has and one thing more: the digest of facts alone, the recipe card, the slices,
and the causes and statuses of past ideas. Code then counts how many of the ideas are close to an
earlier proposal, how many would be refused, and how many cite a recipe line, a slice or a try.

**It changes nothing.** The database is opened read-only, nothing trains, and no proposal is
recorded. So a call's cost is not on the run's books either: the replay has its own limit
(``MLTEAM_REPLAY_CAP_USD``), and no call is made that could go over it. As in a campaign, a reply
that is refused is asked for again, and each such retry is checked against the limit too. The result
is a file that Git ignores, as it holds ideas about one dataset.

It costs money, so the command shows an estimate and asks first.
"""

import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentic_ml_team import baseline, digest, exploring, proposals, proposer, recipe, slices
from agentic_ml_team.diagnostician import Diagnosis
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.llm import ATTEMPTS, InvalidOutput, Llm, LlmAccess
from agentic_ml_team.models import find_price
from agentic_ml_team.neural_changes import NeuralConfig
from agentic_ml_team.store import NotebookEntry, ProposalRecord, Run

# A token is about 4 letters of English and fewer of JSON and code.
_LETTERS_PER_TOKEN = 3
# A usual reply, reasoning included. The most is ``proposer.MAX_TOKENS``.
_USUAL_REPLY = 4_000


@dataclass(frozen=True)
class Variant:
    name: str
    recipe: bool = False
    slices: bool = False
    causes: bool = False


VARIANTS = (
    Variant("digest"),
    Variant("digest + recipe card", recipe=True),
    Variant("digest + recipe card + slices", recipe=True, slices=True),
    Variant("digest + recipe card + slices + causes", recipe=True, slices=True, causes=True),
)


@dataclass(frozen=True)
class Planned:
    """One variant, with its calls. They differ only in how many ideas they ask for."""

    variant: Variant
    requests: list[proposer.Request]
    usual_usd: Decimal  # Of all its calls.
    most_usd: Decimal  # The same, if each needs every retry.
    most_usd_per_try: Decimal


@dataclass(frozen=True)
class Idea:
    """One idea of a batch, and what was counted of it."""

    hypothesis: str
    change: dict[str, Any]
    cites: list[str]
    slice: str | None
    direction: str | None
    # Names of the earlier proposals that it is close to.
    close_to: list[str]
    refused: bool


@dataclass(frozen=True)
class Batch:
    variant: str
    ideas: list[Idea]
    cost_usd: str
    # How many of the planned calls gave ideas.
    calls: int
    planned_calls: int
    # How many of the ideas' changes differ from one another.
    distinct: int
    # How many ideas are close to an earlier one, and how many of them would be refused.
    duplicates: int
    refused: int
    # How many ideas cite at least one of each.
    cite_recipe: int
    cite_slice: int
    cite_try: int


def plan(
    engine: Engine,
    run_id: UUID,
    *,
    data: Path,
    evaluation_dir: Path,
    memory: digest.Memory,
    limits: slices.Limits,
    options: baseline.Options,
    ideas: int,
    ideas_per_call: int,
    model: str,
    access: LlmAccess,
) -> list[Planned]:
    """What each variant would ask, and what that may cost. Asks no model."""
    _, price = find_price(model, access.prices)
    counts = [min(ideas_per_call, ideas - at) for at in range(0, ideas, ideas_per_call)]
    planned = []
    with Session(engine, expire_on_commit=False) as session:
        run = session.get_one(Run, run_id)
        config = proposals.load_parent(session, run).config
        if not isinstance(config, NeuralConfig):
            raise MlteamError("only a campaign on an embedding model can be replayed")
        diagnosis = _diagnosis(session, run)
        queries = slices.Queries.load(engine, run, data, evaluation_dir)
        where = slices.report(session, run, queries, limits, until=run.created_at)
        for variant in VARIANTS:
            learned = digest.for_proposer(
                digest.build(
                    session, run, memory.size, causes=variant.causes, until=run.created_at
                ),
                recipe.card_for(config.model_dump()) if variant.recipe else None,
                where if variant.slices else None,
                recipe_characters=memory.recipe_characters,
            )
            known = proposals.refuted_before(session, run, until=run.created_at)
            by_count = {
                count: proposer.prepare(
                    session,
                    run,
                    diagnosis=diagnosis,
                    columns=(),
                    options=options,
                    size=proposer.Size(count, count),
                    learned=learned,
                    tries=exploring.live(session, run.id),
                    refuted=known if variant.causes else (),
                    again=proposals.reopened(session, run) if variant.causes else (),
                )
                for count in set(counts)
            }
            requests = [by_count[count] for count in counts]
            letters = max(len(request.prompt) for request in requests)
            tokens = math.ceil(letters / _LETTERS_PER_TOKEN)
            usual, most = (
                price.cost(tokens, reply, tokens if price.cache_write else 0)
                for reply in (_USUAL_REPLY, proposer.MAX_TOKENS)
            )
            calls = len(requests)
            planned.append(Planned(variant, requests, usual * calls, most * calls * ATTEMPTS, most))
    return planned


def _diagnosis(session: Session, run: Run) -> Diagnosis:
    """The one that the campaign's proposals to its last champion went by."""
    details = session.scalar(
        select(NotebookEntry.details)
        .where(
            NotebookEntry.experiment_id == proposals.load_parent(session, run).experiment_id,
            NotebookEntry.step == "diagnose",
        )
        .order_by(NotebookEntry.id.desc())
        .limit(1)
    )
    if details is None:
        raise MlteamError("this run has no diagnosis, so its proposer was never asked")
    return Diagnosis.model_validate(details)


class _Full(Exception):
    """The next try could go over the limit."""


def replay(
    engine: Engine,
    run_id: UUID,
    planned: list[Planned],
    *,
    model: str,
    access: LlmAccess,
    cap_usd: Decimal,
    close_at: float,
    say: Callable[[str], None],
) -> list[Batch]:
    """Ask for each variant's ideas and count. Stops before a try that could go over ``cap_usd``,
    with what it has.
    """
    spent = [Decimal(0)]
    most = Decimal(0)  # That the next try may cost.

    def charge(_: UUID, usd: Decimal) -> None:
        spent[0] += usd

    def check_limit() -> None:
        if spent[0] + most > cap_usd:
            raise _Full

    llm = Llm(engine, access, check_limit, charge=charge)
    batches = []
    full = False
    for one in planned:
        before, replies, most = spent[0], [], one.most_usd_per_try
        for number, request in enumerate(one.requests, 1):
            at = spent[0]
            try:
                reply = llm.ask(
                    run_id,
                    "proposer replay",
                    model,
                    request.prompt,
                    request.reply_type,
                    request.check,
                    max_tokens=proposer.MAX_TOKENS,
                    partial=request.partial,
                )
            except _Full:
                full = True
                # Each try costs something, so what was spent on this call says if it is a retry.
                which = "call" if spent[0] == at else "a retry of call"
                say(
                    f"Stopped before {which} {number} of {one.variant.name}: it may cost "
                    f"${most:.2f}, and ${cap_usd - spent[0]:.2f} of MLTEAM_REPLAY_CAP_USD is left"
                )
                break
            except InvalidOutput as error:  # It was paid for, and the others still count.
                say(f"{one.variant.name}, call {number}: {error}")
                continue
            replies.append(reply)
        if replies:
            batch = _count(engine, run_id, one, replies, spent[0] - before, close_at)
            batches.append(batch)
            say(
                f"{batch.variant}: {len(batch.ideas)} ideas ({batch.distinct} distinct) from "
                f"{batch.calls} of {batch.planned_calls} calls, {batch.duplicates} close to an "
                f"earlier one, {batch.refused} that would be refused; {batch.cite_recipe} cite the "
                f"recipe card, {batch.cite_slice} a slice, {batch.cite_try} a try. "
                f"${spent[0] - before:.4f}"
            )
        if full:
            break
    return batches


def _count(
    engine: Engine,
    run_id: UUID,
    planned: Planned,
    replies: list[proposer.Reply],
    cost: Decimal,
    close_at: float,
) -> Batch:
    ideas = []
    with Session(engine) as session:
        run = session.get_one(Run, run_id)
        rules = planned.requests[0].rules
        for draft in (draft for reply in replies for draft in reply.proposals):
            matches, refused = proposals.compare(
                session, run, draft, rules, close_at, until=run.created_at
            )
            ideas.append(
                Idea(
                    draft.hypothesis,
                    draft.change.model_dump(mode="json"),
                    draft.cites,
                    draft.slice,
                    draft.direction,
                    [_full_name(one.known.record) for one in matches],
                    refused and draft.different is None,
                )
            )
    learned = planned.requests[0].learned

    def citing(names: object) -> int:
        assert isinstance(names, tuple)
        return sum(not set(names).isdisjoint(idea.cites) for idea in ideas)

    return Batch(
        planned.variant.name,
        ideas,
        str(cost),
        calls=len(replies),
        planned_calls=len(planned.requests),
        distinct=len({json.dumps(idea.change, sort_keys=True) for idea in ideas}),
        duplicates=sum(bool(idea.close_to) for idea in ideas),
        refused=sum(idea.refused for idea in ideas),
        cite_recipe=citing(learned.recipe),
        cite_slice=citing(learned.slices),
        cite_try=citing(learned.tries),
    )


def _full_name(record: ProposalRecord) -> str:
    return f"{str(record.run_id)[:8]}/P{record.number}"


def write(folder: Path, run: Run, model: str, batches: list[Batch], at: datetime) -> Path:
    """Keep the result in a new file."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{str(run.id)[:8]}-{at:%Y%m%dT%H%M%S}.json"
    told = {
        "run": str(run.id),
        "model": model,
        "at": at.isoformat(),
        "batches": [asdict(batch) for batch in batches],
    }
    path.write_text(json.dumps(told, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
