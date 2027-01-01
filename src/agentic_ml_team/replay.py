"""Replay the proposer on a past campaign, to compare what different context does for it (#203).

The proposer is asked for a batch of ideas on the notebook of a campaign's dataset as that campaign
left it: runs that began later are left out. It is asked once for each variant, and each has what
the one before it has and one thing more: the digest of facts alone, the recipe card, the slices,
and the causes and statuses of past ideas. Code then counts how many of the ideas are close to an
earlier proposal, how many would be refused, and how many cite a recipe line, a slice or a try.

**It changes nothing.** The database is opened read-only, nothing trains, and no proposal is
recorded. So a call's cost is not on the run's books either: the replay has its own limit
(``MLTEAM_REPLAY_CAP_USD``), and no call is made that could go over it. The result is a file that
Git ignores, as it holds ideas about one dataset.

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
from agentic_ml_team.llm import InvalidOutput, Llm, LlmAccess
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
    variant: Variant
    request: proposer.Request
    usual_usd: Decimal
    most_usd: Decimal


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
    model: str,
    access: LlmAccess,
) -> list[Planned]:
    """What each variant would ask, and what that may cost. Asks no model."""
    _, price = find_price(model, access.prices)
    size = proposer.Size(ideas, ideas)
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
            request = proposer.prepare(
                session,
                run,
                diagnosis=diagnosis,
                columns=(),
                options=options,
                size=size,
                learned=learned,
                tries=exploring.live(session, run.id),
                refuted=known if variant.causes else (),
                again=proposals.reopened(session, run) if variant.causes else (),
            )
            tokens = math.ceil(len(request.prompt) / _LETTERS_PER_TOKEN)
            usual, most = (
                price.cost(tokens, reply, tokens if price.cache_write else 0)
                for reply in (_USUAL_REPLY, proposer.MAX_TOKENS)
            )
            planned.append(Planned(variant, request, usual, most))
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
    """Ask for each batch once and count. Stops before a call that could go over ``cap_usd``, with
    what it has.
    """
    spent = [Decimal(0)]

    def charge(_: UUID, usd: Decimal) -> None:
        spent[0] += usd

    llm = Llm(engine, access, lambda: None, charge=charge)
    batches = []
    for one in planned:
        if spent[0] + one.most_usd > cap_usd:
            say(
                f"Stopped before {one.variant.name}: it may cost ${one.most_usd:.2f}, and "
                f"${cap_usd - spent[0]:.2f} of MLTEAM_REPLAY_CAP_USD is left"
            )
            break
        before = spent[0]
        request = one.request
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
                attempts=1,
            )
        except InvalidOutput as error:  # It was paid for, and the others can still be compared.
            say(f"{one.variant.name}: {error}. ${spent[0] - before:.4f}")
            continue
        batch = _count(engine, run_id, one, reply, spent[0] - before, close_at)
        batches.append(batch)
        say(
            f"{batch.variant}: {len(batch.ideas)} ideas, {batch.duplicates} close to an earlier "
            f"one, {batch.refused} that would be refused; {batch.cite_recipe} cite the recipe "
            f"card, {batch.cite_slice} a slice, {batch.cite_try} a try. ${spent[0] - before:.4f}"
        )
    return batches


def _count(
    engine: Engine,
    run_id: UUID,
    planned: Planned,
    reply: proposer.Reply,
    cost: Decimal,
    close_at: float,
) -> Batch:
    ideas = []
    with Session(engine) as session:
        run = session.get_one(Run, run_id)
        for draft in reply.proposals:
            matches, refused = proposals.compare(
                session, run, draft, planned.request.rules, close_at, until=run.created_at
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
    learned = planned.request.learned

    def citing(names: object) -> int:
        assert isinstance(names, tuple)
        return sum(not set(names).isdisjoint(idea.cites) for idea in ideas)

    return Batch(
        planned.variant.name,
        ideas,
        str(cost),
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
