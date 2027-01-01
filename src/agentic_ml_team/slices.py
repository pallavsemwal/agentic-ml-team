"""Where an embedding model fails: fixed slices of the development queries, for the proposer (#203).

``query_diagnostics`` looks for groups that do worse than chance explains. This has a few slices
that are always the same kind, so that a proposal can name one and say what will happen to it, and
so that one try can be compared with the next. They are worked out on the CPU from the stored scores
of development queries. No query of the test set is there.

- ``no_shared_word``: no word in common with any relevant passage, but for words such as "the".
- ``many_positives``: among those with the most relevant passages.
- ``long_queries`` and ``short_queries``: among the longest and the shortest.
- ``fell_most_in_<try>``: among those whose ranking got worst in the last scored try.

**Agents may read a ``Report``**: it has names, counts and averages only. A slice that is too small
to hide a single query is left out, and so is one that would give a small group away together with
the others. What the stored scores cannot give is stated.

**Predictions.** A proposal names a slice and says whether its score will go up or down. Once it is
scored, ``outcome`` says what happened, against the champion that it was judged against.
"""

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self
from uuid import UUID

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentic_ml_team import campaigns, notebook, query_diagnostics
from agentic_ml_team.campaigns import PastTry
from agentic_ml_team.config import Settings
from agentic_ml_team.cross_validation import loss_table, scored_seeds
from agentic_ml_team.diagnostics import _rounded
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.frozen import require_rules
from agentic_ml_team.metrics import LABELS, Unit, losses_by, mean_score
from agentic_ml_team.proposals import PREDICT
from agentic_ml_team.store import (
    Champion,
    Experiment,
    NotebookEntry,
    Outcome,
    ProposalRecord,
    Run,
)

FELL = "fell_most_in_"

Direction = Literal["up", "down"]


@dataclass(frozen=True)
class Limits:
    """All from the settings."""

    metric: str  # The primary one: predictions are about it.
    min_queries: int
    # How large a part of the queries the longest are, the shortest, and so on.
    share: float

    @classmethod
    def of(cls, settings: Settings) -> Self:
        return cls(settings.primary_metric, settings.diagnose_min_rows, settings.slice_share)


@dataclass(frozen=True)
class Slice:
    name: str
    what: str
    mask: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class Report:
    """Safe for agents."""

    facts: dict[str, Any]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(one["name"] for one in self.facts["slices"])


@dataclass(frozen=True)
class Queries:
    """What the slices are made from. It is about single queries, so it is not for agents."""

    words: np.ndarray
    relevant: np.ndarray  # How many passages are marked relevant.
    shares_a_word: np.ndarray  # With any of them.
    metrics: tuple[str, ...]

    @classmethod
    def load(cls, engine: Engine, run: Run, data: Path, evaluation_dir: Path) -> Self:
        metrics = tuple(losses_by(Unit.QUERY))
        with Session(engine) as session:
            # Every experiment of the run has the same rows, in the same order.
            rows, _ = loss_table(session, _baseline(session, run.id), metrics[0])
        texts, relevant = query_diagnostics.texts_of(engine, run, data, evaluation_dir, rows)
        return cls.made_of(texts, relevant, metrics)

    @classmethod
    def made_of(
        cls, texts: Sequence[str], relevant: Sequence[Sequence[str]], metrics: tuple[str, ...]
    ) -> Self:
        shares = [
            any(_content(text) & _content(passage) for passage in passages)
            for text, passages in zip(texts, relevant, strict=True)
        ]
        return cls(
            np.array([len(re.findall(r"\w+", text)) for text in texts]),
            np.array([len(passages) for passages in relevant]),
            np.array(shares, dtype=bool),
            metrics,
        )


def _content(text: str) -> set[str]:
    return {word for word in re.findall(r"\w+", text.lower()) if word not in ENGLISH_STOP_WORDS}


def _seeds(session: Session, experiment_id: UUID) -> set[int]:
    """Those with every fold. A try that stopped half-way through others has no score for them."""
    data_hash = session.scalars(
        select(Run.data_hash).join(Experiment).where(Experiment.id == experiment_id)
    ).one()
    n_folds = require_rules(session, data_hash).n_folds
    assert n_folds is not None
    return scored_seeds(session, experiment_id, n_folds)


def gains(
    session: Session, before: UUID, after: UUID, metric: str, seeds: Collection[int] = ()
) -> np.ndarray:
    """What each query gained: the mean over the seeds that both have or, if they have none in
    common, over all seeds of each. ``seeds`` are those of ``after`` that count, if not all do.
    """
    theirs, ours = _seeds(session, before), set(seeds) or _seeds(session, after)
    both = theirs & ours
    old, new = (
        loss_table(session, one, metric, sorted(both or its))[1].mean(axis=1)
        for one, its in ((before, theirs), (after, ours))
    )
    return np.asarray(old - new)


def _all(
    session: Session, queries: Queries, limits: Limits, last: PastTry | None, baseline: UUID
) -> list[Slice]:
    """Every slice, small ones too."""
    words, relevant = queries.words, queries.relevant
    found = [
        Slice(
            "no_shared_word",
            "no word in common with any relevant passage, but for words such as the and is",
            ~queries.shares_a_word,
        )
    ]
    few, many = (np.quantile(words, q, method="nearest") for q in (limits.share, 1 - limits.share))
    most = np.quantile(relevant, 1 - limits.share, method="nearest")
    most = max(most, 2)
    found += [
        Slice("many_positives", f"at least {most:g} relevant passages", relevant >= most),
        Slice("long_queries", f"at least {many:g} words", words >= many),
        Slice("short_queries", f"at most {few:g} words", words <= few),
    ]
    if last is not None:
        gained = gains(session, baseline, last.experiment.id, limits.metric)
        edge = np.quantile(gained, limits.share)
        found.append(
            Slice(
                f"{FELL}{last.name}",
                f"the queries that lost most in {last.name}, the last scored try, at most "
                f"{limits.share:.0%} of all. They were picked by that loss, so a part of it is "
                "luck and comes back by itself",
                (gained <= edge) & (gained < 0),
            )
        )
    return found


def _usable(found: Sequence[Slice], limits: Limits) -> tuple[list[Slice], list[str]]:
    """The slices that hide every single query, and the names of the others."""
    kept: list[Slice] = []
    left = []
    for one in found:
        size, rows = int(one.mask.sum()), len(one.mask)
        if limits.min_queries <= size <= rows - limits.min_queries and _hides_small_groups(
            [*kept, one], limits.min_queries
        ):
            kept.append(one)
        else:
            left.append(one.name)
    return kept, left


def _hides_small_groups(chosen: Sequence[Slice], least: int) -> bool:
    """Whether no sum or difference of the slices' figures is about fewer queries than ``least``.

    The slices divide the queries into regions, each with its pattern of slices that it is in. A
    combination of figures is about small regions only if it cancels out on every large one. There
    is none if the patterns of the large regions span those of all. The queries as a whole count as
    a slice too, as their scores are known.
    """
    patterns, sizes = np.unique(
        np.column_stack([np.ones(len(chosen[0].mask), int), *(one.mask for one in chosen)]),
        axis=0,
        return_counts=True,
    )
    large = patterns[sizes >= least]
    rank = np.linalg.matrix_rank
    return bool(len(large)) and bool(rank(large) == rank(patterns))


def _baseline(session: Session, run_id: UUID) -> UUID:
    return session.scalars(
        select(Experiment.id).where(Experiment.run_id == run_id, Experiment.number == 1)
    ).one()


def last_scored(session: Session, past: Sequence[PastTry]) -> PastTry | None:
    """The try on the dataset that was ruled on last, of those that can be compared."""
    scored = (Outcome.ACCEPTED, Outcome.REJECTED, Outcome.EVALUATED)
    of = {
        one.experiment.id: one
        for one in past
        if one.incomparable is None and one.experiment.status in scored
    }
    latest = session.scalar(
        select(NotebookEntry.experiment_id)
        .where(NotebookEntry.experiment_id.in_(of), NotebookEntry.step == "decide")
        .order_by(NotebookEntry.id.desc())
        .limit(1)
    )
    return None if latest is None else of[latest]


def report(session: Session, run: Run, queries: Queries, limits: Limits, **until: Any) -> Report:
    """The slices with their scores. ``until`` is that of ``campaigns.tries``."""
    baseline = _baseline(session, run.id)
    last = last_scored(session, campaigns.tries(session, run, **until))
    kept, left = _usable(_all(session, queries, limits, last, baseline), limits)
    number, champion = session.execute(
        select(Champion.number, Champion.experiment_id)
        .where(Champion.run_id == run.id)
        .order_by(Champion.number.desc())
        .limit(1)
    ).one()
    of_baseline = {name: loss_table(session, baseline, name)[1] for name in queries.metrics}
    told: list[dict[str, Any]] = [
        {
            "name": one.name,
            "what": one.what,
            "queries": int(one.mask.sum()),
            "share_of_queries": _rounded(one.mask.mean()),
            "baseline": {
                name: _rounded(mean_score(name, losses[one.mask]))
                for name, losses in of_baseline.items()
            },
        }
        for one in kept
    ]
    compared = {} if number == 1 else {"champion_change": champion}
    if last is not None:
        compared["last_try_change"] = last.experiment.id
    for key, other in compared.items():
        for name in queries.metrics:
            gained = gains(session, baseline, other, name)
            for line, one in zip(told, kept, strict=True):
                line.setdefault(key, {})[name] = _rounded(gained[one.mask].mean())
    facts = {
        "scores": "higher is better; a change is against the baseline, so below zero is a loss",
        "last_try": None if last is None else last.name,
        "slices": told,
        "left_out": left,
        "not_known": [
            "The rank of a single passage is not stored. nDCG@10 stands in for the rank, and a "
            "passage that left the first 10 but not the first 100 shows in nDCG@10 and not in "
            "recall@100."
        ],
    }
    return Report(facts)


def moved(session: Session, run: Run, experiment_id: UUID, queries: Queries, limits: Limits) -> str:
    """What a try of the run did to each slice, against the run's baseline: evidence on why it lost.
    The slice of what it hurt most is not there, as it is picked by this loss and says nothing.
    """
    baseline = _baseline(session, run.id)
    kept, _ = _usable(_all(session, queries, limits, None, baseline), limits)
    gained = {name: gains(session, baseline, experiment_id, name) for name in queries.metrics}
    return "; ".join(
        f"{one.name} "
        + ", ".join(
            f"{LABELS.get(name, name)} {_rounded(each[one.mask].mean()):+.4f}"
            for name, each in gained.items()
        )
        for one in kept
    )


@dataclass(frozen=True)
class Prediction:
    slice: str
    direction: Direction
    change: float

    @property
    def held(self) -> bool:
        return self.change > 0 if self.direction == "up" else self.change < 0


def outcome(
    session: Session, run: Run, record: ProposalRecord, queries: Queries, limits: Limits
) -> Prediction | None:
    """What became of a scored proposal's prediction. None if it made none."""
    name, direction = record.draft.get("slice"), record.draft.get("direction")
    if name is None or direction is None:
        return None
    assert record.experiment_id is not None
    last = None
    if name.startswith(FELL):
        named = [one for one in campaigns.tries(session, run) if f"{FELL}{one.name}" == name]
        if not named:
            raise MlteamError(f"the try that {name} is about is gone")
        last = named[0]
    every = _all(session, queries, limits, last, _baseline(session, run.id))
    [chosen] = [one for one in every if one.name == name]
    ruled = session.scalars(
        select(NotebookEntry.details)
        .where(NotebookEntry.experiment_id == record.experiment_id, NotebookEntry.step == "decide")
        .order_by(NotebookEntry.id.desc())
        .limit(1)
    ).one()
    # Those that it was judged by. A try that was nominated was chosen by its first seed.
    gained = gains(session, record.parent_id, record.experiment_id, limits.metric, ruled["seeds"])
    return Prediction(name, direction, _rounded(gained[chosen.mask].mean()))


def record_outcome(
    session: Session, run: Run, record: ProposalRecord, queries: Queries, limits: Limits
) -> None:
    """Put it in the lab notebook, as a fact about the try."""
    found = outcome(session, run, record, queries, limits)
    if found is None:
        return
    assert record.experiment_id is not None
    said = "held" if found.held else "did not hold"
    notebook.record(
        session,
        record.experiment_id,
        notebook.EntryKind.RESULT,
        PREDICT,
        f"The prediction of P{record.number} {said}: it said that {found.slice} would go "
        f"{found.direction}, and its {LABELS[limits.metric]} changed by {found.change:+.4f} "
        "against the champion",
        details={
            "proposal": f"P{record.number}",
            "slice": found.slice,
            "direction": found.direction,
            "change": found.change,
            "held": found.held,
        },
    )
