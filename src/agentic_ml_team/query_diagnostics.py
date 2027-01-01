"""Where an embedding champion fails: slices of queries, in aggregates only.

It does for queries what ``diagnostics`` does for rows, by the same rules: groups by what a query is
like, a test that allows for the number of groups, and nothing about a group smaller than
``min_rows``. What a query is like is worked out here from its text and labels:

- ``words``: how many words it has.
- ``question``: the word that it asks with, such as how, or ``none``.
- ``relevant_passages``: how many passages are marked relevant to it.
- ``words_shared``: the share of its words that its relevant passages have, on average. Low means
  that it must be found by meaning.

**Agents may read a ``QueryReport``.** It has no text and no ID of a query or passage. A question
word is named only if enough queries have it.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Literal
from uuid import UUID

import numpy as np
import pyarrow as pa
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentic_ml_team.cross_validation import loss_table
from agentic_ml_team.diagnostics import (
    Options,
    _by_column,
    _Candidate,
    _choose,
    _count_pairs,
    _large,
    _pairs,
    _rounded,
    _z_loss,
)
from agentic_ml_team.metrics import PLUGINS, Unit, losses_by
from agentic_ml_team.query_folds import labels
from agentic_ml_team.retrieval_cv import Frozen
from agentic_ml_team.scoring import ScoringError
from agentic_ml_team.spec import Strict
from agentic_ml_team.store import Champion, Run

_ASKS = (
    "how", "what", "why", "when", "where", "who", "which", "can", "could", "is", "are", "do",
    "does", "did", "should", "will", "would",
)  # fmt: skip


class QueryFinding(Strict):
    """A group of queries that the model does worse on than on all others."""

    id: str
    kind: Literal["weak_slice"]
    where: str
    columns: list[str]
    queries: int
    share_of_queries: float
    # Mean scores, where higher is better, such as nDCG@10.
    scores: dict[str, float]
    scores_elsewhere: dict[str, float]
    z: float  # How many standard errors the first metric's loss stands out by.


class QueryReport(Strict):
    """What the scripts found. Safe for agents."""

    metric: str  # The one that the groups are compared on.
    queries: int
    seeds: int
    scores: dict[str, float]
    tests: int
    z_needed: float
    min_queries: int
    findings: list[QueryFinding]
    notes: list[str]


@dataclass(frozen=True)
class QueryEvidence:
    """What the scripts work from. It is about single queries, so it is not for agents."""

    champion: int
    experiment_id: UUID
    features: pa.Table
    losses: dict[str, np.ndarray]  # By metric, and each by query and seed.


def load(engine: Engine, run: Run, data: Path, evaluation_dir: Path) -> QueryEvidence:
    """The current champion's losses from cross-validation, and what those queries are like."""
    with Session(engine) as session:
        champion = session.scalars(
            select(Champion)
            .where(Champion.run_id == run.id)
            .order_by(Champion.number.desc())
            .limit(1)
        ).one_or_none()
        if champion is None:
            raise ScoringError("this run has no champion yet: its cross-validation is not finished")
        number, experiment_id = champion.number, champion.experiment_id
        losses = {}
        for metric in losses_by(Unit.QUERY):
            rows, losses[metric] = loss_table(session, experiment_id, metric)
    texts, relevant = texts_of(engine, run, data, evaluation_dir, rows)
    return QueryEvidence(number, experiment_id, describe(texts, relevant), losses)


def texts_of(
    engine: Engine, run: Run, data: Path, evaluation_dir: Path, rows: np.ndarray
) -> tuple[list[str], list[list[str]]]:
    """These development queries and their relevant passages. Never for an agent."""
    frozen = Frozen.read(engine, evaluation_dir, run, data)
    # Only development queries are there, so none is of the test set.
    queries = frozen.development
    places = {query: n for n, query in enumerate(queries.column("query").to_pylist())}
    queries = queries.take(pa.array([places[row] for row in rows.tolist()]))
    text_of = dict(zip(frozen.corpus.ids, frozen.corpus.texts, strict=True))
    relevant = [
        [text_of[passage] for passage, label in marked.items() if label > 0]
        for marked in labels(queries).relevance
    ]
    return list(queries.column("text").to_pylist()), relevant


def describe(queries: Sequence[str], relevant: Sequence[Sequence[str]]) -> pa.Table:
    """What each query is like, from its text and the texts of its relevant passages."""

    def words(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    counts, asks, shared = [], [], []
    for query, passages in zip(queries, relevant, strict=True):
        mine = words(query)
        counts.append(len(mine))
        asks.append(next((word for word in mine if word in _ASKS), "none"))
        found = [len({*mine} & {*words(passage)}) / max(len({*mine}), 1) for passage in passages]
        shared.append(float(np.mean(found)) if found else None)
    return pa.table(
        {
            "words": pa.array(counts, pa.int64()),
            "question": pa.array(asks, pa.string()),
            "relevant_passages": pa.array([len(p) for p in relevant], pa.int64()),
            "words_shared": pa.array(shared, pa.float64()),
        }
    )


def diagnose(features: pa.Table, losses: Mapping[str, np.ndarray], options: Options) -> QueryReport:
    """Find the groups of queries that stand out most. ``losses`` are by metric, and each by query
    and seed, with the queries of ``features`` in order.
    """
    if options.metric not in losses:
        raise ScoringError(
            f"{options.metric} does not score queries: set MLTEAM_PRIMARY_METRIC to one of "
            f"{', '.join(losses)}"
        )
    main = losses[options.metric]
    count, seeds = main.shape
    if features.num_rows != count:
        raise ValueError("the features and the losses have different queries")
    singles = [
        found
        for name in features.column_names
        for found in _by_column(name, features.column(name), options)
        if _large(found.mask, options)
    ]
    slices, notes = list(singles), []
    if options.combine == 2:
        if len(singles) + _count_pairs(singles) > options.max_tests:
            notes.append("Pairs of features were not tried: there are too many (max_tests).")
        else:
            slices += [pair for pair in _pairs(singles) if _large(pair.mask, options)]
    needed = NormalDist().inv_cdf(1 - options.alpha / (2 * len(slices))) if slices else 0.0
    if seeds == 1:
        notes.append("There is only 1 seed, so seed noise is not allowed for.")
    candidates = [_Candidate("weak_slice", s, _z_loss(main, s.mask)) for s in slices]
    standing_out = sorted((c for c in candidates if c.z > needed), key=lambda c: -c.z)

    def scores(mask: np.ndarray) -> dict[str, float]:
        return {
            name: _rounded(PLUGINS[name].score(values[mask])) for name, values in losses.items()
        }

    return QueryReport(
        metric=options.metric,
        queries=count,
        seeds=seeds,
        scores=scores(np.ones(count, bool)),
        tests=len(slices),
        z_needed=round(needed, 2),
        min_queries=options.min_rows,
        findings=[
            QueryFinding(
                id=f"F{number}",
                kind="weak_slice",
                where=found.slice.where,
                columns=list(found.slice.columns),
                queries=int(found.slice.mask.sum()),
                share_of_queries=_rounded(found.slice.mask.mean()),
                scores=scores(found.slice.mask),
                scores_elsewhere=scores(~found.slice.mask),
                z=round(found.z, 1),
            )
            for number, found in enumerate(_choose(standing_out, count, options), 1)
        ],
        notes=notes,
    )
