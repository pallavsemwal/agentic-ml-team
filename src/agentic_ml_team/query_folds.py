"""Frozen folds over queries, for retrieval: a query is what a row is for a table.

The data is a folder as ``beir_data`` writes it. ``freeze_queries`` splits its train and dev queries
into folds, and seals its test queries with their labels. A query's number is its place in
``queries.parquet``, so folds, per-row losses and the gate take queries as they take rows.

``train.parquet`` has the development queries and ``test.parquet`` the test queries, a line each,
with their relevance labels. Neither file goes to a worker, nor does the data folder, as it holds
the test queries too. A worker gets the corpus file, which has no labels, and what is made here from
the development queries alone: ``training_input`` for a fit, and ``encoding_input`` for the queries
that it is scored on.
"""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import Engine
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agentic_ml_team.beir_data import CORPUS, QUERIES, SPLITS, relevance_file
from agentic_ml_team.frozen import (
    FrozenDataError,
    folds_path,
    manifest_path,
    sealed_test_set,
    test_set_path,
    training_path,
    training_rows,
)
from agentic_ml_team.metrics import PLUGINS, Unit
from agentic_ml_team.run_key import hash_data, hash_file
from agentic_ml_team.scoring import FoldRules, ScoringError, _refuse_other_rules
from agentic_ml_team.splits import Folds, Split, SplitError, assign_folds, write_folds
from agentic_ml_team.store import EvaluationRules

# What the frozen rules name as the target: there is no column to predict.
TARGET = "relevance"
# BEIR's names for its splits. Folds are made of the first two together.
_SPLIT = {"train": Split.TRAIN, "dev": Split.VALIDATION, "test": Split.TEST}


def is_retrieval(rules: EvaluationRules) -> bool:
    """Whether the data was frozen as queries, and not as rows of a table."""
    return rules.metric in PLUGINS and PLUGINS[rules.metric].unit == Unit.QUERY


def freeze_queries(
    engine: Engine,
    evaluation_dir: Path,
    *,
    data: Path,
    metric: str,
    seed: int,
    folds: FoldRules,
) -> tuple[EvaluationRules, bool]:
    """Fix the metric, the folds and the sealed test queries of a dataset version. They cannot
    change. The dataset says which queries are for testing; ``seed`` is for the folds.
    """
    metrics = [name for name, plugin in PLUGINS.items() if plugin.unit == Unit.QUERY]
    if metric not in metrics:
        raise ScoringError(f"{metric} does not score queries; choose from {', '.join(metrics)}")
    if folds.group_column is not None:
        raise ScoringError("queries have no group column: unset MLTEAM_GROUP_COLUMN")
    missing = [
        name
        for name in (CORPUS, QUERIES, *map(relevance_file, SPLITS))
        if not (data / name).is_file()
    ]
    if missing:
        raise ScoringError(f"{data.name} is not a retrieval dataset: it has no {missing[0]}")
    data_hash = hash_data(data)
    queries, split = _read_queries(data)
    development = np.flatnonzero(split != Split.TEST.value)
    try:
        fold = assign_folds(development, folds.n_folds, seed)
    except SplitError as error:
        raise ScoringError(f"the queries cannot be split into folds: {error}") from error

    with Session(engine, expire_on_commit=False) as session, session.begin():
        # Holding the new row keeps a second command from writing the files too.
        rules = session.scalars(
            insert(EvaluationRules)
            .values(
                data_hash=data_hash,
                target=TARGET,
                metric=metric,
                seed=seed,
                manifest_hash="",
                training_hash="",
                n_folds=folds.n_folds,
                n_seeds=folds.n_seeds,
                folds_hash="",
            )
            .on_conflict_do_nothing()
            .returning(EvaluationRules)
        ).one_or_none()
        if rules is None:
            rules = session.get_one(EvaluationRules, data_hash)
            _refuse_other_rules(rules, TARGET, metric, seed, folds)
            return rules, False
        rules.manifest_hash = _write(
            manifest_path(evaluation_dir, data_hash), pa.table({"split": pa.array(split)})
        )
        rules.training_hash = _write(
            training_path(evaluation_dir, data_hash), queries.take(pa.array(development))
        )
        rules.test_hash = _write(
            test_set_path(evaluation_dir, data_hash),
            queries.take(pa.array(np.flatnonzero(split == Split.TEST.value))),
        )
        rules.folds_hash = write_folds(folds_path(evaluation_dir, data_hash), development, fold)
    return rules, True


def _write(path: Path, table: pa.Table) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return hash_file(path)


def _read_queries(data: Path) -> tuple[pa.Table, np.ndarray]:
    """Every query with its number and labels, and the split of each."""
    found = pq.read_table(data / QUERIES)
    ids, names = found.column("query_id").to_pylist(), found.column("split").to_pylist()
    if len(set(ids)) != len(ids):
        raise ScoringError("the data has a query ID twice")
    if unknown := set(names) - set(_SPLIT):
        raise ScoringError(f"the data has queries in an unknown split: {sorted(unknown)[0]}")
    labels: dict[str, dict[str, int]] = defaultdict(dict)
    split_of = dict(zip(ids, names, strict=True))
    for name in SPLITS:
        for pair in pq.read_table(data / relevance_file(name)).to_pylist():
            if split_of.get(pair["query_id"]) != name:
                raise ScoringError(f"{relevance_file(name)} has a query that is not in {name}")
            labels[pair["query_id"]][pair["passage_id"]] = pair["relevance"]
    for query in ids:
        if not any(label > 0 for label in labels[query].values()):
            raise ScoringError(f"query {query} has no relevant passage, so it cannot be scored")
    table = pa.table(
        {
            "query": pa.array(range(len(ids)), pa.int64()),
            "query_id": pa.array(ids, pa.string()),
            "text": found.column("text"),
            "passage_ids": pa.array([list(labels[query]) for query in ids], pa.list_(pa.string())),
            "relevance": pa.array(
                [list(labels[query].values()) for query in ids], pa.list_(pa.int64())
            ),
        }
    )
    return table, np.array([_SPLIT[name].value for name in names], dtype=object)


# Reading what is frozen. For the operator's side only: these have labels.


def development_queries(engine: Engine, evaluation_dir: Path, data_hash: str) -> pa.Table:
    """The train and dev queries with their labels, after checking that the file is as frozen."""
    return pq.read_table(training_rows(engine, evaluation_dir, data_hash))


def sealed_queries(evaluation_dir: Path, rules: EvaluationRules) -> pa.Table:
    """The test queries with their labels. Only for the one opening of the test set."""
    return pq.read_table(sealed_test_set(evaluation_dir, rules))


@dataclass(frozen=True)
class Labels:
    """The queries that a fit is scored on, in the order of ``encoding_input``."""

    queries: np.ndarray  # Their numbers.
    relevance: list[dict[str, int]]  # Of each, by passage ID.


def labels(queries: pa.Table) -> Labels:
    columns = (queries.column(name).to_pylist() for name in ("passage_ids", "relevance"))
    return Labels(
        queries.column("query").to_numpy(),
        [dict(zip(passages, given, strict=True)) for passages, given in zip(*columns, strict=True)],
    )


def in_fold(development: pa.Table, folds: Folds, fold: int) -> pa.Table:
    """The queries that a fit of this fold is scored on, with their labels."""
    return _of(development, folds, folds.fold == fold)


# What workers get.


@dataclass(frozen=True)
class TrainingInput:
    queries: pa.Table  # ``query_id``, ``text``.
    pairs: pa.Table  # ``query_id``, ``passage_id``, ``relevance``.


def training_input(development: pa.Table, folds: Folds, fold: int | None) -> TrainingInput:
    """What a fit may learn from: the queries of every other fold. With no fold, all development
    queries, for the refit before the final test.
    """
    used = np.ones(len(folds.rows), dtype=bool) if fold is None else folds.fold != fold
    queries = _of(development, folds, used)
    given = labels(queries)
    ids = queries.column("query_id").to_pylist()
    pairs = [
        (query, passage, label)
        for query, relevance in zip(ids, given.relevance, strict=True)
        for passage, label in relevance.items()
    ]
    columns = list(zip(*pairs, strict=True))
    return TrainingInput(
        queries.select(["query_id", "text"]),
        pa.table(
            {
                "query_id": pa.array(columns[0], pa.string()),
                "passage_id": pa.array(columns[1], pa.string()),
                "relevance": pa.array(columns[2], pa.int64()),
            }
        ),
    )


def encoding_input(queries: pa.Table) -> pa.Table:
    """The queries to encode, without their labels: ``query_id`` and ``text``."""
    return queries.select(["query_id", "text"])


def _of(development: pa.Table, folds: Folds, chosen: np.ndarray) -> pa.Table:
    if not np.array_equal(development.column("query").to_numpy(), folds.rows):
        raise FrozenDataError("the frozen folds and the development queries do not fit together")
    return development.filter(pa.array(chosen))
