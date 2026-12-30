"""Folds over the queries of a retrieval dataset, and what workers get of them."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session
from typer.testing import CliRunner, Result

from agentic_ml_team import query_folds
from agentic_ml_team.cli import app
from agentic_ml_team.frozen import FrozenDataError, development_folds
from agentic_ml_team.run_key import hash_data
from agentic_ml_team.scoring import ScoringError
from agentic_ml_team.splits import Folds, assign_folds
from agentic_ml_team.store import EvaluationRules

SIZES = {"train": 31, "dev": 10, "test": 9}
TEST_IDS = {f"test{n}" for n in range(SIZES["test"])}


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """A tiny dataset, as ``beir_data`` writes FiQA. The splits' queries are mixed."""
    folder = tmp_path / "tiny"
    folder.mkdir()
    split_of = {f"{split}{n}": split for split, size in SIZES.items() for n in range(size)}
    ids = list(np.random.default_rng(0).permutation(list(split_of)).tolist())
    pq.write_table(
        pa.table({"passage_id": [f"p{n}" for n in range(60)], "text": ["words"] * 60}),
        folder / "corpus.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "query_id": ids,
                "text": [f"question {query}" for query in ids],
                "split": [split_of[query] for query in ids],
            }
        ),
        folder / "queries.parquet",
    )
    for split, size in SIZES.items():
        pairs = [(f"{split}{n}", f"p{(n * 7 + k) % 60}", 1) for n in range(size) for k in range(2)]
        columns = zip(*pairs, strict=True)
        names = ("query_id", "passage_id", "relevance")
        table = pa.table(dict(zip(names, map(list, columns), strict=True)))
        pq.write_table(table, folder / f"relevance_{split}.parquet")
    return folder


def drop_labels(data: Path, query: str) -> None:
    path = data / "relevance_dev.parquet"
    rows = [row for row in pq.read_table(path).to_pylist() if row["query_id"] != query]
    pq.write_table(pa.Table.from_pylist(rows), path)


def development(data: Path) -> tuple[pa.Table, Folds]:
    """The development queries and their folds, without a database."""
    queries, split = query_folds._read_queries(data)
    rows = np.flatnonzero(split != "test")
    return queries.take(pa.array(rows)), Folds(rows, assign_folds(rows, 5, seed=42))


def text_of(*tables: pa.Table) -> str:
    return "\n".join(str(table.to_pydict()) for table in tables)


# Without a database.


def test_a_fit_learns_from_the_other_folds_only(data: Path) -> None:
    queries, folds = development(data)
    everything = set(queries.column("query_id").to_pylist())
    assert len(everything) == SIZES["train"] + SIZES["dev"]
    scored: list[str] = []
    for fold in range(5):
        given = query_folds.training_input(queries, folds, fold)
        held_out = query_folds.in_fold(queries, folds, fold)
        encoded = query_folds.encoding_input(held_out)
        trained = set(given.queries.column("query_id").to_pylist())
        own = encoded.column("query_id").to_pylist()

        assert trained == everything - set(own)
        assert set(given.pairs.column("query_id").to_pylist()) == trained
        assert given.pairs.num_rows == 2 * len(trained)
        assert given.queries.column_names == encoded.column_names == ["query_id", "text"]
        assert "test" not in text_of(given.queries, given.pairs, encoded)
        labels = query_folds.labels(held_out)
        assert labels.queries.tolist() == folds.rows_in(fold).tolist()
        for query, relevance in zip(own, labels.relevance, strict=True):
            number = int(query.removeprefix("train").removeprefix("dev"))
            assert relevance == {f"p{(number * 7 + k) % 60}": 1 for k in range(2)}
        scored += own
    assert sorted(scored) == sorted(everything)  # Each in one fold.


def test_a_refit_learns_from_every_development_query(data: Path) -> None:
    queries, folds = development(data)
    given = query_folds.training_input(queries, folds, None)
    assert given.queries.num_rows == SIZES["train"] + SIZES["dev"]
    assert not TEST_IDS & set(given.queries.column("query_id").to_pylist())
    assert not TEST_IDS & set(given.pairs.column("query_id").to_pylist())


def test_folds_of_other_queries_are_refused(data: Path) -> None:
    queries, folds = development(data)
    with pytest.raises(FrozenDataError, match="do not fit together"):
        query_folds.in_fold(queries.slice(1), folds, 0)


def test_a_query_without_a_relevant_passage_is_refused(data: Path) -> None:
    drop_labels(data, "dev3")
    with pytest.raises(ScoringError, match="query dev3 has no relevant passage"):
        development(data)


# Frozen, on Postgres.


def freeze(data: Path, *more: str, metric: str = "ndcg_at_10") -> Result:
    return CliRunner().invoke(app, ["freeze", "--data", str(data), "--metric", metric, *more])


def test_freezing_fixes_folds_and_seals_the_test_queries(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = freeze(data)
    assert result.exit_code == 0, result.output
    assert "5 folds over the 41 development queries" in result.output
    assert "Fold sizes: 9, 8, 8, 8, 8" in result.output

    [folder] = (path.parent for path in data.parent.rglob("folds.parquet"))
    evaluation, data_hash = folder.parent, hash_data(data)
    with Session(db) as session:
        rules = session.get_one(EvaluationRules, data_hash)
    assert query_folds.is_retrieval(rules)
    folds = development_folds(evaluation, rules)
    queries = query_folds.development_queries(db, evaluation, data_hash)
    assert not TEST_IDS & set(queries.column("query_id").to_pylist())
    expected, same = development(data)
    assert queries.equals(expected)
    assert (folds.rows.tolist(), folds.fold.tolist()) == (same.rows.tolist(), same.fold.tolist())
    sealed = query_folds.sealed_queries(evaluation, rules)
    assert set(sealed.column("query_id").to_pylist()) == TEST_IDS

    # Again, it changes nothing. Other rules are refused.
    again = freeze(data)
    assert again.exit_code == 0 and "already frozen with these rules" in again.output
    for refused in (freeze(data, metric="recall_at_100"), freeze(data, "--seed", "7")):
        assert refused.exit_code == 1 and "already frozen with other rules" in refused.output
    monkeypatch.setenv("MLTEAM_N_FOLDS", "4")
    assert "already frozen with other rules" in freeze(data).output

    for name, read in (
        ("train.parquet", lambda: query_folds.development_queries(db, evaluation, data_hash)),
        ("test.parquet", lambda: query_folds.sealed_queries(evaluation, rules)),
        ("folds.parquet", lambda: development_folds(evaluation, rules)),
    ):
        with (folder / name).open("ab") as file:
            file.write(b"x")
        with pytest.raises(FrozenDataError, match="changed since"):
            read()


@pytest.mark.parametrize(
    ("more", "metric", "message"),
    [
        ((), "accuracy", "accuracy does not score queries; choose from ndcg_at_10"),
        (("--target", "x"), "ndcg_at_10", "a retrieval dataset has none"),
    ],
)
def test_what_does_not_suit_queries_is_refused(
    db: Engine, runs_root: Path, data: Path, more: tuple[str, ...], metric: str, message: str
) -> None:
    result = freeze(data, *more, metric=metric)
    assert result.exit_code != 0
    assert message in result.output


def test_a_folder_without_queries_and_a_group_column_are_refused(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_GROUP_COLUMN", "x")
    assert "unset MLTEAM_GROUP_COLUMN" in freeze(data).output
    monkeypatch.delenv("MLTEAM_GROUP_COLUMN")
    (data / "corpus.parquet").unlink()
    assert "it has no corpus.parquet" in freeze(data).output
