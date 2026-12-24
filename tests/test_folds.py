"""Cross-validation folds over the development rows, written by ``mlteam freeze`` (D-002)."""

import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner, Result

from agentic_ml_team.cli import app
from agentic_ml_team.frozen import FrozenDataError, development_folds
from agentic_ml_team.run_key import hash_data, hash_file
from agentic_ml_team.splits import SplitError, assign_folds, write_manifest
from agentic_ml_team.store import EvaluationRules

ROWS = 50  # 10 go to the sealed test set, leaving 40 development rows.


@pytest.fixture
def data(tmp_path: Path) -> Path:
    x = np.arange(ROWS) - 25
    y = (x > 0).astype(int)
    y[::10] = 1 - y[::10]
    # Tickets shared by 1 to 4 passengers, and some passengers with none.
    sizes = [4, 1, 3, 2, 1, 4, 2, 3, 1, 2, 4, 1, 3, 2, 1, 4, 2, 3, 1, 2]
    tickets: list[str | None] = [f"T{n}" for n, size in enumerate(sizes) for _ in range(size)]
    tickets = tickets[: ROWS - 5] + [None] * 5
    path = tmp_path / "titanic.parquet"
    pq.write_table(pa.table({"x": x, "ticket": tickets, "survived": y}), path)
    return path


def mlteam(*args: str) -> Result:
    return CliRunner().invoke(app, list(args))


def freeze(data: Path) -> Result:
    return mlteam("freeze", "--data", str(data), "--target", "survived", "--metric", "accuracy")


def rules_of(db: Engine, data: Path) -> EvaluationRules:
    with Session(db) as session:
        rules = session.get(EvaluationRules, hash_data(data))
        assert rules is not None
        return rules


def frozen_file(data: Path, name: str) -> Path:
    [path] = (data.parent / "evaluation").rglob(name)
    return path


def test_plain_folds_split_rows_evenly_and_repeat() -> None:
    rows = np.arange(3, 45)  # 42 rows: two folds get 9, three get 8.

    fold = assign_folds(rows, 5, seed=42)

    assert sorted(np.bincount(fold).tolist()) == [8, 8, 8, 9, 9]
    assert np.array_equal(assign_folds(rows, 5, seed=42), fold)
    assert not np.array_equal(assign_folds(rows, 5, seed=43), fold)


def test_grouped_folds_keep_each_group_in_one_fold() -> None:
    groups = pa.chunked_array([["a"] * 7 + ["b"] * 5 + ["c", "d", "e", "f"] * 3 + [None] * 4])
    rows = np.arange(len(groups))

    fold = assign_folds(rows, 3, seed=7, groups=groups)

    values = groups.to_pylist()
    for group in {"a", "b", "c", "d", "e", "f"}:
        assert len({f for f, v in zip(fold, values, strict=True) if v == group}) == 1, group
    assert sorted(np.bincount(fold).tolist()) == [9, 9, 10]
    assert np.array_equal(assign_folds(rows, 3, seed=7, groups=groups), fold)


def test_too_few_groups_or_rows_are_refused() -> None:
    groups = pa.chunked_array([["a", "a", "b", "b", "c", "c"]])
    with pytest.raises(SplitError, match="at least 4 groups"):
        assign_folds(np.arange(6), 4, seed=1, groups=groups)
    with pytest.raises(SplitError, match="at least 7 development rows"):
        assign_folds(np.arange(6), 7, seed=1)


def test_freeze_writes_folds_over_the_development_rows(
    db: Engine, runs_root: Path, data: Path, tmp_path: Path
) -> None:
    result = freeze(data)

    assert result.exit_code == 0, result.output
    rules = rules_of(db, data)
    assert (rules.n_folds, rules.n_seeds, rules.group_column) == (5, 5, None)
    assert "5 folds over the 40 development rows (all but test), not grouped" in result.output
    assert "Fold sizes: 8, 8, 8, 8, 8" in result.output
    assert f"Fold hash:  {rules.folds_hash}" in result.output
    folds_file = frozen_file(data, "folds.parquet")
    assert hash_file(folds_file) == rules.folds_hash

    # The folds hold every row outside the sealed test set, and no test row.
    splits = pq.read_table(frozen_file(data, "split.parquet")).column("split").to_pylist()
    folds = development_folds(data.parent / "evaluation", rules)
    assert folds.rows.tolist() == [n for n, split in enumerate(splits) if split != "test"]
    assert sorted(folds.sizes()) == [8, 8, 8, 8, 8]

    # The split and the sealed test set are what they were before folds were added.
    before = tmp_path / "before" / "split.parquet"
    assert hash_file(frozen_file(data, "split.parquet")) == write_manifest(before, ROWS, 42)
    test_rows = [n for n, split in enumerate(splits) if split == "test"]
    sealed = pq.read_table(frozen_file(data, "test.parquet"))
    assert sealed.equals(pq.read_table(data).take(pa.array(test_rows)))
    assert hash_file(frozen_file(data, "test.parquet")) == rules.test_hash


def test_folds_follow_the_config_and_keep_groups_together(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_N_FOLDS", "4")
    monkeypatch.setenv("MLTEAM_N_SEEDS", "3")
    monkeypatch.setenv("MLTEAM_GROUP_COLUMN", "ticket")

    result = freeze(data)

    assert result.exit_code == 0, result.output
    rules = rules_of(db, data)
    assert (rules.n_folds, rules.n_seeds, rules.group_column) == (4, 3, "ticket")
    assert "4 folds over the 40 development rows (all but test), grouped by ticket, 3 seeds" in (
        result.output
    )
    folds = development_folds(data.parent / "evaluation", rules)
    assert len(folds.sizes()) == 4
    assert f"Fold sizes: {', '.join(map(str, folds.sizes()))}" in result.output
    tickets = pq.read_table(data).column("ticket").to_pylist()
    fold_of: dict[str, int] = {}
    for row, fold in zip(folds.rows, folds.fold, strict=True):
        ticket = tickets[row]
        if ticket is not None:
            assert fold_of.setdefault(ticket, fold) == fold, f"{ticket} is in two folds"
    assert len(set(fold_of.values())) == 4


def test_same_data_and_config_give_the_same_folds(
    db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_GROUP_COLUMN", "ticket")
    assert freeze(data).exit_code == 0
    first = rules_of(db, data).folds_hash
    folds_file = frozen_file(data, "folds.parquet")
    contents = folds_file.read_bytes()

    again = freeze(data)
    assert again.exit_code == 0, again.output
    assert "already frozen with these rules" in again.output
    assert f"Fold hash:  {first}" in again.output

    # From scratch: a new database row and new files.
    with db.begin() as connection:
        connection.execute(text("DELETE FROM evaluation_rules"))
    shutil.rmtree(data.parent / "evaluation")
    assert freeze(data).exit_code == 0
    assert rules_of(db, data).folds_hash == first
    assert folds_file.read_bytes() == contents

    monkeypatch.setenv("MLTEAM_N_FOLDS", "4")
    changed = freeze(data)
    assert changed.exit_code == 1
    assert "already frozen with other rules: 5 folds, grouped by ticket, 5 seeds" in changed.output
    monkeypatch.setenv("MLTEAM_N_FOLDS", "5")
    monkeypatch.setenv("MLTEAM_N_SEEDS", "3")
    assert "other rules" in freeze(data).output
    assert rules_of(db, data).folds_hash == first
    assert folds_file.read_bytes() == contents


def test_changed_fold_manifest_is_refused(db: Engine, runs_root: Path, data: Path) -> None:
    assert freeze(data).exit_code == 0
    folds_file = frozen_file(data, "folds.parquet")
    table = pq.read_table(folds_file)
    pq.write_table(
        table.set_column(1, "fold", pa.array(table.column("fold").to_pylist()[::-1])), folds_file
    )

    with pytest.raises(FrozenDataError, match="fold manifest has changed"):
        development_folds(data.parent / "evaluation", rules_of(db, data))
    assert "fold manifest has changed" in freeze(data).output


def test_data_frozen_before_folds_gets_them_by_freezing_again(
    db: Engine, runs_root: Path, data: Path
) -> None:
    assert freeze(data).exit_code == 0
    rules = rules_of(db, data)
    folds_file = frozen_file(data, "folds.parquet")
    original = folds_file.read_bytes()
    folds_file.unlink()
    with db.begin() as connection:
        connection.execute(
            text("UPDATE evaluation_rules SET n_folds = NULL, n_seeds = NULL, folds_hash = NULL")
        )
    with pytest.raises(FrozenDataError, match="Repeat its mlteam freeze command"):
        development_folds(data.parent / "evaluation", rules_of(db, data))

    result = freeze(data)

    assert result.exit_code == 0, result.output
    assert "Fold sizes: 8, 8, 8, 8, 8" in result.output
    after = rules_of(db, data)
    assert (after.folds_hash, after.manifest_hash, after.test_hash) == (
        rules.folds_hash,
        rules.manifest_hash,
        rules.test_hash,
    )
    assert folds_file.read_bytes() == original


@pytest.mark.parametrize(
    ("folds", "group", "reason"),
    [
        ("5", "nope", "no group column nope"),
        ("5", "survived", "group column cannot be the target"),
        ("30", "ticket", "need at least 30 groups"),
        ("41", "", "need at least 41 development rows"),
    ],
)
def test_unsuitable_folds_are_refused(
    db: Engine,
    runs_root: Path,
    data: Path,
    monkeypatch: pytest.MonkeyPatch,
    folds: str,
    group: str,
    reason: str,
) -> None:
    monkeypatch.setenv("MLTEAM_N_FOLDS", folds)
    monkeypatch.setenv("MLTEAM_GROUP_COLUMN", group)

    result = freeze(data)

    assert result.exit_code == 1
    assert reason in result.output
    with db.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM evaluation_rules")).scalar() == 0
