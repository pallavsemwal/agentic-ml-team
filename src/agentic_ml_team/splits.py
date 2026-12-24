"""Split manifests: which rows are for training, validation and testing."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.run_key import hash_file


class SplitError(MlteamError):
    """The data cannot be split, or the split manifest cannot be trusted."""


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


_MIN_ROWS = 10


def read_table(data: Path) -> pa.Table:
    """Read a dataset made of one CSV or Parquet file."""
    if data.suffix.lower() == ".parquet":
        return _without_hidden_values(pq.read_table(data))
    if data.suffix.lower() == ".csv":
        try:
            return pa.Table.from_pandas(
                pd.read_csv(data, low_memory=False), preserve_index=False
            ).replace_schema_metadata(None)
        except (pa.ArrowInvalid, pa.ArrowTypeError) as error:
            raise SplitError(f"a column of {data.name} mixes types: {error}") from error
    raise SplitError("only a single .csv or .parquet file can be evaluated so far")


def _without_hidden_values(table: pa.Table) -> pa.Table:
    """Drop what would still describe the whole dataset after selecting some of its rows.

    A categorical column lists every category, even those only other rows have.
    """
    fields = [
        pa.field(f.name, f.type.value_type if pa.types.is_dictionary(f.type) else f.type)
        for f in table.schema
    ]
    return table.cast(pa.schema(fields))


def write_manifest(path: Path, rows: int, seed: int) -> str:
    """Assign rows at random, 60% train, 20% validation, 20% test, and return the hash."""
    if rows < _MIN_ROWS:
        raise SplitError(f"the data needs at least {_MIN_ROWS} rows")
    held_out = round(rows * 0.2)
    splits = np.full(rows, Split.TRAIN.value, dtype=object)
    order = np.random.default_rng(seed).permutation(rows)
    splits[order[:held_out]] = Split.TEST.value
    splits[order[held_out : 2 * held_out]] = Split.VALIDATION.value

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"split": pa.array(splits, pa.string())}), path)
    return hash_file(path)


def load_manifest(path: Path, expected_hash: str) -> pa.ChunkedArray:
    """Return the split of each row, in the data's row order."""
    if not path.is_file():
        raise SplitError(f"the split manifest is missing: {path}")
    if hash_file(path) != expected_hash:
        raise SplitError("the split manifest has changed since it was frozen")
    return pq.read_table(path).column("split")


def rows_in(manifest: pa.ChunkedArray, split: Split) -> np.ndarray:
    return np.flatnonzero(np.array(manifest.to_pylist(), dtype=object) == split.value)


def write_rows(path: Path, table: pa.Table, manifest: pa.ChunkedArray, split: Split) -> str:
    """Write one split's rows, in the data's order, and return the file's hash."""
    pq.write_table(table.take(pa.array(rows_in(manifest, split))), path)
    return hash_file(path)


@dataclass(frozen=True)
class Folds:
    """The cross-validation fold of each development row: every row outside the test set."""

    rows: np.ndarray  # Row numbers in the data, in increasing order.
    fold: np.ndarray  # The fold of each of those rows, from 0.

    def sizes(self) -> list[int]:
        return np.bincount(self.fold, minlength=int(self.fold.max()) + 1).tolist()

    def rows_in(self, fold: int) -> np.ndarray:
        return np.compress(self.fold == fold, self.rows)


def development_rows(manifest: pa.ChunkedArray) -> np.ndarray:
    return np.flatnonzero(np.array(manifest.to_pylist(), dtype=object) != Split.TEST.value)


def assign_folds(
    rows: np.ndarray, n_folds: int, seed: int, groups: pa.ChunkedArray | None = None
) -> np.ndarray:
    """Return a fold for each of the given rows. The same inputs always give the same folds.

    ``groups`` holds a value for each of those rows. Rows that share one stay in one fold, and a
    row with no value is a group of its own. Without groups, folds are plain k-fold, with sizes
    that differ by at most one.
    """
    # Its own random stream, so the folds do not depend on how the test rows were drawn.
    rng = np.random.default_rng((seed, 1))
    if groups is None:
        if len(rows) < n_folds:
            raise SplitError(f"{n_folds} folds need at least {n_folds} development rows")
        fold = np.empty(len(rows), dtype=np.int64)
        fold[rng.permutation(len(rows))] = np.arange(len(rows)) % n_folds
        return fold

    codes, _ = pd.factorize(groups.to_pandas(), use_na_sentinel=True)
    missing = codes < 0
    codes[missing] = codes.max(initial=-1) + 1 + np.arange(missing.sum())
    counts = np.bincount(codes)
    if len(counts) < n_folds:
        raise SplitError(
            f"{n_folds} folds need at least {n_folds} groups; the development rows have "
            f"{len(counts)}"
        )
    # Largest groups first, each to the fold with fewest rows so far. Groups of equal size come
    # in a random order, and ties between folds go to the lowest fold.
    order = rng.permutation(len(counts))
    order = order[np.argsort(-counts[order], kind="stable")]
    group_fold = np.empty(len(counts), dtype=np.int64)
    sizes = np.zeros(n_folds, dtype=np.int64)
    for group in order:
        smallest = int(np.argmin(sizes))
        group_fold[group] = smallest
        sizes[smallest] += counts[group]
    by_row: np.ndarray = group_fold[codes]
    return by_row


def write_folds(path: Path, rows: np.ndarray, fold: np.ndarray) -> str:
    """Write the fold manifest and return its hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({"row": pa.array(rows, pa.int64()), "fold": pa.array(fold, pa.int64())})
    pq.write_table(table, path)
    return hash_file(path)


def load_folds(path: Path, expected_hash: str) -> Folds:
    if not path.is_file():
        raise SplitError(f"the fold manifest is missing: {path}")
    if hash_file(path) != expected_hash:
        raise SplitError("the fold manifest has changed since it was frozen")
    table = pq.read_table(path)
    return Folds(table.column("row").to_numpy(), table.column("fold").to_numpy())
