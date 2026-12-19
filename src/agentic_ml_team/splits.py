"""Split manifests: which rows are for training, validation and testing."""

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


def write_training_rows(path: Path, table: pa.Table, manifest: pa.ChunkedArray) -> str:
    """Write the training rows, in the data's order, and return the file's hash."""
    pq.write_table(table.take(pa.array(rows_in(manifest, Split.TRAIN))), path)
    return hash_file(path)
