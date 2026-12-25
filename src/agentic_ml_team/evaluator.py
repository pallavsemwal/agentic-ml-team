"""Evaluator: runs model packages itself and scores them.

- A model package is a Docker image with a ``predict`` command on its path, run as
  ``predict --input <parquet> --output <parquet>``. The local backend runs a plain folder the
  same way; see ``local``.
- The input holds the features and a ``mlteam_row_id`` column, never the target. The output
  must hold exactly ``mlteam_row_id`` and ``prediction``, with one row per input row in any
  order.
- The evaluator sandbox has no network access. The local backend has no sandbox.
- Every run is scored on validation; the sealed test set is scored once, after approval.
"""

import tempfile
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.metrics import METRICS, MetricError
from agentic_ml_team.packages import resolve_package
from agentic_ml_team.untrusted import is_plain_file
from agentic_ml_team.worker import Job, JobState, Limits, Worker, run_job

ROW_ID = "mlteam_row_id"
PREDICTION = "prediction"


class EvaluationError(MlteamError):
    """A model package could not be scored."""


class ScoringJobLost(EvaluationError):
    """The scoring job disappeared, which says nothing about the package."""


class Evaluator:
    def __init__(
        self,
        worker: Worker,
        work_dir: Path,
        limits: Limits,
        resolve: Callable[[str], str] = resolve_package,
    ) -> None:
        """``resolve`` returns the ID of a model package, and refuses one that is not there."""
        self._worker = worker
        self._work_dir = work_dir
        self._limits = limits
        self.resolve = resolve

    def score(
        self, package: str, table: pa.Table, rows: np.ndarray, target: str, metric: str
    ) -> float:
        """Run the package on the given rows and score its predictions."""
        # A new, unpredictable shuffle each time. If the order could be worked out, a package
        # could read labels from it when the data is sorted by target.
        shuffle = np.random.default_rng().permutation(len(rows))
        held_out = table.take(pa.array(rows[shuffle]))
        features = held_out.drop_columns([target])
        features = features.append_column(ROW_ID, pa.array(range(features.num_rows), pa.int64()))

        self._work_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="scoring-", dir=self._work_dir, ignore_cleanup_errors=True
        ) as folder:
            source, output = Path(folder) / "input.parquet", Path(folder) / "output"
            pq.write_table(features, source)
            self._run(package, source, output)
            predictions = read_predictions(output / "predictions.parquet", features.num_rows)
        # Score in the data's order, so that the shuffle cannot change how the score is rounded.
        unshuffle = pa.array(np.argsort(shuffle))
        labels = held_out.column(target).take(unshuffle)
        try:
            return METRICS[metric].score(labels, predictions.take(unshuffle))
        except MetricError as error:
            raise EvaluationError(f"the predictions cannot be scored: {error}") from error

    def _run(self, package: str, source: Path, output: Path) -> None:
        paths = {"--input": "/data/input.parquet", "--output": "/output/predictions.parquet"}
        command = ("predict", *(part for option in paths.items() for part in option))
        name = f"mlteam-evaluation-{uuid4()}"
        job = Job(name, package, command, source, output, self._limits)
        status, logs = run_job(self._worker, job)
        if status.state is JobState.FAILED:
            details = logs.strip()[-2000:]
            if status.lost:
                raise ScoringJobLost(status.reason)
            raise EvaluationError(f"the model package {status.reason}\n{details}".strip())


def read_predictions(path: Path, rows: int) -> pa.ChunkedArray:
    """Read predictions in row ID order, refusing anything but one per input row."""
    if not is_plain_file(path):
        raise EvaluationError("the model package wrote no predictions file")
    try:
        with pq.ParquetFile(path) as file:
            columns = sorted(file.schema_arrow.names)
            if columns != sorted([ROW_ID, PREDICTION]):
                raise EvaluationError(
                    f"predictions must have the columns {ROW_ID} and {PREDICTION}, not {columns}"
                )
            if file.metadata.num_rows != rows:
                raise EvaluationError(f"expected {rows} predictions, got {file.metadata.num_rows}")
            table = file.read()
    except (pa.ArrowException, OSError) as error:
        raise EvaluationError("the predictions file is not valid Parquet") from error

    ids = table.column(ROW_ID)
    if not pa.types.is_integer(ids.type) or ids.null_count:
        raise EvaluationError(f"{ROW_ID} must hold the row IDs from the input")
    order = pc.sort_indices(ids)
    if ids.take(order).to_pylist() != list(range(rows)):
        raise EvaluationError("predictions do not match the input rows: row IDs differ or repeat")
    return table.column(PREDICTION).take(order)
