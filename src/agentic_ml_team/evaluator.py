"""Evaluator: runs model packages itself and scores them.

- A model package is a Docker image with a ``predict`` command on its path, run as
  ``predict --input <parquet> --output <parquet>``. The local backend runs a plain folder the
  same way; see ``local``.
- The input holds the features and a ``mlteam_row_id`` column, never the target. The output
  must hold exactly ``mlteam_row_id`` and ``prediction``, with one row per input row in any
  order.
- For cross-validation, ``predict`` also gets ``--artifacts <folder>``, read-only: what training on
  one fold and seed left. It then uses that model and writes ``probability_<class>`` for each class
  in place of ``prediction`` (contract v2, ADR 0004).
- The evaluator sandbox has no network access. The local backend has no sandbox.
- Encoder packages, for retrieval, have a contract of their own; see ``encoders``.
- Every run is scored on validation; the sealed test set is opened once, after approval.
"""

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.metrics import METRICS, ROW_LOSSES, MetricError, mean_score
from agentic_ml_team.packages import resolve_package
from agentic_ml_team.store import Outcome
from agentic_ml_team.untrusted import is_plain_file
from agentic_ml_team.worker import Job, JobState, Limits, Worker, run_job

ROW_ID = "mlteam_row_id"
PREDICTION = "prediction"
PROBABILITY = "probability_"

# In place of a fold's artifacts: the model in the package itself, whose folder ``predict`` runs in.
OWN_MODEL = Path(".")

# How far from 1 a row's probabilities may add up, for models that work in 32-bit numbers.
_SUM_TOLERANCE = 1e-4

# The class 1 of a target of whole numbers, fractions or booleans, as text.
_ONE = ("1", "1.0", "True")

T = TypeVar("T")


class EvaluationError(MlteamError):
    """A model package could not be scored. ``log`` is all its job wrote, if that is why."""

    def __init__(self, message: object, log: str = "") -> None:
        super().__init__(message)
        self.log = log


class ScoringJobLost(EvaluationError):
    """The scoring job disappeared, which says nothing about the package."""


class InvalidPackage(EvaluationError):
    """What the package wrote breaks its contract, so the package is to blame."""


def cause_of(error: EvaluationError) -> Outcome:
    """How an experiment or a fit ends whose package could not be scored."""
    if isinstance(error, ScoringJobLost):
        return Outcome.INFRASTRUCTURE_FAILED
    if isinstance(error, InvalidPackage):
        return Outcome.INVALID_PACKAGE
    # Nothing checks yet whether the package or the evaluator is to blame for the rest.
    return Outcome.UNDETERMINED


def run_package(worker: Worker, job: Job) -> None:
    """Run a job of a model package to its end, and raise if it failed."""
    status, logs = run_job(worker, job)
    if status.state is JobState.FAILED:
        details = logs.strip()[-2000:]
        if status.lost:
            raise ScoringJobLost(status.reason)
        raise EvaluationError(f"the model package {status.reason}\n{details}".strip(), logs)


@dataclass(frozen=True)
class Measured:
    """A score, with the loss of each row if the metric has that."""

    value: float
    losses: np.ndarray | None = None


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
        shuffled, order = self._predict(package, table, rows, target, None, read_predictions)
        predictions = shuffled.take(pa.array(order))
        labels = table.column(target).take(pa.array(rows))
        try:
            return METRICS[metric].score(labels, predictions)
        except MetricError as error:
            raise EvaluationError(f"the predictions cannot be scored: {error}") from error

    def probabilities(
        self,
        package: str,
        artifacts: Path,
        table: pa.Table,
        rows: np.ndarray,
        target: str,
        classes: list[str],
    ) -> np.ndarray:
        """Run the package with one fold's artifacts on the given rows. Returns a row for each of
        them, in their order, with the probability of each class. With ``OWN_MODEL`` it uses the
        model in the package.
        """

        def read(path: Path, count: int) -> np.ndarray:
            return read_probabilities(path, count, classes)

        shuffled, order = self._predict(package, table, rows, target, artifacts, read)
        in_order: np.ndarray = shuffled[order]
        return in_order

    def score_classes(
        self,
        package: str,
        table: pa.Table,
        rows: np.ndarray,
        target: str,
        metric: str,
        classes: list[str],
    ) -> dict[str, Measured]:
        """Score the package's own model by the probabilities it gives: the way that
        cross-validation ran the same code. ``classes`` are the target's, as text. Returns the score
        in ``metric`` first, and then those that have a loss for each row, all of one prediction.
        """
        found = self.probabilities(package, OWN_MODEL, table, rows, target, classes)
        labels = table.column(target).take(pa.array(rows))
        value = self._score_classes(found, labels, metric, classes)
        # A class that no development row has: the model gives it no chance.
        named = [str(label) for label in labels.to_pylist()]
        every = [*classes, *sorted(set(named) - set(classes))]
        found = np.pad(found, ((0, 0), (0, len(every) - len(classes))))
        truth = np.array([every.index(name) for name in named])
        losses = {name: loss(found, truth) for name, loss in ROW_LOSSES.items()}
        others = {name: Measured(mean_score(name, rows), rows) for name, rows in losses.items()}
        return {metric: Measured(value, losses.get(metric))} | {
            name: measured for name, measured in others.items() if name != metric
        }

    def _score_classes(
        self, found: np.ndarray, labels: pa.ChunkedArray, metric: str, classes: list[str]
    ) -> float:
        rule = METRICS[metric]
        if rule.binary:  # It ranks rows, so it needs the probability of the class 1.
            ones = [index for index, name in enumerate(classes) if name in _ONE]
            if len(ones) != 1:
                raise EvaluationError(f"{metric} needs a target with a class 1")
            predictions = pa.chunked_array([found[:, ones[0]]])
        else:
            # As text on both sides: these metrics only ask whether two classes are the same.
            labels = pa.chunked_array([pa.array([str(label) for label in labels.to_pylist()])])
            predictions = pa.chunked_array(
                [pa.array([classes[index] for index in found.argmax(axis=1)])]
            )
        try:
            return rule.score(labels, predictions)
        except MetricError as error:
            raise EvaluationError(f"the predictions cannot be scored: {error}") from error

    def _predict(
        self,
        package: str,
        table: pa.Table,
        rows: np.ndarray,
        target: str,
        artifacts: Path | None,
        read: Callable[[Path, int], T],
    ) -> tuple[T, np.ndarray]:
        """The package's predictions for the rows, shuffled, and the order that undoes that."""
        # A new, unpredictable shuffle each time. If the order could be worked out, a package
        # could read labels from it when the data is sorted by target.
        shuffle = np.random.default_rng().permutation(len(rows))
        # Take the rows first: a table without columns, when all there is is the target, has none.
        features = table.take(pa.array(rows[shuffle])).drop_columns([target])
        features = features.append_column(ROW_ID, pa.array(range(features.num_rows), pa.int64()))

        self._work_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="scoring-", dir=self._work_dir, ignore_cleanup_errors=True
        ) as folder:
            source, output = Path(folder) / "input.parquet", Path(folder) / "output"
            pq.write_table(features, source)
            self._run(package, source, output, artifacts)
            predictions = read(output / "predictions.parquet", features.num_rows)
        # Scores use the data's order, so that the shuffle cannot change how they are rounded.
        return predictions, np.argsort(shuffle)

    def _run(self, package: str, source: Path, output: Path, artifacts: Path | None) -> None:
        paths = {"--input": "/data/input.parquet", "--output": "/output/predictions.parquet"}
        mounted = None if artifacts == OWN_MODEL else artifacts
        if artifacts is not None:
            paths["--artifacts"] = "." if mounted is None else "/package"
        command = ("predict", *(part for option in paths.items() for part in option))
        name = f"mlteam-evaluation-{uuid4()}"
        job = Job(name, package, command, source, output, self._limits, package=mounted)
        run_package(self._worker, job)


def read_predictions(path: Path, rows: int) -> pa.ChunkedArray:
    """Read predictions in row ID order, refusing anything but one per input row."""
    return _read(path, rows, [PREDICTION]).column(PREDICTION)


def read_probabilities(path: Path, rows: int, classes: list[str]) -> np.ndarray:
    """Read the probability of each class, a row for each row ID in order, refusing what is
    missing, not finite, out of range or does not add up to 1.
    """
    names = [f"{PROBABILITY}{name}" for name in classes]
    table = _read(path, rows, names)
    for name in names:
        column = table.column(name)
        if not pa.types.is_floating(column.type) or column.null_count:
            raise EvaluationError(f"{name} must hold a probability for every row")
    values = np.column_stack([table.column(name).to_numpy() for name in names]).astype(np.float64)
    if not np.isfinite(values).all():
        raise EvaluationError("the probabilities contain values that are not finite numbers")
    if (values < 0).any() or (values > 1).any():
        raise EvaluationError("the probabilities must be from 0 to 1")
    if (np.abs(values.sum(axis=1) - 1) > _SUM_TOLERANCE).any():
        raise EvaluationError("each row's probabilities must add up to 1")
    return values


def _read(path: Path, rows: int, expected: list[str]) -> pa.Table:
    """The table a package wrote, in row ID order."""
    if not is_plain_file(path):
        raise EvaluationError("the model package wrote no predictions file")
    try:
        with pq.ParquetFile(path) as file:
            columns = sorted(file.schema_arrow.names)
            if columns != sorted([ROW_ID, *expected]):
                wanted = f"{', '.join([ROW_ID, *expected[:-1]])} and {expected[-1]}"
                raise EvaluationError(f"predictions must have the columns {wanted}, not {columns}")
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
    return table.take(order)
