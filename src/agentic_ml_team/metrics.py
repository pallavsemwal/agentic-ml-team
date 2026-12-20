"""Metric registry: how each metric is computed and which direction is better."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pyarrow as pa
import pyarrow.types as pt
from sklearn import metrics as sk


class MetricError(ValueError):
    """The labels or predictions do not suit the metric."""


class Direction(StrEnum):
    HIGHER = "higher"
    LOWER = "lower"


@dataclass(frozen=True)
class Metric:
    direction: Direction
    compute: Callable[[np.ndarray, np.ndarray], float]
    numeric: bool = True
    binary: bool = False

    def score(self, labels: pa.ChunkedArray, predictions: pa.ChunkedArray) -> float:
        truth, predicted = _as_numpy(labels, "labels"), _as_numpy(predictions, "predictions")
        if truth.dtype != predicted.dtype:
            raise MetricError("predictions and labels must both be numbers or both be text")
        if self.numeric and truth.dtype == object:
            raise MetricError("this metric needs a numeric target")
        if self.binary and set(np.unique(truth)) != {0.0, 1.0}:
            raise MetricError("this metric needs a target with both 0 and 1, and nothing else")
        try:
            value = float(self.compute(truth, predicted))
        except ValueError as error:  # For example, fractions given to a metric for classes.
            raise MetricError(str(error)) from error
        if not math.isfinite(value):
            raise MetricError("the score is not a finite number")
        return value


def _as_numpy(values: pa.ChunkedArray, what: str) -> np.ndarray:
    """Numbers and booleans become floats; text stays text."""
    if values.null_count:
        raise MetricError(f"{what} contain missing values")
    kind = values.type
    if pt.is_boolean(kind) or pt.is_integer(kind) or pt.is_floating(kind):
        numbers = np.array(values.to_pylist(), dtype=np.float64)
        if not np.isfinite(numbers).all():
            raise MetricError(f"{what} contain values that are not finite numbers")
        return numbers
    if pt.is_string(kind) or pt.is_large_string(kind):
        return np.array(values.to_pylist(), dtype=object)
    raise MetricError(f"{what} must be numbers or text, not {kind}")


def _f1_macro(truth: np.ndarray, predicted: np.ndarray) -> float:
    return float(sk.f1_score(truth, predicted, average="macro", zero_division=0))


METRICS = {
    "accuracy": Metric(Direction.HIGHER, sk.accuracy_score, numeric=False),
    "f1_macro": Metric(Direction.HIGHER, _f1_macro, numeric=False),
    "roc_auc": Metric(Direction.HIGHER, sk.roc_auc_score, binary=True),
    "mae": Metric(Direction.LOWER, sk.mean_absolute_error),
    "rmse": Metric(Direction.LOWER, sk.root_mean_squared_error),
}
