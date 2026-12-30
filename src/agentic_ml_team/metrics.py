"""Metric registry: how each metric is computed and which direction is better.

``METRICS`` are those that data can be frozen with: a score from labels and predictions.
``PLUGINS`` are those that the gate can use: a loss for each row, query or fold.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.types as pt
from sklearn import metrics as sk

from agentic_ml_team.retrieval_metrics import ndcg_at_10_losses, recall_at_100_losses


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


# Keeps the log loss of a sure but wrong prediction finite (about 34.5), as scikit-learn did.
_SMALLEST = 1e-15


def _log_loss(probabilities: np.ndarray, truth: np.ndarray) -> np.ndarray:
    given = probabilities[np.arange(len(truth)), truth]
    losses: np.ndarray = -np.log(np.clip(given, _SMALLEST, 1))
    return losses


def _brier(probabilities: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """With two classes, the squared error of one of them, as is usual; with more, the sum."""
    actual = np.eye(probabilities.shape[1])[truth]
    total: np.ndarray = ((probabilities - actual) ** 2).sum(axis=1)
    return total / 2 if probabilities.shape[1] == 2 else total


def _wrong(probabilities: np.ndarray, truth: np.ndarray) -> np.ndarray:
    wrong: np.ndarray = probabilities.argmax(axis=1) != truth
    return wrong.astype(np.float64)


class Unit(StrEnum):
    """What a plugin gives one loss for. The gate pairs two experiments on it."""

    ROW = "row"
    QUERY = "query"
    FOLD = "fold"  # The metric is no mean over rows or queries, such as F1.


@dataclass(frozen=True)
class MetricPlugin:
    """A score that the gate can use, as the primary metric or as a guard.

    ``losses`` takes what a package gave and the hidden labels, both in the form that the unit's
    evaluator has them, and returns a loss for each unit. Lower is better for every loss, whatever
    the direction of the score, so the gate's arithmetic is the same for all. The score is the
    mean loss, or 1 minus it for a metric where higher is better, whose best score must be 1.
    So a limit in units of the score is one in units of the loss.
    """

    name: str
    direction: Direction
    unit: Unit
    losses: Callable[[Any, Any], np.ndarray]

    def score(self, losses: np.ndarray) -> float:
        """The score that goes with these losses."""
        mean = float(losses.mean())
        return 1 - mean if self.direction == Direction.HIGHER else mean


PLUGINS: dict[str, MetricPlugin] = {}


def register(plugin: MetricPlugin) -> MetricPlugin:
    if plugin.name in PLUGINS:
        raise ValueError(f"a metric named {plugin.name} is already registered")
    PLUGINS[plugin.name] = plugin
    return plugin


def _f1(probabilities: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """1 minus the F1 of the second of two classes, over all the rows given: one number."""
    if probabilities.shape[1] != 2:
        raise MetricError("F1 needs a target with two classes")
    predicted = probabilities.argmax(axis=1)
    return np.array([1 - float(sk.f1_score(truth, predicted, pos_label=1, zero_division=0))])


def losses_by(unit: Unit) -> dict[str, Callable[[Any, Any], np.ndarray]]:
    """The loss of each plugin for this unit, by its name."""
    return {name: plugin.losses for name, plugin in PLUGINS.items() if plugin.unit == unit}


# From the probability of each class, a line per row, and the index of each row's true class.
# Accuracy's loss is 1 for a wrong prediction and 0 for a right one.
register(MetricPlugin("log_loss", Direction.LOWER, Unit.ROW, _log_loss))
register(MetricPlugin("brier", Direction.LOWER, Unit.ROW, _brier))
register(MetricPlugin("accuracy", Direction.HIGHER, Unit.ROW, _wrong))
ROW_LOSSES = losses_by(Unit.ROW)

# One loss for all the rows of a fold: it is no mean over them.
register(MetricPlugin("f1", Direction.HIGHER, Unit.FOLD, _f1))

# From each query's ranked passages and its relevance labels.
register(MetricPlugin("ndcg_at_10", Direction.HIGHER, Unit.QUERY, ndcg_at_10_losses))
register(MetricPlugin("recall_at_100", Direction.HIGHER, Unit.QUERY, recall_at_100_losses))


def is_of_queries(metric: str) -> bool:
    """Whether a metric scores retrieval: a loss for each query."""
    return metric in PLUGINS and PLUGINS[metric].unit == Unit.QUERY


# How people write each plugin's name.
LABELS = {
    "log_loss": "log loss",
    "brier": "Brier",
    "accuracy": "accuracy",
    "f1": "F1",
    "ndcg_at_10": "nDCG@10",
    "recall_at_100": "recall@100",
}


def mean_score(metric: str, losses: np.ndarray) -> float:
    """The score that goes with these losses of a plugin."""
    return PLUGINS[metric].score(losses)


METRICS = {
    "accuracy": Metric(Direction.HIGHER, sk.accuracy_score, numeric=False),
    "f1_macro": Metric(Direction.HIGHER, _f1_macro, numeric=False),
    "roc_auc": Metric(Direction.HIGHER, sk.roc_auc_score, binary=True),
    "mae": Metric(Direction.LOWER, sk.mean_absolute_error),
    "rmse": Metric(Direction.LOWER, sk.root_mean_squared_error),
}


def direction(metric: str) -> Direction:
    """Of a metric for freezing data, or of a plugin."""
    return METRICS[metric].direction if metric in METRICS else PLUGINS[metric].direction
