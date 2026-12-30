"""Diagnostics: scripts that find where a champion fails, and report it in aggregates only.

They work on out-of-fold predictions: every development row, predicted once per seed by a model
that did not train on it. The sealed test rows take no part. There are three kinds of finding:

- ``weak_slice``: rows that share a feature value, a range or a missing value, or two of these,
  have a higher loss than the other rows.
- ``miscalibrated``: in a slice, or where the model predicts a certain range of probabilities, the
  predicted probability is off from what happened.
- ``class_errors``: the rows of one true class have a higher loss than the others.

Many slices are tried on the same rows, so some look bad by luck. A finding must stand out from the
noise of rows and seeds by ``z``, which allows for the number of tests (Bonferroni). It is still
only a lead: what comes of it is judged by the acceptance rule.

**Privacy (planning doc 9.2).** Agents may read a ``Report``. It names no rows, and describes no
group smaller than ``min_rows``, nor any that could be worked out from the reported ones by adding
and subtracting them (``_leaves_small_group``). Values of a column, and the target's classes, are
named only if that many rows have them. With two classes, a slice's calibration is reported only if
it has that many rows of each: a gap tells how many there are.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations, pairwise
from pathlib import Path
from statistics import NormalDist
from typing import Literal
from uuid import UUID

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.types as pt
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentic_ml_team import proposals
from agentic_ml_team.cross_validation import loss_table
from agentic_ml_team.frozen import require_rules
from agentic_ml_team.metrics import ROW_LOSSES, Unit, losses_by
from agentic_ml_team.run_key import hash_data
from agentic_ml_team.scoring import ScoringError
from agentic_ml_team.spec import Strict
from agentic_ml_team.splits import read_table
from agentic_ml_team.store import Champion, FoldPrediction, JobSplit, LogicalJob, Result, Run

# No setting can allow smaller groups than this: the boundary is fixed in code.
SMALLEST_GROUP = 10

# Longer values, such as text that many rows share, are cut in a slice's name.
_LONGEST_VALUE = 60

# Where losses do not vary at all, there is no noise to measure a difference by. This stands in, so
# that a real difference still counts and a negligible one does not.
_SMALLEST_SE = 1e-3

Kind = Literal["weak_slice", "miscalibrated", "class_errors"]


@dataclass(frozen=True)
class Options:
    """The scripts' thresholds, all from the settings (``MLTEAM_DIAGNOSE_*``)."""

    metric: str = "log_loss"
    min_rows: int = 30
    alpha: float = 0.05
    bins: int = 4
    max_values: int = 10
    combine: int = 2
    max_tests: int = 20_000
    max_overlap: float = 0.5
    max_findings: int = 5

    def __post_init__(self) -> None:
        if self.min_rows < SMALLEST_GROUP:
            raise ValueError(f"min_rows must be at least {SMALLEST_GROUP}")
        known = {**ROW_LOSSES, **losses_by(Unit.QUERY)}  # Queries: see ``query_diagnostics``.
        if self.metric not in known:
            raise ScoringError(f"there is no per-row {self.metric}: use {', '.join(known)}")


@dataclass(frozen=True)
class Predictions:
    """A champion's out-of-fold predictions. Holds rows and labels: never give it to an agent."""

    classes: list[str]
    truth: np.ndarray  # For each row, the index of its class.
    probabilities: np.ndarray  # By row, seed and class.
    losses: dict[str, np.ndarray]  # By metric; each by row and seed.


class SliceFinding(Strict):
    """One likely failure, in aggregates. ``elsewhere`` is every other development row."""

    id: str
    kind: Kind
    where: str
    columns: list[str]  # The features that define it. Empty if none do.
    rows: int
    share_of_rows: float
    share_of_loss: float
    loss: float
    loss_elsewhere: float
    error_rate: float
    error_rate_elsewhere: float
    # What the error rate would be if the model's own probabilities were right. Close to
    # error_rate: these rows are hard, and the model knows it.
    expected_error_rate: float
    # Predicted minus actual, of what ``Report.gap_of`` names. Above 0: predicted too high. None
    # for class_errors, as rows picked by what happened are never predicted right on average, and
    # where one of two classes has too few rows.
    calibration_gap: float | None
    z: float  # How many standard errors it stands out by.


class Report(Strict):
    """What the scripts found. Safe for agents."""

    metric: str
    rows: int
    seeds: int
    loss: float
    error_rate: float
    expected_error_rate: float
    gap_of: str
    tests: int
    z_needed: float
    min_rows: int
    findings: list[SliceFinding]
    # Features that no script could slice, for example because every value is rare.
    not_covered: list[str]
    notes: list[str]


@dataclass(frozen=True)
class _Slice:
    where: str
    columns: tuple[str, ...]
    by: tuple[str, ...]  # What divides the rows: slices with the same ``by`` never overlap.
    mask: np.ndarray


@dataclass(frozen=True)
class _Candidate:
    kind: Kind
    slice: _Slice
    z: float


def diagnose(features: pa.Table, predictions: Predictions, options: Options) -> Report:
    """Find the slices that stand out most. ``features`` has the predictions' rows, in order."""
    losses = predictions.losses[options.metric]
    rows, seeds = losses.shape
    if features.num_rows != rows:
        raise ValueError("the features and the predictions have different rows")
    predicted, actual, gap_of = _calibration(predictions, options)
    gaps = predicted - actual

    singles: list[_Slice] = []
    not_covered = []
    for name in features.column_names:
        found = _by_column(name, features.column(name), options)
        kept = [s for s in found if _large(s.mask, options)]
        singles += kept
        if not kept:
            not_covered.append(name)
    bands = _by_number(gap_of, predicted.mean(axis=1), options)
    bands = [_Slice(b.where, (), b.by, b.mask) for b in bands if _large(b.mask, options)]
    classes = [
        _Slice(f"true class = {_text(name)}", (), ("true class",), predictions.truth == index)
        for index, name in enumerate(predictions.classes)
    ]
    classes = [c for c in classes if _large(c.mask, options)]

    notes = []
    slices, fixed = list(singles), len(bands) + len(classes)
    if options.combine == 2:
        if 2 * (len(singles) + _count_pairs(singles)) + fixed > options.max_tests:
            notes.append("Pairs of features were not tried: there are too many (max_tests).")
        else:
            slices += [s for s in _pairs(singles) if _large(s.mask, options)]
    # With two classes, a gap gives away how many rows are of each.
    of_class = predictions.truth == 1 if len(predictions.classes) == 2 else None

    def shows_gap(mask: np.ndarray) -> bool:
        if of_class is None:
            return True
        ones = int(of_class[mask].sum())
        return options.min_rows <= ones <= int(mask.sum()) - options.min_rows

    calibrated = [s for s in slices + bands if shows_gap(s.mask)]
    tests = len(slices) + len(classes) + len(calibrated)
    needed = NormalDist().inv_cdf(1 - options.alpha / (2 * tests)) if tests else 0.0
    if seeds == 1:
        notes.append("There is only 1 seed, so seed noise is not allowed for.")

    candidates = [_Candidate("weak_slice", s, _z_loss(losses, s.mask)) for s in slices]
    candidates += [_Candidate("class_errors", s, _z_loss(losses, s.mask)) for s in classes]
    candidates += [
        _Candidate("miscalibrated", s, _z_gap(predicted, gaps, s.mask)) for s in calibrated
    ]
    # A slice with a lower loss than the rest is no failure; a gap is one in either direction.
    standing_out = [
        c for c in candidates if (abs(c.z) if c.kind == "miscalibrated" else c.z) > needed
    ]
    standing_out.sort(key=lambda c: -abs(c.z))
    chosen = _choose(standing_out, rows, options)

    wrong = predictions.losses["accuracy"]
    expected = 1 - predictions.probabilities.max(axis=2)
    total = losses.sum()
    findings = []
    for number, c in enumerate(chosen, 1):
        mask = c.slice.mask
        findings.append(
            SliceFinding(
                id=f"F{number}",
                kind=c.kind,
                where=c.slice.where,
                columns=list(c.slice.columns),
                rows=int(mask.sum()),
                share_of_rows=_rounded(mask.mean()),
                share_of_loss=_rounded(losses[mask].sum() / total if total else 0),
                loss=_rounded(losses[mask].mean()),
                loss_elsewhere=_rounded(losses[~mask].mean()),
                error_rate=_rounded(wrong[mask].mean()),
                error_rate_elsewhere=_rounded(wrong[~mask].mean()),
                expected_error_rate=_rounded(expected[mask].mean()),
                calibration_gap=(
                    None
                    if c.kind == "class_errors" or not shows_gap(mask)
                    else _rounded(gaps[mask].mean())
                ),
                z=round(c.z, 1),
            )
        )
    return Report(
        metric=options.metric,
        rows=rows,
        seeds=seeds,
        loss=_rounded(losses.mean()),
        error_rate=_rounded(wrong.mean()),
        expected_error_rate=_rounded(expected.mean()),
        gap_of=gap_of,
        tests=tests,
        z_needed=round(needed, 2),
        min_rows=options.min_rows,
        findings=findings,
        not_covered=not_covered,
        notes=notes,
    )


def _rounded(value: float) -> float:
    return round(float(value), 4)


def _large(mask: np.ndarray, options: Options) -> bool:
    """Whether both the slice and the rows outside it are enough to describe."""
    size = int(mask.sum())
    return options.min_rows <= size <= len(mask) - options.min_rows


def _calibration(predictions: Predictions, options: Options) -> tuple[np.ndarray, np.ndarray, str]:
    """What is predicted and what happened, by row and seed, and a name for it.

    With two classes it is the probability of the second. With more, it is that of the class the
    model picks, which should be right that often.
    """
    probabilities = predictions.probabilities
    if len(predictions.classes) == 2:
        actual = np.repeat((predictions.truth == 1)[:, None], probabilities.shape[1], axis=1)
        rare = np.bincount(predictions.truth, minlength=2).min() < options.min_rows
        which = "one of the classes" if rare else _text(predictions.classes[1])
        name = f"predicted probability of {which}"
        return probabilities[:, :, 1], actual.astype(float), name
    right = probabilities.argmax(axis=2) == predictions.truth[:, None]
    name = "predicted probability of the class it picks"
    return probabilities.max(axis=2), right.astype(float), name


def _z_loss(losses: np.ndarray, mask: np.ndarray) -> float:
    """How far the slice's mean loss is above that of the other rows, in standard errors.

    The noise is that of ADR 0007, for the difference: over rows, each averaged over its seeds,
    and over seeds.
    """
    inside, outside = losses[mask], losses[~mask]
    by_seed = inside.mean(axis=0) - outside.mean(axis=0)
    variance = sum(part.mean(axis=1).var(ddof=1) / len(part) for part in (inside, outside))
    return _z(by_seed, float(variance))


def _z_gap(predicted: np.ndarray, gaps: np.ndarray, mask: np.ndarray) -> float:
    """How far the slice's mean gap is from 0, in standard errors.

    The row noise is what outcomes would have if the predicted probabilities were right. The
    spread of the gaps themselves would be near 0 where every outcome is the same, by luck.
    """
    p = np.clip(predicted[mask].mean(axis=1), 1e-6, 1 - 1e-6)
    return _z(gaps[mask].mean(axis=0), float((p * (1 - p)).sum() / len(p) ** 2))


def _z(by_seed: np.ndarray, row_variance: float) -> float:
    seeds = len(by_seed)
    seed_variance = float(by_seed.var(ddof=1)) / seeds if seeds > 1 else 0.0
    se = (row_variance + seed_variance) ** 0.5
    return float(by_seed.mean()) / max(se, _SMALLEST_SE)


def _choose(candidates: Sequence[_Candidate], rows: int, options: Options) -> list[_Candidate]:
    """The first candidates that say something new and do not give a small group away."""
    chosen: list[_Candidate] = []
    for candidate in candidates:
        if len(chosen) == options.max_findings:
            break
        mask = candidate.slice.mask
        repeats = any(
            c.kind == candidate.kind
            and (c.slice.mask & mask).sum() / min(c.slice.mask.sum(), mask.sum())
            > options.max_overlap
            for c in chosen
        )
        slices = [c.slice for c in chosen] + [candidate.slice]
        if not repeats and not _leaves_small_group(slices, rows, options.min_rows):
            chosen.append(candidate)
    return chosen


def _leaves_small_group(slices: Sequence[_Slice], rows: int, min_rows: int) -> bool:
    """Whether some region that the slices divide the rows into, by overlapping, is a small one.

    Whatever group adding and subtracting slices can single out is made of such regions, so if none
    is small, no small group can be worked out. The rows in no slice are a region too.
    """
    region = np.zeros(rows, dtype=np.int64)
    for s in slices:
        # Renumbered each time, so that the numbers stay small however many slices there are.
        region = np.unique(2 * region + s.mask, return_inverse=True)[1]
    return bool(np.bincount(region).min() < min_rows)


def _by_column(name: str, column: pa.ChunkedArray, options: Options) -> list[_Slice]:
    """The column's slices, small ones included. None if no script suits its type."""
    kind = column.type
    if pt.is_integer(kind) or pt.is_floating(kind) or pt.is_decimal(kind):
        return _by_number(name, column.cast(pa.float64()).to_numpy(), options)
    if not (pt.is_boolean(kind) or pt.is_string(kind) or pt.is_large_string(kind)):
        return []
    codes, values = pd.factorize(np.array(column.to_pylist(), dtype=object))
    counts = np.bincount(codes + 1, minlength=len(values) + 1)[1:]
    # Rare values are left out here already: a text column can have as many as it has rows.
    common = np.flatnonzero(counts >= options.min_rows)
    slices = [_slice(f"{name} = {_text(str(values[i]))}", name, codes == i) for i in common]
    return [*slices, _slice(f"{name} is missing", name, codes < 0)]


def _by_number(name: str, values: np.ndarray, options: Options) -> list[_Slice]:
    """A slice for each value if they are few, or else for ranges with about as many rows each."""
    missing = np.isnan(values)
    slices = [_slice(f"{name} is missing", name, missing)]
    distinct = np.unique(values[~missing])
    if len(distinct) <= options.max_values:
        for value in distinct:
            shown = int(value) if float(value).is_integer() else float(value)
            slices.append(_slice(f"{name} = {shown}", name, values == value))
        return slices
    # Rounded, and open at both ends, so that no range shows a single row's exact value.
    at = np.linspace(0, 1, options.bins + 1)[1:-1]
    quantiles = np.quantile(values[~missing], at, method="nearest")
    edges = sorted({float(f"{edge:.3g}") for edge in quantiles})
    if not edges:
        return slices
    slices.append(_slice(f"{name} < {edges[0]:g}", name, values < edges[0]))
    for low, high in pairwise(edges):
        inside = (values >= low) & (values < high)
        slices.append(_slice(f"{low:g} <= {name} < {high:g}", name, inside))
    slices.append(_slice(f"{name} >= {edges[-1]:g}", name, values >= edges[-1]))
    return slices


def _slice(where: str, column: str, mask: np.ndarray) -> _Slice:
    return _Slice(where, (column,), (column,), mask)


def _text(value: str) -> str:
    return value if len(value) <= _LONGEST_VALUE else value[: _LONGEST_VALUE - 3] + "..."


def _count_pairs(singles: Sequence[_Slice]) -> int:
    counts = pd.Series([s.by for s in singles]).value_counts().to_numpy()
    return int((counts.sum() ** 2 - (counts**2).sum()) // 2)


def _pairs(singles: Sequence[_Slice]) -> Iterator[_Slice]:
    for a, b in combinations(singles, 2):
        if a.by != b.by:
            where = f"{a.where} and {b.where}"
            yield _Slice(where, a.columns + b.columns, a.by + b.by, a.mask & b.mask)


@dataclass(frozen=True)
class Evidence:
    """What the scripts work from. Holds rows and labels: never give it to an agent."""

    champion: int
    experiment_id: UUID
    features: pa.Table
    predictions: Predictions


def load(session: Session, run: Run, data: Path) -> Evidence:
    """The run's current champion: its predictions from cross-validation, and those rows' data.

    Columns that the champion drops are left out. No model may use them, so a failure that they
    describe would only send proposals after a column that is gone (#121).
    """
    champion = session.scalars(
        select(Champion).where(Champion.run_id == run.id).order_by(Champion.number.desc()).limit(1)
    ).one_or_none()
    if champion is None:
        raise ScoringError("this run has no champion yet: its cross-validation is not finished")
    if hash_data(data) != run.data_hash:
        raise ScoringError("the data is not the version this run used")
    target = require_rules(session, run.data_hash).target
    experiment_id = champion.experiment_id
    dropped = proposals.load_parent(session, run).table.drop_columns
    losses = {}
    for metric in ROW_LOSSES:
        rows, losses[metric] = loss_table(session, experiment_id, metric)
    classes, probabilities = _probabilities(session, experiment_id, rows)
    # Only the predicted rows from here on. Folds have no test rows, so none are among them.
    table = read_table(data).take(pa.array(rows))
    index = {name: i for i, name in enumerate(classes)}
    truth = np.array([index[str(label)] for label in table.column(target).to_pylist()])
    return Evidence(
        champion.number,
        experiment_id,
        table.drop_columns([target, *dropped]),
        Predictions(classes, truth, probabilities, losses),
    )


def _probabilities(
    session: Session, experiment_id: UUID, rows: np.ndarray
) -> tuple[list[str], np.ndarray]:
    """By row (in the order of ``rows``), seed and class. ``loss_table`` checked it is complete."""
    found = session.execute(
        select(LogicalJob.seed, FoldPrediction)
        .join(Result, Result.logical_job_id == LogicalJob.id)
        .join(FoldPrediction, FoldPrediction.result_id == Result.id)
        .where(
            LogicalJob.experiment_id == experiment_id,
            LogicalJob.split == JobSplit.CV,
            Result.authoritative,
        )
    ).all()
    seeds = sorted({seed for seed, _ in found})
    classes = found[0][1].classes
    table = np.full((len(rows), len(seeds), len(classes)), np.nan)
    for seed, part in found:
        if part.classes != classes:
            raise ScoringError("the folds were predicted with different classes")
        table[np.searchsorted(rows, part.rows), seeds.index(seed)] = part.probabilities
    return classes, table
