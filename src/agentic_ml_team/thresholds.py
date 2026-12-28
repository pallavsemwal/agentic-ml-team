"""The smallest gain worth accepting and the guards' limits, from a dataset's own noise (ADR 0007).

Once a baseline is cross-validated, each per-row metric gets a threshold: a multiplier times its
seed noise, how much the score moves when only the seed changes, and at least a small floor. They
are stored with the dataset, once, so that every campaign on it is judged by the same numbers.
``MLTEAM_MIN_GAIN`` and ``MLTEAM_GUARD_HARD_LIMITS`` win over them.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agentic_ml_team.config import Settings
from agentic_ml_team.noise import Noise
from agentic_ml_team.store import DatasetThreshold, Experiment


@dataclass(frozen=True)
class NoiseRule:
    multiplier: float = 3
    floor: float = 0.0005

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(settings.threshold_multiplier, settings.threshold_floor)

    def threshold(self, seed_noise: float) -> float:
        """To 3 digits: the noise is not known better than that."""
        return float(f"{max(self.floor, self.multiplier * seed_noise):.3g}")


def keep(
    session: Session, baseline: Experiment, noise: Mapping[str, Noise], rule: NoiseRule
) -> None:
    """Store the thresholds of the baseline's dataset, unless it has them. With a single seed there
    is no seed noise, and nothing is stored.
    """
    rows = [
        {
            "data_hash": baseline.data_hash,
            "metric": metric,
            "experiment_id": baseline.id,
            "seeds": found.seeds,
            "seed_noise": found.s_seed,
            "multiplier": rule.multiplier,
            "floor": rule.floor,
            "value": rule.threshold(found.s_seed),
        }
        for metric, found in noise.items()
        if found.s_seed is not None
    ]
    if rows:
        session.execute(insert(DatasetThreshold).values(rows).on_conflict_do_nothing())


def stored(session: Session, data_hash: str) -> dict[str, DatasetThreshold]:
    """Those of the dataset, by metric. Empty until one of its baselines was measured."""
    found = session.scalars(
        select(DatasetThreshold)
        .where(DatasetThreshold.data_hash == data_hash)
        .order_by(DatasetThreshold.metric)
    )
    return {row.metric: row for row in found}


def resolve(settings: Settings, measured: Mapping[str, DatasetThreshold]) -> Settings:
    """The settings with what they leave open filled in from the dataset's thresholds."""
    min_gain = settings.min_gain
    if min_gain is None and settings.primary_metric in measured:
        min_gain = measured[settings.primary_metric].value
    limits = {
        metric: measured[metric].value for metric in settings.guard_metrics if metric in measured
    }
    return settings.model_copy(
        update={"min_gain": min_gain, "guard_hard_limits": limits | settings.guard_hard_limits}
    )


def describe(settings: Settings, measured: Mapping[str, DatasetThreshold]) -> list[str]:
    """What a campaign with these settings goes by, and where each number comes from."""
    limits = settings.guard_hard_limits
    wanted = [("min_gain", settings.primary_metric, settings.min_gain, "MLTEAM_MIN_GAIN")]
    wanted += [
        ("Guard limit", metric, limits.get(metric), "MLTEAM_GUARD_HARD_LIMITS")
        for metric in settings.guard_metrics
    ]
    lines = []
    for name, metric, override, variable in wanted:
        row = measured.get(metric)
        if override is not None:
            instead = "" if row is None else f" (measured: {row.value:g})"
            text = f"{override:g}, set by {variable}{instead}"
        elif row is not None:
            text = f"{row.value:g}, {_source(row)}"
        else:
            text = "not set"
        lines.append(f"{name}, {metric.replace('_', ' ')}: {text}")
    now = NoiseRule.from_settings(settings)
    if any((row.multiplier, row.floor) != (now.multiplier, now.floor) for row in measured.values()):
        lines.append(
            "Note: MLTEAM_THRESHOLD_MULTIPLIER or MLTEAM_THRESHOLD_FLOOR has changed since these "
            "were measured. The dataset keeps them"
        )
    return lines


def summary(measured: Mapping[str, DatasetThreshold]) -> str:
    """For the lab notebook: all of the dataset's thresholds."""
    return "; ".join(
        f"{metric.replace('_', ' ')} {row.value:g}, {_source(row)}"
        for metric, row in measured.items()
    )


def _source(row: DatasetThreshold) -> str:
    noise = f"{row.multiplier:g} x the seed noise {row.seed_noise:.2g} over {row.seeds} seeds"
    if row.multiplier * row.seed_noise < row.floor:
        return f"the floor, as {noise} is less"
    return noise
