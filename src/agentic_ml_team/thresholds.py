"""The smallest gain worth accepting and the guards' limits, from a dataset's own noise (ADR 0007).

Once a baseline is cross-validated, each per-row metric gets a threshold: a multiplier times its
seed noise, how much the score moves when only the seed changes, and at least a small floor. They
are stored with the dataset, so that every campaign on it is judged by the same numbers.
``MLTEAM_MIN_GAIN`` and ``MLTEAM_GUARD_HARD_LIMITS`` win over them.

Few seeds measure the noise badly: from 2, it comes out below half of its real size more than one
time in three. So fewer than ``MLTEAM_THRESHOLD_MIN_SEEDS`` set nothing, and what fewer once set is
not used.

What is stored changes in two cases. A baseline with more seeds replaces one with fewer. And a
champion that lost its leaking columns (``loop``) replaces whatever is there, since a leak changes
the noise too. No baseline replaces that one: it may have the leak again.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

from sqlalchemy import exists, func, or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agentic_ml_team.config import Settings
from agentic_ml_team.noise import Noise
from agentic_ml_team.store import DatasetThreshold, Experiment


@dataclass(frozen=True)
class NoiseRule:
    multiplier: float = 3
    floor: float = 0.0005
    min_seeds: int = 5

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(
            settings.threshold_multiplier, settings.threshold_floor, settings.threshold_min_seeds
        )

    def threshold(self, seed_noise: float) -> float:
        """To 3 digits: the noise is not known better than that."""
        return float(f"{max(self.floor, self.multiplier * seed_noise):.3g}")


def keep(
    session: Session, champion: Experiment, noise: Mapping[str, Noise], rule: NoiseRule
) -> None:
    """Store what the noise of a baseline, or of a champion without its leaks, means for its
    dataset. Too few seeds store nothing, and a baseline replaces only what fewer seeds of another
    baseline set, or what is not used any more.
    """
    rows = [
        {
            "data_hash": champion.data_hash,
            "metric": metric,
            "experiment_id": champion.id,
            "seeds": found.seeds,
            "seed_noise": found.s_seed,
            "multiplier": rule.multiplier,
            "floor": rule.floor,
            "value": rule.threshold(found.s_seed),
        }
        for metric, found in sorted(noise.items())
        if found.s_seed is not None and found.seeds >= rule.min_seeds
    ]
    if not rows:
        return
    new = insert(DatasetThreshold).values(rows)
    from_baseline = exists().where(
        Experiment.id == DatasetThreshold.experiment_id, Experiment.parent_id.is_(None)
    )
    worse = or_(
        DatasetThreshold.seeds < rule.min_seeds,
        from_baseline & (DatasetThreshold.seeds < new.excluded.seeds),
    )
    key = ("data_hash", "metric")
    values = {name: new.excluded[name] for name in rows[0] if name not in key}
    session.execute(
        new.on_conflict_do_update(
            index_elements=key,
            set_=values | {"created_at": func.now()},
            where=worse if champion.parent_id is None else None,
        )
    )


def stored(session: Session, data_hash: str, rule: NoiseRule) -> dict[str, DatasetThreshold]:
    """Those of the dataset that come from enough seeds, by metric."""
    found = session.scalars(
        select(DatasetThreshold)
        .where(DatasetThreshold.data_hash == data_hash, DatasetThreshold.seeds >= rule.min_seeds)
        .order_by(DatasetThreshold.metric)
        .execution_options(populate_existing=True)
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


def too_few_seeds(settings: Settings, seeds: int, frozen: int) -> str | None:
    """Why a run with this many of the ``frozen`` seeds cannot start a campaign, and what to do
    about it. None if it can, or if the user set every limit.

    It counts even if the dataset has thresholds from another run: after a leak is dropped, they
    are measured again, with this run's seeds.
    """
    least = settings.threshold_min_seeds
    limits_set = set(settings.guard_metrics) <= set(settings.guard_hard_limits)
    if seeds >= least or (settings.min_gain is not None and limits_set):
        return None
    by_hand = (
        "set MLTEAM_MIN_GAIN, and in MLTEAM_GUARD_HARD_LIMITS a limit for each of "
        f"{', '.join(settings.guard_metrics)}"
        if settings.guard_metrics
        else "set MLTEAM_MIN_GAIN"
    )
    why = (
        "mlteam improve needs the smallest gain and the guards' limits. They are measured from at "
        f"least {least} seeds (MLTEAM_THRESHOLD_MIN_SEEDS), and this run has {seeds}. "
    )
    if frozen >= least:
        return why + (
            f"Make a baseline with more: set MLTEAM_CV_SEEDS={least} and repeat mlteam run with "
            f"another --seed. Or {by_hand}"
        )
    if frozen >= 2:
        return why + (
            f"Only {frozen} are frozen with this data, and that cannot change. Set "
            f"MLTEAM_THRESHOLD_MIN_SEEDS={frozen} and MLTEAM_CV_SEEDS={frozen}, which measures the "
            f"noise less well. Or {by_hand}"
        )
    return why + "Only 1 is frozen with this data, and a campaign cannot do with fewer than 2"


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
