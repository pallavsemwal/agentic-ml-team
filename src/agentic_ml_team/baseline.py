"""The AutoGluon baseline: what the baseline builder may choose, and the job that trains it.

The agent only picks settings. ``autogluon_baseline/train.py``, which is mlteam's own code, does
the training, as the run's job. It leaves a model package that the evaluator scores like any other.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_ml_team.spec import ModelSpec, Preset, TrainingSettings
from agentic_ml_team.tracking import TrackingError, read_metrics
from agentic_ml_team.worker import Limits

_FOLDER = Path(__file__).parent / "autogluon_baseline"

# The job gets these files at /package, as it does a hand-built package.
COMMAND = ("python", "/package/train.py")

# What the job needs beyond AutoGluon's own time limit, to load the libraries and save the model.
OVERHEAD_S = 60


@dataclass(frozen=True)
class Options:
    """What the agent may choose from: the presets, and the longest time limit."""

    presets: tuple[Preset, ...]
    time_limit_s: int

    def hypothesis(self) -> str:
        """The run key's hypothesis. Other options make another run, not the same one again."""
        content = json.dumps([sorted(self.presets), self.time_limit_s])
        return f"ag-{hashlib.sha256(content.encode()).hexdigest()[:12]}"


def check_settings(spec: ModelSpec, options: Options) -> Callable[[TrainingSettings], None]:
    """Refuse settings outside the options, and columns that are not features."""

    def check(settings: TrainingSettings) -> None:
        if settings.preset not in options.presets:
            raise ValueError(f"preset must be one of: {', '.join(options.presets)}")
        if not 1 <= settings.time_limit_s <= options.time_limit_s:
            raise ValueError(f"time_limit_s must be from 1 to {options.time_limit_s}")
        features = {column.name for column in spec.data.columns} - {spec.problem.target}
        dropped = [column.name for column in settings.drop_columns]
        if unknown := [name for name in dropped if name not in features]:
            raise ValueError(f"drop_columns names what is not a feature: {', '.join(unknown)}")
        if len(set(dropped)) != len(dropped):
            raise ValueError("drop_columns names a column twice")
        if len(dropped) == len(features):
            raise ValueError("drop_columns leaves no features")

    return check


def hit_time_limit(output: Path, train_s: float, time_limit_s: int) -> bool:
    """Whether a training job was cut off by AutoGluon's time limit, as ``train.py`` reports it.

    An agent may have rewritten that script. Without a report, a job that took as long as the limit
    counts as cut off.
    """
    try:
        reported = read_metrics(output).get("hit_time_limit")
    except TrackingError:
        reported = None
    return train_s >= time_limit_s if reported is None else reported != 0


def requirements() -> str:
    # Read as text, so that Windows line endings do not make it another environment.
    return (_FOLDER / "requirements.txt").read_text(encoding="utf-8")


def job_files(
    settings: TrainingSettings,
    *,
    target: str,
    metric: str,
    limits: Limits,
    seed: int | None = None,
) -> dict[str, str]:
    """The files the training job works from. Without a seed, AutoGluon's default applies."""
    content: dict[str, Any] = {
        "target": target,
        "metric": metric,
        "preset": settings.preset,
        "time_limit_s": settings.time_limit_s,
        "drop_columns": [column.name for column in settings.drop_columns],
        "cpus": max(1, int(limits.cpus)),
        "memory_gb": limits.memory_mb / 1024,
    }
    if seed is not None:
        content["seed"] = seed
    names = ("train.py", "predict.py")
    files = {name: (_FOLDER / name).read_text(encoding="utf-8") for name in names}
    return files | {"requirements.txt": requirements(), "settings.json": json.dumps(content)}
