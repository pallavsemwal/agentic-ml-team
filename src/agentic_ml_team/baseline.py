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

from pydantic import TypeAdapter, ValidationError

from agentic_ml_team.spec import ModelSpec, Preset, Strict, TrainingSettings
from agentic_ml_team.tracking import TrackingError, read_metrics
from agentic_ml_team.untrusted import is_plain_file
from agentic_ml_team.worker import Limits

_FOLDER = Path(__file__).parent / "autogluon_baseline"

# Runs a job's train.py and watches its fits. Every training job gets it, next to its own files.
RUNNER = "mlteam_runner.py"
_RUNNER_FILE = _FOLDER / RUNNER
_FITS = "mlteam_fits.json"  # What it leaves.
_MAX_FITS_BYTES = 1_000_000

# The job gets these files at /package, as it does a hand-built package. -P keeps that folder out of
# where Python looks for modules, so that no file in it replaces one that the runner imports (#139).
COMMAND = ("python", "-P", f"/package/{RUNNER}")

# What the packages in requirements.txt are imported as, where that is not the package's own name.
_IMPORTED_AS = {
    "autogluon-common": ("autogluon",),
    "autogluon-core": ("autogluon",),
    "autogluon-features": ("autogluon",),
    "autogluon-tabular": ("autogluon",),
    "fonttools": ("fontTools",),
    "matplotlib": ("matplotlib", "mpl_toolkits", "pylab"),
    "pillow": ("PIL",),
    "python-dateutil": ("dateutil",),
    "pyyaml": ("yaml", "_yaml"),
    "scikit-learn": ("sklearn",),
}

# A fit that took this share of its time limit counts as cut off: AutoGluon does not always say so.
_NEARLY = 0.95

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


class Fit(Strict):
    """One AutoGluon fit, as the runner saw it from outside the training script."""

    method: str
    time_limit_s: float | None
    # Settings that change the limit of single models or steps, by name.
    other_limits: list[str]
    seconds: float
    out_of_time: list[str]  # What AutoGluon said about it.


_FITS_REPORT = TypeAdapter(list[Fit])


def with_runner(files: dict[str, str]) -> dict[str, str]:
    """A training job's files, and mlteam's runner. It is not part of what is hashed: it changes
    how a fit is checked, not the fit.
    """
    return files | {RUNNER: _RUNNER_FILE.read_text(encoding="utf-8")}


def _watched_fits(output: Path) -> list[Fit] | None:
    """The runner's report, or None if there is none to rely on."""
    path = output / _FITS
    if not is_plain_file(path) or path.stat().st_size > _MAX_FITS_BYTES:
        return None
    try:
        return _FITS_REPORT.validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return None


def limit_problem(output: Path, time_limit_s: int) -> str | None:
    """Why a job does not count: its code changed the time limit or switched it off. None if every
    fit had the limit of the settings.
    """
    fits = _watched_fits(output)
    if fits is None:
        return "the code ended the job before mlteam could check its time limit"
    for fit in fits:
        if fit.time_limit_s is None:
            return f"the code called {fit.method} without the time limit of {time_limit_s} s"
        if fit.time_limit_s != time_limit_s:
            return (
                f"the code called {fit.method} with a time limit of {fit.time_limit_s:g} s, not "
                f"the {time_limit_s} s of the settings"
            )
        if fit.other_limits:
            names = ", ".join(fit.other_limits)
            return f"the code gave {fit.method} time limits of its own: {names}"
    return None


def hit_time_limit(
    output: Path, train_s: float, time_limit_s: int, *, by_agent: bool = False
) -> bool:
    """Whether AutoGluon's time limit cut off a fit of a training job.

    The runner's report decides. A script is believed if it says that it was cut off, but one that
    an agent may have rewritten (``by_agent``) is not believed if it denies that. Where nothing can
    be relied on, a job that took as long as the limit counts as cut off.
    """
    try:
        reported = read_metrics(output).get("hit_time_limit")
    except TrackingError:
        reported = None
    if reported:
        return True
    if fits := _watched_fits(output):
        return any(fit.out_of_time or fit.seconds >= _NEARLY * time_limit_s for fit in fits)
    return train_s >= time_limit_s if reported is None or by_agent else False


def requirements() -> str:
    # Read as text, so that Windows line endings do not make it another environment.
    return (_FOLDER / "requirements.txt").read_text(encoding="utf-8")


def installed_modules() -> frozenset[str]:
    """The modules that a training job can import from its installed packages, by top-level name.

    Read from the pinned requirements, which list every package, as mlteam itself does not have
    AutoGluon. A test compares this with the real environment.
    """
    lines = [line for line in requirements().splitlines() if line and not line.startswith("#")]
    packages = [line.partition("==")[0].strip().lower() for line in lines]
    return frozenset(
        module
        for package in packages
        for module in _IMPORTED_AS.get(package, (package.replace("-", "_"),))
    )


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
