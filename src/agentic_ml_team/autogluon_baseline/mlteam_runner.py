"""Runs the training script next to it, ``train.py``, and watches its AutoGluon fits from outside.

mlteam's own code. An agent may rewrite ``train.py``, so what that says about the time limit is not
relied on (#120). This file is added to every training job when it starts. It is not part of the
candidate's code, and an agent cannot replace it.

For each fit it notes how long it took, the time limit that it really got, and what AutoGluon said
about running out of time, even if the script turned AutoGluon's messages off. It writes this to
``mlteam_fits.json`` after the script has ended, so nothing that the script wrote there stays.
``baseline`` compares it with the settings.

Python runs it with ``-P``, so this folder is not where modules are looked for. It is added, as the
last place, only once everything that the runner needs is imported. So the script can import the
files next to it, but a file named like another module, say ``json.py``, replaces that for nobody:
not for the runner, nor for a library that imports it later (#139).

It guards against careless code, not against an attack: the script runs in the same process.
"""

import functools
import inspect
import json
import logging
import os
import re
import runpy
import sys
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCRIPT = Path(__file__).with_name("train.py")
REPORT = "mlteam_fits.json"

# The predictor's methods that train under a time limit of their own.
METHODS = ("fit", "fit_extra", "fit_pseudolabel", "distill")

# How AutoGluon says that it stopped a model early, made it smaller or left it out for lack of time.
OUT_OF_TIME = re.compile(
    r"out of time|time limit exceeded|low time|maximum time limit|lack of time|not enough time"
    r"|timeout while",
    re.IGNORECASE,
)


class _Listener(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if OUT_OF_TIME.search(message := record.getMessage()):
            self.messages.append(message.strip())


@contextmanager
def _listening(predictor: Any, given: dict[str, Any]) -> Iterator[list[str]]:
    """Hear AutoGluon's messages during a fit, whatever the script set."""
    logging.disable(logging.NOTSET)
    for name, logger in list(logging.root.manager.loggerDict.items()):
        if isinstance(logger, logging.Logger) and name.startswith("autogluon"):
            logger.disabled = False
            if name != "autogluon":
                logger.propagate = True
                logger.setLevel(logging.NOTSET)
    # AutoGluon sets its log level from these when a fit starts. 2 is its default.
    quiet = getattr(predictor, "verbosity", 2)
    predictor.verbosity = max(quiet, 2)
    if given.get("verbosity") is not None:
        given["verbosity"] = max(given["verbosity"], 2)
    root, listener = logging.getLogger("autogluon"), _Listener()
    level = root.level
    root.addHandler(listener)
    try:
        yield listener.messages
    finally:
        root.removeHandler(listener)
        root.setLevel(level)
        predictor.verbosity = quiet


def _limits_inside(value: Any) -> Iterator[str]:
    """Names of settings, at any depth, that change the time limit of single models or steps."""
    if isinstance(value, dict):
        for name, inner in value.items():
            if isinstance(name, str) and "time_limit" in name:
                yield name
            else:
                yield from _limits_inside(inner)
    elif isinstance(value, (list, tuple)):
        for inner in value:
            yield from _limits_inside(inner)


def _watched(
    method: str, original: Callable[..., Any], fits: list[dict[str, Any]]
) -> Callable[..., Any]:
    signature = inspect.signature(original)

    @functools.wraps(original)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        if any(fit["seconds"] is None for fit in fits):
            return original(self, *args, **kwargs)  # Part of a fit that is being watched.
        try:
            given = dict(signature.bind(self, *args, **kwargs).arguments)
        except TypeError:
            return original(self, *args, **kwargs)  # Which fails, and says why.
        given |= given.pop("kwargs", {})
        limit = given.pop("time_limit", None)
        fit: dict[str, Any] = {
            "method": method,
            "time_limit_s": float(limit) if limit is not None else None,
            "other_limits": sorted(set(_limits_inside(given))),
            "seconds": None,
            "out_of_time": [],
        }
        with _listening(self, kwargs) as fit["out_of_time"]:
            fits.append(fit)
            started = time.monotonic()
            try:
                return original(self, *args, **kwargs)
            finally:
                fit["seconds"] = time.monotonic() - started

    return call


def watch() -> list[dict[str, Any]]:
    """Watch every fit from now on. Returns the list that they are added to."""
    fits: list[dict[str, Any]] = []
    try:
        from autogluon.tabular import TabularPredictor
    except ImportError:
        return fits  # A script that needs it says so itself.
    for method in METHODS:
        if (original := getattr(TabularPredictor, method, None)) is not None:
            setattr(TabularPredictor, method, _watched(method, original, fits))
    return fits


def main() -> None:
    output = Path(os.environ.get("MLTEAM_JOB_OUTPUT", "/output"))
    fits = watch()
    sys.path.append(str(SCRIPT.parent))  # Processes that a fit starts get it too.
    try:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    except Exception as error:
        # As Python would print it if the script had been started alone.
        place = error.__traceback__
        while place is not None and place.tb_frame.f_code.co_filename != str(SCRIPT):
            place = place.tb_next
        traceback.print_exception(type(error), error, place or error.__traceback__)
        sys.exit(1)
    finally:
        (output / REPORT).write_text(json.dumps(fits), encoding="utf-8")


if __name__ == "__main__":
    main()
