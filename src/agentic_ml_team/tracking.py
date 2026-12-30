"""Tracking: copies what a run measured and produced to MLflow.

MLflow holds metrics, parameters and artifacts only. Nothing here is read back to decide
anything; run status and decisions live in Postgres.

A step reports by writing to its output folder:

- ``metrics.json``: an object of metric names and finite numbers.
- ``artifacts/``: files to keep.

The evaluator's scores of the run's model package are added as ``<split>_<metric>``, for example
``validation_accuracy``, once they are recorded in Postgres. The sealed test set gives a champion
one for each metric: ``test_accuracy``, ``test_log_loss`` and ``test_brier``, and the frozen one.
The losses of its rows stay in Postgres. Only the evaluator writes names that start with a split: a
step's metrics with such names are left out and listed in the ``mlteam.ignored_metrics`` tag, so a
step cannot pass off a number of its own as a score.

That folder is written by code we do not trust, so links are never followed.
"""

import contextlib
import io
import json
import math
import os
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.store import Run, RunStatus
from agentic_ml_team.untrusted import is_plain_file, is_plain_folder

RUN_ID_TAG = "mlteam.run_id"
ATTEMPT_TAG = "mlteam.attempt"
COMPLETE_TAG = "mlteam.complete"
IGNORED_TAG = "mlteam.ignored_metrics"
SCORE_PREFIXES = ("validation_", "test_")

_MAX_METRICS_BYTES = 1_000_000
_MLFLOW_STATUS = {
    RunStatus.SUCCEEDED.value: "FINISHED",
    RunStatus.FAILED.value: "FAILED",
    RunStatus.CANCELLED.value: "KILLED",
}


class TrackingError(MlteamError):
    """A run's results could not be copied to MLflow."""


class Tracker(Protocol):
    def publish(self, run: Run, output: Path, scores: dict[str, float]) -> None:
        """Copy the results of the run's current attempt, unless that already happened, and
        any of its scores that are not there yet.
        """


class MlflowTracker:
    def __init__(self, url: str) -> None:
        self._url = url.rstrip("/")

    def publish(self, run: Run, output: Path, scores: dict[str, float]) -> None:
        assert all(name.startswith(SCORE_PREFIXES) for name in scores), scores
        metrics = read_metrics(output)
        self._check_reachable()

        # Imported late because it takes seconds, and most commands do not need it.
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
        from mlflow.exceptions import MlflowException

        try:
            # MLflow prints links with emoji, which some Windows terminals cannot show.
            with contextlib.redirect_stdout(io.StringIO()):
                self._publish(run, output, metrics, scores)
        except (MlflowException, OSError) as error:
            raise TrackingError(f"MLflow did not accept the results: {error}") from error

    def _publish(
        self, run: Run, output: Path, metrics: dict[str, float], scores: dict[str, float]
    ) -> None:
        from mlflow import MlflowClient
        from mlflow.entities import Metric, Param

        client = MlflowClient(tracking_uri=self._url)
        dataset, hypothesis, seed, rung = run.run_key.split("/")
        name = dataset.split("@")[0]
        experiment = client.get_experiment_by_name(name)
        experiment_id = experiment.experiment_id if experiment else client.create_experiment(name)

        tags = {RUN_ID_TAG: str(run.id), ATTEMPT_TAG: str(run.attempt)}
        query = " and ".join(f"tags.`{tag}` = '{value}'" for tag, value in tags.items())
        for earlier in client.search_runs([experiment_id], query):
            if earlier.data.tags.get(COMPLETE_TAG) == "true":
                missing = {k: v for k, v in scores.items() if k not in earlier.data.metrics}
                now_ms = int(time.time() * 1000)
                new = [Metric(key, value, now_ms, 0) for key, value in missing.items()]
                if new:
                    client.log_batch(earlier.info.run_id, metrics=new)
                return
            client.delete_run(earlier.info.run_id)  # Left by an interrupted publish.

        ignored = sorted(name for name in metrics if name.startswith(SCORE_PREFIXES))
        metrics = {name: value for name, value in metrics.items() if name not in ignored}
        if ignored:
            tags[IGNORED_TAG] = ", ".join(ignored)[:5000]
        started_ms = int(run.created_at.timestamp() * 1000)
        created = client.create_run(
            experiment_id, start_time=started_ms, tags=tags, run_name=str(run.id)
        )
        mlflow_id = created.info.run_id
        params = {
            "run_key": run.run_key,
            "dataset": dataset,
            "hypothesis": hypothesis,
            "seed": seed.removeprefix("s"),
            "rung": rung,
        }
        client.log_batch(
            mlflow_id,
            metrics=[
                Metric(key, value, started_ms, 0) for key, value in {**metrics, **scores}.items()
            ],
            params=[Param(key, value) for key, value in params.items()],
        )
        for path, folder in find_artifacts(output):
            client.log_artifact(mlflow_id, str(path), folder)
        client.set_tag(mlflow_id, COMPLETE_TAG, "true")
        client.set_terminated(mlflow_id, _MLFLOW_STATUS[run.status])

    def _check_reachable(self) -> None:
        # MLflow's own client retries for a long time before giving up.
        try:
            with urllib.request.urlopen(f"{self._url}/health", timeout=5):
                pass
        except (urllib.error.URLError, OSError, ValueError) as error:
            raise TrackingError(f"cannot reach MLflow at {self._url}") from error


def read_metrics(output: Path) -> dict[str, float]:
    path = output / "metrics.json"
    if not path.exists(follow_symlinks=False):
        return {}
    if not is_plain_file(path) or path.stat().st_size > _MAX_METRICS_BYTES:
        raise TrackingError("the step's metrics.json is not a regular file under 1 MB")
    try:
        content: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as error:
        raise TrackingError("the step's metrics.json is not valid JSON") from error
    if not isinstance(content, dict) or not all(_is_number(v) for v in content.values()):
        raise TrackingError("the step's metrics.json must map metric names to finite numbers")
    return {name: float(value) for name, value in content.items()}


def find_artifacts(output: Path) -> Iterator[tuple[Path, str | None]]:
    """Yield each artifact file with the folder it belongs in."""
    root = output / "artifacts"
    if not is_plain_folder(root):
        return
    for folder, _, names in os.walk(root, followlinks=False):
        relative = Path(folder).relative_to(root)
        for name in sorted(names):
            path = Path(folder) / name
            if is_plain_file(path):
                yield path, None if relative == Path() else relative.as_posix()


def _is_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False
