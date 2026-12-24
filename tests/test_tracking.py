"""Results in MLflow, driven through the CLI against a real tracking server."""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from mlflow import MlflowClient
from mlflow.entities import Run as MlflowRun
from sqlalchemy import Engine, text
from typer.testing import CliRunner, Result

from agentic_ml_team import execution
from agentic_ml_team.cli import app

pytestmark = pytest.mark.slow  # uses Postgres, and MLflow in Docker


@pytest.fixture
def data(tmp_path: Path, freeze: Callable[[Path, str], None]) -> Path:
    path = tmp_path / "titanic.csv"
    path.write_bytes(b"x\n" + b"1\n" * 10)
    freeze(path, "x")
    return path


def expected_metrics(data: Path) -> dict[str, float]:
    """What the placeholder step reports: it sees one file, the training rows."""
    [training] = (data.parent / "evaluation").rglob("train.parquet")
    return {"data_files": 1, "data_bytes": training.stat().st_size}


# The run's validation score: every row is 1, and so is the baseline's prediction.
SCORED = {"validation_accuracy": 1.0}


def mlteam(*args: str) -> Result:
    return CliRunner().invoke(app, args)


def mlteam_run(data: Path, *extra: str) -> Result:
    return mlteam("run", "--data", str(data), "--brief", "b", *extra)


def row(db: Engine) -> dict[str, Any]:
    with db.connect() as connection:
        return dict(connection.execute(text("SELECT * FROM runs")).mappings().one())


def find(client: MlflowClient, db: Engine) -> list[MlflowRun]:
    experiments = [e.experiment_id for e in client.search_experiments()]
    query = f"tags.`mlteam.run_id` = '{row(db)['id']}'"
    return list(client.search_runs(experiments, query, order_by=["attributes.start_time"]))


def artifacts(client: MlflowClient, run: MlflowRun, folder: str | None = None) -> list[str]:
    paths = []
    for item in client.list_artifacts(run.info.run_id, folder):
        paths += artifacts(client, run, item.path) if item.is_dir else [item.path]
    return paths


def test_metrics_and_artifacts_are_found_by_run_id(
    mlflow: MlflowClient, db: Engine, runs_root: Path, data: Path
) -> None:
    result = mlteam_run(data)

    assert result.exit_code == 0, result.output
    assert "Warning" not in result.output
    [tracked] = find(mlflow, db)
    assert tracked.data.metrics == {**expected_metrics(data), **SCORED}
    assert tracked.data.params["run_key"] == row(db)["run_key"]
    assert tracked.data.params["seed"] == "42"
    assert artifacts(mlflow, tracked) == ["data_files.txt"]
    assert mlteam("publish", row(db)["run_key"]).exit_code == 0
    assert len(find(mlflow, db)) == 1


def test_terminal_without_emoji(
    mlflow: MlflowClient, db: Engine, runs_root: Path, data: Path
) -> None:
    code = "from agentic_ml_team.cli import app; app()"
    result = subprocess.run(
        [sys.executable, "-c", code, "run", "--data", str(data), "--brief", "b"],
        env={**os.environ, "PYTHONIOENCODING": "ascii", "PYTHONUTF8": "0"},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Status: succeeded" in result.stdout
    assert len(find(mlflow, db)) == 1


def test_test_score_is_added_once_the_test_set_is_opened(
    mlflow: MlflowClient, db: Engine, runs_root: Path, data: Path
) -> None:
    assert mlteam_run(data).exit_code == 0
    run_key = row(db)["run_key"]
    mlteam("final-test", run_key)
    assert mlteam("approve", run_key).exit_code == 0

    scored = mlteam("final-test", run_key)

    assert scored.exit_code == 0, scored.output
    assert "Warning" not in scored.output
    [tracked] = find(mlflow, db)
    assert tracked.data.metrics == {**expected_metrics(data), **SCORED, "test_accuracy": 1.0}


def test_step_cannot_pass_off_its_own_numbers_as_scores(
    mlflow: MlflowClient,
    db: Engine,
    runs_root: Path,
    data: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = {"validation_accuracy": 0.123, "test_accuracy": 0.456, "loss": 0.5}
    step = list(execution.PLACEHOLDER_STEP)
    step[-1] += f"\nPath('/output/metrics.json').write_text({json.dumps(json.dumps(metrics))})\n"
    monkeypatch.setattr(execution, "PLACEHOLDER_STEP", tuple(step))

    result = mlteam_run(data)

    assert result.exit_code == 0, result.output
    [tracked] = find(mlflow, db)
    assert tracked.data.metrics == {"loss": 0.5, **SCORED}
    assert tracked.data.tags["mlteam.ignored_metrics"] == "test_accuracy, validation_accuracy"


def test_status_never_comes_from_mlflow(
    mlflow: MlflowClient, db: Engine, runs_root: Path, data: Path
) -> None:
    mlteam_run(data)
    [tracked] = find(mlflow, db)
    mlflow.set_terminated(tracked.info.run_id, "FAILED")

    assert "Status: succeeded" in mlteam("status", row(db)["run_key"]).output


def test_unreachable_mlflow_is_reported_and_results_can_be_published_later(
    mlflow: MlflowClient,
    db: Engine,
    runs_root: Path,
    data: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as patch:
        patch.setenv("MLTEAM_MLFLOW_URL", "http://127.0.0.1:1")
        result = mlteam_run(data)
        assert result.exit_code == 0
        assert "cannot reach MLflow" in result.output
        assert "Status: succeeded" in result.output
        assert mlteam("publish", str(row(db)["id"])).exit_code == 1
    assert row(db)["status"] == "succeeded"
    assert find(mlflow, db) == []

    published = mlteam("publish", str(row(db)["id"]))

    assert published.exit_code == 0, published.output
    [tracked] = find(mlflow, db)
    assert tracked.data.metrics == {**expected_metrics(data), **SCORED}


def test_each_attempt_is_tracked_even_when_it_fails(
    mlflow: MlflowClient,
    db: Engine,
    runs_root: Path,
    data: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = "open('/output/metrics.json', 'w').write('{\"loss\": 0.5}'); raise SystemExit(1)"
    with monkeypatch.context() as patch:
        patch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-c", code))
        assert mlteam_run(data).exit_code == 1
    assert mlteam_run(data, "--retry").exit_code == 0

    tracked = {run.data.tags["mlteam.attempt"]: run for run in find(mlflow, db)}
    assert tracked["1"].data.metrics == {"loss": 0.5}
    assert tracked["1"].info.status == "FAILED"
    assert tracked["2"].data.metrics == {**expected_metrics(data), **SCORED}


def test_links_in_the_output_are_not_followed(
    mlflow: MlflowClient,
    db: Engine,
    runs_root: Path,
    data: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = """
import os
os.makedirs('/output/artifacts/sub')
open('/output/artifacts/sub/real.txt', 'w').write('real')
os.symlink('../../run.json', '/output/artifacts/file_link')
os.symlink('../../..', '/output/artifacts/folder_link')
"""
    monkeypatch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-c", code))
    result = mlteam_run(data)

    assert result.exit_code == 0, result.output
    assert "Warning" not in result.output
    [tracked] = find(mlflow, db)
    assert artifacts(mlflow, tracked) == ["sub/real.txt"]


@pytest.mark.parametrize(
    "metrics", ["not json", "[1]", '{"a": "high"}', '{"a": NaN}', '{"a": true}']
)
def test_bad_metrics_are_reported_without_changing_the_run(
    db: Engine,
    runs_root: Path,
    data: Path,
    monkeypatch: pytest.MonkeyPatch,
    metrics: str,
) -> None:
    code = f"open('/output/metrics.json', 'w').write({json.dumps(metrics)})"
    monkeypatch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-c", code))
    result = mlteam_run(data)

    assert result.exit_code == 0
    assert "metrics.json" in result.output
    assert row(db)["status"] == "succeeded"
