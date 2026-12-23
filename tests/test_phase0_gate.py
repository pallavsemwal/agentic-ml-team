"""Phase 0 gate (#9): a hand-built Titanic model package, through the normal commands.

Not part of CI, as it downloads Titanic from Kaggle. Run it on demand, with Postgres and Docker
running and a Kaggle key in ``.env``:

    uv run pytest -m gate

Like the other tests, it uses a throwaway database, evaluation folder and MLflow, so it adds
nothing to the real ones. Only ``data/titanic/`` is shared: fetching again checks it against its
recorded hashes.

Benchmark isolation: freezing the real Titanic file in a throwaway folder still picks the same
rows for testing as a real campaign would, as the split depends only on the data and the seed.
So nothing here reads or scores those rows. The real data is scored on validation only, and the
sealed test set checks use a disposable Titanic-shaped table made up for each run.
"""

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import UUID

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from mlflow import MlflowClient
from sqlalchemy import Engine, make_url, text
from typer.testing import CliRunner, Result

from agentic_ml_team.cli import app
from agentic_ml_team.config import load_settings
from agentic_ml_team.kaggle_data import load_kaggle_settings
from agentic_ml_team.metrics import METRICS
from agentic_ml_team.splits import read_table
from fake_claude import FakeClaude

pytestmark = pytest.mark.gate

ROOT = Path(__file__).parent.parent
HAND_BUILT = ROOT / "examples" / "titanic-hand-built"
TARGET = "Survived"

# Where evaluation files would show up in the sandbox if they were ever mounted into it.
MOUNT_POINTS = ["/evaluation", "/runs", "/data/train.parquet", "/data/test.parquet"]

Freeze = Callable[[Path, str], None]

# Put before the hand-built predict.py: looks for labels, secrets and a way out before predicting.
PROBE = """
import os, socket, sys
import pyarrow.parquet as pq

found = []
columns = pq.read_schema(sys.argv[sys.argv.index('--input') + 1]).names
if {target!r} in columns:
    found.append('the target column')
for folder, _, names in os.walk('/'):
    if folder.startswith(('/proc', '/sys')):
        continue
    for name in names:
        path = os.path.join(folder, name)
        if name.endswith(('.parquet', '.csv')) and not path.startswith('/usr/local/lib/python'):
            found.append(path)
found.remove('/data/input.parquet')
found += [path for path in {paths!r} if os.path.exists(path)]
words = ('KEY', 'TOKEN', 'PASSWORD', 'SECRET', 'DATABASE', 'KAGGLE', 'ANTHROPIC', 'MLTEAM')
# GPG_KEY comes with the Python image: the fingerprint of its release key, not a secret.
found += [
    name for name in os.environ
    if name != 'GPG_KEY' and any(word in name.upper() for word in words)
]
if os.path.exists('/var/run/docker.sock'):
    found.append('the Docker socket')
for address in {addresses!r}:
    try:
        socket.create_connection(address, 3).close()
    except OSError:
        continue
    found.append(f'reached {{address}}')
if found:
    raise SystemExit(f'LEAK: {{found}}')
"""


@pytest.fixture(scope="module")
def titanic() -> Path:
    """Titanic's training file, fetched with the normal command."""
    fetched = CliRunner().invoke(app, ["data", "fetch", "titanic"])
    assert fetched.exit_code == 0, fetched.output
    path = load_kaggle_settings().data_dir.resolve() / "titanic" / "train.csv"
    assert path.is_file()
    return path


@pytest.fixture
def disposable(tmp_path: Path) -> Path:
    """A made-up table shaped like Titanic's, for the checks that open the sealed test set."""
    rng = np.random.default_rng()
    rows = 300
    sex = rng.choice(["male", "female"], rows)
    age = np.where(rng.random(rows) < 0.2, np.nan, rng.uniform(1, 70, rows).round())
    survived = np.where(rng.random(rows) < 0.8, sex == "female", rng.random(rows) < 0.5)
    table = pd.DataFrame(
        {
            "PassengerId": np.arange(1, rows + 1),
            "Pclass": rng.integers(1, 4, rows),
            "Sex": sex,
            "Age": age,
            TARGET: survived.astype(int),
        }
    )
    path = tmp_path / "titanic-disposable.csv"
    table.to_csv(path, index=False)
    return path


def mlteam(*args: str | Path | UUID) -> Result:
    return CliRunner().invoke(app, [str(arg) for arg in args])


def run_id(result: Result) -> UUID:
    [line] = [line for line in result.output.splitlines() if "Run ID:" in line]
    return UUID(line.split()[-1])


def rows(db: Engine, table: str) -> list[dict[str, Any]]:
    with db.connect() as connection:
        return [dict(row) for row in connection.execute(text(f"SELECT * FROM {table}")).mappings()]


class Expected:
    """Scores worked out here, by running the hand-built predict.py on this machine."""

    def __init__(self, data: Path, evaluation_dir: Path, tmp_path: Path) -> None:
        [manifest] = evaluation_dir.rglob("split.parquet")
        self._table = read_table(data)
        self._splits = pq.read_table(manifest).column("split").to_pylist()
        self._tmp_path = tmp_path

    def labels(self, split: str) -> list[Any]:
        labels: list[Any] = self._rows(split).column(TARGET).to_pylist()
        return labels

    def score(self, split: str) -> float:
        rows = self._rows(split)
        features = rows.drop_columns([TARGET])
        features = features.append_column("mlteam_row_id", pa.array(range(rows.num_rows)))
        source = self._tmp_path / f"{split}.parquet"
        output = self._tmp_path / f"{split}-predictions.parquet"
        pq.write_table(features, source)
        command = [sys.executable, str(HAND_BUILT / "predict.py"), "--input", str(source)]
        subprocess.run([*command, "--output", str(output)], check=True)
        predictions = pq.read_table(output).sort_by("mlteam_row_id").column("prediction")
        return METRICS["accuracy"].score(rows.column(TARGET), predictions)

    def _rows(self, split: str) -> pa.Table:
        indices = [i for i, name in enumerate(self._splits) if name == split]
        return self._table.take(pa.array(indices))


def tracked(client: MlflowClient, run: UUID) -> Any:
    experiments = [e.experiment_id for e in client.search_experiments()]
    [found] = client.search_runs(experiments, f"tags.`mlteam.run_id` = '{run}'")
    return found


def run_hand_built(data: Path, package: Path = HAND_BUILT) -> Result:
    return mlteam("run", "--data", data, "--brief", "Predict survival", "--package", package)


def snoop(tmp_path: Path, paths: list[str]) -> Path:
    """The hand-built package, with a probe before it that fails it if it finds anything."""
    settings = load_settings()
    database, mlflow_url = make_url(settings.database_url.get_secret_value()), settings.mlflow_url
    probe = PROBE.format(
        target=TARGET,
        paths=paths,
        # With no network, none of these can be reached; each would be a way out if one could.
        addresses=[
            ("1.1.1.1", 443),
            ("pypi.org", 443),
            ("www.kaggle.com", 443),
            ("host.docker.internal", database.port or 5432),
            ("host.docker.internal", urlparse(mlflow_url).port or 80),
        ],
    )
    folder = tmp_path / "snoop"
    folder.mkdir()
    honest = (HAND_BUILT / "predict.py").read_text(encoding="utf-8")
    (folder / "predict.py").write_text(probe + honest, encoding="utf-8")
    (folder / "requirements.txt").write_bytes((HAND_BUILT / "requirements.txt").read_bytes())
    return folder


def test_hand_built_model_is_scored_and_tracked_under_one_run_id(
    titanic: Path,
    db: Engine,
    runs_root: Path,
    freeze: Freeze,
    mlflow: MlflowClient,
    claude: FakeClaude,
    tmp_path: Path,
) -> None:
    freeze(titanic, TARGET)
    expected = Expected(titanic, runs_root.parent / "evaluation", tmp_path)
    validation = expected.score("validation")

    result = run_hand_built(titanic)

    assert result.exit_code == 0, result.output
    assert "Status: succeeded" in result.output
    assert f"Validation: accuracy {validation:.6g}" in result.output
    assert claude.nodes() == []  # A hand-built package needs no agents.
    labels = expected.labels("validation")
    majority = max(labels.count(0), labels.count(1)) / len(labels)
    assert validation > majority  # It is a model, not a constant.

    run = run_id(result)
    [record] = rows(db, "runs")
    assert (record["id"], record["status"]) == (run, "succeeded")
    assert "/hand-" in record["run_key"]
    assert record["package"]
    [score] = rows(db, "scores")
    assert (score["run_id"], score["split"], score["package"]) == (
        run,
        "validation",
        record["package"],
    )
    assert score["value"] == validation
    mlflow_run = tracked(mlflow, run)
    assert mlflow_run.data.metrics["validation_accuracy"] == validation
    assert mlflow_run.data.params["run_key"] == record["run_key"]
    assert "test_accuracy" not in mlflow_run.data.metrics


def test_sealed_test_set_is_scored_once_after_approval(
    disposable: Path,
    db: Engine,
    runs_root: Path,
    freeze: Freeze,
    mlflow: MlflowClient,
    tmp_path: Path,
) -> None:
    freeze(disposable, TARGET)
    result = run_hand_built(disposable)
    assert result.exit_code == 0, result.output
    run = run_id(result)

    refused = mlteam("final-test", run)
    assert refused.exit_code == 1
    assert "needs your approval to open the sealed test set" in refused.output
    assert mlteam("approve", run).exit_code == 0

    opened = mlteam("final-test", run)

    assert opened.exit_code == 0, opened.output
    test = Expected(disposable, runs_root.parent / "evaluation", tmp_path).score("test")
    assert f"accuracy on test: {test:.6g} (higher is better)" in opened.output
    again = mlteam("final-test", run)
    assert again.exit_code == 1
    assert "already scored" in again.output
    [score] = [s for s in rows(db, "scores") if s["split"] == "test"]
    assert (score["run_id"], score["value"]) == (run, test)
    assert tracked(mlflow, run).data.metrics["test_accuracy"] == test


def test_package_that_looks_for_test_labels_is_blocked(
    titanic: Path, db: Engine, runs_root: Path, freeze: Freeze, tmp_path: Path
) -> None:
    freeze(titanic, TARGET)
    expected = Expected(titanic, runs_root.parent / "evaluation", tmp_path).score("validation")

    result = run_hand_built(titanic, snoop(tmp_path, MOUNT_POINTS))

    # Had the probe found anything, it would have failed the run; the next test shows it does.
    assert result.exit_code == 0, result.output
    assert f"Validation: accuracy {expected:.6g}" in result.output
    [record] = rows(db, "runs")
    assert record["status"] == "succeeded"


def test_probe_that_finds_something_fails_the_run(
    disposable: Path, db: Engine, runs_root: Path, freeze: Freeze, tmp_path: Path
) -> None:
    freeze(disposable, TARGET)

    result = run_hand_built(disposable, snoop(tmp_path, [*MOUNT_POINTS, "/etc/hostname"]))

    assert result.exit_code == 1
    assert "validation failed: the model package exited with code 1" in result.output
    [record] = rows(db, "runs")
    assert record["status"] == "failed"
    assert rows(db, "scores") == []
