"""Phase 0 gate (#9): a hand-built Titanic model package, through the normal commands.

Not part of CI, as it downloads Titanic from Kaggle. Run it on demand, with Postgres and Docker
running and a Kaggle key in ``.env``:

    uv run pytest -m gate

Like the other tests, it uses a throwaway database, evaluation folder and MLflow, so it never
opens the real sealed test set or adds to the real MLflow. Only ``data/titanic/`` is shared:
fetching again checks it against its recorded hashes.
"""

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import UUID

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

    def __init__(self, titanic: Path, evaluation_dir: Path, tmp_path: Path) -> None:
        [manifest] = evaluation_dir.rglob("split.parquet")
        self._table = read_table(titanic)
        self._splits = pq.read_table(manifest).column("split").to_pylist()
        self._tmp_path = tmp_path

    def labels(self, split: str) -> pa.ChunkedArray:
        return self._rows(split).column(TARGET)

    def score(self, split: str) -> float:
        rows = self._rows(split)
        features = rows.drop_columns([TARGET])
        features = features.append_column("mlteam_row_id", pa.array(range(rows.num_rows)))
        source, output = (
            self._tmp_path / f"{split}.parquet",
            self._tmp_path / f"{split}-out.parquet",
        )
        pq.write_table(features, source)
        command = [sys.executable, str(HAND_BUILT / "predict.py"), "--input", str(source)]
        subprocess.run([*command, "--output", str(output)], check=True)
        predictions = pq.read_table(output).sort_by("mlteam_row_id").column("prediction")
        return METRICS["accuracy"].score(rows.column(TARGET), predictions)

    def _rows(self, split: str) -> pa.Table:
        indices = [i for i, name in enumerate(self._splits) if name == split]
        return self._table.take(pa.array(indices))


def tracked(client: MlflowClient, run: UUID) -> list[Any]:
    experiments = [e.experiment_id for e in client.search_experiments()]
    return list(client.search_runs(experiments, f"tags.`mlteam.run_id` = '{run}'"))


def test_hand_built_model_is_scored_tracked_and_tested_once(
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

    result = mlteam(
        "run", "--data", titanic, "--brief", "Predict survival", "--package", HAND_BUILT
    )

    assert result.exit_code == 0, result.output
    assert "Status: succeeded" in result.output
    assert f"Validation: accuracy {validation:.6g}" in result.output
    assert claude.nodes() == []  # A hand-built package needs no agents.
    labels = expected.labels("validation").to_pylist()
    majority = max(labels.count(0), labels.count(1)) / len(labels)
    assert validation > majority  # It is a model, not a constant.

    # Postgres and MLflow, under the same run ID.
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
    [mlflow_run] = tracked(mlflow, run)
    assert mlflow_run.data.metrics["validation_accuracy"] == validation
    assert mlflow_run.data.params["run_key"] == record["run_key"]

    # The sealed test set: refused until approved, scored once, then refused again.
    refused = mlteam("final-test", run)
    assert refused.exit_code == 1
    assert "needs your approval to open the sealed test set" in refused.output
    assert mlteam("approve", run).exit_code == 0

    opened = mlteam("final-test", run)

    assert opened.exit_code == 0, opened.output
    test = expected.score("test")
    assert f"accuracy on test: {test:.6g} (higher is better)" in opened.output
    again = mlteam("final-test", run)
    assert again.exit_code == 1
    assert "already scored" in again.output
    assert [s["value"] for s in rows(db, "scores") if s["split"] == "test"] == [test]
    [mlflow_run] = tracked(mlflow, run)
    assert mlflow_run.data.metrics["test_accuracy"] == test


def test_package_that_looks_for_test_labels_is_blocked(
    titanic: Path, db: Engine, runs_root: Path, freeze: Freeze, tmp_path: Path
) -> None:
    freeze(titanic, TARGET)
    evaluation_dir = runs_root.parent / "evaluation"
    [sealed] = evaluation_dir.rglob("test.parquet")
    settings = load_settings()
    database, mlflow_url = make_url(settings.database_url.get_secret_value()), settings.mlflow_url
    probe = PROBE.format(
        target=TARGET,
        paths=[str(sealed), sealed.as_posix(), str(titanic), titanic.as_posix()],
        addresses=[
            ("1.1.1.1", 443),
            ("pypi.org", 443),
            ("www.kaggle.com", 443),
            ("host.docker.internal", database.port or 5432),
            ("host.docker.internal", urlparse(mlflow_url).port or 80),
        ],
    )
    snoop = tmp_path / "snoop"
    snoop.mkdir()
    honest = (HAND_BUILT / "predict.py").read_text(encoding="utf-8")
    (snoop / "predict.py").write_text(probe + honest, encoding="utf-8")
    (snoop / "requirements.txt").write_bytes((HAND_BUILT / "requirements.txt").read_bytes())
    expected = Expected(titanic, evaluation_dir, tmp_path).score("validation")

    result = mlteam("run", "--data", titanic, "--brief", "Predict survival", "--package", snoop)

    # Had the probe found anything, it would have failed the run with what it found.
    assert result.exit_code == 0, result.output
    assert "LEAK" not in result.output
    assert f"Validation: accuracy {expected:.6g}" in result.output
    [record] = rows(db, "runs")
    assert record["status"] == "succeeded"
