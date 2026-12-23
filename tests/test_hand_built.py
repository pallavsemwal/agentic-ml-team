"""``mlteam run --package``: a hand-built model package, run and scored like the agents' own."""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, text
from typer.testing import CliRunner, Result

from agentic_ml_team.cli import app
from agentic_ml_team.packages import hand_built_argument
from fake_claude import FakeClaude

Freeze = Callable[[Path, str], None]

# Predicts x > 0, which is wrong for every tenth row of the data.
PREDICT = """
import argparse, pyarrow as pa, pyarrow.parquet as pq
parser = argparse.ArgumentParser()
parser.add_argument('--input'); parser.add_argument('--output')
args = parser.parse_args()
table = pq.read_table(args.input)
predictions = [int(x > 0) for x in table.column('x').to_pylist()]
pq.write_table(
    pa.table({'mlteam_row_id': table.column('mlteam_row_id'), 'prediction': predictions}),
    args.output,
)
"""


@pytest.fixture
def data(tmp_path: Path, freeze: Freeze) -> Path:
    x = np.arange(50) - 25
    y = (x > 0).astype(int)
    y[::10] = 1 - y[::10]
    path = tmp_path / "titanic.parquet"
    pq.write_table(pa.table({"x": x, "survived": y}), path)
    freeze(path, "survived")
    return path


@pytest.fixture
def package(tmp_path: Path) -> Path:
    folder = tmp_path / "hand-built"
    folder.mkdir()
    (folder / "predict.py").write_text(PREDICT, encoding="utf-8")
    (folder / "requirements.txt").write_text(f"pyarrow=={pa.__version__}\n", encoding="utf-8")
    return folder


def mlteam_run(data: Path, *extra: str | Path) -> Result:
    args = ["run", "--data", data, "--brief", "Predict survival", *extra]
    return CliRunner().invoke(app, [str(arg) for arg in args])


def rows(db: Engine, table: str) -> list[dict[str, Any]]:
    with db.connect() as connection:
        return [dict(row) for row in connection.execute(text(f"SELECT * FROM {table}")).mappings()]


def validation_score(data: Path) -> float:
    """The accuracy of x > 0 on the rows the split manifest set aside for validation."""
    [manifest] = (data.parent / "evaluation").rglob("split.parquet")
    table = pq.read_table(data).append_column("split", pq.read_table(manifest).column("split"))
    held_out = [row for row in table.to_pylist() if row["split"] == "validation"]
    assert held_out
    return sum(int(row["x"] > 0) == row["survived"] for row in held_out) / len(held_out)


def test_package_is_run_and_scored_without_agents(
    db: Engine, runs_root: Path, data: Path, package: Path, claude: FakeClaude
) -> None:
    result = mlteam_run(data, "--package", package)

    assert result.exit_code == 0, result.output
    assert claude.nodes() == []
    [run] = rows(db, "runs")
    assert run["status"] == "succeeded"
    dataset, hypothesis, seed, rung = run["run_key"].split("/")
    assert (dataset.split("@")[0], seed, rung) == ("titanic", "s42", "full")
    assert hypothesis.startswith("hand-")
    assert len(hypothesis) == len("hand-") + 12
    left = runs_root / str(run["id"]) / "outputs" / "attempt-1" / "package"
    assert sorted(p.name for p in left.iterdir()) == ["predict.py", "requirements.txt"]
    assert (left / "predict.py").read_text(encoding="utf-8") == PREDICT
    [score] = rows(db, "scores")
    assert (score["run_id"], score["package"]) == (run["id"], run["package"])
    assert score["value"] == validation_score(data)
    assert f"Validation: accuracy {validation_score(data):.6g}" in result.output


def test_same_package_reports_the_run_and_a_changed_one_is_a_new_run(
    db: Engine, runs_root: Path, data: Path, package: Path, claude: FakeClaude
) -> None:
    assert mlteam_run(data, "--package", package).exit_code == 0

    repeated = mlteam_run(data, "--package", package)

    assert repeated.exit_code == 0, repeated.output
    assert "Run already exists" in repeated.output
    assert len(rows(db, "runs")) == 1

    (package / "predict.py").write_text(PREDICT + "# changed\n", encoding="utf-8")
    changed = mlteam_run(data, "--package", package)

    assert changed.exit_code == 0, changed.output
    assert "Created run" in changed.output
    first, second = sorted(rows(db, "runs"), key=lambda run: run["created_at"])
    assert first["run_key"] != second["run_key"]
    assert first["package"] != second["package"]
    assert len(rows(db, "scores")) == 2
    assert claude.nodes() == []

    agents = mlteam_run(data)

    assert agents.exit_code == 0, agents.output
    assert sum("/h000/" in run["run_key"] for run in rows(db, "runs")) == 1
    assert claude.nodes() == ["detect", "baseline"]


def test_files_reach_the_job_as_one_unescaped_argument_of_the_measured_size(
    db: Engine,
    runs_root: Path,
    data: Path,
    package: Path,
    claude: FakeClaude,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Quotes and backslashes are what JSON and Windows command lines escape, each doubling them.
    # Passed as JSON, these files would make a command line of about 33,000 characters.
    predict = PREDICT + "# " + '"\\' * 4000 + "\n"
    (package / "predict.py").write_text(predict, encoding="utf-8")
    files = {p.name: p.read_bytes().decode("utf-8") for p in package.iterdir()}
    argument = hand_built_argument(files)
    assert re.fullmatch(r"[A-Za-z0-9+/=]+", argument)
    monkeypatch.setenv("MLTEAM_HAND_BUILT_MAX_BYTES", str(len(argument)))

    result = mlteam_run(data, "--package", package)

    assert result.exit_code == 0, result.output
    [run] = rows(db, "runs")
    left = runs_root / str(run["id"]) / "outputs" / "attempt-1" / "package"
    assert (left / "predict.py").read_text(encoding="utf-8") == predict
    assert rows(db, "scores")[0]["value"] == validation_score(data)

    monkeypatch.setenv("MLTEAM_HAND_BUILT_MAX_BYTES", str(len(argument) - 1))
    (package / "predict.py").write_text(predict + "\n", encoding="utf-8")
    refused = mlteam_run(data, "--package", package)
    assert refused.exit_code == 1
    assert "(MLTEAM_HAND_BUILT_MAX_BYTES)" in refused.output


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda folder: (folder / "predict.py").unlink(), "has no predict.py"),
        (lambda folder: (folder / "requirements.txt").unlink(), "has no requirements.txt"),
        (lambda folder: (folder / "models").mkdir(), "models in"),
        (lambda folder: (folder / "weights.bin").write_bytes(b"\xff\xfe\x00"), "not UTF-8 text"),
        (
            lambda folder: (folder / "notes.txt").write_text("x" * 300, encoding="utf-8"),
            "the most is 300 (MLTEAM_HAND_BUILT_MAX_BYTES)",
        ),
    ],
)
def test_unusable_packages_are_refused_before_a_run_starts(
    db: Engine,
    runs_root: Path,
    data: Path,
    package: Path,
    claude: FakeClaude,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[Path], object],
    reason: str,
) -> None:
    monkeypatch.setenv("MLTEAM_HAND_BUILT_MAX_BYTES", "300")
    (package / "predict.py").write_text("print('small')\n", encoding="utf-8")
    change(package)

    result = mlteam_run(data, "--package", package)

    assert result.exit_code == 1
    assert reason in result.output
    assert rows(db, "runs") == []
    assert claude.nodes() == []
