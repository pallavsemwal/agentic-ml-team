"""A run trains on the training rows only, and is scored by the package it produced itself."""

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, text
from typer.testing import CliRunner, Result

from agentic_ml_team import execution
from agentic_ml_team.cli import app
from agentic_ml_team.packages import build_package

pytestmark = pytest.mark.slow  # uses Postgres and Docker

Freeze = Callable[[Path, str], None]

PREDICT = """
import argparse, pyarrow as pa, pyarrow.parquet as pq
parser = argparse.ArgumentParser()
parser.add_argument('--input'); parser.add_argument('--output')
args = parser.parse_args()
ids = pq.read_table(args.input).column('mlteam_row_id')
pq.write_table(pa.table({'mlteam_row_id': ids, 'prediction': [1] * len(ids)}), args.output)
"""
REQUIREMENTS = f"pyarrow=={pa.__version__}\n"

# A step that trains nothing but leaves a model package behind.
PRODUCE_PACKAGE = f"""
from pathlib import Path
folder = Path('/output/package')
folder.mkdir()
(folder / 'predict.py').write_text({PREDICT!r})
(folder / 'requirements.txt').write_text({REQUIREMENTS!r})
"""


@pytest.fixture
def data(tmp_path: Path) -> Path:
    path = tmp_path / "titanic.parquet"
    pq.write_table(pa.table({"x": np.arange(50), "survived": np.arange(50) % 2}), path)
    return path


@pytest.fixture
def step(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    def set_step(code: str) -> None:
        monkeypatch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-c", code))

    return set_step


def mlteam(*args: str) -> Result:
    return CliRunner().invoke(app, args)


def mlteam_run(data: Path, *extra: str) -> Result:
    return mlteam("run", "--data", str(data), "--brief", "b", *extra)


def row(db: Engine) -> dict[str, Any]:
    with db.connect() as connection:
        return dict(connection.execute(text("SELECT * FROM runs")).mappings().one())


def scores(db: Engine) -> list[tuple[str, str]]:
    with db.connect() as connection:
        found = connection.execute(text("SELECT split, package FROM scores"))
        return [(score.split, score.package) for score in found]


def count(db: Engine, table: str) -> int:
    with db.connect() as connection:
        return int(connection.execute(text(f"SELECT count(*) FROM {table}")).scalar_one())


def test_run_sees_only_the_training_rows(
    db: Engine, runs_root: Path, data: Path, freeze: Freeze, step: Callable[[str], None]
) -> None:
    freeze(data, "survived")
    step("import shutil; shutil.copytree('/data', '/output/seen')")

    result = mlteam_run(data)

    assert result.exit_code == 0, result.output
    [seen] = (runs_root / str(row(db)["id"]) / "outputs" / "attempt-1" / "seen").iterdir()
    [manifest] = (runs_root.parent / "evaluation").rglob("split.parquet")
    splits = pq.read_table(manifest).column("split").to_pylist()
    table = pq.read_table(seen)
    assert table.column_names == ["x", "survived"]
    assert table.column("x").to_pylist() == [x for x, s in enumerate(splits) if s == "train"]
    assert table.num_rows == 30


def test_training_rows_do_not_list_categories_of_other_rows(
    db: Engine, runs_root: Path, tmp_path: Path, freeze: Freeze, step: Callable[[str], None]
) -> None:
    data = tmp_path / "cities.parquet"
    cities = pa.array([f"city-{i}" for i in range(50)]).dictionary_encode()
    pq.write_table(pa.table({"city": cities, "survived": np.arange(50) % 2}), data)
    freeze(data, "survived")
    step("import shutil; shutil.copytree('/data', '/output/seen')")

    assert mlteam_run(data).exit_code == 0
    [seen] = runs_root.rglob("seen/*")
    column = pq.read_table(seen).column("city").combine_chunks()
    listed = column.dictionary if pa.types.is_dictionary(column.type) else column
    assert len(column) == 30
    assert set(listed.to_pylist()) == set(column.to_pylist())


def test_data_must_be_frozen_before_a_run(db: Engine, runs_root: Path, data: Path) -> None:
    result = mlteam_run(data)

    assert result.exit_code == 1
    assert "mlteam freeze" in result.output
    assert count(db, "runs") == 0
    assert not runs_root.exists()


def test_retry_also_needs_frozen_data(
    db: Engine, runs_root: Path, data: Path, freeze: Freeze, step: Callable[[str], None]
) -> None:
    freeze(data, "survived")
    step("raise SystemExit(1)")
    mlteam_run(data)
    with db.begin() as connection:
        connection.execute(text("DELETE FROM evaluation_rules"))

    result = mlteam_run(data, "--retry")

    assert result.exit_code == 1
    assert "mlteam freeze" in result.output
    assert (row(db)["attempt"], row(db)["status"]) == (1, "failed")


def test_changed_training_rows_are_refused(
    db: Engine, runs_root: Path, data: Path, freeze: Freeze
) -> None:
    freeze(data, "survived")
    [training] = (runs_root.parent / "evaluation").rglob("train.parquet")
    pq.write_table(pq.read_table(data), training)

    result = mlteam_run(data)

    assert result.exit_code == 1
    assert "have changed since they were frozen" in result.output


def test_only_the_package_the_run_produced_is_scored(
    db: Engine,
    runs_root: Path,
    data: Path,
    tmp_path: Path,
    freeze: Freeze,
    step: Callable[[str], None],
) -> None:
    freeze(data, "survived")
    step(PRODUCE_PACKAGE)
    assert mlteam_run(data).exit_code == 0
    run = row(db)
    # The run ended by scoring the package it produced, on validation.
    assert scores(db) == [("validation", run["package"])]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "predict.py").write_text(PREDICT + "# trained elsewhere\n")
    (elsewhere / "requirements.txt").write_text(REQUIREMENTS)
    tag = f"mlteam-test:{uuid4().hex}"
    build_package(elsewhere, tag)
    try:
        foreign = mlteam("evaluate", run["run_key"], "--data", str(data), "--package", tag)
    finally:
        subprocess.run(["docker", "image", "rm", "--force", tag], capture_output=True)

    assert foreign.exit_code == 1, foreign.output
    assert "different model package" in foreign.output
    assert scores(db) == [("validation", run["package"])]

    own = mlteam("evaluate", run["run_key"], "--data", str(data))

    assert own.exit_code == 0, own.output
    assert "already scored" in own.output
    assert scores(db) == [("validation", run["package"])]


def test_run_without_a_package_cannot_be_scored(
    db: Engine, runs_root: Path, data: Path, freeze: Freeze, step: Callable[[str], None]
) -> None:
    freeze(data, "survived")
    step("print('trained nothing, and left no package')")
    ran = mlteam_run(data)
    assert ran.exit_code == 0, ran.output
    assert row(db)["package"] is None
    assert "Validation: none, as the run produced no model package" in ran.output
    assert count(db, "scores") == 0

    result = mlteam("evaluate", row(db)["run_key"], "--data", str(data))

    assert result.exit_code == 1
    assert "did not produce a model package" in result.output
    assert count(db, "scores") == 0


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("import os; os.mkdir('/output/package')", "has no predict.py"),
        (PRODUCE_PACKAGE.replace("pyarrow==", "no-such-package-mlteam=="), "did not build"),
        ("import os; os.symlink('/data', '/output/package')", "not a regular folder"),
    ],
)
def test_run_with_a_broken_package_fails(
    db: Engine,
    runs_root: Path,
    data: Path,
    freeze: Freeze,
    step: Callable[[str], None],
    code: str,
    reason: str,
) -> None:
    freeze(data, "survived")
    step(code)

    result = mlteam_run(data)

    assert result.exit_code == 1
    assert (row(db)["status"], row(db)["package"]) == ("failed", None)
    assert reason in row(db)["status_reason"]
