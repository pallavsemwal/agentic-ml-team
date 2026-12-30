"""The sealed test set: scored once, after the user approves, with its labels out of reach."""

import getpass
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError
from typer.testing import CliRunner, Result

from agentic_ml_team import execution
from agentic_ml_team.cli import app

pytestmark = pytest.mark.slow  # uses Postgres and Docker

Freeze = Callable[[Path, str], None]
StartRun = Callable[..., str]

# Predicts x > 0, which is wrong for every tenth row of the data.
PREDICT = """
import argparse, pyarrow as pa, pyarrow.parquet as pq
parser = argparse.ArgumentParser()
parser.add_argument('--input'); parser.add_argument('--output')
args = parser.parse_args()
table = pq.read_table(args.input)
ids = table.column('mlteam_row_id').to_pylist()
predictions = [int(x > 0) for x in table.column('x').to_pylist()]
{change}
pq.write_table(pa.table({{'mlteam_row_id': ids, 'prediction': predictions}}), args.output)
"""


@pytest.fixture
def data(tmp_path: Path) -> Path:
    x = np.arange(50) - 25
    y = (x > 0).astype(int)
    y[::10] = 1 - y[::10]
    path = tmp_path / "titanic.parquet"
    pq.write_table(pa.table({"x": x, "survived": y}), path)
    return path


@pytest.fixture
def start_run(data: Path, freeze: Freeze, monkeypatch: pytest.MonkeyPatch) -> StartRun:
    """Runs a step that leaves the standard predictor, with some lines added, as its package."""

    def start(change: str = "", seed: int = 42) -> str:
        step = f"""
from pathlib import Path
folder = Path('/output/package')
folder.mkdir()
(folder / 'predict.py').write_text({PREDICT.format(change=change)!r})
(folder / 'requirements.txt').write_text('pyarrow=={pa.__version__}')
"""
        monkeypatch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-c", step))
        freeze(data, "survived")
        result = mlteam("run", "--data", str(data), "--brief", "b", "--seed", str(seed))
        assert result.exit_code == 0, result.output
        [run_key] = [line.split()[-1] for line in result.output.splitlines() if "Run key:" in line]
        return run_key

    return start


def mlteam(*args: str) -> Result:
    return CliRunner().invoke(app, args)


def rows(db: Engine, table: str) -> list[dict[str, Any]]:
    with db.connect() as connection:
        return [dict(row) for row in connection.execute(text(f"SELECT * FROM {table}")).mappings()]


def scores(db: Engine, split: str) -> list[dict[str, Any]]:
    return [score for score in rows(db, "scores") if score["split"] == split]


def check_validation_scores(db: Engine) -> None:
    """Each run has exactly one validation score, from its own package: ``mlteam run`` ends by
    scoring it. Test scores are counted apart from these.
    """
    packages = {run["id"]: run["package"] for run in rows(db, "runs")}
    validation = scores(db, "validation")
    assert sorted(str(s["run_id"]) for s in validation) == sorted(str(r) for r in packages)
    assert all(s["package"] == packages[s["run_id"]] for s in validation)


def sealed_rows(data: Path) -> list[dict[str, Any]]:
    """The rows the split manifest set aside for testing."""
    [manifest] = (data.parent / "evaluation").rglob("split.parquet")
    table = pq.read_table(data).append_column("split", pq.read_table(manifest).column("split"))
    test = [row for row in table.to_pylist() if row["split"] == "test"]
    assert len(test) == 10
    return test


def expected_score(data: Path) -> float:
    """The standard predictor's accuracy on the rows the split manifest set aside for testing."""
    test = sealed_rows(data)
    return sum(int(row["x"] > 0) == row["survived"] for row in test) / len(test)


def test_test_score_needs_an_approval_and_happens_once(
    db: Engine, start_run: StartRun, data: Path
) -> None:
    run_key = start_run()
    [run] = rows(db, "runs")
    assert "approval" not in mlteam("status", run_key).output

    for _ in range(2):
        refused = mlteam("final-test", run_key)
        assert refused.exit_code == 1
        assert "needs your approval to open the sealed test set" in refused.output
        assert f"mlteam approve {run_key}" in refused.output
    assert scores(db, "test") == []
    check_validation_scores(db)
    [request] = rows(db, "decisions")
    assert request["verdict"] is None
    status = mlteam("status", run_key)
    assert "Waiting for your approval to open the sealed test set" in status.output
    assert f"mlteam approve {run_key}" in status.output

    approved = mlteam("approve", run_key)

    assert approved.exit_code == 0, approved.output
    [decision] = rows(db, "decisions")
    assert (decision["verdict"], decision["decided_by"]) == ("approved", getpass.getuser())
    assert (decision["gate"], decision["subject"]) == ("open_test_set", run["package"])
    assert decision["run_id"] == run["id"]
    assert abs(datetime.now(UTC) - decision["decided_at"]) < timedelta(minutes=1)
    assert "Waiting" not in mlteam("status", run_key).output
    assert scores(db, "test") == []
    check_validation_scores(db)

    scored = mlteam("final-test", run_key)

    assert scored.exit_code == 0, scored.output
    expected = expected_score(data)
    assert f"accuracy on test: {expected:.6g} (higher is better)" in scored.output
    [score] = scores(db, "test")
    check_validation_scores(db)
    assert (score["split"], score["value"]) == ("test", expected)
    assert score["package"] == run["package"]

    again = mlteam("final-test", run_key)
    assert again.exit_code == 1
    assert "already scored" in again.output
    assert scores(db, "test") == [score]
    check_validation_scores(db)


def test_rejection_keeps_the_test_set_sealed(db: Engine, start_run: StartRun) -> None:
    run_key = start_run()
    for command in ("approve", "reject"):
        nothing = mlteam(command, run_key)
        assert nothing.exit_code == 1
        assert "not waiting for an approval" in nothing.output
    mlteam("final-test", run_key)

    rejected = mlteam("reject", run_key)

    assert rejected.exit_code == 0, rejected.output
    assert "not waiting" in mlteam("approve", run_key).output
    assert mlteam("final-test", run_key).exit_code == 1
    assert scores(db, "test") == []
    check_validation_scores(db)
    assert [d["verdict"] for d in rows(db, "decisions")] == ["rejected", None]


def test_one_test_score_for_all_runs_on_the_same_data(db: Engine, start_run: StartRun) -> None:
    first, second = start_run(), start_run(seed=7)
    for run_key in (first, second):
        assert mlteam("final-test", run_key).exit_code == 1
    assert mlteam("approve", first).exit_code == 0
    # An approval is for one run only.
    assert "needs your approval" in mlteam("final-test", second).output
    assert mlteam("approve", second).exit_code == 0
    assert mlteam("final-test", first).exit_code == 0

    refused = mlteam("final-test", second)

    assert refused.exit_code == 1
    assert "already scored" in refused.output
    [score] = scores(db, "test")
    check_validation_scores(db)
    assert len(scores(db, "validation")) == 2
    # Postgres refuses a second one too, whatever the code does.
    [other] = [run["id"] for run in rows(db, "runs") if run["id"] != score["run_id"]]
    with (
        pytest.raises(IntegrityError, match="only in the transaction that opens"),
        db.begin() as connection,
    ):
        connection.execute(
            text(
                "INSERT INTO scores SELECT :run, split, package, metric, value,"
                " created_at, data_hash FROM scores WHERE split = 'test'"
            ),
            {"run": other},
        )


def test_racing_requests_score_the_test_set_once(db: Engine, start_run: StartRun) -> None:
    run_key = start_run("import time; time.sleep(8)")
    mlteam("final-test", run_key)
    assert mlteam("approve", run_key).exit_code == 0

    script = "from agentic_ml_team.cli import app; app()"
    racers = [
        subprocess.Popen(
            [sys.executable, "-c", script, "final-test", run_key],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=os.environ.copy(),
        )
        for _ in range(3)
    ]
    outputs = [racer.communicate(timeout=120)[0] for racer in racers]

    assert sorted(racer.returncode for racer in racers) == [0, 1, 1], outputs
    assert sum("accuracy on test" in output for output in outputs) == 1
    assert sum("right now" in o or "already scored" in o for o in outputs) == 2, outputs
    assert len(scores(db, "test")) == 1
    check_validation_scores(db)
    assert len(scores(db, "validation")) == 1


def test_package_cannot_find_test_labels_or_reach_the_network(
    db: Engine, start_run: StartRun, data: Path
) -> None:
    probe = """
import os, socket
found = []
if table.column_names != ['x', 'mlteam_row_id']:
    found.append(f'columns {table.column_names}')
for folder, _, names in os.walk('/'):
    if folder.startswith(('/proc', '/sys')):
        continue
    for name in names:
        path = os.path.join(folder, name)
        if name.endswith(('.parquet', '.csv')) and not path.startswith('/usr/local/lib/python'):
            found.append(path)
if found != ['/data/input.parquet']:
    raise SystemExit(f'found {found}')
for address in (('1.1.1.1', 443), ('host.docker.internal', 5433)):
    try:
        socket.create_connection(address, 3)
    except OSError:
        continue
    raise SystemExit(f'reached {address}')
"""
    run_key = start_run(probe)
    mlteam("final-test", run_key)
    mlteam("approve", run_key)

    result = mlteam("final-test", run_key)

    assert result.exit_code == 0, result.output
    assert f"accuracy on test: {expected_score(data):.6g} " in result.output


def test_failed_package_does_not_use_up_the_test_set(
    db: Engine, start_run: StartRun, data: Path, freeze: Freeze
) -> None:
    # `mlteam run` scores the package on validation, so a package that always failed would fail
    # the run there, and could never be approved. This one fails only on the test rows: the run
    # succeeds, and the failure comes at final-test, after approval.
    freeze(data, "survived")
    test_x = sorted(row["x"] for row in sealed_rows(data))
    run_key = start_run(
        f"if set(table.column('x').to_pylist()) & set({test_x}): raise SystemExit('no model')"
    )
    [run] = rows(db, "runs")
    assert run["status"] == "succeeded"
    check_validation_scores(db)
    assert len(scores(db, "validation")) == 1
    mlteam("final-test", run_key)
    assert mlteam("approve", run_key).exit_code == 0

    for _ in range(2):
        result = mlteam("final-test", run_key)
        assert result.exit_code == 1
        assert "no model" in result.output
    assert scores(db, "test") == []
    check_validation_scores(db)
    # The approval still stands, and nothing new was asked for.
    [decision] = rows(db, "decisions")
    assert (decision["verdict"], decision["subject"]) == ("approved", run["package"])
    assert "Waiting" not in mlteam("status", run_key).output


def test_changed_test_rows_are_refused(db: Engine, start_run: StartRun, data: Path) -> None:
    run_key = start_run()
    [sealed] = (data.parent / "evaluation").rglob("test.parquet")
    pq.write_table(pq.read_table(data), sealed)

    result = mlteam("final-test", run_key)

    assert result.exit_code == 1
    assert "test rows have changed since they were frozen" in result.output
    assert rows(db, "decisions") == []


def test_data_frozen_before_sealing_is_sealed_by_freezing_again(
    db: Engine, start_run: StartRun, data: Path, freeze: Freeze
) -> None:
    run_key = start_run()
    [sealed] = (data.parent / "evaluation").rglob("test.parquet")
    original = pq.read_table(sealed)
    sealed.unlink()
    with db.begin() as connection:
        connection.execute(text("UPDATE evaluation_rules SET test_hash = NULL"))
    assert "Repeat its mlteam freeze command" in mlteam("final-test", run_key).output

    freeze(data, "survived")

    assert pq.read_table(sealed).equals(original)
    assert "needs your approval" in mlteam("final-test", run_key).output
