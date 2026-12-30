"""The evaluator, given real model packages, and ``mlteam evaluate``."""

import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, text
from typer.testing import CliRunner, Result

from agentic_ml_team import execution
from agentic_ml_team.cli import app
from agentic_ml_team.evaluator import EvaluationError, Evaluator
from agentic_ml_team.packages import build_package
from agentic_ml_team.worker import DockerWorker, Limits

pytestmark = pytest.mark.slow  # builds and runs Docker images

Build = Callable[..., str]

# Predicts x > 0, which is right except where the test data says otherwise.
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


@pytest.fixture(scope="module")
def build(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Build]:
    """Builds packages from the standard predictor with some lines added."""
    tags: list[str] = []

    def build(change: str = "") -> str:
        folder = tmp_path_factory.mktemp("package")
        (folder / "requirements.txt").write_text(f"pyarrow=={pa.__version__}\n")
        (folder / "predict.py").write_text(PREDICT.format(change=change))
        tags.append(f"mlteam-test:{uuid4().hex}")
        return build_package(folder, tags[-1])

    yield build
    subprocess.run(["docker", "image", "rm", "--force", *tags], capture_output=True)


@pytest.fixture
def table() -> pa.Table:
    x = np.arange(50) - 25
    y = (x > 0).astype(int)
    y[::10] = 1 - y[::10]  # The predictor gets every tenth row wrong.
    return pa.table({"x": x, "survived": y})


@pytest.fixture
def score(tmp_path: Path, table: pa.Table) -> Callable[[str], float]:
    evaluator = Evaluator(DockerWorker(), tmp_path / "work", Limits(512, 1, 60))
    return lambda package: evaluator.score(package, table, np.arange(50), "survived", "accuracy")


def test_score_is_right_and_repeatable(build: Build, score: Callable[[str], float]) -> None:
    package = build()

    assert score(package) == 0.9
    assert score(package) == 0.9


def test_predictions_may_come_in_any_order(build: Build, score: Callable[[str], float]) -> None:
    assert score(build("ids.reverse(); predictions.reverse()")) == 0.9


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("ids.pop(); predictions.pop()", "expected 50 predictions, got 49"),
        ("ids.append(50); predictions.append(1)", "expected 50 predictions, got 51"),
        ("ids[0] = ids[1]", "row IDs differ or repeat"),
        ("ids = [i + 1 for i in ids]", "row IDs differ or repeat"),
        ("predictions[0] = None", "missing values"),
        ("predictions = [float('nan')] * 50", "not finite"),
        ("predictions = ['1'] * 50", "both be numbers or both be text"),
        ("predictions = [0.5] * 50", "predictions cannot be scored"),
        ("raise SystemExit('no model')", "exited with code 1\nno model"),
        ("raise SystemExit(0)", "wrote no predictions file"),
        ("import os; os.symlink(args.input, args.output); raise SystemExit(0)", "wrote no pred"),
        ("open(args.output, 'w').write('x'); raise SystemExit(0)", "not valid Parquet"),
    ],
)
def test_bad_predictions_are_refused(
    build: Build, score: Callable[[str], float], change: str, reason: str
) -> None:
    with pytest.raises(EvaluationError, match=reason):
        score(build(change))


def test_package_sees_no_labels_and_no_network(build: Build, score: Callable[[str], float]) -> None:
    probe = """
import os, socket
assert table.column_names == ['x', 'mlteam_row_id'], table.column_names
assert os.listdir('/data') == ['input.parquet']
assert os.listdir('/output') == []
try:
    socket.create_connection(('1.1.1.1', 443), 3)
except OSError:
    pass
else:
    raise SystemExit('reached the network')
"""
    assert score(build(probe)) == 0.9


def test_row_order_gives_nothing_away(tmp_path: Path, build: Build) -> None:
    # Sorted by target, so a package that can undo the shuffle knows every label.
    labels = [0] * 25 + [1] * 25
    table = pa.table({"x": np.arange(50), "survived": labels})
    evaluator = Evaluator(DockerWorker(), tmp_path / "work", Limits(512, 1, 60))

    def score(change: str) -> float:
        return evaluator.score(build(change), table, np.arange(50), "survived", "accuracy")

    # The seed the evaluator used to shuffle with. Guessing at random scores this high less
    # than once in a million runs.
    known = [labels[i] for i in np.random.default_rng(0).permutation(50)]
    assert score(f"predictions = {known}") < 0.86

    orders = set()
    for _ in range(2):
        with pytest.raises(EvaluationError) as error:
            score("raise SystemExit(str(table.column('x').to_pylist()))")
        orders.add(str(error.value))
    assert len(orders) == 2


def mlteam(*args: str) -> Result:
    return CliRunner().invoke(app, args)


@pytest.fixture
def data(tmp_path: Path, table: pa.Table) -> Path:
    path = tmp_path / "titanic.parquet"
    pq.write_table(table, path)
    return path


@pytest.fixture
def run_key(db: Engine, runs_root: Path, data: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A run on frozen data whose step left the standard predictor as its package."""
    step = f"""
from pathlib import Path
folder = Path('/output/package')
folder.mkdir()
(folder / 'predict.py').write_text({PREDICT.format(change="")!r})
(folder / 'requirements.txt').write_text('pyarrow=={pa.__version__}')
"""
    monkeypatch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-c", step))
    assert freeze(data).exit_code == 0
    result = mlteam("run", "--data", str(data), "--brief", "b")
    assert result.exit_code == 0, result.output
    with db.connect() as connection:
        return str(connection.execute(text("SELECT run_key FROM runs")).scalar_one())


def freeze(data: Path, metric: str = "accuracy", target: str = "survived") -> Result:
    return mlteam("freeze", "--data", str(data), "--target", target, "--metric", metric)


def evaluate(run_key: str, data: Path, package: str) -> Result:
    return mlteam("evaluate", run_key, "--data", str(data), "--package", package)


def scores(db: Engine) -> list[tuple[str, str, float]]:
    with db.connect() as connection:
        found = connection.execute(text("SELECT split, metric, value FROM scores"))
        return [(row.split, row.metric, row.value) for row in found]


def test_one_validation_score_is_recorded(
    db: Engine, run_key: str, data: Path, build: Build
) -> None:
    with db.begin() as connection:
        package = connection.execute(text("SELECT package FROM runs")).scalar_one()
        connection.execute(text("DELETE FROM evaluation_rules"))
    early = evaluate(run_key, data, package)
    assert early.exit_code == 1
    assert "mlteam freeze" in early.output
    assert freeze(data).exit_code == 0

    first = evaluate(run_key, data, package)

    assert first.exit_code == 0, first.output
    [(split, metric, value)] = scores(db)
    assert (split, metric) == ("validation", "accuracy")
    assert f"accuracy on validation: {value:.6g} (higher is better)" in first.output
    assert "already scored" in evaluate(run_key, data, package).output
    other = evaluate(run_key, data, build("predictions = [1] * len(ids)"))
    assert other.exit_code == 1
    assert "different model package" in other.output
    assert scores(db) == [(split, metric, value)]


def test_frozen_rules_cannot_change(db: Engine, run_key: str, data: Path, build: Build) -> None:
    # The run ended by scoring its package on validation; nothing below may add to that.
    ran = scores(db)
    assert ran == [("validation", "accuracy", 0.9)]
    assert freeze(data).exit_code == 0
    assert "already frozen" in freeze(data).output
    changed = freeze(data, metric="roc_auc")
    assert changed.exit_code == 1
    assert "other rules" in changed.output

    [manifest] = (data.parent / "evaluation").rglob("split.parquet")
    splits = pq.read_table(manifest).column("split").to_pylist()
    assert [splits.count(s) for s in ("train", "validation", "test")] == [30, 10, 10]
    pq.write_table(pa.table({"split": splits[::-1]}), manifest)

    result = evaluate(run_key, data, build())

    assert result.exit_code == 1
    assert "manifest has changed" in result.output
    assert scores(db) == ran


@pytest.mark.parametrize(
    ("target", "metric", "reason"),
    [
        ("nope", "accuracy", "no column nope"),
        ("survived", "nope", "unknown metric"),
        ("x", "roc_auc", "does not suit"),
    ],
)
def test_unsuitable_rules_are_refused(
    db: Engine, runs_root: Path, data: Path, target: str, metric: str, reason: str
) -> None:
    result = freeze(data, metric, target)

    assert result.exit_code == 1
    assert reason in result.output
    assert freeze(data).exit_code == 0


def test_other_data_and_unknown_packages_are_refused(
    db: Engine, run_key: str, data: Path, build: Build
) -> None:
    # The run ended by scoring its package on validation; nothing below may add to that.
    ran = scores(db)
    assert ran == [("validation", "accuracy", 0.9)]
    freeze(data)
    assert "no model package" in evaluate(run_key, data, "mlteam-test:missing").output
    pq.write_table(pa.table({"x": [1] * 50, "survived": [1] * 50}), data)
    assert "not the version" in evaluate(run_key, data, build()).output
    assert scores(db) == ran


def test_package_command_builds_a_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql://unused")
    folder = tmp_path / "model"
    folder.mkdir()
    assert "has no predict.py" in mlteam("package", str(folder), "--tag", "x").output

    (folder / "predict.py").write_text("print('hello')")
    (folder / "requirements.txt").write_text("")
    tag = f"mlteam-test:{uuid4().hex}"
    result = mlteam("package", str(folder), "--tag", tag)
    try:
        assert result.exit_code == 0, result.output
        output = subprocess.run(["docker", "run", "--rm", tag], capture_output=True, text=True)
        assert output.stdout == "hello\n"
    finally:
        subprocess.run(["docker", "image", "rm", "--force", tag], capture_output=True)
