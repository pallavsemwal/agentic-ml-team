"""Cross-validation in ``mlteam run``: a job per fold and seed, its losses, and champion 1.

The training job is a small stand-in for AutoGluon, in local mode, so these need no Docker and
install only pyarrow. ``test_autogluon_baseline`` runs the real one.
"""

import json
import shutil
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner, Result

from agentic_ml_team import baseline, cross_validation, graph, jobs
from agentic_ml_team.cli import app
from agentic_ml_team.cross_validation import code_commit, loss_table
from agentic_ml_team.evaluator import Evaluator
from agentic_ml_team.execution import Executor
from agentic_ml_team.local import LocalPackages, LocalWorker
from agentic_ml_team.store import Run
from agentic_ml_team.thresholds import NoiseRule
from agentic_ml_team.ui import page, queries
from agentic_ml_team.worker import Job, JobState, JobStatus
from fake_claude import FakeClaude, Reply

pytestmark = pytest.mark.slow  # uses Postgres

FOLDS, SEEDS = 2, 2
FROZEN_SEEDS = 3  # A run uses the first SEEDS of them.
GONE = JobStatus(JobState.FAILED, "it vanished", lost=True)
CHOICE = {
    "preset": "medium_quality",
    "time_limit_s": 5,
    "drop_columns": [],
    "reason": "a fast preset is enough",
}

# "Trains" by counting how often y is 1 for each x, nudged by the seed. A file named fail-<seed>
# next to the test's data makes that seed's training fail; FLAGS is replaced with its folder. One
# named slow-<seed> makes it report that the time limit cut it off.
TRAIN = """
import json, os, shutil, sys
from pathlib import Path
import pyarrow.parquet as pq
here, output = Path(__file__).parent, Path(os.environ["MLTEAM_JOB_OUTPUT"])
[data] = Path(os.environ["MLTEAM_JOB_DATA"]).iterdir()
settings = json.loads((here / "settings.json").read_text())
seed = settings.get("seed", 0)
if (Path(FLAGS) / f"fail-{seed}").exists():
    sys.exit("no luck with this seed")
rows = pq.read_table(data).to_pylist()
model = {"ids": [row["id"] for row in rows], "metric": settings["metric"]}
for x in (0, 1):
    of_x = [row["survived"] for row in rows if row["x"] == x]
    model[str(x)] = (sum(of_x) + 1) / (len(of_x) + 2) * (1 - seed / 10000)
package = output / "package"
package.mkdir()
slow = (Path(FLAGS) / f"slow-{seed}").exists()
(output / "metrics.json").write_text(json.dumps({"hit_time_limit": int(slow)}))
(package / "model.json").write_text(json.dumps(model))
for name in ("predict.py", "requirements.txt"):
    shutil.copyfile(here / name, package / name)
"""
PREDICT = """
import argparse, json
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
parser = argparse.ArgumentParser()
for name in ("--input", "--output", "--artifacts"):
    parser.add_argument(name)
args = parser.parse_args()
model = json.loads((Path(args.artifacts or Path(__file__).parent) / "model.json").read_text())
table = pq.read_table(args.input)
assert "survived" not in table.column_names
assert not set(model["ids"]) & set(table.column("id").to_pylist()), "trained on these rows"
ones = [model[str(x)] for x in table.column("x").to_pylist()]
out = {"mlteam_row_id": table.column("mlteam_row_id")}
if args.artifacts:
    out |= {"probability_0": [1 - p for p in ones], "probability_1": ones}
else:
    out["prediction"] = [int(p > 0.5) for p in ones]
pq.write_table(pa.table(out), args.output)
"""


@pytest.fixture(scope="module")
def environments(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Where local mode installs pyarrow, once for all the tests here."""
    folder = tmp_path_factory.mktemp("envs")
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def data(
    tmp_path: Path,
    environments: Path,
    runs_root: Path,
    freeze: Callable[[Path, str], None],
    claude: FakeClaude,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    """Frozen data, in local mode, with the stand-in for AutoGluon."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "train.py").write_text(TRAIN.replace("FLAGS", repr(str(tmp_path))))
    (scripts / "predict.py").write_text(PREDICT)
    (scripts / "requirements.txt").write_text(f"pyarrow=={pa.__version__}\n")
    monkeypatch.setattr(baseline, "_FOLDER", scripts)
    create = LocalPackages.__init__

    def shared(self: LocalPackages, root: Path) -> None:
        create(self, root)
        self._environments = environments

    monkeypatch.setattr(LocalPackages, "__init__", shared)
    monkeypatch.setenv("MLTEAM_WORKER_BACKEND", "local")
    monkeypatch.setenv("MLTEAM_BASELINE", "autogluon")
    monkeypatch.setenv("MLTEAM_N_FOLDS", str(FOLDS))
    monkeypatch.setenv("MLTEAM_N_SEEDS", str(FROZEN_SEEDS))
    monkeypatch.setenv("MLTEAM_CV_SEEDS", str(SEEDS))
    monkeypatch.setenv("MLTEAM_THRESHOLD_MIN_SEEDS", str(SEEDS))
    for name in ("DETECT", "BASELINE"):  # whatever .env says
        monkeypatch.setenv(f"MLTEAM_{name}_MODEL", "claude-sonnet-5-5")
    claude.script("baseline", *[Reply(CHOICE)] * 2)

    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, 60)
    y = x ^ (rng.random(60) < 0.2)
    path = tmp_path / "titanic.parquet"
    pq.write_table(pa.table({"id": np.arange(60), "x": x, "survived": y.astype(int)}), path)
    freeze(path, "survived")
    yield path
    shutil.rmtree(runs_root / ".local", ignore_errors=True)


def mlteam(*args: str) -> Result:
    return CliRunner().invoke(app, args)


def run(data: Path, *extra: str) -> Result:
    return mlteam("run", "--data", str(data), "--brief", "Predict survival", *extra)


def query(db: Engine, sql: str) -> list[dict[str, Any]]:
    with db.connect() as connection:
        return [dict(row) for row in connection.execute(text(sql)).mappings()]


FITS = """
    SELECT j.fold, j.seed, j.status::text, a.number, a.state::text, a.reason, r.authoritative,
           a.id AS attempt_id
    FROM logical_jobs j JOIN attempts a ON a.logical_job_id = j.id
    LEFT JOIN results r ON r.attempt_id = a.id WHERE j.split = 'cv' ORDER BY a.created_at
"""

NOTEBOOK = """
    SELECT kind, status::text, summary, details, private_note FROM notebook_entries
    WHERE step = 'cross_validate' ORDER BY id
"""


def test_baseline_is_scored_on_every_fold_and_seed(
    db: Engine, data: Path, tmp_path: Path, runs_root: Path
) -> None:
    result = run(data)

    assert result.exit_code == 0, result.output
    fits = query(db, FITS)
    # A whole seed first, one job for each fold and seed.
    assert [(f["seed"], f["fold"]) for f in fits] == [(s, f) for s in range(2) for f in range(2)]
    assert {(f["status"], f["state"], f["authoritative"]) for f in fits} == {
        ("evaluated", "finished", True)
    }
    assert len(query(db, "SELECT 1 FROM reservations WHERE state = 'settled'")) == 5

    # Every development row has a loss with each seed, and no sealed test row has one.
    [run_row] = query(db, "SELECT * FROM runs")
    [experiment] = query(db, "SELECT * FROM experiments")
    [split] = (tmp_path / "evaluation").rglob("split.parquet")
    splits = np.array(pq.read_table(split).column("split").to_pylist())
    with Session(db) as session:
        rows, losses = loss_table(session, experiment["id"], "log_loss")
        _, errors = loss_table(session, experiment["id"], "accuracy")
    assert rows.tolist() == np.flatnonzero(splits != "test").tolist()
    assert losses.shape == (48, SEEDS)
    # The stored probabilities give the stored losses.
    labels = pq.read_table(data).column("survived").to_numpy()
    for stored in query(
        db, "SELECT p.*, l.losses FROM fold_predictions p JOIN row_losses l USING (result_id) "
        "WHERE l.metric = 'log_loss'"
    ):  # fmt: skip
        assert stored["classes"] == ["0", "1"]
        given = [
            p[labels[row]] for row, p in zip(stored["rows"], stored["probabilities"], strict=True)
        ]
        assert (-np.log(given)).tolist() == pytest.approx(stored["losses"])

    accuracy = 1 - errors.mean()
    for output in (result.output, mlteam("status", run_row["run_key"]).output):
        assert f"Cross-validation: log loss {losses.mean():.4f} (standard error" in output
        assert f"Accuracy: {accuracy:.4f} (standard error" in output
        assert "Champion 1 of this run" in output
    assert query(db, "SELECT number, experiment_id FROM champions") == [
        {"number": 1, "experiment_id": experiment["id"]}
    ]
    # The folds' models are not kept.
    assert not list((runs_root / str(run_row["id"]) / "outputs").glob("cv-*/package"))

    check_experiment_links_back_to_the_raw_data(db, data)
    check_noise_shows_log_loss_and_brier_side_by_side(db)
    check_folds_train_for_log_loss_whatever_the_frozen_metric(db, data)

    page_shows_the_folds(run_row["id"])
    written = query(db, NOTEBOOK)
    assert [(entry["kind"], entry["status"]) for entry in written] == [
        ("result", "evaluated"), ("decision", None),
    ]  # fmt: skip
    assert f"Cross-validated log loss {losses.mean():.4f} (standard error" in written[0]["summary"]
    assert "over 2 folds x 2 seeds" in written[0]["summary"]
    assert written[0]["details"]["log_loss"]["mean"] == pytest.approx(losses.mean())
    assert written[1]["summary"].startswith("Champion 1 of the run")
    # Its noise is too small here to count, so the dataset gets the floor.
    measured = query(db, "SELECT * FROM dataset_thresholds ORDER BY metric")
    assert [(row["metric"], row["value"]) for row in measured] == [
        ("accuracy", 0.0005), ("brier", 0.0005), ("log_loss", 0.0005),
    ]  # fmt: skip
    assert {(row["experiment_id"], row["seeds"]) for row in measured} == {(experiment["id"], 2)}
    assert measured[2]["seed_noise"] == pytest.approx(losses.mean(axis=0).std(ddof=1))
    assert "log loss 0.0005, the floor, as 3 x the seed noise" in written[1]["summary"]

    again = run(data)
    assert again.exit_code == 0, again.output
    assert len(query(db, FITS)) == len(fits)
    assert query(db, NOTEBOOK) == written


def page_shows_the_folds(run_id: UUID) -> None:
    test = AppTest.from_file(str(Path(page.__file__)), default_timeout=30)
    test.query_params["run"] = str(run_id)
    test.run()
    assert not test.exception
    assert "This baseline is champion 1 of the run." in [element.value for element in test.text]
    tables = [table.value for table in test.dataframe]
    [noise] = [table for table in tables if "Seed noise" in table.columns]
    assert noise["Metric"].tolist() == ["Log loss", "Brier", "Accuracy"]
    [fits] = [table for table in tables if "Fold" in table.columns]
    assert list(zip(fits["Seed"], fits["Fold"], strict=True)) == [(0, 1), (0, 2), (1, 1), (1, 2)]
    assert all(0 < float(loss) < 1 for loss in fits["Log loss"])


def check_experiment_links_back_to_the_raw_data(db: Engine, data: Path) -> None:
    [found] = query(
        db,
        "SELECT e.*, r.data_hash AS raw, r.package AS built, v.folds_hash AS folds, "
        "v.test_hash AS test FROM experiments e JOIN runs r ON r.id = e.run_id "
        "JOIN evaluation_rules v ON v.data_hash = r.data_hash",
    )
    from agentic_ml_team.run_key import hash_file

    assert found["data_hash"] == found["raw"] == hash_file(data)
    assert (found["folds_hash"], found["test_hash"]) == (found["folds"], found["test"])
    assert found["package"] == found["built"]
    assert found["parent_id"] is None
    assert len(found["config_hash"]) == 64
    assert found["code_commit"] == code_commit()
    assert found["code_commit"] is not None


def test_experiment_without_folds_still_links_to_its_data(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch, claude: FakeClaude
) -> None:
    monkeypatch.setenv("MLTEAM_BASELINE", "constant")
    claude.reset()
    result = run(data)
    assert result.exit_code == 0, result.output
    assert "Cross-validation" not in result.output
    [found] = query(
        db, "SELECT e.data_hash, r.data_hash AS raw FROM experiments e JOIN runs r ON r.id = run_id"
    )
    assert found["data_hash"] == found["raw"]
    assert query(db, "SELECT 1 FROM champions") == []
    refused = mlteam("noise", query(db, "SELECT run_key FROM runs")[0]["run_key"])
    assert refused.exit_code == 1
    assert "was not cross-validated" in refused.output


def check_noise_shows_log_loss_and_brier_side_by_side(db: Engine) -> None:
    [row] = query(db, "SELECT e.id, r.run_key FROM experiments e JOIN runs r ON r.id = e.run_id")

    result = mlteam("noise", row["run_key"])

    assert result.exit_code == 0, result.output
    lines = {line[:16].strip(): line[16:].split() for line in result.output.splitlines()}
    assert "log loss          Brier       accuracy" in result.output
    with Session(db) as session:
        tables = [loss_table(session, row["id"], m)[1] for m in ("log_loss", "brier", "accuracy")]
    s_row = [t.mean(axis=1).std(ddof=1) for t in tables]
    s_seed = [t.mean(axis=0).std(ddof=1) for t in tables]
    se = [np.sqrt(r**2 / 48 + s**2 / 2) for r, s in zip(s_row, s_seed, strict=True)]
    means = [tables[0].mean(), tables[1].mean(), 1 - tables[2].mean()]
    for label, expected in {
        "Mean": means,
        "Row noise": s_row,
        "Seed noise": s_seed,
        "Standard error": se,
    }.items():
        assert lines[label] == [f"{value:.5f}" for value in expected], label
    assert s_seed[0] > 0
    assert "(champion 1)" in result.output
    assert "48 development rows, 2 folds x 2 seeds = 4 fits" in result.output
    assert "Seeds used: 2 of the 3 frozen with the data" in result.output
    assert "With only 2 seeds" in result.output


def test_failed_fold_is_tried_again_and_the_others_are_kept(
    db: Engine, data: Path, tmp_path: Path
) -> None:
    (tmp_path / "fail-1").touch()
    failed = run(data)

    assert failed.exit_code == 1
    assert "training on fold 1 with seed 1 exited with code 1" in failed.output
    assert "repeat the mlteam run command" in failed.output
    [row] = query(db, "SELECT id, run_key, status FROM runs")
    assert row["status"] == "succeeded"  # Its own model is fine.
    assert "2 of 4 fits done, 1 failed" in mlteam("status", row["run_key"]).output
    unfinished = mlteam("noise", row["run_key"])
    assert unfinished.exit_code == 1
    assert "2 of 4 fits are done" in unfinished.output
    assert query(db, "SELECT 1 FROM champions") == []
    view = queries.load_run(db, UUID(str(row["id"])))
    assert view is not None
    assert view.folds is not None and (view.folds.done, view.folds.total) == (2, 4)
    assert len(view.attempts) == 1  # The folds' attempts are not the run's.
    assert "Fold 1, seed 1, try 1" in [problem.what for problem in view.problems]
    before = query(db, FITS)
    [noted] = query(db, NOTEBOOK)
    assert noted["status"] == "implementation_failed"
    assert noted["summary"] == "Fold 1, seed 1, try 1: training ended early: exited with code 1"

    (tmp_path / "fail-1").unlink()
    result = run(data)

    assert result.exit_code == 0, result.output
    fits = query(db, FITS)
    assert fits[:2] == before[:2]
    assert [(f["seed"], f["fold"], f["number"]) for f in fits[2:]] == [
        (1, 0, 1), (1, 0, 2), (1, 1, 1),
    ]  # fmt: skip
    assert "Champion 1 of this run" in result.output


def test_run_seed_reaches_the_training_of_the_runs_own_model(
    db: Engine, data: Path, tmp_path: Path, runs_root: Path
) -> None:
    for seed in (3, 4):
        (tmp_path / f"fail-{seed}").touch()  # The settings are written by then.
        assert run(data, "--seed", str(seed)).exit_code == 1

    found = [json.loads(path.read_text()) for path in runs_root.rglob("inputs/*/*/settings.json")]
    assert sorted(settings["seed"] for settings in found) == [3, 4]


def test_killed_command_goes_on_with_the_same_job(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def die(*_: Any, **__: Any) -> None:
        raise SystemExit(9)  # Nothing is cleaned up, as if the process were killed.

    with monkeypatch.context() as patch:
        patch.setattr(Executor, "_follow_fit", die)
        assert run(data).exit_code == 9
    [left] = query(db, FITS)
    assert left["state"] == "running"

    result = run(data)

    assert result.exit_code == 0, result.output
    fits = query(db, FITS)
    assert len(fits) == FOLDS * SEEDS
    assert fits[0]["attempt_id"] == left["attempt_id"]


def test_other_training_code_does_the_folds_again(db: Engine, data: Path, tmp_path: Path) -> None:
    (tmp_path / "fail-1").touch()
    assert run(data).exit_code == 1
    (tmp_path / "fail-1").unlink()
    script = tmp_path / "scripts" / "train.py"
    script.write_text(script.read_text() + "\n# changed\n")

    result = run(data)

    assert result.exit_code == 0, result.output
    counted = [f for f in query(db, FITS) if f["authoritative"]]
    assert len(counted) == FOLDS * SEEDS
    assert len([f for f in query(db, FITS) if f["authoritative"] is False]) == 2


CHAMPIONS = "SELECT number, experiment_id FROM champions"


def test_folds_reset_before_the_end_leave_no_champion(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    crown = cross_validation._crown

    def reset_then_crown(engine: Engine, run: Run, noise_rule: NoiseRule) -> None:
        with Session(engine) as session, session.begin():
            jobs.supersede_folds(session, jobs.current(session, run.id).experiment)
        crown(engine, run, noise_rule)

    with monkeypatch.context() as patch:
        patch.setattr(cross_validation, "_crown", reset_then_crown)
        result = run(data)

    assert result.exit_code == 1, result.output
    assert "0 of 4 fits count" in result.output
    assert query(db, CHAMPIONS) == []
    assert query(db, NOTEBOOK) == []

    again = run(data)
    assert again.exit_code == 0, again.output
    assert [row["number"] for row in query(db, CHAMPIONS)] == [1]


def test_champion_is_removed_when_its_folds_are_reset(
    db: Engine, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    crown = cross_validation._crown

    def crown_then_die(engine: Engine, run: Run, noise_rule: NoiseRule) -> None:
        crown(engine, run, noise_rule)
        raise SystemExit(9)

    with monkeypatch.context() as patch:
        patch.setattr(cross_validation, "_crown", crown_then_die)
        assert run(data).exit_code == 9
    before = query(db, CHAMPIONS)
    assert [row["number"] for row in before] == [1]
    change_training(data)
    (tmp_path / "fail-1").touch()

    assert run(data).exit_code == 1

    assert query(db, CHAMPIONS) == []
    decisions = [e["summary"] for e in query(db, NOTEBOOK) if e["kind"] == "decision"]
    assert [summary.split(":")[0] for summary in decisions] == [
        "Champion 1 of the run", "No longer champion 1",
    ]  # fmt: skip

    (tmp_path / "fail-1").unlink()
    again = run(data)
    assert again.exit_code == 0, again.output
    assert query(db, CHAMPIONS) == before
    last = query(db, NOTEBOOK)[-1]
    assert last["summary"].startswith("Champion 1 of the run")


def test_bad_probabilities_stop_at_that_fold(db: Engine, data: Path, tmp_path: Path) -> None:
    script = tmp_path / "scripts" / "predict.py"
    script.write_text(PREDICT.replace("[1 - p for p in ones]", "ones"))

    result = run(data)

    assert result.exit_code == 1
    assert "fold 1 with seed 0: each row's probabilities must add up to 1" in result.output
    [fit] = query(db, FITS)
    assert (fit["status"], fit["state"], fit["authoritative"]) == (
        "undetermined",
        "finished",
        None,
    )
    # What the evaluator said is kept from agents.
    [noted] = query(db, NOTEBOOK)
    assert noted["status"] == "undetermined"
    assert noted["summary"] == "Fold 1, seed 0, try 1: scoring its model failed"
    assert "must add up to 1" in noted["private_note"]


@pytest.mark.parametrize("vanished", ["training", "scoring"])
def test_vanished_fold_job_is_an_infrastructure_failure(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch, vanished: str
) -> None:
    submit, score = LocalWorker.submit, Evaluator.probabilities

    def submit_and_vanish(self: LocalWorker, job: Job) -> str:
        job_id = submit(self, job)
        if "-cv-" in job.name:
            self.remove(job_id)
        return job_id

    def score_and_vanish(self: Evaluator, *given: Any) -> Any:
        with monkeypatch.context() as patch:
            patch.setattr(LocalWorker, "status", lambda *_: GONE)
            return score(self, *given)

    with monkeypatch.context() as patch:
        if vanished == "training":
            patch.setattr(LocalWorker, "submit", submit_and_vanish)
        else:
            patch.setattr(Evaluator, "probabilities", score_and_vanish)
        result = run(data)

    assert result.exit_code == 1, result.output
    assert "it vanished" in result.output or "no longer exists" in result.output
    [fit] = query(db, FITS)
    state = "lost" if vanished == "training" else "finished"
    assert (fit["status"], fit["state"]) == ("infrastructure_failed", state)


def test_submit_killed_before_it_was_recorded_is_done_again(
    db: Engine, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    submit = LocalWorker.submit

    def die(self: LocalWorker, job: Job) -> str:
        job_id = submit(self, job)
        if "-cv-" in job.name:
            raise SystemExit(9)
        return job_id

    with monkeypatch.context() as patch:
        patch.setattr(LocalWorker, "submit", die)
        assert run(data).exit_code == 9
    assert query(db, FITS) == []
    script = tmp_path / "scripts" / "train.py"
    script.write_text(script.read_text() + "\n# changed\n")

    result = run(data)

    assert result.exit_code == 0, result.output
    assert len(query(db, FITS)) == FOLDS * SEEDS


def die(*_: Any, **__: Any) -> None:
    raise SystemExit(9)  # Nothing is cleaned up, as if the process were killed.


def change_training(data: Path, more: str = "# changed") -> None:
    script = data.parent / "scripts" / "train.py"
    script.write_text(f"{script.read_text()}\n{more}\n")


def while_first_fold_is_scored(
    monkeypatch: pytest.MonkeyPatch, meanwhile: Callable[[], None]
) -> None:
    """Has something happen while a command scores its first fold. The command has lost its lock on
    the run by then, as when a laptop sleeps, so another command can drive the run.
    """
    score = Evaluator.probabilities
    waiting = [meanwhile]

    def score_late(self: Evaluator, *given: Any) -> Any:
        probabilities = score(self, *given)
        if waiting:
            waiting.pop()()
        return probabilities

    monkeypatch.setattr(graph, "_run_lock", lambda *_: nullcontext())
    monkeypatch.setattr(Evaluator, "probabilities", score_late)


def assert_refused(db: Engine, result: Result, attempt_id: UUID) -> None:
    """The late attempt stopped its command, left no result, and is named in the run's records."""
    assert result.exit_code == 1, result.output
    assert str(attempt_id) in result.output
    assert query(db, f"SELECT 1 FROM results WHERE attempt_id = '{attempt_id}'") == []
    errors = [step["error"] for step in query(db, "SELECT error FROM steps") if step["error"]]
    assert any(str(attempt_id) in error for error in errors)


def test_late_result_of_an_older_attempt_is_refused(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def newer_attempt_starts() -> None:
        with monkeypatch.context() as patch:
            patch.setattr(Executor, "_follow_fit", die)
            assert run(data).exit_code == 9

    while_first_fold_is_scored(monkeypatch, newer_attempt_starts)
    late = run(data)

    old, new = query(db, FITS)
    assert_refused(db, late, old["attempt_id"])
    assert (old["number"], new["number"]) == (1, 2)
    assert new["status"] == "running"  # The old attempt did not mark the fold as done.
    assert query(db, "SELECT 1 FROM champions") == []

    result = run(data)

    assert result.exit_code == 0, result.output
    counted = [fit["attempt_id"] for fit in query(db, FITS) if fit["authoritative"]]
    assert len(counted) == FOLDS * SEEDS
    assert new["attempt_id"] in counted and old["attempt_id"] not in counted


def test_late_result_with_replaced_settings_is_refused(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def settings_change() -> None:
        change_training(data)
        with monkeypatch.context() as patch:
            patch.setattr(Executor, "fit", die)  # before it starts an attempt of its own
            assert run(data).exit_code == 9

    while_first_fold_is_scored(monkeypatch, settings_change)
    late = run(data)

    [old] = query(db, FITS)
    assert_refused(db, late, old["attempt_id"])
    assert old["status"] == "pending"


def test_late_failure_of_an_older_attempt_is_refused(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = data.parent / "scripts" / "predict.py"
    script.write_text(PREDICT.replace("[1 - p for p in ones]", "ones"))
    score = Evaluator.probabilities

    def fail_late(self: Evaluator, *given: Any) -> Any:
        try:
            return score(self, *given)
        finally:
            with monkeypatch.context() as patch:
                patch.setattr(Executor, "_follow_fit", die)
                assert run(data).exit_code == 9

    monkeypatch.setattr(graph, "_run_lock", lambda *_: nullcontext())
    monkeypatch.setattr(Evaluator, "probabilities", fail_late)
    late = run(data)

    old, new = query(db, FITS)
    assert_refused(db, late, old["attempt_id"])
    assert (new["status"], new["state"]) == ("running", "running")


def test_job_with_other_settings_is_not_resumed(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(Executor, "_follow_fit", die)
        assert run(data).exit_code == 9
    [left] = query(db, FITS)
    change_training(data)

    result = run(data)

    assert result.exit_code == 0, result.output
    fits = query(db, FITS)
    assert fits[0]["attempt_id"] == left["attempt_id"]
    assert fits[0]["authoritative"] is None
    counted = [(f["seed"], f["fold"], f["number"]) for f in fits if f["authoritative"]]
    assert counted == [(0, 0, 2), (0, 1, 1), (1, 0, 1), (1, 1, 1)]


def test_output_of_a_job_that_outlived_its_command_is_never_read(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    submit, score = LocalWorker.submit, Evaluator.probabilities
    orphans: list[Path] = []

    def submit_and_die(self: LocalWorker, job: Job) -> str:
        job_id = submit(self, job)
        if "-cv-" in job.name:
            orphans.append(job.output)
            raise SystemExit(9)
        return job_id

    def orphan_writes_first(self: Evaluator, *given: Any) -> Any:
        [output] = orphans
        (output / "package").mkdir(parents=True, exist_ok=True)
        # The model of the wrong rows, which predict.py refuses to score.
        model = {"ids": list(range(60)), "0": 0.5, "1": 0.5}
        (output / "package" / "model.json").write_text(json.dumps(model))
        return score(self, *given)

    with monkeypatch.context() as patch:
        patch.setattr(LocalWorker, "submit", submit_and_die)
        assert run(data).exit_code == 9
    monkeypatch.setattr(Evaluator, "probabilities", orphan_writes_first)

    result = run(data)

    assert result.exit_code == 0, result.output


SLOW_FOLDS = """
if settings["metric"] == "log_loss":
    import time
    time.sleep(60)
"""


def local_jobs(runs_root: Path) -> list[str]:
    return [path.name for path in (runs_root / ".local" / "jobs").iterdir()]


def test_cancel_stops_the_fold_in_progress(
    db: Engine, data: Path, runs_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    change_training(data, SLOW_FOLDS)
    follow = Executor._follow_fit
    cancelled: list[Result] = []

    def cancel_first(self: Executor, run_id: UUID, *rest: Any, **options: Any) -> Any:
        if not cancelled:
            cancelled.append(mlteam("cancel", str(run_id)))
        return follow(self, run_id, *rest, **options)

    monkeypatch.setattr(Executor, "_follow_fit", cancel_first)
    result = run(data)

    assert cancelled[0].exit_code == 0, cancelled[0].output
    assert "Stopped the fold in progress" in cancelled[0].output
    assert result.exit_code == 1
    assert "cancelled by the user" in result.output
    [fit] = query(db, FITS)
    assert (fit["state"], fit["reason"]) == ("failed", "cancelled by the user")
    assert query(db, "SELECT 1 FROM reservations WHERE state = 'open'") == []
    assert local_jobs(runs_root) == []
    [row] = query(db, "SELECT id, status FROM runs")
    assert row["status"] == "succeeded"  # Its own model is fine, and the command can go on.
    again = mlteam("cancel", str(row["id"]))
    assert again.exit_code == 1
    assert "already ended" in again.output


@pytest.mark.parametrize("during", ["starting", "training"])
def test_ctrl_c_stops_the_fold_in_progress(
    db: Engine, data: Path, runs_root: Path, monkeypatch: pytest.MonkeyPatch, during: str
) -> None:
    change_training(data, SLOW_FOLDS)
    submit, follow = LocalWorker.submit, Executor._follow_fit

    def interrupt_submit(self: LocalWorker, job: Job) -> str:
        job_id = submit(self, job)
        if "-cv-" in job.name:
            raise KeyboardInterrupt
        return job_id

    def interrupt_wait(self: Executor, *given: Any, **options: Any) -> Any:
        if "stop" not in options:
            raise KeyboardInterrupt
        return follow(self, *given, **options)

    if during == "starting":
        monkeypatch.setattr(LocalWorker, "submit", interrupt_submit)
    else:
        monkeypatch.setattr(Executor, "_follow_fit", interrupt_wait)
    result = run(data)

    assert result.exit_code == 130, result.output
    assert local_jobs(runs_root) == []
    stopped = [(fit["state"], fit["reason"]) for fit in query(db, FITS)]
    assert stopped == ([] if during == "starting" else [("failed", "stopped with Ctrl+C")])


def test_number_of_seeds_is_a_setting_that_a_started_run_keeps(
    db: Engine, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "fail-0").touch()
    monkeypatch.setenv("MLTEAM_CV_SEEDS", "1")
    assert run(data).exit_code == 1
    (tmp_path / "fail-0").unlink()

    monkeypatch.setenv("MLTEAM_CV_SEEDS", "3")
    result = run(data)

    assert result.exit_code == 0, result.output
    assert "Seeds used: 1, not the 3 of MLTEAM_CV_SEEDS: this run began with them" in result.output
    assert "2 of 2 fits done (2 folds x 1 seeds)" in result.output

    # Another run may use more, but not more than are frozen.
    monkeypatch.setenv("MLTEAM_CV_SEEDS", "9")
    other = run(data, "--seed", "7")

    assert other.exit_code == 0, other.output
    assert "Seeds used: 3, not the 9 of MLTEAM_CV_SEEDS: no more are frozen" in other.output
    assert "6 of 6 fits done (2 folds x 3 seeds)" in other.output
    key = query(db, "SELECT run_key FROM runs WHERE run_key LIKE '%/s7/%'")[0]["run_key"]
    shown = mlteam("noise", key).output
    assert "Seeds used: 3 of the 3 frozen with the data" in shown
    assert "With only 2 seeds" not in shown


def test_cap_reached_between_folds_fails_the_run(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    crossed = cross_validation._record

    def spend(engine: Engine, run: Any, *rest: Any) -> None:
        crossed(engine, run, *rest)
        with engine.begin() as connection:
            connection.execute(text("UPDATE runs SET cost_usd = 10"))

    monkeypatch.setattr(cross_validation, "_record", spend)
    result = run(data)

    assert result.exit_code == 1
    [row] = query(db, "SELECT r.status, r.status_reason, e.status::text AS outcome FROM runs r "
                      "JOIN experiments e ON e.run_id = r.id")  # fmt: skip
    assert (row["status"], row["outcome"]) == ("failed", "stopped")
    assert "run cap" in row["status_reason"]
    assert len(query(db, FITS)) == 1


def check_folds_train_for_log_loss_whatever_the_frozen_metric(db: Engine, data: Path) -> None:
    [run_row] = query(db, "SELECT id FROM runs")
    inputs = data.parent / "runs" / str(run_row["id"]) / "inputs"
    seen = {
        folder.name: json.loads((folder / "package" / "settings.json").read_text())
        for folder in inputs.iterdir()
    }
    assert seen["attempt-1"]["metric"] == "accuracy"
    assert seen["attempt-1"]["seed"] == 42  # The default of mlteam run --seed.
    assert {(s["metric"], s["seed"]) for name, s in seen.items() if name != "attempt-1"} == {
        ("log_loss", 0),
        ("log_loss", 1),
    }


def test_fits_cut_off_by_the_time_limit_are_flagged(db: Engine, data: Path, tmp_path: Path) -> None:
    (tmp_path / "slow-1").touch()  # The run's own model and seed 0 finish in time.
    result = run(data)

    assert result.exit_code == 0, result.output
    lines = [line for line in result.output.splitlines() if "log loss" in line and "/4:" in line]
    assert [("CUT OFF" in line, "seed 1" in line) for line in lines] == [(False, False)] * 2 + [
        (True, True)
    ] * 2
    [found] = query(db, "SELECT id, run_key FROM runs")
    warning = "Not complete: the time limit cut off 2 of 4 fits"
    assert query(db, "SELECT 1 FROM dataset_thresholds") == []  # Its noise says nothing.
    for command in ("status", "noise"):
        assert warning in mlteam(command, found["run_key"]).output
    assert "CUT OFF by the time limit" not in mlteam("status", found["run_key"]).output
    # In the notebook, which agents read: each fit, and the score.
    notes = [entry["summary"] for entry in query(db, NOTEBOOK)]
    assert len([note for note in notes if "cut off by the time limit of 5 s" in note]) == 2
    assert len([note for note in notes if warning in note]) == 1

    view = queries.load_run(db, found["id"])
    assert view is not None
    assert [fit.cut_off for fit in view.fits] == [False, False, True, True]
    test = AppTest.from_file(str(Path(page.__file__)), default_timeout=30)
    test.query_params["run"] = str(found["id"])
    test.run()
    assert not test.exception
    assert any("cut off 2 of 4 fits" in shown.value for shown in test.warning)


def test_run_whose_own_model_was_cut_off_says_so(db: Engine, data: Path, tmp_path: Path) -> None:
    seed = 7  # Not one of cross-validation's.
    (tmp_path / f"slow-{seed}").touch()
    result = run(data, "--seed", str(seed))

    assert result.exit_code == 0, result.output
    [found] = query(db, "SELECT run_key FROM runs")
    for output in (result.output, mlteam("status", found["run_key"]).output):
        assert "CUT OFF by the time limit" in output
        assert "Not complete" not in output  # Every fold finished.
