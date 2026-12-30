"""The AutoGluon baseline: the agent picks settings, and mlteam's own code trains with them."""

import json
import os
import shutil
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, text
from typer.testing import CliRunner, Result

from agentic_ml_team import baseline
from agentic_ml_team.agents import training_prompt
from agentic_ml_team.baseline import Options, check_settings
from agentic_ml_team.cli import app
from agentic_ml_team.config import ConfigError, Settings, load_settings
from agentic_ml_team.local import LocalPackages
from agentic_ml_team.packages import PackageError
from agentic_ml_team.spec import Column, Data, Evaluation, ModelSpec, Problem, TrainingSettings
from agentic_ml_team.worker import Limits
from fake_claude import FakeClaude, Reply

WINDOWS = os.name == "nt"
OPTIONS = Options(("medium_quality",), 10)
CHOICE: dict[str, Any] = {
    "preset": "medium_quality",
    "time_limit_s": 5,
    "drop_columns": [{"name": "id", "reason": "it only numbers the rows"}],
    "reason": "few rows, so a fast preset is enough",
}


@pytest.fixture
def spec() -> ModelSpec:
    columns = [Column(name=name, type="int64", missing=0) for name in ("id", "x", "survived")]
    return ModelSpec(
        problem=Problem(brief="b", target="survived", refs=[]),
        data=Data(version="v", training_rows=9, columns=columns, summary="Ids leak nothing."),
        evaluation=Evaluation(metric="accuracy", direction="higher", split="s"),
    )


def test_allowed_settings_are_accepted(spec: ModelSpec) -> None:
    check = check_settings(spec, OPTIONS)
    check(TrainingSettings.model_validate(CHOICE))
    check(TrainingSettings.model_validate({**CHOICE, "drop_columns": [], "time_limit_s": 10}))


def drop(*names: str) -> dict[str, Any]:
    return {"drop_columns": [{"name": name, "reason": "r"} for name in names]}


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"preset": "best_quality"}, "preset must be one of: medium_quality"),
        ({"time_limit_s": 11}, "time_limit_s must be from 1 to 10"),
        ({"time_limit_s": 0}, "time_limit_s must be from 1 to 10"),
        (drop("survived"), "not a feature: survived"),
        (drop("nope"), "not a feature: nope"),
        (drop("x", "x"), "names a column twice"),
        (drop("id", "x"), "leaves no features"),
    ],
)
def test_other_settings_are_refused(spec: ModelSpec, change: dict[str, Any], problem: str) -> None:
    settings = TrainingSettings.model_validate({**CHOICE, **change})
    with pytest.raises(ValueError, match=problem):
        check_settings(spec, OPTIONS)(settings)


@pytest.mark.parametrize("change", [{"reason": " "}, {"drop_columns": [{"name": "id"}]}])
def test_reasons_are_required(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="reason"):
        TrainingSettings.model_validate({**CHOICE, **change})


def test_prompt_states_the_options_and_the_findings(spec: ModelSpec) -> None:
    prompt = training_prompt(spec, OPTIONS)
    facts = json.loads(prompt[prompt.index("{") :])
    assert (facts["allowed_presets"], facts["longest_time_limit_s"]) == (["medium_quality"], 10)
    assert facts["data_summary"] == "Ids leak nothing."


def test_job_gets_the_frozen_rules_and_the_chosen_settings() -> None:
    settings = TrainingSettings.model_validate(CHOICE)
    files = baseline.job_files(
        settings, target="survived", metric="mae", limits=Limits(2048, 0.5, 99)
    )
    assert sorted(files) == ["predict.py", "requirements.txt", "settings.json", "train.py"]
    assert json.loads(files["settings.json"]) == {
        "target": "survived",
        "metric": "mae",
        "preset": "medium_quality",
        "time_limit_s": 5,
        "drop_columns": ["id"],
        "cpus": 1,
        "memory_gb": 2.0,
    }
    pinned = [line for line in files["requirements.txt"].splitlines() if line[0] != "#"]
    assert pinned
    assert all("==" in line for line in pinned)


def test_catboost_is_not_in_the_environment() -> None:
    names = {line.split("==")[0] for line in baseline.requirements().splitlines()}
    assert "catboost" not in names
    assert {"lightgbm", "scikit-learn", "autogluon-tabular"} <= names


@pytest.mark.parametrize(
    ("metrics", "train_s", "cut_off"),
    [
        ('{"models_trained": 3, "hit_time_limit": 0}', 70, False),  # The job's time has overhead.
        ('{"models_trained": 3, "hit_time_limit": 1}', 20, True),
        # An agent's script may report nothing usable: then the job's time decides.
        ('{"models_trained": 3}', 59, False),
        ('{"models_trained": 3}', 60, True),
        ('{"hit_time_limit": false}', 60, True),
        ("not JSON", 60, True),
        (None, 59, False),
        (None, 60, True),
    ],
)
def test_cut_off_fits_are_recognised(
    tmp_path: Path, metrics: str | None, train_s: float, cut_off: bool
) -> None:
    if metrics is not None:
        (tmp_path / "metrics.json").write_text(metrics)
    assert baseline.hit_time_limit(tmp_path, train_s, 60) is cut_off


def test_builder_is_told_that_the_limit_is_a_safety_cap(spec: ModelSpec) -> None:
    assert "a safety cap, not a budget" in training_prompt(spec, OPTIONS)


def test_other_options_make_another_run() -> None:
    names = {
        OPTIONS.hypothesis(),
        Options(("medium_quality",), 20).hypothesis(),
        Options(("medium_quality", "good_quality"), 10).hypothesis(),
    }
    assert len(names) == 3
    assert OPTIONS.hypothesis() == Options(("medium_quality",), 10).hypothesis()


@pytest.fixture
def settings_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql+psycopg://unused")
    monkeypatch.delenv("MLTEAM_BASELINE")


def test_autogluon_with_a_fast_preset_is_the_default(settings_only: None) -> None:
    settings = Settings()
    assert (settings.baseline, settings.baseline_presets) == ("autogluon", ("medium_quality",))


def test_presets_are_a_setting(settings_only: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLTEAM_BASELINE_PRESETS", "medium_quality, best_quality")
    assert load_settings().baseline_presets == ("medium_quality", "best_quality")
    for bad in ("fastest", ","):
        monkeypatch.setenv("MLTEAM_BASELINE_PRESETS", bad)
        with pytest.raises(ConfigError, match="MLTEAM_BASELINE_PRESETS"):
            load_settings()


def test_unprepared_environment_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PackageError, match="no environment"):
        LocalPackages(tmp_path).python("local-env:0123")


# Runs.


@pytest.fixture
def autogluon(monkeypatch: pytest.MonkeyPatch, claude: FakeClaude) -> None:
    monkeypatch.setenv("MLTEAM_BASELINE", "autogluon")
    for name in ("DETECT", "BASELINE"):  # whatever .env says
        monkeypatch.setenv(f"MLTEAM_{name}_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("MLTEAM_BASELINE_TIME_LIMIT_S", "5")
    monkeypatch.setenv("MLTEAM_WORKER_TIMEOUT_S", "600")
    # Each run also trains once per fold and seed. test_cross_validation has more of them.
    monkeypatch.setenv("MLTEAM_N_FOLDS", "2")
    monkeypatch.setenv("MLTEAM_N_SEEDS", "1")
    claude.script("baseline", *[Reply(CHOICE)] * 2)


@pytest.fixture
def local_root(runs_root: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Local mode. The installed AutoGluon takes 800 MB, so it is not left for pytest to keep."""
    monkeypatch.setenv("MLTEAM_WORKER_BACKEND", "local")
    yield runs_root
    shutil.rmtree(runs_root / ".local", ignore_errors=True)


def write(path: Path, seed: int) -> Path:
    """Survival is x > 0 for nine rows in ten, and a third survive: no constant scores well."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 1, 200)
    y = (x > 0) ^ (rng.random(200) < 0.1)
    table = {"id": np.arange(200), "x": x, "survived": y.astype(int)}
    pq.write_table(pa.table(table), path)
    return path


def mlteam(*args: str) -> Result:
    return CliRunner().invoke(app, args)


def run(data: Path) -> Result:
    return mlteam("run", "--data", str(data), "--brief", "Predict survival")


def approved_run(data: Path) -> Result:
    """The baseline drops a column, so the run waits for the user before it trains."""
    waiting = run(data)
    assert waiting.exit_code == 1
    assert "Waiting for your approval to drop column id from the baseline" in waiting.output
    [key] = [line.split()[-1] for line in waiting.output.splitlines() if "Run key:" in line]
    assert mlteam("approve", key).exit_code == 0
    return run(data)


def one(db: Engine, sql: str) -> dict[str, Any]:
    with db.connect() as connection:
        return dict(connection.execute(text(sql)).mappings().one())


LATEST = """
    SELECT t.*, r.id, r.run_key, r.package, r.cost_usd, s.metric, s.value FROM trainings t
    JOIN attempts a ON a.id = t.attempt_id JOIN logical_jobs j ON j.id = a.logical_job_id
    JOIN experiments e ON e.id = j.experiment_id JOIN runs r ON r.id = e.run_id
    JOIN scores s ON s.run_id = r.id ORDER BY t.created_at DESC LIMIT 1
"""


def constant_accuracy(data: Path, evaluation_dir: Path) -> float:
    """What the most frequent value scores on the frozen validation rows."""
    [manifest] = evaluation_dir.rglob("split.parquet")
    validation = np.array(pq.read_table(manifest).column("split").to_pylist()) == "validation"
    labels = pq.read_table(data).column("survived").to_numpy()[validation]
    return float(max(labels.mean(), 1 - labels.mean()))


def check_beats_constant(db: Engine, data: Path, runs_root: Path, claude: FakeClaude) -> None:
    result = approved_run(data)

    assert result.exit_code == 0, result.output
    assert claude.nodes() == ["detect", "baseline"]
    row = one(db, LATEST)
    assert row["metric"] == "accuracy"
    assert row["value"] > constant_accuracy(data, runs_root.parent / "evaluation") + 0.1
    assert (row["preset"], row["time_limit_s"]) == ("medium_quality", 5)
    assert row["dropped_columns"] == CHOICE["drop_columns"]
    assert row["reason"] == CHOICE["reason"]
    assert 0 < row["train_s"] < 300
    assert "/ag-" in row["run_key"]
    for output in (result.output, mlteam("status", row["run_key"]).output):
        assert "Baseline: AutoGluon medium_quality, limit 5 s, trained in" in output
        assert "Why: few rows, so a fast preset is enough" in output
        assert "Dropped id: it only numbers the rows" in output
    assert "Cross-validation: log loss 0." in result.output
    assert "Champion 1 of this run" in result.output
    # Real probabilities: better than always giving a third, the share that survives.
    [loss] = one(
        db, "SELECT avg(l) FROM row_losses, unnest(losses) l WHERE metric = 'log_loss'"
    ).values()
    assert 0 < loss < 0.6
    package = runs_root / str(row["id"]) / "outputs" / "attempt-1" / "package"
    assert not list(package.rglob("*.parquet"))
    assert "Training on 120 rows" in mlteam("logs", row["run_key"]).output
    # LightGBM trains in Docker too, and CatBoost nowhere.
    board = pd.read_csv(package.parent / "artifacts" / "leaderboard.csv")
    assert any(name.startswith("LightGBM") for name in board["model"])
    assert not any("CatBoost" in name for name in board["model"])


def report_of(
    python: str, folder: Path, rows: int, limit_s: int, silent: bool = False
) -> dict[str, Any]:
    """What the real training script reports of a fit with this time limit, run as in a job.
    ``silent`` turns AutoGluon's messages off, as a candidate's code did (#120).
    """
    settings = TrainingSettings.model_validate(CHOICE | {"time_limit_s": limit_s})
    files = baseline.job_files(
        settings, target="survived", metric="log_loss", limits=Limits(2048, 2, 600)
    )
    if silent:
        start = "        label=target,\n"
        assert start in files["train.py"]
        files["train.py"] = files["train.py"].replace(start, start + "        verbosity=0,\n")
    files = baseline.with_runner(files)
    code, data, output = (folder / name for name in ("code", "data", "output"))
    for made in (code, data, output):
        made.mkdir(parents=True)
    for name, content in files.items():
        (code / name).write_text(content, encoding="utf-8")
    rng = np.random.default_rng(0)
    table = {f"x{n}": rng.normal(size=rows) for n in range(20)}
    y = (table["x0"] + rng.normal(size=rows) > 0).astype(int)
    pq.write_table(pa.table({"id": np.arange(rows), **table, "survived": y}), data / "t.parquet")
    env = os.environ | {"MLTEAM_JOB_OUTPUT": str(output), "MLTEAM_JOB_DATA": str(data)}
    command = [python, *baseline.COMMAND[1:-1], str(code / baseline.RUNNER)]
    subprocess.run(command, env=env, check=True, capture_output=True)
    found: dict[str, Any] = json.loads((output / "metrics.json").read_text())
    return found


def check_installed_modules(python: str) -> None:
    """The names that an agent's file may not have cover all that is really installed."""
    code = (
        "import json\n"
        "from importlib.metadata import packages_distributions\n"
        "print(json.dumps(packages_distributions()))"
    )
    done = subprocess.run([python, "-c", code], check=True, capture_output=True)
    found = {
        module.lower()
        for module, packages in json.loads(done.stdout).items()
        # pip came with the environment. mypyc's helpers have a hash for a name. The compiled files
        # of packages that are a single file are in a folder that is not a module.
        if packages != ["pip"]
        and module.isidentifier()
        and not module.endswith("__mypyc")
        and module != "__pycache__"
    }
    assert "autogluon" in found
    assert found <= {name.lower() for name in baseline.installed_modules()}


@pytest.mark.slow  # installs AutoGluon from PyPI
def test_local_run(
    db: Engine,
    local_root: Path,
    tmp_path: Path,
    freeze: Callable[[Path, str], None],
    claude: FakeClaude,
    autogluon: None,
) -> None:
    data = write(tmp_path / "titanic.parquet", 0)
    freeze(data, "survived")
    check_beats_constant(db, data, local_root, claude)

    # The same environment again, for the one metric that needs probabilities.
    ranked = write(tmp_path / "ranked.parquet", 1)
    args = ["--data", str(ranked), "--target", "survived", "--metric", "roc_auc"]
    assert mlteam("freeze", *args).exit_code == 0
    result = approved_run(ranked)
    assert result.exit_code == 0, result.output
    row = one(db, LATEST)
    assert row["metric"] == "roc_auc"
    assert row["value"] > 0.7

    # AutoGluon's own words for a lack of time are recognised, and a fit that finishes is not cut
    # off.
    [python] = (local_root / ".local" / "envs").glob(
        "*/Scripts/python.exe" if WINDOWS else "*/bin/python"
    )
    check_installed_modules(str(python))
    assert report_of(str(python), tmp_path / "done", 200, 300)["hit_time_limit"] == 0
    assert report_of(str(python), tmp_path / "cut", 50_000, 6)["hit_time_limit"] == 1
    # The runner hears them too, also from code that turned them off.
    report_of(str(python), tmp_path / "silent", 50_000, 6, silent=True)
    for name, limit_s, cut_off in (("done", 300, False), ("cut", 6, True), ("silent", 6, True)):
        output = tmp_path / name / "output"
        assert baseline.hit_time_limit(output, 0, limit_s, by_agent=True) is cut_off
        assert baseline.limit_problem(output, limit_s) is None
    [fit] = json.loads((tmp_path / "silent" / "output" / "mlteam_fits.json").read_text())
    assert fit["out_of_time"]


@pytest.mark.slow  # installs AutoGluon from PyPI
def test_docker_run(
    db: Engine,
    runs_root: Path,
    tmp_path: Path,
    freeze: Callable[[Path, str], None],
    claude: FakeClaude,
    autogluon: None,
) -> None:
    data = write(tmp_path / "titanic.parquet", 0)
    freeze(data, "survived")
    check_beats_constant(db, data, runs_root, claude)


@pytest.mark.slow  # uses Postgres
def test_too_short_job_limit_is_refused(
    db: Engine,
    local_root: Path,
    tmp_path: Path,
    freeze: Callable[[Path, str], None],
    autogluon: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = write(tmp_path / "titanic.parquet", 0)
    freeze(data, "survived")
    monkeypatch.setenv("MLTEAM_WORKER_TIMEOUT_S", "30")

    result = run(data)

    assert result.exit_code == 1
    assert "MLTEAM_BASELINE_TIME_LIMIT_S" in result.output
    assert one(db, "SELECT count(*) FROM runs") == {"count": 0}


@pytest.mark.slow  # uses Postgres
def test_failed_training_keeps_its_settings(
    db: Engine,
    local_root: Path,
    tmp_path: Path,
    freeze: Callable[[Path, str], None],
    autogluon: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = write(tmp_path / "titanic.parquet", 0)
    freeze(data, "survived")
    # Nothing to install, so the training job has no AutoGluon to import.
    monkeypatch.setattr(baseline, "requirements", lambda: "")

    result = approved_run(data)

    assert result.exit_code == 1
    training = one(db, "SELECT * FROM trainings")
    assert training["reason"] == CHOICE["reason"]
    assert training["train_s"] > 0
    assert one(db, "SELECT status_reason FROM runs") == {"status_reason": "exited with code 1"}
    assert (
        "No module named" in mlteam("logs", one(db, "SELECT run_key FROM runs")["run_key"]).output
    )
