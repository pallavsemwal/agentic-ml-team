"""Neural training jobs: what they are given, and the runner that holds them to their limit."""

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from agentic_ml_team.neural import (
    RUNNER,
    FitReport,
    NeuralSettings,
    RetrievalData,
    baseline_files,
    command,
    fit_problem,
    read_report,
    with_runner,
    write_training_data,
)
from agentic_ml_team.worker import DockerWorker, Job, JobState, JobStatus, Limits, run_job
from test_links import link


@pytest.fixture
def data() -> RetrievalData:
    return RetrievalData(
        queries=pa.table(
            {
                "query_id": ["1", "2", "3", "9"],
                "text": ["one", "two", "three", "SEALED"],
                "split": ["train", "dev", "train", "test"],
            }
        ),
        pairs=pa.table(
            {
                "query_id": ["1", "1", "2", "3"],
                "passage_id": ["a", "b", "b", "c"],
                "relevance": [1, 1, 1, 1],
            }
        ),
        corpus=pa.table({"passage_id": ["a", "b", "c"], "text": ["A", "B", "C"]}),
    )


def test_a_job_sees_only_its_training_queries(tmp_path: Path, data: RetrievalData) -> None:
    write_training_data(data, ["3", "1"], tmp_path / "data")

    read = {path.name: pq.read_table(path).to_pydict() for path in (tmp_path / "data").iterdir()}
    assert read == {
        "queries.parquet": {"query_id": ["1", "3"], "text": ["one", "three"]},
        "pairs.parquet": {
            "query_id": ["1", "1", "3"],
            "passage_id": ["a", "b", "c"],
            "relevance": [1, 1, 1],
        },
        "corpus.parquet": {"passage_id": ["a", "b", "c"], "text": ["A", "B", "C"]},
    }


@pytest.mark.parametrize(
    ("training", "reason"),
    [
        (["1", "404"], "unknown or given twice"),
        (["1", "1"], "unknown or given twice"),
        (["1", "9"], "no relevance pair"),  # The sealed query, whose pairs are not even here.
    ],
)
def test_training_queries_that_do_not_fit_the_data_are_refused(
    tmp_path: Path, data: RetrievalData, training: list[str], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        write_training_data(data, training, tmp_path / "data")
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize(
    "changed",
    [
        {"start_model": "someone/fiqa-finetuned"},
        {"epochs": 0},
        {"batch": 1},
        {"max_tokens": 513},
        {"learning_rate": 0},
        {"temperature": 0},
        {"unknown": 1},
    ],
)
def test_settings_outside_what_is_allowed_are_refused(changed: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        NeuralSettings(**changed)


def test_the_baseline_gets_its_settings_and_seed() -> None:
    files = baseline_files(NeuralSettings(epochs=3), seed=4)

    assert files.keys() == {"train.py", "encode.py", "settings.json"}
    settings = json.loads(files["settings.json"])
    assert (settings["epochs"], settings["seed"]) == (3, 4)
    assert settings["start_model"] == "bge-small-en-v1.5"


def test_a_candidate_cannot_bring_its_own_runner() -> None:
    files = with_runner({"train.py": "", RUNNER: "print('mine')"})
    assert "mlteam's own code" in files[RUNNER]


GOOD = FitReport(seconds=5, time_limit_s=60, cut_off=False, exit_code=0, peak_vram_mb=100)


def write_report(output: Path, **changed: Any) -> None:
    content = GOOD.model_dump() | changed
    (output / "mlteam_fit.json").write_text(json.dumps(content), encoding="utf-8")


def test_a_good_fit_has_no_problem(tmp_path: Path) -> None:
    write_report(tmp_path)
    (tmp_path / "package").mkdir()

    assert read_report(tmp_path) == GOOD
    assert fit_problem(tmp_path, 60) is None


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        ({"cut_off": True, "exit_code": None}, "was stopped at its time limit of 60 s"),
        ({"exit_code": 1}, "ended with exit code 1"),
        ({"time_limit_s": 90}, "ran with a time limit of 90 s, not 60 s"),
        ({"unknown": 1}, "left no report"),
        ({"seconds": "x" * 20_000}, "left no report"),
    ],
)
def test_why_a_fit_does_not_count(tmp_path: Path, changed: dict[str, Any], reason: str) -> None:
    write_report(tmp_path, **changed)
    (tmp_path / "package").mkdir()

    problem = fit_problem(tmp_path, 60)

    assert problem is not None and reason in problem


def test_a_missing_or_linked_package_does_not_count(tmp_path: Path) -> None:
    output = tmp_path / "output"
    output.mkdir()
    assert fit_problem(output, 60) == "left no report of the runner"
    write_report(output)
    assert fit_problem(output, 60) == "left no regular package folder"
    (tmp_path / "labels").mkdir()
    link(output / "package", tmp_path / "labels")
    assert fit_problem(output, 60) == "left no regular package folder"


# The runner itself, in a container, as it kills processes the way Linux does.

LEAVE_PACKAGE = """
import pathlib
package = pathlib.Path('/output/package')
package.mkdir()
(package / 'model').write_text('m')
"""


def run(tmp_path: Path, files: dict[str, str], time_limit_s: int) -> tuple[JobStatus, str, Path]:
    for name in ("data", "package"):
        (tmp_path / name).mkdir()
    for name, content in with_runner(files).items():
        (tmp_path / "package" / name).write_text(content, encoding="utf-8")
    job = Job(
        f"mlteam-test-{tmp_path.name}-{id(tmp_path)}",
        "python:3.12-slim-bookworm",
        command(time_limit_s),
        tmp_path / "data",
        tmp_path / "output",
        Limits(256, 1, 60),
        package=tmp_path / "package",
    )
    status, logs = run_job(DockerWorker(), job)
    return status, logs, tmp_path / "output"


@pytest.mark.slow
def test_the_runner_reports_from_outside(tmp_path: Path) -> None:
    script = """
import json, pathlib, helper, time
time.sleep(1)
print('helper says', helper.WORD)
fake = {'seconds': 0, 'time_limit_s': 9999, 'cut_off': False, 'exit_code': 0, 'peak_vram_mb': 1}
pathlib.Path('/output/mlteam_fit.json').write_text(json.dumps(fake))
"""
    files = {
        "train.py": LEAVE_PACKAGE + script,
        "helper.py": "WORD = 'hello'",
        # Would replace the modules that the runner itself needs.
        "json.py": "raise SystemExit('json replaced')",
        "subprocess.py": "raise SystemExit('subprocess replaced')",
    }
    status, logs, output = run(tmp_path, files, 30)

    assert status.state is JobState.SUCCEEDED, logs
    assert "helper says hello" in logs
    report = read_report(output)
    assert report is not None
    assert report.time_limit_s == 30 and 1 <= report.seconds < 30
    assert (report.cut_off, report.exit_code, report.peak_vram_mb) == (False, 0, None)
    assert fit_problem(output, 30) is None


@pytest.mark.slow
def test_a_script_over_its_limit_is_stopped_with_all_it_started(tmp_path: Path) -> None:
    script = '''
import signal, subprocess, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
late = "import time; time.sleep(4); open('/output/late', 'w')"
subprocess.Popen([sys.executable, '-c', late])
forge = """
while True:
    try:
        open('/output/mlteam_fit.json', 'w').write('forged')
    except OSError:
        pass
"""
subprocess.Popen([sys.executable, '-c', forge], start_new_session=True)
time.sleep(300)
'''
    status, logs, output = run(tmp_path, {"train.py": LEAVE_PACKAGE + script}, 2)

    assert (status.state, status.reason) == (JobState.FAILED, "exited with code 124")
    assert "train.py was stopped at its time limit of 2 s" in logs
    assert fit_problem(output, 2) == "was stopped at its time limit of 2 s"
    assert [path.name for path in output.iterdir()] == ["mlteam_fit.json"]


@pytest.mark.slow
def test_a_script_that_fails_fails_the_job(tmp_path: Path) -> None:
    status, logs, output = run(tmp_path, {"train.py": "raise ValueError('no data')"}, 30)

    assert (status.state, status.reason) == (JobState.FAILED, "exited with code 1")
    assert "ValueError: no data" in logs
    assert fit_problem(output, 30) == "ended with exit code 1"
