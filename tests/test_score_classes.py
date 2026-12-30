"""Scoring a champion's own model by its probabilities, as the final test does."""

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agentic_ml_team.evaluator import EvaluationError, Evaluator
from agentic_ml_team.worker import Job, JobState, JobStatus, Limits

# The probability of the second class, for each row.
SECOND = [0.9, 0.6, 0.4, 0.2]


class PredictingWorker:
    """Answers every job with ``SECOND``, whatever the order of its rows."""

    sandboxed = True

    def __init__(self, classes: list[str]) -> None:
        self.classes = classes
        self.jobs: list[Job] = []

    def submit(self, job: Job) -> str:
        self.jobs.append(job)
        table = pq.read_table(job.data)
        second = np.array([SECOND[row] for row in table["row"].to_pylist()])
        job.output.mkdir()
        out: dict[str, Any] = {"mlteam_row_id": table["mlteam_row_id"]}
        for name, values in zip(self.classes, (1 - second, second), strict=True):
            out[f"probability_{name}"] = values
        pq.write_table(pa.table(out), job.output / "predictions.parquet")
        return job.name

    def status(self, job_id: str) -> JobStatus:
        return JobStatus(JobState.SUCCEEDED)

    def logs(self, job_id: str) -> str | None:
        return ""

    def cancel(self, job_id: str) -> None: ...

    def remove(self, job_id: str) -> None: ...


def score(tmp_path: Path, labels: list[Any], metric: str) -> tuple[float, Job]:
    classes = [str(value) for value in sorted(set(labels))]
    worker = PredictingWorker(classes)
    table = pa.table({"row": range(4), "target": labels})
    evaluator = Evaluator(worker, tmp_path, Limits(64, 1, 1))
    found = evaluator.score_classes("image", table, np.arange(4), "target", metric, classes)
    [job] = worker.jobs
    return found[metric].value, job


@pytest.mark.parametrize(
    "labels", [[1, 0, 0, 0], [True, False, False, False], ["y", "n", "n", "n"]]
)
def test_likeliest_class_is_the_prediction(tmp_path: Path, labels: list[Any]) -> None:
    value, job = score(tmp_path, labels, "accuracy")
    assert value == 0.75
    # The model in the package itself, through the path that cross-validation uses.
    assert job.command[-2:] == ("--artifacts", ".")
    assert job.package is None


@pytest.mark.parametrize("labels", [[1, 0, 1, 0], [1.0, 0.0, 1.0, 0.0]])
def test_ranking_metric_gets_the_probability_of_class_1(tmp_path: Path, labels: list[Any]) -> None:
    assert score(tmp_path, labels, "roc_auc")[0] == 0.75


def test_ranking_metric_needs_a_class_1(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="class 1"):
        score(tmp_path, ["y", "n", "n", "n"], "roc_auc")


@pytest.mark.parametrize("metric", ["accuracy", "roc_auc"])
def test_one_prediction_gives_the_frozen_metric_and_the_losses_of_each_row(
    tmp_path: Path, metric: str
) -> None:
    worker = PredictingWorker(["0", "1"])
    table = pa.table({"row": range(4), "target": [1, 0, 0, 0]})
    evaluator = Evaluator(worker, tmp_path, Limits(64, 1, 1))
    found = evaluator.score_classes("image", table, np.arange(4), "target", metric, ["0", "1"])

    assert len(worker.jobs) == 1
    assert next(iter(found)) == metric
    assert set(found) == {metric, "log_loss", "brier", "accuracy"}
    of_truth = np.array([0.9, 0.4, 0.6, 0.8])
    expected = {
        "log_loss": -np.log(of_truth),
        "brier": (1 - of_truth) ** 2,
        "accuracy": np.array([0, 1, 0, 0]),
    }
    for name, losses in expected.items():
        mean = losses.mean()
        assert found[name].losses == pytest.approx(losses)
        assert found[name].value == pytest.approx(1 - mean if name == "accuracy" else mean)
    if metric == "roc_auc":
        assert found[metric].losses is None and found[metric].value == 1.0


def test_class_that_no_development_row_has_counts_as_missed(tmp_path: Path) -> None:
    """The model cannot name it. That is no failure of the package, which would keep the test set
    sealed for good.
    """
    worker = PredictingWorker(["n", "y"])
    table = pa.table({"row": range(4), "target": ["y", "rare", "n", "n"]})
    evaluator = Evaluator(worker, tmp_path, Limits(64, 1, 1))
    found = evaluator.score_classes("image", table, np.arange(4), "target", "accuracy", ["n", "y"])
    assert found["accuracy"].value == 0.75
    assert found["log_loss"].losses == pytest.approx(
        [-np.log(0.9), -np.log(1e-15), -np.log(0.6), -np.log(0.8)]
    )
