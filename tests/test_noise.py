"""Per-row losses, their noise, and what the evaluator accepts as probabilities."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sklearn.metrics import brier_score_loss, log_loss

from agentic_ml_team import baseline
from agentic_ml_team.evaluator import EvaluationError, read_probabilities
from agentic_ml_team.metrics import ROW_LOSSES
from agentic_ml_team.noise import measure
from agentic_ml_team.spec import TrainingSettings
from agentic_ml_team.worker import Limits


def test_noise_follows_the_planning_doc() -> None:
    # Row averages 1, 2, 6 and seed averages 2, 4, by hand.
    noise = measure(np.array([[0.0, 2.0], [1.0, 3.0], [5.0, 7.0]]))
    assert noise.mean == 3
    assert noise.s_row == pytest.approx(math.sqrt(7))
    assert noise.s_seed == pytest.approx(math.sqrt(2))
    assert noise.se == pytest.approx(math.sqrt(7 / 3 + 2 / 2))
    assert noise.reseed_gain == pytest.approx(math.sqrt(2) * math.sqrt(2 / 2))


def test_a_lucky_seed_is_seed_noise_and_not_row_noise() -> None:
    noise = measure(np.array([[1.0, 2.0, 3.0]] * 4))
    assert (noise.s_row, noise.s_seed) == (0, 1)


def test_one_seed_has_no_seed_noise_to_report() -> None:
    noise = measure(np.array([[1.0], [2.0]]))
    assert (noise.s_seed, noise.se, noise.reseed_gain) == (None, None, None)


def test_row_losses_average_to_the_usual_scores() -> None:
    rng = np.random.default_rng(0)
    truth, positive = rng.integers(0, 2, 50), rng.uniform(0.01, 0.99, 50)
    probabilities = np.column_stack([1 - positive, positive])
    means = {name: loss(probabilities, truth).mean() for name, loss in ROW_LOSSES.items()}
    assert means["log_loss"] == pytest.approx(log_loss(truth, positive))
    assert means["brier"] == pytest.approx(brier_score_loss(truth, positive))
    assert means["accuracy"] == pytest.approx(((positive > 0.5) != truth).mean())


def test_brier_adds_up_the_classes_when_there_are_more_than_two() -> None:
    losses = ROW_LOSSES["brier"](np.array([[0.5, 0.3, 0.2]]), np.array([0]))
    assert losses.tolist() == pytest.approx([0.25 + 0.09 + 0.04])


def test_a_sure_but_wrong_prediction_has_a_finite_loss() -> None:
    losses = ROW_LOSSES["log_loss"](np.array([[1.0, 0.0]]), np.array([1]))
    assert losses.tolist() == pytest.approx([-math.log(1e-15)])


def write(path: Path, **columns: Any) -> Path:
    table = {"mlteam_row_id": [1, 0], "probability_0": [0.25, 1.0], "probability_1": [0.75, 0.0]}
    pq.write_table(
        pa.table({name: v for name, v in (table | columns).items() if v is not None}), path
    )
    return path


def test_probabilities_are_read_in_row_id_order(tmp_path: Path) -> None:
    values = read_probabilities(write(tmp_path / "p.parquet"), 2, ["0", "1"])
    assert values.tolist() == [[1.0, 0.0], [0.25, 0.75]]


@pytest.mark.parametrize(
    ("columns", "problem"),
    [
        ({"probability_1": None}, "must have the columns"),
        ({"probability_1": [0.75, None]}, "must hold a probability for every row"),
        ({"probability_1": ["a", "b"]}, "must hold a probability for every row"),
        ({"probability_1": [0.75, float("nan")]}, "not finite"),
        ({"probability_0": [-0.25, 1.0], "probability_1": [1.25, 0.0]}, "from 0 to 1"),
        ({"probability_1": [0.7, 0.0]}, "add up to 1"),
        ({"mlteam_row_id": [0, 0]}, "row IDs differ or repeat"),
    ],
)
def test_bad_probabilities_are_refused(
    tmp_path: Path, columns: dict[str, Any], problem: str
) -> None:
    with pytest.raises(EvaluationError, match=problem):
        read_probabilities(write(tmp_path / "p.parquet", **columns), 2, ["0", "1"])


def test_only_folds_give_the_job_a_seed() -> None:
    settings = TrainingSettings(
        preset="medium_quality", time_limit_s=5, drop_columns=[], reason="r"
    )
    limits = Limits(2048, 1, 99)
    plain, seeded = (
        baseline.job_files(settings, target="y", metric="log_loss", limits=limits, seed=seed)
        for seed in (None, 3)
    )
    assert "seed" not in plain["settings.json"]
    assert '"seed": 3' in seeded["settings.json"]
