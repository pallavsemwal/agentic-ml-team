"""The gate gives the same verdicts on the stored losses of a real Titanic baseline.

``data/titanic_losses.npz`` has a loss for each development row and seed of that baseline, and no
other data. The candidates are made from it. The verdicts were written down before metrics became
plugins, so a change to them is a change to the gate.
"""

from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from agentic_ml_team.acceptance import (
    Acceptance,
    Candidate,
    Champion,
    Guard,
    Losses,
    StatisticalRule,
)
from agentic_ml_team.noise import measure
from agentic_ml_team.proposals import Proposal
from agentic_ml_team.thresholds import NoiseRule

SEEDS = (0, 1, 2, 3, 4)
Table = dict[str, np.ndarray]


@pytest.fixture(scope="module")
def stored() -> Table:
    with np.load(Path(__file__).parent / "data" / "titanic_losses.npz") as found:
        return {name: found[name].astype(np.float64) for name in found.files}


def scaled(stored: Table, by: float) -> Table:
    """Every probabilistic loss smaller by this factor, and the same rows right."""
    return stored | {name: stored[name] * by for name in ("log_loss", "brier")}


def reseeded(stored: Table) -> Table:
    """The same model with its seeds in another order: a change that is only noise."""
    return {name: np.roll(values, 1, axis=1) for name, values in stored.items()}


def less_accurate(stored: Table) -> Table:
    """A real gain in the probabilities, with 20 more rows wrong on every seed."""
    wrong = stored["accuracy"].copy()
    wrong[np.flatnonzero(wrong.sum(axis=1) == 0)[:20]] = 1
    return scaled(stored, 0.9) | {"accuracy": wrong}


CHANGES = {
    "gain": lambda stored: scaled(stored, 0.9),
    "small gain": lambda stored: scaled(stored, 0.99),
    "loss": lambda stored: scaled(stored, 1.1),
    "noise": reseeded,
    "guard": less_accurate,
}
VERDICTS: dict[tuple[str, str], tuple[str, float, tuple[str, ...]]] = {
    ("log_loss", "gain"): (
        "accept",
        0.042630738,
        ("log_loss gained 0.04263 with t 19.35, and no guard failed",),
    ),
    ("brier", "gain"): (
        "accept",
        0.013221446,
        ("brier gained 0.01322 with t 16.43, and no guard failed",),
    ),
    ("log_loss", "small gain"): (
        "reject",
        0.004263074,
        ("the gain 0.004263 is below the minimum 0.0121",),
    ),
    ("brier", "small gain"): (
        "reject",
        0.001322145,
        ("the gain 0.001322 is below the minimum 0.00479",),
    ),
    ("log_loss", "loss"): (
        "reject",
        -0.042630738,
        ("t is -19.35, not above 2.58", "the gain -0.04263 is below the minimum 0.0121"),
    ),
    ("brier", "loss"): (
        "reject",
        -0.013221446,
        ("t is -16.43, not above 2.58", "the gain -0.01322 is below the minimum 0.00479"),
    ),
    ("log_loss", "noise"): (
        "reject",
        0.0,
        ("t is 0.00, not above 2.58", "the gain 0 is below the minimum 0.0121"),
    ),
    ("brier", "noise"): (
        "reject",
        0.0,
        ("t is 0.00, not above 2.58", "the gain 0 is below the minimum 0.00479"),
    ),
    ("log_loss", "guard"): (
        "reject",
        0.042630738,
        (
            "guard accuracy got worse by 0.02805 (t -4.53)",
            "guard accuracy got worse by 0.02805, over its limit 0.0141",
        ),
    ),
    ("brier", "guard"): (
        "reject",
        0.013221446,
        (
            "guard accuracy got worse by 0.02805 (t -4.53)",
            "guard accuracy got worse by 0.02805, over its limit 0.0141",
        ),
    ),
}


@pytest.mark.parametrize("metric", ["log_loss", "brier"])
@pytest.mark.parametrize("change", CHANGES)
def test_stored_losses_get_the_same_verdict(stored: Table, metric: str, change: str) -> None:
    rule = NoiseRule()
    limits = {name: rule.threshold(measure(values).s_seed or 0) for name, values in stored.items()}
    policy = StatisticalRule(
        1, 0.05, 10, limits[metric], 1.645, (Guard("accuracy", limits["accuracy"]),)
    )
    judge = Acceptance(policy, metric, ("accuracy",), SEEDS)
    rows = np.arange(len(stored[metric]))
    champion = Champion(uuid4(), 1, Losses("folds", rows, SEEDS, stored))
    candidate = Candidate(
        uuid4(),
        Proposal("p", "p", Decimal(1)),
        Losses("folds", rows, SEEDS, CHANGES[change](stored)),
    )

    verdict, stands = judge.judge(champion, candidate)

    decision, gain, reasons = VERDICTS[metric, change]
    assert (verdict.decision, verdict.reasons) == (decision, reasons)
    assert verdict.gains[metric].mean == pytest.approx(gain, rel=1e-6, abs=1e-12)
    assert (stands is champion) == (decision != "accept")
    first = {name: values[:, :1] for name, values in candidate.losses.by_metric.items()}
    screened = replace(
        candidate, losses=replace(candidate.losses, seeds=SEEDS[:1], by_metric=first)
    )
    early, _ = judge.judge(champion, screened)
    assert early.decision == ("drop" if early.gains[metric].mean <= 0 else "more_seeds")
