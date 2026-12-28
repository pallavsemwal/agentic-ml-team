"""The smallest gain and the guards' limits that a dataset's seed noise gives. ``test_loop`` and
``test_cross_validation`` check that they are stored and used.
"""

from uuid import uuid4

import pytest

from agentic_ml_team.config import ConfigError, Settings, load_settings
from agentic_ml_team.store import DatasetThreshold
from agentic_ml_team.thresholds import NoiseRule, describe, resolve


def measured(**noise: float) -> dict[str, DatasetThreshold]:
    rule = NoiseRule()
    return {
        metric: DatasetThreshold(
            data_hash="d", metric=metric, experiment_id=uuid4(), seeds=2, seed_noise=value,
            multiplier=rule.multiplier, floor=rule.floor, value=rule.threshold(value),
        )
        for metric, value in noise.items()
    }  # fmt: skip


BANK = measured(log_loss=0.00047, brier=0.00005, accuracy=0.00023)


@pytest.fixture(autouse=True)
def no_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql://unused")
    for name in (
        "MIN_GAIN", "GUARD_HARD_LIMITS", "GUARD_METRICS", "PRIMARY_METRIC",
        "THRESHOLD_MULTIPLIER", "THRESHOLD_FLOOR",
    ):  # fmt: skip
        monkeypatch.delenv(f"MLTEAM_{name}", raising=False)


def test_bank_gets_about_what_was_set_by_hand() -> None:
    assert NoiseRule.from_settings(load_settings()) == NoiseRule(3, 0.0005)
    found = resolve(load_settings(), BANK)
    assert found.min_gain == 0.00141
    assert found.min_gain == pytest.approx(0.0015, rel=0.1)
    assert found.guard_hard_limits == {"accuracy": 0.00069}


def test_the_multiplier_and_the_floor_are_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    assert NoiseRule().threshold(0) == 0.0005
    monkeypatch.setenv("MLTEAM_THRESHOLD_MULTIPLIER", "2")
    monkeypatch.setenv("MLTEAM_THRESHOLD_FLOOR", "0.001")
    rule = NoiseRule.from_settings(load_settings())
    assert (rule.threshold(0.004), rule.threshold(0.0004)) == (0.008, 0.001)
    monkeypatch.setenv("MLTEAM_THRESHOLD_MULTIPLIER", "0")
    with pytest.raises(ConfigError, match="MLTEAM_THRESHOLD_MULTIPLIER"):
        load_settings()


def test_what_is_set_by_hand_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLTEAM_MIN_GAIN", "0")
    monkeypatch.setenv("MLTEAM_GUARD_METRICS", "accuracy,brier")
    monkeypatch.setenv("MLTEAM_GUARD_HARD_LIMITS", "accuracy=0.002")
    settings = load_settings()
    found = resolve(settings, BANK)
    assert found.min_gain == 0
    assert found.guard_hard_limits == {"accuracy": 0.002, "brier": 0.0005}
    assert describe(settings, BANK) == [
        "min_gain, log loss: 0, set by MLTEAM_MIN_GAIN (measured: 0.00141)",
        "Guard limit, accuracy: 0.002, set by MLTEAM_GUARD_HARD_LIMITS (measured: 0.00069)",
        "Guard limit, brier: 0.0005, the floor, as 3 x the seed noise 5e-05 over 2 seeds is less",
    ]


def test_the_primary_metric_has_its_own_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLTEAM_PRIMARY_METRIC", "brier")
    noisy = measured(log_loss=0.1, brier=0.02, accuracy=0.01)
    assert resolve(load_settings(), noisy).min_gain == 0.06


def test_nothing_measured_leaves_the_settings_as_they_are() -> None:
    settings = load_settings()
    assert resolve(settings, {}) == settings
    assert describe(settings, {}) == [
        "min_gain, log loss: not set", "Guard limit, accuracy: not set",
    ]  # fmt: skip
