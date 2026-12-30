"""Metric plugins: names, directions, units and losses."""

from collections.abc import Iterator

import numpy as np
import pytest

from agentic_ml_team import metrics
from agentic_ml_team.acceptance import Acceptance
from agentic_ml_team.config import ConfigError, Settings
from agentic_ml_team.metrics import PLUGINS, ROW_LOSSES, Direction, MetricPlugin, Unit

PROBABILITIES = np.array([[0.9, 0.1], [0.4, 0.6], [0.8, 0.2]])
TRUTH = np.array([0, 1, 1])


@pytest.fixture
def per_query() -> Iterator[MetricPlugin]:
    plugin = metrics.register(
        MetricPlugin("made_up", Direction.HIGHER, Unit.QUERY, lambda found, truth: found - truth)
    )
    yield plugin
    del PLUGINS["made_up"]


@pytest.mark.parametrize(
    ("name", "direction", "score"),
    [
        ("log_loss", Direction.LOWER, -np.log([0.9, 0.6, 0.2]).mean()),
        ("brier", Direction.LOWER, (0.01 + 0.16 + 0.64) / 3),
        ("accuracy", Direction.HIGHER, 2 / 3),
    ],
)
def test_the_tabular_plugins(name: str, direction: Direction, score: float) -> None:
    plugin = PLUGINS[name]
    losses = plugin.losses(PROBABILITIES, TRUTH)
    assert (plugin.name, plugin.direction, plugin.unit) == (name, direction, Unit.ROW)
    assert plugin.score(losses) == pytest.approx(score)
    assert metrics.mean_score(name, losses) == plugin.score(losses)
    assert metrics.direction(name) == direction


def test_the_score_follows_the_direction_and_not_the_name(per_query: MetricPlugin) -> None:
    losses = np.array([0.1, 0.3])
    assert metrics.mean_score("made_up", losses) == pytest.approx(0.8)
    assert metrics.direction("made_up") == Direction.HIGHER
    assert set(metrics.losses_by(Unit.QUERY)) >= {"made_up"}
    assert "made_up" not in metrics.losses_by(Unit.ROW) and "made_up" not in ROW_LOSSES


def test_a_name_is_registered_once(per_query: MetricPlugin) -> None:
    with pytest.raises(ValueError, match="already registered"):
        metrics.register(per_query)


def test_a_campaign_does_not_mix_rows_and_queries(
    per_query: MetricPlugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql://unused")
    settings = Settings(
        _env_file=None, primary_metric="made_up", min_gain=0.01, guard_hard_limits={"accuracy": 0.1}
    )
    with pytest.raises(ConfigError, match="made_up is per query, accuracy is per row"):
        Acceptance.from_settings(settings, (0, 1))
    alone = settings.model_copy(update={"guard_metrics": ()})
    assert Acceptance.from_settings(alone, (0, 1)).primary_metric == "made_up"
