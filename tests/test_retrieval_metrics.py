"""nDCG@10 and recall@100 for each query, against what BEIR's own evaluator gave."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agentic_ml_team.metrics import PLUGINS, Direction, Unit, mean_score
from agentic_ml_team.retrieval_metrics import RankingError, ndcg, recall

NAMES = ("ndcg_at_10", "recall_at_100")


@pytest.fixture(scope="module")
def beir() -> dict[str, Any]:
    path = Path(__file__).parent / "data" / "beir_evaluator.json"
    found: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return found


@pytest.mark.parametrize("name", NAMES)
def test_every_query_matches_beirs_evaluator(beir: dict[str, Any], name: str) -> None:
    plugin, queries = PLUGINS[name], list(beir["rankings"])
    assert (plugin.direction, plugin.unit) == (Direction.HIGHER, Unit.QUERY)

    losses = plugin.losses(
        [beir["rankings"][query] for query in queries],
        [beir["relevance"][query] for query in queries],
    )

    expected = np.array([beir[name][query] for query in queries])
    assert len(set(expected.round(3))) > 5  # The fixture tells queries apart.
    np.testing.assert_allclose(1 - losses, expected, rtol=0, atol=1e-9)
    assert mean_score(name, losses) == pytest.approx(beir["mean"][name], abs=6e-6)


def test_a_calculation_by_hand() -> None:
    labels = {"a": 1, "b": 1, "z": 0}
    assert ndcg(["a", "b"], labels, 10) == 1
    # Relevant at ranks 2 and 3: (1/log2(3) + 1/log2(4)) / (1 + 1/log2(3)).
    assert ndcg(["z", "a", "b"], labels, 10) == pytest.approx(0.693426, abs=1e-6)
    assert ndcg(["z", "a", "b"], labels, 1) == 0
    assert recall(["z", "a", "b"], labels, 2) == 0.5


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    ("rankings", "relevance", "message"),
    [
        ([["a"]], [{"a": 1}, {"a": 1}], "1 rankings for 2 queries"),
        ([["a", "a"]], [{"a": 1}], "query 0 names a passage twice"),
        ([["a"]], [{"a": 0}], "query 0 has no relevant passage"),
    ],
)
def test_what_cannot_be_scored_is_refused(
    name: str, rankings: Any, relevance: Any, message: str
) -> None:
    with pytest.raises(RankingError, match=message):
        PLUGINS[name].losses(rankings, relevance)
