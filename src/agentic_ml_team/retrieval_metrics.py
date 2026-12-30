"""Retrieval metrics for each query, from a ranked list of passages and their relevance labels.

They follow BEIR's evaluator (``pytrec_eval``), so the scores can be compared with published ones:
the gain of a passage is its relevance itself, and the discount is log2 of its rank plus 1. As in
BEIR, a passage without a label counts as not relevant.

The caller ranks. BEIR orders passages with the same score by descending ID.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

Ranking = Sequence[Any]  # Passage IDs, the best first, each once.
Relevance = Mapping[Any, int]  # A query's labelled passages. 0 is not relevant.


class RankingError(ValueError):
    """The rankings or the labels cannot be scored."""


def ndcg(ranking: Ranking, relevance: Relevance, k: int) -> float:
    gains = [max(relevance.get(passage, 0), 0) for passage in ranking[:k]]
    best = sorted((gain for gain in relevance.values() if gain > 0), reverse=True)[:k]
    return _discounted(gains) / _discounted(best)


def recall(ranking: Ranking, relevance: Relevance, k: int) -> float:
    relevant = {passage for passage, label in relevance.items() if label > 0}
    return len(relevant.intersection(ranking[:k])) / len(relevant)


def _discounted(gains: Sequence[int]) -> float:
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def ndcg_at_10_losses(rankings: Sequence[Ranking], relevance: Sequence[Relevance]) -> np.ndarray:
    """1 minus nDCG@10 for each query, in the order given."""
    _check(rankings, relevance)
    pairs = zip(rankings, relevance, strict=True)
    return np.array([1 - ndcg(ranking, labels, 10) for ranking, labels in pairs])


def recall_at_100_losses(rankings: Sequence[Ranking], relevance: Sequence[Relevance]) -> np.ndarray:
    """1 minus recall@100 for each query, in the order given."""
    _check(rankings, relevance)
    pairs = zip(rankings, relevance, strict=True)
    return np.array([1 - recall(ranking, labels, 100) for ranking, labels in pairs])


def _check(rankings: Sequence[Ranking], relevance: Sequence[Relevance]) -> None:
    if len(rankings) != len(relevance):
        raise RankingError(f"{len(rankings)} rankings for {len(relevance)} queries")
    for number, (ranking, labels) in enumerate(zip(rankings, relevance, strict=True)):
        if len(set(ranking)) != len(ranking):
            raise RankingError(f"the ranking of query {number} names a passage twice")
        if not any(label > 0 for label in labels.values()):
            raise RankingError(f"query {number} has no relevant passage, so it has no score")
