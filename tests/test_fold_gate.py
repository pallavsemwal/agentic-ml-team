"""The gate on retrieval metrics, and on F1, which has one score for a whole fold."""

from dataclasses import replace
from decimal import Decimal
from uuid import uuid4

import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import f1_score

from agentic_ml_team.acceptance import (
    Acceptance,
    Candidate,
    Champion,
    EvidenceError,
    Guard,
    Losses,
    StatisticalRule,
    Verdict,
    measure,
)
from agentic_ml_team.metrics import PLUGINS, MetricError
from agentic_ml_team.proposals import Proposal

SEEDS = (0, 1, 2, 3, 4)
FOLDS = 5


def rule(min_gain: float, *guards: Guard) -> StatisticalRule:
    return StatisticalRule(1, 0.05, 10, min_gain, 1.645, guards)


def judge(gate: Acceptance, champion: Losses, candidate: Losses) -> Verdict:
    change = Candidate(uuid4(), Proposal("p", "p", Decimal(1)), candidate)
    verdict, _ = gate.judge(Champion(uuid4(), 1, champion), change)
    return verdict


# Retrieval: each query is a row.


def searched(first: int, found: int, queries: int = 400) -> Losses:
    """Losses from rankings of 120 passages. Each query has 4 relevant ones: one at rank ``first``,
    give or take one, and ``found`` more just inside the first 100. The rest are not ranked.
    """
    tables: dict[str, list[np.ndarray]] = {"ndcg_at_10": [], "recall_at_100": []}
    for seed in SEEDS:
        shift = np.random.default_rng(seed).integers(-1, 2, queries)
        rankings, labels = [], []
        for query in range(queries):
            ranking = [f"other{n}" for n in range(120)]
            ranking[first - 1 + shift[query]] = "a"
            for place, passage in enumerate("bcd"[:found]):
                ranking[90 + place] = passage
            rankings.append(ranking)
            labels.append(dict.fromkeys("abcd", 1))
        for name, table in tables.items():
            table.append(PLUGINS[name].losses(rankings, labels))
    by_metric = {name: np.stack(table, axis=1) for name, table in tables.items()}
    return Losses("folds", np.arange(queries), SEEDS, by_metric)


def test_a_gain_at_the_top_that_loses_recall_is_rejected() -> None:
    guard = Guard("recall_at_100", 0.02)
    gate = Acceptance(rule(0.005, guard), "ndcg_at_10", ("recall_at_100",), SEEDS)
    champion = searched(first=5, found=3)

    better = judge(gate, champion, searched(first=2, found=3))
    assert better.decision == "accept", better.reasons

    narrow = judge(gate, champion, searched(first=2, found=2))
    assert narrow.gains["ndcg_at_10"].mean == better.gains["ndcg_at_10"].mean > 0.1
    assert narrow.gains["recall_at_100"].mean == pytest.approx(-0.25)
    assert narrow.decision == "reject"
    assert narrow.reasons[-1] == "guard recall_at_100 got worse by 0.25, over its limit 0.02"


# F1: one score for each fold and seed.


def classified(skill: float, change: int, rows: int = 760) -> Losses:
    """A made-up classifier's F1 and accuracy losses. Each ``change`` is another model: which rows
    it gets wrong stays mostly the same over its seeds.
    """
    data, own = np.random.default_rng(0), np.random.default_rng((1, change))
    f1, wrong = np.empty((FOLDS, len(SEEDS))), np.empty((FOLDS * rows, len(SEEDS)))
    for fold in range(FOLDS):
        truth = (data.random(rows) < 0.4).astype(int)
        lean = (2 * truth - 1) * skill + data.normal(0, 0.6, rows) + own.normal(0, 0.5, rows)
        for seed in range(len(SEEDS)):
            score = 1 / (1 + np.exp(-(lean + own.normal(0, 0.3, rows))))
            given = np.stack([1 - score, score], axis=1)
            f1[fold, seed] = PLUGINS["f1"].losses(given, truth)[0]
            rows_of_fold = slice(fold * rows, (fold + 1) * rows)
            wrong[rows_of_fold, seed] = PLUGINS["accuracy"].losses(given, truth)
    ids = np.arange(FOLDS * rows)
    return Losses("folds", ids, SEEDS, {"accuracy": wrong}, by_fold={"f1": f1})


F1_GATE = Acceptance(rule(0.005, Guard("accuracy", 0.02)), "f1", ("accuracy",), SEEDS)


def test_an_f1_gate_accepts_a_clear_gain_and_rejects_noise() -> None:
    champion = classified(0.5, 0)

    better = judge(F1_GATE, champion, classified(0.8, 1))
    assert better.decision == "accept", better.reasons
    assert better.gains["f1"].df == FOLDS - 1 and better.gains["accuracy"].df is None

    noise = judge(F1_GATE, champion, classified(0.5, 2))
    assert noise.decision == "reject"
    worse = judge(F1_GATE, champion, classified(0.3, 3))
    assert worse.decision == "reject" and worse.gains["f1"].mean < 0


def test_f1_can_be_a_guard_of_a_per_row_metric() -> None:
    gate = Acceptance(rule(0.005, Guard("f1", 0.01)), "accuracy", ("f1",), SEEDS)
    champion = classified(0.5, 0)
    better = classified(0.8, 1)
    assert judge(gate, champion, better).decision == "accept"
    lost = replace(better, by_fold={"f1": champion.by_fold["f1"] + 0.05})
    assert "guard f1 got worse by 0.05" in "; ".join(judge(gate, champion, lost).reasons)


def test_f1_is_that_of_the_second_class() -> None:
    truth = np.array([0, 1, 1, 0, 1])
    given = np.array([[0.2, 0.8], [0.1, 0.9], [0.7, 0.3], [0.9, 0.1], [0.4, 0.6]])
    [loss] = PLUGINS["f1"].losses(given, truth)
    assert loss == pytest.approx(1 - f1_score(truth, given.argmax(axis=1)))
    assert PLUGINS["f1"].score(np.array([loss])) == pytest.approx(2 / 3)
    with pytest.raises(MetricError, match="two classes"):
        PLUGINS["f1"].losses(np.ones((2, 3)) / 3, np.array([0, 1]))


def test_whole_folds_by_hand() -> None:
    gains = np.array([[0.1, 0.3], [0.1, 0.1], [0.0, 0.0]])  # Folds average 0.2, 0.1 and 0.
    result = measure(np.ones((3, 2)), 1 - gains, whole_folds=True)
    assert result.mean == pytest.approx(0.1)
    assert result.s_row == pytest.approx(0.1)
    seed = np.std([0.2 / 3, 0.4 / 3], ddof=1)
    assert result.se == pytest.approx(np.sqrt(0.01 * (1 / 3 + 1 / 2) + seed**2 / 2))
    assert result.df == 2
    # The same chance as the limits for rows.
    limit = StatisticalRule.limit(2.5758, 4)
    assert limit == pytest.approx(4.604, abs=0.001)
    assert StatisticalRule.limit(2.5758, None) == 2.5758


def test_noise_rarely_passes_the_test_on_whole_folds() -> None:
    """10,000 changes that are only noise, whose seeds mostly agree within a fold."""
    rng, trials = np.random.default_rng(0), 10_000
    folds = rng.normal(0, 0.02, (trials, FOLDS, 1))
    gains = folds + rng.normal(0, 0.005, (trials, FOLDS, len(SEEDS)))
    needed = rule(0).limit(rule(0).accept_t, FOLDS - 1)
    zero = np.zeros((FOLDS, len(SEEDS)))
    passed = sum((measure(zero, -g, whole_folds=True).t or 0) > needed for g in gains)
    assert passed / trials < 0.005
    # Fold x seed as independent scores would let through many more.
    independent = gains.reshape(trials, -1)
    t = independent.mean(1) / (independent.std(1, ddof=1) / np.sqrt(independent.shape[1]))
    assert np.mean(t > stats.t.ppf(0.995, independent.shape[1] - 1)) > 0.05


def test_losses_of_whole_folds_are_checked() -> None:
    good = classified(0.5, 0)
    with pytest.raises(EvidenceError, match="one loss per fold and seed"):
        replace(good, by_fold={"f1": np.zeros((5, 3))})
    with pytest.raises(EvidenceError, match="not finite"):
        replace(good, by_fold={"f1": np.full((5, 5), np.nan)})
    with pytest.raises(EvidenceError, match="no losses for f1"):
        judge(F1_GATE, replace(good, by_fold={}), replace(good, by_fold={}))
    with pytest.raises(EvidenceError, match="only one of the two has f1"):
        judge(F1_GATE, good, replace(good, by_fold={}))
