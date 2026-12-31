"""The acceptance rule and the champion, on made-up per-row losses (D-002, ADR 0007)."""

import math
from dataclasses import replace
from decimal import Decimal
from uuid import uuid4

import numpy as np
import pytest

from agentic_ml_team import acceptance
from agentic_ml_team.acceptance import (
    Acceptance,
    Candidate,
    Champion,
    Decision,
    Evidence,
    EvidenceError,
    Flag,
    Guard,
    Losses,
    PolicyError,
    Ruling,
    StatisticalRule,
    measure,
)
from agentic_ml_team.config import ConfigError, Settings, load_settings
from agentic_ml_team.proposals import Proposal
from agentic_ml_team.store import Outcome

ROWS = 700
SEEDS = (0, 1, 2, 3, 4)
RULE = StatisticalRule(
    screen_seeds=1,
    family_alpha=0.05,
    max_proposals=10,
    min_gain=0.01,
    guard_t=1.645,
    guards=(Guard("accuracy", 0.02),),
)
JUDGE = Acceptance(RULE, "log_loss", ("accuracy",), SEEDS)
SAME = np.zeros((ROWS, len(SEEDS)))


def noise(size: float, seed: int = 0) -> np.ndarray:
    """Noise per row, the same for every seed, that averages to exactly zero."""
    values = np.random.default_rng(seed).normal(0, size, ROWS)
    return np.repeat((values - values.mean())[:, None], len(SEEDS), axis=1)


def losses(log_loss: np.ndarray, accuracy: np.ndarray = SAME) -> Losses:
    return Losses("folds", np.arange(ROWS), SEEDS, {"log_loss": log_loss, "accuracy": accuracy})


CHAMPION = Champion(uuid4(), 1, losses(SAME + 0.45, SAME + 0.2))


def candidate(gain: np.ndarray, accuracy_gain: np.ndarray = SAME) -> Candidate:
    """One that beats the champion by these amounts, per row and seed."""
    of = CHAMPION.losses.by_metric
    result = losses(of["log_loss"] - gain, of["accuracy"] - accuracy_gain)
    return Candidate(uuid4(), Proposal("p", "p", Decimal(1)), result)


def first_seed(full: Candidate) -> Candidate:
    cut = {name: values[:, :1] for name, values in full.losses.by_metric.items()}
    return replace(full, losses=replace(full.losses, seeds=SEEDS[:1], by_metric=cut))


def test_the_noise_and_t_match_a_calculation_by_hand() -> None:
    champion = np.array([[0.5, 0.7], [0.4, 0.4], [0.9, 0.5]])
    # Gains: rows average 0.2, 0.1 and 0.0; seeds average 0.1 and 0.1.
    gains = np.array([[0.1, 0.3], [0.1, 0.1], [0.1, -0.1]])
    result = measure(champion, champion - gains)
    assert result.mean == pytest.approx(0.1)
    assert result.s_row == pytest.approx(0.1)
    assert result.s_seed == pytest.approx(0)
    assert result.t == pytest.approx(0.1 / (0.1 / math.sqrt(3)))
    # Seed noise adds to SE: seeds now average 0.2 and 0.0, whose standard deviation is 0.1414.
    result = measure(champion, champion - gains - np.array([0.1, -0.1]))
    assert result.s_seed == pytest.approx(0.2 / math.sqrt(2))
    assert result.se == pytest.approx(math.sqrt(0.1**2 / 3 + 0.02 / 2))


def test_the_threshold_comes_from_the_false_accept_budget() -> None:
    assert RULE.accept_t == pytest.approx(2.58, abs=0.005)
    assert replace(RULE, max_proposals=5).accept_t == pytest.approx(2.33, abs=0.005)
    assert replace(RULE, family_alpha=0.1).accept_t == pytest.approx(2.33, abs=0.005)


def test_a_clear_gain_makes_the_candidate_champion() -> None:
    better = candidate(noise(0.15) + 0.03)
    assert JUDGE.first_seeds() == (0,)
    verdict, stands = JUDGE.judge(CHAMPION, first_seed(better))
    assert (verdict.decision, verdict.outcome) == (Decision.MORE_SEEDS, Outcome.RUNNING)
    assert stands is CHAMPION

    verdict, stands = JUDGE.judge(CHAMPION, better)
    assert (verdict.decision, verdict.outcome) == (Decision.ACCEPT, Outcome.ACCEPTED)
    assert (stands.experiment_id, stands.number) == (better.experiment_id, 2)
    assert stands.losses is better.losses
    assert verdict.champion_id == CHAMPION.experiment_id
    # The new champion is what the next one must beat: the same again is no longer a gain.
    verdict, still = JUDGE.judge(stands, replace(better, experiment_id=uuid4()))
    assert verdict.outcome == Outcome.REJECTED
    assert still is stands


def rejected(change: Candidate, judge: Acceptance = JUDGE) -> str:
    verdict, stands = judge.judge(CHAMPION, change)
    assert (verdict.decision, verdict.outcome) == (Decision.REJECT, Outcome.REJECTED)
    assert stands is CHAMPION
    assert set(verdict.gains) == {"log_loss", "accuracy"}
    return "; ".join(verdict.reasons)


@pytest.mark.parametrize("gain", [0.0, -0.01])
def test_no_gain_on_the_first_seed_drops_the_proposal(gain: float) -> None:
    # Better on the other seeds, which are never run.
    full = candidate(noise(0.15) + np.array([gain, 0.1, 0.1, 0.1, 0.1]))
    verdict, stands = JUDGE.judge(CHAMPION, first_seed(full))
    assert (verdict.decision, verdict.outcome) == (Decision.DROP, Outcome.REJECTED)
    assert stands is CHAMPION
    # What was measured is kept. One seed says nothing about seed noise.
    measured = verdict.gains["log_loss"]
    assert measured.mean == pytest.approx(gain, abs=1e-12)
    assert measured.s_row > 0
    assert measured.t is not None
    assert measured.s_seed is None


def test_a_clear_gain_below_the_minimum_is_rejected() -> None:
    small = candidate(noise(0.02) + 0.005)
    assert rejected(small) == "the gain 0.005 is below the minimum 0.01"
    judge = replace(JUDGE, policy=replace(RULE, min_gain=0.004))
    assert judge.judge(CHAMPION, small)[0].decision == Decision.ACCEPT


def test_a_gain_within_the_noise_is_rejected() -> None:
    assert "not above 2.58" in rejected(candidate(noise(0.3) + 0.02))


def test_a_gain_from_one_lucky_seed_is_rejected() -> None:
    lucky = candidate(noise(0.05) + np.array([0.15, 0, 0, 0, 0]))
    measured = JUDGE.judge(CHAMPION, lucky)[0].gains["log_loss"]
    # Row noise alone would have accepted it.
    assert measured.mean / (measured.s_row / math.sqrt(ROWS)) > RULE.accept_t
    assert "t is 1.0" in rejected(lucky)


def test_a_gain_without_spread_is_rejected() -> None:
    assert "no spread" in rejected(candidate(SAME))
    # The same gain on every row: only rounding makes the noise differ from zero.
    assert "no spread" in rejected(candidate(SAME + 0.1))


def test_unsigned_losses_do_not_wrap_around() -> None:
    """As 0 and 1 in uint8, 0 - 1 is 255: a worse candidate would look far better."""
    right, wrong = np.zeros((ROWS, 5), np.uint8), np.zeros((ROWS, 5), np.uint8)
    wrong[:70] = 1
    worse = measure(right, wrong)
    assert worse.mean == pytest.approx(-0.1)
    assert worse == measure(right.astype(np.float64), wrong.astype(np.float64))
    champion = Champion(uuid4(), 1, losses(SAME + 0.45, right))
    change = replace(candidate(SAME), losses=losses(0.45 - noise(0.15) - 0.03, wrong))
    verdict, stands = JUDGE.judge(champion, change)
    assert verdict.decision == Decision.REJECT
    assert all(reason.startswith("guard accuracy got worse by 0.1") for reason in verdict.reasons)
    assert stands is champion


@pytest.mark.parametrize("varied", [False, True])
def test_a_constant_float32_gain_has_no_spread(varied: bool) -> None:
    """Rounding to float32 leaves differences of about 1e-8, which are not noise."""
    log_loss = (0.45 + noise(0.05) * varied).astype(np.float32)
    champion = Champion(uuid4(), 1, losses(log_loss))
    change = replace(candidate(SAME), losses=losses(log_loss - np.float32(0.1)))
    verdict, stands = JUDGE.judge(champion, change)
    measured = verdict.gains["log_loss"]
    assert measured.mean == pytest.approx(0.1)
    assert (measured.s_row, measured.s_seed, measured.se, measured.t) == (0, 0, 0, None)
    assert verdict.decision == Decision.REJECT
    assert stands is champion


def test_small_real_noise_in_float32_is_kept() -> None:
    champion = SAME + 0.45
    change = champion - noise(1e-4) - 1e-5
    exact = measure(champion, change)
    found = measure(champion.astype(np.float32), change.astype(np.float32))
    assert found.t == pytest.approx(exact.t, rel=0.01)


def test_a_guard_rejects_by_its_t_or_by_its_hard_limit() -> None:
    gain = noise(0.15) + 0.03
    clearly_worse = candidate(gain, noise(0.05) - 0.01)
    assert rejected(clearly_worse).startswith("guard accuracy got worse by 0.01 (t -")
    too_much_worse = candidate(gain, noise(0.5) - 0.025)
    assert rejected(too_much_worse) == "guard accuracy got worse by 0.025, over its limit 0.02"
    assert "no spread" in rejected(candidate(gain, SAME - 0.01))
    # A drop within the noise and the limit is allowed, and so is any gain.
    for change in (noise(0.5) - 0.01, noise(0.05) + 0.05):
        assert JUDGE.judge(CHAMPION, candidate(gain, change))[0].decision == Decision.ACCEPT


def test_every_reason_for_a_rejection_is_given() -> None:
    verdict, _ = JUDGE.judge(CHAMPION, candidate(noise(0.3) + 0.002, noise(0.05) - 0.03))
    assert len(verdict.reasons) == 4


def test_useless_proposals_are_rarely_accepted() -> None:
    """With no true gain, about 0.5% should pass. The noise is what D-002 assumed (6.1b)."""
    rng = np.random.default_rng(7)
    judge = replace(JUDGE, policy=replace(RULE, min_gain=0.0))
    tries, accepted = 4000, 0
    for _ in range(tries):
        rows = rng.normal(0, 0.15, (ROWS, 1))
        useless = candidate(rows + rng.normal(0, 0.006, len(SEEDS)))
        if judge.judge(CHAMPION, first_seed(useless))[0].decision == Decision.MORE_SEEDS:
            accepted += judge.judge(CHAMPION, useless)[0].decision == Decision.ACCEPT
    assert 0.002 < accepted / tries < 0.009


def test_results_that_cannot_be_compared_are_an_error_not_a_rejection() -> None:
    good = candidate(noise(0.15) + 0.03)
    result = good.losses
    for wrong, message in [
        (replace(result, folds_hash="other"), "other folds"),
        (replace(result, row_ids=np.arange(ROWS)[::-1]), "other rows"),
        (replace(result, seeds=(0, 1, 2, 3, 9)), "first seeds, or all"),
        (replace(result, by_metric={"log_loss": SAME}), "no losses for accuracy"),
    ]:
        with pytest.raises(EvidenceError, match=message):
            JUDGE.judge(CHAMPION, replace(good, losses=wrong))
    short = Champion(uuid4(), 1, first_seed(good).losses)
    with pytest.raises(EvidenceError, match="no losses for seed 1"):
        JUDGE.judge(short, good)


def test_seeds_are_paired_by_number_not_by_position() -> None:
    good = candidate(noise(0.15) + np.array([0.01, 0.02, 0.03, 0.04, 0.05]))
    turned = {name: values[:, ::-1] for name, values in good.losses.by_metric.items()}
    swapped = replace(good, losses=replace(good.losses, seeds=SEEDS[::-1], by_metric=turned))
    shifted = Champion(uuid4(), 1, losses(SAME + 0.45 + np.arange(5) / 10, SAME + 0.2))
    expected = JUDGE.judge(shifted, good)[0].gains["log_loss"]
    found = JUDGE.judge(shifted, swapped)[0].gains["log_loss"]
    assert found.s_seed == pytest.approx(expected.s_seed)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"by_metric": {"log_loss": np.full((ROWS, 5), np.nan)}}, "not finite"),
        ({"by_metric": {"log_loss": np.zeros((ROWS, 4))}}, "one loss per row and seed"),
        ({"row_ids": np.zeros(ROWS)}, "a row twice"),
        ({"seeds": (0, 0, 1, 2, 3)}, "a seed twice"),
    ],
)
def test_broken_losses_are_refused(change: dict[str, object], message: str) -> None:
    with pytest.raises(EvidenceError, match=message):
        replace(CHAMPION.losses, **change)  # type: ignore[arg-type]


class Judge:
    """Stands in for an LLM judge: another policy, with one stage, that says what it is told."""

    name = "scripted"

    def __init__(self, decision: Decision, first: int = len(SEEDS)) -> None:
        self.decision, self.first = decision, first
        self.seen: list[Evidence] = []

    def first_seeds(self, planned: tuple[int, ...]) -> tuple[int, ...]:
        return planned[: self.first]

    def rule(self, evidence: Evidence) -> Ruling:
        self.seen.append(evidence)
        return Ruling(self.decision, ("the hypothesis held",))


def test_another_policy_can_decide_and_gets_the_same_measurements() -> None:
    weak = candidate(noise(0.3) + 0.002)
    policy = Judge(Decision.ACCEPT)
    verdict, stands = replace(JUDGE, policy=policy).judge(CHAMPION, weak)
    assert (verdict.policy, verdict.reasons) == ("scripted", ("the hypothesis held",))
    assert stands.experiment_id == weak.experiment_id
    assert policy.seen[0].candidate.proposal == weak.proposal
    by_rule, _ = JUDGE.judge(CHAMPION, weak)
    assert by_rule.decision == Decision.REJECT
    assert by_rule.gains == verdict.gains


def test_no_policy_can_accept_before_every_seed_ran_or_ask_for_more_after() -> None:
    change = candidate(noise(0.15) + 0.03)
    with pytest.raises(PolicyError, match="accepted before every seed"):
        replace(JUDGE, policy=Judge(Decision.ACCEPT, first=1)).judge(CHAMPION, first_seed(change))
    with pytest.raises(PolicyError, match="every seed has run"):
        replace(JUDGE, policy=Judge(Decision.MORE_SEEDS)).judge(CHAMPION, change)


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql://unused")
    monkeypatch.setenv("MLTEAM_MIN_GAIN", "0.01")
    monkeypatch.setenv("MLTEAM_GUARD_HARD_LIMITS", "accuracy=0.02")
    return monkeypatch


def test_the_rule_is_built_from_the_settings(settings: pytest.MonkeyPatch) -> None:
    assert Acceptance.from_settings(load_settings(), SEEDS) == JUDGE
    settings.setenv("MLTEAM_GUARD_METRICS", "accuracy, brier")
    settings.setenv("MLTEAM_GUARD_HARD_LIMITS", "accuracy=0.02, brier=0.005")
    settings.setenv("MLTEAM_SCREEN_SEEDS", "2")
    built = Acceptance.from_settings(load_settings(), SEEDS)
    guards = (Guard("accuracy", 0.02), Guard("brier", 0.005))
    assert built.policy == replace(RULE, screen_seeds=2, guards=guards)
    assert built.first_seeds() == (0, 1)


def test_another_policy_is_chosen_by_a_setting(settings: pytest.MonkeyPatch) -> None:
    policy = Judge(Decision.REJECT)
    settings.setitem(acceptance.POLICIES, "scripted", lambda _: policy)
    settings.setenv("MLTEAM_ACCEPT_POLICY", "scripted")
    assert Acceptance.from_settings(load_settings(), SEEDS).policy is policy


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("MIN_GAIN", "", "MLTEAM_MIN_GAIN is not set"),
        ("GUARD_HARD_LIMITS", "", "MLTEAM_GUARD_HARD_LIMITS has no limit for accuracy"),
        ("GUARD_HARD_LIMITS", "accuracy", "invalid setting: MLTEAM_GUARD_HARD_LIMITS"),
        ("GUARD_HARD_LIMITS", "accuracy=-1", "invalid setting: MLTEAM_GUARD_HARD_LIMITS"),
        ("GUARD_METRICS", "a,b,c,d", "invalid setting: MLTEAM_GUARD_METRICS"),
        ("ACCEPT_POLICY", "vibes", "one of statistical"),
        ("PRIMARY_METRIC", "vibes", "unknown metric vibes; .* from log_loss, brier, accuracy"),
        ("GUARD_METRICS", "accuracy,vibes", "unknown metric vibes"),
        ("SCREEN_SEEDS", "5", "less than the 5 seeds"),
    ],
)
def test_settings_that_cannot_judge_are_refused(
    settings: pytest.MonkeyPatch, name: str, value: str, message: str
) -> None:
    settings.setenv(f"MLTEAM_{name}", value)
    with pytest.raises(ConfigError, match=message):
        Acceptance.from_settings(load_settings(), SEEDS)


# Tries, and the fresh seeds of a nomination.

BAR = 0.0026
EXPLORING = JUDGE.exploring(BAR)
FRESH = (5, 6, 7, 8, 9)


def fresh(full: Candidate) -> Candidate:
    return replace(full, losses=replace(full.losses, seeds=FRESH))


@pytest.mark.parametrize(
    ("gain", "flag", "outcome"),
    [
        (0.03, Flag.ABOVE, Outcome.EVALUATED),
        (0.0027, Flag.ABOVE, Outcome.EVALUATED),
        (0.0025, Flag.WITHIN, Outcome.EVALUATED),
        (0.0, Flag.WITHIN, Outcome.EVALUATED),
        (-0.0025, Flag.WITHIN, Outcome.EVALUATED),
        (-0.0027, Flag.BELOW, Outcome.REJECTED),
    ],
)
def test_a_try_is_flagged_and_dropped_only_if_worse_by_more_than_the_bar(
    gain: float, flag: Flag, outcome: Outcome
) -> None:
    verdict, stands = EXPLORING.judge(CHAMPION, first_seed(candidate(noise(0.15) + gain)))
    assert (verdict.flag, verdict.outcome) == (flag, outcome)
    assert verdict.decision == (Decision.DROP if flag == Flag.BELOW else Decision.KEEP)
    # However good it looks, a try is never the champion.
    assert stands is CHAMPION


def test_a_guard_does_not_drop_a_try_but_is_said() -> None:
    worse = candidate(noise(0.15) + 0.03, SAME - 0.05)
    verdict, _ = EXPLORING.judge(CHAMPION, first_seed(worse))
    assert verdict.decision == Decision.KEEP
    assert "guard accuracy got worse by 0.05, over the limit 0.02" in "; ".join(verdict.reasons)


def test_a_try_is_compared_with_the_mean_of_the_champion() -> None:
    # The champion's first seed was lucky by 0.02. The others make up for it.
    lucky = np.array([-0.02, 0.005, 0.005, 0.005, 0.005])
    of = losses(CHAMPION.losses.by_metric["log_loss"] + lucky, SAME + 0.2)
    verdict, _ = EXPLORING.judge(replace(CHAMPION, losses=of), first_seed(candidate(noise(0.15))))
    assert verdict.gains["log_loss"].mean == pytest.approx(0, abs=1e-12)
    assert verdict.flag == Flag.WITHIN


def test_a_nomination_gets_the_same_ruling_as_without_exploring() -> None:
    assert EXPLORING.stages() == ((0,),)
    assert EXPLORING.stages(nominated=True) == (FRESH,)
    assert JUDGE.stages() == ((0,), SEEDS)
    for gain in (noise(0.15) + 0.03, noise(0.02) + 0.005, noise(0.3) + 0.02):
        full = candidate(gain)
        strict, _ = JUDGE.judge(CHAMPION, full)
        verdict, stands = EXPLORING.judge(CHAMPION, fresh(full))
        assert (verdict.decision, verdict.reasons) == (strict.decision, strict.reasons)
        assert verdict.gains == strict.gains and verdict.flag is None
        assert stands.number == (2 if strict.decision == Decision.ACCEPT else 1)


def test_the_next_nomination_is_paired_with_the_champions_fresh_seeds() -> None:
    better = fresh(candidate(noise(0.15) + 0.03))
    _, second = EXPLORING.judge(CHAMPION, better)
    assert EXPLORING.facing(second.losses, FRESH) is second.losses
    verdict, _ = EXPLORING.judge(second, replace(better, experiment_id=uuid4()))
    assert verdict.gains["log_loss"].mean == 0 and verdict.decision == Decision.REJECT


def test_the_first_seeds_do_not_count_in_a_nomination() -> None:
    full = candidate(noise(0.15) + 0.03)
    with pytest.raises(EvidenceError, match="first seeds, or all"):
        EXPLORING.judge(CHAMPION, full)  # With the seeds that the baseline has.
    fewer = replace(CHAMPION, losses=first_seed(full).losses)
    with pytest.raises(EvidenceError, match="cannot be paired"):
        EXPLORING.judge(fewer, fresh(full))
