"""Acceptance: whether a proposal's experiment becomes the champion (D-002, ADR 0007).

``Acceptance.judge`` is the only code that makes a new champion. It measures the candidate against
the champion, asks a policy for a ruling, and returns the champion that stands afterwards.

The policy is swappable. The default, ``StatisticalRule``, is the rule of ADR 0007. Another one,
such as an LLM judge to compare with it, implements ``AcceptancePolicy`` and joins ``POLICIES``.
To compare two policies, give both the same results: ``judge`` changes nothing by itself, and the
measurements in a verdict do not depend on the policy.

**Exploring** (``Exploration``). A campaign on a retrieval run puts most proposals before no policy.
Each is a *try*: scored with the first seeds, flagged against a margin and dropped only if it is
worse by more than that. The policy rules on a try only once the lead has nominated it, and then on
fits with fresh seeds, which had no part in choosing it.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from statistics import NormalDist
from typing import Protocol, Self
from uuid import UUID

import numpy as np

from agentic_ml_team.config import ConfigError, Settings
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.metrics import PLUGINS, Unit
from agentic_ml_team.proposals import Proposal
from agentic_ml_team.store import Outcome

_NOT_MEASURED = (
    "It comes from the seed noise of the dataset's baseline, which needs at least "
    "MLTEAM_THRESHOLD_MIN_SEEDS seeds (MLTEAM_CV_SEEDS). Make such a baseline, or set it yourself"
)


class EvidenceError(MlteamError):
    """The results cannot be compared. That is a fault in scoring, never a rejection."""


class PolicyError(MlteamError):
    """The acceptance policy gave a ruling it may not give."""


@dataclass(frozen=True, eq=False)
class Losses:
    """An experiment's cross-validated losses: for each metric, one per row and seed.

    Lower is better for every metric. One where higher is better is given as a loss
    (``metrics.MetricPlugin``): for accuracy, 1 for a wrong prediction and 0 for a right one. A row
    is what the plugin has a loss for: a row of a table, or a query.
    """

    folds_hash: str
    row_ids: np.ndarray
    seeds: tuple[int, ...]
    # Metric name to an array with a line per row and a column per seed, in the order above.
    by_metric: Mapping[str, np.ndarray]
    # The same for a metric that has one loss for a whole fold, such as F1: a line per fold.
    by_fold: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(np.unique(self.row_ids)) != len(self.row_ids):
            raise EvidenceError("the losses name a row twice")
        if len(set(self.seeds)) != len(self.seeds):
            raise EvidenceError("the losses name a seed twice")
        if len(self.row_ids) < 2 or not self.seeds:
            raise EvidenceError("the losses need at least two rows and one seed")
        for metric, values in self.by_metric.items():
            if values.shape != (len(self.row_ids), len(self.seeds)):
                raise EvidenceError(f"{metric} does not have one loss per row and seed")
        for metric, values in self.by_fold.items():
            if values.ndim != 2 or len(values) < 2 or values.shape[1] != len(self.seeds):
                raise EvidenceError(f"{metric} does not have one loss per fold and seed")
        for metric, values in (*self.by_metric.items(), *self.by_fold.items()):
            if not np.isfinite(values).all():
                raise EvidenceError(f"{metric} has losses that are not finite numbers")

    def for_seeds(self, metric: str, seeds: Sequence[int]) -> np.ndarray:
        table = self.by_fold.get(metric, self.by_metric.get(metric))
        if table is None:
            raise EvidenceError(f"there are no losses for {metric}")
        missing = [seed for seed in seeds if seed not in self.seeds]
        if missing:
            raise EvidenceError(f"there are no losses for seed {missing[0]}")
        return table[:, [self.seeds.index(seed) for seed in seeds]]

    def averaged(self, seeds: tuple[int, ...]) -> Self:
        """The mean over all its seeds, given as the loss of each of ``seeds``."""

        def mean(values: np.ndarray) -> np.ndarray:
            return np.repeat(values.mean(axis=1, keepdims=True), len(seeds), axis=1)

        return self._with(seeds, mean)

    def renumbered(self, seeds: tuple[int, ...]) -> Self:
        """The same losses, with its seeds called ``seeds``, in order."""
        if len(seeds) != len(self.seeds):
            raise EvidenceError(f"{len(self.seeds)} seeds cannot be paired with {len(seeds)}")
        return self._with(seeds, lambda values: values)

    def _with(self, seeds: tuple[int, ...], change: Callable[[np.ndarray], np.ndarray]) -> Self:
        return replace(
            self,
            seeds=seeds,
            by_metric={name: change(values) for name, values in self.by_metric.items()},
            by_fold={name: change(values) for name, values in self.by_fold.items()},
        )


@dataclass(frozen=True)
class PairedGain:
    """Champion loss minus candidate loss on the same rows, folds and seeds. Positive is better."""

    mean: float
    # Standard deviation over rows, each averaged over the seeds. Over folds, for a metric that has
    # one loss for a whole fold.
    s_row: float
    # Standard deviation over seeds, each averaged over the rows. None with a single seed.
    s_seed: float | None
    # From row noise alone with a single seed, so then it is smaller than the real one.
    se: float
    # None if SE is zero.
    t: float | None
    # The degrees of freedom of t. None for rows: they are so many that t is normal.
    df: int | None = None


def _precision(losses: np.ndarray) -> float:
    """The relative rounding error of stored losses. Integers and booleans have none."""
    return float(np.finfo(losses.dtype).eps) if losses.dtype.kind == "f" else 0.0


def measure(
    champion: np.ndarray, candidate: np.ndarray, *, whole_folds: bool = False
) -> PairedGain:
    """The gain and its noise, from a line per row and a column per seed.

    With ``whole_folds`` a line is a fold. The seeds of one fold share its rows, so fold x seed is
    not that many independent scores: taken as such, a change that is only noise passed 7 to 15
    times in 100 in simulations, in place of 0.5. So each fold counts once, averaged over its seeds,
    and t has one degree of freedom less than there are folds. The fits of two folds also share most
    of their training rows. The second term below allows for that (Nadeau and Bengio, 2003): the
    rows of a fold over those that it was trained on.
    """
    precision = max(_precision(champion), _precision(candidate))
    # Before subtracting: unsigned integers would wrap around, and 0 - 1 would be a large gain.
    champion, candidate = champion.astype(np.float64), candidate.astype(np.float64)
    gains = champion - candidate
    rows, seeds = gains.shape
    # Differences this small are floating-point rounding: in the losses as they were stored, or
    # added up in the averages below. Without this, a gain that is the same on every row would
    # have a tiny SE instead of zero, and a huge t.
    scale = max(np.abs(champion).max(), np.abs(candidate).max())
    rounding = scale * (precision + gains.size * np.finfo(np.float64).eps)

    def clean(value: float) -> float:
        return 0.0 if abs(value) <= rounding else float(value)

    mean = clean(gains.mean())
    s_row = clean(gains.mean(axis=1).std(ddof=1))
    s_seed = clean(gains.mean(axis=0).std(ddof=1)) if seeds > 1 else None
    shared = 1 / (rows - 1) if whole_folds else 0.0
    se = math.sqrt(s_row**2 * (1 / rows + shared) + (s_seed or 0.0) ** 2 / seeds)
    t = mean / se if se > 0 else None
    return PairedGain(mean, s_row, s_seed, se, t, rows - 1 if whole_folds else None)


def paired_gains(
    champion: Losses, candidate: Losses, metrics: Sequence[str]
) -> dict[str, PairedGain]:
    """Each metric's gain, over the seeds the candidate has run."""
    if champion.folds_hash != candidate.folds_hash:
        raise EvidenceError("the champion and the candidate were scored on other folds")
    if not np.array_equal(champion.row_ids, candidate.row_ids):
        raise EvidenceError("the champion and the candidate were scored on other rows")
    for metric in metrics:
        if (metric in champion.by_fold) != (metric in candidate.by_fold):
            raise EvidenceError(f"only one of the two has {metric} for whole folds")
    return {
        metric: measure(
            champion.for_seeds(metric, candidate.seeds),
            candidate.for_seeds(metric, candidate.seeds),
            whole_folds=metric in candidate.by_fold,
        )
        for metric in dict.fromkeys(metrics)
    }


@dataclass(frozen=True, eq=False)
class Candidate:
    experiment_id: UUID
    proposal: Proposal
    losses: Losses


@dataclass(frozen=True, eq=False)
class Champion:
    """The last accepted experiment. The baseline is number 1."""

    experiment_id: UUID
    number: int
    losses: Losses


@dataclass(frozen=True, eq=False)
class Evidence:
    """Everything a policy may look at."""

    champion: Champion
    candidate: Candidate
    planned_seeds: tuple[int, ...]
    primary_metric: str
    # The primary metric and the guards, over the seeds the candidate has run.
    gains: Mapping[str, PairedGain]

    @property
    def complete(self) -> bool:
        return len(self.candidate.losses.seeds) == len(self.planned_seeds)


class Decision(StrEnum):
    # Run the remaining seeds, then ask again.
    MORE_SEEDS = "more_seeds"
    # No gain on the first seeds; the others are not run.
    DROP = "drop"
    # Only for a try: it stays alive, and no policy has ruled on it.
    KEEP = "keep"
    REJECT = "reject"
    ACCEPT = "accept"


@dataclass(frozen=True)
class Ruling:
    decision: Decision
    reasons: tuple[str, ...]


class AcceptancePolicy(Protocol):
    @property
    def name(self) -> str: ...

    def first_seeds(self, planned: tuple[int, ...]) -> tuple[int, ...]:
        """The seeds to run before the first ruling. All of them, for a policy with one stage."""
        ...

    def rule(self, evidence: Evidence) -> Ruling:
        """Decide from the evidence so far. ACCEPT needs every planned seed."""
        ...


@dataclass(frozen=True)
class Guard:
    metric: str
    # The most its mean may get worse, in the metric's own units.
    hard_limit: float


@dataclass(frozen=True)
class StatisticalRule:
    """The rule of ADR 0007. A change is accepted only if its gain is clear of the noise."""

    screen_seeds: int
    family_alpha: float
    max_proposals: int
    min_gain: float
    guard_t: float
    guards: tuple[Guard, ...]
    name: str = "statistical"

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """``thresholds.resolve`` fills in the limits that the user did not set."""
        limits = settings.guard_hard_limits
        unset = [metric for metric in settings.guard_metrics if metric not in limits]
        if unset:
            raise ConfigError(
                f"MLTEAM_GUARD_HARD_LIMITS has no limit for {', '.join(unset)}, and none was "
                f"measured. {_NOT_MEASURED}"
            )
        if settings.min_gain is None:
            raise ConfigError(
                f"MLTEAM_MIN_GAIN is not set, and none was measured for {settings.primary_metric}. "
                f"{_NOT_MEASURED}"
            )
        return cls(
            screen_seeds=settings.screen_seeds,
            family_alpha=settings.family_alpha,
            max_proposals=settings.max_proposals,
            min_gain=settings.min_gain,
            guard_t=settings.guard_t,
            guards=tuple(Guard(metric, limits[metric]) for metric in settings.guard_metrics),
        )

    @property
    def accept_t(self) -> float:
        """The false-accept budget shared over the proposals: one-sided, Bonferroni."""
        return NormalDist().inv_cdf(1 - self.family_alpha / self.max_proposals)

    @staticmethod
    def limit(normal: float, df: int | None) -> float:
        """What t must pass for the same chance as ``normal`` has when t is normal. It is higher
        with few degrees of freedom.
        """
        if df is None:
            return normal
        # Imported late because it is slow to load, and only whole folds need it.
        from scipy.stats import t

        return float(t.ppf(NormalDist().cdf(normal), df))

    def first_seeds(self, planned: tuple[int, ...]) -> tuple[int, ...]:
        if self.screen_seeds >= len(planned):
            raise ConfigError(
                f"MLTEAM_SCREEN_SEEDS is {self.screen_seeds}, but it must be less than the "
                f"{len(planned)} seeds of cross-validation: seed noise needs at least two"
            )
        return planned[: self.screen_seeds]

    def rule(self, evidence: Evidence) -> Ruling:
        gain = evidence.gains[evidence.primary_metric]
        metric = evidence.primary_metric
        if not evidence.complete:
            if gain.mean <= 0:
                reason = f"no gain in {metric} on the first seeds: {gain.mean:.4g}"
                return Ruling(Decision.DROP, (reason,))
            reason = f"{metric} gained {gain.mean:.4g} on the first seeds"
            return Ruling(Decision.MORE_SEEDS, (reason,))

        problems = []
        accept_t = self.limit(self.accept_t, gain.df)
        if gain.t is None:
            problems.append(f"the gain in {metric} has no spread, so it cannot be tested")
        elif gain.t <= accept_t:
            problems.append(f"t is {gain.t:.2f}, not above {accept_t:.2f}")
        if gain.mean < self.min_gain:
            problems.append(f"the gain {gain.mean:.4g} is below the minimum {self.min_gain:.4g}")
        for guard in self.guards:
            problems += self._check_guard(guard, evidence.gains[guard.metric])
        if problems:
            return Ruling(Decision.REJECT, tuple(problems))
        reason = f"{metric} gained {gain.mean:.4g} with t {gain.t:.2f}, and no guard failed"
        return Ruling(Decision.ACCEPT, (reason,))

    def _check_guard(self, guard: Guard, gain: PairedGain) -> list[str]:
        problems = []
        # Without spread there is no t: every row changed by the same amount.
        if gain.mean < 0 if gain.t is None else gain.t < -self.limit(self.guard_t, gain.df):
            shown = "no spread" if gain.t is None else f"t {gain.t:.2f}"
            problems.append(f"guard {guard.metric} got worse by {-gain.mean:.4g} ({shown})")
        if -gain.mean > guard.hard_limit:
            problems.append(
                f"guard {guard.metric} got worse by {-gain.mean:.4g}, "
                f"over its limit {guard.hard_limit:.4g}"
            )
        return problems


POLICIES: dict[str, Callable[[Settings], AcceptancePolicy]] = {
    "statistical": StatisticalRule.from_settings,
}


class Flag(StrEnum):
    """How a try's gain on its first seeds compares with the margin. A signal, not a ruling."""

    ABOVE = "above"
    WITHIN = "within"
    BELOW = "below"


@dataclass(frozen=True)
class Exploration:
    """How the tries of a campaign are looked at, and what a nominated one is scored with."""

    # In units of the primary metric.
    margin: float
    # No try and no baseline runs with them, so they had no part in what the lead nominates.
    fresh_seeds: tuple[int, ...]

    def flag(self, gain: float) -> Flag:
        if gain < -self.margin:
            return Flag.BELOW
        return Flag.ABOVE if gain >= self.margin else Flag.WITHIN


@dataclass(frozen=True)
class Verdict:
    """A ruling and what it was based on. Kept for every proposal, dropped ones included, so that
    other thresholds can be tried later on the same numbers.
    """

    policy: str
    experiment_id: UUID
    # The champion it was compared with.
    champion_id: UUID
    decision: Decision
    reasons: tuple[str, ...]
    seeds: tuple[int, ...]
    primary_metric: str
    gains: Mapping[str, PairedGain]
    # Only for a try.
    flag: Flag | None = None

    @property
    def outcome(self) -> Outcome:
        """What the experiment is recorded as."""
        if self.decision == Decision.MORE_SEEDS:
            return Outcome.RUNNING
        if self.decision == Decision.KEEP:
            return Outcome.EVALUATED
        return Outcome.ACCEPTED if self.decision == Decision.ACCEPT else Outcome.REJECTED


def _check_metrics(names: Sequence[str]) -> None:
    unknown = [name for name in names if name not in PLUGINS]
    if unknown:
        raise ConfigError(
            f"unknown metric {', '.join(unknown)}; set MLTEAM_PRIMARY_METRIC and "
            f"MLTEAM_GUARD_METRICS to names from {', '.join(PLUGINS)}"
        )
    units = {name: PLUGINS[name].unit for name in names if PLUGINS[name].unit != Unit.FOLD}
    if len(set(units.values())) > 1:
        listed = ", ".join(f"{name} is per {unit}" for name, unit in units.items())
        raise ConfigError(f"the metrics of a campaign must suit one kind of task: {listed}")


@dataclass(frozen=True)
class Acceptance:
    policy: AcceptancePolicy
    primary_metric: str
    guard_metrics: tuple[str, ...]
    # Every seed of cross-validation, in the order they run.
    seeds: tuple[int, ...]
    # None: every proposal comes before the policy.
    exploration: Exploration | None = None

    @classmethod
    def from_settings(cls, settings: Settings, seeds: tuple[int, ...]) -> Self:
        """Refuses settings that cannot judge a proposal, before any proposal has run."""
        if settings.accept_policy not in POLICIES:
            raise ConfigError(
                f"unknown acceptance policy {settings.accept_policy}; set MLTEAM_ACCEPT_POLICY to "
                f"one of {', '.join(POLICIES)}"
            )
        _check_metrics((settings.primary_metric, *settings.guard_metrics))
        policy = POLICIES[settings.accept_policy](settings)
        policy.first_seeds(seeds)
        return cls(policy, settings.primary_metric, settings.guard_metrics, seeds)

    def first_seeds(self) -> tuple[int, ...]:
        return self.policy.first_seeds(self.seeds)

    def exploring(self, margin: float) -> Self:
        """The same, but proposals are tries. A nomination gets as many seeds as the champion has,
        and they are the ones after those.
        """
        after = max(self.seeds) + 1
        fresh = tuple(range(after, after + len(self.seeds)))
        return replace(self, exploration=Exploration(margin, fresh))

    def stages(self, *, nominated: bool = False) -> tuple[tuple[int, ...], ...]:
        """The seeds to score a candidate with, in turn, for as long as MORE_SEEDS is ruled."""
        if self.exploration is None:
            return tuple(dict.fromkeys((self.first_seeds(), self.seeds)))
        return (self.exploration.fresh_seeds if nominated else self.first_seeds(),)

    def facing(self, champion: Losses, seeds: tuple[int, ...]) -> Losses:
        """The champion's losses as a candidate with these seeds is compared with them.

        A try is compared with the champion's mean over all its seeds. That has less noise than one
        seed of it, and for a champion that was itself a try, its first seed helped to choose it.

        A nomination runs with seeds that the baseline does not have, so its seeds are paired with
        the baseline's in order. That is sound: the same seed does nothing alike in two recipes, so
        their draws are as good as independent either way, and which is paired with which changes
        neither the mean nor the noise over queries. A later champion has the same fresh seeds.
        """
        if self.exploration is None:
            return champion
        if seeds != self.exploration.fresh_seeds:
            return champion.averaged(seeds)
        return champion if champion.seeds == seeds else champion.renumbered(seeds)

    def judge(self, champion: Champion, candidate: Candidate) -> tuple[Verdict, Champion]:
        """Return the verdict, and the champion that stands after it.

        Call it once the candidate has run ``first_seeds``, and if the verdict is MORE_SEEDS, again
        once it has run them all. When exploring, a candidate with ``first_seeds`` is a try, and one
        with the fresh seeds a nomination: only that comes before the policy.
        """
        ran = candidate.losses.seeds
        planned = self.seeds if self.exploration is None else self.exploration.fresh_seeds
        if set(ran) not in (set(self.first_seeds()), set(planned)):
            raise EvidenceError("the candidate must have run the first seeds, or all of them")
        metrics = (self.primary_metric, *self.guard_metrics)
        gains = paired_gains(self.facing(champion.losses, ran), candidate.losses, metrics)
        if self.exploration is not None and set(ran) != set(planned):
            return self._look(self.exploration, champion, candidate, gains), champion
        evidence = Evidence(champion, candidate, planned, self.primary_metric, gains)
        ruling = self.policy.rule(evidence)
        if evidence.complete and ruling.decision == Decision.MORE_SEEDS:
            raise PolicyError(f"{self.policy.name} asked for more seeds, but every seed has run")
        if ruling.decision == Decision.ACCEPT:
            # The next candidate is compared with this one on every seed.
            if not evidence.complete:
                raise PolicyError(f"{self.policy.name} accepted before every seed had run")
            stands = Champion(candidate.experiment_id, champion.number + 1, candidate.losses)
        else:
            stands = champion
        verdict = Verdict(
            policy=self.policy.name,
            experiment_id=candidate.experiment_id,
            champion_id=champion.experiment_id,
            decision=ruling.decision,
            reasons=ruling.reasons,
            seeds=ran,
            primary_metric=self.primary_metric,
            gains=gains,
        )
        return verdict, stands

    def _look(
        self,
        exploration: Exploration,
        champion: Champion,
        candidate: Candidate,
        gains: Mapping[str, PairedGain],
    ) -> Verdict:
        """Flag a try. Only the primary metric can drop it; a guard is only noted."""
        gain = gains[self.primary_metric].mean
        flag = exploration.flag(gain)
        where = {
            Flag.ABOVE: f"above the bar of {exploration.margin:.4g}",
            Flag.WITHIN: f"within {exploration.margin:.4g} of the champion",
            Flag.BELOW: f"worse than the champion by more than {exploration.margin:.4g}",
        }
        reasons = [f"the gain in {self.primary_metric} of {gain:.4g} is {where[flag]}"]
        limits = {guard.metric: guard.hard_limit for guard in getattr(self.policy, "guards", ())}
        for metric in self.guard_metrics:
            worse = -gains[metric].mean
            if metric in limits and worse > limits[metric]:
                reasons.append(
                    f"guard {metric} got worse by {worse:.4g}, over the limit {limits[metric]:.4g} "
                    "that a nomination must keep"
                )
        return Verdict(
            policy="explore",
            experiment_id=candidate.experiment_id,
            champion_id=champion.experiment_id,
            decision=Decision.DROP if flag == Flag.BELOW else Decision.KEEP,
            reasons=tuple(reasons),
            seeds=candidate.losses.seeds,
            primary_metric=self.primary_metric,
            gains=gains,
            flag=flag,
        )
