"""Why a change was accepted or not, in plain words, and what the critic looked for.

The numbers are those that the loop stored with its ruling, and the thresholds those that it wrote
down when the campaign began. Nothing is decided here: if a check seems to disagree with the ruling,
the ruling stands.
"""

import ast
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from agentic_ml_team.acceptance import Guard, StatisticalRule
from agentic_ml_team.critic import QUESTIONS, Leak, Review
from agentic_ml_team.notebook import Found
from agentic_ml_team.store import NotebookEntry, Outcome
from agentic_ml_team.ui.rounds import METRIC_NAMES, RoundView, in_a_sentence, proposal_name

Gains = Mapping[str, Mapping[str, float | None]]


@dataclass(frozen=True)
class Check:
    """One condition of the acceptance rule."""

    name: str
    passed: bool
    measured: str
    needed: str


@dataclass(frozen=True)
class Explained:
    headline: str
    checks: Sequence[Check] = ()  # Empty if the thresholds are not known.


def rule(entries: Iterable[Found]) -> StatisticalRule | None:
    """The acceptance rule as it was fixed when the campaign began. None if it was another policy,
    or cannot be read.
    """
    text = next((found.entry.summary for found in entries if found.entry.step == "begin"), "")

    def value(name: str) -> str:
        match = re.search(rf"\b{name} (\[[^\]]*\]|\{{[^}}]*\}}|[^\s,]+)", text)
        if match is None:
            raise ValueError(name)
        return match[1]

    try:
        if value("accept_policy") != "statistical":
            return None
        limits = ast.literal_eval(value("guard_hard_limits"))
        return StatisticalRule(
            screen_seeds=int(value("screen_seeds")),
            family_alpha=float(value("family_alpha")),
            max_proposals=int(value("max_proposals")),
            min_gain=float(value("min_gain")),
            guard_t=float(value("guard_t")),
            guards=tuple(
                Guard(metric, float(limits[metric]))
                for metric in ast.literal_eval(value("guard_metrics"))
            ),
        )
    except (ValueError, SyntaxError, KeyError, TypeError):
        return None


def decision(entry: NotebookEntry, fixed: StatisticalRule | None, metric: str) -> Explained:
    """The ruling of a "decide" entry. ``metric`` is the one that gains are judged by."""
    ruled = entry.details.get("decision")
    gains: Gains = entry.details.get("gains", {})
    gain = gains.get(metric, {})
    mean = gain.get("mean")
    if mean is None or ruled not in ("accept", "reject", "drop", "keep"):
        return Explained("The ruling has no numbers that this page can explain.")
    name = in_a_sentence(_name(metric))
    seeds = len(entry.details.get("seeds", []))
    first = "the first seed" if seeds == 1 else f"the first {seeds} seeds"
    if (margin := entry.details.get("margin")) is not None:  # A try.
        check = Check(
            f"{_name(metric)} is not clearly worse on {first}",
            mean >= -margin,
            _signed(mean),
            f"worse by {margin:g} at most",
        )
        if ruled == "drop":
            return Explained(f"Dropped early: {_moved(name, mean)} on {first}.", [check])
        flag = entry.details.get("flag")
        return Explained(
            f"A live try, {flag} the bar of {margin:g}: {_moved(name, mean)} on {first}. The "
            "acceptance rule has not judged it.",
            [check],
        )
    if ruled == "drop":
        return Explained(
            f"Dropped early: {_moved(name, mean)} on {first}, so the other seeds were not run.",
            [Check(f"{_name(metric)} improves on {first}", mean > 0, _signed(mean), "above 0")],
        )
    checks = [] if fixed is None else _checks(fixed, gains, metric)
    if ruled == "accept":
        text = f"Accepted: {_moved(name, mean)}, by enough to matter and clear of the noise"
        return Explained(f"{text}, and no guard failed.", checks)
    failed = [check.name.lower() for check in checks if not check.passed]
    why = f" It failed on: {', '.join(failed)}." if failed else ""
    return Explained(f"Rejected: {_moved(name, mean)}.{why}", checks)


def _checks(fixed: StatisticalRule, gains: Gains, metric: str) -> list[Check]:
    """The conditions of ``StatisticalRule.rule``, each with its number."""
    mean, t = gains[metric].get("mean") or 0.0, gains[metric].get("t")
    accept_t = fixed.limit(fixed.accept_t, _df(gains[metric]))
    checks = [
        Check("Gain is big enough", mean >= fixed.min_gain, _signed(mean),
              f"at least {fixed.min_gain:g} (min_gain)"),
        Check("Gain is clear of the noise", t is not None and t > accept_t, _t(t),
              f"t above {accept_t:.2f}"),
    ]  # fmt: skip
    for guard in fixed.guards:
        if guard.metric not in gains:
            continue
        name = _name(guard.metric)
        moved, t = gains[guard.metric].get("mean") or 0.0, gains[guard.metric].get("t")
        guard_t = fixed.limit(fixed.guard_t, _df(gains[guard.metric]))
        steady = moved >= 0 if t is None else t >= -guard_t
        checks += [
            Check(f"{name} is not clearly worse", steady, _t(t), f"t at least {-guard_t:.4g}"),
            Check(f"{name} is within its limit", -moved <= guard.hard_limit, _signed(moved),
                  f"worse by at most {guard.hard_limit:g}"),
        ]  # fmt: skip
    return checks


def _df(gain: Mapping[str, float | None]) -> int | None:
    """Recorded only for a metric of whole folds."""
    df = gain.get("df")
    return None if df is None else int(df)


def _name(metric: str) -> str:
    return METRIC_NAMES.get(metric, metric)


def _moved(name: str, gain: float) -> str:
    """Every metric is a loss, so a gain means that it fell."""
    if gain == 0:
        return f"{name} did not change"
    return f"{name} {'fell' if gain > 0 else 'rose'} by {abs(gain):.4g}"


def _signed(gain: float) -> str:
    return "no change" if gain == 0 else f"{'better' if gain > 0 else 'worse'} by {abs(gain):.4g}"


def _t(t: float | None) -> str:
    return "no spread, so no t" if t is None else f"t {t:.2f}"


# The campaign so far.


@dataclass(frozen=True)
class Ruled:
    """What one round's change gained, as it was ruled on."""

    label: str
    outcome: Outcome
    mean: float
    se: float


def campaign(views: Sequence[RoundView], metric: str) -> list[Ruled]:
    """Every ruling with a number, oldest first."""
    found = []
    for one in reversed(views):
        entries = one.node("decide").entries
        if one.proposal is None or one.outcome is None or not entries:
            continue
        gain = entries[-1].details.get("gains", {}).get(metric, {})
        if gain.get("mean") is None or gain.get("se") is None:
            continue
        label = f"Round {one.number}, {proposal_name(one.proposal)}"
        found.append(Ruled(label, one.outcome, gain["mean"], gain["se"]))
    return found


# The critic.

TITLES = {
    Leak.TARGET_LEAKAGE: "Target leakage",
    Leak.HELD_OUT_FIT: "Fitted on held-out rows",
    Leak.INCONSISTENT_PREDICTION: "Held-out rows treated differently",
    Leak.FOLD_SHORTCUT: "Shortcuts for some folds or rows",
    Leak.EVALUATION_CHANGED: "Evaluation changed",
}


def review(entry: NotebookEntry) -> Review | None:
    details: dict[str, Any] = entry.details
    try:
        return Review.model_validate(details)
    except ValidationError:
        return None  # From another version of mlteam.


def answers(found: Review) -> list[tuple[str, str, str, str]]:
    """Title, question, answer and reason, for each of the leakage questions that was answered."""
    given = {answer.check: answer for answer in found.leakage}
    return [
        (TITLES[check], question, given[check].answer.replace("_", " "), given[check].reason)
        for check, question in QUESTIONS.items()
        if check in given
    ]
