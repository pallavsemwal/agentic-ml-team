"""The dashboard's charts and its graph of agents, as plain data. Each function turns finished
numbers into one chart, which the app draws (``frontend/src/components/Chart.tsx``).

A chart is never the only place that has a number: the app puts a table next to each. Colours are
the app's. What is here is which rows there are, in what order, and which lines to compare with.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from typing import Any

from agentic_ml_team.diagnostics import SliceFinding
from agentic_ml_team.ui.explain import Ruled
from agentic_ml_team.ui.rounds import METRIC_NAMES, PLAIN, NodeView, Pair, in_a_sentence

# ``kind`` and ``title`` (of the value axis), ``rows`` in order, ``spans`` between two dots of a
# row, and ``lines`` across all rows, each at a value and named, apart from the one at zero.
Chart = dict[str, Any]

CHAMPION, CANDIDATE = "Champion", "Candidate"


@dataclass(frozen=True)
class Bar:
    """A mean with its error bar of one standard error to each side."""

    mean: float
    se: float

    def row(self, label: str, who: str) -> dict[str, Any]:
        low, high = self.mean - self.se, self.mean + self.se
        return {
            "label": label, "who": who, "value": self.mean, "low": low, "high": high,
            "se": self.se,
        }  # fmt: skip


def _chart(
    kind: str,
    title: str,
    rows: list[dict[str, Any]],
    *,
    spans: list[dict[str, Any]] | None = None,
    lines: list[dict[str, Any]] | None = None,
) -> Chart:
    return {"kind": kind, "title": title, "rows": rows, "spans": spans or [], "lines": lines or []}


def spread(
    pairs: Sequence[Pair], champion: Bar | None, candidate: Bar | None, metric: str
) -> Chart:
    """Both experiments on each fold and seed, and above them their means with error bars."""
    bars = [(CHAMPION, champion), (CANDIDATE, candidate)]
    means = [bar.row(f"{who} mean", who) for who, bar in bars if bar is not None]
    dots = [
        {"label": pair.label, "who": who, "value": value}
        for pair in pairs
        for who, value in ((CHAMPION, pair.champion), (CANDIDATE, pair.candidate))
    ]
    spans = [{"label": p.label, "low": p.champion, "high": p.candidate} for p in pairs]
    title = f"{METRIC_NAMES.get(metric, metric)} (lower is better)"
    return _chart("dots", title, means + dots, spans=spans)


def gains(pairs: Sequence[Pair], mean: Bar | None, min_gain: float | None, metric: str) -> Chart:
    """The candidate's gain on each fold and seed, against zero and the smallest that counts."""
    name = in_a_sentence(METRIC_NAMES.get(metric, metric))
    means = [] if mean is None else [mean.row("Mean gain", CANDIDATE)]
    dots = [{"label": p.label, "who": CANDIDATE, "value": p.gain} for p in pairs]
    lines: list[dict[str, Any]] = [{"at": 0}]
    if min_gain is not None:
        lines.append({"at": min_gain, "name": f"min_gain {min_gain:g}"})
    title = f"Gain in {name} (above 0: the candidate is better)"
    return _chart("dots", title, means + dots, lines=lines)


def tries(ruled: Sequence[Ruled], bar: float, metric: str) -> Chart:
    """``campaign`` for one that explores: also with the line below which a try is dropped."""
    return campaign(ruled, bar, metric, drop_below=-bar)


def campaign(
    ruled: Sequence[Ruled], min_gain: float | None, metric: str, drop_below: float | None = None
) -> Chart:
    """What each round's change gained. The outcome is in words too, not only in a colour."""
    name = in_a_sentence(METRIC_NAMES.get(metric, metric))
    rows = [
        Bar(one.mean, one.se).row(f"{one.label}: {one.outcome}", str(one.outcome)) for one in ruled
    ]
    lines: list[dict[str, Any]] = [{"at": 0}]
    if min_gain is not None:
        said = f"min_gain {min_gain:g}" if drop_below is None else f"bar {min_gain:g}"
        lines.append({"at": min_gain, "name": said})
    if drop_below is not None:
        lines.append({"at": drop_below, "name": f"dropped below {drop_below:g}"})
    title = f"Gain in {name} (above 0: better than the champion then)"
    return _chart("outcomes", title, rows, lines=lines)


def error_groups(findings: Sequence[SliceFinding], overall: float) -> Chart:
    """Each group's error rate, against that of all rows."""
    rows = [
        {
            "label": f"{finding.id}: {finding.where}",
            "rate": finding.error_rate,
            "elsewhere": finding.error_rate_elsewhere,
            "rows": finding.rows,
        }
        for finding in findings
    ]
    return _chart(
        "bars", "Error rate", rows, lines=[{"at": overall, "name": f"All rows: {overall:.1%}"}]
    )


def champions(crowned: Sequence[tuple[int, datetime, Bar]], metric: str) -> Chart:
    """Each champion's score from when it became the champion."""
    rows = [
        bar.row(f"Champion {number}", CHAMPION) | {"at": at.isoformat()}
        for number, at, bar in crowned
    ]
    return _chart("steps", f"{METRIC_NAMES.get(metric, metric)} (lower is better)", rows)


# The graph of agents.

# What each step of the supervisor does before the rounds, as ``rounds.PLAIN`` says it of the loop.
SETUP = {
    "detect": "Look at the data",
    "baseline": "Choose a baseline",
    "run": "Train it",
    "evaluate": "Score it",
    "cross_validate": "Measure the noise",
}
# Who does it.
WHO = {
    "detect": "Data detective",
    "baseline": "Baseline builder",
    "run": "Worker",
    "evaluate": "Evaluator",
    "cross_validate": "Workers and evaluator",
    "diagnose": "Diagnostician",
    "propose": "Proposer",
    "lead": "Lead",
    "gates": "Policy, and you",
    "build": "ML engineer",
    "score": "Workers and evaluator",
    "decide": "Acceptance rule",
    "critique": "Critic",
}


def flow(nodes: Sequence[NodeView]) -> Chart:
    """A round's steps in order as a graph.

    It has only words of our own: a node's note never holds text of an agent.
    """
    drawn = [
        {
            "id": node.name,
            "title": (SETUP | PLAIN)[node.name],
            "who": WHO[node.name],
            "status": node.status,
            "note": node.note,
            "seconds": node.seconds,
            "cost_usd": None if node.cost is None else float(node.cost),
            "times": node.times,
        }
        for node in nodes
    ]
    names = [node.name for node in nodes]
    edges = [{"source": one, "target": other} for one, other in pairwise(names)]
    return {"nodes": drawn, "edges": edges}
