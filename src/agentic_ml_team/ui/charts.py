"""The debug page's charts. Each function turns finished numbers into one Vega-Lite chart.

A chart is never the only place that has a number: ``page`` puts a table next to each.
Series colours are for the champion and the candidate and stay the same in every chart. They were
checked for colour blindness on Streamlit's light and dark backgrounds.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import altair as alt

from agentic_ml_team.diagnostics import SliceFinding
from agentic_ml_team.store import Outcome
from agentic_ml_team.ui.explain import Ruled
from agentic_ml_team.ui.rounds import METRIC_NAMES, PLAIN, NodeView, Pair, in_a_sentence

Spec = dict[str, Any]  # A chart as Vega-Lite's JSON.
Layers = alt.LayerChart | alt.FacetChart  # What ``alt.layer`` may return.

CHAMPION, CANDIDATE = "Champion", "Candidate"
_ROW_PX = 26
_DOT = 90  # In square pixels: about 10 across.


@dataclass(frozen=True)
class Theme:
    champion: str
    candidate: str
    surface: str
    muted: str  # Text, reference lines, the line between two dots, and rejected changes.
    accepted: str


LIGHT = Theme("#257de0", "#f47230", "#ffffff", "#666666", "#158237")
DARK = Theme("#338ced", "#e76624", "#171614", "#9c9c9c", "#3dd56d")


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


def _chart(rows: Sequence[dict[str, Any]]) -> alt.Chart:
    return alt.Chart(alt.InlineData(values=list(rows)))


def _spec(chart: Layers) -> Spec:
    """Altair checks the chart against its schema here, which is most of the work."""
    spec: Spec = chart.to_dict()
    return spec


def _rows(order: Sequence[str]) -> alt.Y:
    axis = alt.Axis(title=None, labelLimit=320, labelOverlap=False, ticks=False, domain=False)
    return alt.Y("label:N", sort=list(order), axis=axis)


def _height(rows: int) -> int:
    return _ROW_PX * rows + 110  # Streamlit fits the axis, its title and the legend in this too.


def _value(field: str, title: str) -> alt.Tooltip:
    return alt.Tooltip(f"{field}:Q", title=title, format=".5f")


def _reference(value: float, name: str, theme: Theme) -> Layers:
    """A dashed line over the whole plot, with its name above it."""
    base = _chart([{"at": value, "name": name}]).encode(x="at:Q")
    line = base.mark_rule(color=theme.muted, strokeWidth=1.5, strokeDash=[6, 4])
    text = base.mark_text(color=theme.muted, baseline="bottom", dy=-4).encode(
        y=alt.value(0), text="name:N"
    )
    return alt.layer(line, text)


def spread(
    pairs: Sequence[Pair], champion: Bar | None, candidate: Bar | None, metric: str, theme: Theme
) -> Spec:
    """Both experiments on each fold and seed, and above them their means with error bars."""
    name = METRIC_NAMES.get(metric, metric)
    x = alt.X("value:Q", title=f"{name} (lower is better)", scale=alt.Scale(zero=False))
    bars = [(CHAMPION, champion), (CANDIDATE, candidate)]
    means = [bar.row(f"{who} mean", who) for who, bar in bars if bar is not None]
    dots = [
        {"label": pair.label, "who": who, "value": value}
        for pair in pairs
        for who, value in ((CHAMPION, pair.champion), (CANDIDATE, pair.candidate))
    ]
    spans = [{"label": p.label, "low": p.champion, "high": p.candidate} for p in pairs]
    order = [row["label"] for row in means] + [pair.label for pair in pairs]
    y = _rows(order)
    colour = alt.Color(
        "who:N",
        title=None,
        scale=alt.Scale(domain=[CHAMPION, CANDIDATE], range=[theme.champion, theme.candidate]),
        legend=alt.Legend(orient="top"),
    )
    between = _chart(spans).mark_rule(color=theme.muted, opacity=0.5)
    layers: list[Any] = [between.encode(x="low:Q", x2="high:Q", y=y)]
    if means:
        whiskers = _chart(means).mark_rule(strokeWidth=2)
        layers.append(whiskers.encode(x="low:Q", x2="high:Q", y=y, color=colour))
    points = _chart(means + dots).mark_circle(
        size=_DOT, opacity=1, stroke=theme.surface, strokeWidth=2
    )
    tooltip = [
        alt.Tooltip("label:N", title="Where"),
        alt.Tooltip("who:N", title="Model"),
        _value("value", name),
        _value("se", "Standard error"),
    ]
    layers.append(points.encode(x=x, y=y, color=colour, tooltip=tooltip))
    return _spec(alt.layer(*layers).properties(height=_height(len(order))))


def gains(
    pairs: Sequence[Pair], mean: Bar | None, min_gain: float | None, metric: str, theme: Theme
) -> Spec:
    """The candidate's gain on each fold and seed, against zero and the smallest that counts."""
    name = METRIC_NAMES.get(metric, metric)
    means = [] if mean is None else [mean.row("Mean gain", CANDIDATE)]
    dots = [{"label": pair.label, "value": pair.gain} for pair in pairs]
    order = [row["label"] for row in means] + [pair.label for pair in pairs]
    y = _rows(order)
    x = alt.X("value:Q", title=f"Gain in {in_a_sentence(name)} (above 0: the candidate is better)")
    zero = _chart([{"at": 0}]).mark_rule(color=theme.muted).encode(x="at:Q")
    layers: list[Any] = [zero]
    if min_gain is not None:
        layers.append(_reference(min_gain, f"min_gain {min_gain:g}", theme))
    if means:
        whisker = _chart(means).mark_rule(strokeWidth=2, color=theme.candidate)
        layers.append(whisker.encode(x="low:Q", x2="high:Q", y=y))
    points = _chart(means + dots).mark_circle(
        size=_DOT, opacity=1, color=theme.candidate, stroke=theme.surface, strokeWidth=2
    )
    tooltip = [
        alt.Tooltip("label:N", title="Where"),
        _value("value", "Gain"),
        _value("se", "Standard error"),
    ]
    layers.append(points.encode(x=x, y=y, tooltip=tooltip))
    return _spec(alt.layer(*layers).properties(height=_height(len(order))))


def tries(ruled: Sequence[Ruled], bar: float, metric: str, theme: Theme) -> Spec:
    """``campaign`` for one that explores: also with the line below which a try is dropped."""
    return campaign(ruled, bar, metric, theme, drop_below=-bar)


def campaign(
    ruled: Sequence[Ruled],
    min_gain: float | None,
    metric: str,
    theme: Theme,
    drop_below: float | None = None,
) -> Spec:
    """What each round's change gained. The outcome is in the shape and in words, not only in the
    colour.
    """
    name = METRIC_NAMES.get(metric, metric)
    rows: list[dict[str, Any]] = [
        Bar(one.mean, one.se).row(f"{one.label}: {one.outcome}", str(one.outcome)) for one in ruled
    ]
    y = _rows([row["label"] for row in rows])
    x = alt.X(
        "value:Q",
        title=f"Gain in {in_a_sentence(name)} (above 0: better than the champion then)",
        axis=alt.Axis(tickCount=8),
    )
    # Evaluated: a try that was not dropped, and that no rule has judged.
    outcomes = [str(Outcome.ACCEPTED), str(Outcome.REJECTED), str(Outcome.EVALUATED)]
    colours = alt.Scale(domain=outcomes, range=[theme.accepted, theme.muted, theme.champion])
    shapes = alt.Scale(domain=outcomes, range=["circle", "diamond", "triangle-up"])
    colour = alt.Color("who:N", scale=colours, legend=None)
    zero = _chart([{"at": 0}]).mark_rule(color=theme.muted).encode(x="at:Q")
    layers: list[Any] = [zero]
    if min_gain is not None:
        name_of_line = f"min_gain {min_gain:g}" if drop_below is None else f"bar {min_gain:g}"
        layers.append(_reference(min_gain, name_of_line, theme))
    if drop_below is not None:
        layers.append(_reference(drop_below, f"dropped below {drop_below:g}", theme))
    whiskers = _chart(rows).mark_rule(strokeWidth=2)
    layers.append(whiskers.encode(x="low:Q", x2="high:Q", y=y, color=colour))
    points = _chart(rows).mark_point(
        size=2 * _DOT, opacity=1, filled=True, stroke=theme.surface, strokeWidth=2
    )
    tooltip = [
        alt.Tooltip("label:N", title="Change"),
        _value("value", "Gain"),
        _value("se", "Standard error"),
    ]
    shape = alt.Shape("who:N", scale=shapes, legend=None)
    layers.append(points.encode(x=x, y=y, color=colour, shape=shape, tooltip=tooltip))
    return _spec(alt.layer(*layers).properties(height=_height(len(rows))))


def error_groups(findings: Sequence[SliceFinding], overall: float, theme: Theme) -> Spec:
    """Each group's error rate, against that of all rows."""
    rows: list[dict[str, Any]] = [
        {
            "label": f"{finding.id}: {finding.where}",
            "rate": finding.error_rate,
            "elsewhere": finding.error_rate_elsewhere,
            "rows": finding.rows,
        }
        for finding in findings
    ]
    percent = alt.Axis(format="%", tickCount=6)
    bars = (
        _chart(rows)
        .mark_bar(size=16, color=theme.champion, cornerRadiusEnd=4)
        .encode(
            x=alt.X("rate:Q", title="Error rate", axis=percent),
            y=_rows([row["label"] for row in rows]),
            tooltip=[
                alt.Tooltip("label:N", title="Group"),
                alt.Tooltip("rate:Q", title="Error rate", format=".1%"),
                alt.Tooltip("elsewhere:Q", title="All other rows", format=".1%"),
                alt.Tooltip("rows:Q", title="Rows"),
            ],
        )
    )
    line = _reference(overall, f"All rows: {overall:.1%}", theme)
    return _spec(alt.layer(bars, line).properties(height=_height(len(rows))))


def champions(crowned: Sequence[tuple[int, datetime, Bar]], metric: str, theme: Theme) -> Spec:
    """Each champion's score from when it became the champion."""
    name = METRIC_NAMES.get(metric, metric)
    rows = [
        bar.row(f"Champion {number}", CHAMPION) | {"at": at.isoformat()}
        for number, at, bar in crowned
    ]
    base = _chart(rows).encode(
        x=alt.X(
            "at:T", title="Became champion", scale=alt.Scale(padding=90), axis=alt.Axis(tickCount=6)
        )
    )
    y = alt.Y("value:Q", title=f"{name} (lower is better)", scale=alt.Scale(zero=False))
    line = base.mark_line(color=theme.champion, strokeWidth=2).encode(y=y)
    whiskers = base.mark_rule(color=theme.champion, strokeWidth=2).encode(y="low:Q", y2="high:Q")
    dots = base.mark_circle(
        size=_DOT, opacity=1, color=theme.champion, stroke=theme.surface, strokeWidth=2
    ).encode(
        y=y,
        tooltip=[
            alt.Tooltip("label:N", title="Which"),
            _value("value", name),
            _value("se", "Standard error"),
            alt.Tooltip("at:T", title="Since", format="%Y-%m-%d %H:%M"),
        ],
    )
    names = base.mark_text(color=theme.muted, align="left", dx=9, dy=-9).encode(y=y, text="label:N")
    return _spec(alt.layer(line, whiskers, dots, names).properties(height=320))


_NOT_RUN = ("not run", "waiting")


def flow(nodes: Sequence[NodeView], theme: Theme) -> str:
    """A round's steps in order as a graph, in Graphviz's language, with the running one filled.

    It has only words of our own: a node's note never holds text of an agent.
    """
    dark = theme is DARK
    text = "#ffffff" if dark else "#1a1a1a"
    borders = {
        "running": theme.champion,
        "done": theme.accepted,
        "failed": "#d64545",
        "interrupted": "#d64545",
        "blocked": theme.candidate,
        "waiting for you": theme.candidate,
    }
    lines = [
        "digraph {",
        'rankdir=LR; bgcolor="transparent"; nodesep=0.2; ranksep=0.25;',
        f'node [shape=box, style=rounded, fontname="sans-serif", fontsize=11, fontcolor="{text}"];',
        f'edge [color="{theme.muted}", arrowsize=0.6];',
    ]
    for node in nodes:
        # The lead's note goes on about the shadow rule, which the step's own view has.
        about = [PLAIN[node.name], node.status, node.note.split(";")[0]]
        if node.seconds is not None and node.status != "running":
            about.insert(2, f"{node.seconds:.0f} s")
        label = "\\n".join(_quoted(part) for part in about if part)
        look = f'color="{borders.get(node.status, theme.muted)}"'
        if node.status == "running":
            look += f', style="rounded,filled,bold", fillcolor="{theme.champion}"'
            look += ', fontcolor="#ffffff"'
        elif node.status in _NOT_RUN:
            look += f', style="rounded,dashed", fontcolor="{theme.muted}"'
        lines.append(f'"{node.name}" [label="{label}", {look}];')
    lines.append(" -> ".join(f'"{node.name}"' for node in nodes) + ";")
    return "\n".join([*lines, "}"])


def _quoted(part: str) -> str:
    return part.replace("\\", "\\\\").replace('"', '\\"')
