"""Agents: what each node asks its model, and the work around it.

These are minimal: the data detective describes the columns, and the baseline builder picks the
settings that AutoGluon trains with, or a constant prediction. Later tickets give them scripts and
code.
"""

import json
import statistics
from collections import Counter
from collections.abc import Callable

import pyarrow as pa
import pyarrow.types as pt

from agentic_ml_team.baseline import Options
from agentic_ml_team.metrics import METRICS
from agentic_ml_team.spec import BaselineResult, Column, ModelSpec, Strategy

# Metrics that compare classes, so the prediction must be one of the classes.
_CLASS_METRICS = {"accuracy", "f1_macro"}


def describe_columns(training: pa.Table) -> list[Column]:
    """Names, types and missing counts. No values, so none are sent to a provider."""
    return [
        Column(name=field.name, type=str(field.type), missing=training.column(i).null_count)
        for i, field in enumerate(training.schema)
    ]


def detect_prompt(spec: ModelSpec) -> str:
    facts = {
        "brief": spec.problem.brief,
        "target": spec.problem.target,
        "metric": spec.evaluation.metric,
        "training_rows": spec.data.training_rows,
        "columns": [column.model_dump() for column in spec.data.columns],
    }
    return (
        "You are the data detective of an ML team. Before anyone trains a model, report what "
        "the data's columns suggest: missing values, columns that may leak the target, and "
        "anything else that should shape the model. Give the evidence for each finding, using "
        "only the facts below. Report nothing you cannot support.\n\n"
        f"{json.dumps(facts, indent=2)}"
    )


def baseline_prompt(spec: ModelSpec) -> str:
    facts = {
        "brief": spec.problem.brief,
        "target": spec.problem.target,
        "target_type": next(c.type for c in spec.data.columns if c.name == spec.problem.target),
        "metric": spec.evaluation.metric,
        "data_summary": spec.data.summary,
    }
    return (
        "You are the baseline builder of an ML team. Choose the constant prediction that makes "
        "the best simple baseline for this problem: the most frequent target value, or the "
        "mean or median of a numeric target. It must suit the metric. Explain why.\n\n"
        f"{json.dumps(facts, indent=2)}"
    )


def training_prompt(spec: ModelSpec, options: Options) -> str:
    facts = {
        "brief": spec.problem.brief,
        "target": spec.problem.target,
        "metric": spec.evaluation.metric,
        "training_rows": spec.data.training_rows,
        "columns": [column.model_dump() for column in spec.data.columns],
        "data_summary": spec.data.summary,
        "data_findings": [finding.model_dump() for finding in spec.data.findings],
        "allowed_presets": options.presets,
        "longest_time_limit_s": options.time_limit_s,
    }
    return (
        "You are the baseline builder of an ML team. AutoGluon's TabularPredictor will train the "
        "baseline on the training rows; you choose its settings, and our code does the training. "
        "Choose:\n"
        "- preset: one of the allowed presets.\n"
        "- time_limit_s: how many seconds AutoGluon may train, up to the longest time limit. It is "
        "a safety cap, not a budget: AutoGluon stops when it is done, and a fit that reaches the "
        "cap is cut off, so its score is not compared with others. Choose the longest time limit "
        "unless you have a reason not to.\n"
        "- drop_columns: features to leave out, each with a reason, or an empty list. Drop a "
        "column only if it would not help on new rows, such as a row identifier, or if it leaks "
        "the target. AutoGluon handles missing values, text and categories itself, so those are "
        "no reason to drop a column.\n"
        "- reason: why these settings suit this problem, from the facts below only.\n\n"
        f"{json.dumps(facts, indent=2)}"
    )


def check_choice(spec: ModelSpec, target: pa.ChunkedArray) -> Callable[[BaselineResult], None]:
    """Refuse a choice that the metric or the target cannot use."""

    def check(choice: BaselineResult) -> None:
        if choice.strategy == "most_frequent":
            return
        if spec.evaluation.metric in _CLASS_METRICS:
            raise ValueError(f"{spec.evaluation.metric} needs a predicted class: most_frequent")
        if not _is_numeric(target):
            raise ValueError("the target is not numeric, so only most_frequent works")

    return check


def constant(strategy: Strategy, target: pa.ChunkedArray) -> str | int | float | bool:
    """The prediction a strategy makes, from the training rows' target."""
    values = target.drop_null().to_pylist()
    if not values:
        raise ValueError("every training row is missing the target")
    if strategy == "most_frequent":
        # Ties go to the value seen first, so the choice is the same every time.
        value: str | int | float | bool = Counter(values).most_common(1)[0][0]
        return value
    numbers = [float(v) for v in values]
    return statistics.fmean(numbers) if strategy == "mean" else float(statistics.median(numbers))


def direction(metric: str) -> str:
    return str(METRICS[metric].direction)


def _is_numeric(values: pa.ChunkedArray) -> bool:
    kind = values.type
    return bool(pt.is_integer(kind) or pt.is_floating(kind) or pt.is_boolean(kind))
