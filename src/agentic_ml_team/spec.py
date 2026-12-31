"""The model spec and node outputs: validated objects, so a node can only hand on what fits.

The spec has the six sections of the design doc. Facts that are frozen before any node runs
(the brief, the target, the metric and the split) are filled in first; nodes add the rest.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be empty")
    return value.strip()


class Finding(Strict):
    """Something the data detective noticed, with what shows it."""

    what: str
    evidence: str

    _not_blank = field_validator("what", "evidence")(_not_blank)


class DataReport(Strict):
    """What the data detective hands back."""

    summary: str
    findings: list[Finding]

    _not_blank = field_validator("summary")(_not_blank)


Strategy = Literal["most_frequent", "mean", "median"]


class BaselineResult(Strict):
    """What the baseline builder chose, when it chooses between constant predictions."""

    strategy: Strategy
    reason: str

    _not_blank = field_validator("reason")(_not_blank)


# AutoGluon's presets, from the fastest to the best.
Preset = Literal["medium_quality", "good_quality", "high_quality", "best_quality"]


class DroppedColumn(Strict):
    name: str
    reason: str

    _not_blank = field_validator("reason")(_not_blank)


class TrainingSettings(Strict):
    """What the baseline builder chose for AutoGluon. ``baseline.check_settings`` limits it."""

    preset: Preset
    time_limit_s: int
    drop_columns: list[DroppedColumn]
    reason: str

    _not_blank = field_validator("reason")(_not_blank)


class Column(Strict):
    name: str
    type: str
    missing: int


class Problem(Strict):
    brief: str
    target: str
    refs: list[str]


class Data(Strict):
    version: str
    training_rows: int
    columns: list[Column]
    summary: str | None = None
    findings: list[Finding] = []


class Preprocessing(Strict):
    steps: list[str] = []
    fitted_on: str | None = None


class Model(Strict):
    # "hand_built": the user gave the package with `mlteam run --package`. No agent can choose
    # it, as BaselineResult allows only the constant strategies. "fine_tune": retrieval.
    strategy: Strategy | Literal["autogluon", "hand_built", "fine_tune"] | None = None
    prediction: str | int | float | bool | None = None
    # For "autogluon".
    training: TrainingSettings | None = None


class Evaluation(Strict):
    metric: str
    direction: str
    split: str
    validation_score: float | None = None


class Source(Strict):
    claim: str
    source: str


class Evidence(Strict):
    sources: list[Source] = []


class ModelSpec(Strict):
    problem: Problem
    data: Data
    preprocessing: Preprocessing = Preprocessing()
    model: Model = Model()
    evaluation: Evaluation
    evidence: Evidence = Evidence()
