"""Proposals: one checked change to the champion, and whether it repeats an earlier one.

**What an agent hands back** is a ``ProposalDraft``: a claim, one change as data, what else could
explain a gain and how the claim could turn out wrong. ``check`` refuses what cannot be done, for
``llm.Llm.ask``. Everything else is worked out here from the change, never taken from the agent:
the approvals it needs, the configuration it leads to and its fingerprint. Whatever builds a
proposal must hold its code to the change that was declared.

**Repeats** (planning doc 7.2). The fingerprint covers the parent, the proposal type, the change in
normal form and the effective configuration. Wording, the names of new features and the order of
things that have no order make no difference; anything else does. A change given only in words
(``OtherChange``) has no fingerprint. An idea whose experiment failed for technical reasons was
never tested, so it may be proposed again (8.3).

**Near-repeats** (#126) are refused in the same way: the same idea with another number or in other
words (``near_repeats``). Like exact ones, they are of proposals to the same champion, as an idea
may work on another. A change in words that was accepted is the exception: every later champion has
it. ``ideas`` lists what a new proposal is compared with, for the proposer.

**Records.** ``record`` writes a reply's proposals to Postgres and refuses the repeats, and
``refusals`` counts them from there, so the counters survive a restart. Each refusal is in the lab
notebook, on the champion that it would have changed. ``policy`` says what the counts lead to.
Whatever starts a proposal's experiment must set its ``experiment_id`` in the same transaction.
"""

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_UP, Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal, overload
from uuid import UUID, uuid4

from pydantic import ConfigDict, Field, model_validator
from sqlalchemy import Select, func, or_, select
from sqlalchemy.orm import Session

from agentic_ml_team import near_repeats, neural_changes, notebook
from agentic_ml_team.baseline import Options
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.neural_changes import NeuralChange, NeuralConfig, NeuralOtherChange
from agentic_ml_team.replies import LONGEST_REASON as LONGEST_REASON
from agentic_ml_team.replies import Reason as Reason
from agentic_ml_team.replies import Text, any_of, text
from agentic_ml_team.spec import Preset, Strict
from agentic_ml_team.store import (
    Attempt,
    Champion,
    EvaluationRules,
    Experiment,
    JobSplit,
    LogicalJob,
    Outcome,
    ProposalRecord,
    Run,
    Training,
    lock_run,
)


class NoChampion(MlteamError):
    """There is nothing to propose a change to."""


class GatedAction(StrEnum):
    """What a proposal may do only with the user's approval (ADR 0007).

    Opening the test set is not here: no proposal can ask for it (``approvals.Gate``). No change
    leads to a full GPU run yet, as there is no backend with a GPU.
    """

    FULL_GPU_RUN = "full_gpu_run"
    DROP_COLUMN = "drop_column"
    CHANGE_SPLIT = "change_split"


# What an agent proposes. Every field is required, as strict replies need; None means "not used".
# ``AddFeature`` alone has optional fields: models get a schema without those they would not use.


@dataclass(frozen=True)
class _Operation:
    """What an operation of ``AddFeature`` takes."""

    columns: int
    or_more: bool = False
    # The order of its columns does not matter.
    commutes: bool = False
    group_by: bool = False
    bins: bool = False
    pattern: bool = False

    @property
    def options(self) -> tuple[str, ...]:
        """The fields that it needs besides its columns."""
        return tuple(option for option in OPTIONS if getattr(self, option))


OPTIONS = ("group_by", "bins", "pattern")


OPERATIONS = {
    "sum": _Operation(2, or_more=True, commutes=True),
    "product": _Operation(2, or_more=True, commutes=True),
    "difference": _Operation(2),
    "ratio": _Operation(2),
    "log": _Operation(1),
    "bin": _Operation(1, bins=True),
    "is_missing": _Operation(1),
    "text_length": _Operation(1),
    "extract": _Operation(1, pattern=True),
    "group_count": _Operation(0, group_by=True),
    "group_mean": _Operation(1, group_by=True),
    "group_median": _Operation(1, group_by=True),
}


def _only_what_each_takes(schema: dict[str, Any]) -> None:
    """Show models a form of ``AddFeature`` per set of options, without those it does not take.

    Strict schemas require every field. When a model had to write out unused ones, it sometimes
    tried to end the object before them. All that the schema then let it write was whitespace, and
    it did so up to the limit on its reply (#119).
    """
    forms: dict[tuple[str, ...], list[str]] = {}
    for name, takes in OPERATIONS.items():
        forms.setdefault(takes.options, []).append(name)
    whole = dict(schema)
    schema.clear()
    schema["anyOf"] = []
    for options, names in forms.items():
        fields = {
            field: {key: value for key, value in form.items() if key != "default"}
            for field, form in whole["properties"].items()
            if field not in OPTIONS or field in options
        }
        fields["operation"] = {"type": "string", "enum": names}
        for option in options:  # Required here, so never null.
            if "anyOf" in fields[option]:
                [fields[option]] = [
                    form for form in fields[option]["anyOf"] if form != {"type": "null"}
                ]
        schema["anyOf"].append(whole | {"properties": fields, "required": list(fields)})


class AddFeature(Strict):
    """A new column, computed from others."""

    model_config = ConfigDict(json_schema_extra=_only_what_each_takes)

    kind: Literal["add_feature"]
    name: Text
    operation: Literal[
        "sum", "product", "difference", "ratio", "log", "bin", "is_missing", "text_length",
        "extract", "group_count", "group_mean", "group_median",
    ]  # fmt: skip
    columns: list[str]
    # For the group operations: rows with the same values here are a group.
    group_by: list[str] = Field(default_factory=list)
    # For bin: into how many ranges.
    bins: int | None = None
    # For extract: a regular expression. The feature is its first group, or the whole match.
    pattern: str | None = None

    @model_validator(mode="after")
    def _fits_the_operation(self) -> "AddFeature":
        takes, name = OPERATIONS[self.operation], self.operation
        count = len(self.columns)
        if count < takes.columns or (count > takes.columns and not takes.or_more):
            least = "at least " if takes.or_more else ""
            noun = "column" if takes.columns == 1 else "columns"
            raise ValueError(f"{name} takes {least}{takes.columns} {noun}")
        given = {
            "group_by": (takes.group_by, bool(self.group_by)),
            "bins": (takes.bins, self.bins is not None),
            "pattern": (takes.pattern, bool(self.pattern)),
        }
        for option, (needed, present) in given.items():
            if needed and not present:
                raise ValueError(f"{name} needs {option}")
            if present and not needed:
                raise ValueError(f"{name} takes no {option}")
        _no_repeats("group_by", self.group_by)
        if self.bins is not None and self.bins < 2:
            raise ValueError("bins must be at least 2")
        if self.pattern:
            text(self.pattern)
            try:
                re.compile(self.pattern)
            except re.error as error:
                raise ValueError(f"pattern is not a valid regular expression: {error}") from None
        return self


class FillMissing(Strict):
    """Fill a column's missing values, from the column as a whole or from each row's group."""

    kind: Literal["fill_missing"]
    column: str
    method: Literal["mean", "median", "most_frequent"]
    group_by: list[str]

    @model_validator(mode="after")
    def _groups_are_other_columns(self) -> "FillMissing":
        _no_repeats("group_by", self.group_by)
        if self.column in self.group_by:
            raise ValueError(f"cannot fill {self.column} by itself: leave it out of group_by")
        return self


Step = Annotated[AddFeature | FillMissing, Field(discriminator="kind", json_schema_extra=any_of)]


class FeatureChange(Strict):
    """Steps done in order: a later one can use what an earlier one made. For one idea only."""

    type: Literal["features"]
    steps: list[Step]


class DropColumns(Strict):
    type: Literal["drop_columns"]
    columns: list[str]


class SettingsChange(Strict):
    """Other settings for AutoGluon. None leaves one as it is."""

    type: Literal["training_settings"]
    preset: Preset | None
    time_limit_s: int | None


class SplitChange(Strict):
    """Keep rows with the same value of a column in one fold."""

    type: Literal["change_split"]
    group_column: str


def _always_ask_for_columns(schema: dict[str, Any]) -> None:
    """Show models ``OtherChange`` with its columns required: only old records lack them."""
    asked = schema["properties"]["columns"]
    [form] = [form for form in asked.pop("anyOf") if form != {"type": "null"}]
    del asked["default"]
    asked |= form
    schema["required"] = list(schema["properties"])


class OtherChange(Strict):
    """Any change the others cannot express. It has no fingerprint: only its words and columns say
    whether it is a near-repeat.
    """

    model_config = ConfigDict(json_schema_extra=_always_ask_for_columns)

    type: Literal["other"]
    description: Text
    # Those that it works on or is made for. Empty: all alike, or none in particular. None: it was
    # recorded before the field existed (#140), and ``apply`` refuses it in a new proposal.
    columns: list[str] | None = None


Change = Annotated[
    FeatureChange | DropColumns | SettingsChange | SplitChange | OtherChange,
    Field(discriminator="type", json_schema_extra=any_of),
]


class Draft(Strict):
    """What an agent hands back, for any task: one claim, and the one change that tests it."""

    hypothesis: Text
    change: Any  # Its type depends on the task.
    # What else could explain a gain, such as a leak.
    competing_explanation: Text
    explanation_kind: Literal["leak", "luck", "other"]
    # What result would show that the hypothesis is wrong.
    disproof: Text
    # The diagnosis's findings that it aims at, such as F1. May be empty.
    finding_ids: list[str]

    @property
    def explanation_open(self) -> bool:
        """Whether the competing explanation still stands, for the lead's shadow rule.

        Only a possible leak does: the acceptance rule deals with luck, and any other explanation
        leaves a real gain.
        """
        return self.explanation_kind == "leak"


class ProposalDraft(Draft):
    """A draft for a model of a table."""

    change: Change


class NeuralDraft(Draft):
    """A draft for an embedding model."""

    change: NeuralChange


class ReasonedDraft(ProposalDraft):
    """A draft as the proposer hands it back. ``record`` puts the reason in the lab notebook and not
    in the proposal: it is no evidence, so the lead and the critic do not get it.
    """

    # Why this change, and not another.
    reason: Reason


class ReasonedNeuralDraft(NeuralDraft):
    """The same for an embedding model."""

    reason: Reason
    # The live try that it changes, such as P2. None: the champion.
    builds_on: str | None = None


# What it leads to.


class Config(Strict):
    """An experiment's effective configuration: all that proposals have set, up to it.

    Features are stored in normal form: what each is computed from, down to the data's columns.
    """

    preset: Preset
    time_limit_s: int
    drop_columns: list[str]
    features: dict[str, Any] = Field(default_factory=dict)
    # Columns of the data whose missing values are filled.
    filled: dict[str, Any] = Field(default_factory=dict)
    group_column: str | None = None
    # Accepted changes that are known only in words.
    other: list[str] = Field(default_factory=list)


AnyConfig = Config | NeuralConfig


def read_config(stored: dict[str, Any]) -> AnyConfig:
    """A configuration as Postgres has it, of either task."""
    kind = NeuralConfig if neural_changes.is_neural(stored) else Config
    return kind.model_validate(stored)


def read_draft(stored: dict[str, Any], config: AnyConfig) -> Draft:
    """A draft as Postgres has it. ``config`` is the one that it leads to."""
    kind = NeuralDraft if isinstance(config, NeuralConfig) else ProposalDraft
    return kind.model_validate(stored)


@dataclass(frozen=True)
class Parent:
    """The champion that proposals change."""

    experiment_id: UUID
    # Covers the code and environment it ran with.
    config_hash: str | None
    config: Any  # ``AnyConfig``: which one depends on the task.

    @property
    def table(self) -> Config:
        """Its configuration, if it is a model of a table."""
        if not isinstance(self.config, Config):
            raise MlteamError("this champion is an embedding model, which has no columns")
        return self.config


@dataclass(frozen=True)
class Rules:
    """What a proposal may refer to and choose from."""

    # The data's columns. The target may be left out; it is refused either way.
    columns: frozenset[str]
    target: str
    options: Options
    # IDs of the diagnosis's findings.
    findings: frozenset[str] = frozenset()


@dataclass(frozen=True)
class NeuralRules:
    """The same for an embedding model. What it may choose from is in the changes' own types."""

    findings: frozenset[str] = frozenset()
    # The live tries that a proposal may build on, by proposal ID.
    bases: Mapping[str, "Parent"] = field(default_factory=dict)


AnyRules = Rules | NeuralRules


@dataclass(frozen=True)
class Proposal:
    """A recorded proposal, as the policy, the lead and the acceptance rule use it."""

    # Counts the run's proposals: P1, P2 and so on.
    id: str
    # The same for two proposals that make the same change to the same parent. None if the change
    # is too unclear to tell.
    fingerprint: str | None
    cost_usd: Decimal
    gated_actions: frozenset[GatedAction] = frozenset()
    # The earlier proposal it repeats, exactly or nearly. It is then refused for good.
    repeats: str | None = None


def base_of(draft: Draft, champion: Parent, rules: AnyRules) -> Parent:
    """What the draft changes: the champion, or the live try that it names."""
    name = draft.builds_on if isinstance(draft, ReasonedNeuralDraft) else None
    if name is None:
        return champion
    bases = rules.bases if isinstance(rules, NeuralRules) else {}
    if name not in bases:
        known = f"one of the live tries, {', '.join(bases)}, or null" if bases else "null"
        raise ValueError(f"builds_on is {name}, but it must be {known}")
    return bases[name]


def check(parent: Parent, rules: AnyRules) -> Callable[[Draft], None]:
    """Refuse, with a ValueError the agent can act on, what cannot be done or changes nothing."""

    def refuse(draft: Draft) -> None:
        apply(draft, parent, rules)

    return refuse


@overload
def apply(draft: ProposalDraft, parent: Parent, rules: Rules) -> Config: ...
@overload
def apply(draft: Draft, parent: Parent, rules: AnyRules) -> AnyConfig: ...
def apply(draft: Draft, parent: Parent, rules: AnyRules) -> AnyConfig:
    """The configuration after the change. Raises ValueError if the change is not possible."""
    if unknown := sorted(set(draft.finding_ids) - rules.findings):
        raise ValueError(f"finding_ids names what is not a finding: {', '.join(unknown)}")
    after: AnyConfig
    if isinstance(parent.config, NeuralConfig):
        if not isinstance(draft, NeuralDraft):
            raise ValueError("change must be one for an embedding model")
        after = neural_changes.apply(draft.change, parent.config)
    else:
        if not isinstance(draft, ProposalDraft) or not isinstance(rules, Rules):
            raise ValueError("change must be one for a model of a table")
        after = _apply_to_table(draft.change, parent.config, rules)
    if after == parent.config:
        raise ValueError("the change changes nothing: what it builds on already has it")
    return after


def _apply_to_table(change: Change, before: Config, rules: Rules) -> Config:
    config = before.model_copy(deep=True)
    match change:
        case FeatureChange():
            _apply_steps(change.steps, config, rules)
        case DropColumns():
            if not change.columns:
                raise ValueError("columns must name at least one column")
            _no_repeats("columns", change.columns)
            for name in change.columns:
                _require_usable(name, config, rules)
            config.drop_columns = sorted({*config.drop_columns, *change.columns})
            left = {*rules.columns, *config.features} - {rules.target, *config.drop_columns}
            if not left:
                raise ValueError("columns leaves no features")
        case SettingsChange():
            options = rules.options
            if change.preset is not None:
                if change.preset not in options.presets:
                    raise ValueError(f"preset must be one of: {', '.join(options.presets)}")
                config.preset = change.preset
            if change.time_limit_s is not None:
                if not 1 <= change.time_limit_s <= options.time_limit_s:
                    raise ValueError(f"time_limit_s must be from 1 to {options.time_limit_s}")
                config.time_limit_s = change.time_limit_s
        case SplitChange():
            # A column the model does not use can still say which rows belong together.
            if change.group_column == rules.target:
                raise ValueError(f"{rules.target} is the target: it cannot group the rows")
            if change.group_column not in rules.columns:
                raise ValueError(f"there is no column {change.group_column}")
            config.group_column = change.group_column
        case OtherChange():
            if change.columns is None:
                raise ValueError("columns is missing: give an empty list for none in particular")
            _no_repeats("columns", change.columns)
            for name in change.columns:
                _require_usable(name, config, rules)
            config.other.append(change.description)
    return config


def fingerprint(draft: Draft, parent: Parent, rules: AnyRules) -> str | None:
    """The same for exact repeats, whatever they are called. None if the change is unclear."""
    if isinstance(draft.change, OtherChange | NeuralOtherChange):
        return None
    after = apply(draft, parent, rules)
    before = parent.config
    if isinstance(after, NeuralConfig):
        effective = after.model_dump()
        changed = {name: v for name, v in effective.items() if v != getattr(before, name)}
        return _digest(draft, parent, changed, effective)
    assert isinstance(before, Config)
    # In normal form, the change is what differs between the two configurations. Names of new
    # features are left out: they say nothing about the change.
    new = [value for name, value in after.features.items() if before.features.get(name) != value]
    changed = {
        name: value
        for name, value in after.model_dump(exclude={"features"}).items()
        if value != getattr(before, name)
    }
    effective = after.model_dump(exclude={"features"})
    effective["features"] = _sorted(list(after.features.values()))
    return _digest(draft, parent, {**changed, "features": _sorted(new)}, effective)


def _digest(draft: Draft, parent: Parent, change: dict[str, Any], effective: dict[str, Any]) -> str:
    content = {
        "parent": [str(parent.experiment_id), parent.config_hash],
        "type": draft.change.type,
        "change": change,
        "config": effective,
    }
    return hashlib.sha256(_canonical(content).encode()).hexdigest()


def gated_actions(draft: Draft) -> frozenset[GatedAction]:
    """What the change needs the user's approval for."""
    match draft.change:
        case DropColumns():
            return frozenset({GatedAction.DROP_COLUMN})
        case SplitChange():
            return frozenset({GatedAction.CHANGE_SPLIT})
        case _:
            return frozenset()


def _apply_steps(steps: Sequence[AddFeature | FillMissing], config: Config, rules: Rules) -> None:
    """Add what the steps make to ``config``, in normal form.

    Each column stands for how it is computed, so steps that do not depend on each other come out
    the same in any order, and a new feature is the same under any name.
    """
    if not steps:
        raise ValueError("steps must have at least one step")

    def value(name: str) -> Any:
        _require_usable(name, config, rules)
        if name in config.features:
            return config.features[name]
        return config.filled.get(name, ["column", name])

    def groups(names: list[str]) -> list[Any]:
        return _sorted([value(name) for name in names])

    for step in steps:
        if isinstance(step, FillMissing):
            filled = ["fill", step.method, value(step.column), groups(step.group_by)]
            where = config.features if step.column in config.features else config.filled
            where[step.column] = filled
            continue
        if step.name in {*rules.columns, rules.target, *config.features}:
            raise ValueError(f"the name {step.name} is taken: give the new feature another")
        inputs = [value(name) for name in step.columns]
        if OPERATIONS[step.operation].commutes:
            inputs = _sorted(inputs)
        pattern = step.pattern or None  # Models write an unused one as null or as empty text.
        made = [step.operation, inputs, groups(step.group_by), step.bins, pattern]
        for name, existing in config.features.items():
            if existing == made:
                raise ValueError(f"{step.name} is the same as {name}: leave it out")
        config.features[step.name] = made


def _require_usable(name: str, config: Config, rules: Rules) -> None:
    if name == rules.target:
        raise ValueError(f"{name} is the target: a model cannot use it")
    if name not in rules.columns and name not in config.features:
        raise ValueError(f"there is no column {name}")
    if name in config.drop_columns:
        raise ValueError(f"the champion drops {name}")


def _no_repeats(field: str, names: list[str]) -> None:
    for name in names:
        if names.count(name) > 1:
            raise ValueError(f"{field} names {name} twice")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _sorted(values: list[Any]) -> list[Any]:
    return sorted(values, key=_canonical)


# Records.

# As exact as Postgres keeps an amount.
_USD = Decimal("0.000001")

# How an experiment ends without having tested its idea (planning doc 8.3).
_UNTESTED = (
    Outcome.IMPLEMENTATION_FAILED,
    Outcome.INVALID_PACKAGE,
    Outcome.INFRASTRUCTURE_FAILED,
    Outcome.EVALUATION_FAILED,
    Outcome.UNDETERMINED,
    Outcome.CANCELLED,
    Outcome.STOPPED,
)


@dataclass(frozen=True)
class Refusals:
    """Repeats refused, for ``policy.Campaign``."""

    # Since the round's last proposal that was let through, or since it began.
    in_a_row: int
    # In the whole run.
    total: int


def load_parent(session: Session, run: Run) -> Parent:
    """The run's current champion."""
    experiment = session.scalar(
        select(Experiment)
        .join(Champion, Champion.experiment_id == Experiment.id)
        .where(Champion.run_id == run.id)
        .order_by(Champion.number.desc())
        .limit(1)
    )
    if experiment is None:
        raise NoChampion("the run has no champion to change: cross-validate its baseline first")
    return Parent(experiment.id, experiment.config_hash, config_of(session, run, experiment.id))


def config_of(session: Session, run: Run, experiment_id: UUID) -> AnyConfig:
    """The configuration of an experiment that was a champion: a proposal's, or the baseline's."""
    proposed = session.scalar(
        select(ProposalRecord.config).where(ProposalRecord.experiment_id == experiment_id)
    )
    if proposed is not None:
        return read_config(proposed)
    fine_tune = session.scalar(
        select(Training.settings)
        .join(Attempt, Attempt.id == Training.attempt_id)
        .join(LogicalJob, LogicalJob.id == Attempt.logical_job_id)
        .where(LogicalJob.experiment_id == experiment_id, Training.settings.is_not(None))
        .order_by(Training.created_at.desc())
        .limit(1)
    )
    if fine_tune is not None:  # Every fold has the same.
        return NeuralConfig.model_validate(fine_tune)
    training = session.scalar(
        select(Training)
        .join(Attempt, Attempt.id == Training.attempt_id)
        .join(LogicalJob, LogicalJob.id == Attempt.logical_job_id)
        .where(LogicalJob.experiment_id == experiment_id, LogicalJob.split == JobSplit.HOLDOUT)
        .order_by(Attempt.number.desc())
        .limit(1)
    )
    if training is None:
        raise NoChampion("the champion has no recorded settings, so nothing can change them")
    return Config.model_validate(
        {
            "preset": training.preset,
            "time_limit_s": training.time_limit_s,
            "drop_columns": sorted(column["name"] for column in training.dropped_columns),
            "group_column": session.get_one(EvaluationRules, run.data_hash).group_column,
        }
    )


def record(
    session: Session,
    run_id: UUID,
    drafts: Sequence[Draft],
    *,
    round: int,
    turn: int,
    rules: AnyRules,
    price: Callable[[Any], Decimal],
) -> list[Proposal]:
    """Record one reply's proposals, in order, and refuse those that repeat an earlier one, exactly
    or nearly.

    ``round`` counts the campaign's rounds from 1, and ``turn`` how often proposals were asked for
    in the round. A turn is recorded once: a step that is resumed after it was recorded gets what
    it recorded. ``price`` gives what evaluating a configuration costs.

    Raises ValueError, having written nothing, if a draft does not pass ``check``.
    """
    run = lock_run(session, run_id)
    if earlier := recorded(session, run_id, round=round, turn=turn):
        return earlier
    parent = load_parent(session, run)
    bases = [base_of(draft, parent, rules) for draft in drafts]
    configs = [apply(draft, base, rules) for draft, base in zip(drafts, bases, strict=True)]
    last = session.scalar(
        select(func.max(ProposalRecord.number)).where(ProposalRecord.run_id == run_id)
    )
    made_of = zip(drafts, bases, configs, strict=True)
    for number, (draft, base, config) in enumerate(made_of, (last or 0) + 1):
        key = fingerprint(draft, base, rules)
        repeated, why = None if key is None else _find_repeated(session, run_id, key), None
        if repeated is None:
            repeated, why = _find_nearly_repeated(session, run_id, draft, config, base)
        row = ProposalRecord(
            id=uuid4(),
            run_id=run_id,
            number=number,
            round=round,
            turn=turn,
            parent_id=parent.experiment_id,
            base_id=None if base is parent else base.experiment_id,
            type=draft.change.type,
            hypothesis=draft.hypothesis,
            draft=draft.model_dump(include=set(Draft.model_fields)),
            config=config.model_dump(),
            fingerprint=key,
            cost_usd=price(config).quantize(_USD, ROUND_UP),
            gated_actions=sorted(gated_actions(draft)),
            repeats_id=None if repeated is None else repeated.id,
        )
        session.add(row)
        session.flush()
        if repeated is not None:
            _note_refusal(session, row, repeated, why)
    made = recorded(session, run_id, round=round, turn=turn)
    reasons = {
        proposal.id: draft.reason
        for proposal, draft in zip(made, drafts, strict=True)
        if isinstance(draft, ReasonedDraft | ReasonedNeuralDraft)
    }
    if reasons:
        told = "\n".join(f"{name}: {reason}" for name, reason in reasons.items())
        notebook.record(
            session,
            parent.experiment_id,
            notebook.EntryKind.DECISION,
            "propose",
            f"Round {round}: why the proposer chose these changes\n{told}",
            details={"round": round, "turn": turn, "reasons": reasons},
        )
    return made


def recorded(session: Session, run_id: UUID, *, round: int, turn: int) -> list[Proposal]:
    """What a turn recorded, or nothing if it has not been: ask before calling a model again."""
    rows = session.scalars(
        select(ProposalRecord)
        .where(
            ProposalRecord.run_id == run_id,
            ProposalRecord.round == round,
            ProposalRecord.turn == turn,
        )
        .order_by(ProposalRecord.number)
    )
    return [as_proposal(session, row) for row in rows]


def built_on(row: ProposalRecord) -> UUID:
    """The experiment whose code and settings the proposal changes."""
    return row.base_id or row.parent_id


def still_open(session: Session, run_id: UUID) -> list[Proposal]:
    """The proposals to the current champion that were let through and never picked. Proposing one
    of them again would be a repeat, so the lead must keep getting them.
    """
    champion = load_parent(session, session.get_one(Run, run_id)).experiment_id
    rows = session.scalars(
        select(ProposalRecord)
        .where(
            ProposalRecord.run_id == run_id,
            ProposalRecord.parent_id == champion,
            ProposalRecord.repeats_id.is_(None),
            ProposalRecord.experiment_id.is_(None),
        )
        .order_by(ProposalRecord.number)
    )
    return [as_proposal(session, row) for row in rows]


def as_proposal(session: Session, row: ProposalRecord) -> Proposal:
    repeated = None
    if row.repeats_id is not None:
        repeated = _name(session.get_one(ProposalRecord, row.repeats_id))
    gated = frozenset(GatedAction(action) for action in row.gated_actions)
    return Proposal(_name(row), row.fingerprint, row.cost_usd, gated, repeated)


def find(session: Session, run_id: UUID, name: str) -> ProposalRecord:
    """The record of a run's proposal, by its ID, such as P1."""
    of_run = select(ProposalRecord).where(ProposalRecord.run_id == run_id)
    for row in session.scalars(of_run):
        if _name(row) == name:
            return row
    raise MlteamError(f"the run has no proposal {name}")


def refusals(session: Session, run_id: UUID, round: int) -> Refusals:
    """How many repeats were refused: in a row in this round so far, and in the whole run."""
    of_run = ProposalRecord.run_id == run_id
    refused = ProposalRecord.repeats_id.is_not(None)
    passed = select(func.coalesce(func.max(ProposalRecord.number), 0)).where(
        of_run, ProposalRecord.round == round, ~refused
    )
    in_a_row = select(func.count()).where(
        of_run,
        ProposalRecord.round == round,
        refused,
        ProposalRecord.number > passed.scalar_subquery(),
    )
    total = select(func.count()).where(of_run, refused)
    return Refusals(session.scalar(in_a_row) or 0, session.scalar(total) or 0)


def _standing(run_id: UUID) -> Select[ProposalRecord, Outcome | None]:
    """The run's proposals that were let through and were tested, or may be, with the status of
    their experiments.
    """
    return (
        select(ProposalRecord, Experiment.status)
        .outerjoin(Experiment, Experiment.id == ProposalRecord.experiment_id)
        .where(
            ProposalRecord.run_id == run_id,
            ProposalRecord.repeats_id.is_(None),
            or_(Experiment.id.is_(None), Experiment.status.not_in(_UNTESTED)),
        )
        .order_by(ProposalRecord.number)
    )


def _find_repeated(session: Session, run_id: UUID, key: str) -> ProposalRecord | None:
    """The first proposal with the fingerprint that was let through and was tested, or may be."""
    same = _standing(run_id).where(ProposalRecord.fingerprint == key).limit(1)
    found: ProposalRecord | None = session.scalar(same)
    return found


def _find_nearly_repeated(
    session: Session,
    run_id: UUID,
    draft: Draft,
    config: AnyConfig,
    parent: Parent,
) -> tuple[ProposalRecord | None, str | None]:
    """The first such proposal that the draft nearly repeats, and why it counts as the same."""
    same_type = _standing(run_id).where(ProposalRecord.type == draft.change.type)
    for row, status in session.execute(same_type):
        same_champion = built_on(row) == parent.experiment_id
        why = None
        if isinstance(config, NeuralConfig):
            in_words = isinstance(draft.change, NeuralOtherChange)
            if same_champion or (in_words and status == Outcome.ACCEPTED):
                earlier_after = read_config(row.config)
                assert isinstance(earlier_after, NeuralConfig)
                earlier_change = NeuralDraft.model_validate(row.draft).change
                why = neural_changes.why_near(draft.change, config, earlier_change, earlier_after)
        elif isinstance(draft.change, OtherChange):
            if same_champion or status == Outcome.ACCEPTED:
                earlier = OtherChange.model_validate(row.draft["change"])
                why = near_repeats.why_words(
                    (draft.change.description, draft.change.columns),
                    (earlier.description, earlier.columns),
                )
        elif same_champion:
            before = Config.model_validate(row.config)
            if isinstance(draft.change, FeatureChange):
                made, earlier_made = (_made(after, parent.table) for after in (config, before))
                why = near_repeats.why_features(made, earlier_made)
            elif isinstance(draft.change, SettingsChange):
                why = near_repeats.why_settings(
                    (config.preset, config.time_limit_s), (before.preset, before.time_limit_s)
                )
        if why is not None:
            return row, why
    return None, None


def _made(after: Config, before: Config) -> dict[str, Any]:
    """What a feature change made, in normal form. Names of new features are left out."""
    new = [value for name, value in after.features.items() if before.features.get(name) != value]
    filled = {
        name: value for name, value in after.filled.items() if before.filled.get(name) != value
    }
    return {"features": _sorted(new), "filled": filled}


@dataclass(frozen=True)
class Idea:
    """An earlier proposal that a new one may not repeat, or should not without a reason."""

    id: str
    change: dict[str, Any]
    outcome: str
    # Not tested yet: it waits for the lead to pick it, or it is being tested.
    queued: bool
    # It was rejected against an earlier champion, so it is not refused.
    earlier_champion: bool


def ideas(session: Session, run_id: UUID) -> list[Idea]:
    """The run's ideas that were tried or are queued, oldest first: for the proposer.

    Refused proposals are left out, as they repeat one of these, and so are ideas that were never
    tested for technical reasons. So is what was never picked while an earlier champion stood: the
    lead does not get it any more, so it may be proposed again. What the leakage audit dropped, in
    round 0, was the user's decision and no idea to test.
    """
    champion = load_parent(session, session.get_one(Run, run_id)).experiment_id
    found = []
    for row, status in session.execute(_standing(run_id).where(ProposalRecord.round >= 1)):
        current = row.parent_id == champion
        if status is None and not current:
            continue
        outcome = notebook.MEANING[status or Outcome.PENDING]
        # A live try has a score, though no rule has judged it.
        tried = status in (Outcome.ACCEPTED, Outcome.REJECTED, Outcome.EVALUATED)
        old = not current and status != Outcome.ACCEPTED
        found.append(Idea(_name(row), row.draft["change"], outcome, not tried, old))
    return found


def _note_refusal(
    session: Session, row: ProposalRecord, repeated: ProposalRecord, why: str | None
) -> None:
    """Put the refusal in the notebook. It has no status: nothing was tested. ``why`` says why a
    near-repeat counts as one.
    """
    status = Outcome.PENDING
    if repeated.experiment_id is not None:
        status = session.get_one(Experiment, repeated.experiment_id).status
    counted = refusals(session, row.run_id, row.round)
    if why is None:
        what = f"it repeats {_name(repeated)} ({notebook.MEANING[status]})"
    else:
        what = (
            f"it nearly repeats {_name(repeated)} ({notebook.MEANING[status]}), as {why}. "
            f"The hypothesis of {_name(repeated)}: {repeated.hypothesis.rstrip('.')}"
        )
    notebook.record(
        session,
        row.parent_id,
        notebook.EntryKind.DECISION,
        "propose",
        f"Refused {_name(row)} without evaluating it: {what}. Its hypothesis: {row.hypothesis}",
        details={
            "proposal": _name(row),
            "repeats": _name(repeated),
            "nearly_because": why,
            "type": row.type,
            "round": row.round,
            "refusals": {"in_a_row": counted.in_a_row, "total": counted.total},
        },
    )


def _name(row: ProposalRecord) -> str:
    return f"P{row.number}"
