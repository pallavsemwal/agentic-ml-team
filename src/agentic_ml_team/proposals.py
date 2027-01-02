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

**Failed builds.** With ``new_method``, which campaigns have from their start or never, an idea
whose build failed on the same base returns only with another method than the recorded one. What a
second check confirmed the base to do already does not return at all. Infrastructure failures
may still be retried unchanged.

**Near-repeats** (#126) are refused in the same way: the same idea with another number or in other
words (``near_repeats``). Like exact ones, they are of proposals to the same champion, as an idea
may work on another. A change in words that was accepted is the exception: every later champion has
it. ``ideas`` lists what a new proposal is compared with, for the proposer.

**The dataset's notebook** (#202, #203). If the run goes by it, one check compares each new proposal
with every proposal on the same data, of all campaigns (``_matches``). Two changes are compared by
what each does to its own champion:

- It repeats a *refuted* idea of another campaign, exactly or nearly: refused, on whichever
  champion, unless the proposal says what is ``different`` this time. That claim is kept with the
  proposal, for the lead and the critic.
- It repeats what this campaign refuted, tries or has in its queue: refused as above. A *confounded*
  idea of this campaign is open again, as its loss was not the idea's (``campaigns.Judged``).
- Any other close match is let through. The lead is told.

What was found is in the lab notebook for each proposal, in the step ``duplicate_check``.

**Records.** ``record`` writes a reply's proposals to Postgres and refuses the repeats, and
``refusals`` counts them from there, so the counters survive a restart. Each refusal is in the lab
notebook, on the champion that it would have changed. ``policy`` says what the counts lead to.
Whatever starts a proposal's experiment must set its ``experiment_id`` in the same transaction.
"""

import hashlib
import json
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_UP, Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal, overload
from uuid import UUID, uuid4

from pydantic import ConfigDict, Field, model_validator
from sqlalchemy import Select, func, or_, select
from sqlalchemy.orm import Session

from agentic_ml_team import campaigns, near_repeats, neural_changes, notebook
from agentic_ml_team.baseline import Options
from agentic_ml_team.campaigns import UNTESTED, IdeaStatus, PastTry
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.neural_changes import NeuralChange, NeuralConfig, NeuralOtherChange
from agentic_ml_team.replies import LONGEST_REASON as LONGEST_REASON
from agentic_ml_team.replies import Reason as Reason
from agentic_ml_team.replies import Text, any_of, text
from agentic_ml_team.spec import Preset, Strict
from agentic_ml_team.store import (
    Attempt,
    Build,
    Champion,
    EvaluationRules,
    Experiment,
    JobSplit,
    LogicalJob,
    NotebookEntry,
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


class Retry(Strict):
    """A change in implementation, independent of the scientific hypothesis."""

    proposal: Text
    failed_method: Reason
    replacement: Reason


# For campaigns from before the rule on failed builds.
UNTESTED_RULE = (
    "- Learn from the notebook and from earlier_proposals. A change marked untested was never "
    "tried, so you may propose it again.\n"
)
RETRY_RULE = (
    "- Learn from the notebook and from earlier_proposals.\n"
    "- retry: null unless retrying an implementation_failed change on the same base. "
    "Then name the latest failed proposal (proposal, e.g. P2), describe its failed_method "
    "and give a concrete replacement: the algorithm or code approach, and what it works on. It is "
    "compared with the recorded failure, and a rewording or a promise of more care is refused. "
    "Never propose again what is marked already_implemented, in any words. Any other untested "
    "change may return unchanged. Change the settings for a fixed recipe.\n"
)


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
    # What is new about it, if an earlier campaign on the data refuted the same or nearly the same
    # change. ``record`` keeps it only then.
    different: Reason | None = None
    retry: Retry | None = None

    # What it predicts: the slice of ``slices`` that its change moves, and which way.
    slice: str | None = None
    direction: Literal["up", "down"] | None = None
    # What it goes by: lines of the recipe card, slices and tries of the dataset's notebook.
    # Without slices, the whole set (``digest.WHOLE_SET``), and why in one line.
    cites: list[str] = Field(default_factory=list)
    whole_set_reason: Reason | None = None

    def retry_facts(self) -> dict[str, Any]:
        return {} if self.retry is None else {"retry": self.retry.model_dump()}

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
    # The earlier proposal it repeats, exactly or nearly: P1, or P1 of campaign 2f8aa671 if that is
    # another run's. It is then refused for good.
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
        return _digest(draft, parent, _changed(after, before), after.model_dump())
    assert isinstance(before, Config)
    effective = after.model_dump(exclude={"features"})
    effective["features"] = _sorted(list(after.features.values()))
    return _digest(draft, parent, _changed(after, before), effective)


def _changed(after: AnyConfig, before: AnyConfig) -> dict[str, Any]:
    """The change in normal form: what differs between the two configurations. Names of new features
    are left out, as they say nothing about the change.
    """
    changed = {
        name: value
        for name, value in after.model_dump(exclude={"features"}).items()
        if value != getattr(before, name, None)
    }
    if isinstance(after, Config) and isinstance(before, Config):
        changed["features"] = _made(after, before)["features"]
    return changed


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

# The steps of the lab notebook entries on what a proposal predicts, and on what it is close to.
PREDICT = "prediction"
DUPLICATES = "duplicate_check"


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
    close_at: float | None = None,
    new_method: bool = False,
) -> list[Proposal]:
    """Record one reply's proposals, in order, and refuse those that repeat an earlier one, exactly
    or nearly.

    ``round`` counts the campaign's rounds from 1, and ``turn`` how often proposals were asked for
    in the round. A turn is recorded once: a step that is resumed after it was recorded gets what
    it recorded. ``price`` gives what evaluating a configuration costs. With ``close_at``, each is
    compared with the dataset's whole notebook, and that is how similar a close match is in words.
    With ``new_method``, an idea whose build failed needs one to return (see above).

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
    whole = close_at is not None
    known = _known(session, run) if whole else []
    again = reopened(session, run) if whole else frozenset()
    made_of = zip(drafts, bases, configs, strict=True)
    for number, (draft, base, config) in enumerate(made_of, (last or 0) + 1):
        key = fingerprint(draft, base, rules)
        repeated, why = None if key is None else _find_repeated(session, run_id, key, again), None
        if repeated is None:
            repeated, why = _find_nearly_repeated(session, run_id, draft, config, base, again)
        retry = None
        if repeated is None and new_method:
            repeated, why, retry = _execution_repeat(session, run_id, draft, config, base, key)
        matches: list[Match] = []
        past, different = None, None
        if close_at is not None:
            matches = _matches(draft, config, base.config, known, close_at)
            if repeated is None and (found := _refuted_before(matches, run_id)) is not None:
                past, why, different = found.known.past, found.why, draft.different
                repeated = found.known.record if different is None else None
        kept = draft.model_copy(update={"different": different, "retry": retry})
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
            draft=stored_form(kept),
            config=config.model_dump(),
            fingerprint=key,
            cost_usd=price(config).quantize(_USD, ROUND_UP),
            gated_actions=sorted(gated_actions(draft)),
            repeats_id=None if repeated is None else repeated.id,
        )
        session.add(row)
        session.flush()
        if repeated is not None:
            _note_refusal(session, row, repeated, why, past)
        elif past is not None:
            _note_let_through(session, row, past, why, different)
        if whole:
            _note_matches(session, row, matches)
            _note_prediction(session, row)
            if repeated is None:
                known.append(_Known(row, run, base.config, "untested", None))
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


def stored_form(draft: Draft) -> dict[str, Any]:
    """What is kept of a draft and shown to the lead. ``different`` is there only if it counted, and
    what only a campaign with its dataset's notebook has is left out if it is empty.
    """
    kept = draft.model_dump(mode="json", include=set(Draft.model_fields))
    optional = ("retry", "different", "slice", "direction", "cites", "whole_set_reason")
    return {name: value for name, value in kept.items() if name not in optional or value}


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
        earlier = session.get_one(ProposalRecord, row.repeats_id)
        repeated = name_for(session, earlier, row.run_id)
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
            or_(Experiment.id.is_(None), Experiment.status.not_in(UNTESTED)),
        )
        .order_by(ProposalRecord.number)
    )


def _execution_repeat(
    session: Session,
    run_id: UUID,
    draft: Draft,
    config: AnyConfig,
    base: Parent,
    key: str | None,
) -> tuple[ProposalRecord | None, str | None, Retry | None]:
    """A technical stop applies to this exact base only, never as evidence against an idea."""
    failures = session.execute(
        select(ProposalRecord, Experiment)
        .join(Experiment, Experiment.id == ProposalRecord.experiment_id)
        .where(
            ProposalRecord.run_id == run_id,
            ProposalRecord.type == draft.change.type,
            ProposalRecord.repeats_id.is_(None),
            Experiment.status == Outcome.IMPLEMENTATION_FAILED,
        )
        .order_by(ProposalRecord.number.desc())
    )
    previous = []
    for row, experiment in failures:
        if built_on(row) != base.experiment_id:
            continue
        if (key is None or key != row.fingerprint) and not _why_near(
            draft, config, base.config, row, base.config
        ):
            continue
        execution = notebook.execution(session, experiment)
        if execution == notebook.Execution.ALREADY_IMPLEMENTED and (
            key == row.fingerprint
            if key is not None
            else near_repeats.same_values(
                draft.change.model_dump()["description"], row.draft["change"]["description"]
            )
        ):
            return row, f"{execution} on the same base", None
        previous.append((row, experiment))
    if not previous:
        return None, None, None
    latest = previous[0][0]
    retry = draft.retry
    if retry is None or retry.proposal != _name(latest):
        return (
            latest,
            f"a new implementation strategy referencing {_name(latest)} is required",
            None,
        )
    # A fixed recipe has no engineer to act on a written strategy.
    if any(key is not None and row.fingerprint == key for row, _ in previous) and (
        isinstance(draft.change, (SettingsChange, DropColumns))
        or (
            isinstance(base.config, NeuralConfig)
            and not neural_changes.needs_code(draft.change, base.config)
        )
    ):
        return latest, "the identical settings would run the same fixed implementation", None
    recorded = [
        text for row, experiment in previous for text in _recorded_methods(session, row, experiment)
    ]
    if not near_repeats.new_method(retry.replacement, recorded):
        return latest, "the replacement must describe a different implementation strategy", None
    return None, None, retry


def _recorded_methods(session: Session, row: ProposalRecord, experiment: Experiment) -> list[str]:
    """What the records say was tried and how it failed. What the proposer says of it does not
    count: a made-up failure would make any method look new.
    """
    builds = session.scalars(
        select(Build)
        .join(Attempt, Attempt.id == Build.attempt_id)
        .join(LogicalJob, LogicalJob.id == Attempt.logical_job_id)
        .where(LogicalJob.experiment_id == experiment.id)
    )
    found = [experiment.status_reason]
    for build in builds:
        added = (
            line[1:]
            for line in build.diff.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
        found += [build.summary, build.problem, "\n".join(added)]
    change = row.draft["change"]
    found += [change.get("description"), (row.draft.get("retry") or {}).get("replacement")]
    return [text for text in found if text]


def _find_repeated(
    session: Session, run_id: UUID, key: str, again: Collection[UUID]
) -> ProposalRecord | None:
    """The first proposal with the fingerprint that was let through and was tested, or may be. Those
    whose experiments are in ``again`` are open once more.
    """
    for row, _ in session.execute(_standing(run_id).where(ProposalRecord.fingerprint == key)):
        if row.experiment_id not in again:
            return row
    return None


def _find_nearly_repeated(
    session: Session,
    run_id: UUID,
    draft: Draft,
    config: AnyConfig,
    parent: Parent,
    again: Collection[UUID],
) -> tuple[ProposalRecord | None, str | None]:
    """The first such proposal that the draft nearly repeats, and why it counts as the same."""
    in_words = isinstance(draft.change, OtherChange | NeuralOtherChange)
    same_type = _standing(run_id).where(ProposalRecord.type == draft.change.type)
    for row, status in session.execute(same_type):
        if row.experiment_id in again:
            continue
        same_champion = built_on(row) == parent.experiment_id
        if not (same_champion or (in_words and status == Outcome.ACCEPTED)):
            continue
        if why := _why_near(draft, config, parent.config, row, parent.config):
            return row, why
    return None, None


def _why_near(
    draft: Draft,
    after: AnyConfig,
    before: AnyConfig,
    row: ProposalRecord,
    row_before: AnyConfig,
) -> str | None:
    """Why the draft nearly repeats ``row``, which is of its type, or None. Each leads from its own
    ``before`` to its own configuration. Those are the same if both change one champion.
    """
    change, row_after = draft.change, read_config(row.config)
    if isinstance(after, NeuralConfig):
        assert isinstance(row_after, NeuralConfig)
        earlier = NeuralDraft.model_validate(row.draft).change
        if before == row_before or isinstance(change, NeuralOtherChange):
            return neural_changes.why_near(change, after, earlier, row_after)
        return near_repeats.why_close(_changed(after, before), _changed(row_after, row_before))
    if isinstance(change, OtherChange):
        earlier_words = OtherChange.model_validate(row.draft["change"])
        return near_repeats.why_words(
            (change.description, change.columns),
            (earlier_words.description, earlier_words.columns),
        )
    assert isinstance(before, Config)
    assert isinstance(row_after, Config) and isinstance(row_before, Config)
    if isinstance(change, FeatureChange):
        return near_repeats.why_features(_made(after, before), _made(row_after, row_before))
    if isinstance(change, SettingsChange):
        return near_repeats.why_settings(
            (after.preset, after.time_limit_s), (row_after.preset, row_after.time_limit_s)
        )
    return None


# The dataset's notebook.


@dataclass(frozen=True)
class _Known:
    """A proposal on the same data, of any campaign."""

    record: ProposalRecord
    run: Run
    # The configuration that it changed.
    before: AnyConfig
    status: IdeaStatus
    # None if it never became an experiment.
    past: PastTry | None


@dataclass(frozen=True)
class Match:
    """A known proposal that a new one is close to."""

    known: _Known
    similarity: float
    # Whether it is the same idea, exactly or nearly, and not only close to it.
    repeats: bool
    # Why it counts as the same. None if it is the same change, or only close.
    why: str | None


def _known(session: Session, run: Run, *, until: datetime | None = None) -> list[_Known]:
    """All but the refused ones, which repeat another, and the leakage audit's, in round 0."""
    runs = {one.id: one for one in campaigns.runs_on_the_data(session, run, until=until)}
    tried = {past.record.id: past for past in campaigns.tries(session, run, until=until)}
    rows = session.scalars(
        select(ProposalRecord).where(
            ProposalRecord.run_id.in_(runs),
            ProposalRecord.round >= 1,
            ProposalRecord.repeats_id.is_(None),
        )
    ).all()
    order = {run_id: number for number, run_id in enumerate(runs)}
    configs: dict[UUID, AnyConfig] = {}
    found = []
    for row in sorted(rows, key=lambda row: (order[row.run_id], row.number)):
        base = built_on(row)
        if base not in configs:
            configs[base] = config_of(session, runs[row.run_id], base)
        past = tried.get(row.id)
        status: IdeaStatus = "untested" if past is None else past.judged.status
        found.append(_Known(row, runs[row.run_id], configs[base], status, past))
    return found


def _matches(
    draft: Draft, after: AnyConfig, before: AnyConfig, known: Sequence[_Known], close_at: float
) -> list[Match]:
    """The known proposals that the draft repeats or is close to, the most similar first."""
    alike = [one for one in known if one.record.type == draft.change.type]
    in_words = isinstance(draft.change, OtherChange | NeuralOtherChange)
    change = _changed(after, before)
    scores = near_repeats.similarities(
        _in_words(draft.change.model_dump(mode="json")),
        [_in_words(one.record.draft["change"]) for one in alike],
    )
    found = []
    for one, similarity in zip(alike, scores, strict=True):
        theirs = _changed(read_config(one.record.config), one.before)
        if not in_words and _canonical(theirs) == _canonical(change):
            found.append(Match(one, 1.0, True, None))
        elif why := _why_near(draft, after, before, one.record, one.before):
            found.append(Match(one, similarity, True, why))
        elif (
            similarity >= close_at
            if in_words
            else near_repeats.same_but_for_numbers(change, theirs)
        ):
            found.append(Match(one, similarity, False, None))
    # Of equals the latest first, as the sort keeps their order.
    return sorted(reversed(found), key=lambda match: (not match.repeats, -match.similarity))


def _in_words(change: Mapping[str, Any]) -> str:
    if change["type"] == "other":
        return str(change["description"])
    return " ".join(re.findall(r"[\w.-]+", _canonical({**change, "type": None})))


def _refuted_before(matches: Sequence[Match], run_id: UUID) -> Match | None:
    """The refuted idea of another campaign that is repeated, if any. An exact repeat comes first,
    as it says more.
    """
    found = [
        one
        for one in matches
        if one.repeats and one.known.status == "refuted" and one.known.run.id != run_id
    ]
    return min(found, key=lambda one: one.why is not None, default=None)


def compare(
    session: Session, run: Run, draft: Draft, rules: AnyRules, close_at: float, until: datetime
) -> tuple[list[Match], bool]:
    """What a draft is close to in the notebook of the run's dataset, and whether it would be
    refused. Writes nothing: for a replay of a campaign. ``until`` leaves out the runs that began
    later.
    """
    base = base_of(draft, load_parent(session, run), rules)
    config = apply(draft, base, rules)
    matches = _matches(draft, config, base.config, _known(session, run, until=until), close_at)
    return matches, any(one.repeats and one.known.status == "refuted" for one in matches)


def _note_matches(session: Session, row: ProposalRecord, matches: Sequence[Match]) -> None:
    told = [
        f"{name_for(session, one.known.record, row.run_id)} (similarity {one.similarity:g}, "
        f"{one.known.status})"
        for one in matches
    ]
    what = f"is close to {', '.join(told)}" if told else "is close to no earlier proposal"
    notebook.record(
        session,
        row.parent_id,
        notebook.EntryKind.RESULT,
        DUPLICATES,
        f"{_name(row)} {what} on this dataset",
        details={
            "proposal": _name(row),
            "flagged": bool(matches),
            "matches": [
                {
                    "run": str(one.known.run.id),
                    "proposal": _name(one.known.record),
                    "similarity": one.similarity,
                    "idea_status": one.known.status,
                }
                for one in matches
            ],
        },
    )


def _note_prediction(session: Session, row: ProposalRecord) -> None:
    """What it predicts, where its refusal would be too: it has no experiment yet. ``slices`` says
    later what became of it.
    """
    name, direction = row.draft.get("slice"), row.draft.get("direction")
    if name is None or direction is None:
        return
    cites = row.draft.get("cites", [])
    because = f". It goes by {', '.join(cites)}" if cites else ""
    notebook.record(
        session,
        row.parent_id,
        notebook.EntryKind.HYPOTHESIS,
        PREDICT,
        f"{_name(row)} predicts that {name} goes {direction}{because}",
        details={
            "proposal": _name(row),
            "slice": name,
            "direction": direction,
            "cites": cites,
        },
    )


def close_matches(session: Session, run_id: UUID) -> dict[str, list[dict[str, Any]]]:
    """For the lead, by proposal ID: what each of the run's proposals is close to."""
    entries = session.scalars(
        select(NotebookEntry.details)
        .join(Experiment, Experiment.id == NotebookEntry.experiment_id)
        .where(Experiment.run_id == run_id, NotebookEntry.step == DUPLICATES)
    )
    return {
        details["proposal"]: [{**match, "run": match["run"][:8]} for match in details["matches"]]
        for details in entries
        if details["flagged"]
    }


def let_through(session: Session, run_id: UUID) -> dict[str, dict[str, Any]]:
    """The run's proposals that repeat what an earlier campaign refuted and that say what is
    different, by proposal ID: that earlier idea and its result, for the lead.
    """
    entries = session.scalars(
        select(NotebookEntry.details)
        .join(Experiment, Experiment.id == NotebookEntry.experiment_id)
        .where(
            Experiment.run_id == run_id,
            NotebookEntry.step == "propose",
            NotebookEntry.details.has_key("let_through"),
        )
    )
    return {details["let_through"]: details["earlier_campaign"] for details in entries}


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


def ideas(session: Session, run_id: UUID, again: Collection[UUID] = ()) -> list[Idea]:
    """The run's ideas that were tried or are queued, oldest first: for the proposer.

    Refused proposals are left out, as they repeat one of these, and so are ideas that were never
    tested for technical reasons. So is what was never picked while an earlier champion stood: the
    lead does not get it any more, so it may be proposed again. What the leakage audit dropped, in
    round 0, was the user's decision and no idea to test. Nor are those that are open ``again``.
    """
    champion = load_parent(session, session.get_one(Run, run_id)).experiment_id
    found = []
    for row, status in session.execute(_standing(run_id).where(ProposalRecord.round >= 1)):
        if row.experiment_id in again:
            continue
        current = row.parent_id == champion
        if status is None and not current:
            continue
        outcome = notebook.MEANING[status or Outcome.PENDING]
        # A live try has a score, though no rule has judged it.
        tried = status in (Outcome.ACCEPTED, Outcome.REJECTED, Outcome.EVALUATED)
        old = not current and status != Outcome.ACCEPTED
        found.append(Idea(_name(row), row.draft["change"], outcome, not tried, old))
    return found


def refuted_before(session: Session, run: Run, *, until: datetime | None = None) -> list[PastTry]:
    """What other campaigns on the data refuted and a new proposal may not simply repeat."""
    past = campaigns.tries(session, run, until=until)
    return [one for one in past if one.run.id != run.id and one.refuted]


def reopened(session: Session, run: Run) -> frozenset[UUID]:
    """The experiments of this run that lost, but not because of their ideas."""
    return frozenset(
        past.experiment.id
        for past in campaigns.tries(session, run)
        if past.run.id == run.id and past.judged.status == "confounded"
    )


def _earlier_result(session: Session, past: PastTry) -> dict[str, Any]:
    """An earlier campaign's try for the notebook: where to find it, and how it ended."""
    [found] = [
        entry
        for entry in notebook.compact_view(session, past.run.id)
        if entry.experiment == past.experiment.number
    ]
    return {
        "run_id": str(past.run.id),
        "run_key": past.run.run_key,
        "proposal": _name(past.record),
        "result": found.reason or notebook.MEANING[past.experiment.status],
    }


def _note_let_through(
    session: Session, row: ProposalRecord, past: PastTry, why: str | None, different: str | None
) -> None:
    """Say in the notebook which dropped idea this one repeats, and what it says is different."""
    result = _earlier_result(session, past)
    how = "repeats" if why is None else "nearly repeats"
    because = "" if why is None else f", as {why}"
    notebook.record(
        session,
        row.parent_id,
        notebook.EntryKind.DECISION,
        "propose",
        f"Let {_name(row)} through, though it {how} {past.said}{because}. That one ended so: "
        f"{result['result'].rstrip('.')}. What {_name(row)} says is different: {different}",
        details={
            "let_through": _name(row),
            "nearly_because": why,
            "different": different,
            "round": row.round,
            "earlier_campaign": result,
        },
    )


def _note_refusal(
    session: Session,
    row: ProposalRecord,
    repeated: ProposalRecord,
    why: str | None,
    past: PastTry | None,
) -> None:
    """Put the refusal in the notebook. It has no status: nothing was tested. ``why`` says why a
    near-repeat counts as one. ``past`` is set if an earlier campaign dropped the idea.
    """
    status = Outcome.PENDING
    reason = None
    if repeated.experiment_id is not None:
        experiment = session.get_one(Experiment, repeated.experiment_id)
        status, reason = experiment.status, experiment.status_reason
    counted = refusals(session, row.run_id, row.round)
    name = name_for(session, repeated, row.run_id)
    came_of_it = notebook.meaning(status, reason)
    earlier = None
    if past is not None:
        earlier = _earlier_result(session, past)
        came_of_it = f"{came_of_it}. {earlier['result'].rstrip('.')}"
    if why is None:
        what = f"it repeats {name} ({came_of_it})"
    else:
        what = (
            f"it nearly repeats {name} ({came_of_it}), as {why}. "
            f"The hypothesis of {name}: {repeated.hypothesis.rstrip('.')}"
        )
    if past is not None:
        what += ". It does not say what is different this time"
    notebook.record(
        session,
        row.parent_id,
        notebook.EntryKind.DECISION,
        "propose",
        f"Refused {_name(row)} without evaluating it: {what}. Its hypothesis: {row.hypothesis}",
        details={
            "proposal": _name(row),
            "repeats": name,
            "nearly_because": why,
            "type": row.type,
            "round": row.round,
            "refusals": {"in_a_row": counted.in_a_row, "total": counted.total},
            **({} if earlier is None else {"earlier_campaign": earlier}),
        },
    )


def _name(row: ProposalRecord) -> str:
    return f"P{row.number}"


def name_for(session: Session, row: ProposalRecord, run_id: UUID) -> str:
    """The proposal's name in the run: P1, or P1 of campaign 2f8aa671 if it is of another one."""
    if row.run_id == run_id:
        return _name(row)
    other = session.get_one(Run, row.run_id)
    return f"{_name(row)} of campaign {campaigns.campaign_name(other)}"
