"""What a proposal may change about how an embedding model is trained, and what that leads to.

Each change is of one kind: the loss, the negatives, the schedule or the number of epochs, or else
one in words. There is none for the start model: only one is in the model cache (``model_cache``).

A ``NeuralConfig`` is the whole recipe. All but ``other`` of it is in the ``settings.json`` that
``train.py`` reads. mlteam's own ``train.py`` obeys only what ``NeuralSettings`` has. So a change of
those numbers needs no new code, and any other needs an agent to write it (``needs_code``).
"""

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import Field, ValidationError

from agentic_ml_team import near_repeats
from agentic_ml_team.neural import NeuralSettings
from agentic_ml_team.replies import Text, any_of
from agentic_ml_team.spec import Strict

Loss = Literal[
    "contrastive", "symmetric_contrastive", "multi_positive_contrastive", "triplet_margin"
]
Negatives = Literal["in_batch", "random", "bm25", "start_model", "current_model"]
Shape = Literal["linear", "cosine", "constant"]

LOSSES: dict[Loss, str] = {
    "contrastive": "each question against the passages of its batch, one of them right; the "
    "baseline's",
    "symmetric_contrastive": "the same, and each passage against the questions too",
    "multi_positive_contrastive": "every relevant passage of a question is a target at once",
    "triplet_margin": "a relevant passage must beat a negative by margin; needs margin",
}
NEGATIVES: dict[Negatives, str] = {
    "in_batch": "only the other questions' passages in the batch; the baseline's. per_query is 0",
    "random": "passages drawn from the whole corpus",
    "bm25": "passages that share words with the question and are not marked relevant",
    "start_model": "passages that the untrained model ranks high and that are not marked relevant",
    "current_model": "the same with the model being trained, mined again at each epoch",
}
# More would leave no room for questions in a batch that fits the GPU.
MOST_NEGATIVES = 16


class LossChange(Strict):
    """Another loss, or another temperature or margin for it. None leaves one as it is."""

    type: Literal["loss"]
    loss: Loss
    temperature: float | None
    margin: float | None


class NegativesChange(Strict):
    """Where a question's wrong passages come from, and how many it gets besides the batch's."""

    type: Literal["negatives"]
    source: Negatives
    per_query: int


class ScheduleChange(Strict):
    """How the optimizer moves. None leaves one as it is."""

    type: Literal["schedule"]
    learning_rate: float | None
    warmup_share: float | None
    weight_decay: float | None
    batch: int | None
    shape: Shape | None


class EpochsChange(Strict):
    type: Literal["epochs"]
    epochs: int


class NeuralOtherChange(Strict):
    """Any change the others cannot express. Only its words say whether it is a near-repeat."""

    type: Literal["other"]
    description: Text


NeuralChange = Annotated[
    LossChange | NegativesChange | ScheduleChange | EpochsChange | NeuralOtherChange,
    Field(discriminator="type", json_schema_extra=any_of),
]


class NeuralConfig(NeuralSettings):
    """An embedding experiment's recipe: all that proposals have set, up to it."""

    task: Literal["retrieval"] = "retrieval"
    loss: Loss = "contrastive"
    margin: float | None = Field(default=None, gt=0, le=2)
    negatives: Negatives = "in_batch"
    negatives_per_query: int = Field(default=0, ge=0, le=MOST_NEGATIVES)
    shape: Shape = "linear"
    # Accepted changes that are known only in words.
    other: list[str] = Field(default_factory=list)

    @property
    def settings(self) -> dict[str, Any]:
        """What ``settings.json`` has, but for the seed."""
        return self.model_dump(exclude={"task", "other"})


# What mlteam's own ``train.py`` does not obey, so an agent must write code for it.
_OF_CODE = ("loss", "margin", "negatives", "negatives_per_query", "shape")
# Of these, the ones that code which reads them obeys at any value.
NUMBERS = ("margin", "negatives_per_query")


def is_neural(config: Mapping[str, Any]) -> bool:
    """Whether a stored configuration is that of an embedding experiment."""
    return config.get("task") == "retrieval"


def apply(change: NeuralChange, before: NeuralConfig) -> NeuralConfig:
    """The recipe after the change. Raises ValueError if the change is not possible."""
    given: dict[str, Any]
    match change:
        case LossChange():
            if (change.loss == "triplet_margin") != (change.margin is not None):
                raise ValueError("triplet_margin needs margin, and no other loss takes it")
            given = {"loss": change.loss, "margin": change.margin}
            if change.temperature is not None:
                if change.loss == "triplet_margin":
                    raise ValueError("triplet_margin takes no temperature")
                given["temperature"] = change.temperature
        case NegativesChange():
            if (change.source == "in_batch") != (change.per_query == 0):
                raise ValueError("per_query must be 0 for in_batch, and at least 1 for any other")
            given = {"negatives": change.source, "negatives_per_query": change.per_query}
        case ScheduleChange():
            given = change.model_dump(exclude={"type"}, exclude_none=True)
        case EpochsChange():
            given = {"epochs": change.epochs}
        case NeuralOtherChange():
            given = {"other": [*before.other, change.description]}
    try:
        return NeuralConfig.model_validate(before.model_dump() | given)
    except ValidationError as error:
        said = (f"{e['loc'][0] if e['loc'] else 'change'}: {e['msg']}" for e in error.errors())
        raise ValueError("; ".join(said)) from None


def needs_code(change: NeuralChange, before: NeuralConfig) -> bool:
    """Whether an agent must write code for the change, or new settings are enough."""
    if isinstance(change, NeuralOtherChange):
        return True
    after = apply(change, before)
    return any(getattr(after, name) != getattr(before, name) for name in _OF_CODE)


def must_read(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    """The settings that a change gave another value, and that do nothing unless ``train.py`` reads
    them: mlteam's own does not. One that went back to the baseline's value needs no code for it.
    """
    usual = NeuralConfig().settings
    return [name for name in _OF_CODE if after.get(name) not in (before.get(name), usual[name])]


def why_near(
    change: NeuralChange, after: NeuralConfig, earlier: NeuralChange, earlier_after: NeuralConfig
) -> str | None:
    """Why a change nearly repeats an earlier one of its kind, or None. ``after`` is what each leads
    to. Changes of numbers are compared only on one champion.
    """
    if isinstance(change, NeuralOtherChange) and isinstance(earlier, NeuralOtherChange):
        return near_repeats.why_words((change.description, []), (earlier.description, []))
    return near_repeats.why_close(after.settings, earlier_after.settings)
