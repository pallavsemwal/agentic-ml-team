"""Model names and prices. A model is named ``provider:model``; without a provider it is Claude.

A model's spend counts towards the caps only if its price is known, so one without a price is
refused. Claude's prices are built in; ``MLTEAM_MODEL_PRICES`` adds others or replaces them.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_ml_team.errors import MlteamError


class Provider(StrEnum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"


@dataclass(frozen=True)
class ModelName:
    provider: Provider
    model: str

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


def parse_model(name: str) -> ModelName:
    """Read ``provider:model``, or a bare Claude model name."""
    provider, colon, model = name.strip().partition(":")
    if not colon:
        provider, model = Provider.ANTHROPIC, provider
    if provider not in list(Provider):
        raise ValueError(
            f"unknown provider {provider!r} in model {name!r}; choose from {', '.join(Provider)}"
        )
    if not model:
        raise ValueError(f"no model named in {name!r}")
    return ModelName(Provider(provider), model)


Rate = Annotated[Decimal, Field(gt=0)]


class Price(BaseModel):
    """US dollars per million tokens."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input: Rate
    output: Rate
    # Input tokens written to the provider's prompt cache. Unset, they cost the input price.
    cache_write: Rate | None = None
    # Some models cost more, for the whole call, when the prompt is longer than this.
    long_prompt_tokens: int | None = Field(default=None, gt=0)
    long_input: Rate | None = None
    long_output: Rate | None = None
    long_cache_write: Rate | None = None

    @model_validator(mode="after")
    def _long_prices_are_complete(self) -> Self:
        needed = [self.long_prompt_tokens, self.long_input, self.long_output]
        if self.cache_write is not None or self.long_cache_write is not None:
            needed.append(self.long_cache_write)
        given = [value is not None for value in needed]
        if any(given) and not all(given):
            raise ValueError("long-prompt prices are incomplete")
        return self

    def cost(self, input_tokens: int, output_tokens: int, cache_write_tokens: int = 0) -> Decimal:
        """What a call cost. ``input_tokens`` includes the ones written to the cache."""
        rates = (self.input, self.output, self.cache_write)
        if self.long_prompt_tokens is not None and input_tokens > self.long_prompt_tokens:
            assert self.long_input is not None and self.long_output is not None
            rates = (self.long_input, self.long_output, self.long_cache_write)
        input_rate, output_rate, write_rate = rates
        total = (
            (input_tokens - cache_write_tokens) * input_rate
            + cache_write_tokens * (write_rate or input_rate)
            + output_tokens * output_rate
        )
        return (total / 1_000_000).quantize(Decimal("0.000001"))


# Only Claude's: the user adds the prices of the OpenAI models they use.
BUILT_IN_PRICES = {
    ModelName(Provider.ANTHROPIC, name): price
    for name, price in {
        "claude-fable-5-2": Price(input=Decimal(8), output=Decimal(40)),
        "claude-opus-5-5": Price(input=Decimal(4), output=Decimal(20)),
        "claude-sonnet-5-5": Price(input=Decimal(2), output=Decimal(10)),
        "claude-haiku-5-5": Price(
            input=Decimal("0.10"),
            output=Decimal("0.50"),
            long_prompt_tokens=100_000,
            long_input=Decimal("0.50"),
            long_output=Decimal("2.50"),
        ),
    }.items()
}


def find_price(name: str, configured: Mapping[str, Price]) -> tuple[ModelName, Price]:
    """The model a setting names and its price. Refuses a model whose spend cannot be counted."""
    try:
        model = parse_model(name)
    except ValueError as error:
        raise MlteamError(str(error)) from None
    prices = BUILT_IN_PRICES | {parse_model(key): price for key, price in configured.items()}
    price = prices.get(model)
    if price is None:
        raise MlteamError(
            f"unknown model {name}: without a price, its spend cannot count towards the caps. "
            f'Add "{model}" to MLTEAM_MODEL_PRICES in .env (.env.example shows how), '
            f"or choose from {', '.join(map(str, prices))}"
        )
    if model.provider == Provider.OPENAI and price.cache_write is None:
        # OpenAI caches prompts by itself, and some models charge more for that than for input.
        raise MlteamError(
            f'the price of {model} has no "cache_write". Add it in MLTEAM_MODEL_PRICES; if '
            "OpenAI lists no cache write price for the model, repeat the input price"
        )
    return model, price
