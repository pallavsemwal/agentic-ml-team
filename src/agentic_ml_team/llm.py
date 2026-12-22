"""Calls to Claude. Each call's cost is charged to its run before its reply is used.

Replies must fit a schema. One that does not is asked for again, twice at most, and then the
run fails.
"""

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import TypeVar
from uuid import UUID

import anthropic
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, SecretStr, ValidationError
from sqlalchemy import Engine

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.spend import record_llm_cost

T = TypeVar("T", bound=BaseModel)

ATTEMPTS = 3
MAX_TOKENS = 16_000


class LlmError(MlteamError):
    """Claude could not be reached or refused the request. The run can be resumed."""


class InvalidOutput(MlteamError):
    """A node's replies did not fit its schema, after every retry."""


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: Decimal
    output: Decimal
    # Some models cost more for long prompts.
    long_prompt_tokens: int | None = None
    long_input: Decimal = Decimal(0)
    long_output: Decimal = Decimal(0)

    def cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        long = self.long_prompt_tokens is not None and input_tokens > self.long_prompt_tokens
        rates = (self.long_input, self.long_output) if long else (self.input, self.output)
        total = input_tokens * rates[0] + output_tokens * rates[1]
        return (total / 1_000_000).quantize(Decimal("0.000001"))


# Without a price, a model's spend could not count towards the caps, so it cannot be used.
PRICES = {
    "claude-fable-5-2": Price(Decimal(8), Decimal(40)),
    "claude-opus-5-5": Price(Decimal(4), Decimal(20)),
    "claude-sonnet-5-5": Price(Decimal(2), Decimal(10)),
    "claude-haiku-5-5": Price(
        Decimal("0.10"), Decimal("0.50"), 100_000, Decimal("0.50"), Decimal("2.50")
    ),
}


def check_model(model: str) -> None:
    if model not in PRICES:
        raise MlteamError(f"unknown model {model}; choose from {', '.join(PRICES)}")


class Llm:
    def __init__(
        self,
        engine: Engine,
        api_key: SecretStr | None,
        before_call: Callable[[], None],
    ) -> None:
        """``before_call`` runs before every call, to stop at a spend cap."""
        self._engine = engine
        self._api_key = api_key
        self._before_call = before_call

    def ask(
        self,
        run_id: UUID,
        node: str,
        model: str,
        prompt: str,
        schema: type[T],
        check: Callable[[T], None] = lambda _: None,
    ) -> T:
        """Ask for a reply that fits the schema and passes ``check``, which raises ValueError."""
        check_model(model)
        chat = ChatAnthropic(
            model=model,
            max_tokens=MAX_TOKENS,
            timeout=600,
            stop=None,
            # Unset, the client finds an `ant auth login` sign-in itself.
            api_key=self._api_key or SecretStr(""),
        ).bind(
            output_config={
                "format": {"type": "json_schema", "schema": anthropic.transform_schema(schema)}
            }
        )
        problem = ""
        for _ in range(ATTEMPTS):
            self._before_call()
            request = prompt
            if problem:
                request += f"\n\nYour previous reply was not accepted: {problem}"
            try:
                reply = chat.invoke([HumanMessage(request)])
            except anthropic.AuthenticationError as error:
                raise LlmError(
                    "Claude refused the credentials. Set ANTHROPIC_API_KEY in .env, "
                    "or sign in with: ant auth login"
                ) from error
            except anthropic.APIError as error:
                raise LlmError(f"could not get a reply from Claude: {error}") from error
            assert isinstance(reply, AIMessage)
            usage = reply.usage_metadata or {"input_tokens": 0, "output_tokens": 0}
            cost = PRICES[model].cost(usage["input_tokens"], usage["output_tokens"])
            record_llm_cost(self._engine, run_id, cost)
            try:
                problem = _problem(reply)
                if not problem:
                    result = schema.model_validate_json(reply.text)
                    check(result)
                    return result
            except ValidationError as error:
                problem = "; ".join(
                    f"{'.'.join(map(str, e['loc'])) or 'reply'}: {e['msg']}" for e in error.errors()
                )
            except ValueError as error:
                problem = str(error)
        raise InvalidOutput(f"the {node} gave no valid reply in {ATTEMPTS} tries: {problem}")


def _problem(reply: AIMessage) -> str:
    stop = reply.response_metadata.get("stop_reason")
    if stop == "refusal":
        return "Claude declined to answer"
    if stop == "max_tokens":
        return f"the reply was cut off at {MAX_TOKENS} tokens"
    return ""
