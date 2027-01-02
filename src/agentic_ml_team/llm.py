"""Calls to an LLM. Each call's cost is charged to its run before its reply is used.

Replies must fit a schema. One that does not is asked for again, twice at most, and then the
run fails. This is the same for every provider.

A reply that is cut off at the limit on its length is not used either, unless the caller can say
which part of it can be (``partial``).
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TypeVar
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage
from pydantic import BaseModel, SecretStr, ValidationError
from sqlalchemy import Engine

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.models import Price, Provider, find_price
from agentic_ml_team.providers import MAX_TOKENS, Chat, Claude, LlmError, OpenAi, require_openai_key
from agentic_ml_team.records import describe_error, now
from agentic_ml_team.spend import record_llm_cost
from agentic_ml_team.store import PARTLY_USED, LlmCall

T = TypeVar("T", bound=BaseModel)

ATTEMPTS = 3


class InvalidOutput(MlteamError):
    """A node's replies did not fit its schema, after every retry."""


@dataclass(frozen=True)
class LlmAccess:
    """The keys and prices from the settings."""

    anthropic_key: SecretStr | None = None
    openai_key: SecretStr | None = None
    prices: Mapping[str, Price] = field(default_factory=dict)

    @property
    def secrets(self) -> tuple[str, ...]:
        """The keys, to keep them out of the records."""
        keys = (self.anthropic_key, self.openai_key)
        return tuple(key.get_secret_value() for key in keys if key is not None)

    def check(self, model: str, *, key: bool = True) -> None:
        """Refuse a model that has no price or, with ``key``, no key."""
        name, _ = find_price(model, self.prices)
        # Without an Anthropic key, the client may still find an `ant auth login` sign-in.
        if key and name.provider == Provider.OPENAI:
            require_openai_key(self.openai_key)

    def connect(
        self, model: str, schema: type[BaseModel], max_tokens: int = MAX_TOKENS
    ) -> tuple[Chat, Price]:
        name, price = find_price(model, self.prices)
        if name.provider == Provider.OPENAI:
            return OpenAi(name.model, self.openai_key, schema, max_tokens), price
        return Claude(name.model, self.anthropic_key, schema, max_tokens), price


def reasoning(content: object) -> str | None:
    """What a reply has of the model's reasoning, for the records. The providers name it
    differently, and most replies have none.
    """
    parts: list[str] = []
    for block in content if isinstance(content, list) else ():
        if not isinstance(block, dict):
            continue
        if block.get("type") == "redacted_thinking":
            parts.append("[The provider withheld a part.]")
            continue
        summary = block.get("summary")  # OpenAI: a list of texts.
        for found in (
            block.get("thinking"),
            block.get("reasoning"),
            *(
                p.get("text")
                for p in (summary if isinstance(summary, list) else ())
                if isinstance(p, dict)
            ),
        ):
            if isinstance(found, str) and found.strip():
                parts.append(found)
    return "\n\n".join(parts) or None


class Llm:
    def __init__(
        self,
        engine: Engine,
        access: LlmAccess,
        before_call: Callable[[], None],
        save: Callable[[LlmCall], None] = lambda _: None,
        charge: Callable[[UUID, Decimal], None] | None = None,
    ) -> None:
        """``before_call`` runs before every call, to stop at a spend cap. ``save`` keeps a record
        of each call: it gets the call when it is sent, and again each time more is known.
        ``charge`` gets the cost of each call. Without one, it goes on the run's books.
        """
        self._access = access
        self._before_call = before_call
        self._save = save
        self._record_cost = charge or (lambda run_id, usd: record_llm_cost(engine, run_id, usd))

    def ask(
        self,
        run_id: UUID,
        node: str,
        model: str,
        prompt: str,
        schema: type[T],
        check: Callable[[T], None] = lambda _: None,
        *,
        max_tokens: int = MAX_TOKENS,
        partial: Callable[[str], T | None] = lambda _: None,
        attempts: int = ATTEMPTS,
    ) -> T:
        """Ask for a reply that fits the schema and passes ``check``, which raises ValueError.

        ``partial`` gets the text of a reply that was cut off at ``max_tokens``. It returns what
        can be used of it, already checked, or None to ask again. ``attempts`` is how often it is
        asked at most.
        """
        chat, price = self._access.connect(model, schema, max_tokens)
        problem = ""
        for number in range(1, attempts + 1):
            last_error: ValueError | None = None
            self._before_call()
            request = prompt
            if problem:
                request += f"\n\nYour previous reply was not accepted: {problem}"
            call = LlmCall(
                id=uuid4(),
                run_id=run_id,
                agent=node,
                model=model,
                number=number,
                prompt=request,
                reply_schema=schema.model_json_schema(),
                started_at=now(),
            )
            self._save(call)
            try:
                reply = chat.send(request)
                # Without text, a reply may still say something, such as why it is a refusal.
                call.reply = str(reply.text) or json.dumps(reply.content)
                call.reasoning = reasoning(reply.content)
                if usage := reply.usage_metadata:
                    call.input_tokens = usage["input_tokens"]
                    call.output_tokens = usage["output_tokens"]
                call.cost_usd = self._charge(run_id, chat, price, reply)
            except BaseException as error:
                call.error = describe_error(error)
                raise
            finally:
                call.ended_at = now()
                self._save(call)
            try:
                problem = chat.problem(reply)
                if not problem:
                    result = schema.model_validate_json(reply.text)
                    check(result)
                    return result
                if chat.cut_off(reply) and (kept := partial(str(reply.text))) is not None:
                    call.problem = f"{PARTLY_USED}: {problem}"
                    self._save(call)
                    return kept
            except ValidationError as error:
                problem = "; ".join(
                    f"{'.'.join(map(str, e['loc'])) or 'reply'}: {e['msg']}" for e in error.errors()
                )
            except ValueError as error:
                last_error = error
                problem = str(error)
            call.problem = problem
            self._save(call)
        tries = "1 try" if attempts == 1 else f"{attempts} tries"
        raise InvalidOutput(f"the {node} gave no valid reply in {tries}: {problem}") from last_error

    def _charge(self, run_id: UUID, chat: Chat, price: Price, reply: AIMessage) -> Decimal:
        usage = reply.usage_metadata
        if usage is None:
            raise LlmError(f"{chat.label} did not report the call's tokens, so it has no cost")
        cache_writes = usage.get("input_token_details", {}).get("cache_creation") or 0
        cost = price.cost(usage["input_tokens"], usage["output_tokens"], cache_writes)
        self._record_cost(run_id, cost)
        return cost
