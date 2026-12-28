"""The LLM providers. Each sends a prompt with a reply schema and returns the reply.

What every provider must do is in ADR 0010. ``llm`` counts the cost, checks the reply against
the schema and asks again, the same way for all of them.
"""

from typing import Any, Protocol

import anthropic
import openai
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from agentic_ml_team.errors import MlteamError

MAX_TOKENS = 16_000
TIMEOUT_S = 600


class LlmError(MlteamError):
    """The provider could not be reached or refused the request. The run can be resumed."""


class Chat(Protocol):
    """One model, asked for replies that fit one schema."""

    label: str

    def cut_off(self, reply: AIMessage) -> bool:
        """Whether the reply stopped at the limit on output tokens."""

    def send(self, prompt: str) -> AIMessage:
        """Raises LlmError, without the key in its message."""

    def problem(self, reply: AIMessage) -> str:
        """Why the provider ended the reply early, or nothing if it is complete."""


class Claude:
    label = "Claude"

    def __init__(
        self,
        model: str,
        key: SecretStr | None,
        schema: type[BaseModel],
        max_tokens: int = MAX_TOKENS,
    ) -> None:
        self._max_tokens = max_tokens
        self._chat = ChatAnthropic(
            model=model,
            max_tokens=max_tokens,
            timeout=TIMEOUT_S,
            stop=None,
            # Unset, the client finds an `ant auth login` sign-in itself.
            api_key=key or SecretStr(""),
        ).bind(
            output_config={
                "format": {"type": "json_schema", "schema": anthropic.transform_schema(schema)}
            }
        )

    def send(self, prompt: str) -> AIMessage:
        try:
            return _message(self._chat.invoke([HumanMessage(prompt)]))
        except TypeError as error:
            # What the SDK raises, before sending anything, when it finds no key or sign-in.
            # langchain-anthropic raises its own TypeError from it, with other wording.
            if "Could not resolve authentication method" not in str(error.__cause__ or error):
                raise
            raise LlmError(
                "ANTHROPIC_API_KEY is not set, and a Claude model is chosen. Set it in .env, "
                "sign in with: ant auth login, or choose OpenAI models in MLTEAM_DETECT_MODEL "
                "and MLTEAM_BASELINE_MODEL"
            ) from None
        except anthropic.AuthenticationError as error:
            raise LlmError(
                "Claude refused the credentials. Set ANTHROPIC_API_KEY in .env, "
                "or sign in with: ant auth login"
            ) from error
        except anthropic.APIError as error:
            raise LlmError(f"could not get a reply from Claude: {error}") from error

    def cut_off(self, reply: AIMessage) -> bool:
        return bool(reply.response_metadata.get("stop_reason") == "max_tokens")

    def problem(self, reply: AIMessage) -> str:
        if reply.response_metadata.get("stop_reason") == "refusal":
            return "Claude declined to answer"
        if self.cut_off(reply):
            return f"the reply was cut off at {self._max_tokens} tokens"
        return ""


class OpenAi:
    label = "OpenAI"

    def __init__(
        self,
        model: str,
        key: SecretStr | None,
        schema: type[BaseModel],
        max_tokens: int = MAX_TOKENS,
    ) -> None:
        require_openai_key(key)
        self._max_tokens = max_tokens
        # The SDK's public way to turn a Pydantic model into the schema that strict mode accepts.
        strict = openai.pydantic_function_tool(schema)["function"]["parameters"]
        self._chat = ChatOpenAI(
            model=model,
            max_completion_tokens=max_tokens,
            timeout=TIMEOUT_S,
            api_key=key,
            use_responses_api=True,
            store=False,
            # Otherwise the OpenAI project's settings could choose a tier that costs more than
            # the configured price.
            service_tier="default",
        ).bind(
            text={
                "format": {
                    "type": "json_schema",
                    "name": schema.__name__,
                    "schema": strict,
                    "strict": True,
                }
            }
        )

    def send(self, prompt: str) -> AIMessage:
        try:
            return _message(self._chat.invoke([HumanMessage(prompt)]))
        except (openai.AuthenticationError, openai.PermissionDeniedError):
            # OpenAI's own message repeats part of the key, so it is left out.
            raise LlmError(
                "OpenAI refused the key, or the key may not use this model. "
                "Check OPENAI_API_KEY in .env"
            ) from None
        except (openai.APIError, ValueError) as error:
            # langchain-openai raises ValueError when OpenAI reports that the reply failed.
            raise LlmError(f"could not get a reply from OpenAI: {error}") from error

    def cut_off(self, reply: AIMessage) -> bool:
        details = reply.response_metadata.get("incomplete_details") or {}
        return bool(details.get("reason") == "max_output_tokens")

    def problem(self, reply: AIMessage) -> str:
        blocks = reply.content if isinstance(reply.content, list) else []
        if any(isinstance(block, dict) and block.get("type") == "refusal" for block in blocks):
            return "OpenAI declined to answer"
        if reply.response_metadata.get("status") == "completed":
            return ""
        if self.cut_off(reply):
            return f"the reply was cut off at {self._max_tokens} tokens"
        details = reply.response_metadata.get("incomplete_details") or {}
        return f"OpenAI did not finish the reply ({details.get('reason', 'no reason given')})"


def require_openai_key(key: SecretStr | None) -> None:
    if key is None or not key.get_secret_value().strip():
        raise LlmError("OPENAI_API_KEY is not set, and an OpenAI model is chosen. Set it in .env")


def _message(reply: Any) -> AIMessage:
    assert isinstance(reply, AIMessage)
    return reply
