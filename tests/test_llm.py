"""Model names, prices and calls to each provider's fake server. No Postgres or Docker."""

import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from pydantic import SecretStr, ValidationError

from agentic_ml_team import llm, providers
from agentic_ml_team.config import ConfigError, load_settings
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.llm import InvalidOutput, Llm, LlmAccess
from agentic_ml_team.models import Price, find_price, parse_model
from agentic_ml_team.providers import LlmError
from agentic_ml_team.spec import BaselineResult
from agentic_ml_team.store import LlmCall
from fake_claude import FakeClaude, Reply
from fake_openai import FakeOpenAi, OpenAiReply

KEY = "sk-test-do-not-print"
PRICES = {"openai:gpt-test": Price(input=Decimal(1), output=Decimal(6), cache_write=Decimal(2))}
MODELS = {"claude": "claude-sonnet-5-5", "openai": "openai:gpt-test"}
GOOD = {"strategy": "most_frequent", "reason": "x"}


@pytest.fixture
def costs(monkeypatch: pytest.MonkeyPatch) -> list[Decimal]:
    """What each call was charged, in place of Postgres."""
    charged: list[Decimal] = []
    monkeypatch.setattr(llm, "record_llm_cost", lambda _engine, _run, usd: charged.append(usd))
    return charged


@pytest.fixture(params=["claude", "openai"])
def provider(
    request: pytest.FixtureRequest, claude: FakeClaude, openai_api: FakeOpenAi
) -> tuple[str, FakeClaude | FakeOpenAi]:
    server = claude if request.param == "claude" else openai_api
    return MODELS[request.param], server


def ask(model: str, prices: dict[str, Price] = PRICES) -> BaselineResult:
    def check(choice: BaselineResult) -> None:
        if choice.strategy == "mean":
            raise ValueError("accuracy needs a predicted class")

    access = LlmAccess(SecretStr("test-key"), SecretStr(KEY), prices)
    engine: Any = None
    return Llm(engine, access, lambda: None).ask(
        uuid4(), "baseline builder", model, "Choose.", BaselineResult, check
    )


BAD = [
    (Reply("not json"), "Invalid JSON"),
    (Reply({"strategy": "mode", "reason": "x"}), "strategy: Input should be"),
    (Reply({**GOOD, "extra": 1}), "extra: Extra inputs are not permitted"),
    (Reply({"strategy": "mean", "reason": "x"}), "accuracy needs a predicted class"),
    (Reply({"strategy": "most_frequent", "reason": " "}), "reason: Value error, must not be empty"),
    (Reply(GOOD, stop_reason="refusal"), "declined to answer"),
    (Reply(GOOD, stop_reason="max_tokens"), "cut off at 16000 tokens"),
]


@pytest.mark.parametrize(("bad", "reason"), BAD)
def test_every_provider_is_asked_again_twice_and_each_call_is_charged(
    provider: tuple[str, FakeClaude | FakeOpenAi], costs: list[Decimal], bad: Reply, reason: str
) -> None:
    model, server = provider
    server.script("baseline", bad, bad, Reply(GOOD))

    assert ask(model).strategy == "most_frequent"
    assert server.nodes() == ["baseline"] * 3
    assert len(costs) == 3
    first, second, third = (json.dumps(body) for _, body in server.requests)
    assert "not accepted" not in first
    assert "not accepted" in second and "not accepted" in third

    server.script("baseline", bad, bad, bad)
    with pytest.raises(InvalidOutput, match="baseline builder gave no valid reply in 3 tries") as e:
        ask(model)
    assert reason in str(e.value)
    assert server.nodes() == ["baseline"] * 6
    assert len(costs) == 6


@pytest.mark.parametrize("usable", [True, False])
def test_the_usable_part_of_a_cut_off_reply_is_used(
    provider: tuple[str, FakeClaude | FakeOpenAi], costs: list[Decimal], usable: bool
) -> None:
    model, server = provider
    server.script("baseline", Reply('{"strategy": "me', stop_reason="max_tokens"), Reply(GOOD))
    part = BaselineResult(strategy="median", reason="r")
    texts: list[str] = []

    def partial(text: str) -> BaselineResult | None:
        texts.append(text)
        return part if usable else None

    calls: dict[UUID, LlmCall] = {}
    engine: Any = None
    access = LlmAccess(SecretStr("test-key"), SecretStr(KEY), PRICES)
    result = Llm(engine, access, lambda: None, lambda call: calls.update({call.id: call})).ask(
        uuid4(), "a node", model, "Choose.", BaselineResult, max_tokens=1234, partial=partial
    )

    assert texts == ['{"strategy": "me']  # Not asked about the reply that was complete.
    assert (result is part) is usable
    asked = 1 if usable else 2
    assert len(costs) == len(server.requests) == asked
    for _, body in server.requests:
        assert body.get("max_tokens", body.get("max_output_tokens")) == 1234
    first = next(iter(calls.values()))
    assert "cut off at 1234 tokens" in (first.problem or "")
    assert first.partly_used is usable


def test_openai_request(openai_api: FakeOpenAi, costs: list[Decimal]) -> None:
    openai_api.script(
        "baseline",
        OpenAiReply(input_tokens=1_000_000, output_tokens=500_000, cache_write_tokens=400_000),
    )

    ask("openai:gpt-test")

    [(_, body)] = openai_api.requests
    assert openai_api.keys == [KEY]
    assert body["model"] == "gpt-test"
    assert body["service_tier"] == "default"
    assert body["store"] is False
    form = body["text"]["format"]
    assert (form["type"], form["strict"]) == ("json_schema", True)
    assert form["schema"]["additionalProperties"] is False
    assert form["schema"]["required"] == ["strategy", "reason"]
    # $0.60 of input, $0.80 of cache writes and $3 of output.
    assert costs == [Decimal("4.4")]


@pytest.mark.parametrize("status", [401, 403])
def test_refused_openai_key_is_not_printed(
    openai_api: FakeOpenAi, costs: list[Decimal], status: int
) -> None:
    openai_api.script("baseline", OpenAiReply(status=status))

    with pytest.raises(LlmError, match="OPENAI_API_KEY") as error:
        ask("openai:gpt-test")

    assert KEY not in str(error.value)
    assert openai_api.nodes() == ["baseline"]


def test_missing_openai_key_is_refused_only_for_openai() -> None:
    access = LlmAccess(prices=PRICES)
    with pytest.raises(LlmError, match="OPENAI_API_KEY is not set"):
        access.check("openai:gpt-test")
    access.check("openai:gpt-test", key=False)
    access.check("claude-sonnet-5-5")


def test_missing_anthropic_key_is_named(
    claude: FakeClaude, costs: list[Decimal], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in [name for name in os.environ if name.startswith("ANTHROPIC_")]:
        if name != "ANTHROPIC_BASE_URL":
            monkeypatch.delenv(name)
    for name in ("APPDATA", "HOME"):  # Where `ant auth login` keeps a sign-in; here, none.
        monkeypatch.setenv(name, str(tmp_path))
    engine: Any = None
    llm_without_key = Llm(engine, LlmAccess(), lambda: None)

    with pytest.raises(LlmError, match="ANTHROPIC_API_KEY is not set"):
        llm_without_key.ask(uuid4(), "data detective", MODELS["claude"], "Look.", BaselineResult)

    assert claude.nodes() == []
    assert costs == []


def test_other_type_errors_are_not_hidden(
    claude: FakeClaude, costs: list[Decimal], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_reply: Any) -> None:
        raise TypeError("a bug")

    monkeypatch.setattr(providers, "_message", broken)
    with pytest.raises(TypeError, match="a bug"):
        ask(MODELS["claude"])


def test_model_names() -> None:
    assert parse_model("claude-sonnet-5-5") == parse_model("anthropic:claude-sonnet-5-5")
    assert str(parse_model("openai:ft:gpt-test:me")) == "openai:ft:gpt-test:me"
    for bad in ("mistral:large", "openai:", ""):
        with pytest.raises(ValueError):
            parse_model(bad)


@pytest.mark.parametrize("model", ["openai:gpt-new", "gpt-new", "anthropic:claude-new"])
def test_model_without_a_price_names_the_setting(model: str) -> None:
    with pytest.raises(MlteamError, match="MLTEAM_MODEL_PRICES"):
        find_price(model, PRICES)


def test_openai_price_must_cover_cache_writes() -> None:
    prices = {"openai:gpt-test": Price(input=Decimal(1), output=Decimal(6))}
    with pytest.raises(MlteamError, match="cache_write"):
        find_price("openai:gpt-test", prices)


def test_configured_price_replaces_a_built_in_one() -> None:
    price = Price(input=Decimal(7), output=Decimal(8))
    for name in ("claude-sonnet-5-5", "anthropic:claude-sonnet-5-5"):
        assert find_price("claude-sonnet-5-5", {name: price})[1] == price


def test_long_prompts_cost_the_long_price() -> None:
    _, haiku = find_price("claude-haiku-5-5", {})
    assert haiku.cost(100_000, 1_000_000) == Decimal("0.51")
    assert haiku.cost(1_000_000, 1_000_000) == Decimal("3")


@pytest.mark.parametrize(
    "price",
    [
        {"input": 1},
        {"input": 0, "output": 1},
        {"input": -1, "output": 1},
        {"input": 1, "output": 2, "inptu": 3},
        {"input": 1, "output": 2, "long_prompt_tokens": 10},
        {"input": 1, "output": 2, "long_input": 2, "long_output": 3},
        {
            "input": 1,
            "output": 2,
            "cache_write": 1,
            "long_prompt_tokens": 9,
            "long_input": 2,
            "long_output": 3,
        },
    ],
)
def test_price_that_would_undercount_is_refused(price: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Price.model_validate(price)


def test_prices_come_from_the_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # Away from any real .env.
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql://unused")
    monkeypatch.setenv("MLTEAM_MLFLOW_URL", "http://unused")
    monkeypatch.delenv("MLTEAM_MODEL_PRICES", raising=False)
    (tmp_path / ".env").write_text(
        'MLTEAM_MODEL_PRICES={"openai:gpt-test": {"input": 0.1, "output": 6, "cache_write": 2}}\n'
        f"OPENAI_API_KEY={KEY}\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = load_settings()
    assert settings.model_prices["openai:gpt-test"].input == Decimal("0.1")
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == KEY
    assert KEY not in repr(settings)

    (tmp_path / ".env").unlink()  # Its prices would be merged with the ones below.
    for bad in ("{not json", '{"openai:gpt-test": {"input": 1}}', '{"other:m": {}}'):
        monkeypatch.setenv("MLTEAM_MODEL_PRICES", bad)
        with pytest.raises(ConfigError, match="MLTEAM_MODEL_PRICES"):
            load_settings()
