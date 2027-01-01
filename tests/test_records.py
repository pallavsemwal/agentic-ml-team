"""What is kept of steps and LLM calls, and that keeping it changes nothing."""

import re
from typing import Any
from uuid import uuid4

import pytest
from pydantic import SecretStr
from sqlalchemy import text

from agentic_ml_team import records
from agentic_ml_team.llm import LlmAccess, reasoning
from agentic_ml_team.records import MAX_CHARS, REDACTED, clean
from agentic_ml_team.store import LlmCall
from fake_claude import Reply
from test_loop import BETTER, Bench, bench, code, other, picks, proposed  # noqa: F401

KEY = "sk-ant-api03-" + "aB3_" * 8


@pytest.mark.parametrize(
    ("given", "kept"),
    [
        (f"use {KEY} now", f"use {REDACTED} now"),
        ("OPENAI_API_KEY=abcdefgh12345\nx = 1", f"OPENAI_API_KEY={REDACTED}\nx = 1"),
        ("postgresql+psycopg://me:pa55@db:5432/x", f"postgresql+psycopg://{REDACTED}@db:5432/x"),
        ("Authorization: Bearer abcdefghij0123456789", f"Authorization: Bearer {REDACTED}"),
        ("ghp_" + "a1" * 18, REDACTED),
        ("AKIA" + "ABCD" * 4, REDACTED),
        (
            "a\n-----BEGIN RSA PRIVATE KEY-----\nMII\nabc\n-----END RSA PRIVATE KEY-----\nb",
            f"a\n{REDACTED}\nb",
        ),
        ("a\0b", "a\\0b"),
    ],
)
def test_secrets_are_taken_out(given: str, kept: str) -> None:
    assert clean(given) == kept
    assert clean(kept) == kept


@pytest.mark.parametrize(
    "harmless",
    [
        "a risk-adjusted-return-of-the-portfolio column",
        "https://example.com/a?b=1 and me@example.com",
        "key = 'primary'; tokens: 1200; password column has 3 values",
        "sha256:" + "0f" * 32,
    ],
)
def test_ordinary_text_is_kept_as_it_is(harmless: str) -> None:
    assert clean(harmless) == harmless


def test_the_keys_in_use_are_taken_out_whatever_they_look_like() -> None:
    access = LlmAccess(SecretStr("plain-looking"), SecretStr("other-one"))
    assert clean("plain-looking, other-one", access.secrets) == f"{REDACTED}, {REDACTED}"
    assert LlmAccess().secrets == ()
    assert clean("a short one", ["short"]) == "a short one"  # Could be part of any word.


def test_long_text_loses_its_middle() -> None:
    long = "start" + "x" * MAX_CHARS + "end"
    cut = clean(long)
    assert len(cut) == MAX_CHARS
    assert cut.startswith("start") and cut.endswith("end")
    assert "characters left out" in cut
    assert clean(cut) == cut
    assert clean("x" * MAX_CHARS) == "x" * MAX_CHARS


def test_key_on_the_edge_of_the_cut_is_taken_out_whole() -> None:
    for shift in range(-60, 60, 7):
        given = "x" * (MAX_CHARS // 2 + shift) + f" {KEY} " + "y" * MAX_CHARS
        assert KEY[:16] not in clean(given)


def test_reasoning_is_found_in_what_either_provider_returns() -> None:
    claude = [
        {"type": "thinking", "thinking": "First.", "signature": "s"},
        {"type": "redacted_thinking", "data": "d"},
        {"type": "text", "text": "{}"},
    ]
    assert reasoning(claude) == "First.\n\n[The provider withheld a part.]"
    openai = [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "Second."}]}]
    assert reasoning(openai) == "Second."
    odd: list[Any] = ["text", {"type": "thinking", "thinking": None}, {"summary": "s"}, 3]
    for nothing in ("text", [], [{"type": "text", "text": "a"}], odd, None):
        assert reasoning(nothing) is None


def test_call_names_the_step_that_made_it(monkeypatch: pytest.MonkeyPatch) -> None:
    kept: list[Any] = []
    monkeypatch.setattr(records, "_save", lambda _, record: kept.append(record))
    engine: Any = None

    def call() -> LlmCall:
        made = LlmCall(id=uuid4(), prompt=KEY, reply=KEY, reasoning=KEY, problem=KEY, error=KEY)
        records.save_call(engine, made)
        return made

    with records.step(engine, uuid4(), "lead", 3):
        inside = call()
    [step] = [record for record in kept[:1]]
    assert (step.name, step.round, inside.step_id) == ("lead", 3, step.id)
    assert call().step_id is None  # Outside a step.
    texts = (inside.prompt, inside.reply, inside.reasoning, inside.problem, inside.error)
    assert set(texts) == {REDACTED}


# Over whole campaigns.


def campaign(bench: Bench) -> tuple[list[str], list[Any]]:  # noqa: F811
    """What the models were asked, and what was ruled. IDs differ from campaign to campaign."""
    ideas = proposed(other(f"Use z, with the key {KEY}"), other("b"))
    bench.claude.script("propose", ideas)
    bench.claude.script("lead", picks("P1"))
    bench.claude.script("engineer", code('raise ValueError("no z")'), BETTER)
    result = bench.improve()
    assert result.exit_code == 0, result.output
    asked = [f"{node}: {body['messages']}" for node, body in bench.claude.requests]
    ruled = [(n["status"], n["summary"], n["details"]) for n in bench.notes("decide")]
    ids = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
    return [ids.sub("ID", one) for one in asked], [ids.sub("ID", str(one)) for one in ruled]


def test_recording_changes_nothing_that_the_loop_decides(
    bench: Bench,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same campaign twice: with records that leave most of each text out, and with none."""
    monkeypatch.setattr("agentic_ml_team.llm.reasoning", lambda _: "Hm.")
    with monkeypatch.context() as patch:
        patch.setattr(records, "MAX_CHARS", 400)
        asked, ruled = campaign(bench)
    calls = bench.query(
        "SELECT c.*, s.name, s.round FROM llm_calls c JOIN steps s ON s.id = c.step_id"
    )
    ours = [call for call in calls if call["round"] == 1]
    assert sorted(call["name"] for call in ours) == [
        "build", "build", "build", "critique", "diagnose", "lead", "propose", "propose",
    ]  # fmt: skip
    assert all(len(call["prompt"]) <= 400 and call["reasoning"] == "Hm." for call in ours)
    assert not [call for call in ours if KEY in call["prompt"] + call["reply"]]
    # Of the build, one is the diff check.
    assert [call["agent"] for call in ours].count("diff checker") == 1
    # The agents got it all, the odd text included.
    assert any(KEY in prompt for prompt in asked)
    assert max(map(len, asked)) > 1000

    with bench.db.begin() as connection:
        connection.execute(text("TRUNCATE runs CASCADE"))
    choice = {"preset": "medium_quality", "time_limit_s": 60, "drop_columns": [], "reason": "r"}
    bench.claude.script("baseline", Reply(choice))
    monkeypatch.setattr(records, "save_call", lambda *_: None)
    again = Bench(bench.db, bench.stub, bench.claude, bench.data)
    assert campaign(again) == (asked, ruled)
    assert bench.query("SELECT 1 FROM llm_calls") == []
