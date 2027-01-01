"""``mlteam ui``, and the records of steps and LLM calls that the dashboard shows."""

import socket
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from langchain_core.messages import AIMessage
from pydantic import SecretStr
from sqlalchemy import Engine, text
from sqlalchemy.exc import InternalError
from typer.testing import CliRunner, Result

from agentic_ml_team import baseline, cli, llm
from agentic_ml_team.cli import app
from agentic_ml_team.llm import InvalidOutput, Llm, LlmAccess
from agentic_ml_team.models import Price
from agentic_ml_team.providers import Claude, LlmError
from agentic_ml_team.spec import BaselineResult
from agentic_ml_team.store import LlmCall, Step, connect
from agentic_ml_team.ui import build, launcher, queries, server
from fake_claude import FakeClaude, Reply
from fake_openai import FakeOpenAi, OpenAiReply
from ui_client import client, get, tab, texts

START = datetime(2026, 1, 1, tzinfo=UTC)
GOOD = {"strategy": "most_frequent", "reason": "x"}


# Steps.


def step(name: str, *, ended: bool = True, error: str | None = None, minute: int = 0) -> Step:
    started = START + timedelta(minutes=minute)
    return Step(
        id=uuid4(),
        run_id=uuid4(),
        attempt=1,
        name=name,
        started_at=started,
        ended_at=started + timedelta(seconds=5) if ended else None,
        error=error,
    )


@pytest.mark.parametrize(
    ("steps", "driven", "statuses"),
    [
        ([], True, ["waiting"] * 5),
        ([], False, ["not run"] * 5),
        ([step("detect", ended=False)], True, ["running"] + ["waiting"] * 4),
        ([step("detect", ended=False)], False, ["interrupted"] + ["not run"] * 4),
        (
            [step("detect"), step("baseline", error="e")],
            False,
            ["done", "failed"] + ["not run"] * 3,
        ),
        (
            [step("run"), step("evaluate")],
            False,
            ["skipped", "skipped", "done", "done", "not run"],
        ),
    ],
)
def test_step_statuses(steps: list[Step], driven: bool, statuses: list[str]) -> None:
    rows = queries.step_rows(steps, driven=driven)
    assert [row.name for row in rows] == ["detect", "baseline", "run", "evaluate", "cross_validate"]
    assert [row.status for row in rows] == statuses


def test_resumed_step_shows_its_latest_try() -> None:
    first, second = step("detect", error="e"), step("detect", minute=9)
    row = queries.step_rows([first, second], driven=False)[0]
    assert (row.status, row.times, row.started) == ("done", 2, second.started_at)


# LLM calls.


@pytest.fixture
def saved(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Each state a call was saved in, in place of Postgres."""
    monkeypatch.setattr(llm, "record_llm_cost", lambda *_: None)
    return []


def ask(saved: list[dict[str, Any]], model: str = "claude-sonnet-5-5") -> None:
    def save(call: LlmCall) -> None:
        saved.append({column.key: getattr(call, column.key) for column in LlmCall.__table__.c})

    engine: Any = None
    Llm(engine, LlmAccess(), lambda: None, save).ask(
        uuid4(), "baseline builder", model, "Choose.", BaselineResult
    )


def test_call_is_saved_before_and_after_the_reply(
    claude: FakeClaude, saved: list[dict[str, Any]]
) -> None:
    claude.script("baseline", Reply(GOOD, input_tokens=1000, output_tokens=100))
    ask(saved)

    sent, replied = saved
    assert (sent["agent"], sent["model"], sent["number"]) == (
        "baseline builder",
        "claude-sonnet-5-5",
        1,
    )
    assert sent["prompt"] == "Choose."
    assert sorted(sent["reply_schema"]["properties"]) == ["reason", "strategy"]
    assert sent["reply"] is None and sent["ended_at"] is None
    assert '"most_frequent"' in replied["reply"]
    assert (replied["input_tokens"], replied["output_tokens"]) == (1000, 100)
    assert replied["cost_usd"] > 0
    assert replied["ended_at"] >= sent["started_at"]
    assert replied["problem"] is None and replied["error"] is None


def test_refused_replies_are_saved_with_the_reason(
    claude: FakeClaude, saved: list[dict[str, Any]]
) -> None:
    claude.script("baseline", Reply(GOOD, stop_reason="refusal"), Reply("not json"), Reply("no"))
    with pytest.raises(InvalidOutput):
        ask(saved)

    last = {call["id"]: call for call in saved}.values()
    assert [call["number"] for call in last] == [1, 2, 3]
    assert [call["problem"] is not None for call in last] == [True] * 3
    first, second, _ = last
    assert first["problem"] == "Claude declined to answer"
    assert second["reply"] == "not json"
    assert "Claude declined to answer" in second["prompt"]  # What the agent was told.


def test_a_partly_used_reply_is_not_shown_as_refused() -> None:
    for problem, status in (("partly used: cut off", "partly used"), ("cut off", "refused")):
        assert queries.call_status(LlmCall(problem=problem), driven=False) == status


def test_failed_call_is_saved_with_its_error(
    openai_api: FakeOpenAi, saved: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    key = "sk-test-do-not-print"
    openai_api.script("baseline", OpenAiReply(status=401))
    prices = {"openai:m": Price(input=Decimal(1), output=Decimal(1), cache_write=Decimal(1))}
    calls: list[LlmCall] = []
    engine: Any = None
    access = LlmAccess(None, SecretStr(key), prices)
    with pytest.raises(LlmError):
        Llm(engine, access, lambda: None, calls.append).ask(
            uuid4(), "data detective", "openai:m", "Look.", BaselineResult
        )

    assert "OpenAI refused the key" in (calls[-1].error or "")
    assert key not in (calls[-1].error or "")
    assert calls[-1].ended_at is not None


# The command.


def test_page_is_on_localhost_only_and_reports_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    served: list[tuple[str, int]] = []
    made: list[dict[str, Any]] = []
    links: list[str] = []
    opened = threading.Event()

    def serve(_: Any, sock: socket.socket) -> None:
        served.append(sock.getsockname())
        assert opened.wait(30)
        opened.clear()

    def create_app(**given: Any) -> str:
        made.append(given)
        return "the app"

    def open_browser(_: int, link: str, __: threading.Event) -> None:
        links.append(link)
        opened.set()

    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql+psycopg://unused")
    monkeypatch.setattr(build, "ready", lambda *_: tmp_path)
    monkeypatch.setattr(server, "serve", serve)
    monkeypatch.setattr(server, "create_app", create_app)
    monkeypatch.setattr(cli, "_open_browser", open_browser)
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]

    result = CliRunner().invoke(app, ["ui", "--port", str(port)])

    assert result.exit_code == 0, result.output
    assert f"http://127.0.0.1:{port}" in result.output
    assert served == [("127.0.0.1", port)]
    [given] = made
    assert (given["port"], given["app_dir"]) == (port, tmp_path)
    assert isinstance(given["commands"], launcher.Processes)
    # The key is new at each start. It is in the link after the #, which no server is sent, and
    # not in the terminal.
    again = CliRunner().invoke(app, ["ui", "--port", str(port)])
    keys = [given["key"] for given in made]
    assert links == [f"http://127.0.0.1:{port}/#key={key}" for key in keys]
    assert keys[0] != keys[1] and len(keys[0]) >= 32
    assert keys[0] not in result.output + again.output and keys[1] not in again.output


# The page, over real runs.


def mlteam(*args: str) -> Result:
    return CliRunner().invoke(app, args)


def shown(run_id: UUID) -> str:
    """All the text that the page of a run can show."""
    page = get(f"/runs/{run_id}")
    calls = [call for attempt in tab(run_id, "agents")["attempts"] for call in attempt["calls"]]
    said = [f"{call['agent']}, try {call['number']}: {call['status']}" for call in calls]
    said += [texts(get(f"/runs/{run_id}/calls/{call['id']}")) for call in calls]
    for attempt in page["attempts"]:
        said.append(get(f"/runs/{run_id}/attempts/{attempt['number']}/log")["text"])
    said += [texts(tab(run_id, name)) for name in ("steps", "problems", "notebook")]
    return "\n".join([texts(page), *said])


@pytest.fixture
def data(
    db: Engine,
    runs_root: Path,
    tmp_path: Path,
    freeze: Callable[[Path, str], None],
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Frozen data, in local mode, for an AutoGluon run whose job fails: nothing is installed."""
    monkeypatch.setenv("MLTEAM_WORKER_BACKEND", "local")
    monkeypatch.setenv("MLTEAM_BASELINE", "autogluon")
    for name in ("DETECT", "BASELINE"):  # whatever .env says
        monkeypatch.setenv(f"MLTEAM_{name}_MODEL", "claude-sonnet-5-5")
    monkeypatch.setattr(baseline, "requirements", lambda: "")
    path = tmp_path / "titanic.parquet"
    pq.write_table(pa.table({"x": range(100), "survived": [0, 1] * 50}), path)
    freeze(path, "survived")
    return path


SETTINGS = {
    "preset": "medium_quality",
    "time_limit_s": 5,
    "drop_columns": [],
    "reason": "few rows, so a fast preset is enough",
}


def test_page_follows_a_run_and_explains_its_failure(
    db: Engine, data: Path, claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude.script("detect", Reply("not json"), Reply(output_tokens=100))
    claude.script("baseline", Reply(SETTINGS), Reply(SETTINGS))
    args = ["run", "--data", str(data), "--brief", "Predict survival"]

    # The second reply is held back until the page has been looked at.
    asked_again, looked = threading.Event(), threading.Event()
    send = Claude.send

    def held_send(self: Claude, prompt: str) -> AIMessage:
        if "not accepted" in prompt:
            asked_again.set()
            assert looked.wait(120)
        return send(self, prompt)

    monkeypatch.setattr(Claude, "send", held_send)
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(mlteam, *args)
        try:
            assert asked_again.wait(60)
            [row] = queries.list_runs(db)
            run_id = row.run.id
            live = queries.load_run(db, run_id)
            text_then = shown(run_id)
        finally:
            looked.set()
        result = running.result()

    # While the second call was waiting for its reply:
    assert row.driven and row.dataset.startswith("titanic@")
    assert live is not None
    [attempt] = live.attempts
    assert [s.status for s in attempt.steps] == ["running"] + ["waiting"] * 4
    assert "data detective, try 1: refused" in text_then
    assert "data detective, try 2: waiting for the reply" in text_then
    assert "Your previous reply was not accepted" in text_then

    # After the job failed:
    assert result.exit_code == 1
    ended = queries.load_run(db, run_id)
    assert ended is not None and not ended.row.driven
    [attempt] = ended.attempts
    assert [s.status for s in attempt.steps] == ["done", "done", "failed", "not run", "not run"]
    assert all(s.started and s.ended and s.started <= s.ended for s in attempt.steps[:3])
    assert queries.total_cost(attempt.calls) == ended.row.run.cost_usd > 0
    text_now = shown(run_id)
    assert "baseline builder, try 1: accepted" in text_now
    assert "few rows, so a fast preset is enough" in text_now
    assert "exited with code 1" in text_now
    assert "No module named" in text_now  # The job's logs.

    # After a retry, which fails too, both attempts and their logs are there.
    assert mlteam(*args, "--retry").exit_code == 1
    text_retried = shown(run_id)
    assert tab(run_id, "problems")["attempts"] == [
        {"number": 2, "state": "failed", "reason": "exited with code 1", "retry": True},
        {"number": 1, "state": "failed", "reason": "exited with code 1", "retry": False},
    ]
    assert text_retried.count("No module named") == 2

    listed = get("/home")["latest"]
    assert (listed["status"], listed["problem"]) == ("failed", "exited with code 1")


def test_error_that_leaves_the_run_active_is_shown(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run can be resumed, so its status says nothing about what went wrong."""

    def fail(*_: Any) -> None:
        raise LlmError("could not get a reply from Claude: overloaded")

    monkeypatch.setattr(Claude, "send", fail)
    assert mlteam("run", "--data", str(data), "--brief", "b").exit_code == 1

    [row] = queries.list_runs(db)
    assert row.status == "created, but no command is running it"
    view = queries.load_run(db, row.run.id)
    assert view is not None
    assert [(p.what, p.detail) for p in view.problems] == [
        (
            "data detective, try 1: the call failed",
            "could not get a reply from Claude: overloaded",
        ),
        ("Step detect", "could not get a reply from Claude: overloaded"),
    ]


def test_page_cannot_write(db: Engine, migrated_url: str) -> None:
    with (
        connect(migrated_url, read_only=True).connect() as connection,
        pytest.raises(InternalError, match="read-only transaction"),
    ):
        connection.execute(text("DELETE FROM runs"))


def test_page_without_runs_or_with_an_unknown_one(db: Engine, runs_root: Path) -> None:
    assert (get("/home")["latest"], get("/home")["datasets"]) == (None, [])
    reply = client().get(f"/api/runs/{uuid4()}")
    assert (reply.status_code, reply.json()) == (404, {"error": "There is no such run."})
