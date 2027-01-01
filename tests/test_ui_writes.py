"""The dashboard's buttons: each is an ``mlteam`` command, and asks first. Nothing is started here:
the launcher only notes what it is asked.
"""

import shlex
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from agentic_ml_team import cli
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.run_key import hash_data
from agentic_ml_team.store import Run, RunStatus
from ui_client import FakeCommands, client


@pytest.fixture
def commands() -> FakeCommands:
    return FakeCommands()


@pytest.fixture
def data(tmp_path: Path) -> Path:
    path = tmp_path / "titanic.csv"
    path.write_text("x,y\n1,0\n2,1\n", encoding="utf-8")
    return path


def made(db: Engine, data_hash: str = "d" * 64, seed: int = 42) -> Run:
    run = Run(
        id=uuid4(), run_key=f"titanic@{data_hash[:8]}/h{uuid4().hex[:6]}/s{seed}/full",
        data_hash=data_hash, brief="b", budget_usd=10, status=RunStatus.SUCCEEDED,
    )  # fmt: skip
    with Session(db, expire_on_commit=False) as session, session.begin():
        session.add(run)
    return run


def press(commands: FakeCommands, path: str, **body: Any) -> Any:
    return client(commands).post(f"/api/commands/{path}", json=body)


def asked(commands: FakeCommands) -> list[str]:
    [one] = commands.started
    return [one.name, *one.args]


# Everything that costs or cannot be undone asks first.


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("run", {"data": "d", "brief": "b"}),
        ("run-from-baseline", {"data": "d", "run_id": str(UUID(int=1))}),
        ("improve", {"data": "d", "run_id": str(UUID(int=1))}),
        ("cancel", {"run_id": str(UUID(int=1))}),
        (f"{UUID(int=1)}/stop", {}),
    ],
)
def test_nothing_starts_without_a_yes(
    commands: FakeCommands, path: str, body: dict[str, Any]
) -> None:
    for more in ({}, {"confirmed": False}):
        reply = press(commands, path, **body, **more)
        assert reply.status_code == 428
        assert "needs your confirmation" in reply.json()["error"]
    assert not commands.started and not commands.stopped


def test_what_is_not_understood_starts_nothing(commands: FakeCommands) -> None:
    for body in (
        {"data": "d", "brief": " ", "confirmed": True},
        {"data": "d", "brief": "b", "budget_usd": 0, "confirmed": True},
        {"data": "d", "brief": "b", "budget_usd": "nan", "confirmed": True},
        {"data": "d", "brief": "b", "no-such": 1, "confirmed": True},
    ):
        assert press(commands, "run", **body).status_code == 422
    assert not commands.started


# The commands.


def test_a_run_is_the_command_with_the_same_options(commands: FakeCommands) -> None:
    reply = press(
        commands, "run", data="C:/some data/x.csv", brief='Say "hi"; --retry & rm', confirmed=True,
        refs=["https://a.example", "--x"], budget_usd="2.50", seed=7, package="my package",
    )  # fmt: skip
    assert reply.status_code == 200 and reply.json()["state"] == "running"
    assert asked(commands) == [
        "run", "--data=C:/some data/x.csv", '--brief=Say "hi"; --retry & rm',
        "--refs=https://a.example", "--refs=--x", "--budget=2.50", "--seed=7",
        "--package=my package",
    ]  # fmt: skip


@pytest.mark.slow
def test_each_button_is_its_command(db: Engine, commands: FakeCommands) -> None:
    run = made(db)
    of = {"run_id": str(run.id), "confirmed": True}
    expected: list[tuple[str, dict[str, Any], str]] = [
        ("run-from-baseline", {"data": "d"}, f"run --data=d --baseline={run.id} --budget=10"),
        ("improve", {"data": "d"}, f"improve {run.id} --data=d"),
        (
            "improve",
            {"data": "d", "reviewed": True, "descriptions": "x.md"},
            f"improve {run.id} --data=d --reviewed --descriptions=x.md",
        ),
        ("cancel", {}, f"cancel {run.id}"),
        ("publish", {}, f"publish {run.id}"),
    ]
    for path, body, command in expected:
        commands.started.clear()
        assert press(commands, path, **of, **body).status_code == 200
        assert asked(commands) == shlex.split(command)


@pytest.mark.slow
def test_the_commands_exist_with_these_options(
    db: Engine, commands: FakeCommands, monkeypatch: pytest.MonkeyPatch, data: Path
) -> None:
    """The command line itself reads what every button gives it. Each stops at a run or a folder
    that does not exist, before it does anything.
    """
    run = made(db, hash_data(data))
    of = {"run_id": str(run.id), "confirmed": True, "data": str(data)}
    press(commands, "improve", **of, reviewed=True, descriptions=str(data))
    press(commands, "run-from-baseline", **of)
    press(commands, "run", **of, brief="b", retry=True)
    press(commands, "final-test", run_id=str(run.id), name=run.run_key, data=str(data))
    for path in ("cancel", "publish"):
        press(commands, path, run_id=str(run.id), confirmed=True)
    assert len(commands.started) == 6

    def stop(*_: Any, **__: Any) -> None:
        raise MlteamError("stopped before it began")

    monkeypatch.setattr(cli, "load_settings", stop)
    for one in commands.started:
        result = CliRunner().invoke(cli.app, [one.name, *one.args])
        assert "stopped before it began" in result.output, (one.name, result.output)
        assert result.exit_code == 1


@pytest.mark.slow
def test_a_retry_is_of_the_same_run(db: Engine, commands: FakeCommands, data: Path) -> None:
    """With other data or another seed, the command would make a new run."""
    run = made(db, hash_data(data))
    of = {"run_id": str(run.id), "brief": "b", "retry": True, "confirmed": True}
    other = data.with_name("other.csv")
    other.write_text("x,y\n1,0\n", encoding="utf-8")
    for wrong in (
        {"data": str(other)},
        {"data": str(data), "seed": 7},
        {"data": str(data.with_name("gone.csv"))},
    ):
        assert press(commands, "run", **of, **wrong).status_code == 400
    assert not commands.started

    assert press(commands, "run", **of, data=str(data)).status_code == 200
    assert "--retry" in asked(commands) and commands.started[0].run_id == str(run.id)


@pytest.mark.slow
def test_the_final_test_needs_the_name_of_the_run(db: Engine, commands: FakeCommands) -> None:
    run, same, other = made(db), made(db), made(db, "e" * 64)
    of = {"run_id": str(run.id)}
    for name in ("", "yes", str(run.id), same.run_key, run.run_key.upper()):
        refused = press(commands, "final-test", **of, name=name)
        assert refused.status_code == 428
        assert "opens only once" in refused.json()["error"]
    mixed = press(commands, "final-test", **of, name=run.run_key, with_runs=[str(other.id)])
    assert mixed.status_code == 400 and "same data" in mixed.json()["error"]
    assert not commands.started

    both = [str(same.id), str(run.id)]
    assert press(commands, "final-test", **of, name=run.run_key, with_runs=both).status_code == 200
    assert asked(commands) == ["final-test", str(run.id), str(same.id)]


@pytest.mark.slow
def test_a_run_that_a_command_works_on_gets_no_second_one(
    db: Engine, commands: FakeCommands
) -> None:
    run = made(db)
    of = {"run_id": str(run.id), "confirmed": True}
    with db.connect() as command:
        key = {"id": str(run.id)}
        command.execute(text("SELECT pg_advisory_lock(hashtextextended(:id, 0))"), key)
        busy = press(commands, "improve", **of, data="d")
        final = press(commands, "final-test", run_id=str(run.id), name=run.run_key)
        stopped = press(commands, "cancel", **of)
        command.execute(text("SELECT pg_advisory_unlock(hashtextextended(:id, 0))"), key)
    assert (busy.status_code, final.status_code, stopped.status_code) == (409, 409, 200)
    assert "another mlteam command is running this run" in busy.json()["error"]
    assert asked(commands) == ["cancel", str(run.id)]


@pytest.mark.slow
def test_a_run_that_does_not_exist_gets_no_command(db: Engine, commands: FakeCommands) -> None:
    of = {"run_id": str(uuid4()), "confirmed": True}
    for path, body in (("improve", {"data": "d"}), ("cancel", {}), ("publish", {})):
        reply = press(commands, path, **of, **body)
        assert (reply.status_code, reply.json()) == (404, {"error": "There is no such run."})
    assert not commands.started


# What was started.


def test_a_command_is_shown_with_its_output_and_can_be_stopped(
    commands: FakeCommands, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql+psycopg://no-one@127.0.0.1:1/none")
    started = press(commands, "run", data="d", brief="b", confirmed=True).json()
    page = client(commands)
    assert page.get("/api/commands").json()["commands"] == [started]
    shown = page.get(f"/api/commands/{started['id']}").json()
    assert shown == started | {"text": "It has said nothing yet.", "cut": False}
    commands.said = "the key sk-ant-api03-" + "a" * 40
    assert "sk-ant" not in page.get(f"/api/commands/{started['id']}").json()["text"]

    assert press(commands, f"{started['id']}/stop", confirmed=True).status_code == 200
    assert [str(one) for one in commands.stopped] == [started["id"]]
    assert press(commands, f"{uuid4()}/stop", confirmed=True).status_code == 404
