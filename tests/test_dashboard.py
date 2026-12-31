"""The dashboard (``mlteam ui``): what is running, and the buttons that answer requests."""

import getpass
import socket
import threading
import webbrowser
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session
from streamlit.testing.v1 import AppTest

from agentic_ml_team import approvals, cli
from agentic_ml_team.approvals import ApprovalError, Scoring
from agentic_ml_team.cli import UI_KEY
from agentic_ml_team.records import now
from agentic_ml_team.store import Step
from agentic_ml_team.ui import dashboard
from test_approvals import DROP, SPLIT, Campaigner, mlteam, team  # noqa: F401

KEY = "the-key-of-this-start"
PACKAGE = "sha256:made-up"


@pytest.fixture(autouse=True)
def launched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(UI_KEY, KEY)


def open_page(key: str | None = KEY) -> AppTest:
    test = AppTest.from_file(str(Path(dashboard.__file__)), default_timeout=60)
    if key is not None:
        test.query_params["key"] = key
    test.run()
    assert not test.exception
    return test


def click(test: AppTest, name: str) -> None:
    test.button(key=name).click().run()
    assert not test.exception


def shown(test: AppTest) -> str:
    kinds = (test.title, test.subheader, test.text, test.code, test.markdown, test.warning)
    return "\n".join(str(element.value) for kind in kinds for element in kind)


def buttons(test: AppTest) -> list[str]:
    return [button.label for button in test.button]


# Without a database.


@pytest.mark.parametrize("key", [None, "", "wrong", "wröng"])
def test_without_the_key_the_page_shows_nothing(key: str | None) -> None:
    test = open_page(key)
    assert "needs the link" in test.error[0].value
    assert not test.button and not shown(test)


def test_a_page_that_mlteam_did_not_start_has_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(UI_KEY)
    assert not open_page("").button
    assert "needs the link" in open_page("").error[0].value


def test_the_link_opens_once_the_page_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []

    def open_link(link: str) -> bool:
        opened.append(link)
        return True

    monkeypatch.setattr(webbrowser, "open", open_link)
    with socket.create_server(("127.0.0.1", 0)) as server:
        cli._open_browser(server.getsockname()[1], "the link", threading.Event())
    assert opened == ["the link"]
    ended = threading.Event()
    ended.set()
    cli._open_browser(1, "the link", ended)
    assert opened == ["the link"]


# Over real requests.


def test_a_click_writes_the_same_answer_as_the_command(team: Campaigner) -> None:  # noqa: F811
    team.review(team.propose(DROP, SPLIT, cost="2", why="![x](http://example.com/x.png)"))
    first, second = (request["id"] for request in team.decisions())
    test = open_page()
    said = shown(test)
    assert "Waiting for you (2)" in said
    assert "To run P1, which drops column name" in said and "Cost: $2.00" in said
    assert not [m for m in test.markdown if "example.com" in str(m.value)]

    click(test, f"reject-{first}")

    assert "Waiting for you (1)" in shown(test) and "Rejected: run P1" in shown(test)
    click(test, f"approve-{second}")
    assert "Nothing needs your approval" in shown(test)
    by_click = team.decisions()
    assert [(d["verdict"], d["decided_by"]) for d in by_click] == [
        ("rejected", getpass.getuser()),
        ("approved", getpass.getuser()),
    ]

    other = Campaigner(team.db, "titanic/by-command", data_hash="e")
    other.review(other.propose(DROP, SPLIT, cost="2"))
    for request, command in zip(other.decisions()[2:], ("reject", "approve"), strict=True):
        assert mlteam(command, other.key, "--request", str(request["id"])).exit_code == 0
    by_command = other.decisions()[2:]
    same = ("gate", "subject", "verdict", "decided_by", "applied_at", "withdrawn_at")
    assert [[d[k] for k in same] for d in by_click] == [[d[k] for k in same] for d in by_command]


def test_opening_the_test_set_needs_a_second_confirm(team: Campaigner) -> None:  # noqa: F811
    with pytest.raises(ApprovalError):
        approvals.require_opening(team.db, [Scoring(team.run_id, PACKAGE)])
    [request] = team.decisions()
    test = open_page()

    click(test, f"approve-{request['id']}")

    assert team.decisions()[0]["verdict"] is None
    assert buttons(test) == ["Go back", "Yes, open the test set"]
    assert "opens only once" in shown(test) and "It scores champion 1: h" in shown(test)
    click(test, f"back-{request['id']}")
    assert buttons(test) == ["Approve", "Reject"]
    assert team.decisions()[0]["verdict"] is None

    click(test, f"approve-{request['id']}")
    click(test, f"sure-{request['id']}")
    assert team.decisions()[0]["verdict"] == "approved"
    approvals.require_opening(team.db, [Scoring(team.run_id, PACKAGE)])


def test_a_click_after_the_key_is_gone_answers_nothing(
    team: Campaigner,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    team.review(team.propose(DROP))
    [request] = team.decisions()
    test = open_page()
    monkeypatch.setenv(UI_KEY, "the key of a later start")
    click(test, f"approve-{request['id']}")
    assert team.decisions()[0]["verdict"] is None
    assert not test.button


def test_a_request_answered_elsewhere_is_not_answered_again(
    team: Campaigner,  # noqa: F811
) -> None:
    team.review(team.propose(DROP))
    [request] = team.decisions()
    test = open_page()
    assert mlteam("reject", team.key).exit_code == 0
    click(test, f"approve-{request['id']}")
    assert "Not saved: this run is not waiting for an approval" in shown(test)
    assert team.decisions()[0]["verdict"] == "rejected"


def test_the_page_shows_what_runs_now(team: Campaigner) -> None:  # noqa: F811
    assert "Nothing is running" in shown(open_page())
    step = Step(
        id=uuid4(), run_id=team.run_id, attempt=1, name="propose", round=1, started_at=now()
    )
    with Session(team.db) as session, session.begin():
        session.add(step)
    with team.db.connect() as command:
        key = {"id": str(team.run_id)}
        command.execute(text("SELECT pg_advisory_lock(hashtextextended(:id, 0))"), key)
        said = shown(open_page())
        command.execute(text("SELECT pg_advisory_unlock(hashtextextended(:id, 0))"), key)
    assert "Nothing is running" not in said
    assert "Campaign: round 1, champion 1" in said
    assert "Step: propose" in said and "Doing: Working" in said
    assert "Now: Suggest ideas" in said
    # The run itself succeeded when its baseline was scored.
    assert "running" in said and "finishing" not in said


def test_the_page_without_runs(db: Engine) -> None:
    assert "No runs yet" in shown(open_page())
