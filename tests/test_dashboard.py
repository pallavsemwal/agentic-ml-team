"""The dashboard (``mlteam ui``): what is running, and the buttons that answer requests."""

import getpass
import socket
import threading
import webbrowser
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from agentic_ml_team import approvals, cli
from agentic_ml_team.approvals import ApprovalError, Scoring
from agentic_ml_team.records import now
from agentic_ml_team.store import Step
from agentic_ml_team.ui import server
from test_approvals import DROP, SPLIT, Campaigner, mlteam, team  # noqa: F401
from ui_client import KEY, client, get, texts

PACKAGE = "sha256:made-up"


def click(team: Campaigner, request: int, verdict: str, **more: Any) -> Any:  # noqa: F811
    """A click on a button, and on the one that the page then asks with."""
    body = {"verdict": verdict, "confirmed": True} | more
    return client().post(f"/api/runs/{team.run_id}/requests/{request}", json=body)


# Without a database.


@pytest.mark.parametrize("key", [None, "", "wrong", "wröng"])
def test_without_the_key_the_page_shows_nothing(key: str | None) -> None:
    page = client(sent=key)
    for reply in (page.get("/api/home"), page.get("/api/session"), page.get("/api/no-such")):
        assert (reply.status_code, reply.json()) == (401, {"error": server.NO_KEY})
    assert "needs the link" in server.NO_KEY
    assert page.post("/api/commands/run", json={}).status_code == 401


def test_a_page_that_mlteam_did_not_start_has_no_key() -> None:
    for sent in ("", None, KEY):
        reply = client(key="", sent=sent).get("/api/home")
        assert (reply.status_code, reply.json()) == (401, {"error": server.NO_KEY})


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
    unsafe = "![x](http://example.com/x.png)"
    team.review(team.propose(DROP, SPLIT, cost="2", why=unsafe))
    first, second = (request["id"] for request in team.decisions())
    waiting = get("/home")["waiting"]
    assert [request["id"] for request in waiting] == [first, second]
    assert "run P1, which drops column name" in waiting[0]["what"]
    assert waiting[0]["cost_usd"] == 2
    # It comes as plain text. ``Text.test.tsx`` checks that the page draws it so.
    assert unsafe in texts(waiting)

    said = click(team, first, "rejected")

    assert said.status_code == 200 and said.json()["said"].startswith("Rejected: run P1")
    assert [request["id"] for request in get("/home")["waiting"]] == [second]
    assert click(team, second, "approved").status_code == 200
    assert get("/home")["waiting"] == []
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
    [waiting] = get("/home")["waiting"]
    assert waiting["opens_test_set"]
    assert (waiting["champion"], waiting["hypothesis"]) == (1, "h")  # "It scores champion 1: h".

    # Neither the first click nor a yes is enough: the run's name has to be typed in.
    for more in (
        {"confirmed": False},
        {},
        {"name": "titanic"},
        {"confirmed": False, "name": team.key},
    ):
        refused = click(team, request["id"], "approved", **more)
        assert refused.status_code == 428
        assert team.decisions()[0]["verdict"] is None
    assert "opens only once" in click(team, request["id"], "approved").json()["error"]

    assert click(team, request["id"], "approved", name=team.key).status_code == 200
    assert team.decisions()[0]["verdict"] == "approved"
    approvals.require_opening(team.db, [Scoring(team.run_id, PACKAGE)])


def test_a_click_after_the_key_is_gone_answers_nothing(team: Campaigner) -> None:  # noqa: F811
    team.review(team.propose(DROP))
    [request] = team.decisions()
    later = client(key="the key of a later start")
    path = f"/api/runs/{team.run_id}/requests/{request['id']}"
    reply = later.post(path, json={"verdict": "approved", "confirmed": True})
    assert (reply.status_code, reply.json()) == (401, {"error": server.NO_KEY})
    assert team.decisions()[0]["verdict"] is None


def test_a_request_answered_elsewhere_is_not_answered_again(
    team: Campaigner,  # noqa: F811
) -> None:
    team.review(team.propose(DROP))
    [request] = team.decisions()
    assert mlteam("reject", team.key).exit_code == 0
    reply = click(team, request["id"], "approved")
    assert reply.status_code == 400
    assert "Not done: this run is not waiting for an approval" in reply.json()["error"]
    assert team.decisions()[0]["verdict"] == "rejected"


def test_the_page_shows_what_runs_now(team: Campaigner) -> None:  # noqa: F811
    assert get("/home")["running"] == []
    step = Step(
        id=uuid4(), run_id=team.run_id, attempt=1, name="propose", round=1, started_at=now()
    )
    with Session(team.db) as session, session.begin():
        session.add(step)
    with team.db.connect() as command:
        key = {"id": str(team.run_id)}
        command.execute(text("SELECT pg_advisory_lock(hashtextextended(:id, 0))"), key)
        [running] = get("/home")["running"]
        command.execute(text("SELECT pg_advisory_unlock(hashtextextended(:id, 0))"), key)
    facts = {fact["name"]: fact["value"] for fact in running["facts"]}
    assert facts["Campaign"] == "round 1, champion 1"
    assert (facts["Step"], facts["Doing"]) == ("propose", "Working")
    assert running["now"]["title"] == "Suggest ideas"
    # The run itself succeeded when its baseline was scored.
    assert running["run"]["state"] == "running" and "finishing" not in texts(
        [running["headline"], running["now"], running["facts"]]
    )  # What the page shows of it, beside the state: ``Run.test.tsx``.


def test_the_page_without_runs(db: Engine) -> None:
    home = get("/home")
    assert home == {"waiting": [], "running": [], "latest": None, "datasets": []}
