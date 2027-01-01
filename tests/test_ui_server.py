"""Who may use the dashboard's server, and what it says when something is wrong."""

import socket
from pathlib import Path
from typing import Any

import psycopg
import pytest
from sqlalchemy.exc import OperationalError, ProgrammingError
from starlette.testclient import TestClient

from agentic_ml_team.errors import NO_POSTGRES, OLD_SCHEMA, MlteamError
from agentic_ml_team.ui import reads, server, writes
from ui_client import KEY, ORIGIN, PORT, FakeCommands, client

STOP = "/api/commands/6f0f1d5e-0000-4000-8000-000000000000/stop"


@pytest.fixture(autouse=True)
def settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql+psycopg://x:hidden@127.0.0.1:1/x")


# Who.


@pytest.mark.parametrize(
    "host", ["evil.example", f"evil.example:{PORT}", "127.0.0.1", f"127.0.0.1:{PORT + 1}", ""]
)
def test_another_name_for_this_server_gets_nothing(host: str) -> None:
    for path in ("/api/commands", "/", "/assets/x.js"):
        reply = client().get(path, headers={"host": host})
        assert reply.status_code == 403
        assert reply.json() == {"error": "This server answers only to its own address."}


def test_both_names_of_this_computer_work() -> None:
    for host in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
        assert client().get("/api/commands", headers={"host": host}).status_code == 200


@pytest.mark.parametrize(
    "origin",
    [None, "null", "http://evil.example", f"https://127.0.0.1:{PORT}", f"http://localhost:{PORT}"],
)
def test_a_write_from_another_page_is_refused(origin: str | None) -> None:
    """With the right key too, and before anything reads what it asks for."""
    page = client()
    del page.headers["origin"]
    headers = {} if origin is None else {"origin": origin}
    reply = page.post(STOP, json={"confirmed": True}, headers=headers)
    assert reply.status_code == 403
    assert reply.json() == {"error": "Only the dashboard's own pages may change something."}
    assert page.get("/api/commands", headers=headers).status_code == 200  # A read has none.
    assert page.post(STOP, json={"confirmed": True}, headers={"origin": ORIGIN}).status_code == 404


def test_every_write_needs_key_and_origin() -> None:
    app = server.create_app(key=KEY, port=PORT, commands=FakeCommands(), app_dir=Path("x"))
    paths = [
        getattr(route, "path", "")
        for router in (reads.router(FakeCommands()), writes.router(FakeCommands()))
        for route in router.routes
        if "POST" in getattr(route, "methods", ())
    ]
    assert len(paths) == 8
    page = TestClient(app, base_url=ORIGIN)
    for path in paths:
        assert page.post(f"/api{path}", json={}).status_code == 401, path
        keyed = page.post(f"/api{path}", json={}, headers={server.KEY_HEADER: KEY})
        assert keyed.status_code == 403, path


def test_reads_and_writes_are_apart() -> None:
    """So that a server without the second one can only read."""
    methods = [
        {method for route in router.routes for method in getattr(route, "methods", ())}
        for router in (reads.router(FakeCommands()), writes.router(FakeCommands()))
    ]
    assert methods == [{"GET"}, {"POST"}]


def test_no_page_may_frame_it_and_it_loads_nothing_from_elsewhere() -> None:
    headers = client().get("/api/commands").headers
    policy = headers["content-security-policy"]
    assert "default-src 'none'" in policy and "frame-ancestors 'none'" in policy
    assert "http" not in policy and "script-src 'self';" in policy
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["cache-control"] == "no-store"
    assert "access-control-allow-origin" not in headers


# The app.


def test_it_serves_the_app_and_nothing_beside_it(tmp_path: Path) -> None:
    app_dir = tmp_path / "dist"
    (app_dir / "assets").mkdir(parents=True)
    (app_dir / "index.html").write_text("<p>the app", encoding="utf-8")
    (app_dir / "assets" / "a.js").write_text("1", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    app = server.create_app(key=KEY, port=PORT, commands=FakeCommands(), app_dir=app_dir)
    page = TestClient(app, base_url=ORIGIN)

    # Each level has an address that can be opened again.
    for path in ("/", "/datasets/fiqa", "/datasets/fiqa/b43458cf", "/runs/1", "/runs/1/tries/P2"):
        reply = page.get(path)
        assert (reply.status_code, reply.text) == (200, "<p>the app"), path
        assert reply.headers["content-type"].startswith("text/html")
    script = page.get("/assets/a.js")
    assert script.headers["content-type"].startswith("text/javascript")
    assert "immutable" in script.headers["cache-control"]
    assert page.get("/assets/gone.js").status_code == 404
    for path in (
        "/../secret.txt",
        "/%2e%2e/secret.txt",
        "/..%5csecret.txt",
        "/assets/%2e%2e/%2e%2e/secret.txt",
    ):
        assert "secret" not in page.get(path).text


# What it says.


def broken(monkeypatch: pytest.MonkeyPatch, error: Exception) -> Any:
    def fail(_: Any) -> None:
        raise error

    monkeypatch.setattr(reads, "database", fail)
    return client().get("/api/home")


@pytest.mark.parametrize(
    ("error", "code", "said"),
    [
        (OperationalError("x", {}, Exception("hidden")), 503, NO_POSTGRES),
        (psycopg.OperationalError("hidden"), 503, NO_POSTGRES),
        (ProgrammingError("hidden", {}, Exception()), 503, OLD_SCHEMA),
        (MlteamError("the reason"), 400, "Not done: the reason"),
    ],
)
def test_errors_are_said_plainly_without_secrets(
    monkeypatch: pytest.MonkeyPatch, error: Exception, code: int, said: str
) -> None:
    reply = broken(monkeypatch, error)
    assert (reply.status_code, reply.json()) == (code, {"error": said})


def test_a_server_that_cannot_reach_postgres_says_so() -> None:
    reply = client().get("/api/home")
    assert (reply.status_code, reply.json()) == (503, {"error": NO_POSTGRES})


def test_what_does_not_exist_is_said() -> None:
    assert client().get("/api/no-such").json() == {"error": "There is no such address."}
    assert client().get("/api/runs/x").status_code == 422
    assert "run_id" in client().get("/api/runs/x").json()["error"]


def test_a_port_that_is_taken_is_said() -> None:
    first = server.listen(0)
    try:
        assert first.getsockname()[0] == "127.0.0.1"
        first.listen()
        with pytest.raises(MlteamError, match="is in use"):
            server.listen(first.getsockname()[1])
    finally:
        first.close()


def test_it_listens_on_this_computer_only() -> None:
    with server.listen(0) as sock:
        assert sock.family == socket.AF_INET and sock.getsockname()[0] == "127.0.0.1"
