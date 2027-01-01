"""The dashboard's API as its page uses it, with a launcher that only notes what it is asked."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from starlette.testclient import TestClient

from agentic_ml_team.records import now
from agentic_ml_team.ui import server
from agentic_ml_team.ui.launcher import Command

KEY = "the-key-of-this-start"
PORT = 8765
ORIGIN = f"http://127.0.0.1:{PORT}"


class FakeCommands:
    """Starts nothing."""

    def __init__(self) -> None:
        self.started: list[Command] = []
        self.stopped: list[UUID] = []
        self.said = ""

    def start(self, name: str, args: Sequence[str], run_id: UUID | None) -> Command:
        of = None if run_id is None else str(run_id)
        self.started.append(Command(uuid4(), name, tuple(args), of, now(), "running"))
        return self.started[-1]

    def stop(self, command_id: UUID) -> bool:
        self.stopped.append(command_id)
        return True

    def all(self) -> list[Command]:
        return self.started[::-1]

    def find(self, command_id: UUID) -> Command | None:
        return next((one for one in self.started if one.id == command_id), None)

    def output(self, command_id: UUID) -> str:
        return self.said


def client(
    commands: FakeCommands | None = None,
    *,
    key: str = KEY,
    sent: str | None = KEY,
    raises: bool = False,
) -> TestClient:
    """``key``: the server's. ``sent``: what the page sends, or None for a page without one.
    ``raises``: an error of the server's own code fails the test with its traceback."""
    app = server.create_app(
        key=key, port=PORT, commands=commands or FakeCommands(), app_dir=Path("no-app")
    )
    headers: dict[str, Any] = {"origin": ORIGIN}
    if sent is not None:
        headers[server.KEY_HEADER] = sent.encode()  # As bytes, since it need not be ASCII.
    return TestClient(app, base_url=ORIGIN, headers=headers, raise_server_exceptions=raises)


def get(path: str) -> Any:
    """What the page would show. Every error fails the test."""
    reply = client(raises=True).get(f"/api{path}")
    assert reply.status_code == 200, reply.text
    return reply.json()


def tab(run_id: object, name: str) -> Any:
    return get(f"/runs/{run_id}/tabs/{name}")


def texts(reply: Any) -> str:
    """Every text and number in it, for what must or must not be on the page somewhere."""
    if isinstance(reply, dict):
        return "\n".join(map(texts, reply.values()))
    if isinstance(reply, list):
        return "\n".join(map(texts, reply))
    return str(reply)
