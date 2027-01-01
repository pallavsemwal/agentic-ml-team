"""Commands that the dashboard starts: each is an ``mlteam`` command in a process of its own.

So a click does what the command line does, with its checks, and goes on when the page is closed or
``mlteam ui`` is stopped. Each has a folder under ``runs/.ui`` with what was asked, what it printed
and how it ended, and that is all that the dashboard knows of it. A later start finds them again.

The process is this module itself (``python -m agentic_ml_team.ui.launcher <folder>``). It runs the
command, and beside it a thread that says that the process is alive, and turns a request to stop
into what Ctrl+C does in a terminal: finished steps are kept, and the command can be repeated.
"""

import _thread
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID, uuid4

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.local_job import NO_WINDOW
from agentic_ml_team.records import now

FOLDER = ".ui"
ASKED, OUTPUT, ALIVE, STOP, ENDED = "asked.json", "output.log", "alive", "stop", "ended.json"
BEAT_S = 1.0
STOPPED = 130  # What a shell gives a command that Ctrl+C ended.


class BusyError(MlteamError):
    """The same is being done already."""


@dataclass(frozen=True)
class Command:
    id: UUID
    name: str  # Such as "improve".
    args: tuple[str, ...]  # Without its name.
    run_id: str | None
    started: datetime
    state: str  # running, done, failed, stopped or lost.
    exit_code: int | None = None
    ended: datetime | None = None

    def row(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "name": self.name,
            "args": list(self.args),
            "run_id": self.run_id,
            "started": self.started,
            "state": self.state,
            "exit_code": self.exit_code,
            "ended": self.ended,
        }


class Commands(Protocol):
    def start(self, name: str, args: Sequence[str], run_id: UUID | None) -> Command:
        """Raises BusyError if a command like it is running."""
        ...

    def stop(self, command_id: UUID) -> bool:
        """Ask it to stop, as Ctrl+C does. False if it is not running."""
        ...

    def all(self) -> list[Command]:
        """Newest first."""
        ...

    def find(self, command_id: UUID) -> Command | None: ...

    def output(self, command_id: UUID) -> str: ...


class Processes:
    """The real ones."""

    def __init__(self, runs_dir: Path, *, lost_after_s: float) -> None:
        self._root = runs_dir.resolve() / FOLDER
        self._lost_after_s = lost_after_s
        self._lock = threading.Lock()

    def start(self, name: str, args: Sequence[str], run_id: UUID | None) -> Command:
        of = None if run_id is None else str(run_id)
        with self._lock:  # So that a double click starts one.
            for other in self.all():
                if other.state != "running" or other.name != name:
                    continue
                if other.run_id == of and (of is not None or other.args == tuple(args)):
                    raise BusyError(f"mlteam {name} is already running from this dashboard")
            command_id = uuid4()
            folder = self._root / str(command_id)
            folder.mkdir(parents=True)
            asked = {"name": name, "args": list(args), "run_id": of, "started": now().isoformat()}
            (folder / ALIVE).touch()
            (folder / ASKED).write_text(json.dumps(asked), encoding="utf-8")
            with (folder / OUTPUT).open("wb") as output:
                subprocess.Popen(
                    [sys.executable, "-m", "agentic_ml_team.ui.launcher", str(folder)],
                    env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,  # So that it outlives mlteam ui and its terminal.
                    creationflags=NO_WINDOW,
                )
        found = self.find(command_id)
        assert found is not None
        return found

    def stop(self, command_id: UUID) -> bool:
        found = self.find(command_id)
        if found is None or found.state != "running":
            return False
        (self._root / str(command_id) / STOP).touch()
        return True

    def all(self) -> list[Command]:
        if not self._root.is_dir():
            return []
        found = [self._read(folder) for folder in self._root.iterdir()]
        return sorted((c for c in found if c is not None), key=lambda c: c.started, reverse=True)

    def find(self, command_id: UUID) -> Command | None:
        return self._read(self._root / str(command_id))

    def output(self, command_id: UUID) -> str:
        path = self._root / str(command_id) / OUTPUT
        return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""

    def _read(self, folder: Path) -> Command | None:
        try:
            asked = json.loads((folder / ASKED).read_text(encoding="utf-8"))
            command_id = UUID(folder.name)
            quiet = time.time() - (folder / ALIVE).stat().st_mtime
        except (OSError, ValueError):
            return None  # It is being made, or is not ours.
        ended: dict[str, Any] = {}
        try:
            ended = json.loads((folder / ENDED).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = "running" if quiet < self._lost_after_s else "lost"
        else:
            state = {0: "done", STOPPED: "stopped"}.get(ended["exit_code"], "failed")
        at = ended.get("at")
        return Command(
            id=command_id,
            name=asked["name"],
            args=tuple(asked["args"]),
            run_id=asked["run_id"],
            started=datetime.fromisoformat(asked["started"]),
            state=state,
            exit_code=ended.get("exit_code"),
            ended=None if at is None else datetime.fromisoformat(at),
        )


# In the process of the command.


def _watch(folder: Path, done: threading.Event) -> None:
    while not done.wait(BEAT_S):
        (folder / ALIVE).touch()
        if (folder / STOP).exists():
            (folder / STOP).unlink()  # So that it can be asked again.
            _thread.interrupt_main()


def run(folder: Path) -> int:
    asked = json.loads((folder / ASKED).read_text(encoding="utf-8"))
    done = threading.Event()
    threading.Thread(target=_watch, args=(folder, done), daemon=True).start()
    code = 1
    try:
        from agentic_ml_team.cli import app

        app([asked["name"], *asked["args"]], prog_name="mlteam")
    except SystemExit as ended:
        if isinstance(ended.code, str):
            print(ended.code, file=sys.stderr, flush=True)
        code = ended.code if isinstance(ended.code, int) else int(ended.code is not None)
    except KeyboardInterrupt:
        code = STOPPED
    except Exception:
        traceback.print_exc()  # Before the file that says it has ended, so that no one misses it.
    finally:
        done.set()
        part = folder / f"{ENDED}.part"
        part.write_text(json.dumps({"exit_code": code, "at": now().isoformat()}), encoding="utf-8")
        part.replace(folder / ENDED)
    return code


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1])))
