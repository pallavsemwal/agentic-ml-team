"""Commands in processes of their own, which outlive the dashboard. Only ``mlteam version`` and
commands made up here are started.
"""

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from uuid import UUID

import pytest

from agentic_ml_team.ui import launcher
from agentic_ml_team.ui.launcher import BusyError, Command, Processes

RUN = UUID(int=7)

# ``python -m`` runs the launcher with this beside it: an ``mlteam`` whose command only waits.
WAITS = """
import time, typer
app = typer.Typer()
@app.command()
def improve(run: str):
    print("improving", run, flush=True)
    try:
        while True:
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("stopping cleanly", flush=True)
        raise SystemExit(130)
@app.command()
def fail():
    raise SystemExit("it broke")
@app.command()
def crash():
    raise RuntimeError("it broke")
"""


@pytest.fixture
def processes(tmp_path: Path) -> Processes:
    return Processes(tmp_path, lost_after_s=60)


def until(processes: Processes, command: Command, is_so: Callable[[Command], bool]) -> Command:
    for _ in range(600):
        found = processes.find(command.id)
        assert found is not None
        if is_so(found):
            return found
        time.sleep(0.1)
    raise AssertionError(processes.output(command.id))


@pytest.mark.slow
def test_a_command_runs_by_itself_and_leaves_what_it_said(
    processes: Processes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = processes.start("version", [], None)
    assert command.state == "running"
    ended = until(processes, command, lambda one: one.state != "running")
    assert (ended.state, ended.exit_code) == ("done", 0) and ended.ended is not None
    assert processes.output(command.id).strip()
    # A dashboard that starts later finds it.
    assert Processes(tmp_path, lost_after_s=60).all() == [ended]


@pytest.fixture
def waits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Puts another ``mlteam`` in the place of ours, in the started process only."""
    (tmp_path / "made_up_cli.py").write_text(WAITS, encoding="utf-8")
    (tmp_path / "sitecustomize.py").write_text(
        "import sys, made_up_cli\nsys.modules['agentic_ml_team.cli'] = made_up_cli\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))


@pytest.mark.slow
def test_a_command_is_started_once_and_stops_as_with_ctrl_c(
    processes: Processes, waits: None
) -> None:
    command = processes.start("improve", [str(RUN)], RUN)
    for _ in range(2):
        with pytest.raises(BusyError, match="already running"):
            processes.start("improve", ["with other options"], RUN)
    until(processes, command, lambda one: "improving" in processes.output(one.id))

    assert processes.stop(command.id)

    ended = until(processes, command, lambda one: one.state != "running")
    assert (ended.state, ended.exit_code) == ("stopped", 130)
    assert "stopping cleanly" in processes.output(command.id)
    assert not processes.stop(command.id)
    assert processes.all() == [ended]


@pytest.mark.slow
@pytest.mark.parametrize("name", ["fail", "crash"])
def test_a_command_that_fails_says_so(processes: Processes, waits: None, name: str) -> None:
    ended = until(processes, processes.start(name, [], None), lambda one: one.state != "running")
    assert (ended.state, ended.exit_code) == ("failed", 1)
    assert "it broke" in processes.output(ended.id)


def test_what_is_started_has_no_window_no_input_and_no_key(
    processes: Processes, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[tuple[list[str], dict[str, object]]] = []

    def popen(command: list[str], **options: object) -> None:
        started.append((command, options))

    monkeypatch.setattr(subprocess, "Popen", popen)
    command = processes.start("run", ["--brief=a; b", "--data=x"], None)
    [(line, options)] = started
    assert line[:3] == [sys.executable, "-m", "agentic_ml_team.ui.launcher"] and len(line) == 4
    assert (options["stdin"], options["start_new_session"]) == (subprocess.DEVNULL, True)
    assert "shell" not in options
    asked = json.loads((Path(line[3]) / launcher.ASKED).read_text(encoding="utf-8"))
    assert (asked["name"], asked["args"]) == ("run", ["--brief=a; b", "--data=x"])
    assert command.args == ("--brief=a; b", "--data=x")

    # The same again is refused, and other data is another run.
    with pytest.raises(BusyError):
        processes.start("run", ["--brief=a; b", "--data=x"], None)
    processes.start("run", ["--brief=a; b", "--data=y"], None)


def test_a_process_that_gives_no_sign_of_life_is_lost(
    processes: Processes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "Popen", lambda *_, **__: None)
    command = processes.start("improve", [str(RUN)], RUN)
    old = time.time() - 61
    os.utime(tmp_path / launcher.FOLDER / str(command.id) / launcher.ALIVE, (old, old))
    found = processes.find(command.id)
    assert found is not None and (found.state, found.exit_code) == ("lost", None)
    assert not processes.stop(command.id)
    processes.start("improve", [str(RUN)], RUN)  # It is not in the way.


def test_other_folders_are_left_out(processes: Processes, tmp_path: Path) -> None:
    assert processes.all() == []
    (tmp_path / launcher.FOLDER / "not ours").mkdir(parents=True)
    assert processes.all() == [] and processes.find(RUN) is None and processes.output(RUN) == ""
