"""Building the dashboard's app. npm is made up here; CI builds the real app."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentic_ml_team.ui import build


class Npm:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.ran: list[str] = []
        self.version = "v24.1.0"
        self.fails: str | None = None

    def __call__(self, command: list[str], **options: Any) -> Any:
        if command[1] == "--version":
            return SimpleNamespace(stdout=f"{self.version}\n", returncode=0)
        assert options["cwd"] == self.folder
        asked = " ".join(command[1:3])
        self.ran.append(asked)
        if asked == self.fails:
            return SimpleNamespace(stdout="a\nthe reason\n", returncode=1)
        if asked.startswith("ci"):
            (self.folder / "node_modules").mkdir(exist_ok=True)
        else:
            (self.folder / "dist").mkdir(exist_ok=True)
            (self.folder / "dist" / "index.html").write_text("built", encoding="utf-8")
        return SimpleNamespace(stdout="", returncode=0)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    for name in ("package.json", "package-lock.json", "src/App.tsx"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    return tmp_path


@pytest.fixture
def npm(folder: Path, monkeypatch: pytest.MonkeyPatch) -> Npm:
    made = Npm(folder)
    monkeypatch.setattr(subprocess, "run", made)
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    return made


def test_it_is_built_once_and_again_after_a_change(folder: Path, npm: Npm) -> None:
    said: list[str] = []
    for _ in range(2):
        assert build.ready(folder, said.append) == folder / "dist"
    assert npm.ran == ["ci --no-audit", "run build"]
    assert len(said) == 2

    (folder / "src" / "App.tsx").write_text("new", encoding="utf-8")
    build.ready(folder, said.append)
    assert npm.ran[2:] == ["run build"]  # What it is built with is the same.
    (folder / "package-lock.json").write_text("new", encoding="utf-8")
    build.ready(folder, said.append)
    assert npm.ran[3:] == ["ci --no-audit", "run build"]


def test_without_node_it_says_what_to_install(
    folder: Path, npm: Npm, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(build.BuildError, match=r"Install version 22 or later from https://nodejs"):
        build.ready(folder, print)
    assert npm.ran == []


def test_an_old_node_is_named(folder: Path, npm: Npm) -> None:
    npm.version = "v18.2.0"
    with pytest.raises(build.BuildError, match=r"needs Node.js 22 or later, and this is v18\.2\.0"):
        build.ready(folder, print)


def test_a_built_app_needs_no_node(folder: Path, npm: Npm, monkeypatch: pytest.MonkeyPatch) -> None:
    build.ready(folder, print)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    assert build.ready(folder, print) == folder / "dist"


def test_a_failed_build_says_why_and_is_done_again(folder: Path, npm: Npm) -> None:
    npm.fails = "run build"
    with pytest.raises(build.BuildError, match=r"(?s)npm run build.*failed.*the reason"):
        build.ready(folder, print)
    npm.fails = None
    build.ready(folder, print)
    assert npm.ran == ["ci --no-audit", "run build", "run build"]


def test_our_own_app_is_where_it_is_looked_for() -> None:
    assert (build.FRONTEND / "package-lock.json").is_file()
