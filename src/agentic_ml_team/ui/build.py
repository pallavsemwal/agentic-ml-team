"""Builds the React app in ``frontend/`` when it is missing or older than its source.

The built app is not in Git. What it was built from is kept beside it, as a hash of every source
file, so that pulling new code builds it again at the next ``mlteam ui``.
"""

import hashlib
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from agentic_ml_team.errors import MlteamError

# mlteam runs from its own checkout, as with its migrations.
FRONTEND = Path(__file__).parents[3] / "frontend"
LEAST_NODE = 22
_MADE = ("node_modules", "dist", "coverage")
_BUILT_FROM = ".built-from"
_INSTALLED_FROM = ".installed-from"

NO_NODE = (
    "the dashboard is built with Node.js, which is not installed. Install version "
    f"{LEAST_NODE} or later from https://nodejs.org, open a new terminal and repeat the command"
)


class BuildError(MlteamError):
    """The app cannot be built."""


def ready(folder: Path, say: Callable[[str], None]) -> Path:
    """The folder of the built app, which is built first if it has to be."""
    if not (folder / "package.json").is_file():
        raise BuildError("cannot find mlteam's frontend folder. Run mlteam from its own checkout")
    source, built = source_hash(folder), folder / "dist"
    if _read(built / _BUILT_FROM) == source and (built / "index.html").is_file():
        return built
    npm = _npm()
    lock = hashlib.sha256((folder / "package-lock.json").read_bytes()).hexdigest()
    installed = folder / "node_modules" / _INSTALLED_FROM
    if _read(installed) != lock:
        say("Installing what the dashboard is built with. This takes a minute, and only once...")
        _run([npm, "ci", "--no-audit", "--no-fund"], folder)
        installed.write_text(lock, encoding="utf-8")
    say("Building the dashboard...")
    _run([npm, "run", "build"], folder)
    (built / _BUILT_FROM).write_text(source, encoding="utf-8")
    return built


def source_hash(folder: Path) -> str:
    found = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        name = path.relative_to(folder)
        if name.parts[0] in _MADE or not path.is_file():
            continue
        found.update(name.as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return found.hexdigest()


def _read(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.is_file() else None


def _npm() -> str:
    node, npm = shutil.which("node"), shutil.which("npm")
    if node is None or npm is None:
        raise BuildError(NO_NODE)
    said = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip()
    major = said.removeprefix("v").partition(".")[0]
    if major.isdigit() and int(major) < LEAST_NODE:
        raise BuildError(
            f"the dashboard needs Node.js {LEAST_NODE} or later, and this is {said}. Install a "
            "newer one from https://nodejs.org"
        )
    return npm


def _run(command: list[str], folder: Path) -> None:
    # A limit that the build fits in, for a PC with little memory. The user's own wins.
    environment = {"NODE_OPTIONS": "--max-old-space-size=1024", **os.environ}
    done = subprocess.run(
        command,
        cwd=folder,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if done.returncode != 0:
        said = "\n".join(done.stdout.strip().splitlines()[-20:])
        raise BuildError(f"`{' '.join(['npm', *command[1:]])}` failed in {folder}:\n{said}")
