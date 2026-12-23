"""Run directories. Each one is its own Git repo, with a branch for the run."""

import json
import os
import subprocess
from pathlib import Path
from typing import Any


def branch_name(run_key: str) -> str:
    return f"run/{run_key}"


def create_workspace(directory: Path, *, run_key: str, manifest: dict[str, Any]) -> None:
    directory.mkdir(parents=True)
    (directory / "run.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    (directory / ".gitignore").write_text(
        "/inputs/\n/logs/\n/outputs/\n", encoding="utf-8", newline="\n"
    )
    _git(directory, "init", "--quiet", "--initial-branch=main")
    _git(directory, "add", "run.json", ".gitignore")
    _git(directory, "commit", "--quiet", "--no-verify", "--message", f"Start run {run_key}")
    _git(directory, "switch", "--quiet", "--create", branch_name(run_key))


def _git(directory: Path, *args: str) -> None:
    # Inherited GIT_* variables (set inside Git hooks, for example) would point at another repo.
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    identity = ["-c", "user.name=mlteam", "-c", "user.email=mlteam@localhost"]
    subprocess.run(
        ["git", *identity, "-c", "commit.gpgsign=false", *args],
        cwd=directory,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
