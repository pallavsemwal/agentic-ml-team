"""Starting runs: claim the run key in Postgres, then create the run directory.

A new run is recorded with its experiment, logical job and first attempt; a retry adds the
next attempt under the same logical job.
"""

import os
import shutil
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.frozen import require_rules
from agentic_ml_team.jobs import add_attempt, record_experiment
from agentic_ml_team.run_key import RunKey
from agentic_ml_team.spend import Caps, check_caps
from agentic_ml_team.store import Run, get_run, insert_run, retry_run
from agentic_ml_team.workspace import create_workspace


class RunError(MlteamError):
    """A run cannot be started, for a reason the user can act on."""


@dataclass(frozen=True)
class RunRequest:
    key: RunKey
    data: Path
    brief: str
    refs: tuple[str, ...]
    budget_usd: Decimal


@dataclass(frozen=True)
class StartedRun:
    run: Run
    directory: Path
    created: bool


def start_run(engine: Engine, runs_dir: Path, request: RunRequest, caps: Caps) -> StartedRun:
    """Create the run, or return the existing one with the same run key.

    The directory is created before the row is committed, so a recorded run always has one,
    and a second command with the same key waits here and then finds the first one's run.
    """
    key, run_id = str(request.key), uuid4()
    directory = runs_dir / str(run_id)
    with (
        removed_on_error(directory),
        Session(engine, expire_on_commit=False) as session,
        session.begin(),
    ):
        run = insert_run(
            session,
            run_id=run_id,
            run_key=key,
            data_hash=request.key.data_hash,
            brief=request.brief,
            budget_usd=request.budget_usd,
        )
        if run is None:
            run = _existing_run(session, request)
            return StartedRun(run, runs_dir / str(run.id), created=False)
        require_rules(session, request.key.data_hash)
        check_caps(session, run, caps)
        record_experiment(session, run, hypothesis=request.key.hypothesis, seed=request.key.seed)
        manifest = {
            "run_id": str(run_id),
            "run_key": key,
            "data": str(request.data),
            "data_sha256": request.key.data_hash,
            "brief": request.brief,
            "refs": list(request.refs),
            "budget_usd": str(request.budget_usd),
        }
        create_workspace(directory, run_key=key, manifest=manifest)
    return StartedRun(run, directory, created=True)


@contextmanager
def removed_on_error(directory: Path) -> Iterator[None]:
    """For making a run: without its row, its directory goes too."""
    try:
        yield
    except BaseException:
        _remove(directory)
        raise


def retry_failed_run(engine: Engine, runs_dir: Path, request: RunRequest, caps: Caps) -> StartedRun:
    """Start a failed or cancelled run's next attempt, keeping its key, ID and directory."""
    key = str(request.key)
    with Session(engine, expire_on_commit=False) as session, session.begin():
        run = retry_run(session, key)
        if run is None:
            raise RunError(f"there is no failed or cancelled run with run key {key}")
        _check_data(run, request)
        require_rules(session, request.key.data_hash)
        check_caps(session, run, caps)
        add_attempt(session, run)
    return StartedRun(run, runs_dir / str(run.id), created=False)


def _existing_run(session: Session, request: RunRequest) -> Run:
    run = get_run(session, str(request.key))
    _check_data(run, request)
    return run


def _check_data(run: Run, request: RunRequest) -> None:
    # The run key holds only the first 8 characters of the hash.
    if run.data_hash != request.key.data_hash:
        raise RunError(
            f"run key {run.run_key} already belongs to different data; rename the dataset"
        )


def _remove(directory: Path) -> None:
    def make_writable(function: Callable[..., Any], path: str, _: BaseException) -> None:
        # Git marks its object files read-only, which blocks deletion on Windows.
        os.chmod(path, stat.S_IWRITE)
        function(path)

    if directory.exists():
        shutil.rmtree(directory, onexc=make_writable)
