"""Command-line entry point."""

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated

import typer
from sqlalchemy import Engine
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.orm import Session

from agentic_ml_team import __version__
from agentic_ml_team.config import ConfigError, Settings, load_settings
from agentic_ml_team.execution import Executor
from agentic_ml_team.run_key import BASELINE_HYPOTHESIS, Rung, RunKey, dataset_name, hash_data
from agentic_ml_team.runs import RunError, RunRequest, retry_failed_run, start_run
from agentic_ml_team.store import ACTIVE, Run, RunStatus, connect, find_run
from agentic_ml_team.tracking import MlflowTracker, TrackingError
from agentic_ml_team.worker import DockerWorker, Limits, WorkerError
from agentic_ml_team.workspace import branch_name

app = typer.Typer(
    help="Agentic ML Team.", no_args_is_help=True, pretty_exceptions_show_locals=False
)


@app.callback()
def main() -> None:
    """Agentic ML Team."""


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


def _dollars(value: str) -> Decimal:
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise typer.BadParameter(f"{value!r} is not an amount") from None
    if not amount.is_finite() or not 0 < amount < 1_000_000:
        raise typer.BadParameter("must be more than 0 and less than 1,000,000")
    return amount


@app.command()
def run(
    data: Annotated[
        Path, typer.Option(exists=True, resolve_path=True, help="Data file or folder.")
    ],
    brief: Annotated[str, typer.Option(help="The problem, in plain language.")],
    refs: Annotated[
        list[str] | None,
        typer.Option(help="Reference repository or paper. Repeat for more than one."),
    ] = None,
    budget: Annotated[
        Decimal, typer.Option(parser=_dollars, metavar="USD", help="Most this run may spend.")
    ] = Decimal(10),
    seed: Annotated[int, typer.Option(min=0)] = 42,
    retry: Annotated[
        bool, typer.Option("--retry", help="Retry a failed or cancelled run.")
    ] = False,
) -> None:
    """Start a run and wait for it, or report the existing one for the same data and seed."""
    if not brief.strip():
        raise typer.BadParameter("must not be empty", param_hint="--brief")
    with _explain_errors():
        settings = load_settings()
        key = RunKey(dataset_name(data), hash_data(data), BASELINE_HYPOTHESIS, seed, Rung.FULL)
        request = RunRequest(key, data, brief, tuple(refs or ()), budget)
        start = retry_failed_run if retry else start_run
        engine = connect(settings.database_url.get_secret_value())
        started = start(engine, settings.runs_dir.resolve(), request)
        record = started.run

        if started.created:
            typer.echo("Created run")
        elif retry:
            typer.echo("Retrying run")
        else:
            typer.echo("Run already exists; nothing was created")
        typer.echo(f"  Run key:   {record.run_key}")
        typer.echo(f"  Run ID:    {record.id}")
        typer.echo(f"  Attempt:   {record.attempt}")
        typer.echo(f"  Directory: {started.directory}")
        typer.echo(f"  Branch:    {branch_name(record.run_key)}")
        if not started.created and (record.brief, record.budget_usd) != (brief, budget):
            typer.echo("Note: this run keeps its original brief and budget, not the ones given.")

        if record.status in ACTIVE:
            executor = _executor(settings, engine)
            limits = Limits(
                settings.worker_memory_mb, settings.worker_cpus, settings.worker_timeout_s
            )
            typer.echo("Running...")
            try:
                executor.submit(record.id, data, limits)
                record = executor.wait(record.id)
            except KeyboardInterrupt:
                typer.echo(f"Stopped waiting. To stop the run: mlteam cancel {record.id}")
                raise typer.Exit(130) from None
    _report(record)
    if record.status != RunStatus.SUCCEEDED:
        raise typer.Exit(1)


RunName = Annotated[str, typer.Argument(metavar="RUN", help="Run key or run ID.")]


@app.command()
def status(run: RunName) -> None:
    """Show a run's status."""
    with _explain_errors():
        executor, record = _open_run(run)
        record = executor.refresh(record.id)
    _report(record)


@app.command()
def logs(run: RunName) -> None:
    """Print the logs of a run's latest attempt."""
    with _explain_errors():
        executor, record = _open_run(run)
        typer.echo(executor.logs(executor.refresh(record.id)), nl=False)


@app.command()
def cancel(run: RunName) -> None:
    """Stop a run."""
    with _explain_errors():
        executor, record = _open_run(run)
        ended = executor.refresh(record.id).status not in ACTIVE
        record = executor.cancel(record.id)
    _report(record)
    if ended or record.status != RunStatus.CANCELLED:
        raise _fail("the run had already ended")


@app.command()
def publish(run: RunName) -> None:
    """Copy an ended run's results to MLflow, if that has not happened yet."""
    with _explain_errors():
        executor, record = _open_run(run)
        if record.status in ACTIVE:
            raise RunError("the run has not ended yet")
        executor.publish(record)
    typer.echo("The run's results are in MLflow")


def _open_run(name: str) -> tuple[Executor, Run]:
    settings = load_settings()
    engine = connect(settings.database_url.get_secret_value())
    with Session(engine) as session:
        record = find_run(session, name)
    if record is None:
        raise RunError(f"there is no run with run key or run ID {name}")
    return _executor(settings, engine), record


def _executor(settings: Settings, engine: Engine) -> Executor:
    return Executor(
        engine,
        DockerWorker(),
        MlflowTracker(settings.mlflow_url),
        settings.runs_dir.resolve(),
        warn=lambda message: typer.echo(f"Warning: {message}", err=True),
    )


def _report(record: Run) -> None:
    reason = f": {record.status_reason}" if record.status_reason else ""
    typer.echo(f"Status: {record.status}{reason} (attempt {record.attempt})")


@contextmanager
def _explain_errors() -> Iterator[None]:
    try:
        yield
    except (ConfigError, RunError, TrackingError, WorkerError, ValueError, OSError) as error:
        raise _fail(str(error)) from error
    except subprocess.CalledProcessError as error:
        raise _fail(f"could not create the run's Git repo: {error.stderr.strip()}") from error
    except OperationalError as error:
        raise _fail(
            "cannot connect to Postgres. Check MLTEAM_DATABASE_URL, "
            "and start Postgres with: docker compose up -d --wait"
        ) from error
    except ProgrammingError as error:
        raise _fail(
            "the database schema is out of date. Update it with: uv run alembic upgrade head"
        ) from error


def _fail(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(1)
