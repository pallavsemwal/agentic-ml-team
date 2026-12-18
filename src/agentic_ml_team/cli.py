"""Command-line entry point."""

import subprocess
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated

import typer
from sqlalchemy.exc import OperationalError, ProgrammingError

from agentic_ml_team import __version__
from agentic_ml_team.config import ConfigError, load_settings
from agentic_ml_team.run_key import BASELINE_HYPOTHESIS, Rung, RunKey, dataset_name, hash_data
from agentic_ml_team.runs import RunError, RunRequest, retry_failed_run, start_run
from agentic_ml_team.store import connect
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
    retry: Annotated[bool, typer.Option("--retry", help="Try a failed run again.")] = False,
) -> None:
    """Start a run, or report the existing one for the same data and seed."""
    if not brief.strip():
        raise typer.BadParameter("must not be empty", param_hint="--brief")
    try:
        settings = load_settings()
        key = RunKey(dataset_name(data), hash_data(data), BASELINE_HYPOTHESIS, seed, Rung.FULL)
        request = RunRequest(key, data, brief, tuple(refs or ()), budget)
        start = retry_failed_run if retry else start_run
        engine = connect(settings.database_url.get_secret_value())
        started = start(engine, settings.runs_dir.resolve(), request)
    except (ConfigError, RunError, ValueError, OSError) as error:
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

    record = started.run
    if started.created:
        typer.echo("Created run")
    elif retry:
        typer.echo("Retrying run")
    else:
        typer.echo("Run already exists; nothing was created")
    typer.echo(f"  Run key:   {record.run_key}")
    typer.echo(f"  Run ID:    {record.id}")
    typer.echo(f"  Status:    {record.status} (attempt {record.attempt})")
    typer.echo(f"  Directory: {started.directory}")
    typer.echo(f"  Branch:    {branch_name(record.run_key)}")
    if not started.created and (record.brief, record.budget_usd) != (brief, budget):
        typer.echo("Note: this run keeps its original brief and budget, not the ones given.")


def _fail(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(1)
