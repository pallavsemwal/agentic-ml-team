"""Command-line entry point."""

import typer

from agentic_ml_team import __version__

app = typer.Typer(help="Agentic ML Team.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Agentic ML Team."""


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)
