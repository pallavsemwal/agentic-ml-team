"""Every GET of the API. Nothing here can write: its connection to Postgres is read-only."""

from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import Engine, event, select
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.orm import Session
from sqlalchemy.pool import ConnectionPoolEntry

from agentic_ml_team import approvals
from agentic_ml_team.cli import _backend, _gpu
from agentic_ml_team.config import Settings, load_settings
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.execution import read_job_logs, read_logs
from agentic_ml_team.kaggle_data import load_kaggle_settings
from agentic_ml_team.notebook import EntryKind
from agentic_ml_team.records import clean
from agentic_ml_team.run_key import dataset_name
from agentic_ml_team.schema import check_schema
from agentic_ml_team.store import Attempt, Experiment, LlmCall, LogicalJob, connect
from agentic_ml_team.ui import history, live, queries, try_view, views
from agentic_ml_team.ui.launcher import Commands
from agentic_ml_team.ui.views import Json

_TABLES = (".csv", ".parquet")


@lru_cache(maxsize=4)
def _engine(url: str) -> Engine:
    engine = connect(url, read_only=True)
    event.listen(engine, "connect", _in_utc)
    return engine


def _in_utc(connection: DBAPIConnection, _: ConnectionPoolEntry) -> None:
    """Have Postgres give times in UTC wherever it runs. The browser shows them in its own zone."""
    connection.cursor().execute("SET TIME ZONE 'UTC'")
    connection.commit()


def database(settings: Settings) -> Engine:
    """Checked at each request, as the page can stay open while the database is updated."""
    engine = _engine(settings.database_url.get_secret_value())
    check_schema(engine)
    return engine


def missing(what: str) -> HTTPException:
    return HTTPException(404, f"There is no such {what}.")


def router(commands: Commands) -> APIRouter:
    api = APIRouter()

    def run_of(run_id: UUID) -> tuple[Engine, queries.RunView]:
        engine = database(load_settings())
        view = queries.load_run(engine, run_id)
        if view is None:
            raise missing("run")
        return engine, view

    def rows_of(name: str, version: str | None = None) -> tuple[Engine, list[queries.RunRow]]:
        engine = database(load_settings())
        rows = history.on_dataset(queries.list_runs(engine), name, version)
        if not rows:
            raise missing("dataset")
        return engine, rows

    @api.get("/session")
    def session() -> Json:
        """What the forms need: where things run, the caps, and the data on this machine."""
        settings = load_settings()
        return {
            "gpu": _gpu(settings),
            "worker": settings.worker_backend,
            "run_cap_usd": float(settings.run_cap_usd),
            "month_cap_usd": float(settings.month_cap_usd),
            "gpu_cap_h": settings.gpu_cap_h,
            "mlflow": settings.mlflow_url is not None,
            "refresh_s": settings.ui_refresh_s,
            "idle_refresh_s": settings.ui_idle_refresh_s,
            "data": data_paths(load_kaggle_settings().data_dir),
        }

    @api.get("/home")
    def home() -> Json:
        engine = database(load_settings())
        rows = queries.list_runs(engine)
        return {
            "waiting": [views.pending(item) for item in approvals.all_waiting(engine)],
            "running": [_running(engine, row) for row in rows if row.driven],
            "latest": views.run_row(rows[0]) if rows else None,
            "datasets": history.datasets(engine, rows),
        }

    # Datasets.

    @api.get("/datasets/{name}")
    def dataset(name: str) -> Json:
        engine, rows = rows_of(name)
        return history.dataset(engine, rows, name)

    @api.get("/datasets/{name}/history")
    def dataset_history(name: str) -> Json:
        return history.history(*rows_of(name))

    @api.get("/datasets/{name}/notebook")
    def dataset_notebook(
        name: str,
        words: str = "",
        kind: EntryKind | None = None,
        limit: int | None = Query(None, ge=1),
    ) -> Json:
        engine, rows = rows_of(name)
        most = limit or load_settings().notebook_limit
        return history.notebook_of(engine, rows, words=words, kind=kind, limit=most)

    @api.get("/datasets/{name}/versions/{version}")
    def dataset_version(name: str, version: str) -> Json:
        return history.version(*rows_of(name, version), name)

    # One run.

    @api.get("/runs/{run_id}")
    def run(run_id: UUID) -> Json:
        return views.run_page(*run_of(run_id))

    @api.get("/runs/{run_id}/rounds/{number}/nodes/{name}")
    def node(run_id: UUID, number: int, name: str) -> Json:
        """Round 0 has the steps before the rounds."""
        engine, view = run_of(run_id)
        found = views.node(engine, view, number, name)
        if found is None:
            raise missing("step")
        return found

    tabs: dict[str, Callable[[Engine, queries.RunView], Json]] = {
        "steps": lambda _, view: views.steps(view),
        "agents": lambda _, view: views.agents(view),
        "scores": views.scores,
        "groups": lambda _, view: views.groups(view),
        "champions": views.champions,
        "folds": lambda _, view: views.folds(view),
        "problems": lambda _, view: views.problems(view),
        "notebook": lambda _, view: {"entries": [views.found_row(one) for one in view.entries]},
    }

    @api.get("/runs/{run_id}/tabs/{name}")
    def tab(run_id: UUID, name: str) -> Json:
        if name not in tabs:
            raise missing("view")
        return tabs[name](*run_of(run_id))

    @api.get("/runs/{run_id}/calls/{call_id}")
    def call(run_id: UUID, call_id: UUID) -> Json:
        with Session(database(load_settings())) as session:
            found = session.get(LlmCall, call_id)
            if found is None or found.run_id != run_id:
                raise missing("call")
            return views.call_texts(found)

    @api.get("/runs/{run_id}/log")
    def live_log(run_id: UUID) -> Json:
        """The log of the job that runs now, as far as it got."""
        _, view = run_of(run_id)
        return job_log(load_settings(), view)

    @api.get("/runs/{run_id}/attempts/{number}/log")
    def attempt_log(run_id: UUID, number: int) -> Json:
        _, view = run_of(run_id)
        attempt = next((a.record for a in view.attempts if a.record.number == number), None)
        if attempt is None:
            raise missing("attempt")
        settings = load_settings()
        worker = _backend(settings).worker
        text = read_logs(worker, settings.runs_dir.resolve(), run_id, attempt)
        return _end_of(text, settings.ui_log_chars, "The job has left no logs.")

    @api.get("/runs/{run_id}/jobs/{attempt_id}/log")
    def fit_log(run_id: UUID, attempt_id: UUID) -> Json:
        """The log of any of the run's jobs, such as one fold."""
        settings = load_settings()
        with Session(database(settings), expire_on_commit=False) as session:
            found = session.execute(
                select(LogicalJob, Attempt, Experiment)
                .join(Attempt, Attempt.logical_job_id == LogicalJob.id)
                .join(Experiment, Experiment.id == LogicalJob.experiment_id)
                .where(Attempt.id == attempt_id, Experiment.run_id == run_id)
            ).one_or_none()
        if found is None:
            raise missing("job")
        job, attempt, experiment = found
        worker, runs_dir = _backend(settings).worker, settings.runs_dir.resolve()
        text = read_job_logs(worker, runs_dir, run_id, job, attempt, experiment)
        return _end_of(text, settings.ui_log_chars, "The job has left no logs.")

    # One try.

    @api.get("/runs/{run_id}/tries/{name}")
    def one_try(run_id: UUID, name: str) -> Json:
        engine, view = run_of(run_id)
        found = try_view.page(engine, view, name)
        if found is None:
            raise missing("try")
        return found

    @api.get("/runs/{run_id}/tries/{name}/code")
    def code(run_id: UUID, name: str, against: UUID | None = None) -> Json:
        engine, view = run_of(run_id)
        found = try_view.code(engine, view, name, against)
        if found is None:
            raise missing("try")
        return found

    # What the dashboard started.

    @api.get("/commands")
    def started() -> Json:
        return {"commands": [command.row() for command in commands.all()]}

    @api.get("/commands/{command_id}")
    def command(command_id: UUID) -> Json:
        found = commands.find(command_id)
        if found is None:
            raise missing("command")
        text = commands.output(command_id)
        return found.row() | _end_of(text, load_settings().ui_log_chars, "It has said nothing yet.")

    return api


def _running(engine: Engine, row: queries.RunRow) -> Json:
    """A run that some command is working on, with the step it is at."""
    view = queries.load_run(engine, row.run.id)
    assert view is not None
    said = views.run_page(engine, view)
    return {name: said[name] for name in ("run", "headline", "now", "facts")}


def _end_of(text: str, most: int, empty: str) -> Json:
    """The end of a log, without secrets."""
    return {"text": clean(text)[-most:] or empty, "cut": len(text) > most}


def job_log(settings: Settings, view: queries.RunView) -> Json:
    """What is said where the log would be, if there is none or it cannot be read."""
    job = view.jobs[-1] if view.jobs else None
    if job is None:
        doing = "No command is running it." if view.current is None else view.current.doing
        return {"job": None, "text": f"No job of the run has a log now. {doing}", "cut": False}
    try:
        text = live_text(settings, view, job)
    except MlteamError as error:
        text = f"The log cannot be read: {error}"
    empty = "The job has written nothing yet."
    return {"job": job.label} | _end_of(text, settings.ui_live_log_chars, empty)


def live_text(settings: Settings, view: queries.RunView, running: live.RunningJob) -> str:
    return read_job_logs(
        _backend(settings).worker, settings.runs_dir.resolve(), view.row.run.id,
        running.job, running.attempt, running.experiment,
    )  # fmt: skip


def data_paths(folder: Path) -> list[Json]:
    """The data that is here, to pick from: a retrieval dataset's folder, or a table's file."""
    if not folder.is_dir():
        return []
    found: list[Path] = []
    for path in sorted(folder.iterdir()):
        if path.is_dir() and (path / "queries.parquet").is_file():
            found.append(path)
        elif path.is_dir():
            found += _tables(sorted(path.iterdir()))
        else:
            found += _tables([path])
    return [
        {"name": _named(path), "path": str(path.resolve()), "retrieval": path.is_dir()}
        for path in found
    ]


def _tables(paths: Sequence[Path]) -> list[Path]:
    return [path for path in paths if path.is_file() and path.suffix.lower() in _TABLES]


def _named(path: Path) -> str:
    try:
        return dataset_name(path)
    except ValueError:  # A name that no run can have.
        return path.name
