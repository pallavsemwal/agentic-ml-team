"""Command-line entry point."""

import getpass
import os
import secrets
import socket
import subprocess
import sys
import threading
import webbrowser
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any
from uuid import UUID

import psycopg
import typer
from sqlalchemy import Engine, select
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.orm import Session

from agentic_ml_team import __version__, notebook
from agentic_ml_team.approvals import (
    Verdict,
    decide,
    describe,
    how_to_answer,
    waiting_requests,
    withdraw_waiting,
)
from agentic_ml_team.baseline import OVERHEAD_S, Options
from agentic_ml_team.config import ConfigError, Settings, load_settings
from agentic_ml_team.errors import NO_POSTGRES, OLD_SCHEMA, MlteamError
from agentic_ml_team.execution import Executor
from agentic_ml_team.jobs import current
from agentic_ml_team.local import WARNING, LocalPackages, LocalWorker
from agentic_ml_team.modal_worker import ModalWorker, RoutedWorker, usd_per_hour
from agentic_ml_team.packages import (
    build_either,
    hand_built_hypothesis,
    neural_base_image,
    prepare_environment,
    read_hand_built,
    resolve_package,
)
from agentic_ml_team.run_key import BASELINE_HYPOTHESIS, Rung, RunKey, dataset_name, hash_data
from agentic_ml_team.runs import RunError, RunRequest, retry_failed_run, start_run
from agentic_ml_team.schema import open_database
from agentic_ml_team.spend import Caps, gpu_seconds
from agentic_ml_team.store import (
    ACTIVE,
    Champion,
    EvaluationRules,
    Experiment,
    Outcome,
    Run,
    RunStatus,
    Score,
    Training,
    find_run,
)
from agentic_ml_team.tracking import MlflowTracker
from agentic_ml_team.worker import DockerWorker, Limits, Worker
from agentic_ml_team.workspace import branch_name

if TYPE_CHECKING:
    from agentic_ml_team import diagnostics, graph, llm
    from agentic_ml_team.cross_validation import Report
    from agentic_ml_team.evaluator import Evaluator
    from agentic_ml_team.modal_worker import Gpu
    from agentic_ml_team.neural import NeuralSettings
    from agentic_ml_team.query_diagnostics import QueryReport


class GpuBackend(StrEnum):
    LOCAL = "local"
    MODAL = "modal"


# Where the dashboard finds the key that its link must have.
UI_KEY = "MLTEAM_UI_KEY"

app = typer.Typer(
    help="Agentic ML Team.", no_args_is_help=True, pretty_exceptions_show_locals=False
)


@app.callback()
def main() -> None:
    """Agentic ML Team."""


data_app = typer.Typer(help="Datasets.", no_args_is_help=True)
app.add_typer(data_app, name="data")


@data_app.command("fetch")
def data_fetch(
    dataset: Annotated[
        str,
        typer.Argument(
            help="Kaggle competition, as in its URL; adult or bank, from UCI; or fiqa, from BEIR."
        ),
    ],
    overwrite: Annotated[
        bool,
        typer.Option(
            help="Replace fetched files you changed locally, and local files with the same "
            "name as a new fetched file."
        ),
    ] = False,
) -> None:
    """Download a dataset's files and record their version.

    That is a Kaggle competition, or one that needs no key: adult (Adult Income) or bank (Bank
    Marketing) from UCI, or fiqa (FiQA-2018, for retrieval) from BEIR.

    Files you add to the folder are kept. Fetched files you changed stop the fetch unless
    --overwrite is given.
    """
    from agentic_ml_team.beir_data import FIQA, fetch_fiqa
    from agentic_ml_team.kaggle_data import fetch, load_kaggle_settings
    from agentic_ml_team.uci_data import ADULT, BANK, fetch_adult, fetch_bank

    with _explain_errors():
        settings = load_kaggle_settings()
        without_key = {ADULT: fetch_adult, BANK: fetch_bank, FIQA: fetch_fiqa}
        if fetch_known := without_key.get(dataset):
            fetched = fetch_known(
                settings.data_dir, timeout_s=settings.kaggle_timeout_s, overwrite=overwrite
            )
        else:
            fetched = fetch(settings, dataset, overwrite=overwrite)
    typer.echo(f"Fetched {dataset} into {fetched.folder}")
    for name, digest in fetched.files.items():
        typer.echo(f"  {name}  sha256 {digest[:12]}")
    for label, names in (
        ("Restored missing", fetched.restored),
        ("Overwrote local changes to", fetched.replaced),
        (f"Removed, no longer on {fetched.source}", fetched.removed),
        ("Kept local files", fetched.kept),
    ):
        if names:
            typer.echo(f"{label}: {', '.join(names)}")
    if fetched.previous is None:
        typer.echo(f"Version: {fetched.version[:12]}")
    elif fetched.previous == fetched.version and not (fetched.restored or fetched.replaced):
        typer.echo(f"Version: {fetched.version[:12]} (unchanged)")
    elif fetched.previous == fetched.version:
        typer.echo(
            f"Version: {fetched.version[:12]} (unchanged on {fetched.source}; local files repaired)"
        )
    else:
        typer.echo(
            f"Version: {fetched.version[:12]}, changed from {fetched.previous[:12]}. "
            "Data frozen at the old version keeps its rules; freeze the new files to use them"
        )


models_app = typer.Typer(help="Pretrained models that jobs start from.", no_args_is_help=True)
app.add_typer(models_app, name="models")


@models_app.command("fetch")
def models_fetch(
    model: Annotated[str, typer.Argument(help="Such as bge-small-en-v1.5.")],
    overwrite: Annotated[
        bool, typer.Option(help="Replace files of the model that changed locally.")
    ] = False,
) -> None:
    """Download a pretrained model into the model cache, which jobs see read-only.

    Only models that mlteam lists can be fetched, each at a fixed revision with known hashes.
    """
    from agentic_ml_team.model_cache import fetch_model, load_model_settings

    with _explain_errors():
        settings = load_model_settings()
        fetched = fetch_model(
            settings.models_dir, model, timeout_s=settings.models_timeout_s, overwrite=overwrite
        )
    typer.echo(f"Fetched {model} into {fetched.folder}")
    typer.echo(f"Version: {fetched.version[:12]}")


@app.command("gpu-check")
def gpu_check(
    on: Annotated[
        GpuBackend,
        typer.Option("--on", help="Where: this machine's GPU, or modal, which costs some cents."),
    ] = GpuBackend.LOCAL,
) -> None:
    """Run a smoke job that encodes 10,000 passages on the GPU, and report its time and memory.

    Needs the model cache: mlteam models fetch bge-small-en-v1.5. Needs Docker, unless it runs on
    Modal. The first time, it builds the neural base image, which is several GB.
    """
    from agentic_ml_team import gpu_check as check
    from agentic_ml_team.model_cache import load_model_settings
    from agentic_ml_team.packages import neural_base_image

    with _explain_errors():
        models_dir = load_model_settings().models_dir
        if on is GpuBackend.LOCAL:
            report = check.gpu_check(DockerWorker(), neural_base_image(), models_dir)
        else:
            settings = load_settings()
            modal = _modal(settings)
            typer.echo(f"On Modal, with an {settings.modal_gpu}. This uses your Modal credit")
            report = check.gpu_check(modal, modal.prepare(), models_dir)
            rate = usd_per_hour(settings.modal_gpu, check.LIMITS)
            report["cost_usd"] = f"{rate * Decimal(report['job_s']) / 3600:.4f}"
    for name, value in report.items():
        typer.echo(f"  {name}: {value}")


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
    brief: Annotated[
        str | None,
        typer.Option(help="The problem, in plain language. Required without --baseline."),
    ] = None,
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
    package: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            file_okay=False,
            resolve_path=True,
            help="Use this hand-built model package, a folder with predict.py and "
            "requirements.txt, instead of the agents' baseline.",
        ),
    ] = None,
    baseline: Annotated[
        str | None,
        typer.Option(
            metavar="RUN",
            help="Reuse the finished baseline of this run, a run key or run ID, and train nothing. "
            "For a retrieval dataset. The brief and the seed are that run's.",
        ),
    ] = None,
) -> None:
    """Start a run and wait for it, or report the existing one for the same data and seed.

    With --package, the run uses a hand-built model package and no agents.

    A folder with queries is a retrieval dataset, such as fiqa. Its baseline is mlteam's own
    fine-tune, which needs the GPU, and no agents.

    With --baseline, the run gets a copy of a baseline that another run finished, for a new campaign
    with mlteam improve. Its tries may train on another GPU than the baseline did
    (MLTEAM_GPU_BACKEND). They are scored as the baseline was.
    """
    if baseline is not None:
        if brief is not None or refs or retry or package is not None or seed != 42:
            raise typer.BadParameter(
                "goes only with --data and --budget: the rest is that run's",
                param_hint="--baseline",
            )
        _run_from_baseline(baseline, data, budget)
        return
    if brief is None:
        raise typer.BadParameter("is required", param_hint="--brief")
    if not brief.strip():
        raise typer.BadParameter("must not be empty", param_hint="--brief")
    # A folder without queries is one of tables, which is refused below: it cannot be frozen yet.
    retrieval = (data / "queries.parquet").is_file()
    if retrieval and package is not None:
        raise typer.BadParameter("not for a retrieval dataset", param_hint="--package")
    with _explain_errors():
        # Imported late because LangGraph and the numeric libraries are slow to load.
        from agentic_ml_team import graph
        from agentic_ml_team.cross_validation import report

        settings = load_settings()
        fine_tune = _fine_tune_settings(settings) if retrieval else None
        agents = package is None and fine_tune is None
        _models(settings).check(_llm_access(settings), keys=agents)
        hand_built = (
            None if package is None else read_hand_built(package, settings.hand_built_max_bytes)
        )
        options = _baseline_options(settings)
        if fine_tune is not None:
            hypothesis = fine_tune.hypothesis() + _gpu_suffix(settings)
        elif hand_built is not None:
            hypothesis = hand_built_hypothesis(hand_built)
        else:
            hypothesis = BASELINE_HYPOTHESIS if options is None else options.hypothesis()
        key = RunKey(dataset_name(data), hash_data(data), hypothesis, seed, Rung.FULL)
        request = RunRequest(key, data, brief, tuple(refs or ()), budget)
        start = retry_failed_run if retry else start_run
        engine = _engine(settings)
        _announce(settings)
        started = start(engine, settings.runs_dir.resolve(), request, _caps(settings))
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

        if budget > settings.run_cap_usd:
            typer.echo(f"Note: the run cap of ${settings.run_cap_usd:.2f} applies to this run.")

        url = settings.database_url.get_secret_value()
        if graph.needs_driving(engine, url, record):
            typer.echo("Running...")
            if fine_tune is not None or (options is not None and hand_built is None):
                _warn_of_few_seeds(settings, engine, record)
            team = _team(settings, engine, record, data, tuple(refs or ()), hand_built, fine_tune)
            try:
                record = graph.drive(team, url, waiting=_say_waiting)
            except KeyboardInterrupt:
                with Session(engine) as session:
                    folds = report(session, record.id)
                if folds is None:
                    typer.echo(
                        "Stopped waiting. To continue, repeat this command. "
                        f"To stop the run: mlteam cancel {record.id}"
                    )
                else:
                    typer.echo(
                        f"Stopped, with {folds.done} of {folds.total} fits done. "
                        "To continue, repeat this command"
                    )
                raise typer.Exit(130) from None
        _report(engine, record)
        _report_training(engine, record)
        _report_score(engine, record)
        _report_folds(engine, record)
        if _report_requests(engine, record) and record.status in ACTIVE:
            typer.echo("The run is paused. After your answer, repeat the mlteam run command")
    if record.status != RunStatus.SUCCEEDED:
        raise typer.Exit(1)


def _run_from_baseline(name: str, data: Path, budget: Decimal) -> None:
    with _explain_errors():
        # Imported late because the numeric libraries are slow to load.
        from agentic_ml_team import reuse
        from agentic_ml_team.thresholds import NoiseRule

        settings = load_settings()
        if not (data / "queries.parquet").is_file():
            raise ConfigError("--baseline is only for a retrieval dataset: give its folder")
        _fine_tune_settings(settings)  # Raises if this machine could not run a campaign.
        engine = _engine(settings)
        with Session(engine) as session:
            source = _find_run(session, name)
        asked = reuse.Reuse(
            source_id=source.id,
            data=data,
            data_hash=hash_data(data),
            trains_on=_gpu(settings),
            budget_usd=budget,
            noise_rule=NoiseRule.from_settings(settings),
        )
        resolve = _backend(settings).resolve
        started = reuse.start_from(
            engine, settings.runs_dir.resolve(), asked, _caps(settings), resolve
        )
        record = started.run
        typer.echo(
            "Created run. Nothing was trained"
            if started.created
            else "Run already exists, and its campaign has not begun; nothing was created"
        )
        typer.echo(f"  Run key:   {record.run_key}")
        typer.echo(f"  Run ID:    {record.id}")
        typer.echo(f"  Directory: {started.directory}")
        if record.budget_usd != budget:
            typer.echo("Note: this run keeps its original budget, not the one given.")
        _report(engine, record)
        _report_folds(engine, record)
        typer.echo(f"To start its campaign: mlteam improve {record.run_key} --data <folder>")


DataFile = Annotated[Path, typer.Option(exists=True, dir_okay=False, resolve_path=True)]
# Or, for retrieval, the folder.
DataPath = Annotated[Path, typer.Option(exists=True, resolve_path=True)]
RunName = Annotated[str, typer.Argument(metavar="RUN", help="Run key or run ID.")]


@app.command()
def improve(
    run: RunName,
    data: DataPath,
    reviewed: Annotated[
        bool,
        typer.Option(
            "--reviewed",
            help="You have looked at the experiment whose scoring failed for no known reason, and "
            "the campaign may go on without it.",
        ),
    ] = False,
    descriptions: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            resolve_path=True,
            help="What the columns are, for the leakage audit: a JSON file with a text for each "
            "column's name.",
        ),
    ] = None,
) -> None:
    """Try to improve a run's champion: diagnose, propose, pick, build, score and decide.

    Before the first round, an audit looks for columns that leak the target, and asks you about
    each one that it flags.

    Rounds go on until a limit, the lead or the budget ends them. Needs Docker, as agents write
    code. The smallest gain and the guards' limits come from the dataset's measured noise, unless
    MLTEAM_MIN_GAIN and MLTEAM_GUARD_HARD_LIMITS set them. To go on after a stop or a pause, repeat
    the command.
    """
    with _explain_errors():
        # Imported late because LangGraph and the numeric libraries are slow to load.
        from agentic_ml_team import audit, loop
        from agentic_ml_team.worker import docker_problem

        settings = load_settings()
        engine = _engine(settings)
        with Session(engine) as session:
            record = _find_run(session, run)
        retrieval = (data / "queries.parquet").is_file()
        fine_tune = _fine_tune_settings(settings) if retrieval else None
        if retrieval:
            _refuse_another_gpu(settings, record)
        executor = _executor(settings, engine, neural=fine_tune is not None)
        if settings.worker_backend == "docker" and (problem := docker_problem()) is not None:
            raise MlteamError(f"{loop.NO_SANDBOX}. ({problem})")
        team = loop.Team(
            engine=engine,
            executor=executor,
            evaluator=_evaluator(settings),
            caps=_caps(settings),
            llm=_llm_access(settings),
            evaluation_dir=settings.evaluation_dir.resolve(),
            limits=_limits(settings),
            run_id=record.id,
            data=data,
            settings=settings,
            diagnostics=_diagnostics_options(settings),
            options=_training_options(settings),
            reviewed=reviewed,
            descriptions={} if descriptions is None else audit.read_descriptions(descriptions),
            fine_tune=None if fine_tune is None else _fine_tune(settings, fine_tune),
            say=typer.echo,
        )
        url = settings.database_url.get_secret_value()
        try:
            stop = loop.drive(team, url, waiting=_say_waiting)
        except KeyboardInterrupt:
            typer.echo("Stopped. Finished steps and folds are kept. To go on, repeat this command")
            raise typer.Exit(130) from None
        typer.echo(f"{'Paused' if stop.paused else 'The campaign has ended'}: {stop.reason}")
        _report_campaign(engine, record.id)
        with Session(engine) as session:
            record = _find_run(session, run)
        typer.echo(f"Cost: ${record.cost_usd:.4f}")
        _report_requests(engine, record)
    if stop.paused:
        raise typer.Exit(1)


@app.command()
def freeze(
    data: Annotated[
        Path,
        typer.Option(
            exists=True, resolve_path=True, help="Data file; or, for retrieval, the folder."
        ),
    ],
    metric: Annotated[
        str,
        typer.Option(
            help="accuracy, f1_macro, roc_auc, mae or rmse; for retrieval, ndcg_at_10 or "
            "recall_at_100."
        ),
    ],
    target: Annotated[
        str | None, typer.Option(help="Column to predict. Retrieval has none.")
    ] = None,
    seed: Annotated[int, typer.Option(min=0, help="Seed for the random split.")] = 42,
) -> None:
    """Fix the target, metric, split and folds for a dataset. They cannot be changed afterwards.

    A folder is a retrieval dataset, such as fiqa: its folds are over its train and dev queries, and
    its test queries are sealed.

    The folds come from MLTEAM_N_FOLDS, MLTEAM_N_SEEDS and MLTEAM_GROUP_COLUMN.
    """
    with _explain_errors():
        # Imported late because the numeric libraries are slow to load.
        from agentic_ml_team.frozen import development_folds
        from agentic_ml_team.query_folds import freeze_queries
        from agentic_ml_team.scoring import FoldRules, freeze_rules

        settings = load_settings()
        evaluation_dir = settings.evaluation_dir.resolve()
        folds = FoldRules(settings.n_folds, settings.n_seeds, settings.group_column)
        queries = data.is_dir()
        if queries and target is not None:
            raise typer.BadParameter("a retrieval dataset has none", param_hint="--target")
        if not queries and target is None:
            raise typer.BadParameter("name the column to predict", param_hint="--target")
        if target is None:
            rules, created = freeze_queries(
                _engine(settings), evaluation_dir, data=data, metric=metric, seed=seed, folds=folds
            )
        else:
            rules, created = freeze_rules(
                _engine(settings),
                evaluation_dir,
                data=data,
                target=target,
                metric=metric,
                seed=seed,
                folds=folds,
            )
        sizes = development_folds(evaluation_dir, rules).sizes()
    typer.echo("Frozen" if created else "This data is already frozen with these rules")
    typer.echo(f"  Target: {rules.target}")
    typer.echo(f"  Metric: {rules.metric}")
    if queries:
        typer.echo("  Split:  the dataset's own: train and dev for development, test sealed")
    else:
        typer.echo(f"  Split:  random, seed {rules.seed}: 60% train, 20% validation, 20% test")
    grouping = f"grouped by {rules.group_column}" if rules.group_column else "not grouped"
    typer.echo(
        f"  Folds:  {rules.n_folds} folds over the {sum(sizes)} development "
        f"{'queries' if queries else 'rows'} (all but test), "
        f"{grouping}, {rules.n_seeds} seeds each"
    )
    typer.echo(f"  Fold sizes: {', '.join(map(str, sizes))}")
    typer.echo(f"  Fold hash:  {rules.folds_hash}")


@app.command()
def package(
    folder: Annotated[Path, typer.Argument(exists=True, file_okay=False, resolve_path=True)],
    tag: Annotated[str, typer.Option(help="Name for the image.")],
) -> None:
    """Try out building a model package from a folder. Only a run's own package is scored."""
    with _explain_errors():
        settings = load_settings()
        _announce(settings)
        built = _backend(settings).build(folder, tag, _limits(settings))
    typer.echo(f"Built model package {tag} ({built})")


@app.command()
def status(run: RunName) -> None:
    """Show a run's status."""
    with _explain_errors():
        executor, record = _open_run(run)
        engine = _engine()
        record = executor.refresh(record.id)
        _report(engine, record)
        _report_training(engine, record)
        _report_score(engine, record)
        _report_folds(engine, record)
        _report_campaign(engine, record.id)
        _report_requests(engine, record)


@app.command()
def noise(run: RunName) -> None:
    """Compare a cross-validated baseline's metrics, such as log loss and Brier score, with their
    noise.
    """
    with _explain_errors():
        # Imported late because the numeric libraries are slow to load.
        from agentic_ml_team.cross_validation import report
        from agentic_ml_team.metrics import is_of_queries

        engine = _engine()
        with Session(engine) as session:
            record = _find_run(session, run)
            found = report(session, record.id)
        if found is None:
            raise RunError("this run was not cross-validated")
        if not found.noise:
            raise RunError(
                f"cross-validation is not finished: {found.done} of {found.total} fits are done. "
                "To continue, repeat the mlteam run command"
            )
    rank = "" if found.champion is None else f" (champion {found.champion})"
    first = next(iter(found.noise.values()))
    unit = "queries" if is_of_queries(next(iter(found.noise))) else "rows"
    typer.echo(f"Baseline of {record.run_key}{rank}")
    typer.echo(
        f"{first.rows} development {unit}, {found.n_folds} folds x {found.n_seeds} seeds = "
        f"{found.total} fits. The sealed test set was not used"
    )
    typer.echo(f"Seeds used: {found.n_seeds} of the {found.frozen_seeds} frozen with the data")
    if found.cut_off:
        typer.echo(f"Warning: {found.warning}. Do not compare its score")
    for line in _noise_table(found):
        typer.echo(line)
    typer.echo("")
    typer.echo("Row noise:   standard deviation over rows, each row averaged over the seeds")
    typer.echo("Seed noise:  standard deviation over seeds, each seed averaged over the rows")
    typer.echo("Standard error: sqrt(row noise^2 / rows + seed noise^2 / seeds)")
    typer.echo("Reseed gain: the mean gain that new seeds alone would give the same model (1 SD).")
    typer.echo("  A min_gain below about twice this cannot tell a change from luck with seeds.")
    if found.n_seeds == 2:
        typer.echo(
            "With only 2 seeds, seed noise and reseed gain are rough guesses: one time in five"
        )
        typer.echo("  they come out below a quarter of their real size. MLTEAM_CV_SEEDS sets more.")
    typer.echo("These are the noise of the losses. A paired gain cancels most of the row noise, so")
    typer.echo("its standard error is smaller, and is measured for each proposal.")
    experiment = found.experiment
    typer.echo("Lineage:")
    for name, value in (
        ("parent", experiment.parent_id or "none (a baseline)"),
        ("data", experiment.data_hash),
        ("folds", experiment.folds_hash),
        ("test split", experiment.test_hash),
        ("config", experiment.config_hash),
        ("code", experiment.code_commit),
        ("package", experiment.package),
    ):
        typer.echo(f"  {name:<11}{value or 'unknown'}")


notebook_app = typer.Typer(
    help="The lab notebook: what was tried, what came of it and why.", no_args_is_help=True
)
app.add_typer(notebook_app, name="notebook")


@notebook_app.command("search")
def notebook_search(
    words: Annotated[
        list[str] | None,
        typer.Argument(help="Words an entry must have, in any form. Leave out for every entry."),
    ] = None,
    run: Annotated[str | None, typer.Option(help="Only this run: its run key or run ID.")] = None,
    kind: Annotated[notebook.EntryKind | None, typer.Option(help="Only this kind.")] = None,
    status: Annotated[Outcome | None, typer.Option(help="Only this status.")] = None,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Most entries to show. Default: MLTEAM_NOTEBOOK_LIMIT")
    ] = None,
) -> None:
    """Search the entries of every run, newest first."""
    with _explain_errors():
        settings = load_settings()
        most = limit or settings.notebook_limit
        with Session(_engine(settings)) as session:
            found = notebook.search(
                session,
                words=" ".join(words or ()),
                run_id=None if run is None else _find_run(session, run).id,
                kind=kind,
                status=status,
                limit=most + 1,
            )
    if not found:
        typer.echo("No entries match")
    for item in found[:most]:
        entry = item.entry
        outcome = (
            "" if entry.status is None else f"  {entry.status} ({notebook.MEANING[entry.status]})"
        )
        typer.echo(
            f"{entry.created_at.astimezone():%Y-%m-%d %H:%M}  {item.run_key}  "
            f"experiment {item.experiment}, attempt {entry.attempt}"
        )
        typer.echo(f"  {entry.kind}, {entry.step}{outcome}")
        for line in entry.summary.splitlines():
            typer.echo(f"    {line}")
        if entry.private_note is not None:
            typer.echo(f"    Not shown to agents: {entry.private_note}")
    if len(found) > most:
        typer.echo(f"Only the newest {most} are shown. For more: --limit")


@notebook_app.command("show")
def notebook_show(run: RunName) -> None:
    """Show a run's notebook in short, one entry per experiment, as agents would be given it.

    After it come the reasons that the agents gave for their choices, by round.
    """
    with _explain_errors(), Session(_engine()) as session:
        run_id = _find_run(session, run).id
        entries = notebook.compact_view(session, run_id)
        chosen = notebook.choices(session, run_id)
    typer.echo(notebook.render(entries))
    if chosen:
        typer.echo(f"\nWhy the agents chose what they did:\n{notebook.render_choices(chosen)}")


def _find_run(session: Session, name: str) -> Run:
    record = find_run(session, name)
    if record is None:
        raise RunError(f"there is no run with run key or run ID {name}")
    return record


def _noise_table(found: "Report") -> list[str]:
    """The metrics side by side."""
    from agentic_ml_team.metrics import LABELS

    columns = {LABELS[metric]: metric for metric in found.noise}
    noise = list(found.noise.values())

    def number(value: float | None) -> str:
        return "needs 2 seeds" if value is None else f"{value:.5f}"

    def share(part: float | None, of: float) -> str:
        return "-" if part is None or of == 0 else f"{part / of:.2%}"

    means = [found.score(metric) for metric in columns.values()]
    rows = [
        ("", list(columns)),
        ("Mean", [number(mean) for mean in means]),
        ("Row noise", [number(n.s_row) for n in noise]),
        ("Seed noise", [number(n.s_seed) for n in noise]),
        ("Standard error", [number(n.se) for n in noise]),
        ("  as % of mean", [share(n.se, m) for n, m in zip(noise, means, strict=True)]),
        ("Reseed gain", [number(n.reseed_gain) for n in noise]),
        ("  as % of mean", [share(n.reseed_gain, m) for n, m in zip(noise, means, strict=True)]),
    ]
    for seed in range(found.n_seeds):
        scores = [found.seed_score(metric, seed) for metric in columns.values()]
        rows.append((f"Seed {seed}", [number(score) for score in scores]))
    return [f"{label:<16}" + "".join(f"{cell:>15}" for cell in cells) for label, cells in rows]


@app.command()
def diagnose(run: RunName, data: DataPath) -> None:
    """Show where a run's champion fails, in aggregates. Asks no agent and records nothing."""
    with _explain_errors():
        # Imported late because the numeric libraries are slow to load.
        from agentic_ml_team import diagnostician
        from agentic_ml_team.query_diagnostics import QueryReport

        settings = load_settings()
        options = _diagnostics_options(settings)
        engine = _engine(settings, read_only=True)
        with Session(engine) as session:
            record = find_run(session, run)
            if record is None:
                raise RunError(f"there is no run with run key or run ID {run}")
        champion, _, found = diagnostician.examine(
            engine, record, data, options, settings.evaluation_dir.resolve()
        )
    typer.echo(f"Champion {champion} of {record.run_key}")
    if isinstance(found, QueryReport):
        _say_query_groups(found)
        return
    typer.echo(
        f"{found.rows} development rows, {found.seeds} seeds: {found.metric} {found.loss:.4f}, "
        f"error rate {found.error_rate:.1%}. The sealed test set was not used"
    )
    typer.echo(
        f"{found.tests} tests; a finding needs |z| above {found.z_needed:.2f} "
        f"and at least {found.min_rows} rows"
    )
    if not found.findings:
        typer.echo("Nothing stands out from the noise")
    for finding in found.findings:
        kind = finding.kind.replace("_", " ")
        typer.echo(f"{finding.id} {kind}: {finding.where} (z {finding.z:+.1f})")
        typer.echo(
            f"  {finding.rows} rows: {finding.share_of_rows:.0%} of the rows, "
            f"{finding.share_of_loss:.0%} of the loss"
        )
        typer.echo(
            f"  {found.metric} {finding.loss:.4f}, elsewhere {finding.loss_elsewhere:.4f}; "
            f"error rate {finding.error_rate:.1%}, elsewhere {finding.error_rate_elsewhere:.1%}, "
            f"by its own probabilities {finding.expected_error_rate:.1%}"
        )
        if finding.calibration_gap is not None:
            typer.echo(f"  {found.gap_of} minus actual: {finding.calibration_gap:+.3f}")
    if found.not_covered:
        typer.echo(f"Not covered by any script: {', '.join(found.not_covered)}")
    for note in found.notes:
        typer.echo(note)


def _say_query_groups(found: "QueryReport") -> None:
    from agentic_ml_team.metrics import LABELS

    def scores(values: dict[str, float]) -> str:
        return ", ".join(f"{LABELS[metric]} {value:.4f}" for metric, value in values.items())

    typer.echo(
        f"{found.queries} development queries, {found.seeds} seeds: {scores(found.scores)}. "
        "The sealed test set was not used"
    )
    typer.echo(
        f"{found.tests} tests; a finding needs |z| above {found.z_needed:.2f} "
        f"and at least {found.min_queries} queries"
    )
    if not found.findings:
        typer.echo("Nothing stands out from the noise")
    for finding in found.findings:
        typer.echo(f"{finding.id} weak slice: {finding.where} (z {finding.z:+.1f})")
        typer.echo(f"  {finding.queries} queries: {finding.share_of_queries:.0%} of them")
        elsewhere = scores(finding.scores_elsewhere)
        typer.echo(f"  {scores(finding.scores)}; elsewhere {elsewhere}")
    for note in found.notes:
        typer.echo(note)


@app.command("replay-proposer")
def replay_proposer(
    run: RunName,
    data: DataPath,
    yes: Annotated[
        bool, typer.Option("--yes", help="Spend the money that it names without asking again.")
    ] = False,
) -> None:
    """Ask the proposer for ideas on a past campaign's notebook, with more context each time, and
    count repeats and citations. Costs money, trains nothing and only reads the database.

    The result goes to a file in the folder replays of MLTEAM_RUNS_DIR. MLTEAM_REPLAY_CAP_USD is its
    own spend limit.
    """
    with _explain_errors():
        # Imported late because the numeric libraries are slow to load.
        from agentic_ml_team import digest, replay, slices
        from agentic_ml_team.records import now

        settings = load_settings()
        engine = _engine(settings, read_only=True)
        with Session(engine, expire_on_commit=False) as session:
            record = _find_run(session, run)
        model, access = settings.propose_model, _llm_access(settings)
        memory = digest.Memory.of(settings)
        planned = replay.plan(
            engine,
            record.id,
            data=data,
            evaluation_dir=settings.evaluation_dir.resolve(),
            memory=memory,
            limits=slices.Limits.of(settings),
            options=_training_options(settings),
            ideas=settings.replay_ideas,
            ideas_per_call=settings.replay_ideas_per_call,
            model=model,
            access=access,
        )
        for one in planned:
            typer.echo(
                f"{one.variant.name}: {len(one.requests)} calls with a prompt of "
                f"{len(one.requests[0].prompt)} characters"
            )
        calls = sum(len(one.requests) for one in planned)
        usual = sum(one.usual_usd for one in planned)
        most = sum(one.most_usd for one in planned)
        typer.echo(
            f"{calls} calls to {model}: about ${usual:.2f}, and at most ${most:.2f}. "
            f"It stops at ${settings.replay_cap_usd:.2f}"
        )
        if not yes and not typer.confirm("Spend that?", default=False):
            typer.echo("No model was asked")
            raise typer.Exit(1)
        access.check(model)
        batches = replay.replay(
            engine,
            record.id,
            planned,
            model=model,
            access=access,
            cap_usd=settings.replay_cap_usd,
            close_at=memory.close_at,
            say=typer.echo,
        )
        folder = settings.runs_dir / "replays"
        typer.echo(f"Written to {replay.write(folder, record, model, batches, now())}")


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
        engine = _engine()
        ended = executor.refresh(record.id).status not in ACTIVE
        record = executor.cancel(record.id)
        if ended and executor.cancel_folds(record.id):
            typer.echo(
                "Stopped the fold in progress. The run's own model and its finished folds are "
                "kept. To go on, repeat the mlteam run command, or mlteam improve"
            )
            return
        if not ended and record.status == RunStatus.CANCELLED:
            withdraw_waiting(engine, record.id, "the run was cancelled")
    _report(engine, record)
    if ended or record.status != RunStatus.CANCELLED:
        raise _fail("the run had already ended")


@app.command()
def evaluate(
    run: RunName,
    data: DataFile,
    package: Annotated[
        str | None, typer.Option(help="Check that the run produced this image.")
    ] = None,
) -> None:
    """Score the model package a run produced on the validation split."""
    with _explain_errors():
        # Imported late because the numeric libraries are slow to load.
        from agentic_ml_team.metrics import METRICS
        from agentic_ml_team.scoring import score_run

        settings = load_settings()
        _announce(settings)
        executor, record = _open_run(run)
        record = executor.refresh(record.id)
        folder = settings.evaluation_dir.resolve()
        outcome = score_run(
            _engine(settings),
            folder,
            _evaluator(settings),
            run=record,
            data=data,
            package=None if package is None else _backend(settings).resolve(package),
        )
        executor.try_publish(record)
    score = outcome.score
    if not outcome.created:
        typer.echo("This run was already scored with this model package")
    direction = METRICS[score.metric].direction
    typer.echo(f"{score.metric} on {score.split}: {score.value:.6g} ({direction} is better)")


@app.command()
def final_test(
    runs: Annotated[
        list[str],
        typer.Argument(
            metavar="RUN...", help="Run keys or run IDs. Several must be of the same data."
        ),
    ],
    data: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            resolve_path=True,
            help="The runs' data file. Needed once for each champion, the baseline included, to "
            "train it on every development row first. Not needed for a run that was not "
            "cross-validated. For retrieval runs, their data folder, which is always needed.",
        ),
    ] = None,
) -> None:
    """Score the champions of one or more runs on the sealed test set: once per dataset.

    You approve each of them first, for exactly the runs named. They are scored together, or none
    is. After that the test set stays closed, also for other runs on the same data.

    A retrieval run has its baseline scored next to its champion, and one approval covers both.
    """
    with _explain_errors():
        # Imported late because the numeric libraries are slow to load.
        from agentic_ml_team import retrieval_final
        from agentic_ml_team.metrics import direction
        from agentic_ml_team.refit import score_champions

        settings = load_settings()
        _announce(settings)
        engine = _engine()
        with Session(engine) as session:
            named = [_find_run(session, name) for name in runs]
            found = [run.id for run in named]
            retrieval = any(_of_queries(session, run) for run in named)
        if retrieval:
            for run in named:
                _refuse_another_gpu(settings, run)
        executor = _executor(settings, engine, neural=retrieval)
        records = [executor.refresh(run_id) for run_id in found]
        folder = settings.evaluation_dir.resolve()
        if retrieval:
            tuned = _fine_tune(settings, _fine_tune_settings(settings))
            scores = retrieval_final.score_champions(
                engine, executor, _evaluator(settings), tuned.encoder, folder,
                runs=records, data=data, limits=tuned.limits, say=typer.echo, waiting=_say_waiting,
            )  # fmt: skip
        else:
            scores = score_champions(
                engine, executor, _evaluator(settings), folder,
                runs=records, data=data, limits=_limits(settings),
                say=typer.echo, waiting=_say_waiting,
            )  # fmt: skip
        for record in records:
            if len(records) > 1:
                typer.echo(f"Run {record.run_key}")
            for score in scores:
                if score.run_id == record.id:
                    better = f"{direction(score.metric)} is better"
                    of = ("Baseline: " if score.of_baseline else "Champion: ") if retrieval else ""
                    typer.echo(f"{of}{score.metric} on test: {score.value:.6g} ({better})")
        for record in records:
            executor.try_publish(record)


def _of_queries(session: Session, run: Run) -> bool:
    """Whether the run is a retrieval run. One on data that is not frozen is refused later."""
    from agentic_ml_team.query_folds import is_retrieval

    rules = session.get(EvaluationRules, run.data_hash)
    return rules is not None and is_retrieval(rules)


RequestId = Annotated[
    int | None,
    typer.Option(
        "--request", help="Which request, from mlteam status. Needed only if several wait."
    ),
]


@app.command()
def approve(run: RunName, request: RequestId = None) -> None:
    """Approve what a run is waiting for. mlteam status shows it. Agents cannot do this."""
    _decide(run, Verdict.APPROVED, request)


@app.command()
def reject(run: RunName, request: RequestId = None) -> None:
    """Reject what a run is waiting for. It goes on without it where it can."""
    _decide(run, Verdict.REJECTED, request)


def _decide(run: str, verdict: Verdict, request: int | None = None) -> None:
    with _explain_errors():
        _, record = _open_run(run)
        decision = decide(_engine(), record.id, verdict, getpass.getuser(), request)
    typer.echo(f"{verdict.capitalize()} by {decision.decided_by}: {describe(decision)}")


@app.command()
def publish(run: RunName) -> None:
    """Copy an ended run's results to MLflow, if that has not happened yet."""
    with _explain_errors():
        executor, record = _open_run(run)
        if record.status in ACTIVE:
            raise RunError("the run has not ended yet")
        executor.publish(record)
    typer.echo("The run's results are in MLflow")


@app.command()
def ui(
    port: Annotated[int, typer.Option(min=1024, max=65535, help="Port on this computer.")] = 8501,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Open the read-only debug page instead, with every detail."),
    ] = False,
) -> None:
    """Open a page with what is running and what waits for your approval. On localhost only.

    The page works only with the key in the link that this command opens in your browser. Each start
    makes a new key.
    """
    with _explain_errors():
        load_settings()  # to report a missing setting here rather than on the page
    page = Path(__file__).parent / "ui" / ("page.py" if debug else "dashboard.py")
    options = {
        "server.address": "127.0.0.1",
        "server.port": port,
        "server.headless": "true",  # Streamlit would open the page without its key.
        "server.fileWatcherType": "none",
        "server.showEmailPrompt": "false",
        "browser.gatherUsageStats": "false",  # Streamlit would report usage to its makers
        "client.toolbarMode": "minimal",
        # Streamlit's own is red, which on this page means that something failed.
        "theme.light.primaryColor": "#4b5bd6",
        "theme.dark.primaryColor": "#5a6ae0",
    }
    flags = [f"--{name}={value}" for name, value in options.items()]
    url = f"http://127.0.0.1:{port}"
    typer.echo(f"{'Debug page' if debug else 'Dashboard'}: {url} (Ctrl+C stops it)")
    # In the environment, as other programs can read a command line.
    key = secrets.token_urlsafe(32)
    environment = {**os.environ, UI_KEY: key}
    ended = threading.Event()
    link = url if debug else f"{url}/?key={key}"
    threading.Thread(target=_open_browser, args=(port, link, ended), daemon=True).start()
    try:
        code = subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(page), *flags], env=environment
        )
    except KeyboardInterrupt:
        return
    finally:
        ended.set()
    raise typer.Exit(code)


def _open_browser(port: int, link: str, ended: threading.Event) -> None:
    """Open the link once the page answers, unless its server has ended."""
    while not ended.wait(0.3):
        with suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout=1):
            if not ended.is_set() and not webbrowser.open(link):
                typer.echo(f"No browser could be opened. Open this link yourself: {link}")
            return


def _open_run(name: str) -> tuple[Executor, Run]:
    settings = load_settings()
    engine = _engine(settings)
    with Session(engine) as session:
        record = _find_run(session, name)
    return _executor(settings, engine), record


def _engine(settings: Settings | None = None, *, read_only: bool = False) -> Engine:
    """The database, checked. Every command opens it here, before it does anything else with it."""
    url = (settings or load_settings()).database_url.get_secret_value()
    return open_database(url, read_only=read_only)


def _models(settings: Settings) -> "graph.Models":
    from agentic_ml_team import graph

    return graph.Models(detect=settings.detect_model, baseline=settings.baseline_model)


def _llm_access(settings: Settings) -> "llm.LlmAccess":
    from agentic_ml_team import llm

    return llm.LlmAccess(settings.anthropic_api_key, settings.openai_api_key, settings.model_prices)


def _baseline_options(settings: Settings) -> Options | None:
    """What the baseline builder may choose for AutoGluon, or None for a constant baseline."""
    return None if settings.baseline == "constant" else _training_options(settings)


def _training_options(settings: Settings) -> Options:
    """The presets and time limits that agents may choose from."""
    if settings.baseline_time_limit_s + OVERHEAD_S > settings.worker_timeout_s:
        raise ConfigError(
            f"MLTEAM_WORKER_TIMEOUT_S ({settings.worker_timeout_s}) must be at least {OVERHEAD_S} "
            f"more than MLTEAM_BASELINE_TIME_LIMIT_S ({settings.baseline_time_limit_s}), "
            "or the job may be stopped before it saves its model"
        )
    return Options(settings.baseline_presets, settings.baseline_time_limit_s)


def _diagnostics_options(settings: Settings) -> "diagnostics.Options":
    from agentic_ml_team import diagnostics

    return diagnostics.Options(
        metric=settings.primary_metric,
        min_rows=settings.diagnose_min_rows,
        alpha=settings.diagnose_alpha,
        bins=settings.diagnose_bins,
        max_values=settings.diagnose_max_values,
        combine=settings.diagnose_combine,
        max_tests=settings.diagnose_max_tests,
        max_overlap=settings.diagnose_max_overlap,
        max_findings=settings.diagnose_max_findings,
    )


def _fine_tune_settings(settings: Settings) -> "NeuralSettings":
    """The baseline of a retrieval run, once this machine can run it."""
    from agentic_ml_team.model_cache import cached_model, load_model_settings
    from agentic_ml_team.neural import OVERHEAD_S as START_AND_STOP_S
    from agentic_ml_team.neural import NeuralSettings

    if settings.worker_backend != "docker":
        raise ConfigError("a retrieval run needs MLTEAM_WORKER_BACKEND=docker, for the GPU")
    needed = settings.neural_time_limit_s + START_AND_STOP_S
    if needed > settings.gpu_fit_limit_s:
        raise ConfigError(
            f"MLTEAM_GPU_FIT_LIMIT_S ({settings.gpu_fit_limit_s}) must be at least "
            f"{START_AND_STOP_S} more than MLTEAM_NEURAL_TIME_LIMIT_S "
            f"({settings.neural_time_limit_s}), or a fit may be stopped before it says why"
        )
    chosen = NeuralSettings(time_limit_s=settings.neural_time_limit_s)
    cached_model(load_model_settings().models_dir, chosen.start_model)
    return chosen


def _fine_tune(settings: Settings, chosen: "NeuralSettings") -> "graph.FineTune":
    from agentic_ml_team import graph, neural
    from agentic_ml_team.encoders import Encoder
    from agentic_ml_team.model_cache import load_model_settings

    limits = Limits(settings.neural_memory_mb, settings.neural_cpus, settings.gpu_fit_limit_s)
    encoder = Encoder(
        _backend(settings).worker,
        settings.evaluation_dir.resolve() / "work",
        limits,
        load_model_settings().models_dir.resolve(),
    )
    files = {"encode.py": neural.baseline_files(chosen, seed=None)["encode.py"]}
    return graph.FineTune(chosen, encoder, files, limits)


def _team(
    settings: Settings,
    engine: Engine,
    record: Run,
    data: Path,
    refs: tuple[str, ...],
    hand_built: dict[str, str] | None,
    fine_tune: "NeuralSettings | None",
) -> "graph.Team":
    from agentic_ml_team import graph
    from agentic_ml_team.thresholds import NoiseRule

    folder = settings.evaluation_dir.resolve()
    return graph.Team(
        engine=engine,
        executor=_executor(settings, engine, neural=fine_tune is not None),
        evaluator=_evaluator(settings),
        caps=_caps(settings),
        llm=_llm_access(settings),
        models=_models(settings),
        evaluation_dir=folder,
        limits=_limits(settings),
        run_id=record.id,
        data=data,
        refs=refs,
        hand_built=hand_built,
        options=_baseline_options(settings),
        fine_tune=None if fine_tune is None else _fine_tune(settings, fine_tune),
        cv_seeds=settings.cv_seeds,
        noise_rule=NoiseRule.from_settings(settings),
        say=typer.echo,
    )


@dataclass(frozen=True)
class _Backend:
    """What runs jobs, and how it builds and finds the model packages it can run."""

    worker: Worker
    build: Callable[[Path, str, Limits], str]
    resolve: Callable[[str], str]
    prepare: Callable[[str, Limits], str]


def _backend(settings: Settings) -> _Backend:
    if settings.worker_backend == "docker":
        cloud = _modal(settings) if settings.gpu_backend == "modal" else None
        worker = RoutedWorker(DockerWorker(), _modal_root(settings), cloud)
        return _Backend(worker, build_either, resolve_package, prepare_environment)
    root = settings.runs_dir.resolve() / ".local"
    packages = LocalPackages(root)
    return _Backend(LocalWorker(root, packages), packages.build, packages.resolve, packages.prepare)


def _modal_root(settings: Settings) -> Path:
    return settings.runs_dir.resolve() / ".modal"


def _modal(settings: Settings) -> ModalWorker:
    token, secret = settings.modal_token_id, settings.modal_token_secret
    if not token or not secret:
        raise ConfigError(
            "Modal needs MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in .env. Make them at "
            "https://modal.com/settings/tokens"
        )
    return _modal_worker(
        _modal_root(settings),
        token.get_secret_value(),
        secret.get_secret_value(),
        settings.modal_gpu,
    )


@lru_cache(maxsize=1)  # One connection, also for the dashboard, which asks every few seconds.
def _modal_worker(root: Path, token_id: str, token_secret: str, gpu: "Gpu") -> ModalWorker:
    return ModalWorker(root, token_id, token_secret, gpu)


def _gpu(settings: Settings) -> str:
    """What trains a retrieval run's models: ``local``, or such as ``modal-a10``."""
    return "local" if settings.gpu_backend == "local" else f"modal-{settings.modal_gpu.lower()}"


def _gpu_suffix(settings: Settings) -> str:
    """What a retrieval run's key says about a GPU that is not this machine's."""
    from agentic_ml_team.reuse import gpu_suffix

    return gpu_suffix(_gpu(settings))


def _refuse_another_gpu(settings: Settings, record: Run) -> None:
    """Raise if a retrieval run trains on another kind of GPU than is set now. Its tries would be
    compared with each other. A run that reuses a baseline may differ from that, and says so.
    """
    from agentic_ml_team.reuse import LOCAL, gpu_of

    gpu = gpu_of(record.run_key)
    if gpu == _gpu(settings):
        return
    name = gpu.removeprefix("modal-").upper()
    wanted = "local" if gpu == LOCAL else f"modal and MLTEAM_MODAL_GPU={name}"
    raise ConfigError(
        f"run {record.run_key} trains on another GPU than .env says now. Set "
        f"MLTEAM_GPU_BACKEND={wanted}, or start a new run from its baseline with "
        "mlteam run --baseline"
    )


def _announce(settings: Settings) -> None:
    """Say which protections and records this command does without."""
    if settings.worker_backend == "local":
        typer.echo(f"Warning: {WARNING}", err=True)
    if settings.mlflow_url is None:
        typer.echo("MLflow is off (MLTEAM_MLFLOW_URL is not set): results are kept in Postgres")


def _evaluator(settings: Settings) -> "Evaluator":
    from agentic_ml_team.evaluator import Evaluator

    backend, folder = _backend(settings), settings.evaluation_dir.resolve() / "work"
    return Evaluator(backend.worker, folder, _limits(settings), backend.resolve)


def _say_waiting() -> None:
    typer.echo("Waiting for another mlteam command that is running this run...")


def _report_training(engine: Engine, record: Run) -> None:
    """Say what AutoGluon trained with, and why, if the run's latest attempt got that far."""
    with Session(engine) as session:
        training = session.get(Training, current(session, record.id).attempt.id)
        if training is None:
            return
        cut_off = training.attempt_id in notebook.cut_off_attempts(session, record.id)
    took = "" if training.train_s is None else f", trained in {training.train_s:.0f} s"
    typer.echo(f"Baseline: AutoGluon {training.preset}, limit {training.time_limit_s} s{took}")
    if cut_off:
        typer.echo("  CUT OFF by the time limit: its validation score is not complete")
    typer.echo(f"  Why: {training.reason}")
    for column in training.dropped_columns:
        typer.echo(f"  Dropped {column['name']}: {column['reason']}")


def _report_score(engine: Engine, record: Run) -> None:
    # Imported late because the numeric libraries are slow to load.
    from agentic_ml_team.metrics import LABELS, is_of_queries

    if record.status != RunStatus.SUCCEEDED:
        return
    with Session(engine) as session:
        score = session.scalars(
            select(Score).where(Score.run_id == record.id, Score.split == "validation")
        ).one_or_none()
    if score is not None and is_of_queries(score.metric):
        typer.echo(
            f"Untrained model: {LABELS[score.metric]} {score.value:.4f} on every development "
            "query, for reference"
        )
    elif score is not None:
        typer.echo(f"Validation: {score.metric} {score.value:.6g}")
    elif record.package is None:
        typer.echo("Validation: none, as the run produced no model package")
    else:
        typer.echo("Validation: not scored yet. To continue, repeat the mlteam run command")


def _report_folds(engine: Engine, record: Run) -> None:
    """Say how cross-validation stands, if the run got that far."""
    # Imported late because the numeric libraries are slow to load.
    from agentic_ml_team import thresholds
    from agentic_ml_team.cross_validation import report, said
    from agentic_ml_team.metrics import LABELS

    settings = load_settings()
    with Session(engine, expire_on_commit=False) as session:
        found = report(session, record.id)
        measured = thresholds.stored(
            session, record.data_hash, thresholds.NoiseRule.from_settings(settings)
        )
    if found is None:
        return
    done = f"{found.done} of {found.total} fits done"
    if not found.noise:
        failed = f", {found.failed} failed" if found.failed else ""
        typer.echo(f"Cross-validation: {done}{failed}. To continue, repeat the mlteam run command")
        return
    main, other = said(found.noise)
    shape = f"{found.n_folds} folds x {found.n_seeds} seeds"
    score = _with_se(found.score(main), found.noise[main].se)
    typer.echo(f"Cross-validation: {LABELS[main]} {score}, {done} ({shape})")
    label = LABELS[other][0].upper() + LABELS[other][1:]
    typer.echo(f"  {label}: {_with_se(found.score(other), found.noise[other].se)}")
    if found.cut_off:
        typer.echo(f"  Warning: {found.warning}. mlteam improve will not start from it")
    if found.champion is not None:
        typer.echo(f"  Champion {found.champion} of this run")
    for line in thresholds.describe(settings, measured):
        typer.echo(f"  {line}")
    if few := thresholds.too_few_seeds(settings, found.n_seeds, found.frozen_seeds):
        typer.echo(f"  Note: {few}")
    typer.echo(f"  Noise, next to Brier's: mlteam noise {record.run_key}")


def _warn_of_few_seeds(settings: Settings, engine: Engine, record: Run) -> None:
    """Say before the baseline trains that ``mlteam improve`` could not start from it."""
    from agentic_ml_team.cross_validation import suits
    from agentic_ml_team.frozen import require_rules
    from agentic_ml_team.thresholds import too_few_seeds

    with Session(engine) as session:
        rules = require_rules(session, record.data_hash)
    if rules.n_seeds is None or not suits(rules.metric):
        return
    if few := too_few_seeds(settings, min(settings.cv_seeds, rules.n_seeds), rules.n_seeds):
        typer.echo(f"Warning: {few}", err=True)


def _report_campaign(engine: Engine, run_id: UUID) -> None:
    """Say what became of each proposal that was built, and which experiment is the champion."""
    with Session(engine) as session:
        entries = notebook.compact_view(session, run_id)
        champion = session.execute(
            select(Champion.number, Experiment.number)
            .join(Experiment, Experiment.id == Champion.experiment_id)
            .where(Champion.run_id == run_id)
            .order_by(Champion.number.desc())
            .limit(1)
        ).one_or_none()
    tried = [entry for entry in entries if entry.proposal_type != "baseline"]
    if not tried:
        return
    typer.echo("Proposals tried:")
    for entry in tried:
        typer.echo(
            f"  Experiment {entry.experiment} ({entry.proposal_type}): {entry.hypothesis}\n"
            f"    {entry.status} ({notebook.MEANING[entry.status]})"
        )
        for line in (entry.key_result, entry.reason):
            if line is not None:
                typer.echo(f"    {line}")
    if champion is not None:
        typer.echo(f"Champion {champion[0]} of this run is experiment {champion[1]}")


def _report_requests(engine: Engine, record: Run) -> bool:
    """Say what waits for the user, and why. Returns whether anything does."""
    requests = waiting_requests(engine, record.id)
    for request in requests:
        typer.echo(f"Waiting for your approval to {describe(request)}")
        if request.why is not None:
            typer.echo(f"  Why: {request.why}")
        typer.echo(f"  Requested:  {request.requested_at.astimezone():%Y-%m-%d %H:%M %Z}")
        if request.expires_at is not None:
            expires = request.expires_at.astimezone()
            typer.echo(f"  Expires:    {expires:%Y-%m-%d %H:%M %Z}, which counts as a no")
        for line in how_to_answer(record.run_key, request).splitlines():
            typer.echo(f"  {line}")
    return bool(requests)


def _with_se(mean: float, se: float | None) -> str:
    return f"{mean:.4f}" if se is None else f"{mean:.4f} (standard error {se:.4f})"


def _caps(settings: Settings) -> Caps:
    return Caps(
        settings.run_cap_usd,
        settings.month_cap_usd,
        gpu_hours=settings.gpu_cap_h,
        gpu_fit_s=settings.gpu_fit_limit_s,
    )


def _limits(settings: Settings) -> Limits:
    return Limits(settings.worker_memory_mb, settings.worker_cpus, settings.worker_timeout_s)


def _executor(settings: Settings, engine: Engine, *, neural: bool = False) -> Executor:
    """With ``neural``, its training jobs are neural ones: with the GPU, the model cache and the
    neural base image.
    """
    from agentic_ml_team.model_cache import load_model_settings

    backend = _backend(settings)
    local = settings.worker_backend == "local"
    options: dict[str, Any] = {}
    if neural:
        options = {"gpu": True, "models": load_model_settings().models_dir.resolve()}
    prepare = (lambda *_: neural_base_image()) if neural else backend.prepare
    if settings.worker_backend == "docker" and settings.gpu_backend == "modal":
        # Every neural job has these limits. Only a shorter time is possible.
        limits = Limits(settings.neural_memory_mb, settings.neural_cpus, settings.gpu_fit_limit_s)
        options["gpu_usd_per_hour"] = usd_per_hour(settings.modal_gpu, limits)
        if neural:
            modal = _modal(settings)
            prepare = lambda *_: modal.prepare()  # noqa: E731
    return Executor(
        engine,
        backend.worker,
        None if settings.mlflow_url is None else MlflowTracker(settings.mlflow_url),
        settings.runs_dir.resolve(),
        _caps(settings),
        Decimal(0) if local else settings.docker_usd_per_hour,
        _limits(settings),
        warn=lambda message: typer.echo(f"Warning: {message}", err=True),
        build=backend.build,
        prepare=prepare,
        **options,
    )


def _report(engine: Engine, record: Run) -> None:
    reason = f": {record.status_reason}" if record.status_reason else ""
    typer.echo(f"Status: {record.status}{reason} (attempt {record.attempt})")
    with Session(engine) as session:
        experiment = current(session, record.id).experiment
        gpu_s = gpu_seconds(session, record.id)
        reused = None
        if record.baseline_of_id is not None:
            from agentic_ml_team.reuse import describe as reuse_text

            reused = reuse_text(record, session.get_one(Run, record.baseline_of_id).run_key)
    if reused is not None:
        typer.echo(reused)
    typer.echo(f"Outcome: {experiment.status}")
    typer.echo(f"Cost: ${record.cost_usd:.2f}")
    if gpu_s:
        typer.echo(f"GPU hours: {gpu_s / 3600:.2f}")


@contextmanager
def _explain_errors() -> Iterator[None]:
    try:
        yield
    except (MlteamError, ValueError, OSError) as error:
        raise _fail(str(error)) from error
    except subprocess.CalledProcessError as error:
        raise _fail(f"could not create the run's Git repo: {error.stderr.strip()}") from error
    except (OperationalError, psycopg.OperationalError) as error:
        raise _fail(NO_POSTGRES) from error
    except ProgrammingError as error:
        raise _fail(OLD_SCHEMA) from error


def _fail(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(1)
