"""The final test, and the refit of each champion that it scores.

Cross-validation leaves a champion without a model to score: it has one for each fold. Its package
holds another: a proposal's, that of the sample, and the baseline's, that of the training split. So
before the sealed test set is opened, the champion's code and settings, as cross-validated, train
once more on every development row: all rows but the sealed ones. The baseline goes the same way, so
that test scores do not favour proposals (#134).

The refit comes before the approval, so that the user approves exactly the package that is scored.
It is recorded as a logical job of the champion's experiment, so it happens once. It leaves nothing
in the lab notebook, which agents read.

An agent wrote the code of a champion that came from a proposal, so a backend without a sandbox is
refused before any of that (ADR 0011).

A run is refused while its leakage audit is open: a flagged column has no answer, or the champion
was not scored again without one that the user agreed to drop. The test set is not used on a leak.

A run whose cross-validation has not finished is refused: it has no champion yet. Any other run
without a champion is not cross-validated at all: its package is hand-built or a constant, or the
frozen metric is one of a number. It is scored with its own package.
"""

import json
import tempfile
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentic_ml_team import engineer, graph, jobs, scoring
from agentic_ml_team.cross_validation import suits, without_dropped
from agentic_ml_team.evaluator import Evaluator
from agentic_ml_team.execution import Executor
from agentic_ml_team.frozen import development_folds, require_rules
from agentic_ml_team.run_key import hash_data
from agentic_ml_team.scoring import Entry, Refit, ScoringError
from agentic_ml_team.spec import DroppedColumn, TrainingSettings
from agentic_ml_team.splits import read_table
from agentic_ml_team.store import (
    Attempt,
    Experiment,
    FoldPrediction,
    JobSplit,
    LogicalJob,
    Result,
    Run,
    Score,
    Training,
    lock_run,
)
from agentic_ml_team.worker import Limits

NO_SANDBOX = (
    "champion {} came from a proposal. Agents write such code, and it runs only in a sandbox "
    "(ADR 0011).\nStart Docker Desktop, set MLTEAM_WORKER_BACKEND=docker in .env and repeat the "
    "command. Nothing was trained, and the test set stays sealed"
)

NOT_CROSS_VALIDATED = (
    "this run's cross-validation has not finished, so it has no champion yet. Finish it first: "
    "repeat its mlteam run command. The test set stays sealed"
)

# The first of the seeds that the champion was cross-validated with.
SEED = 0


def score_champions(
    engine: Engine,
    executor: Executor,
    evaluator: Evaluator,
    evaluation_dir: Path,
    *,
    runs: Sequence[Run],
    data: Path | None,
    limits: Limits,
    say: Callable[[str], None],
    waiting: Callable[[], None],
) -> list[Score]:
    """Score the champions of runs on the same data on its sealed test set, in its one opening, if
    the user approved that. ``data`` is needed for a refit, so not once each is done, or for a run
    without a champion.
    """
    scoring.check_sealed(engine, evaluation_dir, runs)
    with ExitStack() as locks:
        # A campaign that is still running could make another champion meanwhile. The locks are
        # taken in the order of the IDs, so that two commands cannot wait for each other.
        for run in sorted(runs, key=lambda run: run.id):
            locks.enter_context(graph._run_lock(engine, run.id, waiting))
        for run in runs:
            with scoring.naming(run, len(runs)):
                _require_sandbox(engine, executor, run)
                _require_cross_validated(engine, run)
                with Session(engine) as session:
                    scoring.require_audit_settled(session, run)
        entries = []
        for run in runs:
            if len(runs) > 1:
                say(f"Run {run.run_key}")
            with scoring.naming(run, len(runs)):
                refit = _refit(engine, executor, evaluation_dir, run, data, limits, say)
            entries.append(Entry(run, refit))
        return scoring.score_test_set(engine, evaluation_dir, evaluator, entries)


def _require_sandbox(engine: Engine, executor: Executor, run: Run) -> None:
    """Refuse to run a champion that came from a proposal outside a sandbox, trained or not."""
    with Session(engine) as session:
        champion = scoring.latest_champion(session, run.id)
        if champion is not None and champion.number > 1 and not executor.sandboxed:
            raise ScoringError(NO_SANDBOX.format(champion.number))


def _require_cross_validated(engine: Engine, run: Run) -> None:
    """Refuse a run whose cross-validation has not finished. It has no champion yet, and its own
    package saw only the training split: the one opening would be wasted on it.
    """
    with Session(engine) as session:
        if scoring.latest_champion(session, run.id) is not None:
            return
        # As the graph decides whether a run is cross-validated.
        trained = session.get(Training, jobs.current(session, run.id).attempt.id) is not None
        if trained and suits(require_rules(session, run.data_hash).metric):
            raise ScoringError(NOT_CROSS_VALIDATED)


def _refit(
    engine: Engine,
    executor: Executor,
    evaluation_dir: Path,
    run: Run,
    data: Path | None,
    limits: Limits,
    say: Callable[[str], None],
) -> Refit | None:
    """The champion's package for the final test, trained now if it was not before. None for a run
    without a champion, which is scored with its own.
    """
    with Session(engine, expire_on_commit=False) as session:
        champion = scoring.latest_champion(session, run.id)
        if champion is None:
            return None
        rules = require_rules(session, run.data_hash)
        experiment = session.get_one(Experiment, champion.experiment_id)
        done, classes = _done(session, experiment), _classes(session, experiment)
        # Not needed once the refit is done, and a baseline's may be impossible to make again by
        # then: mlteam's training code or the limits may have changed.
        files = {} if done else engineer.champion_files(session, run, experiment.id, limits)
    rows = development_folds(evaluation_dir, rules).rows
    name = f"Champion {champion.number} (experiment {experiment.number})"
    if done is not None:
        say(f"{name} was already trained on all {len(rows)} development rows")
        package, dropped = done
        return Refit(champion.number, experiment.number, len(rows), classes, package, dropped)
    if data is None:
        raise ScoringError(
            f"champion {champion.number} has to be trained on all the {len(rows)} development rows "
            "first. Repeat the command with --data <the run's data file>. The test set stays "
            "sealed until you approve"
        )
    if hash_data(data) != run.data_hash:
        raise ScoringError("the data is not the version this run used")
    say(f"Training {name} on all {len(rows)} development rows. The test set is not used for this")
    settings = json.loads(files["settings.json"])
    seeded = files | {"settings.json": json.dumps(settings | {"seed": SEED})}
    table, files = without_dropped(read_table(data), seeded)
    training = TrainingSettings(
        preset=settings["preset"],
        time_limit_s=settings["time_limit_s"],
        drop_columns=[
            DroppedColumn(name=column, reason="as cross-validated")
            for column in settings["drop_columns"]
        ],
        reason=f"The refit of champion {champion.number} on every development row",
    )
    work = evaluation_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="refit-", dir=work, ignore_cleanup_errors=True
    ) as folder:
        path = Path(folder) / "train.parquet"
        pq.write_table(table.take(pa.array(rows)), path)
        trained = executor.refit(run.id, experiment.id, path, files, limits, training)
    tag = f"mlteam-package:{run.id}-final-x{experiment.number}-{trained.number}"
    package = executor.package(trained.output / "package", tag)
    with Session(engine) as session, session.begin():
        lock_run(session, run.id)
        result = jobs.record_result(session, session.get_one(Attempt, trained.attempt_id), package)
        if not result.authoritative:
            raise ScoringError("another command has replaced this training. Repeat the command")
    dropped = tuple(settings["drop_columns"])
    return Refit(champion.number, experiment.number, len(rows), classes, package, dropped)


def _done(session: Session, experiment: Experiment) -> tuple[str, tuple[str, ...]] | None:
    """The package that an earlier command made of this experiment, and the columns that were
    dropped from its data.
    """
    found = session.execute(
        select(Result.package, Training.dropped_columns)
        .join(Training, Training.attempt_id == Result.attempt_id)
        .join(LogicalJob, LogicalJob.id == Result.logical_job_id)
        .where(
            LogicalJob.experiment_id == experiment.id,
            LogicalJob.split == JobSplit.FINAL,
            Result.authoritative,
        )
    ).one_or_none()
    if found is None:
        return None
    return found.package, tuple(column["name"] for column in found.dropped_columns)


def _classes(session: Session, experiment: Experiment) -> list[str]:
    """The target's classes, in the order that cross-validation gave them."""
    found = session.scalars(
        select(FoldPrediction.classes)
        .join(Result, Result.id == FoldPrediction.result_id)
        .join(LogicalJob, LogicalJob.id == Result.logical_job_id)
        .where(LogicalJob.experiment_id == experiment.id, Result.authoritative)
        .limit(1)
    )
    return list(found.one())
