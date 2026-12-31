"""The final test, and the refit of each champion that it scores.

Cross-validation leaves a champion without a model to score: it has one for each fold. Its package
holds another: a proposal's, that of the sample, and the baseline's, that of the training split. So
before the sealed test set is opened, the champion's code and settings, as cross-validated, train
once more on every development row: all rows but the sealed ones. The baseline goes the same way, so
that test scores do not favour proposals (#134).

The refit comes before the approval, so that the user approves exactly the package that is scored.
It is recorded as a logical job of the champion's experiment, so it happens once. It leaves nothing
in the lab notebook, which agents read.

It is held to the rules of a fold's fit (#152): one that the time limit cut off, whose code changed
that limit or that left no regular package folder is refused before it is packaged. The next command
trains again. A refit that is recorded already is checked again before it is used.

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
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentic_ml_team import baseline, engineer, graph, jobs, scoring
from agentic_ml_team.cross_validation import invalid_fit, suits, without_dropped
from agentic_ml_team.evaluator import Evaluator
from agentic_ml_team.execution import Executor
from agentic_ml_team.frozen import development_folds, require_rules
from agentic_ml_team.query_folds import is_retrieval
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
    Outcome,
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

# What the user can do about a refused refit.
_CUT_OFF = (
    "The limit is one of the champion's settings, so it is not raised here, and more rows take "
    "longer than a fold does. If this PC was busy, repeat the command when it is not: it trains "
    "again. If that is cut off too, this champion cannot be tested. Raise "
    "MLTEAM_BASELINE_TIME_LIMIT_S and make a new one: mlteam run, then mlteam improve"
)
_INVALID = (
    "Repeating the command trains again, but the same code may well do the same. Then this "
    "champion cannot be tested: make another, with mlteam improve or a new mlteam run"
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
    entry: Callable[[Run], Entry] | None = None,
) -> list[Score]:
    """Score the champions of runs on the same data on its sealed test set, in its one opening, if
    the user approved that. ``data`` is needed for a refit, so not once each is done, or for a run
    without a champion. ``entry`` makes a run ready in another way (``retrieval_final``).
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
                if entry is not None:
                    entries.append(entry(run))
                    continue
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
        if is_retrieval(require_rules(session, run.data_hash)):
            raise ScoringError(NOT_CROSS_VALIDATED)  # Its own package is the untrained model.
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
        name = f"Champion {champion.number} (experiment {experiment.number})"
        by_agent = champion.number > 1
        done, classes = _done(session, experiment), _classes(session, experiment)
        refused = None if done is None else _recheck(executor, run, done, by_agent)
        if done is not None and refused is not None:
            say(f"{name} was trained for the final test before, but that {refused.reason}")
        # Not needed once the refit is done, and a baseline's may be impossible to make again by
        # then: mlteam's training code or the limits may have changed.
        reuse = done is not None and refused is None
        files = {} if reuse else engineer.champion_files(session, run, experiment.id, limits)
    rows = development_folds(evaluation_dir, rules).rows
    if done is not None and refused is None:
        say(f"{name} was already trained on all {len(rows)} development rows")
        dropped = tuple(column["name"] for column in done.training.dropped_columns)
        return Refit(champion.number, experiment.number, len(rows), classes, done.package, dropped)
    if data is None:
        raise ScoringError(
            f"champion {champion.number} has to be trained on all the {len(rows)} development rows "
            "first. Repeat the command with --data <the run's data file>. The test set stays "
            "sealed until you approve"
        )
    if hash_data(data) != run.data_hash:
        raise ScoringError("the data is not the version this run used")
    if done is not None and refused is not None:
        # Only now that another can take its place.
        _refuse(engine, run, done.records.attempt.id, refused)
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
    refused = _problem(trained.output, trained.train_s, settings["time_limit_s"], by_agent)
    if refused is not None:
        _refuse(engine, run, trained.attempt_id, refused)
        raise ScoringError(
            f"the training of champion {champion.number} on all the {len(rows)} development rows "
            f"{refused.reason}.\nThe test set is still sealed, and no approval was asked for.\n"
            f"{refused.advice}"
        )
    tag = f"mlteam-package:{run.id}-final-x{experiment.number}-{trained.number}"
    package = executor.package(trained.output / "package", tag)
    with Session(engine) as session, session.begin():
        lock_run(session, run.id)
        result = jobs.record_result(session, session.get_one(Attempt, trained.attempt_id), package)
        if not result.authoritative:
            raise ScoringError("another command has replaced this training. Repeat the command")
    dropped = tuple(settings["drop_columns"])
    return Refit(champion.number, experiment.number, len(rows), classes, package, dropped)


@dataclass(frozen=True)
class _Refused:
    """Why a refit is not used, and what the user can do."""

    outcome: Outcome
    reason: str
    advice: str


@dataclass(frozen=True)
class _Done:
    """A refit that an earlier command recorded."""

    records: jobs.Current
    training: Training
    package: str


def _done(session: Session, experiment: Experiment) -> _Done | None:
    """The refit of this experiment that counts, by an earlier command."""
    found = session.execute(
        select(LogicalJob, Attempt, Training, Result.package)
        .join(Attempt, Attempt.logical_job_id == LogicalJob.id)
        .join(Training, Training.attempt_id == Attempt.id)
        .join(Result, Result.attempt_id == Attempt.id)
        .where(
            LogicalJob.experiment_id == experiment.id,
            LogicalJob.split == JobSplit.FINAL,
            Result.authoritative,
        )
    ).one_or_none()
    if found is None:
        return None
    job, attempt, training, package = found
    return _Done(jobs.Current(experiment, job, attempt), training, package)


def _recheck(executor: Executor, run: Run, done: _Done, by_agent: bool) -> _Refused | None:
    """Why a recorded refit is not used after all, or None. Before #152 none was checked. Without
    its files nobody can tell, as how long the job took does not show all that was cut off.
    """
    output = executor.refit_output(run.id, done.records)
    if not output.exists():
        why = "cannot be checked, as its files are gone, so it is not used"
        return _Refused(Outcome.UNDETERMINED, why, "")
    training = done.training
    return _problem(output, training.train_s or 0, training.time_limit_s, by_agent)


def _problem(output: Path, train_s: float, time_limit_s: int, by_agent: bool) -> _Refused | None:
    """Why a finished refit may not be packaged, by the rules of a fold's fit, or None."""
    invalid = invalid_fit(output, time_limit_s, by_agent=by_agent, so="so it is not used")
    if invalid is not None:
        return _Refused(*invalid, _INVALID)
    if baseline.hit_time_limit(output, train_s, time_limit_s, by_agent=by_agent):
        why = f"was cut off by the time limit of {time_limit_s} s, so it is not used"
        return _Refused(Outcome.IMPLEMENTATION_FAILED, why, _CUT_OFF)
    return None


def _refuse(engine: Engine, run: Run, attempt_id: UUID, refused: _Refused) -> None:
    with Session(engine) as session, session.begin():
        lock_run(session, run.id)
        jobs.refuse_refit(
            session, session.get_one(Attempt, attempt_id), refused.outcome, refused.reason
        )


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
