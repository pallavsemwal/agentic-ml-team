"""The final test, and the refit of the champion that it scores.

Cross-validation leaves a champion that came from a proposal without a model of its own: it has one
for each fold, and its package holds the one from the sample. So before the sealed test set is
opened, its code and settings, as they were cross-validated, train once more on every development
row: all rows but the sealed ones.

The refit comes before the approval, so that the user approves exactly the package that is scored.
It is recorded as a logical job of the champion's experiment, so it happens once. It leaves nothing
in the lab notebook, which agents read.

An agent wrote the code of such a champion, so a backend without a sandbox is refused before any of
that (ADR 0011).

A baseline that is still the champion is scored with the run's own package, as before.
"""

import json
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentic_ml_team import engineer, graph, jobs, scoring
from agentic_ml_team.cross_validation import without_dropped
from agentic_ml_team.evaluator import Evaluator
from agentic_ml_team.execution import Executor
from agentic_ml_team.frozen import development_folds, require_rules
from agentic_ml_team.run_key import hash_data
from agentic_ml_team.scoring import Refit, ScoringError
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
    lock_run,
)
from agentic_ml_team.worker import Limits

NO_SANDBOX = (
    "champion {} came from a proposal. Agents write such code, and it runs only in a sandbox "
    "(ADR 0011).\nStart Docker Desktop, set MLTEAM_WORKER_BACKEND=docker in .env and repeat the "
    "command. Nothing was trained, and the test set stays sealed"
)

# The first of the seeds that the champion was cross-validated with.
SEED = 0


def score_champion(
    engine: Engine,
    executor: Executor,
    evaluator: Evaluator,
    evaluation_dir: Path,
    *,
    run: Run,
    data: Path | None,
    limits: Limits,
    say: Callable[[str], None],
    waiting: Callable[[], None],
) -> Score:
    """Score the run's champion on the sealed test set, once, if the user approved that. ``data``
    is needed for the refit, so not for a baseline or once the refit is done.
    """
    scoring.check_sealed(engine, evaluation_dir, run)
    # A campaign that is still running could make another champion meanwhile.
    with graph._run_lock(engine, run.id, waiting):
        _require_sandbox(engine, executor, run)
        refit = _refit(engine, executor, evaluation_dir, run, data, limits, say)
        return scoring.score_test_set(engine, evaluation_dir, evaluator, run=run, refit=refit)


def _require_sandbox(engine: Engine, executor: Executor, run: Run) -> None:
    """Refuse to run a champion that came from a proposal outside a sandbox, trained or not."""
    with Session(engine) as session:
        champion = scoring.latest_champion(session, run.id)
        if champion is not None and champion.number > 1 and not executor.sandboxed:
            raise ScoringError(NO_SANDBOX.format(champion.number))


def _refit(
    engine: Engine,
    executor: Executor,
    evaluation_dir: Path,
    run: Run,
    data: Path | None,
    limits: Limits,
    say: Callable[[str], None],
) -> Refit | None:
    """The champion's package for the final test, trained now if it was not before. None for a
    baseline, which has one.
    """
    with Session(engine, expire_on_commit=False) as session:
        champion = scoring.latest_champion(session, run.id)
        if champion is None or champion.number == 1:
            return None
        rules = require_rules(session, run.data_hash)
        experiment = session.get_one(Experiment, champion.experiment_id)
        candidate = engineer.built(session, experiment.id)
        package, classes = _done(session, experiment), _classes(session, experiment)
    rows = development_folds(evaluation_dir, rules).rows
    name = f"Champion {champion.number} (experiment {experiment.number})"
    settings = json.loads(candidate.files["settings.json"])
    dropped = tuple(settings["drop_columns"])
    made = Refit(champion.number, experiment.number, len(rows), classes, package or "", dropped)
    if package is not None:
        say(f"{name} was already trained on all {len(rows)} development rows")
        return made
    if data is None:
        raise ScoringError(
            f"champion {champion.number} came from a proposal, so it has to be trained on all the "
            f"{len(rows)} development rows first. Repeat the command with --data <the run's data "
            "file>. The test set stays sealed until you approve"
        )
    if hash_data(data) != run.data_hash:
        raise ScoringError("the data is not the version this run used")
    say(f"Training {name} on all {len(rows)} development rows. The test set is not used for this")
    seeded = candidate.files | {"settings.json": json.dumps(settings | {"seed": SEED})}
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
    return replace(made, package=package)


def _done(session: Session, experiment: Experiment) -> str | None:
    """The package that an earlier command made of this experiment."""
    return session.scalar(
        select(Result.package)
        .join(LogicalJob, LogicalJob.id == Result.logical_job_id)
        .where(
            LogicalJob.experiment_id == experiment.id,
            LogicalJob.split == JobSplit.FINAL,
            Result.authoritative,
        )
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
