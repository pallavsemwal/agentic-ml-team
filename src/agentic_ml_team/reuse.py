"""Starting a run from the finished baseline of another run, without training it again (#200).

A campaign belongs to one run: its rounds, its criteria, its champions and what it spent. So a
second campaign on the same baseline is a new run, with its own copy of what the baseline left: the
fits, the losses, the score and the scoring image. Nothing is trained or scored, and the other run
stays as it is.

The new run may train its tries on another GPU than the baseline had. Scoring does not move with
that: it stays on this machine, with the baseline's own scoring image. The run records which
baseline it reuses and what each of the two trains on, so that whoever reads a gain can see it.

What the baseline cost stays with the run that paid for it. Here it counts as nothing, towards the
money and the GPU hours alike.
"""

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from agentic_ml_team import cross_validation as cv
from agentic_ml_team import jobs, notebook, retrieval_cv, thresholds
from agentic_ml_team.frozen import require_rules
from agentic_ml_team.packages import PackageError
from agentic_ml_team.query_folds import is_retrieval
from agentic_ml_team.run_key import RunKey
from agentic_ml_team.runs import RunError, StartedRun, removed_on_error
from agentic_ml_team.spend import Caps, check_caps
from agentic_ml_team.store import (
    AUDIT_STEPS,
    LOOP_STEPS,
    Attempt,
    FoldPrediction,
    JobSplit,
    LogicalJob,
    Outcome,
    ProposalRecord,
    Result,
    RowLoss,
    Run,
    RunStatus,
    Score,
    Step,
    Training,
    insert_run,
    lock_run,
)
from agentic_ml_team.workspace import create_workspace

LOCAL = "local"

_FROM = "-from-"
_MODAL = "-modal-"


def gpu_of(run_key: str) -> str:
    """What a retrieval run trains on, by its key: ``local``, or such as ``modal-a10``."""
    hypothesis = run_key.split("/")[1].partition(_FROM)[0]
    _, found, gpu = hypothesis.partition(_MODAL)
    return f"modal-{gpu}" if found else LOCAL


def gpu_suffix(gpu: str) -> str:
    """What a run's hypothesis says of it. Nothing of this machine's."""
    return "" if gpu == LOCAL else f"-{gpu}"


def gpu_text(gpu: str) -> str:
    return "this machine's GPU" if gpu == LOCAL else f"Modal's {gpu.removeprefix('modal-').upper()}"


def describe(run: Run, source_key: str) -> str | None:
    """Which baseline a run reuses and what trains where. None for a run that made its own."""
    if run.baseline_of_id is None:
        return None
    assert run.trains_on is not None and run.baseline_trained_on is not None
    said = f"Baseline reused from run {source_key}, not trained again. "
    if run.trains_on == run.baseline_trained_on:
        return said + f"It and this run's tries train on {gpu_text(run.trains_on)}."
    return said + (
        f"Its GPU differs: the baseline trained on {gpu_text(run.baseline_trained_on)}, and this "
        f"run's tries train on {gpu_text(run.trains_on)}. Scoring is the same for both, on this "
        "machine with the baseline's own scoring image."
    )


def source_of(session: Session, run: Run) -> Run:
    """The run whose steps made this run's baseline: itself, unless it reuses one."""
    return run if run.baseline_of_id is None else session.get_one(Run, run.baseline_of_id)


@dataclass(frozen=True)
class Reuse:
    """What a new run from a finished baseline is asked for with."""

    source_id: UUID
    data: Path
    data_hash: str
    trains_on: str
    budget_usd: Decimal
    noise_rule: thresholds.NoiseRule


def start_from(
    engine: Engine, runs_dir: Path, asked: Reuse, caps: Caps, resolve: Callable[[str], str]
) -> StartedRun:
    """Make a run with a copy of the baseline, ready for ``mlteam improve``. If there is one already
    whose campaign has not begun, that is returned.

    ``resolve`` finds a scoring image, and raises ``PackageError`` if it is gone.
    """
    run_id = uuid4()
    directory = runs_dir / str(run_id)
    with (
        removed_on_error(directory),
        Session(engine, expire_on_commit=False) as session,
        session.begin(),
    ):
        # A copy of a copy is one of the original. Its lock also makes a second command wait.
        source = lock_run(session, source_of(session, session.get_one(Run, asked.source_id)).id)
        _check(session, source, asked, resolve)
        key, waiting = _next_key(session, source, asked)
        if waiting is not None:
            return StartedRun(waiting, runs_dir / str(waiting.id), created=False)
        run = insert_run(
            session,
            run_id=run_id,
            run_key=str(key),
            data_hash=source.data_hash,
            brief=source.brief,
            budget_usd=asked.budget_usd,
        )
        assert run is not None, "the key was free, and the source is locked"
        check_caps(session, run, caps)
        run.baseline_of_id = source.id
        run.trains_on, run.baseline_trained_on = asked.trains_on, gpu_of(source.run_key)
        _copy(session, source, run, key)
        session.flush()
        said = describe(run, source.run_key)
        assert said is not None
        notebook.record(
            session,
            jobs.current(session, run.id).experiment.id,
            notebook.EntryKind.RESULT,
            "start",
            said,
            status=Outcome.EVALUATED,
            details={
                "baseline_of": str(source.id),
                "trains_on": run.trains_on,
                "baseline_trained_on": run.baseline_trained_on,
            },
        )
        cv.crown(session, run, asked.noise_rule)
        manifest = {
            "run_id": str(run_id),
            "run_key": run.run_key,
            "data": str(asked.data),
            "data_sha256": run.data_hash,
            "brief": run.brief,
            "refs": [],
            "budget_usd": str(asked.budget_usd),
            "baseline_of": str(source.id),
        }
        create_workspace(directory, run_key=run.run_key, manifest=manifest)
    return StartedRun(run, directory, created=True)


def _check(session: Session, source: Run, asked: Reuse, resolve: Callable[[str], str]) -> None:
    """Refuse a baseline that new tries could not be compared with."""

    def refuse(why: str) -> RunError:
        return RunError(f"the baseline of run {source.run_key} cannot be reused: {why}")

    if source.data_hash != asked.data_hash:
        raise refuse("--data is not the data that it was scored on")
    rules = require_rules(session, source.data_hash)
    if not is_retrieval(rules):
        raise refuse("only that of a retrieval run can")
    found = None if source.status != RunStatus.SUCCEEDED else cv.report(session, source.id)
    if found is None or not found.noise or found.champion != 1 or source.package is None:
        raise refuse("it is not finished. Repeat its mlteam run command first")
    if found.cut_off:
        raise refuse(f"its score is not complete, as the time limit cut off {found.cut_off} fits")
    experiment = found.experiment
    split = (experiment.folds_hash, experiment.test_hash)
    if split != (rules.folds_hash, rules.test_hash):
        raise refuse("it was scored on other folds than the data has now")
    files = retrieval_cv.baseline_files_of(session, source.id)
    if cv.hash_files(files) != experiment.config_hash:
        raise refuse(
            "mlteam's own fine-tune or scoring code has changed since. Undo that, or make a new "
            "baseline"
        )
    if experiment.package != source.package:
        raise refuse("it was scored with another image than the run has now")
    try:
        resolve(source.package)
    except PackageError as error:
        raise refuse(f"its scoring image is gone: {error}") from error


def _next_key(session: Session, source: Run, asked: Reuse) -> tuple[RunKey, Run | None]:
    """The key of the next campaign on this baseline, and its run if that is waiting for one."""
    dataset, hypothesis, seed, rung = source.run_key.split("/")
    recipe = hypothesis.removesuffix(gpu_suffix(gpu_of(source.run_key)))
    number = 1
    while True:
        name = f"{recipe}{gpu_suffix(asked.trains_on)}{_FROM}{str(source.id)[:8]}-c{number}"
        key = RunKey.parse("/".join((dataset, name, seed, rung)), source.data_hash)
        taken = session.scalars(select(Run).where(Run.run_key == str(key))).one_or_none()
        if taken is None or not _has_begun(session, taken.id):
            return key, taken
        number += 1


def _has_begun(session: Session, run_id: UUID) -> bool:
    """Whether the run had a campaign, also one that was stopped early."""
    steps = select(func.count()).where(
        Step.run_id == run_id, Step.name.in_((*LOOP_STEPS, *AUDIT_STEPS))
    )
    ideas = select(func.count()).where(ProposalRecord.run_id == run_id)
    return bool(session.scalar(steps) or session.scalar(ideas))


def _copy(session: Session, source: Run, run: Run, key: RunKey) -> None:
    """Give ``run`` the baseline's experiment, and what counts of its fits and their scores."""
    old = jobs.current(session, source.id).experiment
    new = jobs.record_experiment(session, run, hypothesis=key.hypothesis, seed=key.seed)
    for name in ("folds_hash", "test_hash", "config_hash", "code_commit", "package", "status"):
        setattr(new.experiment, name, getattr(old, name))
    counted = session.execute(
        select(LogicalJob, Attempt, Result)
        .join(Result, Result.logical_job_id == LogicalJob.id)
        .join(Attempt, Attempt.id == Result.attempt_id)
        .where(
            LogicalJob.experiment_id == old.id,
            LogicalJob.split.in_((JobSplit.HOLDOUT, JobSplit.CV)),
            Result.authoritative,
        )
        .order_by(Result.id)
    ).all()
    for job, attempt, result in counted:
        _copy_fit(session, run, new, job, attempt, result)
    score = session.scalars(
        select(Score).where(Score.run_id == source.id, Score.split == "validation")
    ).one_or_none()
    if score is not None:
        session.add(
            Score(
                run_id=run.id, split=score.split, data_hash=score.data_hash, package=score.package,
                metric=score.metric, value=score.value,
            )
        )  # fmt: skip
    run.status, run.package = RunStatus.SUCCEEDED, source.package


def _copy_fit(
    session: Session, run: Run, new: jobs.Current, job: LogicalJob, attempt: Attempt, result: Result
) -> None:
    """One fit and its losses. Its times are those of the real one, and its cost and GPU time are
    not counted again.
    """
    if job.split == JobSplit.HOLDOUT:
        own_job, own = new.job, new.attempt
    else:
        own_job = LogicalJob(
            id=uuid4(), experiment_id=new.experiment.id, split=job.split, fold=job.fold,
            seed=job.seed,
        )  # fmt: skip
        session.add(own_job)
        session.flush()
        own = Attempt(
            id=uuid4(),
            logical_job_id=own_job.id,
            number=1,
            submission_id=jobs.submission_id(run.id, new.experiment, own_job, 1),
        )
        session.add(own)
    own_job.status, own_job.created_at = job.status, job.created_at
    own.state, own.created_at, own.ended_at = attempt.state, attempt.created_at, attempt.ended_at
    session.flush()
    training = session.get(Training, attempt.id)
    if training is not None:
        session.add(
            Training(
                attempt_id=own.id, preset=training.preset, time_limit_s=training.time_limit_s,
                dropped_columns=training.dropped_columns, reason=training.reason,
                settings=training.settings, train_s=training.train_s,
                created_at=training.created_at,
            )
        )  # fmt: skip
    left = Result(
        logical_job_id=own_job.id, attempt_id=own.id, package=result.package, authoritative=True,
        created_at=result.created_at,
    )  # fmt: skip
    session.add(left)
    session.flush()
    scored = session.get(FoldPrediction, result.id)
    if scored is None:
        return
    session.add(
        FoldPrediction(
            result_id=left.id, rows=scored.rows, classes=scored.classes,
            probabilities=scored.probabilities,
        )
    )  # fmt: skip
    session.flush()
    for loss in session.scalars(select(RowLoss).where(RowLoss.result_id == result.id)):
        session.add(RowLoss(result_id=left.id, metric=loss.metric, losses=loss.losses))
