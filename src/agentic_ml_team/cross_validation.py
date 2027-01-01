"""Cross-validation of an experiment: one fit per frozen fold and seed (ADR 0004, 0007).

``cross_validate`` scores a run's baseline and makes it champion 1. ``score_candidate`` scores a
proposal that the ML engineer built, on the same folds and seeds.

A run uses the first few of the frozen seeds (MLTEAM_CV_SEEDS), so experiments stay paired.

Every development row is scored, once per seed, by a model that did not train on it. The sealed
test rows take no part. Each fit is a logical job. The evaluator runs the experiment's one model
package with each fit's model, and the probabilities and per-row losses go to Postgres.

Fits run one at a time, a whole seed before the next. A fold that has its losses is never done
again unless the experiment's settings, code or package changed.
"""

import hashlib
import json
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import Engine, func, select, true
from sqlalchemy.orm import Session

from agentic_ml_team import baseline, jobs, notebook, thresholds
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.evaluator import EvaluationError, Evaluator, cause_of
from agentic_ml_team.execution import Executor, Fit, FitError, StaleAttempt
from agentic_ml_team.frozen import development_folds, require_rules
from agentic_ml_team.metrics import LABELS, ROW_LOSSES, Unit, is_of_queries, losses_by, mean_score
from agentic_ml_team.noise import Noise, measure
from agentic_ml_team.run_key import hash_data
from agentic_ml_team.scoring import ScoringError
from agentic_ml_team.spec import TrainingSettings
from agentic_ml_team.splits import Folds, read_table
from agentic_ml_team.store import (
    Attempt,
    Champion,
    EvaluationRules,
    Experiment,
    FoldPrediction,
    JobSplit,
    LogicalJob,
    Outcome,
    Result,
    RowLoss,
    Run,
    lock_run,
)
from agentic_ml_team.untrusted import is_plain_folder
from agentic_ml_team.worker import Limits

# What the folds' models train for, whatever metric the data is frozen with: the acceptance rule
# compares probabilities. AutoGluon has no Brier score, and log loss serves both.
TRAINING_METRIC = "log_loss"

# Frozen metrics of a number rather than a class: there are no class probabilities to score.
_REGRESSION = ("mae", "rmse")


# What is said of a score in short: the main metric first.
_SAID = (("log_loss", "accuracy"), ("ndcg_at_10", "recall_at_100"))


class CutOff(MlteamError):
    """A candidate's fit ran into the time limit, so its score is not complete."""


def suits(metric: str) -> bool:
    """Whether data frozen with this metric can be cross-validated on per-row losses."""
    return metric not in _REGRESSION


def metrics_of(rules: EvaluationRules) -> tuple[str, ...]:
    """The metrics that data frozen like this has a loss in, for each row or query."""
    return tuple(losses_by(Unit.QUERY) if is_of_queries(rules.metric) else ROW_LOSSES)


def said(metrics: Mapping[str, object]) -> tuple[str, str]:
    """The two of these metrics to name in short, the main one first."""
    return next(pair for pair in _SAID if pair[0] in metrics)


def in_short(losses: Mapping[str, np.ndarray]) -> str:
    return ", ".join(
        f"{LABELS[name]} {mean_score(name, losses[name]):.4f}" for name in said(losses)
    )


def cross_validate(
    engine: Engine,
    executor: Executor,
    evaluator: Evaluator,
    evaluation_dir: Path,
    *,
    run: Run,
    data: Path,
    training: TrainingSettings,
    limits: Limits,
    n_seeds: int,
    noise_rule: thresholds.NoiseRule,
    say: Callable[[str], None],
) -> None:
    """Do the fits that are still missing, then record the experiment as champion 1, and what
    ``noise_rule`` makes of its noise for the dataset.

    It uses the first ``n_seeds`` frozen seeds, or all of them if fewer are frozen. Once it has
    started, its number of seeds does not change.
    """
    if run.package is None:
        raise ScoringError("this run did not produce a model package")
    if hash_data(data) != run.data_hash:
        raise ScoringError("the data is not the version this run used")
    with Session(engine, expire_on_commit=False) as session:
        rules = require_rules(session, run.data_hash)
    folds = development_folds(evaluation_dir, rules)
    table = read_table(data)
    assert rules.n_folds is not None and rules.n_seeds is not None

    def files(seed: int | None) -> dict[str, str]:
        return baseline.job_files(
            training, target=rules.target, metric=TRAINING_METRIC, limits=limits, seed=seed
        )

    config_hash = hash_files(files(None))
    seeds, done = plan(engine, executor, run, rules, config_hash, n_seeds, say)
    total = rules.n_folds * seeds
    package = evaluator.resolve(run.package)
    for seed in range(seeds):
        for fold in range(rules.n_folds):
            if (fold, seed) in done:
                continue
            losses, train_s, cut_off = _score_fold(
                engine, executor, evaluator, evaluation_dir,
                run=run, package=package, table=table, rules=rules, folds=folds,
                fold=fold, seed=seed, files=files(seed), training=training, limits=limits,
                config_hash=config_hash,
            )  # fmt: skip
            done.add((fold, seed))
            say(
                f"  {len(done)}/{total}: seed {seed}, fold {fold + 1}: "
                f"{in_short(losses)} (trained in {train_s:.0f} s)"
                f"{'. CUT OFF by the time limit' if cut_off else ''}"
            )
    _crown(engine, run, noise_rule)


def plan(
    engine: Engine,
    executor: Executor,
    run: Run,
    rules: EvaluationRules,
    config_hash: str,
    n_seeds: int,
    say: Callable[[str], None],
) -> tuple[int, set[tuple[int, int]]]:
    """Record what the run's own experiment trains with, and its folds. Returns how many seeds it
    uses and which (fold, seed) pairs are done.
    """
    assert rules.n_folds is not None and rules.n_seeds is not None
    _record_lineage(engine, executor, run, config_hash)
    with Session(engine) as session, session.begin():
        lock_run(session, run.id)
        experiment = jobs.current(session, run.id).experiment
        seeds = jobs.plan_folds(session, experiment, rules.n_folds, min(n_seeds, rules.n_seeds))
    with Session(engine) as session:
        done = _finished(session, jobs.current(session, run.id).experiment.id)
    say(
        f"Cross-validating: {rules.n_folds} folds x {seeds} of the {rules.n_seeds} frozen seeds, "
        f"{len(done)} done"
    )
    if seeds != n_seeds:
        why = (
            "no more are frozen" if seeds == rules.n_seeds < n_seeds else "this run began with them"
        )
        say(f"  Seeds used: {seeds}, not the {n_seeds} of MLTEAM_CV_SEEDS: {why}")
    return seeds, done


def _score_fold(
    engine: Engine,
    executor: Executor,
    evaluator: Evaluator,
    evaluation_dir: Path,
    *,
    run: Run,
    package: str,
    table: pa.Table,
    rules: EvaluationRules,
    folds: Folds,
    fold: int,
    seed: int,
    files: dict[str, str],
    training: TrainingSettings,
    limits: Limits,
    config_hash: str,
    experiment_id: UUID | None = None,
) -> tuple[dict[str, np.ndarray], float, bool]:
    """Train on the other folds, and record this fold's probabilities and losses. Without
    ``experiment_id``, they are those of the run's own experiment. Returns the losses, how long
    training took and whether the time limit cut it off. A proposal's fit whose code changed the
    time limit is invalid, and so is any fit that left no regular package folder: that raises
    ``FitError``, and nothing is scored.
    """
    held_out = folds.rows_in(fold)
    labels = table.column(rules.target)
    classes = class_names(labels.take(pa.array(folds.rows)))
    table, files = without_dropped(table, files)
    work = evaluation_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="fold-", dir=work, ignore_cleanup_errors=True
    ) as folder:
        path = Path(folder) / "train.parquet"
        pq.write_table(table.take(pa.array(np.compress(folds.fold != fold, folds.rows))), path)
        fit = executor.fit(
            run.id, fold, seed, path, files, limits, training, config_hash,
            experiment_id=experiment_id,
        )  # fmt: skip
    limit_s, by_agent = training.time_limit_s, experiment_id is not None
    artifacts = fit.output / "package"
    invalid = invalid_fit(fit.output, limit_s, by_agent=by_agent, so="so it was not scored")
    if invalid is not None:
        cause, why = invalid
        _record_failure(engine, run, fit, cause, why, f"its training {why}")
        raise FitError(f"training on fold {fold + 1} with seed {seed} {why}")
    try:
        probabilities = evaluator.probabilities(
            package, artifacts, table, held_out, rules.target, classes
        )
    except EvaluationError as error:
        _record_failure(engine, run, fit, cause_of(error), str(error).splitlines()[0])
        raise EvaluationError(f"fold {fold + 1} with seed {seed}: {error}") from error
    names = {name: index for index, name in enumerate(classes)}
    truth = np.array([names[str(label)] for label in labels.take(pa.array(held_out)).to_pylist()])
    losses = {name: loss(probabilities, truth) for name, loss in ROW_LOSSES.items()}
    cut_off = baseline.hit_time_limit(fit.output, fit.train_s, limit_s, by_agent=by_agent)
    _record(
        engine, run, fit, package, held_out, classes, probabilities, losses,
        limit_s if cut_off else None,
    )  # fmt: skip
    # Models can be large, and all that later steps need from this one is in Postgres.
    shutil.rmtree(artifacts, ignore_errors=True)
    return losses, fit.train_s, cut_off


def invalid_fit(
    output: Path, time_limit_s: int, *, by_agent: bool, so: str
) -> tuple[Outcome, str] | None:
    """Why nothing may use what a finished training job left, or None. ``so`` is what follows
    from it, for the reason. A fit that the time limit cut off is not invalid.
    """
    if by_agent and (problem := baseline.limit_problem(output, time_limit_s)):
        return Outcome.IMPLEMENTATION_FAILED, f"was invalid, {so}: {problem}"
    if not is_plain_folder(output / "package"):
        # The training wrote it, so it could be a link to the labels, which the next job would
        # then be given.
        return Outcome.INVALID_PACKAGE, f"left no regular package folder, {so}"
    return None


def class_names(labels: pa.ChunkedArray) -> list[str]:
    """The target's classes as text, in the order of their values."""
    return [str(value) for value in sorted(set(labels.to_pylist()) - {None})]


def without_dropped(table: pa.Table, files: dict[str, str]) -> tuple[pa.Table, dict[str, str]]:
    """The data without the columns that a job's settings drop, and the job's files, whose settings
    then have none left to drop.

    Dropping them is not left to the training code, which an agent may have rewritten (#121). The
    experiment keeps its own files, with the columns named, and its hash is of those.
    """
    settings = json.loads(files["settings.json"])
    if not settings["drop_columns"]:
        return table, files
    kept = table.drop_columns(settings["drop_columns"])
    return kept, files | {"settings.json": json.dumps(settings | {"drop_columns": []})}


def hash_files(files: dict[str, str]) -> str:
    """A hash of what every fit works from: the training code, its environment and settings."""
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def code_commit() -> str | None:
    """The commit of the mlteam that is running, or None if it does not run from its Git repo."""

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(Path(__file__).parent), *arguments]
        result = subprocess.run(command, capture_output=True, encoding="utf-8", check=True)
        return result.stdout.strip()

    try:
        changed = git("status", "--porcelain", "--untracked-files=normal", "--", ".")
        return git("rev-parse", "HEAD") + ("+changes" if changed else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def _record_lineage(engine: Engine, executor: Executor, run: Run, config_hash: str) -> None:
    with Session(engine) as session, session.begin():
        lock_run(session, run.id)
        experiment = jobs.current(session, run.id).experiment
        if (experiment.config_hash, experiment.package) != (config_hash, run.package):
            # Folds from another configuration do not belong to this experiment, nor does one that
            # a killed command left training.
            executor.stop_folds(session, run, "replaced by other training settings")
            jobs.supersede_folds(session, experiment)
        rules = require_rules(session, run.data_hash)
        experiment.data_hash, experiment.test_hash = run.data_hash, rules.test_hash
        experiment.folds_hash = rules.folds_hash
        experiment.config_hash, experiment.package = config_hash, run.package
        experiment.code_commit = code_commit()


def _finished(session: Session, experiment_id: UUID) -> set[tuple[int, int]]:
    """The (fold, seed) pairs whose losses are recorded and count."""
    found = session.execute(
        select(LogicalJob.fold, LogicalJob.seed)
        .join(Result, Result.logical_job_id == LogicalJob.id)
        .where(
            LogicalJob.experiment_id == experiment_id,
            LogicalJob.split == JobSplit.CV,
            Result.authoritative,
        )
    )
    return {(fold, seed) for fold, seed in found}


def score_candidate(
    engine: Engine,
    executor: Executor,
    evaluator: Evaluator,
    evaluation_dir: Path,
    *,
    run: Run,
    data: Path,
    experiment_id: UUID,
    files: dict[str, str],
    training: TrainingSettings,
    limits: Limits,
    seeds: Sequence[int],
    say: Callable[[str], None],
) -> None:
    """Do a proposal's fits on every frozen fold with these seeds, except those it has. Whether it
    becomes the champion is for ``acceptance``. The first fit that the time limit cuts off ends it
    with ``CutOff``: no score of the proposal would be complete.

    ``files`` are the code that the ML engineer built, which every fold trains with. ``training`` is
    only recorded.
    """
    if hash_data(data) != run.data_hash:
        raise ScoringError("the data is not the version this run used")
    with Session(engine, expire_on_commit=False) as session, session.begin():
        lock_run(session, run.id)
        rules = require_rules(session, run.data_hash)
        experiment = session.get_one(Experiment, experiment_id)
        assert experiment.package is not None and rules.n_folds is not None
        config_hash = hash_files(files)
        jobs.add_folds(session, experiment, rules.n_folds, seeds)
        done = _finished(session, experiment_id)
        if cut := cut_off_fits(session, experiment_id):  # Before a killed command could say so.
            raise _cut_off(min(cut), training)
    folds = development_folds(evaluation_dir, rules)
    table = read_table(data)
    package = evaluator.resolve(experiment.package)
    settings = json.loads(files["settings.json"])
    for seed in seeds:
        seeded = files | {"settings.json": json.dumps(settings | {"seed": seed})}
        for fold in range(rules.n_folds):
            if (fold, seed) in done:
                continue
            losses, train_s, cut_off = _score_fold(
                engine, executor, evaluator, evaluation_dir,
                run=run, package=package, table=table, rules=rules, folds=folds,
                fold=fold, seed=seed, files=seeded, training=training, limits=limits,
                config_hash=config_hash, experiment_id=experiment_id,
            )  # fmt: skip
            say(
                f"  Seed {seed}, fold {fold + 1} of {rules.n_folds}: "
                f"{in_short(losses)} (trained in {train_s:.0f} s)"
            )
            if cut_off:
                raise _cut_off((fold, seed), training)


def _cut_off(fit: tuple[int, int], training: TrainingSettings) -> CutOff:
    fold, seed = fit
    return CutOff(
        f"Training on fold {fold + 1} with seed {seed} was cut off by the time limit of "
        f"{training.time_limit_s} s, so its score is not complete and is not compared"
    )


def cut_off_fits(session: Session, experiment_id: UUID) -> set[tuple[int, int]]:
    """The (fold, seed) pairs whose result counts although the time limit cut its training off."""
    run_id = session.get_one(Experiment, experiment_id).run_id
    found = session.execute(
        select(LogicalJob.fold, LogicalJob.seed)
        .join(Result, Result.logical_job_id == LogicalJob.id)
        .where(
            LogicalJob.experiment_id == experiment_id,
            LogicalJob.split == JobSplit.CV,
            Result.authoritative,
            Result.attempt_id.in_(notebook.cut_off_attempts(session, run_id)),
        )
    )
    return {(fold, seed) for fold, seed in found}


def scored_seeds(session: Session, experiment_id: UUID, n_folds: int) -> set[int]:
    """The seeds with a result for every fold. Only those give a score."""
    seeds = [seed for _, seed in _finished(session, experiment_id)]
    return {seed for seed in seeds if seeds.count(seed) == n_folds}


def _record(
    engine: Engine,
    run: Run,
    fit: Fit,
    package: str,
    rows: np.ndarray,
    classes: list[str],
    probabilities: np.ndarray,
    losses: dict[str, np.ndarray],
    cut_off_at_s: int | None,
) -> None:
    """Record the fold's result, its losses and whether the time limit cut its training off, all
    together, so that one never lacks the others. For retrieval ``rows`` are the numbers of its
    queries, and there are no classes or probabilities.
    """
    with Session(engine) as session, session.begin():
        lock_run(session, run.id)
        attempt = _current_attempt(session, run, fit)
        result = jobs.record_result(session, attempt, package)
        session.add(
            FoldPrediction(
                result_id=result.id,
                rows=rows.tolist(),
                classes=classes,
                probabilities=probabilities.tolist(),
            )
        )
        session.flush()
        for name, values in losses.items():
            session.add(RowLoss(result_id=result.id, metric=name, losses=values.tolist()))
        job = session.get_one(LogicalJob, attempt.logical_job_id)
        job.status, job.status_reason = Outcome.EVALUATED, None
        if cut_off_at_s is not None:
            name = f"Fold {job.fold + 1}, seed {job.seed}, try {attempt.number}"
            notebook.record_cut_off(session, attempt, "cross_validate", name, cut_off_at_s)


def _record_failure(
    engine: Engine, run: Run, fit: Fit, cause: Outcome, reason: str, said: str | None = None
) -> None:
    """``said`` is what agents may read of it. Without it, ``reason`` is the evaluator's, which they
    never see.
    """
    with Session(engine) as session, session.begin():
        lock_run(session, run.id)
        attempt = _current_attempt(session, run, fit)
        job = session.get_one(LogicalJob, attempt.logical_job_id)
        job.status, job.status_reason = cause, reason
        notebook.record(
            session,
            job.experiment_id,
            notebook.EntryKind.RESULT,
            "cross_validate",
            f"Fold {job.fold + 1}, seed {job.seed}, try {attempt.number}: "
            f"{said or 'scoring its model failed'}",
            status=cause,
            private_note=None if said else reason,
        )


def _current_attempt(session: Session, run: Run, fit: Fit) -> Attempt:
    """The fit's attempt, if it may still write. The error names it, and is kept with the run's
    steps in Postgres. Its files stay in its own folder.
    """
    attempt = session.get_one(Attempt, fit.attempt_id)
    if not jobs.is_current(session, run.id, attempt, fit.config_hash):
        raise StaleAttempt(
            f"attempt {attempt.id} ended too late: another command has replaced it or its "
            "settings, so what it left was refused"
        )
    return attempt


def _crown(engine: Engine, run: Run, noise_rule: thresholds.NoiseRule) -> None:
    with Session(engine) as session, session.begin():
        lock_run(session, run.id)
        crown(session, run, noise_rule)


def crown(session: Session, run: Run, noise_rule: thresholds.NoiseRule) -> None:
    """Record the run's baseline as its champion 1, unless it already is, and its result. The caller
    must hold the run's row lock.

    Refused unless every fold and seed has a result that counts: another command may have reset
    some since this one did them.
    """
    found = report(session, run.id)
    assert found is not None, "cross-validation has started"
    experiment = found.experiment
    counted = session.scalars(
        select(Result.id)
        .join(LogicalJob, LogicalJob.id == Result.logical_job_id)
        .where(
            LogicalJob.experiment_id == experiment.id,
            LogicalJob.split == JobSplit.CV,
            Result.authoritative,
        )
        .order_by(Result.id)
    ).all()
    if len(counted) != found.total or not found.noise:
        raise ScoringError(
            f"cross-validation is not complete: {len(counted)} of {found.total} fits count, as "
            "another command reset the others. No champion was recorded. To do them again, "
            "repeat the mlteam run command"
        )
    _note_result(session, found)
    keep_thresholds(session, found, noise_rule)
    if session.get(Champion, (run.id, 1)) is None:
        session.add(Champion(run_id=run.id, number=1, experiment_id=experiment.id))
        measured = thresholds.stored(session, run.data_hash, noise_rule)
        limits = (
            f". The smallest gain, or limit as a guard, on this dataset: "
            f"{thresholds.summary(measured)}"
            if measured
            else ""
        )
        notebook.record(
            session,
            experiment.id,
            notebook.EntryKind.DECISION,
            "cross_validate",
            f"Champion 1 of the run: it is the baseline, so no rule had to judge it{limits}",
            details={"results": list(counted)},
        )


def keep_thresholds(session: Session, found: "Report", rule: thresholds.NoiseRule) -> None:
    """Store what the baseline's noise means for its dataset, unless that is known as well or better
    (``thresholds.keep``). A baseline with fits that the time limit cut off is never compared, so it
    sets nothing either.
    """
    if not found.cut_off:
        thresholds.keep(session, found.experiment, found.noise, rule)


def replace_thresholds(
    session: Session, experiment: Experiment, rule: thresholds.NoiseRule
) -> None:
    """Store what the noise of a champion without its leaks means for its dataset, in place of what
    is there. Every fold and seed of it must be scored.
    """
    assert experiment.parent_id is not None, "a baseline does not replace what is there"
    noise = {
        metric: measure(loss_table(session, experiment.id, metric)[1])
        for metric in metrics_of(require_rules(session, experiment.data_hash or ""))
    }
    thresholds.keep(session, experiment, noise, rule)


def _note_result(session: Session, found: "Report") -> None:
    """Put the finished cross-validation in the notebook."""
    main, other = said(found.noise)
    noise = found.noise[main]
    se = "" if noise.se is None else f" (standard error {noise.se:.4f})"
    notebook.record(
        session,
        found.experiment.id,
        notebook.EntryKind.RESULT,
        "cross_validate",
        f"Cross-validated {LABELS[main]} {found.score(main):.4f}{se}, "
        f"{LABELS[other]} {found.score(other):.4f}, "
        f"over {found.n_folds} folds x {found.n_seeds} seeds"
        f"{'. ' if found.warning else ''}{found.warning}",
        status=Outcome.EVALUATED,
        details={
            metric: {"mean": noise.mean, "se": noise.se} for metric, noise in found.noise.items()
        },
    )


@dataclass(frozen=True)
class Report:
    """How a run's experiment did in cross-validation so far."""

    experiment: Experiment
    champion: int | None  # Its number, if it is one of the run's champions.
    n_folds: int
    n_seeds: int  # How many it uses: the first of those the data was frozen with.
    frozen_seeds: int
    done: int
    failed: int  # Jobs whose latest attempt failed.
    # For each metric, once every fold and seed is done. For accuracy it is that
    # of the loss, 1 for a wrong prediction, so accuracy itself is 1 - mean.
    noise: dict[str, Noise]
    seed_means: dict[str, list[float]]
    cut_off: int = 0  # Fits that count although the time limit cut their training off.

    @property
    def total(self) -> int:
        return self.n_folds * self.n_seeds

    def score(self, metric: str) -> float:
        """The metric's own score, such as the accuracy and not the share of wrong predictions."""
        return mean_score(metric, np.array([self.noise[metric].mean]))

    def seed_score(self, metric: str, seed: int) -> float:
        return mean_score(metric, np.array([self.seed_means[metric][seed]]))

    @property
    def warning(self) -> str:
        """What to say next to its score if that is not complete."""
        if not self.cut_off:
            return ""
        return f"Not complete: the time limit cut off {self.cut_off} of {self.done} fits"


def report(session: Session, run_id: UUID) -> Report | None:
    """The run's cross-validation, or None if it has not started."""
    experiment = jobs.current(session, run_id).experiment
    if experiment.data_hash is None:
        return None
    rules = session.get_one(EvaluationRules, experiment.data_hash)
    counted = session.execute(
        select(LogicalJob.status, func.count())
        .where(LogicalJob.experiment_id == experiment.id, LogicalJob.split == JobSplit.CV)
        .group_by(LogicalJob.status)
    )
    counts = {status: count for status, count in counted}
    if not counts or rules.n_folds is None or rules.n_seeds is None:
        return None
    n_seeds = sum(counts.values()) // rules.n_folds  # Every job is recorded at the start.
    done = counts.pop(Outcome.EVALUATED, 0)
    waiting = (Outcome.PENDING, Outcome.RUNNING, Outcome.FINISHED)
    failed = sum(count for status, count in counts.items() if status not in waiting)
    noise, means = {}, {}
    if done == rules.n_folds * n_seeds:
        for metric in metrics_of(rules):
            _, losses = loss_table(session, experiment.id, metric)
            noise[metric] = measure(losses)
            means[metric] = losses.mean(axis=0).tolist()
    champion = session.scalar(
        select(Champion.number).where(Champion.experiment_id == experiment.id)
    )
    return Report(
        experiment, champion, rules.n_folds, n_seeds, rules.n_seeds, done, failed, noise, means,
        cut_off=len(cut_off_fits(session, experiment.id)),
    )  # fmt: skip


def loss_table(
    session: Session, experiment_id: UUID, metric: str, seeds: Sequence[int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """An experiment's per-row losses: the row numbers, and for each a loss with every seed, or
    with each of ``seeds``, in ascending order.

    Two experiments on the same data have the same rows and seeds, in the same order, so the
    paired gains are the champion's table minus the candidate's.
    """
    found = session.execute(
        select(LogicalJob.seed, FoldPrediction.rows, RowLoss.losses)
        .join(Result, Result.logical_job_id == LogicalJob.id)
        .join(FoldPrediction, FoldPrediction.result_id == Result.id)
        .join(RowLoss, RowLoss.result_id == Result.id)
        .where(
            LogicalJob.experiment_id == experiment_id,
            LogicalJob.split == JobSplit.CV,
            Result.authoritative,
            RowLoss.metric == metric,
            true() if seeds is None else LogicalJob.seed.in_(seeds),
        )
    ).all()
    if not found:
        raise ScoringError(f"this experiment has no {metric} for each row")
    rows = np.unique(np.concatenate([np.array(part.rows) for part in found]))
    ordered = sorted({part.seed for part in found} if seeds is None else set(seeds))
    table = np.full((len(rows), len(ordered)), np.nan)
    for part in found:
        table[np.searchsorted(rows, part.rows), ordered.index(part.seed)] = part.losses
    if np.isnan(table).any():
        raise ScoringError("cross-validation is not finished: some rows lack a loss")
    return rows, table
