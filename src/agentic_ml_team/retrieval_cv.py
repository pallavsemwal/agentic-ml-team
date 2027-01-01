"""Cross-validation of a fine-tune over frozen query folds: ``cross_validation`` for retrieval.

A fit trains on the queries of the other folds. Then the evaluator has the run's encoder package
encode the fold's queries and the whole corpus with that fit's model, ranks the passages itself and
scores each query against labels that no job gets. What is recorded, and how, is as for tables: a
query is what a row is there.

Jobs get files that are made here for them. The data folder also holds the test queries and every
label, so it is never given to one.
"""

import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Protocol
from uuid import UUID

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentic_ml_team import cross_validation as cv
from agentic_ml_team import jobs, neural, query_folds, thresholds
from agentic_ml_team.beir_data import CORPUS
from agentic_ml_team.encoders import Vectors, free_memory, rank
from agentic_ml_team.encoding_setup import setup_problem
from agentic_ml_team.evaluator import EvaluationError, cause_of
from agentic_ml_team.execution import Executor, FitError
from agentic_ml_team.frozen import development_folds, require_rules
from agentic_ml_team.metrics import LABELS, Unit, losses_by, mean_score
from agentic_ml_team.neural import NeuralSettings, NeuralTraining, RetrievalData
from agentic_ml_team.run_key import hash_data
from agentic_ml_team.scoring import Scored, ScoringError, keep_validation_score
from agentic_ml_team.store import (
    Attempt,
    EvaluationRules,
    Experiment,
    JobSplit,
    LogicalJob,
    Outcome,
    Run,
    Training,
    lock_run,
)
from agentic_ml_team.worker import Limits

DEPTH = 100  # How many passages of each ranking are scored: recall@100 needs that many.


class Encodes(Protocol):
    """What this needs of ``encoders.Encoder``."""

    def encode(
        self,
        package: str,
        artifacts: Path | None,
        *,
        queries: Sequence[str],
        passages: Sequence[str],
    ) -> Vectors: ...


@dataclass(frozen=True)
class Corpus:
    """Every passage, by descending ID. ``rank`` keeps the order given for passages that are
    equally similar, and BEIR's evaluator puts the higher ID first, so the scores agree.
    """

    table: pa.Table  # ``passage_id``, ``text``.

    @classmethod
    def read(cls, data: Path) -> "Corpus":
        table = pq.read_table(data / CORPUS, columns=["passage_id", "text"])
        return cls(table.take(pc.sort_indices(table, [("passage_id", "descending")])))

    @cached_property
    def ids(self) -> list[str]:
        return list(self.table.column("passage_id").to_pylist())

    @cached_property
    def texts(self) -> list[str]:
        return list(self.table.column("text").to_pylist())


@dataclass(frozen=True)
class Frozen:
    """A dataset as it was frozen, without its test queries."""

    rules: EvaluationRules
    development: pa.Table
    corpus: Corpus

    @classmethod
    def read(cls, engine: Engine, evaluation_dir: Path, run: Run, data: Path) -> "Frozen":
        if hash_data(data) != run.data_hash:
            raise ScoringError("the data is not the version this run used")
        with Session(engine, expire_on_commit=False) as session:
            rules = require_rules(session, run.data_hash)
        if not query_folds.is_retrieval(rules):
            raise ScoringError("this data was frozen as a table, not for retrieval")
        development = query_folds.development_queries(engine, evaluation_dir, run.data_hash)
        return cls(rules, development, Corpus.read(data))


def query_losses(
    encoder: Encodes, package: str, artifacts: Path | None, queries: pa.Table, corpus: Corpus
) -> dict[str, np.ndarray]:
    """Each metric's loss for each query, which come with their labels. The package gets the texts
    only.
    """
    vectors = encoder.encode(
        package,
        artifacts,
        queries=query_folds.encoding_input(queries).column("text").to_pylist(),
        passages=corpus.texts,
    )
    rankings = [[corpus.ids[place] for place in row] for row in rank(vectors, DEPTH)]
    relevance = query_folds.labels(queries).relevance
    return {name: loss(rankings, relevance) for name, loss in losses_by(Unit.QUERY).items()}


def score_untrained(
    engine: Engine,
    executor: Executor,
    encoder: Encodes,
    evaluation_dir: Path,
    *,
    run: Run,
    data: Path,
    start_model: str,
) -> Scored:
    """Score the run's encoder package without a trained model on every development query, once.

    That is what the start model does by itself. It is kept as the run's validation score, for
    reference: it is no experiment, so it never becomes a champion.
    """
    if (known := cv_reference(engine, run)) is not None:
        return known
    frozen = Frozen.read(engine, evaluation_dir, run, data)
    assert run.package is not None
    with Session(engine) as session:
        attempt_id = jobs.current(session, run.id).attempt.id
    with _on_gpu(executor, run, attempt_id):
        losses = query_losses(encoder, run.package, None, frozen.development, frozen.corpus)
    scores = {name: mean_score(name, values) for name, values in losses.items()}
    text = ", ".join(f"{LABELS[name]} {scores[name]:.4f}" for name in cv.said(losses))
    metric = frozen.rules.metric
    return keep_validation_score(
        engine,
        run,
        metric,
        scores[metric],
        f"For reference, {start_model} without any training on all {len(frozen.development)} "
        f"development queries: {text}",
        scores,
    )


def cv_reference(engine: Engine, run: Run) -> Scored | None:
    """The untrained model's score, if the run has it."""
    from agentic_ml_team.scoring import _find_score

    with Session(engine, expire_on_commit=False) as session:
        found = _find_score(session, run)
    return None if found is None else Scored(found, created=False)


class _on_gpu:
    """Counts the time spent in it towards the run's GPU hours, also if it fails. That is a little
    more than the job had the GPU for: it includes writing its input and ranking.
    """

    def __init__(self, executor: Executor, run: Run, attempt_id: UUID) -> None:
        self._executor, self._run, self._attempt_id = executor, run, attempt_id

    def __enter__(self) -> None:
        self._started = time.monotonic()

    def __exit__(self, *_: object) -> None:
        seconds = time.monotonic() - self._started
        self._executor.count_gpu(self._run.id, self._attempt_id, seconds)


def cross_validate(
    engine: Engine,
    executor: Executor,
    encoder: Encodes,
    evaluation_dir: Path,
    *,
    run: Run,
    data: Path,
    settings: NeuralSettings,
    limits: Limits,
    n_seeds: int,
    noise_rule: thresholds.NoiseRule,
    say: Callable[[str], None],
) -> None:
    """Do the baseline fine-tune's fits that are still missing, then record it as champion 1. See
    ``cross_validation.cross_validate``.
    """
    if run.package is None:
        raise ScoringError("this run did not produce an encoder package")
    with Session(engine, expire_on_commit=False) as session:
        rules = require_rules(session, run.data_hash)
    files = neural.baseline_files(settings, seed=None)
    seeds, _ = cv.plan(engine, executor, run, rules, cv.hash_files(files), n_seeds, say)
    with Session(engine) as session:
        experiment_id = jobs.current(session, run.id).experiment.id
    score_folds(
        engine, executor, encoder, evaluation_dir,
        run=run, data=data, experiment_id=experiment_id, files=files, package=run.package,
        training=NeuralTraining(settings.model_dump(), settings.summary()), limits=limits,
        seeds=range(seeds), say=say,
    )  # fmt: skip
    cv._crown(engine, run, noise_rule)


def score_folds(
    engine: Engine,
    executor: Executor,
    encoder: Encodes,
    evaluation_dir: Path,
    *,
    run: Run,
    data: Path,
    experiment_id: UUID,
    files: dict[str, str],
    package: str,
    training: NeuralTraining,
    limits: Limits,
    seeds: Sequence[int],
    say: Callable[[str], None],
) -> None:
    """Do an experiment's fits on every frozen fold with these seeds, except those it has.

    ``files`` are its code and settings, without a seed, and ``package`` is its encoder package.
    ``limits`` is without the time limit, which follows from ``training``. A fit that fails, or that
    is cut off, raises ``FitError``; one that cannot be scored raises ``EvaluationError``.

    Every experiment is scored in the same way: with mlteam's own ``encode.py``, and the start
    model's pooling, prompts and tokenizer (``encoding_setup``).
    """
    if (other := neural.encoder_problem(files)) is not None:
        raise ScoringError(f"this experiment is not scored: {other}")
    with Session(engine, expire_on_commit=False) as session, session.begin():
        lock_run(session, run.id)
        rules = require_rules(session, run.data_hash)
        assert rules.n_folds is not None
        experiment = session.get_one(Experiment, experiment_id)
        jobs.add_folds(session, experiment, rules.n_folds, seeds)
        done = cv._finished(session, experiment_id)
    missing = [
        (fold, seed) for seed in seeds for fold in range(rules.n_folds) if (fold, seed) not in done
    ]
    if not missing:
        return
    frozen = Frozen.read(engine, evaluation_dir, run, data)
    folds = development_folds(evaluation_dir, rules)
    config_hash = cv.hash_files(files)
    limits = Limits(limits.memory_mb, limits.cpus, training.time_limit_s + neural.OVERHEAD_S)
    total = rules.n_folds * len(seeds)
    for number, (fold, seed) in enumerate(missing, total - len(missing) + 1):
        inputs = query_folds.training_input(frozen.development, folds, fold)
        work = evaluation_dir / "work"
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="fold-", dir=work, ignore_cleanup_errors=True
        ) as folder:
            neural.write_training_data(
                RetrievalData(inputs.queries, inputs.pairs, frozen.corpus.table),
                inputs.queries.column("query_id").to_pylist(),
                Path(folder) / "data",
            )
            free_memory()  # Also what scoring the last fold left.
            fit = executor.fit(
                run.id, fold, seed, Path(folder) / "data", neural.with_seed(files, seed), limits,
                training, config_hash, experiment_id=experiment_id,
            )  # fmt: skip
        what = f"fold {fold + 1} with seed {seed}"
        problem = neural.fit_problem(fit.output, training.time_limit_s) or setup_problem(
            fit.output / "package"
        )
        if problem is not None:
            cv._record_failure(
                engine, run, fit, Outcome.INVALID_PACKAGE, problem, f"its training {problem}"
            )
            raise FitError(f"training on {what} {problem}, so it was not scored")
        artifacts = fit.output / "package"
        held_out = query_folds.in_fold(frozen.development, folds, fold)
        try:
            with _on_gpu(executor, run, fit.attempt_id):
                losses = query_losses(encoder, package, artifacts, held_out, frozen.corpus)
        except EvaluationError as error:
            cv._record_failure(engine, run, fit, cause_of(error), str(error).splitlines()[0])
            raise EvaluationError(f"{what}: {error}") from error
        rows = query_folds.labels(held_out).queries
        cv._record(engine, run, fit, package, rows, [], np.empty((0, 0)), losses, None)
        shutil.rmtree(artifacts, ignore_errors=True)  # As for tables: the losses are kept.
        report = neural.read_report(fit.output)
        memory = "" if report is None or report.peak_vram_mb is None else report.peak_vram_mb
        say(
            f"  {number}/{total}: seed {seed}, fold {fold + 1}: {cv.in_short(losses)} "
            f"(trained in {fit.train_s:.0f} s{f', peak VRAM {memory} MB' if memory else ''})"
        )


def baseline_files_of(session: Session, run_id: UUID) -> dict[str, str]:
    """The code and settings of a run's baseline, without a seed, from its records. The code is
    mlteam's own: compare its hash with the experiment's, as an update of mlteam may change it.
    """
    experiment = jobs.current(session, run_id).experiment
    settings = session.scalars(
        select(Training.settings)
        .join(Attempt, Attempt.id == Training.attempt_id)
        .join(LogicalJob, LogicalJob.id == Attempt.logical_job_id)
        .where(
            LogicalJob.experiment_id == experiment.id,
            LogicalJob.split == JobSplit.CV,
            Training.settings.is_not(None),
        )
        .order_by(Training.created_at.desc())
        .limit(1)
    ).one_or_none()
    if settings is None:
        raise ScoringError("this run has no fine-tune that was trained")
    return neural.baseline_files(NeuralSettings.model_validate(settings), seed=None)
