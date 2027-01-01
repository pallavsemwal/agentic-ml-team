"""The final test of a retrieval run: ``refit`` for fine-tuned embedding models.

The champion's code and settings, as cross-validated, train once more on every development query.
If the champion came from a proposal, the run's baseline goes the same way, and both are scored in
the one opening of the test set. A champion that is the baseline itself is scored alone.

What a table's refit leaves becomes one image. Here a model is two things: its encoder package, and
the folder that training left. So the user approves a hash of both, for every model of the run, and
it is worked out again right before the opening. If any of it changed, the user is asked again.

Until then no job gets anything of a test query. After it, each encoder package gets the texts of
the test queries and of every passage, shuffled and with the network off, but no label and no ID of
the dataset. The ranking and the scores are mlteam's own, as in cross-validation.
"""

import hashlib
import json
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import pyarrow as pa
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentic_ml_team import engineer, jobs, neural, query_folds, refit, scoring
from agentic_ml_team.approvals import Scoring
from agentic_ml_team.cross_validation import hash_files
from agentic_ml_team.encoders import free_memory
from agentic_ml_team.encoding_setup import setup_problem
from agentic_ml_team.evaluator import Evaluator, Measured
from agentic_ml_team.execution import Executor
from agentic_ml_team.frozen import development_folds
from agentic_ml_team.metrics import mean_score
from agentic_ml_team.neural import NeuralTraining, RetrievalData
from agentic_ml_team.retrieval_cv import (
    Corpus,
    Encodes,
    Frozen,
    _on_gpu,
    baseline_files_of,
    query_losses,
)
from agentic_ml_team.run_key import hash_data
from agentic_ml_team.scoring import Entry, ScoringError, Tested
from agentic_ml_team.store import Attempt, Champion, Experiment, Outcome, Run, Score, lock_run
from agentic_ml_team.worker import Limits

NEEDS_DATA = (
    "a retrieval run needs its passages for the final test. Repeat the command with "
    "--data <the run's data folder>. The test set stays sealed"
)

_ADVICE = (
    "Repeating the command trains again. If that ends the same way, this champion cannot be "
    "tested: make another, with mlteam improve or a new mlteam run"
)


@dataclass(frozen=True)
class Model:
    """A champion that was fine-tuned on every development query."""

    champion: int
    experiment: int
    package: str  # The image of its encoder package.
    artifacts: Path  # What training left, which the package is given.
    attempt_id: UUID

    def name(self) -> str:
        """The package with a hash of what training left, as it is now."""
        return f"{self.package} with model {hash_data(self.artifacts)}"


@dataclass(frozen=True)
class Models:
    """What a run has scored on the test set: ``scoring.Entry.models``."""

    executor: Executor
    encoder: Encodes
    run: Run
    corpus: Corpus
    queries: int  # The development queries that each was trained on.
    each: tuple[Model, ...]  # The champion, then the baseline if that is another.

    @property
    def champion(self) -> int:
        return self.each[0].champion

    def scoring(self) -> Scoring:
        names = json.dumps([model.name() for model in self.each])
        champion = self.each[0]
        why = (
            f"It is champion {champion.champion} (experiment {champion.experiment}), fine-tuned on "
            f"all {self.queries} development queries"
        )
        if len(self.each) > 1:
            why += ", together with the run's baseline, champion 1, fine-tuned on the same"
        else:
            why += ". It is the run's baseline too"
        return Scoring(self.run.id, f"sha256:{hashlib.sha256(names.encode()).hexdigest()}", why)

    def measure(self, sealed: pa.Table) -> list[Tested]:
        found = []
        for model in self.each:
            with _on_gpu(self.executor, self.run, model.attempt_id):
                losses = query_losses(
                    self.encoder, model.package, model.artifacts, sealed, self.corpus
                )
            measured = {name: Measured(mean_score(name, of), of) for name, of in losses.items()}
            found.append(Tested(model.name(), measured, of_baseline=model is not self.each[0]))
        return found


def score_champions(
    engine: Engine,
    executor: Executor,
    evaluator: Evaluator,
    encoder: Encodes,
    evaluation_dir: Path,
    *,
    runs: Sequence[Run],
    data: Path | None,
    limits: Limits,
    say: Callable[[str], None],
    waiting: Callable[[], None],
) -> list[Score]:
    """Score the champions of retrieval runs, and their baselines, on the sealed test queries, in
    their one opening, if the user approved that. ``limits`` is without the time limit, which
    follows from each champion's settings.
    """

    def entry(run: Run) -> Entry:
        if data is None:
            raise ScoringError(NEEDS_DATA)
        frozen = Frozen.read(engine, evaluation_dir, run, data)
        with Session(engine, expire_on_commit=False) as session:
            latest = scoring.latest_champion(session, run.id)
            assert latest is not None  # Or it was refused as not cross-validated.
            numbers = sorted({latest.number, 1}, reverse=True)
            champions = [
                session.scalars(
                    select(Champion).where(Champion.run_id == run.id, Champion.number == number)
                ).one()
                for number in numbers
            ]
        each = tuple(
            _refit(engine, executor, evaluation_dir, run, champion, frozen, limits, say)
            for champion in champions
        )
        queries = frozen.development.num_rows
        return Entry(run, models=Models(executor, encoder, run, frozen.corpus, queries, each))

    return refit.score_champions(
        engine, executor, evaluator, evaluation_dir,
        runs=runs, data=data, limits=limits, say=say, waiting=waiting, entry=entry,
    )  # fmt: skip


def _refit(
    engine: Engine,
    executor: Executor,
    evaluation_dir: Path,
    run: Run,
    champion: Champion,
    frozen: Frozen,
    limits: Limits,
    say: Callable[[str], None],
) -> Model:
    """The champion fine-tuned on every development query, now if it was not before."""
    count = frozen.development.num_rows
    with Session(engine, expire_on_commit=False) as session:
        experiment = session.get_one(Experiment, champion.experiment_id)
        name = f"Champion {champion.number} (experiment {experiment.number})"
        done = refit._done(session, experiment)
        problem = None if done is None else _problem_of(executor, run, done)
        if done is not None and problem is None:
            say(f"{name} was already fine-tuned on all {count} development queries")
            output = executor.refit_output(run.id, done.records)
            return Model(
                champion.number, experiment.number, done.package, output / "package",
                done.records.attempt.id,
            )  # fmt: skip
        files, package = _recipe(session, run, experiment)
    if done is not None and problem is not None:
        say(f"{name} was fine-tuned for the final test before, but that {problem}")
        refused = refit._Refused(Outcome.UNDETERMINED, problem, _ADVICE)
        refit._refuse(engine, run, done.records.attempt.id, refused)
    say(f"Fine-tuning {name} on all {count} development queries. The test set is not used for this")
    settings = json.loads(files[engineer.SETTINGS])
    training = NeuralTraining(
        settings, f"The refit of champion {champion.number} on every development query"
    )
    folds = development_folds(evaluation_dir, frozen.rules)
    inputs = query_folds.training_input(frozen.development, folds, fold=None)
    work = evaluation_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="refit-", dir=work, ignore_cleanup_errors=True
    ) as folder:
        given = Path(folder) / "data"
        neural.write_training_data(
            RetrievalData(inputs.queries, inputs.pairs, frozen.corpus.table),
            inputs.queries.column("query_id").to_pylist(),
            given,
        )
        free_memory()
        trained = executor.refit(
            run.id,
            experiment.id,
            given,
            neural.with_seed(files, refit.SEED),
            Limits(limits.memory_mb, limits.cpus, training.time_limit_s + neural.OVERHEAD_S),
            training,
        )
    problem = _problem(trained.output, training.time_limit_s)
    if problem is not None:
        refused = refit._Refused(Outcome.INVALID_PACKAGE, problem, _ADVICE)
        refit._refuse(engine, run, trained.attempt_id, refused)
        raise ScoringError(
            f"the fine-tuning of champion {champion.number} on all the {count} development queries "
            f"{problem}.\nThe test set is still sealed, and no approval was asked for.\n{_ADVICE}"
        )
    with Session(engine) as session, session.begin():
        lock_run(session, run.id)
        result = jobs.record_result(session, session.get_one(Attempt, trained.attempt_id), package)
        if not result.authoritative:
            raise ScoringError("another command has replaced this training. Repeat the command")
    return Model(
        champion.number, experiment.number, package, trained.output / "package", trained.attempt_id
    )


def _recipe(session: Session, run: Run, experiment: Experiment) -> tuple[dict[str, str], str]:
    """What a champion was cross-validated with: its files, without a seed, and its encoder."""
    built = engineer.builds_of(session, experiment.id)
    if built and built[-1].package is not None:
        if (other := neural.encoder_problem(built[-1].files)) is not None:
            raise ScoringError(
                f"experiment {experiment.number} cannot be tested: {other}. The test set stays "
                "sealed"
            )
        return dict(built[-1].files), built[-1].package
    files = baseline_files_of(session, run.id)
    if hash_files(files) != experiment.config_hash:
        raise ScoringError(
            "this is not the code the baseline ran: mlteam's own fine-tune has changed since. Undo "
            "that, or make a new baseline with mlteam run. The test set stays sealed"
        )
    assert run.package is not None
    return files, run.package


def _problem_of(executor: Executor, run: Run, done: "refit._Done") -> str | None:
    """Why a recorded refit is not used after all, or None."""
    output = executor.refit_output(run.id, done.records)
    if not output.exists():
        return "cannot be used, as its files are gone"
    return _problem(output, done.training.time_limit_s)


def _problem(output: Path, time_limit_s: int) -> str | None:
    """Why what a refit left may not be scored, by the rules of a fold's fit, or None."""
    if (problem := neural.fit_problem(output, time_limit_s)) is not None:
        return problem
    if not any(path.is_file() for path in (output / "package").rglob("*")):
        return "left an empty package folder"
    return setup_problem(output / "package")
