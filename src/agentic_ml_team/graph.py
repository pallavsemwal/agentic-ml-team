"""Graph: the supervisor graph that runs a run's steps in a fixed order, checkpointed to Postgres.

detect -> baseline -> run -> evaluate -> cross_validate. What improves the champion after that has a
graph of its own (``loop``). The last step is only for a trained
baseline that predicts classes; it records the run's champion 1. A run with a hand-built package
(``mlteam run --package``) needs no agents, so it starts at run. So does a run for retrieval, whose
baseline is mlteam's own fine-tune (``retrieval_cv``): its job only puts the encoder package in
place, evaluate scores the untrained model for reference, and the folds do the training.

Each step's result is checkpointed before the next starts, so a run that stops, for whatever reason,
resumes after its last finished step. The run's job is submitted once: the executor knows whether it
already was.

A baseline that leaves out columns needs the user's approval before it trains (``approvals``). Until
there is an answer, the graph stops between baseline and run, and each ``drive`` looks again.

Only one command drives a run at a time; others wait, and take over if it stops.
"""

import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, TypedDict
from uuid import UUID

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from psycopg.rows import dict_row
from sqlalchemy import Engine, make_url, text
from sqlalchemy.orm import Session

from agentic_ml_team import (
    agents,
    approvals,
    baseline,
    cross_validation,
    jobs,
    notebook,
    records,
    retrieval_cv,
)
from agentic_ml_team.beir_data import CORPUS
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.evaluator import EvaluationError, Evaluator, cause_of
from agentic_ml_team.execution import Executor, FitError
from agentic_ml_team.frozen import require_rules, training_rows
from agentic_ml_team.llm import InvalidOutput, Llm, LlmAccess
from agentic_ml_team.neural import NeuralSettings
from agentic_ml_team.packages import PackageError
from agentic_ml_team.scoring import ScoringError, score_run
from agentic_ml_team.spec import (
    BaselineResult,
    Data,
    DataReport,
    Evaluation,
    ModelSpec,
    Problem,
    Source,
    TrainingSettings,
)
from agentic_ml_team.spend import CapError, Caps, cap_reached, nothing_left
from agentic_ml_team.store import ACTIVE, STEPS, Outcome, Run, RunStatus
from agentic_ml_team.thresholds import NoiseRule
from agentic_ml_team.worker import Limits

_SCHEMA = "mlteam_graph"
_SETUP_LOCK = 7_461_302_118
AUTOGLUON_STEP = "AutoGluon's own feature preparation"


class State(TypedDict):
    spec: dict[str, Any]  # A ModelSpec, as JSON.


class RunEnded(MlteamError):
    """The run ended outside the graph, for example by a cap or by being cancelled."""


@dataclass(frozen=True)
class Models:
    detect: str
    baseline: str

    def check(self, access: LlmAccess, *, keys: bool) -> None:
        """Refuse models without a price and, if the run asks them anything, without a key."""
        for model in (self.detect, self.baseline):
            access.check(model, key=keys)


@dataclass(frozen=True)
class FineTune:
    """What a retrieval run works with."""

    settings: NeuralSettings
    encoder: retrieval_cv.Encodes
    encoder_files: dict[str, str]
    limits: Limits  # Of each fit. Its time limit follows from the settings.


@dataclass
class Team:
    """What the steps work with. Nothing here is checkpointed; only the state is."""

    engine: Engine
    executor: Executor
    evaluator: Evaluator
    caps: Caps
    llm: LlmAccess
    models: Models
    evaluation_dir: Path
    limits: Limits
    run_id: UUID
    data: Path
    refs: tuple[str, ...]
    # The files of a hand-built package. The run key names them, so a run that has one always
    # gets the same files back when it resumes.
    hand_built: dict[str, str] | None = None
    # What the baseline builder may choose for AutoGluon. None: it chooses a constant instead.
    options: baseline.Options | None = None
    # For retrieval, which has no agents either.
    fine_tune: FineTune | None = None
    # How many of the frozen seeds cross-validation uses.
    cv_seeds: int = 5
    # What the baseline's noise means for the dataset's smallest gain and guard limits.
    noise_rule: NoiseRule = field(default_factory=NoiseRule)
    # Tells the user how a long step is getting on.
    say: Callable[[str], None] = lambda message: None

    @property
    def asks(self) -> bool:
        """Whether agents take part in the run."""
        return self.hand_built is None and self.fine_tune is None


def needs_driving(engine: Engine, database_url: str, run: Run) -> bool:
    """Whether the run has steps left: it is active, or its job succeeded but it is unscored."""
    if run.status in ACTIVE:
        return True
    if run.status != RunStatus.SUCCEEDED:
        return False
    with _checkpointer(database_url) as saver:
        graph = _build(None, saver)
        return bool(graph.get_state(_config(run)).next)


def finished_spec(database_url: str, run: Run) -> ModelSpec:
    """What the run's steps made of its model spec, for the proposal loop (``loop``)."""
    with _checkpointer(database_url) as saver:
        snapshot = _build(None, saver).get_state(_config(run))
    if not snapshot.values or snapshot.next:
        raise MlteamError("the run has steps left: repeat the mlteam run command first")
    return ModelSpec.model_validate(snapshot.values["spec"])


def drive(team: Team, database_url: str, waiting: Callable[[], None]) -> Run:
    """Run the run's remaining steps, then return it as it ended, or as it waits for the user."""
    team.models.check(team.llm, keys=team.asks)
    with _run_lock(team.engine, team.run_id, waiting), _checkpointer(database_url) as saver:
        run = team.executor.refresh(team.run_id)
        if not (run.status in ACTIVE or run.status == RunStatus.SUCCEEDED):
            return run
        graph = _build(team, saver)
        config = _config(run)
        snapshot = graph.get_state(config)
        if snapshot.values and not snapshot.next:
            return run  # Finished by another command while this one waited.
        start = None if snapshot.values else {"spec": _first_spec(team, run).model_dump()}
        try:
            graph.invoke(start, config, durability="sync")
        except (RunEnded, approvals.Paused):
            pass
        except InvalidOutput as error:
            # The agent gave no usable reply.
            team.executor.fail(team.run_id, str(error), Outcome.IMPLEMENTATION_FAILED)
    return team.executor.refresh(team.run_id)


def _build(team: Team | None, saver: PostgresSaver) -> Any:
    builder: StateGraph[State] = StateGraph(State)
    steps = {
        "detect": _detect,
        "baseline": _baseline,
        "run": _run,
        "evaluate": _evaluate,
        "cross_validate": _cross_validate,
    }
    for name in STEPS:
        builder.add_node(name, _recorded(team, name, steps[name]))
    builder.add_conditional_edges(START, _first_step, ["detect", "run"])
    # Not one of STEPS: it does no work, so waiting there is not a step that failed.
    builder.add_node("approval", lambda state: _approval(_need(team), state))
    for previous, name in pairwise(("detect", "baseline", "approval", "run", "evaluate")):
        builder.add_edge(previous, name)
    builder.add_conditional_edges("evaluate", _after_scoring, ["cross_validate", END])
    builder.add_edge("cross_validate", END)
    return builder.compile(checkpointer=saver)


def _recorded(team: Team | None, name: str, step: Callable[[Team, State], State]) -> Any:
    """The step as a graph node, which records when it ran and how it ended."""

    def run(state: State) -> State:
        working = _need(team)
        with records.step(working.engine, working.run_id, name):
            return step(working, state)

    return run


def _first_step(state: State) -> str:
    """A hand-built package or a fine-tune skips the agents: there is nothing for them to choose."""
    spec = ModelSpec.model_validate(state["spec"])
    return "run" if spec.model.strategy in ("hand_built", "fine_tune") else "detect"


def _after_scoring(state: State) -> str:
    """Folds are for a model that trains, and that predicts classes."""
    spec = ModelSpec.model_validate(state["spec"])
    trains = spec.model.strategy == "fine_tune" or (
        spec.model.training is not None and cross_validation.suits(spec.evaluation.metric)
    )
    return "cross_validate" if trains and spec.evaluation.validation_score is not None else END


def _need(team: Team | None) -> Team:
    assert team is not None, "this graph only reads state"
    return team


def _config(run: Run) -> Any:
    # Each attempt starts again from the first step.
    return {"configurable": {"thread_id": f"{run.id}/attempt-{run.attempt}"}}


def _first_spec(team: Team, run: Run) -> ModelSpec:
    with Session(team.engine) as session:
        rules = require_rules(session, run.data_hash)
    training = pq.read_table(training_rows(team.engine, team.evaluation_dir, run.data_hash))
    spec = ModelSpec(
        problem=Problem(brief=run.brief, target=rules.target, refs=list(team.refs)),
        data=Data(
            version=run.data_hash,
            training_rows=training.num_rows,
            columns=[] if team.fine_tune is not None else agents.describe_columns(training),
        ),
        evaluation=Evaluation(
            metric=rules.metric,
            direction=agents.direction(rules.metric),
            split=(
                "the dataset's own: train and dev queries for development, test sealed"
                if team.fine_tune is not None
                else f"random, seed {rules.seed}: 60% train, 20% validation, 20% test"
            ),
        ),
        evidence={"sources": [Source(claim="target, metric and split", source="mlteam freeze")]},
    )
    if team.hand_built is not None:
        spec.model.strategy = "hand_built"
        spec.evidence.sources.append(
            Source(claim="hand-built model package", source="mlteam run --package")
        )
    if team.fine_tune is not None:
        spec.model.strategy = "fine_tune"
        claim = team.fine_tune.settings.summary()
        spec.evidence.sources.append(Source(claim=claim, source="mlteam's own baseline"))
    return spec


def _detect(team: Team, state: State) -> State:
    spec = ModelSpec.model_validate(state["spec"])
    _check_active(team)
    report = _llm(team).ask(
        team.run_id, "data detective", team.models.detect, agents.detect_prompt(spec), DataReport
    )
    spec.data.summary, spec.data.findings = report.summary, report.findings
    findings = [f"- {finding.what} ({finding.evidence})" for finding in report.findings]
    _note(team, notebook.EntryKind.RESULT, "detect", "\n".join([report.summary, *findings]))
    spec.evidence.sources.append(Source(claim="data findings", source="data detective"))
    return {"spec": spec.model_dump()}


def _baseline(team: Team, state: State) -> State:
    spec = ModelSpec.model_validate(state["spec"])
    _check_active(team)
    if team.options is not None:
        return _autogluon(team, spec, team.options)
    target = _training(team).column(spec.problem.target)
    choice = _llm(team).ask(
        team.run_id,
        "baseline builder",
        team.models.baseline,
        agents.baseline_prompt(spec),
        BaselineResult,
        agents.check_choice(spec, target),
    )
    spec.model.strategy = choice.strategy
    spec.model.prediction = agents.constant(choice.strategy, target)
    spec.preprocessing.steps = ["none: the prediction is one value for every row"]
    spec.preprocessing.fitted_on = "training rows"
    claim = f"{choice.strategy} baseline: {choice.reason}"
    spec.evidence.sources.append(Source(claim=claim, source="baseline builder"))
    _note(team, notebook.EntryKind.DECISION, "baseline", claim)
    return {"spec": spec.model_dump()}


def _autogluon(team: Team, spec: ModelSpec, options: baseline.Options) -> State:
    settings = _llm(team).ask(
        team.run_id,
        "baseline builder",
        team.models.baseline,
        agents.training_prompt(spec, options),
        TrainingSettings,
        baseline.check_settings(spec, options),
    )
    spec.model.strategy, spec.model.training = "autogluon", settings
    spec.preprocessing.steps = [
        *(f"drop {column.name}: {column.reason}" for column in settings.drop_columns),
        AUTOGLUON_STEP,
    ]
    spec.preprocessing.fitted_on = "training rows"
    claim = f"AutoGluon {settings.preset} for {settings.time_limit_s} s: {settings.reason}"
    spec.evidence.sources.append(Source(claim=claim, source="baseline builder"))
    dropped = [f"- drop {column.name}: {column.reason}" for column in settings.drop_columns]
    _note(team, notebook.EntryKind.DECISION, "baseline", "\n".join([claim, *dropped]))
    return {"spec": spec.model_dump()}


def _approval(team: Team, state: State) -> State:
    """Wait for the user if the baseline leaves out columns. After a no, it trains with them all."""
    spec = ModelSpec.model_validate(state["spec"])
    settings = spec.model.training
    if settings is None or not settings.drop_columns:
        return state
    _check_active(team)
    with Session(team.engine) as session, session.begin():
        verdict = approvals.baseline_drops(session, team.run_id, settings).verdict
    if verdict is None:
        raise approvals.Paused("the baseline waits for the user's approval")
    if verdict != approvals.Verdict.APPROVED:
        settings.drop_columns = []
        spec.preprocessing.steps = [AUTOGLUON_STEP]
        source = Source(claim="keep every column", source="the user, who rejected dropping any")
        spec.evidence.sources.append(source)
    return {"spec": spec.model_dump()}


def _note(team: Team, kind: notebook.EntryKind, step: str, summary: str) -> None:
    with Session(team.engine) as session, session.begin():
        experiment = jobs.current(session, team.run_id).experiment
        notebook.record(session, experiment.id, kind, step, summary)


def _run(team: Team, state: State) -> State:
    spec = ModelSpec.model_validate(state["spec"])
    _check_active(team)
    run = team.executor.refresh(team.run_id)
    training = training_rows(team.engine, team.evaluation_dir, run.data_hash)
    if spec.model.strategy == "hand_built":
        if team.hand_built is None:
            raise MlteamError(
                "this run has a hand-built package: repeat the command with --package"
            )
        team.executor.submit(
            team.run_id, training, team.limits, ("--package",), package=team.hand_built
        )
    elif spec.model.strategy == "fine_tune":
        # Its data is the corpus: the frozen training rows have the labels of every fold.
        package = _fine_tune(team).encoder_files
        corpus = team.data / CORPUS
        team.executor.submit(team.run_id, corpus, team.limits, ("--package",), package=package)
    elif spec.model.training is not None:
        settings = spec.model.training
        with Session(team.engine) as session:
            seed = jobs.current(session, team.run_id).job.seed  # From mlteam run --seed.
        files = baseline.job_files(
            settings,
            target=spec.problem.target,
            metric=spec.evaluation.metric,
            limits=team.limits,
            seed=seed,
        )
        team.executor.submit(team.run_id, training, team.limits, package=files, training=settings)
    else:
        model = {"prediction": spec.model.prediction, "pyarrow": pa.__version__}
        team.executor.submit(team.run_id, training, team.limits, (json.dumps(model),))
    run = team.executor.wait(team.run_id)
    if run.status != RunStatus.SUCCEEDED:
        raise RunEnded("the run's job did not succeed")
    if spec.model.training is not None:
        team.executor.note_cut_off(run)
    return state


def _evaluate(team: Team, state: State) -> State:
    spec = ModelSpec.model_validate(state["spec"])
    run = team.executor.refresh(team.run_id)
    if run.status != RunStatus.SUCCEEDED:
        raise RunEnded("the run did not succeed")
    if run.package is None:
        return state  # Nothing to score; `mlteam status` says so.
    try:
        if spec.model.strategy == "fine_tune":
            tune = _fine_tune(team)
            outcome = retrieval_cv.score_untrained(
                team.engine, team.executor, tune.encoder, team.evaluation_dir,
                run=run, data=team.data, start_model=tune.settings.start_model,
            )  # fmt: skip
        else:
            outcome = score_run(
                team.engine, team.evaluation_dir, team.evaluator, run=run, data=team.data
            )
    except (EvaluationError, PackageError) as error:
        cause = Outcome.INVALID_PACKAGE if isinstance(error, PackageError) else cause_of(error)
        reason = f"validation failed: {str(error).splitlines()[0]}"
        team.executor.fail(team.run_id, reason, cause)
        raise RunEnded(str(error)) from error
    except ScoringError as error:
        # For example, the data file changed: the user can put it back and resume.
        raise MlteamError(f"cannot score the run: {error}") from error
    team.executor.try_publish(run)
    spec.evaluation.validation_score = outcome.score.value
    return {"spec": spec.model_dump()}


def _cross_validate(team: Team, state: State) -> State:
    spec = ModelSpec.model_validate(state["spec"])
    run = team.executor.refresh(team.run_id)
    if run.status != RunStatus.SUCCEEDED:
        raise RunEnded(f"the run is {run.status}")
    try:
        if spec.model.strategy == "fine_tune":
            tune = _fine_tune(team)
            retrieval_cv.cross_validate(
                team.engine, team.executor, tune.encoder, team.evaluation_dir,
                run=run, data=team.data, settings=tune.settings, limits=tune.limits,
                n_seeds=team.cv_seeds, noise_rule=team.noise_rule, say=team.say,
            )  # fmt: skip
            return state
        assert spec.model.training is not None
        cross_validation.cross_validate(
            team.engine,
            team.executor,
            team.evaluator,
            team.evaluation_dir,
            run=run,
            data=team.data,
            training=spec.model.training,
            limits=team.limits,
            n_seeds=team.cv_seeds,
            noise_rule=team.noise_rule,
            say=team.say,
        )
    except CapError as error:
        team.executor.fail(team.run_id, str(error), Outcome.STOPPED)
        raise RunEnded(str(error)) from error
    except (FitError, EvaluationError) as error:
        # Nothing is lost: only this fold is done again.
        raise MlteamError(
            f"cross-validation stopped: {error}\nFinished folds are kept. "
            "To go on from this one, repeat the mlteam run command"
        ) from error
    return state


def _fine_tune(team: Team) -> FineTune:
    if team.fine_tune is None:
        raise MlteamError("this run is for retrieval: repeat the mlteam run command to go on")
    return team.fine_tune


def _check_active(team: Team) -> None:
    """Stop if the run ended elsewhere, or a spend cap leaves nothing for what comes next. If its
    job already runs, the cost of that is reserved, and only spend that reached a cap stops it.
    """
    run = team.executor.refresh(team.run_id)
    if run.status not in ACTIVE:
        raise RunEnded(f"the run is {run.status}")
    with Session(team.engine) as session:
        check = cap_reached if run.status == RunStatus.RUNNING else nothing_left
        cap = check(session, run, team.caps)
    if cap is not None:
        team.executor.fail(team.run_id, cap, Outcome.STOPPED)
        raise RunEnded(cap)


def _llm(team: Team) -> Llm:
    return Llm(
        team.engine,
        team.llm,
        lambda: _check_active(team),
        lambda call: records.save_call(team.engine, call, team.llm.secrets),
    )


def _training(team: Team) -> pa.Table:
    run = team.executor.refresh(team.run_id)
    return pq.read_table(training_rows(team.engine, team.evaluation_dir, run.data_hash))


@contextmanager
def _run_lock(engine: Engine, run_id: UUID, waiting: Callable[[], None]) -> Iterator[None]:
    """Hold the run's lock while driving it. Postgres releases it if this process dies."""
    key = {"key": str(run_id)}
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        told = False
        lock = text("SELECT pg_try_advisory_lock(hashtextextended(:key, 0))")
        while not connection.execute(lock, key).scalar_one():
            if not told:
                waiting()
                told = True
            time.sleep(0.5)
        try:
            yield
        finally:
            connection.execute(text("SELECT pg_advisory_unlock(hashtextextended(:key, 0))"), key)


@contextmanager
def _checkpointer(database_url: str) -> Iterator[PostgresSaver]:
    """LangGraph's checkpoints, in their own schema so that they stay out of Alembic's way."""
    url = make_url(database_url).set(drivername="postgresql").render_as_string(False)
    with psycopg.connect(
        url,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
        options=f"-c search_path={_SCHEMA}",
        connect_timeout=5,
    ) as connection:
        # Two first commands could otherwise both create the tables.
        connection.execute("SELECT pg_advisory_lock(%s)", (_SETUP_LOCK,))
        try:
            connection.execute(f"CREATE SCHEMA IF NOT EXISTS {_SCHEMA}")
            saver = PostgresSaver(connection)
            saver.setup()
        finally:
            connection.execute("SELECT pg_advisory_unlock(%s)", (_SETUP_LOCK,))
        yield saver
