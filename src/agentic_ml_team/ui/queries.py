"""What the dashboard shows, read from Postgres."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import Engine, ScalarSelect, func, select, text, true
from sqlalchemy.orm import Session, defer

from agentic_ml_team import approvals, campaigns, notebook, reuse
from agentic_ml_team.cross_validation import Report, loss_table, report
from agentic_ml_team.engineer import diff
from agentic_ml_team.noise import Noise, measure
from agentic_ml_team.records import now
from agentic_ml_team.store import (
    ACTIVE,
    ATTEMPT_ACTIVE,
    AUDIT_STEPS,
    LOOP_STEPS,
    STEPS,
    Attempt,
    AttemptState,
    Build,
    Champion,
    Decision,
    Experiment,
    JobSplit,
    LlmCall,
    LogicalJob,
    NotebookEntry,
    Outcome,
    ProposalRecord,
    Result,
    RowLoss,
    Run,
    Score,
    Step,
    Training,
)
from agentic_ml_team.ui import live, rounds

# The runs whose lock (``graph.drive``) some command holds. Reading pg_locks takes no lock, so
# the page never makes a command wait.
_DRIVEN = text("""
    SELECT r.id FROM runs r JOIN pg_locks l
    ON (l.classid::bigint << 32) | l.objid::bigint = hashtextextended(r.id::text, 0)
    WHERE l.locktype = 'advisory' AND l.objsubid = 1 AND l.granted
    AND l.database = (SELECT oid FROM pg_database WHERE datname = current_database())
""")

ACTIVITY = 40  # The most lines of recent activity.


@dataclass(frozen=True)
class RunRow:
    run: Run
    score: Score | None  # On validation.
    driven: bool  # Whether a command is running it now.

    @property
    def dataset(self) -> str:
        return self.run.run_key.split("/")[0]

    @property
    def status(self) -> str:
        if self.driven and self.run.status not in ACTIVE:
            return f"{self.run.status}, finishing"  # The job ended; its scoring may not have.
        if self.run.status in ACTIVE and not self.driven:
            return f"{self.run.status}, but no command is running it"
        return self.run.status


@dataclass(frozen=True)
class StepRow:
    name: str
    status: str
    started: datetime | None = None
    ended: datetime | None = None
    times: int = 0  # How often it ran: more than once if the run was resumed.


@dataclass(frozen=True)
class Problem:
    at: datetime
    attempt: int
    what: str
    detail: str


@dataclass(frozen=True)
class AttemptView:
    record: Attempt
    training: Training | None
    steps: list[StepRow]
    loop: list[StepRow]  # Each step of the proposal loop, as often as it ran, oldest first.
    calls: list[LlmCall]


@dataclass(frozen=True)
class FitRow:
    """One attempt at one fold and seed of cross-validation."""

    experiment: int
    job: LogicalJob
    attempt: Attempt
    train_s: float | None
    log_loss: float | None  # The fold's mean. None until it is scored.
    accuracy: float | None
    brier: float | None
    ndcg_at_10: float | None  # These two are for retrieval, which has none of the others.
    recall_at_100: float | None
    result_id: int | None  # None if it has no result that counts.
    cut_off: bool  # The time limit cut its training off, so its score is not complete.

    @property
    def losses(self) -> Mapping[str, float]:
        """Lower is better, so for accuracy it is the share of wrong predictions."""

        def loss(score: float | None) -> float | None:
            return None if score is None else 1 - score

        found = {
            "log_loss": self.log_loss,
            "brier": self.brier,
            "accuracy": loss(self.accuracy),
            "ndcg_at_10": loss(self.ndcg_at_10),
            "recall_at_100": loss(self.recall_at_100),
        }
        return {metric: loss for metric, loss in found.items() if loss is not None}


@dataclass(frozen=True)
class RunView:
    row: RunRow
    reused: str | None  # Which baseline the run reuses, and what trains where.
    outcome: Outcome
    attempts: list[AttemptView]  # Newest first.
    problems: list[Problem]  # Oldest first.
    fits: list[FitRow]  # In the order they started.
    folds: Report | None  # None if cross-validation has not started.
    entries: list[notebook.Found]  # Newest first.
    waiting: Sequence[Decision]  # What the user is asked, oldest first.
    loop: rounds.Records
    judged: Mapping[UUID, campaigns.Judged]  # What became of each try's idea, by experiment.
    rounds: list[rounds.RoundView]  # Newest first.
    current: live.Live | None  # None if no command is running it.
    jobs: list[live.RunningJob]  # Those that have not ended, oldest first.
    activity: list[live.Event]  # The latest, oldest first.


def list_runs(engine: Engine) -> list[RunRow]:
    """Every run, newest first."""
    with Session(engine) as session:
        return _rows(session, None)


def judged_in(session: Session, rows: Sequence[RunRow]) -> dict[UUID, campaigns.Judged]:
    """What became of every idea that the runs tried, by experiment. ``rows`` are on the same data,
    newest first. It goes by how the newest of them with a campaign measures, as the next one would.
    """
    ids = [row.run.id for row in rows]
    begun = set(
        session.scalars(
            select(Experiment.run_id)
            .join(NotebookEntry, NotebookEntry.experiment_id == Experiment.id)
            .where(Experiment.run_id.in_(ids), NotebookEntry.step == "begin")
        )
    )
    newest = next((row.run for row in rows if row.run.id in begun), None)
    if newest is None:
        return {}
    tries = campaigns.tries(session, newest, until=newest.created_at)
    return {past.experiment.id: past.judged for past in tries if past.run.id in ids}


def load_run(engine: Engine, run_id: UUID) -> RunView | None:
    with Session(engine) as session:
        rows = _rows(session, run_id)
        if not rows:
            return None
        [row] = rows
        steps = session.scalars(
            select(Step).where(Step.run_id == run_id).order_by(Step.started_at)
        ).all()
        calls = session.scalars(
            select(LlmCall).where(LlmCall.run_id == run_id).order_by(LlmCall.started_at)
        ).all()
        attempts = session.execute(
            select(Attempt, Training)
            .join(LogicalJob, LogicalJob.id == Attempt.logical_job_id)
            .join(Experiment, Experiment.id == LogicalJob.experiment_id)
            .outerjoin(Training, Training.attempt_id == Attempt.id)
            .where(Experiment.run_id == run_id, LogicalJob.split == JobSplit.HOLDOUT)
            .order_by(Attempt.number.desc())
        ).all()
        outcome = session.scalars(  # The run's own, not a proposal's.
            select(Experiment.status)
            .where(Experiment.run_id == run_id)
            .order_by(Experiment.number)
            .limit(1)
        ).one()
        views = [
            AttemptView(
                attempt,
                training,
                step_rows(
                    [s for s in steps if s.attempt == attempt.number],
                    driven=row.driven and attempt.number == row.run.attempt,
                ),
                loop_rows(
                    [s for s in steps if s.attempt == attempt.number],
                    driven=row.driven and attempt.number == row.run.attempt,
                ),
                [c for c in calls if c.attempt == attempt.number],
            )
            for attempt, training in attempts
        ]
        fits = _fits(session, run_id)
        problems = [*find_problems(views, steps), *fit_problems(fits, row.run.attempt)]
        problems.sort(key=lambda problem: problem.at)
        entries = notebook.search(session, run_id=run_id, limit=None)
        folds, waiting = report(session, run_id), approvals.waiting_requests(engine, run_id)
        loop = _loop(session, run_id, steps, calls, entries, waiting)
        timeline = rounds.rounds(loop, driven=row.driven, now=now())
        jobs = _running(session, run_id)
        current = None
        if row.driven:
            latest = timeline[0].number if timeline else None
            current = live.live(
                steps, calls, jobs, latest_round=latest, scoring=_unscored(fits), now=now()
            )
        source = reuse.source_of(session, row.run)
        done = [(fit.job, fit.attempt, fit.experiment) for fit in fits]
        return RunView(
            row=row,
            reused=reuse.describe(row.run, source.run_key),
            outcome=outcome,
            attempts=views,
            problems=problems,
            fits=fits,
            folds=folds,
            entries=entries,
            waiting=waiting,
            loop=loop,
            judged=judged_in(session, [row]),
            rounds=timeline,
            current=current,
            jobs=jobs,
            activity=live.activity(steps, calls, done, limit=ACTIVITY),
        )


def _unscored(fits: Sequence[FitRow]) -> str | None:
    """The latest fit, if it was trained and has no result. Scoring an embedding model takes a
    while, as every passage is encoded, and that is no job of the run.
    """
    if not fits:
        return None
    last = fits[-1]
    if last.result_id is not None or last.attempt.state != AttemptState.FINISHED:
        return None
    return live.job_label(last.job, last.attempt, last.experiment)


def _running(session: Session, run_id: UUID) -> list[live.RunningJob]:
    found = session.execute(
        select(LogicalJob, Attempt, Experiment)
        .join(Attempt, Attempt.logical_job_id == LogicalJob.id)
        .join(Experiment, Experiment.id == LogicalJob.experiment_id)
        .where(Experiment.run_id == run_id, Attempt.state.in_(ATTEMPT_ACTIVE))
        .order_by(Attempt.created_at)
    )
    return [live.RunningJob(*job) for job in found]


def code_change(engine: Engine, before: UUID, after: UUID) -> str:
    """What changed in a candidate's code from one try to a later one, as a unified diff."""
    with Session(engine) as session:
        old, new = (session.get_one(Build, attempt).files for attempt in (before, after))
    return diff(old, new)


def _loop(
    session: Session,
    run_id: UUID,
    steps: Sequence[Step],
    calls: Sequence[LlmCall],
    entries: Sequence[notebook.Found],
    waiting: Sequence[Decision],
) -> rounds.Records:
    experiments = session.scalars(select(Experiment).where(Experiment.run_id == run_id))
    builds = session.execute(
        select(LogicalJob.experiment_id, Attempt.number, Build)
        .join(Attempt, Attempt.id == Build.attempt_id)
        .join(LogicalJob, LogicalJob.id == Attempt.logical_job_id)
        .join(Experiment, Experiment.id == LogicalJob.experiment_id)
        .where(Experiment.run_id == run_id)
        .order_by(Build.created_at)
        .options(defer(Build.files))
    )
    compute = session.execute(
        select(LogicalJob.experiment_id, LogicalJob.split, func.sum(Attempt.cost_usd))
        .join(Attempt, Attempt.logical_job_id == LogicalJob.id)
        .join(Experiment, Experiment.id == LogicalJob.experiment_id)
        .where(Experiment.run_id == run_id, LogicalJob.split.in_((JobSplit.BUILD, JobSplit.CV)))
        .group_by(LogicalJob.experiment_id, LogicalJob.split)
    )
    return rounds.Records(
        steps=[step for step in steps if step.name in LOOP_STEPS],
        calls=calls,
        entries=entries,
        proposals=session.scalars(
            select(ProposalRecord)
            .where(ProposalRecord.run_id == run_id)
            .order_by(ProposalRecord.number)
        ).all(),
        experiments={experiment.id: experiment for experiment in experiments},
        builds=[rounds.Tried(*build) for build in builds],
        champions=session.scalars(
            select(Champion).where(Champion.run_id == run_id).order_by(Champion.number)
        ).all(),
        requests=session.scalars(
            select(Decision).where(Decision.run_id == run_id).order_by(Decision.id)
        ).all(),
        waiting={request.id for request in waiting},
        compute={
            (experiment_id, "build" if split == JobSplit.BUILD else "score"): usd
            for experiment_id, split, usd in compute
        },
    )


def fold_scores(fits: Sequence[FitRow]) -> list[rounds.FoldScore]:
    """The results that count. A retry may have replaced others."""
    return [
        rounds.FoldScore(fit.experiment, fit.job.fold, fit.job.seed, fit.losses)
        for fit in fits
        if fit.result_id is not None
    ]


def measured(engine: Engine, experiment_id: UUID, metric: str, seeds: Sequence[int]) -> Noise:
    """An experiment's mean loss and its noise over these seeds, each with every fold done."""
    with Session(engine) as session:
        _, losses = loss_table(session, experiment_id, metric, seeds)
    return measure(losses)


def _fits(session: Session, run_id: UUID) -> list[FitRow]:
    def mean(metric: str) -> ScalarSelect[float]:
        loss = func.unnest(RowLoss.losses).table_valued("loss").render_derived()
        return (
            select(func.avg(loss.c.loss))
            .select_from(RowLoss)
            .join(loss, true())
            .where(RowLoss.result_id == Result.id, RowLoss.metric == metric)
            .correlate(Result)
            .scalar_subquery()
        )

    found = session.execute(
        select(
            Experiment.number,
            LogicalJob,
            Attempt,
            Training.train_s,
            mean("log_loss"),
            mean("accuracy"),
            mean("brier"),
            mean("ndcg_at_10"),
            mean("recall_at_100"),
            Result.id,
            Result.authoritative,
        )
        .join(Attempt, Attempt.logical_job_id == LogicalJob.id)
        .join(Experiment, Experiment.id == LogicalJob.experiment_id)
        .outerjoin(Training, Training.attempt_id == Attempt.id)
        .outerjoin(Result, Result.attempt_id == Attempt.id)
        .where(Experiment.run_id == run_id, LogicalJob.split == JobSplit.CV)
        .order_by(Attempt.created_at)
    )
    cut_off = notebook.cut_off_attempts(session, run_id)
    return [
        FitRow(
            number,
            job,
            attempt,
            train_s,
            loss,
            None if error is None else 1 - error,
            brier,
            None if ndcg is None else 1 - ndcg,
            None if recall is None else 1 - recall,
            result_id if counts else None,
            attempt.id in cut_off,
        )
        for (
            number,
            job,
            attempt,
            train_s,
            loss,
            error,
            brier,
            ndcg,
            recall,
            result_id,
            counts,
        ) in found
    ]


def fit_problems(fits: Sequence[FitRow], attempt: int) -> list[Problem]:
    """The folds whose training failed. What failed in scoring is on the step."""
    return [
        Problem(
            fit.attempt.ended_at or fit.attempt.created_at,
            attempt,
            f"Fold {fit.job.fold + 1}, seed {fit.job.seed}, try {fit.attempt.number}",
            fit.attempt.reason or "no reason was recorded",
        )
        for fit in fits
        if fit.attempt.state in (AttemptState.FAILED, AttemptState.LOST)
    ]


def step_rows(steps: Sequence[Step], *, driven: bool) -> list[StepRow]:
    """Each step of one attempt, in the graph's order, as it stands after its latest try. Those of
    the proposal loop are left to ``loop_rows``.
    """
    steps = [step for step in steps if step.name in STEPS]
    last_started = max((STEPS.index(s.name) for s in steps), default=-1)
    rows = []
    for index, name in enumerate(STEPS):
        tries = [s for s in steps if s.name == name]
        if not tries:
            skipped = index < last_started
            rows.append(StepRow(name, "skipped" if skipped else "waiting" if driven else "not run"))
            continue
        latest = tries[-1]
        status = _status(latest, driven=driven)
        rows.append(StepRow(name, status, latest.started_at, latest.ended_at, len(tries)))
    return rows


def loop_rows(steps: Sequence[Step], *, driven: bool) -> list[StepRow]:
    """The proposal loop's steps in the order they ran, since each round repeats them. Those of the
    leakage audit come first.
    """
    return [
        StepRow(step.name, _status(step, driven=driven), step.started_at, step.ended_at, 1)
        for step in steps
        if step.name in (*AUDIT_STEPS, *LOOP_STEPS)
    ]


def _status(step: Step, *, driven: bool) -> str:
    if step.ended_at is None:
        return "running" if driven else "interrupted"
    return "done" if step.error is None else "failed"


def call_status(call: LlmCall, *, driven: bool) -> str:
    if call.error is not None:
        return "failed"
    if call.problem:
        return "partly used" if call.partly_used else "refused"
    if call.ended_at is None:
        return "waiting for the reply" if driven else "interrupted"
    return "accepted"


def find_problems(attempts: Sequence[AttemptView], steps: Sequence[Step]) -> list[Problem]:
    """Everything that went wrong in the run, over all its attempts."""
    problems = [
        Problem(step.ended_at or step.started_at, step.attempt, f"Step {step.name}", step.error)
        for step in steps
        if step.error is not None
    ]
    for view in attempts:
        record = view.record
        if record.state in (AttemptState.FAILED, AttemptState.LOST):
            at = record.ended_at or record.created_at
            detail = record.reason or "no reason was recorded"
            problems.append(Problem(at, record.number, f"Attempt {record.state}", detail))
        for call in view.calls:
            detail = call.error or call.problem or ""
            if detail:
                what = f"{call.agent}, try {call.number}: "
                if call.error:
                    what += "the call failed"
                else:
                    what += f"the reply was {call_status(call, driven=False)}"
                at = call.ended_at or call.started_at
                problems.append(Problem(at, call.attempt, what, detail))
    return sorted(problems, key=lambda problem: problem.at)


def total_cost(calls: Sequence[LlmCall]) -> Decimal:
    return sum((call.cost_usd or Decimal(0) for call in calls), Decimal(0))


def _rows(session: Session, run_id: UUID | None) -> list[RunRow]:
    driven = set(session.scalars(_DRIVEN))
    query = (
        select(Run, Score)
        .outerjoin(Score, (Score.run_id == Run.id) & (Score.split == "validation"))
        .order_by(Run.created_at.desc())
    )
    if run_id is not None:
        query = query.where(Run.id == run_id)
    return [RunRow(run, score, run.id in driven) for run, score in session.execute(query)]
