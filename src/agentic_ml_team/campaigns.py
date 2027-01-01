"""The tries of all campaigns on one dataset, and which say something about a new one (#202).

**Which campaigns.** Those of runs with the same ``data_hash``, the hash of the data itself. A
dataset's name does not count: the same data was recorded under two names, and a name could be used
for other data. Nothing here ever returns a row of a run on other data.

**What can be compared.** A result of another campaign counts only if it was measured as this run
measures: on the same folds, against the same baseline recipe, by the same metric and with mlteam's
own scoring code. The first FiQA campaign let agents change how texts are encoded for scoring
(#187), so its numbers say nothing here. ``PastTry.incomparable`` says why one does not count.

**What became of an idea** (#203). A loss is not always the idea's. ``Judged`` has the idea's status
and the cause of a loss. ``reflection`` records both when a try ends, and this reads them. For a try
from before they were recorded, they are worked out here each time and never written:

- It lost in a way that says nothing here: ``confounded``, by the harness or how it was measured.
- It lost, and no one looked at why: ``confounded``, as the cause is unknown. ``unexplained`` lists
  these. The next campaign on the data looks at each once before its first proposals
  (``reflection.look_back``), which adds an entry and changes no old record.

A live try is ``untested`` as an idea: it has a score, but no rule has judged it.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from agentic_ml_team import neural, neural_changes
from agentic_ml_team.store import (
    Attempt,
    Build,
    Experiment,
    LogicalJob,
    NotebookEntry,
    Outcome,
    ProposalRecord,
    Run,
)

Cause = Literal["idea", "recipe", "harness", "compute", "measurement", "unknown"]
IdeaStatus = Literal["supported", "refuted", "confounded", "untested"]

# The step of the lab notebook entry with an idea's status and the cause of its loss.
REFLECT = "reflect"

# How an experiment ends without having tested its idea (planning doc 8.3).
UNTESTED = (
    Outcome.IMPLEMENTATION_FAILED,
    Outcome.INVALID_PACKAGE,
    Outcome.INFRASTRUCTURE_FAILED,
    Outcome.EVALUATION_FAILED,
    Outcome.UNDETERMINED,
    Outcome.CANCELLED,
    Outcome.STOPPED,
)


def campaign_name(run: Run) -> str:
    """How agents and the notebook name a campaign: by its run's ID, in short."""
    return str(run.id)[:8]


@dataclass(frozen=True)
class Judged:
    """What became of an idea, and why it lost if it did."""

    status: IdeaStatus
    # None if it did not lose.
    cause: Cause | None
    why: str
    # Whether ``why`` is a judgement, which may be wrong.
    guess: bool
    evidence: tuple[str, ...] = ()

    def details(self, run: Run) -> dict[str, Any]:
        """As the lab notebook keeps it. The dashboard reads the same."""
        return {
            "guess": self.guess,
            "written_by_run": str(run.id),
            "cause": self.cause,
            "idea_status": self.status,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class PastTry:
    """A proposal that became an experiment, in any campaign on the dataset."""

    run: Run
    record: ProposalRecord
    experiment: Experiment
    # The last code of it. None if no code ever ran.
    build: Build | None
    # Why its result does not count for the run that asks. None if it does.
    incomparable: str | None
    judged: Judged

    @property
    def name(self) -> str:
        """Unique on the dataset, such as 2f8aa671/P1."""
        return f"{campaign_name(self.run)}/P{self.record.number}"

    @property
    def said(self) -> str:
        return f"P{self.record.number} of campaign {campaign_name(self.run)}"

    @property
    def refuted(self) -> bool:
        """Whether it lost because of the idea, which is then not to be tried again as it was."""
        return self.judged.status == "refuted"


def runs_on_the_data(session: Session, run: Run, *, until: datetime | None = None) -> Sequence[Run]:
    """The runs on the same data, this one too, oldest first. ``until`` leaves out later ones."""
    query = select(Run).where(Run.data_hash == run.data_hash)
    if until is not None:
        query = query.where(Run.created_at <= until)
    return session.scalars(query.order_by(Run.created_at, Run.id)).all()


def tries(session: Session, run: Run, *, until: datetime | None = None) -> list[PastTry]:
    """Every try on the run's data, its own too, by campaign and then by proposal. What the leakage
    audit dropped, in round 0, was the user's decision and no idea to test. ``until`` leaves out the
    runs that began later.
    """
    found = []
    ours = _Measured.of(session, run)
    for other in runs_on_the_data(session, run, until=until):
        theirs = ours if other.id == run.id else _Measured.of(session, other)
        rows = session.execute(
            select(ProposalRecord, Experiment)
            .join(Experiment, Experiment.id == ProposalRecord.experiment_id)
            .where(ProposalRecord.run_id == other.id, ProposalRecord.round >= 1)
            .order_by(ProposalRecord.number)
        ).all()
        for record, experiment in rows:
            build = last_build(session, experiment.id)
            harness = own_scoring(record, build)
            why = None if other.id == run.id else ours.differs(theirs)
            judged = _judged(session, experiment, harness, why)
            found.append(PastTry(other, record, experiment, build, harness or why, judged))
    return found


def reflected(session: Session, experiment_id: UUID) -> Judged | None:
    """What was recorded of the try's idea since it was last judged. None if nothing was yet."""
    entry = session.scalar(
        select(NotebookEntry)
        .where(
            NotebookEntry.experiment_id == experiment_id,
            NotebookEntry.step.in_((REFLECT, "decide")),
        )
        .order_by(NotebookEntry.id.desc())
        .limit(1)
    )
    if entry is None or entry.step != REFLECT:
        return None
    said = entry.details
    return Judged(
        said["idea_status"], said["cause"], entry.summary, said["guess"], tuple(said["evidence"])
    )


def _judged(
    session: Session, experiment: Experiment, harness: str | None, incomparable: str | None
) -> Judged:
    """As recorded, or worked out from the other records for a try from before that."""
    status = experiment.status
    if status in UNTESTED or status in (Outcome.PENDING, Outcome.RUNNING, Outcome.FINISHED):
        return Judged("untested", None, "It was never scored", guess=False)
    if harness is not None:
        return Judged("confounded", "harness", said_of(harness), False, (harness,))
    if incomparable is not None:
        return Judged("confounded", "measurement", said_of(incomparable), False, (incomparable,))
    if status == Outcome.EVALUATED:
        return Judged("untested", None, "It is a live try that no rule has judged", guess=False)
    if (recorded := reflected(session, experiment.id)) is not None:
        return recorded
    if status == Outcome.ACCEPTED:
        return Judged("supported", None, "It became the champion", guess=False)
    return Judged("confounded", "unknown", "It lost, and no one has looked at why yet", guess=False)


def unexplained(session: Session, run: Run) -> list[PastTry]:
    """The losses of other campaigns on the data that count for this run and have no cause on
    record.
    """
    return [
        past
        for past in tries(session, run)
        if past.run.id != run.id
        and past.incomparable is None
        and past.experiment.status == Outcome.REJECTED
        and reflected(session, past.experiment.id) is None
    ]


def said_of(problem: str) -> str:
    return f"Its score says nothing about the idea, as {problem}"


def last_build(session: Session, experiment_id: UUID) -> Build | None:
    return session.scalar(
        select(Build)
        .join(Attempt, Attempt.id == Build.attempt_id)
        .join(LogicalJob, LogicalJob.id == Attempt.logical_job_id)
        .where(LogicalJob.experiment_id == experiment_id)
        .order_by(Attempt.number.desc())
        .limit(1)
    )


@dataclass(frozen=True)
class _Measured:
    """How a run's tries are measured."""

    folds_hash: str | None
    # The code and settings of its baseline, mlteam's scoring code for embedding models included.
    recipe: str | None
    metric: str | None

    @classmethod
    def of(cls, session: Session, run: Run) -> "_Measured":
        baseline = session.scalar(
            select(Experiment).where(Experiment.run_id == run.id, Experiment.number == 1)
        )
        details: dict[str, Any] | None = session.scalar(
            select(NotebookEntry.details)
            .join(Experiment, Experiment.id == NotebookEntry.experiment_id)
            .where(Experiment.run_id == run.id, NotebookEntry.step == "begin")
            .order_by(NotebookEntry.id)
            .limit(1)
        )
        metric = (details or {}).get("criteria", {}).get("primary_metric")
        if baseline is None:
            return cls(None, None, metric)
        return cls(baseline.folds_hash, baseline.config_hash, metric)

    def differs(self, other: "_Measured") -> str | None:
        if None in (self.folds_hash, other.folds_hash) or self.folds_hash != other.folds_hash:
            return "it was scored on other folds"
        if None in (self.recipe, other.recipe) or self.recipe != other.recipe:
            return "its campaign started from another baseline recipe"
        if self.metric is not None and self.metric != other.metric:
            return "it was judged by another metric"
        return None


def own_scoring(record: ProposalRecord, build: Build | None) -> str | None:
    """Whether the try's code changed how it was scored. For tables, no code of a try can."""
    if build is None or not neural_changes.is_neural(record.config):
        return None
    if neural.encoder_problem(build.files) is None:
        return None
    return "its code also changed how texts are encoded for scoring"
