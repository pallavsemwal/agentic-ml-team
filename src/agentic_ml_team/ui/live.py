"""What a run is doing right now, worked out from its records."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from agentic_ml_team.store import (
    Attempt,
    AttemptState,
    Experiment,
    JobSplit,
    LlmCall,
    LogicalJob,
    Step,
)


@dataclass(frozen=True)
class RunningJob:
    """A job that has not ended, as far as Postgres knows."""

    job: LogicalJob
    attempt: Attempt
    experiment: Experiment

    @property
    def label(self) -> str:
        return job_label(self.job, self.attempt, self.experiment.number)


@dataclass(frozen=True)
class Live:
    step: str | None  # None between two steps.
    round: int | None
    seconds: float | None  # How long the step has run.
    doing: str


@dataclass(frozen=True)
class Event:
    at: datetime
    text: str


def job_label(job: LogicalJob, attempt: Attempt, experiment: int) -> str:
    match job.split:
        case JobSplit.BUILD:
            what = "code on a sample"
        case JobSplit.CV:
            what = f"fold {job.fold + 1}, seed {job.seed}"
        case JobSplit.FINAL:
            what = "refit on every development row"
        case _:
            what = "training"
    return f"experiment {experiment}, {what}, try {attempt.number}"


def live(
    steps: Sequence[Step],  # All of the run's, oldest first.
    calls: Sequence[LlmCall],
    jobs: Sequence[RunningJob],
    *,
    latest_round: int | None,  # For a step whose row does not name its round.
    scoring: str | None = None,  # The fit that was trained and has no score yet.
    now: datetime,
) -> Live:
    """For a run that a command is running. Only its latest step can be open: earlier ones without
    an end were killed.
    """
    step = steps[-1] if steps else None
    if step is None or step.ended_at is not None:
        return Live(None, None, None, "Between two steps")
    asked = [c for c in calls if c.ended_at is None and c.started_at >= step.started_at]
    if asked:
        call = asked[-1]
        doing = f"Waiting for the {call.agent} ({call.model}), try {call.number}"
    elif jobs:
        doing = f"Running {jobs[-1].label}"
    elif scoring is not None and step.name in ("score", "cross_validate"):
        doing = f"Trained, now scoring: {scoring}"
    else:
        doing = "Working"
    number = step.round if step.round is not None else latest_round
    return Live(step.name, number, max(0.0, (now - step.started_at).total_seconds()), doing)


def activity(
    steps: Sequence[Step],
    calls: Sequence[LlmCall],
    fits: Sequence[tuple[LogicalJob, Attempt, int]],  # With the number of the experiment.
    limit: int,
) -> list[Event]:
    """The latest events, oldest first, like the lines of a log. It has no text of an agent."""
    events = []
    for step in steps:
        events.append(Event(step.started_at, f"{step.name}: started"))
        if step.ended_at is not None:
            ended = "finished" if step.error is None else "failed"
            events.append(Event(step.ended_at, f"{step.name}: {ended} after {_took(step)}"))
    for call in calls:
        who = f"{call.agent}, try {call.number}"
        events.append(Event(call.started_at, f"{who}: asked"))
        if call.ended_at is not None:
            replied = "failed" if call.error else "refused" if call.problem else "replied"
            if call.partly_used:
                replied = "replied, and was cut off,"
            events.append(Event(call.ended_at, f"{who}: {replied} after {_took(call)}"))
    for job, attempt, experiment in fits:
        if attempt.ended_at is not None and attempt.state in (
            AttemptState.FINISHED, AttemptState.FAILED, AttemptState.LOST,
        ):  # fmt: skip
            label = job_label(job, attempt, experiment)
            events.append(Event(attempt.ended_at, f"{label}: {attempt.state}"))
    return sorted(events, key=lambda event: event.at)[-limit:]


def _took(record: Step | LlmCall) -> str:
    assert record.ended_at is not None
    return f"{max(0.0, (record.ended_at - record.started_at).total_seconds()):.1f} s"
