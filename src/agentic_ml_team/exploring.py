"""Exploring: the tries of a retrieval campaign that are still alive, and what nominating one costs.

A try is a proposal that was scored with the first seeds and not dropped (``acceptance``,
ADR 0007). It is alive for as long as the champion that it was compared with stands, and until it is
nominated. A nomination that is ruled out ends it.

The lead sees the tries with their flags and may nominate one. The proposer sees them too, and a
proposal may build on one.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_UP, Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agentic_ml_team import proposals
from agentic_ml_team.proposals import Parent
from agentic_ml_team.spend import Caps, gpu_seconds_left
from agentic_ml_team.store import (
    Attempt,
    Experiment,
    JobSplit,
    LogicalJob,
    NotebookEntry,
    Outcome,
    ProposalRecord,
    Run,
)


@dataclass(frozen=True)
class Try:
    """A live try, with what the lead and the proposer are told of it."""

    id: str  # Of its proposal, such as P2.
    experiment_id: UUID
    experiment: int
    hypothesis: str
    change: dict[str, Any]
    builds_on: str | None
    # As ``acceptance.Flag``: above or within. One that is below was dropped.
    flag: str
    reasons: str
    # The mean gain over the champion on the first seeds, by metric. Positive is better.
    gains: dict[str, float]
    parent: Parent  # For a proposal that builds on it.

    def facts(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "experiment": self.experiment,
            "hypothesis": self.hypothesis,
            "change": self.change,
            "builds_on": self.builds_on,
            "flag": self.flag,
            "gains_over_champion": self.gains,
            "said": self.reasons,
        }


def live(session: Session, run_id: UUID) -> list[Try]:
    """The run's live tries, oldest first. Only for a campaign that explores: in another one, an
    experiment that is scored and not judged is about to be.
    """
    champion = proposals.load_parent(session, session.get_one(Run, run_id)).experiment_id
    rows = session.execute(
        select(ProposalRecord, Experiment)
        .join(Experiment, Experiment.id == ProposalRecord.experiment_id)
        .where(
            ProposalRecord.run_id == run_id,
            ProposalRecord.round >= 1,
            ProposalRecord.parent_id == champion,
            Experiment.status == Outcome.EVALUATED,
        )
        .order_by(ProposalRecord.number)
    ).all()
    found = []
    for record, experiment in rows:
        ruled = session.scalars(
            select(NotebookEntry.details)
            .where(NotebookEntry.experiment_id == experiment.id, NotebookEntry.step == "decide")
            .order_by(NotebookEntry.id.desc())
            .limit(1)
        ).one()
        found.append(
            Try(
                id=f"P{record.number}",
                experiment_id=experiment.id,
                experiment=experiment.number,
                hypothesis=record.hypothesis,
                change=record.draft["change"],
                builds_on=base_name(session, record),
                flag=ruled["flag"],
                reasons=experiment.status_reason or "",
                gains={metric: float(f"{g['mean']:.4g}") for metric, g in ruled["gains"].items()},
                parent=Parent(
                    experiment.id, experiment.config_hash, proposals.read_config(record.config)
                ),
            )
        )
    return found


def base_name(session: Session, record: ProposalRecord) -> str | None:
    """The proposal that this one builds on, such as P2. None if it changes the champion."""
    if record.base_id is None:
        return None
    number = session.scalars(
        select(ProposalRecord.number).where(ProposalRecord.experiment_id == record.base_id)
    ).one()
    return f"P{number}"


@dataclass(frozen=True)
class Nomination:
    """What the lead weighs before it nominates."""

    fits: int
    cost_usd: Decimal
    # From the fits that the run has done. None if none of them used a GPU.
    gpu_hours: float | None
    try_gpu_hours: float | None
    # None: no cap.
    gpu_hours_left: float | None

    def facts(self) -> dict[str, Any]:
        def hours(value: float | None) -> float | None:
            return None if value is None else round(value, 2)

        return {
            "fits": self.fits,
            "cost_usd": str(self.cost_usd.quantize(Decimal("0.01"), ROUND_UP)),
            "gpu_hours": hours(self.gpu_hours),
            "gpu_hours_of_one_try": hours(self.try_gpu_hours),
            "gpu_hours_left": hours(self.gpu_hours_left),
        }


def nomination(
    session: Session,
    run_id: UUID,
    caps: Caps,
    *,
    n_folds: int,
    fresh: Sequence[int],
    first: Sequence[int],
    cost_usd: Decimal,
) -> Nomination:
    used, fits = session.execute(
        select(func.sum(Attempt.gpu_s), func.count(LogicalJob.id.distinct()))
        .join(LogicalJob, LogicalJob.id == Attempt.logical_job_id)
        .join(Experiment, Experiment.id == LogicalJob.experiment_id)
        .where(
            Experiment.run_id == run_id,
            LogicalJob.split == JobSplit.CV,
            LogicalJob.status == Outcome.EVALUATED,
            # A reused baseline's fits took no time here, so they say nothing of what one takes.
            Attempt.gpu_s.is_not(None),
        )
    ).one()
    fit_h = used / fits / 3600 if used else None
    left = None if caps.gpu_hours is None else gpu_seconds_left(session, run_id, caps) / 3600
    return Nomination(
        fits=n_folds * len(fresh),
        cost_usd=cost_usd,
        gpu_hours=None if fit_h is None else fit_h * n_folds * len(fresh),
        try_gpu_hours=None if fit_h is None else fit_h * n_folds * len(first),
        gpu_hours_left=None if left is None else max(left, 0.0),
    )
