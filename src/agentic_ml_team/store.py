"""Store: Postgres persistence.

- Postgres is the source of truth for runs, proposals, decisions and the lab
  notebook. MLflow holds metrics and artifacts only.
- A run has a UUID run ID and a run key, ``dataset@version/hypothesis/seed/rung``,
  which is unique in Postgres.
"""

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Double,
    Engine,
    ForeignKey,
    Identity,
    Index,
    Numeric,
    PrimaryKeyConstraint,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class RunStatus(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


ACTIVE = (RunStatus.CREATED, RunStatus.RUNNING)


class Base(DeclarativeBase):
    pass


class Run(Base):
    __tablename__ = "runs"
    __table_args__ = (
        UniqueConstraint("run_key", name="uq_runs_run_key"),
        CheckConstraint(
            "status IN ('created', 'running', 'succeeded', 'failed', 'cancelled')",
            name="ck_runs_status",
        ),
        CheckConstraint("attempt >= 1", name="ck_runs_attempt"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    run_key: Mapped[str] = mapped_column(Text)
    data_hash: Mapped[str] = mapped_column(Text)
    brief: Mapped[str] = mapped_column(Text)
    budget_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6))
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6), server_default="0")
    attempt: Mapped[int] = mapped_column(server_default="1")
    status: Mapped[str] = mapped_column(Text, server_default=RunStatus.CREATED.value)
    status_reason: Mapped[str | None] = mapped_column(Text)
    job_id: Mapped[str | None] = mapped_column(Text)
    # Image ID of the model package the run produced.
    package: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class EvaluationRules(Base):
    """How a dataset version is scored. Never changed once written."""

    __tablename__ = "evaluation_rules"

    data_hash: Mapped[str] = mapped_column(Text, primary_key=True)
    target: Mapped[str] = mapped_column(Text)
    metric: Mapped[str] = mapped_column(Text)
    seed: Mapped[int]
    manifest_hash: Mapped[str] = mapped_column(Text)
    training_hash: Mapped[str] = mapped_column(Text)
    # Missing for data frozen before test sets were sealed; freezing again fills it in.
    test_hash: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Score(Base):
    """A run's score on one split. ``package`` is the image ID of the model package.

    The test set is scored once per dataset version, not once per run. Otherwise test scores
    could be used to choose between runs.
    """

    __tablename__ = "scores"
    __table_args__ = (
        CheckConstraint("split IN ('validation', 'test')", name="ck_scores_split"),
        Index(
            "uq_scores_one_test_score",
            "data_hash",
            unique=True,
            postgresql_where=text("split = 'test'"),
        ),
    )

    run_id: Mapped[UUID] = mapped_column(
        ForeignKey("runs.id", name="fk_scores_run_id"), primary_key=True
    )
    split: Mapped[str] = mapped_column(Text, primary_key=True)
    data_hash: Mapped[str] = mapped_column(Text)
    package: Mapped[str] = mapped_column(Text)
    metric: Mapped[str] = mapped_column(Text)
    value: Mapped[float] = mapped_column(Double)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Cost(Base):
    """What one attempt of a run has cost in one calendar month (UTC)."""

    __tablename__ = "costs"
    __table_args__ = (
        PrimaryKeyConstraint("run_id", "attempt", "month", "kind", name="pk_costs"),
        CheckConstraint("kind IN ('compute', 'llm')", name="ck_costs_kind"),
        CheckConstraint("usd >= 0", name="ck_costs_usd"),
        Index("ix_costs_month", "month"),
    )

    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id", name="fk_costs_run_id"))
    attempt: Mapped[int]
    month: Mapped[date]
    kind: Mapped[str] = mapped_column(Text)
    usd: Mapped[Decimal] = mapped_column(Numeric(12, 6))


class Decision(Base):
    """A request for the user's approval and, once ``verdict`` is set, their answer."""

    __tablename__ = "decisions"
    __table_args__ = (
        CheckConstraint("gate IN ('open_test_set')", name="ck_decisions_gate"),
        CheckConstraint("verdict IN ('approved', 'rejected')", name="ck_decisions_verdict"),
        CheckConstraint(
            "num_nulls(verdict, decided_by, decided_at) IN (0, 3)", name="ck_decisions_complete"
        ),
        Index(
            "uq_decisions_one_waiting",
            "run_id",
            unique=True,
            postgresql_where=text("verdict IS NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id", name="fk_decisions_run_id"))
    gate: Mapped[str] = mapped_column(Text)
    # What exactly is approved. For the test set, the image ID of the model package.
    subject: Mapped[str] = mapped_column(Text)
    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    verdict: Mapped[str | None] = mapped_column(Text)
    decided_by: Mapped[str | None] = mapped_column(Text)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


def connect(url: str) -> Engine:
    return create_engine(url, connect_args={"connect_timeout": 5})


def insert_run(
    session: Session, *, run_id: UUID, run_key: str, data_hash: str, brief: str, budget_usd: Decimal
) -> Run | None:
    """Insert a run, or return None if the run key is taken.

    While another transaction is inserting the same key, this waits for it to finish.
    """
    statement = (
        insert(Run)
        .values(id=run_id, run_key=run_key, data_hash=data_hash, brief=brief, budget_usd=budget_usd)
        .on_conflict_do_nothing(index_elements=[Run.run_key])
        .returning(Run)
    )
    return session.scalars(statement).one_or_none()


def get_run(session: Session, run_key: str) -> Run:
    return session.scalars(select(Run).where(Run.run_key == run_key)).one()


def find_run(session: Session, name: str) -> Run | None:
    """Find a run by its run key or run ID."""
    try:
        run_id = UUID(name)
    except ValueError:
        return session.scalars(select(Run).where(Run.run_key == name)).one_or_none()
    return session.get(Run, run_id)


def lock_run(session: Session, run_id: UUID) -> Run:
    """Load a run and keep others from changing it until the transaction ends."""
    return session.scalars(select(Run).where(Run.id == run_id).with_for_update()).one()


def retry_run(session: Session, run_key: str) -> Run | None:
    """Start the next attempt of a failed or cancelled run, or return None if it is neither."""
    statement = (
        update(Run)
        .where(Run.run_key == run_key, Run.status.in_([RunStatus.FAILED, RunStatus.CANCELLED]))
        .values(attempt=Run.attempt + 1, status=RunStatus.CREATED, status_reason=None, job_id=None)
        .returning(Run)
        .execution_options(populate_existing=True)
    )
    return session.scalars(statement).one_or_none()
