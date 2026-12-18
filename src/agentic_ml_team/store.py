"""Store: Postgres persistence.

- Postgres is the source of truth for runs, proposals, decisions and the lab
  notebook. MLflow holds metrics and artifacts only.
- A run has a UUID run ID and a run key, ``dataset@version/hypothesis/seed/rung``,
  which is unique in Postgres.
"""

from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Engine,
    Numeric,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class RunStatus(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class Base(DeclarativeBase):
    pass


class Run(Base):
    __tablename__ = "runs"
    __table_args__ = (
        UniqueConstraint("run_key", name="uq_runs_run_key"),
        CheckConstraint(
            "status IN ('created', 'running', 'succeeded', 'failed')", name="ck_runs_status"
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
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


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


def retry_run(session: Session, run_key: str) -> Run | None:
    """Start the next attempt of a failed run, or return None if it has not failed."""
    statement = (
        update(Run)
        .where(Run.run_key == run_key, Run.status == RunStatus.FAILED)
        .values(attempt=Run.attempt + 1, status=RunStatus.CREATED)
        .returning(Run)
        .execution_options(populate_existing=True)
    )
    return session.scalars(statement).one_or_none()
