"""Store: Postgres persistence.

- Postgres is the source of truth for runs, proposals, decisions and the lab
  notebook. MLflow holds metrics and artifacts only.
- A run has a UUID run ID and a run key, ``dataset@version/hypothesis/seed/rung``,
  which is unique in Postgres.
- A run tests experiments. Each experiment has logical jobs, one per (experiment, fold, seed),
  and each try at a logical job is an attempt row under it (ADR 0009). The attempt number is
  not part of any key. Postgres allows one authoritative result per logical job.
"""

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any
from uuid import UUID

from sqlalchemy import (
    ARRAY,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Double,
    Engine,
    Enum,
    ForeignKey,
    ForeignKeyConstraint,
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
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import NullPool
from sqlalchemy.types import UserDefinedType


class RunStatus(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


ACTIVE = (RunStatus.CREATED, RunStatus.RUNNING)

# The steps of the supervisor graph (``graph``), in order.
STEPS = ("detect", "baseline", "run", "evaluate", "cross_validate")

# The steps of one round of the proposal loop (``loop``), in order.
LOOP_STEPS = ("diagnose", "propose", "lead", "build", "score", "decide", "critique")

# What the loop does once, before its first round. Their round is 0.
AUDIT_STEPS = ("audit", "rescore")


class Outcome(StrEnum):
    """Where an experiment or a logical job stands, and why it ended (planning doc 8.3).

    REJECTED is kept for a valid evaluation that fails the acceptance rule. A technical failure
    is one of the ``*_FAILED`` outcomes or INVALID_PACKAGE, so that a broken implementation is
    never mistaken for a rejected hypothesis.
    """

    PENDING = "pending"
    RUNNING = "running"
    # The job ended and left its result, which is not scored yet.
    FINISHED = "finished"
    # Scored on validation; no acceptance rule has judged it yet.
    EVALUATED = "evaluated"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    IMPLEMENTATION_FAILED = "implementation_failed"
    INVALID_PACKAGE = "invalid_package"
    INFRASTRUCTURE_FAILED = "infrastructure_failed"
    EVALUATION_FAILED = "evaluation_failed"
    # A failure whose cause could not be told; it pauses for review (planning doc 8.3).
    UNDETERMINED = "undetermined"
    CANCELLED = "cancelled"
    # Stopped at a spend cap.
    STOPPED = "stopped"


class AttemptState(StrEnum):
    """ADR 0009. UNKNOWN means contact was lost, not that the job died."""

    QUEUED = "queued"
    RUNNING = "running"
    UNKNOWN = "unknown"
    FINISHED = "finished"
    FAILED = "failed"
    LOST = "lost"


ATTEMPT_ACTIVE = (AttemptState.QUEUED, AttemptState.RUNNING, AttemptState.UNKNOWN)


class ReservationState(StrEnum):
    """A reservation is settled when its attempt ends, or reconciled by the operator. Nothing
    releases one on a timer (ADR 0009).
    """

    OPEN = "open"
    SETTLED = "settled"
    RECONCILED = "reconciled"


class JobSplit(StrEnum):
    """What a logical job is trained and scored on."""

    # The frozen training rows, scored on the validation rows. Its fold is always 0.
    HOLDOUT = "holdout"
    # The development rows outside its fold, scored on that fold.
    CV = "cv"
    # A small sample of the training rows, to see whether a candidate's code works. Never scored.
    BUILD = "build"
    # Every development row, for the champion's model that the sealed test set is scored with
    # (``refit``).
    FINAL = "final"


def _enum(kind: type[StrEnum], name: str) -> Enum:
    return Enum(kind, name=name, values_callable=lambda members: [m.value for m in members])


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
        CheckConstraint("top_up_usd >= 0", name="ck_runs_top_up_usd"),
        CheckConstraint(
            "num_nonnulls(baseline_of_id, trains_on, baseline_trained_on) IN (0, 3)",
            name="ck_runs_reused_baseline",
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    run_key: Mapped[str] = mapped_column(Text)
    data_hash: Mapped[str] = mapped_column(Text)
    brief: Mapped[str] = mapped_column(Text)
    budget_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6))
    # What the user added on request, on top of the run cap (``approvals.apply_top_up``).
    top_up_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6), server_default="0")
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6), server_default="0")
    attempt: Mapped[int] = mapped_column(server_default="1")
    status: Mapped[str] = mapped_column(Text, server_default=RunStatus.CREATED.value)
    status_reason: Mapped[str | None] = mapped_column(Text)
    # Image ID of the model package the run produced.
    package: Mapped[str | None] = mapped_column(Text)
    # The run whose baseline this one has a copy of, and what trained it and what trains this run's
    # tries: "local", "modal-l4" or "modal-a10" (``reuse``). All NULL if it made its own.
    baseline_of_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("runs.id", name="fk_runs_baseline_of_id")
    )
    trains_on: Mapped[str | None] = mapped_column(Text)
    baseline_trained_on: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Experiment(Base):
    """One change tested within a run. Number 1 is its run key's hypothesis, the baseline; the
    others are proposals (``loop``).
    """

    __tablename__ = "experiments"
    __table_args__ = (
        UniqueConstraint("run_id", "number", name="uq_experiments_number"),
        CheckConstraint("number >= 1", name="ck_experiments_number"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id", name="fk_experiments_run_id"))
    # Counts the run's experiments from 1.
    number: Mapped[int]
    # The champion it was built on and compared against. None for a baseline.
    parent_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("experiments.id", name="fk_experiments_parent_id")
    )
    hypothesis: Mapped[str] = mapped_column(Text)
    status: Mapped[Outcome] = mapped_column(
        _enum(Outcome, "outcome"), server_default=Outcome.PENDING.value
    )
    status_reason: Mapped[str | None] = mapped_column(Text)
    # Lineage (planning doc 7.1). The data's hashes are set when the run starts; the rest when
    # cross-validation does, so they are null for an experiment that was never cross-validated.
    data_hash: Mapped[str | None] = mapped_column(Text)
    folds_hash: Mapped[str | None] = mapped_column(Text)
    test_hash: Mapped[str | None] = mapped_column(Text)
    config_hash: Mapped[str | None] = mapped_column(Text)
    # mlteam's own commit, ending in "+changes" if it had uncommitted ones. Null outside Git.
    code_commit: Mapped[str | None] = mapped_column(Text)
    # Image ID of the model package that every fold and seed was scored with.
    package: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class LogicalJob(Base):
    """One fit: an experiment on one fold with one seed. Its tries are attempts."""

    __tablename__ = "logical_jobs"
    __table_args__ = (
        UniqueConstraint("experiment_id", "split", "fold", "seed", name="uq_logical_jobs_key"),
        CheckConstraint(
            "split IN ('holdout', 'cv', 'build', 'final')", name="ck_logical_jobs_split"
        ),
        CheckConstraint("fold >= 0", name="ck_logical_jobs_fold"),
        CheckConstraint("seed >= 0", name="ck_logical_jobs_seed"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    experiment_id: Mapped[UUID] = mapped_column(
        ForeignKey("experiments.id", name="fk_logical_jobs_experiment_id")
    )
    split: Mapped[str] = mapped_column(Text, server_default=JobSplit.HOLDOUT.value)
    fold: Mapped[int]
    seed: Mapped[int]
    status: Mapped[Outcome] = mapped_column(
        _enum(Outcome, "outcome"), server_default=Outcome.PENDING.value
    )
    status_reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Attempt(Base):
    """One try at a logical job. A retry adds a row; the job's key stays the same."""

    __tablename__ = "attempts"
    __table_args__ = (
        UniqueConstraint("logical_job_id", "number", name="uq_attempts_number"),
        UniqueConstraint("submission_id", name="uq_attempts_submission_id"),
        # Lets a result name its attempt and logical job together.
        UniqueConstraint("id", "logical_job_id", name="uq_attempts_id_logical_job_id"),
        CheckConstraint("number >= 1", name="ck_attempts_number"),
        CheckConstraint("cost_usd >= 0", name="ck_attempts_cost_usd"),
        CheckConstraint("gpu_s >= 0", name="ck_attempts_gpu_s"),
        Index(
            "uq_attempts_one_active",
            "logical_job_id",
            unique=True,
            postgresql_where=text("state IN ('queued', 'running', 'unknown')"),
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    logical_job_id: Mapped[UUID] = mapped_column(
        ForeignKey("logical_jobs.id", name="fk_attempts_logical_job_id")
    )
    number: Mapped[int]
    state: Mapped[AttemptState] = mapped_column(
        _enum(AttemptState, "attempt_state"), server_default=AttemptState.QUEUED.value
    )
    # Deterministic, so the backend can be asked about the attempt even without its backend ID.
    submission_id: Mapped[str] = mapped_column(Text)
    backend_id: Mapped[str | None] = mapped_column(Text)
    reason: Mapped[str | None] = mapped_column(Text)
    # Compute charged for this attempt so far.
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6), server_default="0")
    # How long its job has held the GPU so far, and scoring what it left. NULL if neither did.
    gpu_s: Mapped[float | None] = mapped_column(Double)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Training(Base):
    """The settings an attempt trained with, as the baseline builder chose them, and why."""

    __tablename__ = "trainings"

    attempt_id: Mapped[UUID] = mapped_column(
        ForeignKey("attempts.id", name="fk_trainings_attempt_id"), primary_key=True
    )
    preset: Mapped[str] = mapped_column(Text)
    time_limit_s: Mapped[int]
    # A list of {"name", "reason"}.
    dropped_columns: Mapped[list[dict[str, str]]] = mapped_column(JSONB)
    reason: Mapped[str] = mapped_column(Text)
    # All of a neural job's settings but the seed (``neural``). NULL for AutoGluon.
    settings: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    # How long the training job took, as its worker measured. Set when the job ends.
    train_s: Mapped[float | None] = mapped_column(Double)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Result(Base):
    """What an attempt left: the image ID of its model package.

    At most one result per logical job is authoritative, and Postgres enforces it. A result
    from an attempt that is no longer current is kept for audit but does not count.
    """

    __tablename__ = "results"
    __table_args__ = (
        UniqueConstraint("attempt_id", name="uq_results_attempt_id"),
        ForeignKeyConstraint(
            ["attempt_id", "logical_job_id"],
            ["attempts.id", "attempts.logical_job_id"],
            name="fk_results_attempt",
        ),
        CheckConstraint(
            "NOT (authoritative AND superseded_at IS NOT NULL)", name="ck_results_superseded"
        ),
        Index(
            "uq_results_one_authoritative",
            "logical_job_id",
            unique=True,
            postgresql_where=text("authoritative"),
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    logical_job_id: Mapped[UUID] = mapped_column(
        ForeignKey("logical_jobs.id", name="fk_results_logical_job_id")
    )
    attempt_id: Mapped[UUID]
    package: Mapped[str] = mapped_column(Text)
    authoritative: Mapped[bool] = mapped_column(Boolean)
    # Set when the user retried after this result failed to score: it stops counting.
    superseded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class FoldPrediction(Base):
    """What a fold's model predicted for the fold's rows, none of which it was trained on. For
    retrieval the rows are queries, and there are no classes: only the losses are kept.
    """

    __tablename__ = "fold_predictions"

    result_id: Mapped[int] = mapped_column(
        ForeignKey("results.id", name="fk_fold_predictions_result"), primary_key=True
    )
    # Row numbers in the data. Everything below is in this order.
    rows: Mapped[list[int]] = mapped_column(ARRAY(BigInteger))
    classes: Mapped[list[str]] = mapped_column(ARRAY(Text))
    # For each row, the probability of each class.
    probabilities: Mapped[list[list[float]]] = mapped_column(ARRAY(Double, dimensions=2))


class RowLoss(Base):
    """One metric's loss for each row of a fold: the input to paired gains (ADR 0007)."""

    __tablename__ = "row_losses"

    result_id: Mapped[int] = mapped_column(
        ForeignKey("fold_predictions.result_id", name="fk_row_losses_result"), primary_key=True
    )
    metric: Mapped[str] = mapped_column(Text, primary_key=True)
    losses: Mapped[list[float]] = mapped_column(ARRAY(Double))


class Champion(Base):
    """The experiments that were a run's champion, counted from 1, its baseline."""

    __tablename__ = "champions"
    __table_args__ = (
        UniqueConstraint("experiment_id", name="uq_champions_experiment_id"),
        CheckConstraint("number >= 1", name="ck_champions_number"),
    )

    run_id: Mapped[UUID] = mapped_column(
        ForeignKey("runs.id", name="fk_champions_run_id"), primary_key=True
    )
    number: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[UUID] = mapped_column(
        ForeignKey("experiments.id", name="fk_champions_experiment_id")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ProposalRecord(Base):
    """A change proposed to a champion. ``proposals.record`` writes them and explains the rules."""

    __tablename__ = "proposals"
    __table_args__ = (
        UniqueConstraint("run_id", "number", name="uq_proposals_number"),
        UniqueConstraint("experiment_id", name="uq_proposals_experiment_id"),
        CheckConstraint("number >= 1 AND round >= 0 AND turn >= 1", name="ck_proposals_counted"),
        CheckConstraint("cost_usd >= 0", name="ck_proposals_cost_usd"),
        # A repeat never runs.
        CheckConstraint("repeats_id IS NULL OR experiment_id IS NULL", name="ck_proposals_refused"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id", name="fk_proposals_run_id"))
    # Counts the run's proposals from 1, refused ones included.
    number: Mapped[int]
    # The campaign's round, and which request for proposals in it this answered. Round 0: the
    # columns that the leakage audit found, before the first round.
    round: Mapped[int]
    turn: Mapped[int]
    # The champion it changes.
    parent_id: Mapped[UUID] = mapped_column(
        ForeignKey("experiments.id", name="fk_proposals_parent_id")
    )
    # The live try whose code and settings it changes, if it builds on one and not on the champion.
    # It is still compared with the champion.
    base_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("experiments.id", name="fk_proposals_base_id")
    )
    type: Mapped[str] = mapped_column(Text)
    hypothesis: Mapped[str] = mapped_column(Text)
    # What the agent handed back, and the configuration it leads to.
    draft: Mapped[dict[str, Any]] = mapped_column(JSONB)
    config: Mapped[dict[str, Any]] = mapped_column(JSONB)
    # Null if the change is too unclear to compare.
    fingerprint: Mapped[str | None] = mapped_column(Text)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6))
    gated_actions: Mapped[list[str]] = mapped_column(ARRAY(Text))
    # The earlier proposal it repeats, exactly or nearly, if it was refused.
    repeats_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("proposals.id", name="fk_proposals_repeats_id")
    )
    # The experiment that tests it, once there is one.
    experiment_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("experiments.id", name="fk_proposals_experiment_id")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Build(Base):
    """The code of one try at a candidate, and what came of it on the sample (``engineer``)."""

    __tablename__ = "builds"
    __table_args__ = (
        CheckConstraint("num_nonnulls(problem, package) <= 1", name="ck_builds_one_end"),
    )

    attempt_id: Mapped[UUID] = mapped_column(
        ForeignKey("attempts.id", name="fk_builds_attempt_id"), primary_key=True
    )
    # Every file that cross-validation will train with, by name; not the sample's settings.
    files: Mapped[dict[str, str]] = mapped_column(JSONB)
    # From the champion's files.
    diff: Mapped[str] = mapped_column(Text)
    # What the agent says it did.
    summary: Mapped[str] = mapped_column(Text)
    # Why it did not work, in words that agents may see. Null while that is not known.
    problem: Mapped[str | None] = mapped_column(Text)
    # Image ID of the model package it left, if it worked.
    package: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class NotebookEntry(Base):
    """An entry of the lab notebook. ``notebook.record`` writes them and explains the fields."""

    __tablename__ = "notebook_entries"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('hypothesis', 'result', 'decision')", name="ck_notebook_entries_kind"
        ),
        CheckConstraint(
            "kind <> 'hypothesis' OR status IS NULL", name="ck_notebook_entries_hypothesis"
        ),
        # A technical failure is a result, so it can never read as a rejected hypothesis.
        CheckConstraint(
            "status NOT IN ('accepted', 'rejected') OR kind = 'decision'",
            name="ck_notebook_entries_judged",
        ),
        CheckConstraint("status NOT IN ('pending', 'running')", name="ck_notebook_entries_ended"),
        CheckConstraint("attempt >= 1", name="ck_notebook_entries_attempt"),
        Index("ix_notebook_entries_experiment_id", "experiment_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    experiment_id: Mapped[UUID] = mapped_column(
        ForeignKey("experiments.id", name="fk_notebook_entries_experiment_id")
    )
    # The attempt at the experiment's holdout job, which counts the user's retries.
    attempt: Mapped[int]
    kind: Mapped[str] = mapped_column(Text)
    step: Mapped[str] = mapped_column(Text)
    status: Mapped[Outcome | None] = mapped_column(_enum(Outcome, "outcome"))
    summary: Mapped[str] = mapped_column(Text)
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default="{}")
    # For the user only: raw errors of the evaluator, for example. No view for agents has it.
    private_note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Reservation(Base):
    """Spend set aside for an attempt when it is submitted.

    It is settled with what the attempt cost when it ends, or reconciled by the operator, who
    must give a reason. Nothing releases it on a timer (ADR 0009).
    """

    __tablename__ = "reservations"
    __table_args__ = (
        UniqueConstraint("attempt_id", name="uq_reservations_attempt_id"),
        CheckConstraint("usd >= 0", name="ck_reservations_usd"),
        CheckConstraint("settled_usd >= 0", name="ck_reservations_settled_usd"),
        CheckConstraint(
            "(state = 'open') = (closed_at IS NULL AND settled_usd IS NULL)",
            name="ck_reservations_closed",
        ),
        CheckConstraint(
            "state <> 'reconciled' OR num_nulls(closed_by, reason) = 0",
            name="ck_reservations_reconciled",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    attempt_id: Mapped[UUID] = mapped_column(
        ForeignKey("attempts.id", name="fk_reservations_attempt_id")
    )
    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id", name="fk_reservations_run_id"))
    usd: Mapped[Decimal] = mapped_column(Numeric(12, 6))
    state: Mapped[ReservationState] = mapped_column(
        _enum(ReservationState, "reservation_state"),
        server_default=ReservationState.OPEN.value,
    )
    settled_usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 6))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Who reconciled it, and why. Empty when it was settled.
    closed_by: Mapped[str | None] = mapped_column(Text)
    reason: Mapped[str | None] = mapped_column(Text)


class EvaluationRules(Base):
    """How a dataset version is scored. Never changed once written."""

    __tablename__ = "evaluation_rules"
    __table_args__ = (
        CheckConstraint(
            "num_nulls(n_folds, n_seeds, folds_hash) IN (0, 3)",
            name="ck_evaluation_rules_folds",
        ),
    )

    data_hash: Mapped[str] = mapped_column(Text, primary_key=True)
    target: Mapped[str] = mapped_column(Text)
    metric: Mapped[str] = mapped_column(Text)
    seed: Mapped[int]
    manifest_hash: Mapped[str] = mapped_column(Text)
    training_hash: Mapped[str] = mapped_column(Text)
    # Missing for data frozen before test sets were sealed; freezing again fills it in.
    test_hash: Mapped[str | None] = mapped_column(Text)
    # Cross-validation over the development rows. All null for data frozen before folds were
    # added; freezing again fills them in. ``group_column`` is null for plain k-fold.
    n_folds: Mapped[int | None]
    n_seeds: Mapped[int | None]
    group_column: Mapped[str | None] = mapped_column(Text)
    folds_hash: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DatasetThreshold(Base):
    """How much of a change in one metric is worth noticing on a dataset version, from the seed
    noise of one of its baselines or champions. ``thresholds`` says which, and when it changes.
    """

    __tablename__ = "dataset_thresholds"
    __table_args__ = (
        CheckConstraint("seeds >= 2", name="ck_dataset_thresholds_seeds"),
        CheckConstraint(
            "seed_noise >= 0 AND multiplier > 0 AND floor >= 0 AND value >= 0",
            name="ck_dataset_thresholds_values",
        ),
    )

    data_hash: Mapped[str] = mapped_column(
        ForeignKey("evaluation_rules.data_hash", name="fk_dataset_thresholds_data_hash"),
        primary_key=True,
    )
    metric: Mapped[str] = mapped_column(Text, primary_key=True)
    # What was measured, and with how many seeds. Only a baseline has no parent.
    experiment_id: Mapped[UUID] = mapped_column(
        ForeignKey("experiments.id", name="fk_dataset_thresholds_experiment_id")
    )
    seeds: Mapped[int]
    seed_noise: Mapped[float] = mapped_column(Double)
    # What ``value`` was worked out with.
    multiplier: Mapped[float] = mapped_column(Double)
    floor: Mapped[float] = mapped_column(Double)
    value: Mapped[float] = mapped_column(Double)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class TransactionId(UserDefinedType[str]):
    """Postgres's ID of a transaction, which it never uses twice."""

    cache_ok = True

    def get_col_spec(self, **options: Any) -> str:
        return "xid8"


class Opening(Base):
    """The one time that a data version's sealed test set was opened. Every test score is from it.

    Postgres adds test scores only in the transaction that made the opening, and lets nobody change
    or delete either (migration 0021).
    """

    __tablename__ = "test_openings"

    data_hash: Mapped[str] = mapped_column(Text, primary_key=True)
    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # The one that made it. Null for a test set that was opened before this table was there.
    transaction_id: Mapped[str | None] = mapped_column(
        TransactionId, server_default=func.pg_current_xact_id()
    )


class Score(Base):
    """A run's score on one split. ``package`` is the image ID of the model package.

    On validation a run has one, in the frozen metric. On the test set it can have one for each
    metric, all from one opening for each dataset version. Otherwise test scores could be used to
    choose between runs.
    """

    __tablename__ = "scores"
    __table_args__ = (
        CheckConstraint("split IN ('validation', 'test')", name="ck_scores_split"),
        CheckConstraint("split = 'test' OR NOT of_baseline", name="ck_scores_baseline_on_test"),
        Index(
            "uq_scores_one_validation_score",
            "run_id",
            unique=True,
            postgresql_where=text("split = 'validation'"),
        ),
    )

    run_id: Mapped[UUID] = mapped_column(
        ForeignKey("runs.id", name="fk_scores_run_id"), primary_key=True
    )
    split: Mapped[str] = mapped_column(Text, primary_key=True)
    data_hash: Mapped[str] = mapped_column(Text)
    package: Mapped[str] = mapped_column(Text)
    metric: Mapped[str] = mapped_column(Text, primary_key=True)
    # On the test set, a retrieval run has its baseline scored next to its champion.
    of_baseline: Mapped[bool] = mapped_column(
        primary_key=True, default=False, server_default=text("false")
    )
    value: Mapped[float] = mapped_column(Double)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # On the test set, the loss of each row, in the order of the sealed file, so that two champions
    # can be compared row by row. Null if the metric has none (``metrics.ROW_LOSSES``) or the
    # package gave no probabilities. No agent may ever get these, so they are loaded only on demand.
    row_losses: Mapped[list[float] | None] = mapped_column(ARRAY(Double), deferred=True)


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


class Step(Base):
    """One time a step of the supervisor graph ran. A resumed step has a row for each time.

    A row without ``ended_at`` is still running, or its command was killed.
    """

    __tablename__ = "steps"
    __table_args__ = (Index("ix_steps_run_id", "run_id"),)

    id: Mapped[UUID] = mapped_column(primary_key=True)
    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id", name="fk_steps_run_id"))
    attempt: Mapped[int]
    name: Mapped[str] = mapped_column(Text)
    # Of the proposal loop. Null for the supervisor's steps, and for rows from before 0017.
    round: Mapped[int | None]
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error: Mapped[str | None] = mapped_column(Text)


# How the problem of a cut-off reply begins if the complete part of it was used.
PARTLY_USED = "partly used"


class LlmCall(Base):
    """One call to a model: what an agent was given, and what came back.

    A reply that could not be used has a ``problem``, and the agent is asked again, unless a part
    of it was used (``partly_used``). A call that got no usable answer from the provider at all has
    an ``error``.

    The texts are copies for a person to read, with secrets taken out and long ones cut
    (``records.save_call``). Nothing that decides reads them.
    """

    __tablename__ = "llm_calls"
    __table_args__ = (Index("ix_llm_calls_run_id", "run_id"),)

    id: Mapped[UUID] = mapped_column(primary_key=True)
    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id", name="fk_llm_calls_run_id"))
    attempt: Mapped[int]
    # The step that made it. Null for rows from before 0017.
    step_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("steps.id", name="fk_llm_calls_step_id")
    )
    agent: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(Text)
    # Counts the tries at one question from 1.
    number: Mapped[int]
    prompt: Mapped[str] = mapped_column(Text)
    # The JSON schema the reply had to fit, which the model is given too.
    reply_schema: Mapped[dict[str, Any]] = mapped_column(JSONB)
    reply: Mapped[str | None] = mapped_column(Text)
    # What the provider returned of the model's reasoning, if anything. It is never asked for.
    reasoning: Mapped[str | None] = mapped_column(Text)
    problem: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 6))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    @property
    def partly_used(self) -> bool:
        return (self.problem or "").startswith(PARTLY_USED)


class Decision(Base):
    """A request for the user's approval and, once ``verdict`` is set, their answer.

    ``approvals`` writes them and explains the rules.
    """

    __tablename__ = "decisions"
    __table_args__ = (
        CheckConstraint(
            "gate IN "
            "('open_test_set', 'full_gpu_run', 'drop_column', 'change_split', 'raise_budget')",
            name="ck_decisions_gate",
        ),
        CheckConstraint(
            "verdict IN ('approved', 'rejected', 'expired')", name="ck_decisions_verdict"
        ),
        CheckConstraint(
            "num_nulls(verdict, decided_by, decided_at) IN (0, 3)", name="ck_decisions_complete"
        ),
        # Only a budget request has an amount and an expiry, and only an approved one is applied.
        CheckConstraint(
            "num_nonnulls(usd, expires_at) = CASE WHEN gate = 'raise_budget' THEN 2 ELSE 0 END "
            "AND (usd IS NULL OR usd > 0)",
            name="ck_decisions_budget",
        ),
        CheckConstraint(
            "applied_at IS NULL OR (gate = 'raise_budget' AND withdrawn_at IS NULL "
            "AND verdict IS NOT DISTINCT FROM 'approved')",
            name="ck_decisions_applied",
        ),
        Index(
            "uq_decisions_one_waiting",
            "run_id",
            "gate",
            "subject",
            unique=True,
            postgresql_where=text("verdict IS NULL AND withdrawn_at IS NULL"),
        ),
        Index(
            "uq_decisions_one_budget_request",
            "run_id",
            unique=True,
            postgresql_where=text("gate = 'raise_budget'"),
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id", name="fk_decisions_run_id"))
    gate: Mapped[str] = mapped_column(Text)
    # What it is about: a proposal, such as P1; "baseline"; "column: <name>", for one that the
    # leakage audit flagged; or, for the test set, the image ID of the model package.
    subject: Mapped[str] = mapped_column(Text)
    # A hash of exactly what would be done. An approval counts only while it is the same.
    artifact_hash: Mapped[str] = mapped_column(Text)
    # What the user is shown: the action, and the reason for it.
    what: Mapped[str] = mapped_column(Text)
    why: Mapped[str | None] = mapped_column(Text)
    # The top-up that a budget request asks for, and until when it can be answered.
    usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 6))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    verdict: Mapped[str | None] = mapped_column(Text)
    decided_by: Mapped[str | None] = mapped_column(Text)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # When an approved top-up was added to the run's budget. That happens once.
    applied_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Set when the request no longer mattered. It then counts for nothing, whatever the answer.
    withdrawn_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


def connect(url: str, *, read_only: bool = False) -> Engine:
    """An engine whose connections close when they are returned.

    Each command makes its own engines and never disposes of them. Pooled, their idle
    connections stayed open as long as the process did, which ran a test session (many commands
    in one process) out of Postgres connections. A command is short-lived, so a pool saved little.

    With ``read_only``, Postgres refuses every write.
    """
    options: dict[str, Any] = {"connect_timeout": 5}
    if read_only:
        options["options"] = "-c default_transaction_read_only=on"
    return create_engine(url, poolclass=NullPool, connect_args=options)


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
        .values(attempt=Run.attempt + 1, status=RunStatus.CREATED, status_reason=None)
        .returning(Run)
        .execution_options(populate_existing=True)
    )
    return session.scalars(statement).one_or_none()
