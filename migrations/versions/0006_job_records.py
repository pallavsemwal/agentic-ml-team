"""Experiments, logical jobs, attempts, results and spend reservations (ADR 0009).

Each existing run becomes one experiment with one logical job on the holdout split (fold 0) and
the run's seed. Its earlier attempts ended in failure or cancellation, which is all a retry
allowed; its latest attempt takes the run's status, job and package.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

OUTCOMES = (
    "pending",
    "running",
    "finished",
    "evaluated",
    "accepted",
    "rejected",
    "implementation_failed",
    "invalid_package",
    "infrastructure_failed",
    "evaluation_failed",
    "undetermined",
    "cancelled",
    "stopped",
)
ATTEMPT_STATES = ("queued", "running", "unknown", "finished", "failed", "lost")
RESERVATION_STATES = ("open", "settled", "reconciled")

outcome = postgresql.ENUM(*OUTCOMES, name="outcome", create_type=False)
attempt_state = postgresql.ENUM(*ATTEMPT_STATES, name="attempt_state", create_type=False)
reservation_state = postgresql.ENUM(
    *RESERVATION_STATES, name="reservation_state", create_type=False
)


def _created_at() -> sa.Column[sa.DateTime]:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def upgrade() -> None:
    bind = op.get_bind()
    for kind in (outcome, attempt_state, reservation_state):
        kind.create(bind)

    op.create_table(
        "experiments",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("parent_id", sa.Uuid()),
        sa.Column("hypothesis", sa.Text(), nullable=False),
        sa.Column("status", outcome, server_default="pending", nullable=False),
        sa.Column("status_reason", sa.Text()),
        _created_at(),
        sa.PrimaryKeyConstraint("id", name="pk_experiments"),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], name="fk_experiments_run_id"),
        sa.ForeignKeyConstraint(["parent_id"], ["experiments.id"], name="fk_experiments_parent_id"),
        sa.UniqueConstraint("run_id", "number", name="uq_experiments_number"),
        sa.CheckConstraint("number >= 1", name="ck_experiments_number"),
    )
    op.create_table(
        "logical_jobs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("experiment_id", sa.Uuid(), nullable=False),
        sa.Column("fold", sa.Integer(), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("status", outcome, server_default="pending", nullable=False),
        sa.Column("status_reason", sa.Text()),
        _created_at(),
        sa.PrimaryKeyConstraint("id", name="pk_logical_jobs"),
        sa.ForeignKeyConstraint(
            ["experiment_id"], ["experiments.id"], name="fk_logical_jobs_experiment_id"
        ),
        sa.UniqueConstraint("experiment_id", "fold", "seed", name="uq_logical_jobs_key"),
        sa.CheckConstraint("fold >= 0", name="ck_logical_jobs_fold"),
        sa.CheckConstraint("seed >= 0", name="ck_logical_jobs_seed"),
    )
    op.create_table(
        "attempts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("logical_job_id", sa.Uuid(), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("state", attempt_state, server_default="queued", nullable=False),
        sa.Column("submission_id", sa.Text(), nullable=False),
        sa.Column("backend_id", sa.Text()),
        sa.Column("reason", sa.Text()),
        sa.Column("cost_usd", sa.Numeric(12, 6), server_default="0", nullable=False),
        _created_at(),
        sa.Column("ended_at", sa.DateTime(timezone=True)),
        sa.PrimaryKeyConstraint("id", name="pk_attempts"),
        sa.ForeignKeyConstraint(
            ["logical_job_id"], ["logical_jobs.id"], name="fk_attempts_logical_job_id"
        ),
        sa.UniqueConstraint("logical_job_id", "number", name="uq_attempts_number"),
        sa.UniqueConstraint("submission_id", name="uq_attempts_submission_id"),
        sa.UniqueConstraint("id", "logical_job_id", name="uq_attempts_id_logical_job_id"),
        sa.CheckConstraint("number >= 1", name="ck_attempts_number"),
        sa.CheckConstraint("cost_usd >= 0", name="ck_attempts_cost_usd"),
    )
    op.create_index(
        "uq_attempts_one_active",
        "attempts",
        ["logical_job_id"],
        unique=True,
        postgresql_where=sa.text("state IN ('queued', 'running', 'unknown')"),
    )
    op.create_table(
        "results",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("logical_job_id", sa.Uuid(), nullable=False),
        sa.Column("attempt_id", sa.Uuid(), nullable=False),
        sa.Column("package", sa.Text(), nullable=False),
        sa.Column("authoritative", sa.Boolean(), nullable=False),
        sa.Column("superseded_at", sa.DateTime(timezone=True)),
        _created_at(),
        sa.PrimaryKeyConstraint("id", name="pk_results"),
        sa.ForeignKeyConstraint(
            ["logical_job_id"], ["logical_jobs.id"], name="fk_results_logical_job_id"
        ),
        sa.ForeignKeyConstraint(
            ["attempt_id", "logical_job_id"],
            ["attempts.id", "attempts.logical_job_id"],
            name="fk_results_attempt",
        ),
        sa.UniqueConstraint("attempt_id", name="uq_results_attempt_id"),
        sa.CheckConstraint(
            "NOT (authoritative AND superseded_at IS NOT NULL)", name="ck_results_superseded"
        ),
    )
    op.create_index(
        "uq_results_one_authoritative",
        "results",
        ["logical_job_id"],
        unique=True,
        postgresql_where=sa.text("authoritative"),
    )
    op.create_table(
        "reservations",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("attempt_id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("usd", sa.Numeric(12, 6), nullable=False),
        sa.Column("state", reservation_state, server_default="open", nullable=False),
        sa.Column("settled_usd", sa.Numeric(12, 6)),
        _created_at(),
        sa.Column("closed_at", sa.DateTime(timezone=True)),
        sa.Column("closed_by", sa.Text()),
        sa.Column("reason", sa.Text()),
        sa.PrimaryKeyConstraint("id", name="pk_reservations"),
        sa.ForeignKeyConstraint(["attempt_id"], ["attempts.id"], name="fk_reservations_attempt_id"),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], name="fk_reservations_run_id"),
        sa.UniqueConstraint("attempt_id", name="uq_reservations_attempt_id"),
        sa.CheckConstraint("usd >= 0", name="ck_reservations_usd"),
        sa.CheckConstraint("settled_usd >= 0", name="ck_reservations_settled_usd"),
        sa.CheckConstraint(
            "(state = 'open') = (closed_at IS NULL AND settled_usd IS NULL)",
            name="ck_reservations_closed",
        ),
        sa.CheckConstraint(
            "state <> 'reconciled' OR num_nulls(closed_by, reason) = 0",
            name="ck_reservations_reconciled",
        ),
    )

    _move_runs()
    op.drop_column("runs", "job_id")


def _move_runs() -> None:
    # The run key is dataset@version/hypothesis/s<seed>/rung.
    op.execute(
        """
        INSERT INTO experiments (id, run_id, number, hypothesis, status, status_reason)
        SELECT gen_random_uuid(), r.id, 1, split_part(r.run_key, '/', 2),
               CASE
                 WHEN r.status = 'created' THEN 'pending'
                 WHEN r.status = 'running' THEN 'running'
                 WHEN r.status = 'succeeded' AND EXISTS (
                   SELECT 1 FROM scores s WHERE s.run_id = r.id AND s.split = 'validation'
                 ) THEN 'evaluated'
                 WHEN r.status = 'succeeded' THEN 'finished'
                 WHEN r.status_reason LIKE 'reached the % cap%' THEN 'stopped'
                 WHEN r.status = 'cancelled' THEN 'cancelled'
                 -- Why an older run failed was not recorded in a form that tells the cause.
                 ELSE 'undetermined'
               END::outcome,
               r.status_reason
        FROM runs r
        """
    )
    op.execute(
        """
        INSERT INTO logical_jobs (id, experiment_id, fold, seed, status, status_reason)
        SELECT gen_random_uuid(), e.id, 0, substr(split_part(r.run_key, '/', 3), 2)::integer,
               CASE WHEN e.status = 'evaluated' THEN 'finished' ELSE e.status END,
               e.status_reason
        FROM experiments e JOIN runs r ON r.id = e.run_id
        """
    )
    # Containers were named mlteam-<run ID>-<attempt>; the submission ID keeps that name.
    op.execute(
        """
        INSERT INTO attempts
          (id, logical_job_id, number, state, submission_id, backend_id, reason, cost_usd,
           created_at, ended_at)
        SELECT gen_random_uuid(), j.id, n.number,
               CASE
                 WHEN n.number < r.attempt THEN 'failed'
                 WHEN r.status = 'created' THEN 'queued'
                 WHEN r.status = 'running' THEN 'running'
                 WHEN r.status = 'succeeded' THEN 'finished'
                 ELSE 'failed'
               END::attempt_state,
               'mlteam-' || r.id || '-' || n.number,
               CASE WHEN n.number = r.attempt THEN r.job_id END,
               CASE
                 WHEN n.number < r.attempt THEN 'recorded before attempts were kept'
                 ELSE r.status_reason
               END,
               coalesce((
                 SELECT sum(c.usd) FROM costs c
                 WHERE c.run_id = r.id AND c.attempt = n.number AND c.kind = 'compute'
               ), 0),
               r.created_at,
               CASE WHEN n.number < r.attempt OR r.status NOT IN ('created', 'running')
                    THEN now() END
        FROM logical_jobs j
        JOIN experiments e ON e.id = j.experiment_id
        JOIN runs r ON r.id = e.run_id
        CROSS JOIN LATERAL generate_series(1, r.attempt) AS n(number)
        """
    )
    op.execute(
        """
        INSERT INTO results (logical_job_id, attempt_id, package, authoritative)
        SELECT a.logical_job_id, a.id, r.package, true
        FROM attempts a
        JOIN logical_jobs j ON j.id = a.logical_job_id
        JOIN experiments e ON e.id = j.experiment_id
        JOIN runs r ON r.id = e.run_id
        WHERE r.package IS NOT NULL AND a.number = r.attempt
        """
    )


def downgrade() -> None:
    op.add_column("runs", sa.Column("job_id", sa.Text()))
    op.execute(
        """
        UPDATE runs r SET job_id = a.backend_id
        FROM experiments e
        JOIN logical_jobs j ON j.experiment_id = e.id
        JOIN attempts a ON a.logical_job_id = j.id
        WHERE e.run_id = r.id AND a.number = r.attempt
        """
    )
    for table in ("reservations", "results", "attempts", "logical_jobs", "experiments"):
        op.drop_table(table)
    bind = op.get_bind()
    for kind in (reservation_state, attempt_state, outcome):
        kind.drop(bind)
