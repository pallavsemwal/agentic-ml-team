"""Cross-validation: jobs per fold and seed, per-row losses, lineage and champions."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None

LINEAGE = ("data_hash", "folds_hash", "test_hash", "config_hash", "code_commit", "package")


def upgrade() -> None:
    # Fold 0 of the holdout split and fold 0 of cross-validation are different jobs.
    op.add_column(
        "logical_jobs", sa.Column("split", sa.Text(), server_default="holdout", nullable=False)
    )
    op.create_check_constraint(
        "ck_logical_jobs_split", "logical_jobs", "split IN ('holdout', 'cv')"
    )
    op.drop_constraint("uq_logical_jobs_key", "logical_jobs")
    op.create_unique_constraint(
        "uq_logical_jobs_key", "logical_jobs", ["experiment_id", "split", "fold", "seed"]
    )

    for name in LINEAGE:
        op.add_column("experiments", sa.Column(name, sa.Text()))
    op.execute("UPDATE experiments e SET data_hash = r.data_hash FROM runs r WHERE r.id = e.run_id")
    op.execute(
        "UPDATE experiments e SET folds_hash = v.folds_hash, test_hash = v.test_hash "
        "FROM evaluation_rules v WHERE v.data_hash = e.data_hash"
    )

    op.create_table(
        "fold_predictions",
        sa.Column("result_id", sa.BigInteger(), nullable=False),
        sa.Column("rows", ARRAY(sa.BigInteger()), nullable=False),
        sa.Column("classes", ARRAY(sa.Text()), nullable=False),
        sa.Column("probabilities", ARRAY(sa.Double(), dimensions=2), nullable=False),
        sa.PrimaryKeyConstraint("result_id", name="pk_fold_predictions"),
        sa.ForeignKeyConstraint(["result_id"], ["results.id"], name="fk_fold_predictions_result"),
    )
    op.create_table(
        "row_losses",
        sa.Column("result_id", sa.BigInteger(), nullable=False),
        sa.Column("metric", sa.Text(), nullable=False),
        sa.Column("losses", ARRAY(sa.Double()), nullable=False),
        sa.PrimaryKeyConstraint("result_id", "metric", name="pk_row_losses"),
        sa.ForeignKeyConstraint(
            ["result_id"], ["fold_predictions.result_id"], name="fk_row_losses_result"
        ),
    )
    op.create_table(
        "champions",
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("experiment_id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("run_id", "number", name="pk_champions"),
        sa.UniqueConstraint("experiment_id", name="uq_champions_experiment_id"),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], name="fk_champions_run_id"),
        sa.ForeignKeyConstraint(
            ["experiment_id"], ["experiments.id"], name="fk_champions_experiment_id"
        ),
        sa.CheckConstraint("number >= 1", name="ck_champions_number"),
    )


def downgrade() -> None:
    op.drop_table("champions")
    op.drop_table("row_losses")
    op.drop_table("fold_predictions")
    for name in LINEAGE:
        op.drop_column("experiments", name)
    # The old schema has no place for a fold's jobs. What they cost stays in the costs table.
    jobs = "SELECT id FROM logical_jobs WHERE split = 'cv'"
    attempts = f"SELECT id FROM attempts WHERE logical_job_id IN ({jobs})"
    op.execute(f"DELETE FROM results WHERE logical_job_id IN ({jobs})")
    op.execute(f"DELETE FROM reservations WHERE attempt_id IN ({attempts})")
    op.execute(f"DELETE FROM trainings WHERE attempt_id IN ({attempts})")
    op.execute(f"DELETE FROM attempts WHERE logical_job_id IN ({jobs})")
    op.execute("DELETE FROM logical_jobs WHERE split = 'cv'")
    op.drop_constraint("uq_logical_jobs_key", "logical_jobs")
    op.create_unique_constraint(
        "uq_logical_jobs_key", "logical_jobs", ["experiment_id", "fold", "seed"]
    )
    op.drop_constraint("ck_logical_jobs_split", "logical_jobs")
    op.drop_column("logical_jobs", "split")
