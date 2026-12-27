"""The champion's refit on every development row, for the sealed test set: another kind of job."""

from alembic import op

revision = "0016"
down_revision = "0015"
branch_labels = None
depends_on = None

NAME, TABLE = "ck_logical_jobs_split", "logical_jobs"


def upgrade() -> None:
    op.drop_constraint(NAME, TABLE)
    op.create_check_constraint(NAME, TABLE, "split IN ('holdout', 'cv', 'build', 'final')")


def downgrade() -> None:
    # The old schema has no place for these jobs. What they cost stays in the costs table.
    jobs = "SELECT id FROM logical_jobs WHERE split = 'final'"
    attempts = f"SELECT id FROM attempts WHERE logical_job_id IN ({jobs})"
    op.execute(f"DELETE FROM results WHERE logical_job_id IN ({jobs})")
    for table in ("trainings", "reservations"):
        op.execute(f"DELETE FROM {table} WHERE attempt_id IN ({attempts})")
    op.execute(f"DELETE FROM attempts WHERE logical_job_id IN ({jobs})")
    op.execute("DELETE FROM logical_jobs WHERE split = 'final'")
    op.drop_constraint(NAME, TABLE)
    op.create_check_constraint(NAME, TABLE, "split IN ('holdout', 'cv', 'build')")
