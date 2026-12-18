"""Record each run's job, why it ended, and cancellation."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("runs", sa.Column("job_id", sa.Text()))
    op.add_column("runs", sa.Column("status_reason", sa.Text()))
    op.drop_constraint("ck_runs_status", "runs")
    op.create_check_constraint(
        "ck_runs_status",
        "runs",
        "status IN ('created', 'running', 'succeeded', 'failed', 'cancelled')",
    )


def downgrade() -> None:
    op.execute("UPDATE runs SET status = 'failed' WHERE status = 'cancelled'")
    op.drop_constraint("ck_runs_status", "runs")
    op.create_check_constraint(
        "ck_runs_status", "runs", "status IN ('created', 'running', 'succeeded', 'failed')"
    )
    op.drop_column("runs", "status_reason")
    op.drop_column("runs", "job_id")
