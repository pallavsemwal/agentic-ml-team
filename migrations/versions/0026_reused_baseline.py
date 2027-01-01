"""Which run's baseline a run reuses, and what the baseline and the run's own tries train on."""

import sqlalchemy as sa
from alembic import op

revision = "0026"
down_revision = "0025"
branch_labels = None
depends_on = None

COLUMNS = ("baseline_of_id", "trains_on", "baseline_trained_on")


def upgrade() -> None:
    op.add_column("runs", sa.Column("baseline_of_id", sa.Uuid()))
    op.add_column("runs", sa.Column("trains_on", sa.Text()))
    op.add_column("runs", sa.Column("baseline_trained_on", sa.Text()))
    op.create_foreign_key("fk_runs_baseline_of_id", "runs", "runs", ["baseline_of_id"], ["id"])
    op.create_check_constraint(
        "ck_runs_reused_baseline", "runs", f"num_nonnulls({', '.join(COLUMNS)}) IN (0, 3)"
    )


def downgrade() -> None:
    op.drop_constraint("ck_runs_reused_baseline", "runs")
    op.drop_constraint("fk_runs_baseline_of_id", "runs")
    for column in COLUMNS:
        op.drop_column("runs", column)
