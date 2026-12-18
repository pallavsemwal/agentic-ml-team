"""Costs per run attempt, month and kind."""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "costs",
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("attempt", sa.Integer(), nullable=False),
        sa.Column("month", sa.Date(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("usd", sa.Numeric(12, 6), nullable=False),
        sa.PrimaryKeyConstraint("run_id", "attempt", "month", "kind", name="pk_costs"),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], name="fk_costs_run_id"),
        sa.CheckConstraint("kind IN ('compute', 'llm')", name="ck_costs_kind"),
        sa.CheckConstraint("usd >= 0", name="ck_costs_usd"),
    )
    op.create_index("ix_costs_month", "costs", ["month"])


def downgrade() -> None:
    op.drop_table("costs")
