"""The smallest gain and guard limits that a dataset's own seed noise gives."""

import sqlalchemy as sa
from alembic import op

revision = "0019"
down_revision = "0018"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "dataset_thresholds",
        sa.Column("data_hash", sa.Text(), nullable=False),
        sa.Column("metric", sa.Text(), nullable=False),
        sa.Column("experiment_id", sa.Uuid(), nullable=False),
        sa.Column("seeds", sa.Integer(), nullable=False),
        sa.Column("seed_noise", sa.Double(), nullable=False),
        sa.Column("multiplier", sa.Double(), nullable=False),
        sa.Column("floor", sa.Double(), nullable=False),
        sa.Column("value", sa.Double(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("data_hash", "metric", name="pk_dataset_thresholds"),
        sa.ForeignKeyConstraint(
            ["data_hash"], ["evaluation_rules.data_hash"], name="fk_dataset_thresholds_data_hash"
        ),
        sa.ForeignKeyConstraint(
            ["experiment_id"], ["experiments.id"], name="fk_dataset_thresholds_experiment_id"
        ),
        sa.CheckConstraint("seeds >= 2", name="ck_dataset_thresholds_seeds"),
        sa.CheckConstraint(
            "seed_noise >= 0 AND multiplier > 0 AND floor >= 0 AND value >= 0",
            name="ck_dataset_thresholds_values",
        ),
    )


def downgrade() -> None:
    op.drop_table("dataset_thresholds")
