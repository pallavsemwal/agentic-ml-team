"""How long each attempt's job held the GPU, for the cap on a run's GPU hours."""

import sqlalchemy as sa
from alembic import op

revision = "0022"
down_revision = "0021"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("attempts", sa.Column("gpu_s", sa.Double()))
    op.create_check_constraint("ck_attempts_gpu_s", "attempts", "gpu_s >= 0")


def downgrade() -> None:
    op.drop_column("attempts", "gpu_s")
