"""The settings of a neural training job, which AutoGluon's columns have no place for."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0023"
down_revision = "0022"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("trainings", sa.Column("settings", JSONB()))


def downgrade() -> None:
    op.drop_column("trainings", "settings")
