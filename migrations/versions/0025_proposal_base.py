"""The live try that a proposal builds on, if it does not change the champion itself."""

import sqlalchemy as sa
from alembic import op

revision = "0025"
down_revision = "0024"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("proposals", sa.Column("base_id", sa.Uuid()))
    op.create_foreign_key("fk_proposals_base_id", "proposals", "experiments", ["base_id"], ["id"])


def downgrade() -> None:
    op.drop_constraint("fk_proposals_base_id", "proposals")
    op.drop_column("proposals", "base_id")
