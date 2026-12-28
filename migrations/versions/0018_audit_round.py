"""Proposals of round 0: columns that the leakage audit found, before the first round."""

from alembic import op

revision = "0018"
down_revision = "0017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("ck_proposals_counted", "proposals")
    op.create_check_constraint(
        "ck_proposals_counted", "proposals", "number >= 1 AND round >= 0 AND turn >= 1"
    )


def downgrade() -> None:
    op.drop_constraint("ck_proposals_counted", "proposals")
    op.create_check_constraint(
        "ck_proposals_counted", "proposals", "number >= 1 AND round >= 1 AND turn >= 1"
    )
