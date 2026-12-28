"""A proposal without a fingerprint can be refused too, as a near-repeat of an earlier one."""

from alembic import op

revision = "0018"
down_revision = "0017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("ck_proposals_refused", "proposals")
    op.create_check_constraint(
        "ck_proposals_refused", "proposals", "repeats_id IS NULL OR experiment_id IS NULL"
    )


def downgrade() -> None:
    op.drop_constraint("ck_proposals_refused", "proposals")
    # Not checked for the rows there are: near-repeats that were refused stay on record.
    op.create_check_constraint(
        "ck_proposals_refused",
        "proposals",
        "repeats_id IS NULL OR (fingerprint IS NOT NULL AND experiment_id IS NULL)",
        postgresql_not_valid=True,
    )
