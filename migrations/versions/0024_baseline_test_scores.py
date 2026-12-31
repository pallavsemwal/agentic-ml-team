"""Room for a run's baseline next to its champion among the test scores."""

import sqlalchemy as sa
from alembic import op

revision = "0024"
down_revision = "0023"
branch_labels = None
depends_on = None

# Without the column a baseline's scores would be taken for its champion's.
REFUSE_TO_MIX = """
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM scores WHERE of_baseline) THEN
        RAISE EXCEPTION 'there are test scores of baselines, which the old schema has no room for';
    END IF;
END
$$
"""


def upgrade() -> None:
    op.add_column(
        "scores",
        sa.Column("of_baseline", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.drop_constraint("pk_scores", "scores")
    op.create_primary_key("pk_scores", "scores", ["run_id", "split", "metric", "of_baseline"])
    op.create_check_constraint(
        "ck_scores_baseline_on_test", "scores", "split = 'test' OR NOT of_baseline"
    )


def downgrade() -> None:
    op.execute(REFUSE_TO_MIX)
    op.drop_constraint("ck_scores_baseline_on_test", "scores")
    op.drop_constraint("pk_scores", "scores")
    op.create_primary_key("pk_scores", "scores", ["run_id", "split", "metric"])
    op.drop_column("scores", "of_baseline")
