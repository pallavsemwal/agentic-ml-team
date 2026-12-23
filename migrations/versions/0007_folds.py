"""Cross-validation folds over the development rows, fixed when data is frozen."""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Null for data frozen before folds were added; `mlteam freeze` fills them in.
    op.add_column("evaluation_rules", sa.Column("n_folds", sa.Integer()))
    op.add_column("evaluation_rules", sa.Column("n_seeds", sa.Integer()))
    op.add_column("evaluation_rules", sa.Column("group_column", sa.Text()))
    op.add_column("evaluation_rules", sa.Column("folds_hash", sa.Text()))
    op.create_check_constraint(
        "ck_evaluation_rules_folds",
        "evaluation_rules",
        "num_nulls(n_folds, n_seeds, folds_hash) IN (0, 3)",
    )


def downgrade() -> None:
    op.drop_constraint("ck_evaluation_rules_folds", "evaluation_rules")
    op.drop_column("evaluation_rules", "folds_hash")
    op.drop_column("evaluation_rules", "group_column")
    op.drop_column("evaluation_rules", "n_seeds")
    op.drop_column("evaluation_rules", "n_folds")
