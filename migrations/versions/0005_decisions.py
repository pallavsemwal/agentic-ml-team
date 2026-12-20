"""The sealed test set, the user's decisions, and one test score per dataset version."""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Null for data frozen before test sets were sealed; `mlteam freeze` fills it in.
    op.add_column("evaluation_rules", sa.Column("test_hash", sa.Text()))

    op.add_column("scores", sa.Column("data_hash", sa.Text()))
    op.execute(
        "UPDATE scores SET data_hash = runs.data_hash FROM runs WHERE runs.id = scores.run_id"
    )
    op.alter_column("scores", "data_hash", nullable=False)
    op.drop_constraint("ck_scores_split", "scores")
    op.create_check_constraint("ck_scores_split", "scores", "split IN ('validation', 'test')")
    op.create_index(
        "uq_scores_one_test_score",
        "scores",
        ["data_hash"],
        unique=True,
        postgresql_where=sa.text("split = 'test'"),
    )

    op.create_table(
        "decisions",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("gate", sa.Text(), nullable=False),
        sa.Column("subject", sa.Text(), nullable=False),
        sa.Column(
            "requested_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("verdict", sa.Text()),
        sa.Column("decided_by", sa.Text()),
        sa.Column("decided_at", sa.DateTime(timezone=True)),
        sa.PrimaryKeyConstraint("id", name="pk_decisions"),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], name="fk_decisions_run_id"),
        sa.CheckConstraint("gate IN ('open_test_set')", name="ck_decisions_gate"),
        sa.CheckConstraint("verdict IN ('approved', 'rejected')", name="ck_decisions_verdict"),
        sa.CheckConstraint(
            "num_nulls(verdict, decided_by, decided_at) IN (0, 3)", name="ck_decisions_complete"
        ),
    )
    op.create_index(
        "uq_decisions_one_waiting",
        "decisions",
        ["run_id"],
        unique=True,
        postgresql_where=sa.text("verdict IS NULL"),
    )


def downgrade() -> None:
    op.drop_table("decisions")
    op.drop_index("uq_scores_one_test_score", "scores")
    op.drop_constraint("ck_scores_split", "scores")
    # Fails if there is a test score: forgetting it would let the test set be scored again.
    op.create_check_constraint("ck_scores_split", "scores", "split = 'validation'")
    op.drop_column("scores", "data_hash")
    op.drop_column("evaluation_rules", "test_hash")
