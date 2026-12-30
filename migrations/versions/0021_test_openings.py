"""One opening of the sealed test set for each data version, which every test score belongs to."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0021"
down_revision = "0020"
branch_labels = None
depends_on = None

# A test score is added in the transaction that made its data's opening, or never. As only one
# opening is possible, and it stays, that transaction is the only one.
GUARD_SCORES = """
CREATE FUNCTION guard_test_scores() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP <> 'INSERT' AND OLD.split = 'test' THEN
        RAISE EXCEPTION 'test scores cannot be changed or deleted'
            USING ERRCODE = 'integrity_constraint_violation';
    END IF;
    IF TG_OP <> 'DELETE' AND NEW.split = 'test' AND NOT EXISTS (
        SELECT 1 FROM test_openings
        WHERE data_hash = NEW.data_hash AND transaction_id = pg_current_xact_id()
    ) THEN
        RAISE EXCEPTION 'test scores can be added only in the transaction that opens the test set'
            USING ERRCODE = 'integrity_constraint_violation';
    END IF;
    IF TG_OP = 'DELETE' THEN
        RETURN OLD;
    END IF;
    RETURN NEW;
END
$$
"""
GUARD_OPENINGS = """
CREATE FUNCTION guard_test_openings() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'an opening of the test set cannot be changed or deleted'
        USING ERRCODE = 'integrity_constraint_violation';
END
$$
"""

# The old schema has room for one test score of a data version: that of the frozen metric, for one
# of the runs. It is enough to keep the test set closed there.
KEEP_ONE = """
DELETE FROM scores s WHERE split = 'test' AND (run_id, metric) <> (
    SELECT k.run_id, k.metric FROM scores k
    LEFT JOIN evaluation_rules r ON r.data_hash = k.data_hash
    WHERE k.split = 'test' AND k.data_hash = s.data_hash
    ORDER BY (k.metric = r.metric) DESC NULLS LAST, k.run_id, k.metric LIMIT 1
)
"""


# As 0005 does: forgetting an opening would let the test set be scored again.
REFUSE_TO_FORGET = """
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM test_openings o WHERE NOT EXISTS (
            SELECT 1 FROM scores s WHERE s.split = 'test' AND s.data_hash = o.data_hash
        )
    ) THEN
        RAISE EXCEPTION 'a test set was opened without a score, which the old schema cannot hold';
    END IF;
END
$$
"""


def upgrade() -> None:
    op.create_table(
        "test_openings",
        sa.Column("data_hash", sa.Text(), nullable=False),
        sa.Column(
            "opened_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("data_hash", name="pk_test_openings"),
    )
    op.execute("ALTER TABLE test_openings ADD COLUMN transaction_id xid8")
    # Without a transaction, so that nothing can be added to these.
    op.execute(
        "INSERT INTO test_openings (data_hash, opened_at) "
        "SELECT data_hash, created_at FROM scores WHERE split = 'test'"
    )
    op.execute(
        "ALTER TABLE test_openings ALTER COLUMN transaction_id SET DEFAULT pg_current_xact_id()"
    )

    op.add_column("scores", sa.Column("row_losses", postgresql.ARRAY(sa.Double())))
    op.drop_index("uq_scores_one_test_score", "scores")
    op.drop_constraint("pk_scores", "scores")
    op.create_primary_key("pk_scores", "scores", ["run_id", "split", "metric"])
    op.create_index(
        "uq_scores_one_validation_score",
        "scores",
        ["run_id"],
        unique=True,
        postgresql_where=sa.text("split = 'validation'"),
    )

    op.execute(GUARD_SCORES)
    op.execute(
        "CREATE TRIGGER guard_test_scores BEFORE INSERT OR UPDATE OR DELETE ON scores "
        "FOR EACH ROW EXECUTE FUNCTION guard_test_scores()"
    )
    op.execute(GUARD_OPENINGS)
    op.execute(
        "CREATE TRIGGER guard_test_openings BEFORE UPDATE OR DELETE ON test_openings "
        "FOR EACH ROW EXECUTE FUNCTION guard_test_openings()"
    )


def downgrade() -> None:
    op.execute(REFUSE_TO_FORGET)
    op.execute("DROP TRIGGER guard_test_scores ON scores")
    op.execute("DROP FUNCTION guard_test_scores()")
    op.drop_table("test_openings")
    op.execute("DROP FUNCTION guard_test_openings()")
    op.execute(KEEP_ONE)
    op.drop_index("uq_scores_one_validation_score", "scores")
    op.drop_constraint("pk_scores", "scores")
    op.create_primary_key("pk_scores", "scores", ["run_id", "split"])
    op.create_index(
        "uq_scores_one_test_score",
        "scores",
        ["data_hash"],
        unique=True,
        postgresql_where=sa.text("split = 'test'"),
    )
    op.drop_column("scores", "row_losses")
