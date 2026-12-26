"""Builds: the code of each try at a candidate, and what came of it on the sample.

The compact notebook view now also shows why an experiment without a holdout job ended: its
entries count as those of attempt 1.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None

OLD_ATTEMPT = "max(n.attempt)"
NEW_ATTEMPT = "COALESCE(max(n.attempt), 1)"


def compact_view(attempt: str) -> str:
    """The view of 0012, but for the attempt whose entries it shows."""
    return f"""
    CREATE OR REPLACE VIEW notebook_compact AS
    SELECT e.run_id, e.number AS experiment, e.hypothesis,
           CASE WHEN e.parent_id IS NULL THEN 'baseline' ELSE COALESCE(
               (SELECT p.type FROM proposals p WHERE p.experiment_id = e.id), 'proposal')
           END AS proposal_type,
           e.status,
           (SELECT n.summary FROM notebook_entries n
            WHERE n.experiment_id = e.id AND n.attempt = latest.attempt
            AND n.kind = 'result' AND n.status = 'evaluated'
            ORDER BY n.id DESC LIMIT 1) AS key_result,
           (SELECT n.summary FROM notebook_entries n
            WHERE n.experiment_id = e.id AND n.attempt = latest.attempt
            AND n.status = e.status AND n.status NOT IN ('finished', 'evaluated')
            ORDER BY n.id DESC LIMIT 1) AS reason
    FROM experiments e
    CROSS JOIN LATERAL (
        SELECT {attempt} AS attempt FROM (
            SELECT a.number AS attempt FROM attempts a
            JOIN logical_jobs j ON j.id = a.logical_job_id
            WHERE j.experiment_id = e.id AND j.split = 'holdout'
        ) n
    ) latest
"""


def upgrade() -> None:
    op.drop_constraint("ck_logical_jobs_split", "logical_jobs")
    op.create_check_constraint(
        "ck_logical_jobs_split", "logical_jobs", "split IN ('holdout', 'cv', 'build')"
    )
    op.create_table(
        "builds",
        sa.Column("attempt_id", sa.Uuid(), nullable=False),
        sa.Column("files", JSONB(), nullable=False),
        sa.Column("diff", sa.Text(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("problem", sa.Text()),
        sa.Column("package", sa.Text()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("attempt_id", name="pk_builds"),
        sa.ForeignKeyConstraint(["attempt_id"], ["attempts.id"], name="fk_builds_attempt_id"),
        sa.CheckConstraint("num_nonnulls(problem, package) <= 1", name="ck_builds_one_end"),
    )
    op.execute(compact_view(NEW_ATTEMPT))


def downgrade() -> None:
    op.execute(compact_view(OLD_ATTEMPT))
    op.drop_table("builds")
    # The old schema has no place for these jobs. What they cost stays in the costs table.
    jobs = "SELECT id FROM logical_jobs WHERE split = 'build'"
    attempts = f"SELECT id FROM attempts WHERE logical_job_id IN ({jobs})"
    op.execute(f"DELETE FROM reservations WHERE attempt_id IN ({attempts})")
    op.execute(f"DELETE FROM attempts WHERE logical_job_id IN ({jobs})")
    op.execute("DELETE FROM logical_jobs WHERE split = 'build'")
    op.drop_constraint("ck_logical_jobs_split", "logical_jobs")
    op.create_check_constraint(
        "ck_logical_jobs_split", "logical_jobs", "split IN ('holdout', 'cv')"
    )
