"""The lab notebook: typed entries, and the two views agents read it through."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ENUM, JSONB

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None

# What agents may see of the entries: everything but the user's private note.
ENTRIES_VIEW = """
    CREATE VIEW notebook_for_agents AS
    SELECT n.id, e.run_id, e.number AS experiment, n.attempt, n.kind, n.step, n.status,
           n.summary, n.details, n.created_at
    FROM notebook_entries n JOIN experiments e ON e.id = n.experiment_id
"""

# One row per experiment (planning doc 9.1). The status is the experiment's own. The result and
# the reason come from its latest attempt, so that a retry does not show those of the one before.
COMPACT_VIEW = """
    CREATE VIEW notebook_compact AS
    SELECT e.run_id, e.number AS experiment, e.hypothesis,
           CASE WHEN e.parent_id IS NULL THEN 'baseline' ELSE 'proposal' END AS proposal_type,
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
        SELECT max(n.attempt) AS attempt FROM (
            SELECT a.number AS attempt FROM attempts a
            JOIN logical_jobs j ON j.id = a.logical_job_id
            WHERE j.experiment_id = e.id AND j.split = 'holdout'
        ) n
    ) latest
"""


def upgrade() -> None:
    op.create_table(
        "notebook_entries",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("experiment_id", sa.Uuid(), nullable=False),
        sa.Column("attempt", sa.Integer(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("step", sa.Text(), nullable=False),
        sa.Column("status", ENUM(name="outcome", create_type=False)),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("details", JSONB(), server_default="{}", nullable=False),
        sa.Column("private_note", sa.Text()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_notebook_entries"),
        sa.ForeignKeyConstraint(
            ["experiment_id"], ["experiments.id"], name="fk_notebook_entries_experiment_id"
        ),
        sa.CheckConstraint(
            "kind IN ('hypothesis', 'result', 'decision')", name="ck_notebook_entries_kind"
        ),
        sa.CheckConstraint(
            "kind <> 'hypothesis' OR status IS NULL", name="ck_notebook_entries_hypothesis"
        ),
        sa.CheckConstraint(
            "status NOT IN ('accepted', 'rejected') OR kind = 'decision'",
            name="ck_notebook_entries_judged",
        ),
        sa.CheckConstraint(
            "status NOT IN ('pending', 'running')", name="ck_notebook_entries_ended"
        ),
        sa.CheckConstraint("attempt >= 1", name="ck_notebook_entries_attempt"),
    )
    op.create_index("ix_notebook_entries_experiment_id", "notebook_entries", ["experiment_id"])
    op.execute(ENTRIES_VIEW)
    op.execute(COMPACT_VIEW)


def downgrade() -> None:
    op.execute("DROP VIEW notebook_compact")
    op.execute("DROP VIEW notebook_for_agents")
    op.drop_table("notebook_entries")
