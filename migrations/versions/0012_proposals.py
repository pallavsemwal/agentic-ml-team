"""Proposals, with the ones refused as repeats, and their type in the compact notebook view."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY, JSONB

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None

OLD_TYPE = "'proposal'"
# An experiment recorded before proposals were has none to take its type from.
NEW_TYPE = """COALESCE(
               (SELECT p.type FROM proposals p WHERE p.experiment_id = e.id), 'proposal')"""


def compact_view(proposal_type: str) -> str:
    """The view of 0011, but for where a proposal's type comes from."""
    return f"""
    CREATE OR REPLACE VIEW notebook_compact AS
    SELECT e.run_id, e.number AS experiment, e.hypothesis,
           CASE WHEN e.parent_id IS NULL THEN 'baseline' ELSE {proposal_type} END AS proposal_type,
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
        "proposals",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("round", sa.Integer(), nullable=False),
        sa.Column("turn", sa.Integer(), nullable=False),
        sa.Column("parent_id", sa.Uuid(), nullable=False),
        sa.Column("type", sa.Text(), nullable=False),
        sa.Column("hypothesis", sa.Text(), nullable=False),
        sa.Column("draft", JSONB(), nullable=False),
        sa.Column("config", JSONB(), nullable=False),
        sa.Column("fingerprint", sa.Text()),
        sa.Column("cost_usd", sa.Numeric(12, 6), nullable=False),
        sa.Column("gated_actions", ARRAY(sa.Text()), nullable=False),
        sa.Column("repeats_id", sa.Uuid()),
        sa.Column("experiment_id", sa.Uuid()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_proposals"),
        sa.UniqueConstraint("run_id", "number", name="uq_proposals_number"),
        sa.UniqueConstraint("experiment_id", name="uq_proposals_experiment_id"),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], name="fk_proposals_run_id"),
        sa.ForeignKeyConstraint(["parent_id"], ["experiments.id"], name="fk_proposals_parent_id"),
        sa.ForeignKeyConstraint(["repeats_id"], ["proposals.id"], name="fk_proposals_repeats_id"),
        sa.ForeignKeyConstraint(
            ["experiment_id"], ["experiments.id"], name="fk_proposals_experiment_id"
        ),
        sa.CheckConstraint("number >= 1 AND round >= 1 AND turn >= 1", name="ck_proposals_counted"),
        sa.CheckConstraint("cost_usd >= 0", name="ck_proposals_cost_usd"),
        sa.CheckConstraint(
            "repeats_id IS NULL OR (fingerprint IS NOT NULL AND experiment_id IS NULL)",
            name="ck_proposals_refused",
        ),
    )
    op.execute(compact_view(NEW_TYPE))


def downgrade() -> None:
    op.execute(compact_view(OLD_TYPE))
    op.drop_table("proposals")
