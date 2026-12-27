"""Every approval gate and budget requests: what exactly is asked, its hash, and top-ups."""

import sqlalchemy as sa
from alembic import op

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None

NUMERIC = sa.Numeric(12, 6)
TIME = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.add_column("runs", sa.Column("top_up_usd", NUMERIC, server_default="0", nullable=False))
    op.create_check_constraint("ck_runs_top_up_usd", "runs", "top_up_usd >= 0")

    for name, kind in {
        "artifact_hash": sa.Text(),
        "what": sa.Text(),
        "why": sa.Text(),
        "usd": NUMERIC,
        "expires_at": TIME,
        "applied_at": TIME,
        "withdrawn_at": TIME,
    }.items():
        op.add_column("decisions", sa.Column(name, kind))
    # Until now the only gate was the test set, whose subject is the package's image ID: its hash.
    op.execute(
        "UPDATE decisions SET artifact_hash = subject, what = 'open the sealed test set and score "
        "model package ' || subject || ' on it, once'"
    )
    op.alter_column("decisions", "artifact_hash", nullable=False)
    op.alter_column("decisions", "what", nullable=False)

    op.drop_constraint("ck_decisions_gate", "decisions")
    op.create_check_constraint(
        "ck_decisions_gate",
        "decisions",
        "gate IN ('open_test_set', 'full_gpu_run', 'drop_column', 'change_split', 'raise_budget')",
    )
    op.drop_constraint("ck_decisions_verdict", "decisions")
    op.create_check_constraint(
        "ck_decisions_verdict", "decisions", "verdict IN ('approved', 'rejected', 'expired')"
    )
    op.create_check_constraint(
        "ck_decisions_budget",
        "decisions",
        "num_nonnulls(usd, expires_at) = CASE WHEN gate = 'raise_budget' THEN 2 ELSE 0 END "
        "AND (usd IS NULL OR usd > 0)",
    )
    op.create_check_constraint(
        "ck_decisions_applied",
        "decisions",
        "applied_at IS NULL OR (gate = 'raise_budget' AND withdrawn_at IS NULL "
        "AND verdict IS NOT DISTINCT FROM 'approved')",
    )
    op.drop_index("uq_decisions_one_waiting", "decisions")
    op.create_index(
        "uq_decisions_one_waiting",
        "decisions",
        ["run_id", "gate", "subject"],
        unique=True,
        postgresql_where=sa.text("verdict IS NULL AND withdrawn_at IS NULL"),
    )
    op.create_index(
        "uq_decisions_one_budget_request",
        "decisions",
        ["run_id"],
        unique=True,
        postgresql_where=sa.text("gate = 'raise_budget'"),
    )


def downgrade() -> None:
    # The old schema has no place for the other gates, or for a request that was withdrawn.
    op.execute("DELETE FROM decisions WHERE gate <> 'open_test_set' OR withdrawn_at IS NOT NULL")
    op.drop_index("uq_decisions_one_budget_request", "decisions")
    op.drop_index("uq_decisions_one_waiting", "decisions")
    op.create_index(
        "uq_decisions_one_waiting",
        "decisions",
        ["run_id"],
        unique=True,
        postgresql_where=sa.text("verdict IS NULL"),
    )
    for name in ("applied", "budget", "verdict", "gate"):
        op.drop_constraint(f"ck_decisions_{name}", "decisions")
    op.create_check_constraint(
        "ck_decisions_verdict", "decisions", "verdict IN ('approved', 'rejected')"
    )
    op.create_check_constraint("ck_decisions_gate", "decisions", "gate IN ('open_test_set')")
    for name in (
        "withdrawn_at", "applied_at", "expires_at", "usd", "why", "what", "artifact_hash",
    ):  # fmt: skip
        op.drop_column("decisions", name)
    op.drop_constraint("ck_runs_top_up_usd", "runs")
    op.drop_column("runs", "top_up_usd")
