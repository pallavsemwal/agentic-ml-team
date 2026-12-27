"""Which round a step ran in, which step made an LLM call, and what the model reasoned."""

import sqlalchemy as sa
from alembic import op

revision = "0017"
down_revision = "0016"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Null for older rows, for which the debug page works both out from the times.
    op.add_column("steps", sa.Column("round", sa.Integer()))
    op.add_column("llm_calls", sa.Column("step_id", sa.Uuid()))
    op.add_column("llm_calls", sa.Column("reasoning", sa.Text()))
    op.create_foreign_key("fk_llm_calls_step_id", "llm_calls", "steps", ["step_id"], ["id"])


def downgrade() -> None:
    op.drop_constraint("fk_llm_calls_step_id", "llm_calls")
    op.drop_column("llm_calls", "reasoning")
    op.drop_column("llm_calls", "step_id")
    op.drop_column("steps", "round")
