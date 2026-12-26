"""What kind of explanation competes with each recorded proposal.

Nobody said it for the proposals recorded before. They get "leak", the only kind that counts as
still open, because each of them counted as open until now.
"""

from alembic import op

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""UPDATE proposals SET draft = draft || '{"explanation_kind": "leak"}'""")


def downgrade() -> None:
    op.execute("UPDATE proposals SET draft = draft - 'explanation_kind'")
