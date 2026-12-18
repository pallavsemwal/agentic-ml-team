"""Alembic environment. The database URL comes from the application settings."""

from alembic import context

from agentic_ml_team.config import database_url
from agentic_ml_team.store import Base, connect

if context.is_offline_mode():
    context.configure(url=database_url(), target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    with connect(database_url()).connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
