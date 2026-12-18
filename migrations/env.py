"""Alembic environment. The database URL comes from the application settings."""

from alembic import context
from alembic.util import CommandError

from agentic_ml_team.config import ConfigError, load_settings
from agentic_ml_team.store import Base, connect

try:
    url = load_settings().database_url.get_secret_value()
except ConfigError as error:
    raise CommandError(str(error)) from error

if context.is_offline_mode():
    context.configure(url=url, target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    with connect(url).connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
