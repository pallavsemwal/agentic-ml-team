"""The base for errors the user can act on."""


class MlteamError(Exception):
    """Reported by the CLI as a message, without a traceback."""


NO_POSTGRES = (
    "cannot connect to Postgres. Check MLTEAM_DATABASE_URL, "
    "and start Postgres: its Windows service, or docker compose up -d --wait"
)
OLD_SCHEMA = "the database schema is out of date. Update it with: uv run alembic upgrade head"
