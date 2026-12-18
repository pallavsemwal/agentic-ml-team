"""Settings, read from the environment."""

import os
from pathlib import Path

# Matches compose.yaml.
DEFAULT_DATABASE_URL = "postgresql+psycopg://mlteam:mlteam@127.0.0.1:5433/mlteam"


def database_url() -> str:
    return os.environ.get("MLTEAM_DATABASE_URL", DEFAULT_DATABASE_URL)


def runs_dir() -> Path:
    return Path(os.environ.get("MLTEAM_RUNS_DIR", "runs")).resolve()
