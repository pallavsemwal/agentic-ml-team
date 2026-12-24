"""Settings, read from the environment and from ``.env`` in the current folder."""

from decimal import Decimal
from pathlib import Path

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from agentic_ml_team.errors import MlteamError


class ConfigError(MlteamError):
    """Settings are missing or invalid."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MLTEAM_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # No default: it holds a password. SecretStr keeps it out of logs and error messages.
    database_url: SecretStr
    runs_dir: Path = Path("runs")
    mlflow_url: str

    # Split manifests and scoring files. Never made available to agents.
    evaluation_dir: Path = Path("evaluation")

    # Cross-validation over the development rows (every row outside the sealed test set), from
    # D-002. Fixed when data is frozen. With a group column, rows that share its value stay in
    # one fold; without one, folds are plain k-fold.
    n_folds: int = Field(default=5, ge=2)
    n_seeds: int = Field(default=5, ge=1)
    group_column: str | None = None

    # Limits for each job a worker runs.
    worker_memory_mb: int = Field(default=2048, ge=16)
    worker_cpus: float = Field(default=2, gt=0)
    worker_timeout_s: int = Field(default=1800, ge=1)

    # Most bytes a hand-built package (`mlteam run --package`) may add to the command line that
    # starts its job, base64 included. Windows refuses command lines over 32,767 characters, and
    # the rest of the docker command needs room too.
    hand_built_max_bytes: int = Field(default=16384, ge=1, le=24576)

    # Spend caps, from ADR 0007. A run's budget can lower the run cap but not raise it.
    run_cap_usd: Decimal = Field(default=Decimal(10), gt=0)
    month_cap_usd: Decimal = Field(default=Decimal(150), gt=0)

    # What an hour of compute costs on each worker backend.
    docker_usd_per_hour: Decimal = Field(default=Decimal(0), ge=0)

    # Claude. Without a key, the sign-in from `ant auth login` is used.
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    # The model for each node; defaults from ADR 0008.
    detect_model: str = "claude-sonnet-5-5"
    baseline_model: str = "claude-sonnet-5-5"


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as error:
        names = ", ".join(f"MLTEAM_{e['loc'][0]}".upper() for e in error.errors())
        raise ConfigError(
            f"missing or invalid setting: {names}. Set it in .env; .env.example shows how"
        ) from None
