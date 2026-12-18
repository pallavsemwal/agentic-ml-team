"""Settings, read from the environment and from ``.env`` in the current folder."""

from pathlib import Path

from pydantic import SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(Exception):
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


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as error:
        names = ", ".join(f"MLTEAM_{e['loc'][0]}".upper() for e in error.errors())
        raise ConfigError(
            f"missing or invalid setting: {names}. "
            "Copy .env.example to .env and fill it in, or set it in the environment"
        ) from None
