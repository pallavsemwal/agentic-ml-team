"""Settings, read from the environment and from ``.env`` in the current folder."""

from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict, SettingsError

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.models import Price, parse_model
from agentic_ml_team.spec import Preset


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
    # Without one, results are not copied to MLflow; Postgres has the record either way.
    mlflow_url: str | None = None

    # Split manifests and scoring files. Never made available to agents.
    evaluation_dir: Path = Path("evaluation")

    # Cross-validation over the development rows (every row outside the sealed test set), from
    # D-002. Fixed when data is frozen. With a group column, rows that share its value stay in
    # one fold; without one, folds are plain k-fold.
    n_folds: int = Field(default=5, ge=2)
    n_seeds: int = Field(default=5, ge=1)
    group_column: str | None = None

    # What runs jobs and model packages. `local` has no sandbox: for development only (ADR 0011).
    worker_backend: Literal["docker", "local"] = "docker"

    # Limits for each job a worker runs. The local backend enforces only the time limit.
    worker_memory_mb: int = Field(default=2048, ge=16)
    worker_cpus: float = Field(default=2, gt=0)
    worker_timeout_s: int = Field(default=1800, ge=1)

    # Most bytes in a hand-built package (`mlteam run --package`). A sanity limit: the files reach
    # the run's job in a mounted folder, not on its command line.
    hand_built_max_bytes: int = Field(default=10_000_000, ge=1)

    # The agents' baseline: a model trained by AutoGluon, or one constant prediction, which needs
    # no training and is the score to beat. The baseline builder picks a preset from these (in
    # .env, separated by commas) and a time limit up to this one. Other values make a new run.
    baseline: Literal["autogluon", "constant"] = "autogluon"
    baseline_presets: Annotated[tuple[Preset, ...], NoDecode] = Field(
        default=("medium_quality",), min_length=1
    )
    baseline_time_limit_s: int = Field(default=120, ge=1)

    # Spend caps, from ADR 0007. A run's budget can lower the run cap but not raise it.
    run_cap_usd: Decimal = Field(default=Decimal(10), gt=0)
    month_cap_usd: Decimal = Field(default=Decimal(150), gt=0)

    # What an hour of compute costs on each worker backend.
    docker_usd_per_hour: Decimal = Field(default=Decimal(0), ge=0)

    # Claude. Without a key, the sign-in from `ant auth login` is used.
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    # The model for each node, as provider:model (ADR 0010); defaults from ADR 0008.
    detect_model: str = "claude-sonnet-5-5"
    baseline_model: str = "claude-sonnet-5-5"
    # Prices by model name, as JSON. They add to the built-in ones, or replace them.
    model_prices: dict[str, Price] = {}

    @field_validator("baseline_presets", mode="before")
    @classmethod
    def _split_presets(cls, value: object) -> object:
        if isinstance(value, str):
            return tuple(name.strip() for name in value.split(",") if name.strip())
        return value

    @field_validator("model_prices")
    @classmethod
    def _names_are_models(cls, prices: dict[str, Price]) -> dict[str, Price]:
        for name in prices:
            parse_model(name)
        return prices


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as error:
        found = (f"MLTEAM_{e['loc'][0]}".upper() for e in error.errors())
        names = ", ".join(dict.fromkeys(found))
        raise ConfigError(
            f"missing or invalid setting: {names}. Set it in .env; .env.example shows how"
        ) from None
    except SettingsError:
        # The only setting read as JSON.
        raise ConfigError(
            "MLTEAM_MODEL_PRICES is not valid JSON. Fix it in .env; .env.example shows how"
        ) from None
