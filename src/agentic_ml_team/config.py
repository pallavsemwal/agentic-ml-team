"""Settings, read from the environment and from ``.env`` in the current folder."""

from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, ValidationError, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict, SettingsError

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.models import Price, parse_model
from agentic_ml_team.spec import Preset

# How much worse a guard metric may get.
Limit = Annotated[float, Field(ge=0, allow_inf_nan=False)]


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
    # How many of the frozen seeds a run uses, from the first. Fixed when its cross-validation
    # starts. By default all of them, as `threshold_min_seeds` says.
    cv_seeds: int = Field(default=5, ge=1)

    # When a campaign of proposals ends (`policy`; ADR 0007). A repeat or near-repeat of
    # an earlier proposal is refused, which does not use up one of `max_proposals`.
    max_proposals: int = Field(default=10, ge=1)
    no_progress_limit: int = Field(default=5, ge=1)
    max_refusals_in_a_row: int = Field(default=3, ge=1)
    max_refusals: int = Field(default=10, ge=1)

    # Whether a proposal becomes the champion (`acceptance`; ADR 0007). `family_alpha` is the
    # campaign's chance of accepting a change that is only noise. `min_gain`, in units of the
    # primary metric, and a hard limit for each guard come from the dataset's measured seed noise
    # (`thresholds`): `threshold_multiplier` times that noise, and at least `threshold_floor`.
    # Fewer than `threshold_min_seeds` seeds measure nothing. Setting them here overrides that.
    # `primary_metric` and `guard_metrics` are names of plugins (`metrics.PLUGINS`).
    accept_policy: str = "statistical"
    primary_metric: str = "log_loss"
    screen_seeds: int = Field(default=1, ge=1)
    family_alpha: float = Field(default=0.05, gt=0, lt=1)
    min_gain: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    guard_metrics: Annotated[tuple[str, ...], NoDecode] = Field(default=("accuracy",), max_length=3)
    guard_t: float = Field(default=1.645, gt=0, allow_inf_nan=False)
    guard_hard_limits: Annotated[dict[str, Limit], NoDecode] = {}
    threshold_multiplier: float = Field(default=3, gt=0, allow_inf_nan=False)
    threshold_floor: float = Field(default=0.0005, ge=0, allow_inf_nan=False)
    threshold_min_seeds: int = Field(default=5, ge=2)

    # A campaign on a retrieval run (`acceptance.Exploration`; ADR 0007): whether proposals are
    # tries, which only a nomination brings before the acceptance rule. A try is flagged against
    # `explore_margin`, in units of the primary metric, and dropped if it is worse by more than
    # that. Unset, it is the smallest gain, which comes from the measured noise.
    explore: bool = True
    explore_margin: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    # The most entries `mlteam notebook search` shows.
    notebook_limit: int = Field(default=50, ge=1)
    # The dashboard (`ui`): how often a page asks again while something runs and while nothing does,
    # how much of a log it shows, how much of one that is still being written, and after how long
    # without a sign of life a command that it started counts as lost.
    ui_refresh_s: float = Field(default=3, ge=1, allow_inf_nan=False)
    ui_idle_refresh_s: float = Field(default=20, ge=1, allow_inf_nan=False)
    ui_log_chars: int = Field(default=100_000, ge=1)
    ui_live_log_chars: int = Field(default=8_000, ge=1)
    ui_lost_after_s: float = Field(default=60, ge=5, allow_inf_nan=False)

    # What a campaign learns from (`digest`; ADR 0008): the notebook of its dataset, with every
    # earlier campaign on the same data, or only that of its own run. Fixed when it begins.
    notebook_scope: Literal["dataset", "run"] = "dataset"
    # The most that the digest of a dataset's notebook may take of a prompt, and of each try's code.
    digest_characters: int = Field(default=30_000, ge=2_000)
    digest_code_lines: int = Field(default=20, ge=0)
    # The same for the recipe card of the model's family (`recipe`).
    recipe_characters: int = Field(default=8_000, ge=500)
    # How similar two changes in words are at least, from 0 to 1, for the lead to be told that a
    # proposal is close to an earlier one (`near_repeats`). It was checked against the recorded
    # FiQA proposals.
    duplicate_similarity: float = Field(default=0.36, gt=0, le=1)
    # How large a part of the development queries makes up each slice that the proposer gets, such
    # as the longest (`slices`).
    slice_share: float = Field(default=0.25, gt=0, le=0.5)
    # Why a try lost (`reflection`). A gain within `reflect_noise` standard errors of the score is
    # not ruled out, so the loss is then put down to measurement. `reflect_diff_characters` is the
    # most of the code's diff that the diagnostician reads.
    reflect_noise: float = Field(default=2.0, ge=0, allow_inf_nan=False)
    reflect_diff_characters: int = Field(default=12_000, ge=0)
    # Where the champion fails (`diagnostics`), measured on `primary_metric`. Groups of fewer rows
    # than `diagnose_min_rows` are never reported; 10 is the floor. `diagnose_alpha` is the chance
    # of any finding when there is only noise. A number with more values than `diagnose_max_values`
    # is cut into `diagnose_bins` ranges. `diagnose_combine` is how many features a slice may
    # combine. Pairs are left out if they would take more than `diagnose_max_tests` tests. Of two
    # findings of one kind, the weaker is left out if they share more than `diagnose_max_overlap`
    # of the smaller one's rows.
    diagnose_min_rows: int = Field(default=30, ge=10)
    diagnose_alpha: float = Field(default=0.05, gt=0, lt=1)
    diagnose_bins: int = Field(default=4, ge=2)
    diagnose_max_values: int = Field(default=10, ge=2)
    diagnose_combine: int = Field(default=2, ge=1, le=2)
    diagnose_max_tests: int = Field(default=20_000, ge=1)
    diagnose_max_overlap: float = Field(default=0.5, ge=0, le=1)
    diagnose_max_findings: int = Field(default=5, ge=1)

    # The leakage audit (`audit`), before the first round. A column is flagged if it reaches this
    # part of the baseline's gain over a constant prediction all by itself. 1: as good as the
    # baseline.
    audit_solo_share: float = Field(default=0.8, gt=0, allow_inf_nan=False)

    # How many proposals the proposer (`proposer`) hands back at a time.
    propose_min: int = Field(default=2, ge=1)
    propose_max: int = Field(default=3, ge=1, validate_default=True)
    # `mlteam replay-proposer` asks for `replay_ideas` with each kind of context, at most
    # `replay_ideas_per_call` at a time, and stops before a call that could take it over its own
    # spend limit. It costs money, and is on no run's books.
    replay_ideas: int = Field(default=20, ge=1)
    replay_ideas_per_call: int = Field(default=5, ge=1)
    replay_cap_usd: Decimal = Field(default=Decimal(3), gt=0)

    # The ML engineer (`engineer`) tries a candidate's code on about `build_rows` training rows,
    # with AutoGluon limited to `build_time_limit_s` and the whole job to `build_timeout_s`. Code
    # that fails there goes back to the agent, at most `build_repairs` times.
    build_rows: int = Field(default=200, ge=20)
    build_time_limit_s: int = Field(default=20, ge=1)
    build_timeout_s: int = Field(default=300, ge=1)
    build_repairs: int = Field(default=3, ge=0)

    # What runs jobs and model packages. `local` has no sandbox: for development only (ADR 0011).
    worker_backend: Literal["docker", "local"] = "docker"
    # Where the training jobs of a retrieval run get their GPU: `local` is this machine. Another one
    # makes a new run, as scores from two kinds of GPU are not compared (ADR 0014).
    gpu_backend: Literal["local", "modal"] = "local"
    modal_gpu: Literal["L4", "A10"] = "L4"
    modal_token_id: SecretStr | None = Field(default=None, validation_alias="MODAL_TOKEN_ID")
    modal_token_secret: SecretStr | None = Field(
        default=None, validation_alias="MODAL_TOKEN_SECRET"
    )

    # The baseline fine-tune of a retrieval run (`neural`), and what each of its jobs with the GPU
    # may use. The time limit is for the training script of one fit. Another one makes a new run.
    neural_time_limit_s: int = Field(default=900, ge=1)
    neural_memory_mb: int = Field(default=3072, ge=1024)
    neural_cpus: float = Field(default=4, gt=0)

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
    # How long a run's one request for more budget waits. No answer by then counts as a no.
    budget_request_expiry_h: float = Field(default=24, gt=0, allow_inf_nan=False)

    # GPU time has a cap in hours too, for each run, as this machine's costs no money: the campaign
    # pauses once they are used, and goes on if this is raised. One job may hold the GPU for at most
    # `gpu_fit_limit_s`, or `worker_timeout_s` if that is shorter.
    gpu_cap_h: float = Field(default=6, gt=0, allow_inf_nan=False)
    gpu_fit_limit_s: int = Field(default=1800, ge=1)

    # What an hour of compute costs on each worker backend.
    docker_usd_per_hour: Decimal = Field(default=Decimal(0), ge=0)

    # Claude. Without a key, the sign-in from `ant auth login` is used.
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    # The model for each node, as provider:model (ADR 0010); defaults from ADR 0008.
    detect_model: str = "claude-sonnet-5-5"
    baseline_model: str = "claude-sonnet-5-5"
    lead_model: str = "claude-sonnet-5-5"
    diagnose_model: str = "claude-sonnet-5-5"
    propose_model: str = "claude-sonnet-5-5"
    critique_model: str = "claude-sonnet-5-5"
    engineer_model: str = "claude-sonnet-5-5"
    # The leakage auditor's. Unset: the critic's, which looks for leaks too.
    audit_model: str | None = None
    # The diff check's, which looks for changes outside the idea. Unset: the critic's.
    diff_check_model: str | None = None
    # A single source interpretation per implementation. Defaults to the engineer's model.
    manifest_model: str | None = None
    # Prices by model name, as JSON. They add to the built-in ones, or replace them.
    model_prices: dict[str, Price] = {}

    @field_validator("baseline_presets", "guard_metrics", mode="before")
    @classmethod
    def _split_names(cls, value: object) -> object:
        if isinstance(value, str):
            return tuple(name.strip() for name in value.split(",") if name.strip())
        return value

    @field_validator("guard_hard_limits", mode="before")
    @classmethod
    def _split_limits(cls, value: object) -> object:
        """Read ``accuracy=0.01,brier=0.005``."""
        if isinstance(value, str):
            pairs = [pair.partition("=") for pair in value.split(",") if pair.strip()]
            return {name.strip(): limit.strip() for name, _, limit in pairs}
        return value

    @field_validator("propose_max")
    @classmethod
    def _not_below_the_least(cls, value: int, info: ValidationInfo) -> int:
        if value < info.data.get("propose_min", 1):
            raise ValueError("must be at least propose_min")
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
