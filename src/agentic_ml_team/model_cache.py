"""The model cache: pretrained weights that jobs start from, fetched by the operator.

Jobs have no network, so they get their weights from this folder, read-only, at ``/models``.

- Only the models listed here can be fetched, each at one revision and with the hash of every file.
- No checkpoint that was trained on FiQA's train split may be listed: its scores would count
  labels that a fold keeps from its own training (Pallav's decision, Dec 30, 2026).
"""

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.kaggle_data import Fetched, store_files

_HUB = "https://huggingface.co"
_TRIES = 20
_CHUNK = 1 << 20


class ModelCacheError(MlteamError):
    """A pretrained model is unknown, missing or could not be fetched."""


class ModelCacheSettings(BaseSettings):
    """Only what the cache needs, so it works without Postgres settings."""

    model_config = SettingsConfigDict(
        env_prefix="MLTEAM_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    models_dir: Path = Path("models")
    models_timeout_s: float = Field(default=60, gt=0)


@dataclass(frozen=True)
class PinnedModel:
    repository: str
    revision: str
    license: str
    files: dict[str, str]  # Each file's sha256.


BGE_SMALL: Final = "bge-small-en-v1.5"
MODELS = {
    BGE_SMALL: PinnedModel(
        repository="BAAI/bge-small-en-v1.5",
        revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        license="MIT",
        files={
            "1_Pooling/config.json": "d1caf60c96f5fba2157c0c26b76d80818fad6cf0b8eb5e73ec372ff9818eba5c",  # noqa: E501
            "config.json": "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750",
            "config_sentence_transformers.json": "940d5f50db195fa6e5e6a4f122c095f77880de259d74b14a65779ed48bdd7c56",  # noqa: E501
            "model.safetensors": "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
            "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
            "sentence_bert_config.json": "84e39fda68ccbff05bfa723ae9c0e70e23e2ec373b76e0f8c6e71af72a693cbf",  # noqa: E501
            "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",  # noqa: E501
            "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
            "tokenizer_config.json": "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",  # noqa: E501
            "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
        },
    ),
}


def load_model_settings() -> ModelCacheSettings:
    try:
        return ModelCacheSettings()
    except ValidationError as error:
        names = ", ".join(f"MLTEAM_{e['loc'][0]}".upper() for e in error.errors())
        raise ModelCacheError(f"invalid setting: {names}") from None


def fetch_model(
    models_dir: Path,
    name: str,
    *,
    timeout_s: float,
    overwrite: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> Fetched:
    """Download a listed model into ``<models_dir>/<name>`` and record its version."""
    model = _listed(name)

    def unpack(to: Path) -> None:
        with httpx.Client(follow_redirects=True, timeout=timeout_s, transport=transport) as client:
            for path, sha256 in model.files.items():
                target = to / path
                target.parent.mkdir(parents=True, exist_ok=True)
                url = f"{_HUB}/{model.repository}/resolve/{model.revision}/{path}"
                found = _download(client, url, target)
                if found != sha256:
                    raise ModelCacheError(
                        f"{path} of {name} is not the file mlteam knows: its sha256 is {found}, "
                        f"not {sha256}. Nothing was kept"
                    )

    about = {
        "model": name,
        "source": f"{_HUB}/{model.repository}",
        "revision": model.revision,
        "license": model.license,
    }
    return store_files(models_dir, name, "Hugging Face", about, unpack, overwrite)


def cached_model(models_dir: Path, name: str) -> Path:
    """The folder of a fetched model, after checking every file's hash."""
    model = _listed(name)
    folder = models_dir.resolve() / name
    for path, sha256 in model.files.items():
        file = folder / path
        if not file.is_file():
            raise ModelCacheError(
                f"the model cache has no complete {name}. Fetch it: mlteam models fetch {name}"
            )
        with file.open("rb") as content:
            if hashlib.file_digest(content, "sha256").hexdigest() != sha256:
                raise ModelCacheError(
                    f"{path} of {name} in the model cache has changed. Fetch it again: "
                    f"mlteam models fetch {name} --overwrite"
                )
    return folder


def _listed(name: str) -> PinnedModel:
    if name not in MODELS:
        raise ModelCacheError(f"{name!r} is not a model mlteam may use: {', '.join(MODELS)}")
    return MODELS[name]


def _download(client: httpx.Client, url: str, to: Path) -> str:
    """Save the file and return its sha256. A lost connection is tried again from the start."""
    for attempt in range(1, _TRIES + 1):
        digest = hashlib.sha256()
        try:
            with client.stream("GET", url) as response, to.open("wb") as file:
                if not response.is_success:
                    raise ModelCacheError(f"Hugging Face answered {response.status_code} for {url}")
                for chunk in response.iter_bytes(_CHUNK):
                    file.write(chunk)
                    digest.update(chunk)
            return digest.hexdigest()
        except httpx.TransportError as error:
            if attempt == _TRIES:
                raise ModelCacheError(
                    f"could not download from Hugging Face: {type(error).__name__}"
                ) from None
            time.sleep(min(attempt / 2, 5))
    raise AssertionError("unreachable")
