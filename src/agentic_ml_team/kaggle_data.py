"""Kaggle data: download a competition's files and record their version.

This runs on the operator side only. The Kaggle key is the operator's: it is read from the
environment, ``.env`` or ``kaggle.json``, sent only to Kaggle, and never printed, logged or
recorded. Agents, sandboxes and jobs never see it (planning decision D-006).

Kaggle refuses a competition's files until its rules are accepted on the website. Accepting them
is the user's step, so a refusal stops the fetch and says so.
"""

import json
import re
import shutil
import tempfile
import zipfile
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import httpx
from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.run_key import hash_data, hash_file, record_file

_COMPETITION = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_CHUNK = 1 << 20
_TOKEN_PREFIX = "KGAT_"


class KaggleError(MlteamError):
    """A competition's data could not be fetched."""


class KaggleSettings(BaseSettings):
    """Only what fetching needs, so it works without Postgres or MLflow settings."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore"
    )

    # Kaggle has two kinds of credential: an API token (it starts with KGAT_), sent as a bearer
    # token, and the older username and key, sent with basic authentication.
    api_token: SecretStr | None = Field(default=None, validation_alias="KAGGLE_API_TOKEN")
    username: str | None = Field(default=None, validation_alias="KAGGLE_USERNAME")
    key: SecretStr | None = Field(default=None, validation_alias="KAGGLE_KEY")
    # Where kaggle.json and access_token are; Kaggle's own default is ~/.kaggle.
    config_dir: Path | None = Field(default=None, validation_alias="KAGGLE_CONFIG_DIR")
    data_dir: Path = Field(default=Path("data"), validation_alias="MLTEAM_DATA_DIR")
    kaggle_url: str = Field(
        default="https://www.kaggle.com/api/v1", validation_alias="MLTEAM_KAGGLE_URL"
    )
    kaggle_timeout_s: float = Field(default=300, gt=0, validation_alias="MLTEAM_KAGGLE_TIMEOUT_S")


@dataclass(frozen=True)
class Fetched:
    folder: Path
    version: str
    files: dict[str, str]
    previous: str | None  # The version that was there before, if any.
    source: str = "Kaggle"
    restored: list[str] = field(default_factory=list)  # Managed files that were missing.
    replaced: list[str] = field(default_factory=list)  # Local changes overwritten, if allowed.
    removed: list[str] = field(default_factory=list)  # Managed files the source dropped.
    kept: list[str] = field(default_factory=list)  # Files added locally, left alone.


@dataclass(frozen=True)
class _Record:
    version: str
    files: dict[str, str]  # The files mlteam manages, with their hashes.


def load_kaggle_settings() -> KaggleSettings:
    try:
        return KaggleSettings()
    except ValidationError as error:
        names = ", ".join(str(e["loc"][0]) for e in error.errors())
        raise KaggleError(f"invalid setting: {names}") from None


def fetch(settings: KaggleSettings, competition: str, overwrite: bool = False) -> Fetched:
    """Download a competition's files into ``<data_dir>/<competition>`` and record the version."""
    if not _COMPETITION.match(competition):
        raise KaggleError(
            f"{competition!r} is not a competition name; use the name in its Kaggle URL, "
            "such as titanic"
        )
    auth = _credentials(settings)

    def unpack(to: Path) -> None:
        archive = to.with_name("download.zip")
        _download(settings, competition, auth, archive)
        _unzip(archive, to)

    about = {"competition": competition}
    return store_files(settings.data_dir, competition, "Kaggle", about, unpack, overwrite)


def store_files(
    data_dir: Path,
    name: str,
    source: str,
    about: dict[str, str],
    unpack: Callable[[Path], None],
    overwrite: bool,
) -> Fetched:
    """Put the files ``unpack`` downloads in ``<data_dir>/<name>`` and record their version.

    ``unpack`` creates the folder it is given. Only files an earlier fetch recorded are managed.
    Files added locally are left alone. A managed file changed locally, or a local file in the
    way of a new one, stops the fetch unless ``overwrite`` is set.
    """
    data_dir = data_dir.resolve()
    folder, record_path = data_dir / name, record_file(data_dir / name)
    previous = _read_record(folder, record_path)
    managed = previous.files if previous else {}
    changed = sorted(
        n
        for n, digest in managed.items()
        if (folder / n).is_file() and hash_file(folder / n) != digest
    )
    if changed and not overwrite:
        raise KaggleError(_in_the_way("changed since the last fetch", changed, source))

    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir, prefix=f".{name}-") as scratch:
        unpacked = Path(scratch) / "files"
        unpack(unpacked)
        files = {
            p.relative_to(unpacked).as_posix(): hash_file(p)
            for p in sorted(unpacked.rglob("*"))
            if p.is_file()
        }
        if not files:
            raise KaggleError(f"{source} sent no files for {name}")
        clashes = sorted(n for n in files if n not in managed and (folder / n).exists())
        if clashes and not overwrite:
            raise KaggleError(_in_the_way("not fetched by mlteam", clashes, source))

        restored = sorted(n for n in files if n in managed and not (folder / n).exists())
        for n, digest in files.items():
            target = folder / n
            if not (target.is_file() and hash_file(target) == digest):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(unpacked / n, target)
        removed = sorted(n for n in managed if n not in files and (folder / n).is_file())
        for n in removed:
            (folder / n).unlink()
        version = hash_data(unpacked)

    kept = sorted(
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p.relative_to(folder).as_posix() not in files
    )
    record_path.write_text(
        json.dumps(
            about
            | {
                "version": version,
                "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "files": files,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return Fetched(
        folder,
        version,
        files,
        previous.version if previous else None,
        source,
        restored=restored,
        replaced=sorted(set(changed + clashes)),
        removed=removed,
        kept=kept,
    )


def _in_the_way(why: str, names: list[str], source: str) -> str:
    return (
        f"these local files are {why}: {', '.join(names)}. Nothing was changed. Move them "
        f"away, or run again with --overwrite to replace them with {source}'s"
    )


class _Bearer(httpx.Auth):
    def __init__(self, token: SecretStr) -> None:
        self._token = token

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        request.headers["Authorization"] = f"Bearer {self._token.get_secret_value()}"
        yield request


def _auth(key: SecretStr, username: str | None) -> httpx.Auth | None:
    if key.get_secret_value().startswith(_TOKEN_PREFIX):
        return _Bearer(key)
    if username:
        return httpx.BasicAuth(username, key.get_secret_value())
    return None


def _credentials(settings: KaggleSettings) -> httpx.Auth:
    """The first credential found: the environment or .env, then the files in ~/.kaggle."""
    if settings.api_token:
        return _Bearer(settings.api_token)
    if settings.key and (found := _auth(settings.key, settings.username)):
        return found
    folder = settings.config_dir or Path.home() / ".kaggle"
    token = folder / "access_token"
    if token.is_file() and (text := token.read_text(encoding="utf-8").strip()):
        return _Bearer(SecretStr(text))
    config = folder / "kaggle.json"
    if config.is_file():
        try:
            saved = json.loads(config.read_text(encoding="utf-8"))
            found = _auth(SecretStr(str(saved["key"])), saved.get("username"))
        except (ValueError, KeyError, TypeError, AttributeError):
            found = None
        if found is None:
            raise KaggleError(f"{config} must hold a username and a key, or an API token")
        return found
    raise KaggleError(
        "no Kaggle credentials. Set KAGGLE_API_TOKEN (an API token from your Kaggle settings), "
        "or KAGGLE_USERNAME and KAGGLE_KEY, in .env; or put access_token or kaggle.json in "
        f"{folder}"
    )


def _read_record(folder: Path, record: Path) -> _Record | None:
    if record.is_file():
        try:
            saved = json.loads(record.read_text(encoding="utf-8"))
            files = {str(k): str(v) for k, v in saved["files"].items()}
            return _Record(str(saved["version"]), files)
        except (ValueError, KeyError, TypeError, AttributeError):
            raise KaggleError(f"{record} is not a fetch record; move it away and retry") from None
    if folder.exists():
        raise KaggleError(
            f"{folder} exists but was not fetched by mlteam, so it is left alone. "
            "Move it away and retry"
        )
    return None


def _download(settings: KaggleSettings, competition: str, auth: httpx.Auth, to: Path) -> None:
    url = f"{settings.kaggle_url.rstrip('/')}/competitions/data/download-all/{competition}"
    # httpx drops the credentials if Kaggle redirects to another host, such as its file storage.
    try:
        with (
            httpx.Client(follow_redirects=True, timeout=settings.kaggle_timeout_s) as client,
            client.stream("GET", url, auth=auth) as response,
        ):
            _check(response, competition)
            with to.open("wb") as file:
                for chunk in response.iter_bytes(_CHUNK):
                    file.write(chunk)
    except httpx.HTTPError as error:
        raise KaggleError(f"could not download from Kaggle: {type(error).__name__}") from None


def _check(response: httpx.Response, competition: str) -> None:
    if response.is_success:
        return
    page = f"https://www.kaggle.com/competitions/{competition}"
    if response.status_code == 401:
        raise KaggleError(
            "Kaggle refused the credentials. Check KAGGLE_API_TOKEN, or KAGGLE_USERNAME and "
            "KAGGLE_KEY, or the files in ~/.kaggle"
        )
    if response.status_code == 403:
        raise KaggleError(
            f"Kaggle refused the download. Accept the competition's rules while signed in at "
            f"{page}/rules, then run this again"
        )
    if response.status_code == 404:
        raise KaggleError(f"Kaggle has no competition named {competition}: see {page}")
    raise KaggleError(f"Kaggle answered {response.status_code} {response.reason_phrase}")


def _unzip(archive: Path, to: Path) -> None:
    try:
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                name = PurePosixPath(member.filename)
                if name.is_absolute() or ".." in name.parts or ":" in member.filename:
                    raise KaggleError(f"Kaggle's archive has an unsafe path: {member.filename}")
            to.mkdir()
            zipped.extractall(to)
    except zipfile.BadZipFile:
        raise KaggleError("Kaggle's download is not a valid zip archive") from None
