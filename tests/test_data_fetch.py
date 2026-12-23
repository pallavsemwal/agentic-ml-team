"""``mlteam data fetch``: Kaggle data, downloaded through a stand-in for Kaggle's API.

Tests never call Kaggle. They also run in an empty folder, so the real ``.env`` and its key are
never read.
"""

import base64
import io
import json
import threading
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from agentic_ml_team.cli import app
from agentic_ml_team.run_key import hash_data, hash_file

USER, KEY = "pallav-test", "kaggle-secret-key-0123456789"
TOKEN = "KGAT_test-token-abcdef0123456789"
TITANIC = {"train.csv": b"PassengerId,Survived\n1,0\n2,1\n", "test.csv": b"PassengerId\n3\n"}


def archive(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        for name, content in files.items():
            zipped.writestr(name, content)
    return buffer.getvalue()


@dataclass
class FakeKaggle:
    """Answers like Kaggle's download endpoint, and records every request it gets."""

    url: str = ""
    storage_url: str = ""  # The same server under another host name, like Kaggle's storage.
    files: dict[str, bytes] = field(default_factory=lambda: dict(TITANIC))
    status: int = 200
    redirect: bool = False
    body: bytes | None = None
    requests: list[tuple[str, str, dict[str, str]]] = field(default_factory=list)


@pytest.fixture
def kaggle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeKaggle]:
    fake = FakeKaggle()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            fake.requests.append((self.headers["Host"], self.path, dict(self.headers)))
            if self.path.startswith("/storage/"):
                self._send(200, fake.body if fake.body is not None else archive(fake.files))
                return
            basic = "Basic " + base64.b64encode(f"{USER}:{KEY}".encode()).decode()
            if self.headers.get("Authorization") not in (basic, f"Bearer {TOKEN}"):
                self._send(401, b'{"code":401,"message":"Unauthenticated"}')
            elif fake.status != 200:
                self._send(fake.status, b'{"code":403,"message":"You must accept the rules"}')
            elif fake.redirect:
                self.send_response(302)
                self.send_header("Location", f"{fake.storage_url}/storage/download.zip")
                self.end_headers()
            else:
                self._send(200, fake.body if fake.body is not None else archive(fake.files))

        def _send(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    fake.url, fake.storage_url = f"http://127.0.0.1:{port}/api/v1", f"http://localhost:{port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()

    # An empty folder: no .env here, and no kaggle.json unless a test writes one.
    monkeypatch.chdir(tmp_path)
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "MLTEAM_DATA_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "kaggle-config"))
    monkeypatch.setenv("MLTEAM_KAGGLE_URL", fake.url)
    yield fake
    server.shutdown()


@pytest.fixture
def credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAGGLE_USERNAME", USER)
    monkeypatch.setenv("KAGGLE_KEY", KEY)


def fetch(competition: str = "titanic", *options: str) -> Result:
    result = CliRunner().invoke(app, ["data", "fetch", competition, *options])
    # Whatever happened, no credential is in anything the command printed.
    assert KEY not in result.output
    assert TOKEN not in result.output
    return result


def record(tmp_path: Path) -> dict[str, object]:
    found: dict[str, object] = json.loads((tmp_path / "data" / "titanic.mlteam.json").read_text())
    return found


def test_fetch_downloads_the_files_and_records_their_version(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None
) -> None:
    result = fetch()

    assert result.exit_code == 0, result.output
    folder = tmp_path / "data" / "titanic"
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == TITANIC
    version = hash_data(folder)
    assert f"Version: {version[:12]}" in result.output
    saved = record(tmp_path)
    assert saved["competition"] == "titanic"
    assert saved["version"] == version
    # Each file's hash is the one `mlteam run --data <file>` uses for its run key.
    assert saved["files"] == {name: hash_file(folder / name) for name in TITANIC}
    assert [path for _, path, _ in kaggle.requests] == [
        "/api/v1/competitions/data/download-all/titanic"
    ]
    # Nothing in the data folder or the record holds the key.
    for path in (tmp_path / "data").rglob("*"):
        if path.is_file():
            assert KEY.encode() not in path.read_bytes()


def test_fetching_again_reports_the_same_version(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None
) -> None:
    first = fetch()
    version = record(tmp_path)["version"]
    assert isinstance(version, str)

    again = fetch()

    assert again.exit_code == 0, again.output
    assert f"Version: {version[:12]} (unchanged)" in again.output
    assert record(tmp_path)["version"] == version
    assert first.exit_code == 0


def test_changed_files_get_a_new_version(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None
) -> None:
    fetch()
    old = record(tmp_path)["version"]
    assert isinstance(old, str)
    kaggle.files = {**TITANIC, "train.csv": b"PassengerId,Survived\n1,1\n"}

    result = fetch()

    assert result.exit_code == 0, result.output
    folder = tmp_path / "data" / "titanic"
    assert (folder / "train.csv").read_bytes() == b"PassengerId,Survived\n1,1\n"
    new = hash_data(folder)
    assert new != old
    assert record(tmp_path)["version"] == new
    assert f"changed from {old[:12]}" in result.output


def test_files_that_mlteam_did_not_fetch_are_left_alone(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None
) -> None:
    mine = tmp_path / "data" / "titanic" / "train.csv"
    mine.parent.mkdir(parents=True)
    mine.write_bytes(b"my own copy")

    result = fetch()

    assert result.exit_code == 1
    assert "was not fetched by mlteam" in result.output
    assert mine.read_bytes() == b"my own copy"
    assert kaggle.requests == []


def test_files_added_after_a_fetch_survive_a_changed_refresh(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None
) -> None:
    assert fetch().exit_code == 0
    folder = tmp_path / "data" / "titanic"
    (folder / "notes.md").write_bytes(b"my notes")
    (folder / "features").mkdir()
    (folder / "features" / "age.csv").write_bytes(b"PassengerId,Age\n1,22\n")
    kaggle.files = {**TITANIC, "train.csv": b"PassengerId,Survived\n1,1\n"}

    result = fetch()

    assert result.exit_code == 0, result.output
    assert (folder / "train.csv").read_bytes() == b"PassengerId,Survived\n1,1\n"
    assert (folder / "notes.md").read_bytes() == b"my notes"
    assert (folder / "features" / "age.csv").read_bytes() == b"PassengerId,Age\n1,22\n"
    assert "Kept local files: features/age.csv, notes.md" in result.output
    # The version and the record cover Kaggle's files only, never the added ones.
    saved = record(tmp_path)
    assert saved["files"] == {name: hash_file(folder / name) for name in kaggle.files}
    assert "changed from" in result.output


def test_files_added_after_a_fetch_survive_an_unchanged_refresh(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None
) -> None:
    assert fetch().exit_code == 0
    version = record(tmp_path)["version"]
    assert isinstance(version, str)
    notes = tmp_path / "data" / "titanic" / "notes.md"
    notes.write_bytes(b"my notes")

    result = fetch()

    assert result.exit_code == 0, result.output
    assert notes.read_bytes() == b"my notes"
    assert f"Version: {version[:12]} (unchanged)" in result.output
    assert record(tmp_path)["version"] == version


def test_a_missing_fetched_file_is_restored_and_not_called_unchanged(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None
) -> None:
    assert fetch().exit_code == 0
    version = record(tmp_path)["version"]
    assert isinstance(version, str)
    folder = tmp_path / "data" / "titanic"
    (folder / "test.csv").unlink()

    result = fetch()

    assert result.exit_code == 0, result.output
    assert (folder / "test.csv").read_bytes() == TITANIC["test.csv"]
    assert "Restored missing: test.csv" in result.output
    assert f"Version: {version[:12]} (unchanged)" not in result.output
    assert "local files repaired" in result.output
    assert record(tmp_path)["version"] == version


def test_a_locally_changed_fetched_file_stops_the_fetch(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None
) -> None:
    assert fetch().exit_code == 0
    before = (tmp_path / "data" / "titanic.mlteam.json").read_bytes()
    train = tmp_path / "data" / "titanic" / "train.csv"
    train.write_bytes(b"PassengerId,Survived\n1,1\n")
    requests = len(kaggle.requests)

    result = fetch()

    assert result.exit_code == 1
    assert "changed since the last fetch: train.csv" in result.output
    assert "--overwrite" in result.output
    assert train.read_bytes() == b"PassengerId,Survived\n1,1\n"
    assert (tmp_path / "data" / "titanic.mlteam.json").read_bytes() == before
    assert len(kaggle.requests) == requests  # Stopped before downloading anything.


def test_overwrite_replaces_a_locally_changed_fetched_file(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None
) -> None:
    assert fetch().exit_code == 0
    version = record(tmp_path)["version"]
    assert isinstance(version, str)
    folder = tmp_path / "data" / "titanic"
    (folder / "train.csv").write_bytes(b"edited")
    (folder / "notes.md").write_bytes(b"my notes")

    result = fetch("titanic", "--overwrite")

    assert result.exit_code == 0, result.output
    assert (folder / "train.csv").read_bytes() == TITANIC["train.csv"]
    assert (folder / "notes.md").read_bytes() == b"my notes"
    assert "Overwrote local changes to: train.csv" in result.output
    assert f"Version: {version[:12]} (unchanged)" not in result.output
    assert record(tmp_path)["version"] == version


def test_a_local_file_named_like_a_new_kaggle_file_stops_the_fetch(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None
) -> None:
    assert fetch().exit_code == 0
    before = (tmp_path / "data" / "titanic.mlteam.json").read_bytes()
    folder = tmp_path / "data" / "titanic"
    mine = folder / "extra.csv"
    mine.write_bytes(b"my own extra")
    kaggle.files = {**TITANIC, "extra.csv": b"kaggle extra", "train.csv": b"new train"}

    result = fetch()

    assert result.exit_code == 1
    assert "not fetched by mlteam: extra.csv" in result.output
    assert mine.read_bytes() == b"my own extra"
    assert (folder / "train.csv").read_bytes() == TITANIC["train.csv"]
    assert (tmp_path / "data" / "titanic.mlteam.json").read_bytes() == before

    forced = fetch("titanic", "--overwrite")

    assert forced.exit_code == 0, forced.output
    assert mine.read_bytes() == b"kaggle extra"
    assert (folder / "train.csv").read_bytes() == b"new train"
    assert "Overwrote local changes to: extra.csv" in forced.output


def test_a_file_dropped_by_kaggle_is_removed_but_local_files_are_kept(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None
) -> None:
    assert fetch().exit_code == 0
    folder = tmp_path / "data" / "titanic"
    (folder / "notes.md").write_bytes(b"my notes")
    kaggle.files = {"train.csv": TITANIC["train.csv"]}

    result = fetch()

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in folder.iterdir()) == ["notes.md", "train.csv"]
    assert "Removed, no longer on Kaggle: test.csv" in result.output
    assert record(tmp_path)["files"] == {"train.csv": hash_file(folder / "train.csv")}


def test_unaccepted_rules_stop_the_fetch_and_say_what_to_do(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None
) -> None:
    kaggle.status = 403

    result = fetch()

    assert result.exit_code == 1
    assert "Accept the competition's rules" in result.output
    assert "https://www.kaggle.com/competitions/titanic/rules" in result.output
    assert not (tmp_path / "data" / "titanic").exists()
    assert not (tmp_path / "data" / "titanic.mlteam.json").exists()
    assert len(kaggle.requests) == 1  # No retry, and no other way round.


def test_refused_credentials_are_reported_without_the_key(
    tmp_path: Path, kaggle: FakeKaggle, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KAGGLE_USERNAME", USER)
    monkeypatch.setenv("KAGGLE_KEY", KEY + "-wrong")

    result = CliRunner().invoke(app, ["data", "fetch", "titanic"])

    assert result.exit_code == 1
    assert "Kaggle refused the credentials" in result.output
    assert "-wrong" not in result.output


def test_missing_credentials_name_the_settings(tmp_path: Path, kaggle: FakeKaggle) -> None:
    result = fetch()

    assert result.exit_code == 1
    assert "KAGGLE_API_TOKEN" in result.output
    assert "KAGGLE_USERNAME and KAGGLE_KEY" in result.output
    assert "kaggle.json" in result.output
    assert kaggle.requests == []


def test_credentials_can_come_from_kaggle_json(tmp_path: Path, kaggle: FakeKaggle) -> None:
    config = tmp_path / "kaggle-config"
    config.mkdir()
    (config / "kaggle.json").write_text(json.dumps({"username": USER, "key": KEY}))

    result = fetch()

    assert result.exit_code == 0, result.output


def test_credentials_can_come_from_dotenv(tmp_path: Path, kaggle: FakeKaggle) -> None:
    (tmp_path / ".env").write_text(f"KAGGLE_USERNAME={USER}\nKAGGLE_KEY={KEY}\n")

    result = fetch()

    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("name", ["KAGGLE_API_TOKEN", "KAGGLE_KEY"])
def test_an_api_token_is_sent_as_a_bearer_token(
    tmp_path: Path, kaggle: FakeKaggle, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # Kaggle's API tokens start with KGAT_; in KAGGLE_KEY one needs no username.
    monkeypatch.setenv(name, TOKEN)

    result = fetch()

    assert result.exit_code == 0, result.output
    [(_, _, headers)] = kaggle.requests
    assert headers["Authorization"] == f"Bearer {TOKEN}"
    for path in (tmp_path / "data").rglob("*"):
        if path.is_file():
            assert TOKEN.encode() not in path.read_bytes()


def test_an_api_token_can_come_from_the_access_token_file(
    tmp_path: Path, kaggle: FakeKaggle
) -> None:
    config = tmp_path / "kaggle-config"
    config.mkdir()
    (config / "access_token").write_text(TOKEN + "\n")

    result = fetch()

    assert result.exit_code == 0, result.output


def test_an_api_token_is_not_sent_on_to_kaggles_storage(
    tmp_path: Path, kaggle: FakeKaggle, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KAGGLE_API_TOKEN", TOKEN)
    kaggle.redirect = True

    result = fetch()

    assert result.exit_code == 0, result.output
    [(_, _, api_headers), (storage_host, _, storage_headers)] = kaggle.requests
    assert api_headers["Authorization"] == f"Bearer {TOKEN}"
    assert storage_host.startswith("localhost")
    assert "Authorization" not in storage_headers
    assert TOKEN not in json.dumps(storage_headers)


def test_the_key_is_not_sent_on_to_kaggles_storage(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None
) -> None:
    kaggle.redirect = True

    result = fetch()

    assert result.exit_code == 0, result.output
    [(api_host, _, api_headers), (storage_host, path, storage_headers)] = kaggle.requests
    assert api_host.startswith("127.0.0.1") and "Authorization" in api_headers
    assert storage_host.startswith("localhost") and path == "/storage/download.zip"
    assert "Authorization" not in storage_headers
    assert KEY not in json.dumps(storage_headers)


@pytest.mark.parametrize("name", ["../titanic", "Titanic", "titanic/../x", "", "-x"])
def test_names_that_are_not_competitions_are_refused(
    kaggle: FakeKaggle, credentials: None, name: str
) -> None:
    result = fetch(name)

    assert result.exit_code != 0
    assert kaggle.requests == []


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (archive({"../escape.csv": b"x"}), "unsafe path"),
        (archive({"/abs.csv": b"x"}), "unsafe path"),
        (archive({"C:/win.csv": b"x"}), "unsafe path"),
        (b"not a zip", "not a valid zip"),
        (archive({}), "no files"),
    ],
)
def test_bad_archives_are_refused_and_nothing_is_kept(
    tmp_path: Path, kaggle: FakeKaggle, credentials: None, body: bytes, reason: str
) -> None:
    kaggle.body = body

    result = fetch()

    assert result.exit_code == 1
    assert reason in result.output
    assert not (tmp_path / "escape.csv").exists()
    assert not (tmp_path / "data" / "titanic").exists()
    assert [p.name for p in (tmp_path / "data").iterdir()] == []
