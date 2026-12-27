"""``mlteam data fetch bank``: Bank Marketing, through a stand-in for UCI's server."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner, Result

from agentic_ml_team import uci_data
from agentic_ml_team.cli import app
from agentic_ml_team.run_key import dataset_name, hash_data, hash_file
from agentic_ml_team.splits import read_table

COLUMNS = [
    "age", "job", "marital", "education", "default", "balance", "housing", "loan", "contact",
    "day", "month", "duration", "campaign", "pdays", "previous", "poutcome", "y",
]  # fmt: skip
# As UCI writes it: semicolons, and quotes around text.
FULL = (
    ";".join(f'"{name}"' for name in COLUMNS)
    + """
58;"management";"married";"tertiary";"no";2143;"yes";"no";"unknown";5;"may";261;1;-1;0;"unknown";"no"
41;"admin.";"single";"secondary";"no";-20;"no";"no";"cellular";12;"nov";977;3;182;2;"success";"yes"
"""
)


def packed(**files: str | bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        for name, content in files.items():
            zipped.writestr(name.replace("__", "-").replace("_", "."), content)
    return buffer.getvalue()


def archive(full: str = FULL) -> bytes:
    return packed(bank_zip=packed(bank__full_csv=full, bank_csv="a sample"))


@pytest.fixture(autouse=True)
def empty_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No .env and no Kaggle key: this dataset needs none."""
    monkeypatch.chdir(tmp_path)
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "MLTEAM_DATA_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "kaggle-config"))


def serve(monkeypatch: pytest.MonkeyPatch, content: bytes, status: int = 200) -> None:
    """Answer with this, and take the two rows above for the version mlteam knows."""

    def get(url: str, **_: object) -> httpx.Response:
        assert url == uci_data.BANK_URL
        return httpx.Response(status, content=content)

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(uci_data, "BANK_SHA256", hashlib.sha256(FULL.encode()).hexdigest())


def fetch() -> Result:
    return CliRunner().invoke(app, ["data", "fetch", "bank"])


def test_every_column_and_value_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, archive())

    result = fetch()

    assert result.exit_code == 0, result.output
    file = tmp_path / "data" / "bank" / "bank.csv"
    table = read_table(file)
    assert table.column_names == COLUMNS  # duration, the leak, among them
    assert table.to_pylist()[1] == dict(
        zip(
            COLUMNS,
            [41, "admin.", "single", "secondary", "no", -20, "no", "no", "cellular", 12, "nov",
             977, 3, 182, 2, "success", "yes"],
            strict=True,
        )
    )  # fmt: skip
    assert table.column("contact").to_pylist() == ["unknown", "cellular"]  # not made empty
    assert dataset_name(file) == "bank"


def test_the_record_names_the_version_and_the_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(monkeypatch, archive())
    fetch()

    folder = tmp_path / "data" / "bank"
    record = json.loads((tmp_path / "data" / "bank.mlteam.json").read_text())
    assert (record["dataset"], record["source"]) == ("bank", uci_data.BANK_URL)
    assert record["license"] == "CC BY 4.0"
    assert record["known_leak"].startswith("duration: ")
    assert "only after the call" in record["known_leak"]
    assert record["files"] == {"bank.csv": hash_file(folder / "bank.csv")}
    assert record["version"] == hash_data(folder)
    assert "(unchanged)" in fetch().output


def test_a_local_change_is_not_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, archive())
    fetch()
    file = tmp_path / "data" / "bank" / "bank.csv"
    file.write_text("mine")

    result = fetch()

    assert result.exit_code == 1
    assert "replace them with UCI's" in " ".join(result.output.split())
    assert file.read_text() == "mine"


@pytest.mark.parametrize(
    ("content", "status", "reason"),
    [
        (b"", 503, "UCI answered 503"),
        (b"not a zip", 200, "does not hold bank-full.csv"),
        (packed(other_zip=b""), 200, "does not hold bank-full.csv"),
        (packed(bank_zip=b"not a zip"), 200, "does not hold bank-full.csv"),
        (packed(bank_zip=packed(bank_csv="a sample")), 200, "does not hold bank-full.csv"),
        (archive(FULL.replace("977", "978")), 200, "not the version mlteam knows"),
    ],
)
def test_a_bad_download_is_refused_and_nothing_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes, status: int, reason: str
) -> None:
    serve(monkeypatch, content, status)

    result = fetch()

    assert result.exit_code == 1
    assert reason in " ".join(result.output.split())
    assert [p.name for p in (tmp_path / "data").iterdir()] == []
