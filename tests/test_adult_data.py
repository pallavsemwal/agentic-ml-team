"""``mlteam data fetch adult``: Adult Income, through a stand-in for UCI's server."""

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

# As UCI writes them: a comment and full stops in the second file, blank lines at the end.
DATA = """39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, \
Male, 2174, 0, 40, United-States, <=50K
54, ?, 180211, Some-college, 10, Married-civ-spouse, ?, Husband, Asian-Pac-Islander, \
Male, 0, 0, 60, South, >50K

"""
TEST = """|1x3 Cross validator
25, Private, 226802, 11th, 7, Never-married, Machine-op-inspct, Own-child, Black, \
Male, 0, 0, 40, United-States, <=50K.
44, Private, 160323, Some-college, 10, Married-civ-spouse, Machine-op-inspct, Husband, Black, \
Male, 7688, 0, 40, United-States, >50K.

"""


def archive(**files: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        for name, content in files.items():
            zipped.writestr(name.replace("_", "."), content)
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def empty_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No .env and no Kaggle key: this dataset needs none."""
    monkeypatch.chdir(tmp_path)
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "MLTEAM_DATA_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "kaggle-config"))


def serve(monkeypatch: pytest.MonkeyPatch, content: bytes, status: int = 200) -> None:
    def get(url: str, **_: object) -> httpx.Response:
        assert url == uci_data.URL
        return httpx.Response(status, content=content)

    monkeypatch.setattr(uci_data.httpx, "get", get)


def fetch() -> Result:
    return CliRunner().invoke(app, ["data", "fetch", "adult"])


def test_both_files_become_one_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, archive(adult_data=DATA, adult_test=TEST))

    result = fetch()

    assert result.exit_code == 0, result.output
    file = tmp_path / "data" / "adult" / "adult.csv"
    table = read_table(file)
    assert table.num_rows == 4
    assert table.column_names == list(uci_data._COLUMNS)
    # Two classes, not four, and no spaces left from UCI's separators.
    assert table.column("income").to_pylist() == ["<=50K", ">50K", "<=50K", ">50K"]
    assert table.column("age").to_pylist() == [39, 54, 25, 44]
    assert table.column("workclass").to_pylist() == ["State-gov", None, "Private", "Private"]
    assert table.column("occupation").null_count == 1

    record = json.loads((tmp_path / "data" / "adult.mlteam.json").read_text())
    assert (record["dataset"], record["source"]) == ("adult", uci_data.URL)
    assert record["files"] == {"adult.csv": hash_file(file)}
    assert record["version"] == hash_data(file.parent)
    assert dataset_name(file) == "adult"
    assert "(unchanged)" in fetch().output


def test_a_local_change_is_not_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, archive(adult_data=DATA, adult_test=TEST))
    fetch()
    file = tmp_path / "data" / "adult" / "adult.csv"
    file.write_text("mine")

    result = fetch()

    assert result.exit_code == 1
    assert "replace them with UCI's" in " ".join(result.output.split())
    assert file.read_text() == "mine"


@pytest.mark.parametrize(
    ("content", "status", "reason"),
    [
        (b"", 503, "UCI answered 503"),
        (b"not a zip", 200, "does not hold adult.data and adult.test"),
        (archive(adult_data=DATA), 200, "does not hold adult.data and adult.test"),
        (archive(adult_data="39, State-gov, <=50K\n", adult_test=TEST), 200, "cannot read"),
        (archive(adult_data=DATA.replace(">50K", "50K"), adult_test=TEST), 200, "cannot read"),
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
