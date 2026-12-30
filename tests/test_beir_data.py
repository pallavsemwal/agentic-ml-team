"""``mlteam data fetch fiqa``, through a stand-in for BEIR's server with a tiny FiQA."""

import hashlib
import io
import json
import zipfile
from collections.abc import Callable
from pathlib import Path

import httpx
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner, Result

from agentic_ml_team import beir_data
from agentic_ml_team.beir_data import BeirError, Counts, read_archive
from agentic_ml_team.cli import app

COUNTS = Counts(
    passages=4,
    queries={"train": 2, "dev": 1, "test": 1},
    pairs={"train": 3, "dev": 1, "test": 1},
)
HEADER = "query-id\tcorpus-id\tscore\n"
FILES = {
    # A passage may be empty, or hold a character that some tools take for the end of a line.
    "corpus.jsonl": "".join(
        json.dumps({"_id": key, "title": "", "text": text, "metadata": {}}, ensure_ascii=False)
        + "\n"
        for key, text in {"3": "bonds", "31": "", "56": "a\u2028b", "59": "tax"}.items()
    ),
    "queries.jsonl": "".join(
        json.dumps({"_id": key, "text": f"question {key}", "metadata": {}}) + "\n" for key in "0123"
    ),
    "qrels/train.tsv": f"{HEADER}0\t3\t1\n0\t56\t1\n2\t59\t1\n",
    "qrels/dev.tsv": f"{HEADER}1\t3\t1\n",
    "qrels/test.tsv": f"{HEADER}3\t59\t1\n",
}


def archive(**changed: str) -> bytes:
    """The tiny FiQA. ``train="..."`` replaces the content of the file with that name."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        for name, content in FILES.items():
            zipped.writestr(f"fiqa/{name}", changed.get(Path(name).stem, content))
    return buffer.getvalue()


@pytest.fixture
def serve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Makes BEIR send this content. The tiny archive is the known version."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(beir_data, "FIQA_SHA256", hashlib.sha256(archive()).hexdigest())
    monkeypatch.setattr(beir_data, "FIQA_COUNTS", COUNTS)

    def serve(content: bytes, status: int = 200) -> None:
        def get(url: str, **_: object) -> httpx.Response:
            assert url == beir_data.FIQA_URL
            return httpx.Response(status, content=content)

        monkeypatch.setattr(httpx, "get", get)

    return serve


def fetch() -> Result:
    return CliRunner().invoke(app, ["data", "fetch", "fiqa"])


def test_fiqa_becomes_parquet(tmp_path: Path, serve: Callable[..., None]) -> None:
    serve(archive())

    result = fetch()

    assert result.exit_code == 0, result.output
    folder = tmp_path / "data" / "fiqa"
    read = {path.name: pq.read_table(path).to_pydict() for path in folder.iterdir()}
    assert read == {
        "corpus.parquet": {
            "passage_id": ["3", "31", "56", "59"],
            "text": ["bonds", "", "a\u2028b", "tax"],
        },
        "queries.parquet": {
            "query_id": ["0", "1", "2", "3"],
            "text": ["question 0", "question 1", "question 2", "question 3"],
            "split": ["train", "dev", "train", "test"],
        },
        "relevance_train.parquet": {
            "query_id": ["0", "0", "2"],
            "passage_id": ["3", "56", "59"],
            "relevance": [1, 1, 1],
        },
        "relevance_dev.parquet": {"query_id": ["1"], "passage_id": ["3"], "relevance": [1]},
        "relevance_test.parquet": {"query_id": ["3"], "passage_id": ["59"], "relevance": [1]},
    }
    record = json.loads((tmp_path / "data" / "fiqa.mlteam.json").read_text(encoding="utf-8"))
    assert record["source_sha256"] == beir_data.FIQA_SHA256
    assert record["license"] == "CC BY-SA 4.0"

    assert "(unchanged)" in fetch().output


def test_another_version_is_refused(tmp_path: Path, serve: Callable[..., None]) -> None:
    serve(archive(train=FILES["qrels/train.tsv"] + "0\t59\t1\n"))

    result = fetch()

    assert result.exit_code == 1
    assert "not the version mlteam knows" in result.output
    assert list((tmp_path / "data").iterdir()) == []


def test_a_failed_download_is_reported(serve: Callable[..., None]) -> None:
    serve(b"", status=503)

    result = fetch()

    assert result.exit_code == 1
    assert "BEIR answered 503" in result.output


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"train": f"{HEADER}0\t3\t1\n2\t59\t1\n"}, "should have"),
        ({"dev": f"{HEADER}1\t404\t1\n"}, "names no passage: 404"),
        ({"test": f"{HEADER}3\t59\t1\n0\t59\t1\n"}, "query 0 of fiqa is in two splits"),
        ({"test": HEADER}, "do not name the same queries"),
        ({"train": f"{HEADER}0\t3\t1\n0\t3\t1\n2\t59\t1\n"}, "train pair twice"),
        ({"dev": "1\t3\t1\n"}, "cannot be read"),
        ({"corpus": FILES["corpus.jsonl"].replace('"31"', '"3"')}, "twice"),
        ({"corpus": FILES["corpus.jsonl"].replace('"title": ""', '"title": "t"')}, "titles"),
    ],
)
def test_an_archive_that_does_not_fit_together_is_refused(
    changed: dict[str, str], message: str
) -> None:
    with pytest.raises(BeirError, match=message):
        read_archive(archive(**changed), "fiqa", COUNTS)
