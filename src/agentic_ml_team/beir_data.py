"""FiQA-2018 as BEIR ships it: finance passages, questions, and which passages answer them.

https://github.com/beir-cellar/beir

This runs on the operator side only. The folder it fills holds the test queries' relevance pairs, so
no job may be given it: what jobs see is made from the frozen folds.

- ``corpus.parquet``: ``passage_id``, ``text``. BEIR's titles are all empty, so they are left out. A
  few passages have no text; they stay, because published scores rank them too.
- ``queries.parquet``: ``query_id``, ``text``, ``split`` (``train``, ``dev`` or ``test``).
- ``relevance_<split>.parquet``: ``query_id``, ``passage_id``, ``relevance``, a pair in each row. A
  passage without a pair counts as not relevant.
"""

import csv
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.kaggle_data import Fetched, store_files

FIQA = "fiqa"
FIQA_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
# Its md5 is the one BEIR publishes for it: 17918ed23cd04fb15047f73e6c3bd9d9.
FIQA_SHA256 = "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02"

SPLITS = ("train", "dev", "test")
CORPUS = "corpus.parquet"
QUERIES = "queries.parquet"


def relevance_file(split: str) -> str:
    return f"relevance_{split}.parquet"


@dataclass(frozen=True)
class Counts:
    passages: int
    queries: dict[str, int]  # By split.
    pairs: dict[str, int]


FIQA_COUNTS = Counts(
    passages=57_638,
    queries={"train": 5_500, "dev": 500, "test": 648},
    pairs={"train": 14_166, "dev": 1_238, "test": 1_706},
)


class BeirError(MlteamError):
    """The dataset could not be fetched from BEIR."""


def fetch_fiqa(data_dir: Path, *, timeout_s: float, overwrite: bool = False) -> Fetched:
    """Download FiQA into ``<data_dir>/fiqa`` and record its version."""

    def unpack(to: Path) -> None:
        archive = _download(FIQA_URL, timeout_s)
        found = hashlib.sha256(archive).hexdigest()
        if found != FIQA_SHA256:
            raise BeirError(
                f"BEIR's fiqa.zip is not the version mlteam knows: its sha256 is {found}, "
                f"not {FIQA_SHA256}"
            )
        tables = read_archive(archive, FIQA, FIQA_COUNTS)
        to.mkdir()
        for name, table in tables.items():
            pq.write_table(table, to / name)

    about = {
        "dataset": FIQA,
        "source": FIQA_URL,
        "source_sha256": FIQA_SHA256,
        "license": "CC BY-SA 4.0",
        "citation": "Maia et al., WWW'18 Open Challenge: Financial Opinion Mining and Question "
        "Answering; Thakur et al., BEIR, https://arxiv.org/abs/2104.08663",
    }
    return store_files(data_dir, FIQA, "BEIR", about, unpack, overwrite)


def _download(url: str, timeout_s: float) -> bytes:
    try:
        response = httpx.get(url, follow_redirects=True, timeout=timeout_s)
    except httpx.HTTPError as error:
        raise BeirError(f"could not download from BEIR: {type(error).__name__}") from None
    if not response.is_success:
        raise BeirError(f"BEIR answered {response.status_code} {response.reason_phrase}")
    return response.content


def read_archive(archive: bytes, name: str, counts: Counts) -> dict[str, pa.Table]:
    """The tables of a BEIR archive by file name, after checking that they fit together."""
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
            corpus = _json_lines(zipped.read(f"{name}/corpus.jsonl"))
            queries = _json_lines(zipped.read(f"{name}/queries.jsonl"))
            pairs = {
                split: _pairs(zipped.read(f"{name}/qrels/{split}.tsv").decode("utf-8"))
                for split in SPLITS
            }
    except (zipfile.BadZipFile, KeyError, ValueError, TypeError) as error:
        raise BeirError(f"BEIR's {name}.zip cannot be read: {type(error).__name__}") from None
    if len(corpus) != len(dict(corpus)) or len(queries) != len(dict(queries)):
        raise BeirError(f"BEIR's {name} has a passage or query ID twice")

    passages = {passage for passage, _ in corpus}
    split_of: dict[str, str] = {}
    for split, listed in pairs.items():
        if len({(query, passage) for query, passage, _ in listed}) != len(listed):
            raise BeirError(f"BEIR's {name} has a {split} pair twice")
        for query, passage, _ in listed:
            if passage not in passages:
                raise BeirError(f"a {split} pair of {name} names no passage: {passage}")
            if split_of.setdefault(query, split) != split:
                raise BeirError(f"query {query} of {name} is in two splits")
    if split_of.keys() != dict(queries).keys():
        raise BeirError(f"{name}'s queries and its pairs do not name the same queries")

    splits = list(split_of.values())
    found = Counts(
        passages=len(corpus),
        queries={split: splits.count(split) for split in SPLITS},
        pairs={split: len(listed) for split, listed in pairs.items()},
    )
    if found != counts:
        raise BeirError(f"BEIR's {name} should have {counts}, not {found}")

    tables = {
        CORPUS: pa.table(
            {"passage_id": [key for key, _ in corpus], "text": [text for _, text in corpus]}
        ),
        QUERIES: pa.table(
            {
                "query_id": [key for key, _ in queries],
                "text": [text for _, text in queries],
                "split": [split_of[key] for key, _ in queries],
            }
        ),
    }
    for split, listed in pairs.items():
        query_ids, passage_ids, relevance = zip(*listed, strict=True)
        tables[relevance_file(split)] = pa.table(
            {
                "query_id": query_ids,
                "passage_id": passage_ids,
                "relevance": pa.array(relevance, pa.int64()),
            }
        )
    return tables


def _json_lines(content: bytes) -> list[tuple[str, str]]:
    """The ID and text of each line. A title, which FiQA has none of, would be lost, so refuse."""
    rows = [json.loads(line) for line in content.decode("utf-8").split("\n") if line]
    if any(row.get("title") for row in rows):
        raise BeirError("BEIR's corpus has titles, which mlteam does not keep")
    return [(str(row["_id"]), str(row["text"])) for row in rows]


def _pairs(text: str) -> list[tuple[str, str, int]]:
    rows = csv.reader(io.StringIO(text, newline=""), delimiter="\t")
    if next(rows, None) != ["query-id", "corpus-id", "score"]:
        raise ValueError("unexpected header")
    return [(query, passage, int(score)) for query, passage, score in rows]
