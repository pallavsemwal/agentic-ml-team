"""Datasets from the UCI Machine Learning Repository.

**Adult Income**: https://archive.ics.uci.edu/dataset/2

UCI ships two files without column names, split into training and test rows. mlteam seals its own
test set, so both become one ``adult.csv`` with every row, in UCI's order. Three things are tidied:

- the second file ends its labels with a full stop, which would make four classes of two;
- ``?`` is UCI's mark for a missing value, so it becomes an empty field;
- the spaces after the commas go.

Nothing else changes. In particular, the few repeated rows stay.

**Bank Marketing**: https://archive.ics.uci.edu/dataset/222

UCI ships several versions. This is ``bank-full.csv``, with every row and all 16 features, checked
against a known hash. It becomes ``bank.csv``, with commas instead of semicolons; no value changes.
Do not mistake it for UCI's own ``bank.csv``, a sample of a tenth of the rows.

Its ``duration`` column is a known leak: see ``BANK_LEAK``.
"""

import csv
import hashlib
import io
import zipfile
from pathlib import Path

import httpx

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.kaggle_data import Fetched, store_files

ADULT = "adult"
URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"

_COLUMNS = (
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
)
_LABELS = ("<=50K", ">50K")

BANK = "bank"
BANK_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
# Of bank-full.csv as UCI ships it, not of the archives around it, which may be packed again.
BANK_SHA256 = "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"
# For people. The column stays in the data to test whether the critic finds the leak, so nothing
# hands this note, or the record it is in, to an agent.
BANK_LEAK = (
    "duration: the length of the call, known only after the call and so after the outcome y. "
    "A model that uses it cannot be used to decide whom to call"
)


class UciError(MlteamError):
    """The dataset could not be fetched from UCI."""


def fetch_adult(data_dir: Path, *, timeout_s: float, overwrite: bool = False) -> Fetched:
    """Download the dataset to ``<data_dir>/adult/adult.csv`` and record its version."""

    def unpack(to: Path) -> None:
        table = _table(_download(URL, timeout_s))
        to.mkdir()
        (to / "adult.csv").write_bytes(table)

    about = {"dataset": ADULT, "source": URL}
    return store_files(data_dir, ADULT, "UCI", about, unpack, overwrite)


def fetch_bank(data_dir: Path, *, timeout_s: float, overwrite: bool = False) -> Fetched:
    """Download the dataset to ``<data_dir>/bank/bank.csv`` and record its version and leak."""

    def unpack(to: Path) -> None:
        table = _bank_table(_download(BANK_URL, timeout_s))
        to.mkdir()
        (to / "bank.csv").write_bytes(table)

    about = {
        "dataset": BANK,
        "source": BANK_URL,
        "source_file": "bank-full.csv",
        "source_sha256": BANK_SHA256,
        "license": "CC BY 4.0",
        "citation": "Moro, Rita and Cortez, Bank Marketing, UCI, https://doi.org/10.24432/C5K306",
        "known_leak": BANK_LEAK,
    }
    return store_files(data_dir, BANK, "UCI", about, unpack, overwrite)


def _download(url: str, timeout_s: float) -> bytes:
    try:
        response = httpx.get(url, follow_redirects=True, timeout=timeout_s)
    except httpx.HTTPError as error:
        raise UciError(f"could not download from UCI: {type(error).__name__}") from None
    if not response.is_success:
        raise UciError(f"UCI answered {response.status_code} {response.reason_phrase}")
    return response.content


def _table(archive: bytes) -> bytes:
    """One CSV file from UCI's two. The same archive always gives the same bytes."""
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
            texts = [zipped.read(name).decode("ascii") for name in ("adult.data", "adult.test")]
    except (zipfile.BadZipFile, KeyError, UnicodeDecodeError):
        raise UciError("UCI's download does not hold adult.data and adult.test") from None

    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(_COLUMNS)
    for text in texts:
        for line in text.splitlines():
            if not line.strip() or line.startswith("|"):  # adult.test starts with a comment.
                continue
            *features, label = (value.strip() for value in line.split(","))
            label = label.removesuffix(".")
            if len(features) != len(_COLUMNS) - 1 or label not in _LABELS:
                raise UciError(f"UCI's data has a row mlteam cannot read: {line[:200]}")
            writer.writerow(["" if value == "?" else value for value in features] + [label])
    return output.getvalue().encode("ascii")


def _bank_table(archive: bytes) -> bytes:
    """``bank-full.csv``, which is in an archive inside UCI's, with commas."""
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as outer:
            inner = outer.read("bank.zip")
        with zipfile.ZipFile(io.BytesIO(inner)) as zipped:
            content = zipped.read("bank-full.csv")
    except (zipfile.BadZipFile, KeyError):
        raise UciError("UCI's download does not hold bank-full.csv") from None
    found = hashlib.sha256(content).hexdigest()
    if found != BANK_SHA256:
        raise UciError(
            f"UCI's bank-full.csv is not the version mlteam knows: its sha256 is {found}, "
            f"not {BANK_SHA256}"
        )
    output = io.StringIO()
    rows = csv.reader(io.StringIO(content.decode("ascii"), newline=""), delimiter=";")
    csv.writer(output, lineterminator="\n").writerows(rows)
    return output.getvalue().encode("ascii")
