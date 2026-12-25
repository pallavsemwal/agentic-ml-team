"""Adult Income, from the UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/2

UCI ships two files without column names, split into training and test rows. mlteam seals its own
test set, so both become one ``adult.csv`` with every row, in UCI's order. Three things are tidied:

- the second file ends its labels with a full stop, which would make four classes of two;
- ``?`` is UCI's mark for a missing value, so it becomes an empty field;
- the spaces after the commas go.

Nothing else changes. In particular, the few repeated rows stay.
"""

import csv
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


class UciError(MlteamError):
    """The dataset could not be fetched from UCI."""


def fetch_adult(data_dir: Path, *, timeout_s: float, overwrite: bool = False) -> Fetched:
    """Download the dataset to ``<data_dir>/adult/adult.csv`` and record its version."""

    def unpack(to: Path) -> None:
        table = _table(_download(timeout_s))
        to.mkdir()
        (to / "adult.csv").write_bytes(table)

    about = {"dataset": ADULT, "source": URL}
    return store_files(data_dir, ADULT, "UCI", about, unpack, overwrite)


def _download(timeout_s: float) -> bytes:
    try:
        response = httpx.get(URL, follow_redirects=True, timeout=timeout_s)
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
