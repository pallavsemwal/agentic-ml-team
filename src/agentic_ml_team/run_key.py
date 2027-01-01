"""Run keys: ``dataset@version_hash/hypothesis_id/seed/rung``."""

import hashlib
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

BASELINE_HYPOTHESIS = "h000"


class Rung(StrEnum):
    BATCH = "batch"
    SHORT = "short"
    FULL = "full"


@dataclass(frozen=True)
class RunKey:
    dataset: str
    data_hash: str
    hypothesis: str
    seed: int
    rung: Rung

    @classmethod
    def parse(cls, key: str, data_hash: str) -> "RunKey":
        """The parts of a run key. It has only the start of the data's hash."""
        dataset, hypothesis, seed, rung = key.split("/")
        seed_number = int(seed.removeprefix("s"))
        return cls(dataset.split("@")[0], data_hash, hypothesis, seed_number, Rung(rung))

    def __str__(self) -> str:
        version = self.data_hash[:8]
        return f"{self.dataset}@{version}/{self.hypothesis}/s{self.seed}/{self.rung}"


def dataset_name(data: Path) -> str:
    """Name a dataset after its file or folder, using only characters safe in a run key.

    A file that ``mlteam data fetch`` put in a dataset's folder is named after the dataset, as
    many of them are called ``train.csv``: ``titanic/train.csv`` is ``titanic``. Any other file in
    that folder keeps its own name too: ``titanic/clean.csv`` is ``titanic-clean``.
    """
    stem = data.name if data.is_dir() else data.stem
    if record_file(data.parent).is_file():
        fetched = data.parent.name
        stem = fetched if stem.lower() in ("train", fetched) else f"{fetched}-{stem}"
    name = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    if not name:
        raise ValueError(f"cannot name a dataset after {data.name!r}; use letters or digits")
    return name


def record_file(folder: Path) -> Path:
    """Where ``mlteam data fetch`` records what it put in a dataset's folder."""
    return folder.parent / f"{folder.name}.mlteam.json"


def hash_data(data: Path) -> str:
    """Hash a data file, or every file in a folder together with its relative path."""
    if data.is_file():
        return hash_file(data)
    files = {p.relative_to(data).as_posix(): p for p in data.rglob("*") if p.is_file()}
    if not files:
        raise ValueError(f"no files in {data}")
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(f"{hash_file(files[name])} {name}\0".encode())
    return digest.hexdigest()


def hash_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
