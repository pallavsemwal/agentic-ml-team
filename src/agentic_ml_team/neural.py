"""Neural training jobs: what they are given, how they run, and what they leave.

``neural_runner`` starts every job and holds it to its time limit. ``train.py`` next to it is
mlteam's own (``neural_baseline``) or, later, an agent's. It gets no arguments, and finds these:

- ``/data/queries.parquet`` (``query_id``, ``text``) and ``/data/pairs.parquet`` (``query_id``,
  ``passage_id``, ``relevance``): the questions of the training folds, and what answers them. The
  held-out questions are not there in any form.
- ``/data/corpus.parquet`` (``passage_id``, ``text``): every passage. All folds share them.
- ``/models/<name>``: the model cache.
- ``settings.json``, next to the script: its settings, with the seed.

It must leave its model in ``/output/package``, which the package's ``encode`` gets as
``--artifacts``. It has the GPU, and no network.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pydantic import Field, ValidationError

from agentic_ml_team.model_cache import BGE_SMALL
from agentic_ml_team.spec import Strict
from agentic_ml_team.untrusted import is_plain_file, is_plain_folder

RUNNER = "mlteam_neural_runner.py"
_RUNNER_FILE = Path(__file__).parent / "neural_runner" / RUNNER
BASELINE = Path(__file__).parent / "neural_baseline"
_REPORT = "mlteam_fit.json"
_MAX_REPORT_BYTES = 10_000

# What a job needs beyond the script's limit: to start, and to remove what a stopped script left.
OVERHEAD_S = 60


class NeuralSettings(Strict):
    """The baseline fine-tune's settings. Only listed start models may be used (``model_cache``)."""

    start_model: Literal["bge-small-en-v1.5"] = BGE_SMALL
    epochs: int = Field(default=1, ge=1, le=20)
    batch: int = Field(default=64, ge=2, le=1024)
    learning_rate: float = Field(default=2e-5, gt=0, le=1e-2)
    temperature: float = Field(default=0.02, gt=0, le=1)
    max_tokens: int = Field(default=256, ge=16, le=512)
    warmup_share: float = Field(default=0.1, ge=0, lt=1)
    weight_decay: float = Field(default=0.01, ge=0, le=1)
    time_limit_s: int = Field(default=900, ge=1)

    def hypothesis(self) -> str:
        """The run key's hypothesis. Other settings make another run, not the same one again."""
        content = json.dumps(self.model_dump(), sort_keys=True)
        return f"ft-{hashlib.sha256(content.encode()).hexdigest()[:12]}"

    def summary(self) -> str:
        return (
            f"fine-tune of {self.start_model}: {self.epochs} epoch(s), batches of {self.batch}, "
            f"learning rate {self.learning_rate:g}, temperature {self.temperature:g}"
        )


class FitReport(Strict):
    """What the runner saw of ``train.py``, from outside."""

    seconds: float
    time_limit_s: float
    cut_off: bool
    exit_code: int | None  # None if it was cut off.
    peak_vram_mb: int | None  # The script's own process says this, so it is only informative.


@dataclass(frozen=True)
class RetrievalData:
    """Queries, relevance pairs and the corpus, with the columns that ``beir_data`` gives them."""

    queries: pa.Table
    pairs: pa.Table
    corpus: pa.Table


@dataclass(frozen=True)
class NeuralTraining:
    """What a fine-tune works with: mlteam's baseline, or a candidate whose settings may have keys
    of its own. Only ``time_limit_s`` is read here. Each fit adds its seed.
    """

    settings: dict[str, Any]
    reason: str

    @property
    def time_limit_s(self) -> int:
        return int(self.settings["time_limit_s"])


def write_training_data(data: RetrievalData, training: list[str], folder: Path) -> None:
    """Write what a job may see when it trains on these queries: them, their pairs and the corpus.
    Refuses a query that is unknown or has no pair.
    """
    chosen = pa.array(training, pa.string())
    queries = data.queries.filter(pc.is_in(data.queries["query_id"], chosen))
    pairs = data.pairs.filter(pc.is_in(data.pairs["query_id"], chosen))
    if queries.num_rows != len(training):
        raise ValueError("a training query is unknown or given twice")
    if len(pc.unique(pairs["query_id"])) != len(training):
        raise ValueError("a training query has no relevance pair")
    folder.mkdir(parents=True)
    # Named columns only, so that nothing added to these tables later reaches a job unnoticed.
    pq.write_table(queries.select(["query_id", "text"]), folder / "queries.parquet")
    pq.write_table(pairs.select(["query_id", "passage_id", "relevance"]), folder / "pairs.parquet")
    pq.write_table(data.corpus.select(["passage_id", "text"]), folder / "corpus.parquet")


def baseline_files(settings: NeuralSettings, seed: int | None) -> dict[str, str]:
    """The baseline's code and settings, without a seed for its hash. ``encode.py`` is its encoder
    package, and the training job does not use it.
    """
    code = {
        name: (BASELINE / name).read_text(encoding="utf-8") for name in ("train.py", "encode.py")
    }
    return with_seed(code | {"settings.json": json.dumps(settings.model_dump())}, seed)


def encoder_problem(files: Mapping[str, str]) -> str | None:
    """Why a candidate with these files would not be scored as the baseline is, or None: how texts
    are encoded is mlteam's to say, for every experiment alike.
    """
    if files.get("encode.py") == (BASELINE / "encode.py").read_text(encoding="utf-8"):
        return None
    return (
        "its encode.py is not the baseline's, so its scores cannot be compared with the baseline's"
    )


def with_seed(files: dict[str, str], seed: int | None) -> dict[str, str]:
    """The files of a fit with this seed."""
    if seed is None:
        return files
    settings = json.loads(files["settings.json"]) | {"seed": seed}
    return files | {"settings.json": json.dumps(settings)}


def with_runner(files: dict[str, str]) -> dict[str, str]:
    """A training job's files, with mlteam's runner in place of any file of that name."""
    return files | {RUNNER: _RUNNER_FILE.read_text(encoding="utf-8")}


def command(time_limit_s: int) -> tuple[str, ...]:
    """What the job runs. -P keeps the script's folder out of where the runner finds modules."""
    return ("python", "-P", f"/package/{RUNNER}", "--time-limit", str(time_limit_s))


def read_report(output: Path) -> FitReport | None:
    """The runner's report, or None if there is none to rely on."""
    path = output / _REPORT
    if not is_plain_file(path) or path.stat().st_size > _MAX_REPORT_BYTES:
        return None
    try:
        return FitReport.model_validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return None


def fit_problem(output: Path, time_limit_s: int) -> str | None:
    """Why nothing may use what a training job left, or None."""
    report = read_report(output)
    if report is None:
        return "left no report of the runner"
    if report.time_limit_s != time_limit_s:
        return f"ran with a time limit of {report.time_limit_s:g} s, not {time_limit_s} s"
    if report.cut_off:
        return f"was stopped at its time limit of {time_limit_s} s"
    if report.exit_code != 0:
        return f"ended with exit code {report.exit_code}"
    if not is_plain_folder(output / "package"):
        # The script wrote it, so it could be a link to the labels.
        return "left no regular package folder"
    return None
