"""Cross-validation of a fine-tune over query folds, with a stand-in for the worker: it plays the
jobs, keeps what each was given, and needs no Docker or GPU. ``-m gpu`` tests run the real ones.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner, Result

from agentic_ml_team import cli, encoding_setup, model_cache, neural, retrieval_cv
from agentic_ml_team.cli import app
from agentic_ml_team.cross_validation import hash_files, loss_table
from agentic_ml_team.encoders import Encoder
from agentic_ml_team.neural import NeuralSettings
from agentic_ml_team.retrieval_metrics import ndcg_at_10_losses, recall_at_100_losses
from agentic_ml_team.store import Run
from agentic_ml_team.ui import page
from agentic_ml_team.worker import Job, JobState, JobStatus, Limits

FOLDS, FROZEN_SEEDS = 2, 3
SIZES = {"train": 12, "dev": 4, "test": 5}
WORDS = ("bonds", "taxes", "gold", "rent", "cars", "wine", "chess", "tea")


def write_dataset(folder: Path) -> Path:
    """A tiny dataset, as ``beir_data`` writes FiQA. Each query is about two words, and its answers
    are the passages about the first.
    """
    folder.mkdir()
    queries = [f"{split}{n}" for split, size in SIZES.items() for n in range(size)]
    split_of = [query.rstrip("0123456789") for query in queries]
    passages = {f"p{n}": f"{WORDS[n % 8]} and {WORDS[(n * 3 + n // 8) % 8]}" for n in range(40)}
    columns = {"passage_id": list(passages), "text": list(passages.values())}
    pq.write_table(pa.table(columns), folder / "corpus.parquet")
    texts = [f"{q}: {WORDS[n % 8]} or {WORDS[(n * 5 + 1) % 8]}?" for n, q in enumerate(queries)]
    table = pa.table({"query_id": queries, "text": texts, "split": split_of})
    pq.write_table(table, folder / "queries.parquet")
    for split in SIZES:
        pairs = [
            {"query_id": query, "passage_id": passage, "relevance": 1}
            for n, query in enumerate(queries)
            if split_of[n] == split
            for passage, words in passages.items()
            if words.startswith(WORDS[n % 8])
        ]
        pq.write_table(pa.Table.from_pylist(pairs), folder / f"relevance_{split}.parquet")
    return folder


def vectors_of(texts: list[str], weight: float) -> list[list[float]]:
    """How often each word is in the text. The first one counts ``weight`` times."""
    found = []
    for words in ([w for w in re.findall(r"[a-z]+", t) if w in WORDS] for t in texts):
        vector = np.array([float(words.count(word)) for word in WORDS])
        vector[WORDS.index(words[0])] += weight
        found.append(vector.tolist())
    return found


class Jobs:
    """A worker that does each job at once, in this process."""

    sandboxed = True

    def __init__(self) -> None:
        self.jobs: list[Job] = []
        self.inputs: list[str] = []  # All that each job could read, as text.
        self.ended: dict[str, JobStatus] = {}
        self.fail: Callable[[Job], str | None] = lambda job: None
        self.leave: Callable[[Path], None] = lambda output: None

    @property
    def fits(self) -> list[Job]:
        return [job for job in self.jobs if neural.RUNNER in " ".join(job.command)]

    @property
    def encodings(self) -> list[Job]:
        return [job for job in self.jobs if job.command[0] == "encode"]

    def submit(self, job: Job) -> str:
        self.jobs.append(job)
        self.inputs.append(readable(job))
        job.output.mkdir(parents=True, exist_ok=True)
        reason = self.fail(job)
        if reason is None:
            if job in self.fits:
                self.train(job)
            elif job in self.encodings:
                self.encode(job)
            else:
                assert job.package is not None
                (job.output / "package").mkdir()
                for path in job.package.iterdir():
                    (job.output / "package" / path.name).write_bytes(path.read_bytes())
        state = JobState.SUCCEEDED if reason is None else JobState.FAILED
        self.ended[job.name] = JobStatus(state, reason, 60)
        return job.name

    def train(self, job: Job) -> None:
        assert job.package is not None
        settings = json.loads((job.package / "settings.json").read_text())
        (job.output / "package").mkdir()
        weight = 1 + settings["seed"] / 10
        (job.output / "package" / "model.json").write_text(json.dumps(weight))
        limit = int(job.command[-1])
        report = {"seconds": 59.0, "time_limit_s": limit, "cut_off": False, "exit_code": 0}
        report |= {"peak_vram_mb": 4000}
        (job.output / "mlteam_fit.json").write_text(json.dumps(report))
        self.leave(job.output)

    def encode(self, job: Job) -> None:
        table = pq.read_table(job.data)
        weight = 0.0
        if job.package is not None:
            weight = json.loads((job.package / "model.json").read_text())
        vectors = pa.array(vectors_of(table["text"].to_pylist(), weight), pa.list_(pa.float32()))
        pq.write_table(
            pa.table({"id": table["id"], "vector": vectors}), job.output / "vectors.parquet"
        )

    def status(self, job_id: str) -> JobStatus:
        gone = JobStatus(JobState.FAILED, "it vanished", lost=True)
        return self.ended.get(job_id, gone)

    def logs(self, job_id: str) -> str | None:
        return ""

    def cancel(self, job_id: str) -> None: ...

    def remove(self, job_id: str) -> None: ...


def readable(job: Job) -> str:
    """Everything in the files that a job was given, but the model cache."""
    found = []
    for root in (job.data, job.package):
        if root is None:
            continue
        for path in [root] if root.is_file() else sorted(root.rglob("*")):
            if path.suffix == ".parquet":
                found.append(str(pq.read_table(path).to_pydict()))
            elif path.is_file():
                found.append(path.read_text(encoding="utf-8"))
    return "\n".join(found)


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Jobs:
    """The stand-in, in place of Docker, the neural base image and the model cache."""
    worker = Jobs()
    backend = cli._Backend(
        worker, lambda *_: "encoder-image", lambda name: name, lambda *_: "not-this-image"
    )
    monkeypatch.setattr(cli, "_backend", lambda settings: backend)
    monkeypatch.setattr(cli, "neural_base_image", lambda: "neural-image")
    monkeypatch.setattr(model_cache, "cached_model", lambda folder, name: folder / name)
    monkeypatch.setenv("MLTEAM_MODELS_DIR", str(tmp_path / "models"))
    # The stand-in's models are one number, without the files of sentence-transformers.
    monkeypatch.setattr(encoding_setup, "EXPECTED", {})
    return worker


@pytest.fixture
def data(db: Engine, runs_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MLTEAM_N_FOLDS", str(FOLDS))
    monkeypatch.setenv("MLTEAM_N_SEEDS", str(FROZEN_SEEDS))
    monkeypatch.setenv("MLTEAM_CV_SEEDS", "1")
    folder = write_dataset(tmp_path / "tiny")
    result = mlteam("freeze", "--data", str(folder), "--metric", "ndcg_at_10")
    assert result.exit_code == 0, result.output
    return folder


def mlteam(*arguments: str) -> Result:
    return CliRunner().invoke(app, arguments)


def run(data: Path, *extra: str) -> Result:
    return mlteam("run", "--data", str(data), "--brief", "Find answers", *extra)


def query(db: Engine, sql: str) -> list[dict[str, Any]]:
    with db.connect() as connection:
        return [dict(row) for row in connection.execute(text(sql)).mappings()]


FITS = """
    SELECT j.fold, j.seed, j.status::text, j.status_reason, a.number, a.gpu_s
    FROM logical_jobs j JOIN attempts a ON a.logical_job_id = j.id
    WHERE j.split = 'cv' ORDER BY a.created_at
"""


# Without a database.


def test_passages_that_tie_are_ranked_as_beir_ranks_them(tmp_path: Path) -> None:
    folder = write_dataset(tmp_path / "tiny")
    rows = [("2", "gold"), ("10", "gold"), ("9", "gold"), ("1", "tea")]
    ids, texts = map(list, zip(*rows, strict=True))
    pq.write_table(pa.table({"passage_id": ids, "text": texts}), folder / "corpus.parquet")
    corpus = retrieval_cv.Corpus.read(folder)

    # By the ID as text, the highest first: trec_eval compares them so.
    assert corpus.ids == ["9", "2", "10", "1"]
    assert corpus.texts == ["gold", "gold", "gold", "tea"]


def test_losses_are_those_of_an_exact_ranking(tmp_path: Path) -> None:
    corpus = retrieval_cv.Corpus.read(write_dataset(tmp_path / "tiny"))
    queries = pa.table(
        {
            "query": [3, 5],
            "query_id": ["a", "b"],
            "text": ["gold or tea?", "wine"],
            "passage_ids": [["p2", "p7"], ["p5"]],
            "relevance": [[1, 1], [1]],
        }
    )
    encoder = Encoder(Jobs(), tmp_path / "work", Limits(256, 1, 60), tmp_path)

    losses = retrieval_cv.query_losses(encoder, "image", None, queries, corpus)

    asked = np.array(vectors_of(["gold or tea?", "wine"], 0))
    given = np.array(vectors_of(corpus.texts, 0))
    unit = given / np.linalg.norm(given, axis=1)[:, None]
    scores = (asked / np.linalg.norm(asked, axis=1)[:, None]) @ unit.T
    ranked = [
        [corpus.ids[place] for place in np.argsort(-np.round(row, 9), kind="stable")]
        for row in scores
    ]
    relevance = [{"p2": 1, "p7": 1}, {"p5": 1}]
    assert losses["ndcg_at_10"] == pytest.approx(ndcg_at_10_losses(ranked, relevance))
    assert losses["recall_at_100"] == pytest.approx(recall_at_100_losses(ranked, relevance))
    assert 0 < losses["ndcg_at_10"][0] < 1


def test_the_hash_of_the_baseline_leaves_out_the_seed() -> None:
    files = neural.baseline_files(NeuralSettings(), seed=None)

    assert set(files) == {"train.py", "encode.py", "settings.json"}
    assert "seed" not in json.loads(files["settings.json"])
    seeded = neural.with_seed(files, 2)
    assert json.loads(seeded["settings.json"])["seed"] == 2
    assert seeded == neural.baseline_files(NeuralSettings(), seed=2)
    assert "seed" not in json.loads(files["settings.json"])  # The given files stay as they are.


def test_other_settings_make_another_run() -> None:
    assert NeuralSettings().hypothesis() == NeuralSettings().hypothesis()
    assert NeuralSettings().hypothesis() != NeuralSettings(epochs=2).hypothesis()


# With one.


@pytest.mark.slow
def test_the_baseline_is_scored_on_every_fold(db: Engine, worker: Jobs, data: Path) -> None:
    result = run(data)

    assert result.exit_code == 0, result.output
    assert [(f["seed"], f["fold"], f["status"]) for f in query(db, FITS)] == [
        (0, 0, "evaluated"),
        (0, 1, "evaluated"),
    ]
    [experiment] = query(db, "SELECT * FROM experiments")
    with Session(db) as session:
        rows, losses = loss_table(session, experiment["id"], "ndcg_at_10")
        _, missed = loss_table(session, experiment["id"], "recall_at_100")
    # Every development query, by its number, and no test query.
    assert rows.tolist() == list(range(SIZES["train"] + SIZES["dev"]))
    assert losses.shape == missed.shape == (16, 1)
    assert 0 < losses.mean() < 1
    [champion] = query(db, "SELECT number, experiment_id FROM champions")
    assert champion == {"number": 1, "experiment_id": experiment["id"]}
    assert f"Cross-validation: nDCG@10 {1 - losses.mean():.4f}" in result.output
    assert f"Recall@100: {1 - missed.mean():.4f}" in result.output
    assert "peak VRAM 4000 MB" in result.output


@pytest.mark.slow
def test_no_job_is_given_a_test_query_or_a_held_out_label(
    db: Engine, worker: Jobs, data: Path, tmp_path: Path
) -> None:
    assert run(data).exit_code == 0

    # One to put the package in place, the untrained model, then a fit and an encoding per fold.
    assert len(worker.fits) == FOLDS and len(worker.encodings) == 1 + FOLDS
    assert len(worker.jobs) == 1 + 1 + 2 * FOLDS
    for job, given in zip(worker.jobs, worker.inputs, strict=True):
        assert "test" not in given.replace("pytest", ""), job.name
        inside = job.data == data or data in job.data.parents
        assert not inside or job.data == data / "corpus.parquet"
    for job in worker.encodings:
        given = worker.inputs[worker.jobs.index(job)]
        assert "relevance" not in given and "passage_id" not in given
    for fit, encoding in zip(worker.fits, worker.encodings[1:], strict=True):
        trained, scored = (worker.inputs[worker.jobs.index(job)] for job in (fit, encoding))
        asked = {name for name in re.findall(r"(?:train|dev)\d+(?=: )", scored)}
        assert len(asked) == 8
        assert not asked & set(re.findall(r"(?:train|dev)\d+", trained))


@pytest.mark.slow
def test_only_jobs_that_need_the_gpu_get_it_and_all_of_them_count(
    db: Engine, worker: Jobs, data: Path, tmp_path: Path
) -> None:
    assert run(data).exit_code == 0

    placing, *others = worker.jobs
    assert (placing.gpu, placing.models) == (False, None)
    assert all(job.gpu and job.models == (tmp_path / "models").resolve() for job in others)
    assert {job.image for job in worker.fits} == {"neural-image"}
    assert {job.limits for job in worker.fits} == {Limits(3072, 4, 900 + neural.OVERHEAD_S)}
    # A fit of 60 s, as the stand-in says, and then a real moment for its encoding.
    assert all(60 < fit["gpu_s"] < 90 for fit in query(db, FITS))
    [own] = query(
        db,
        "SELECT a.gpu_s FROM attempts a JOIN logical_jobs j ON j.id = a.logical_job_id "
        "WHERE j.split != 'cv'",
    )
    assert 0 < own["gpu_s"] < 30  # The untrained model's.


@pytest.mark.slow
def test_the_untrained_model_is_a_reference_and_no_champion(
    db: Engine, worker: Jobs, data: Path
) -> None:
    result = run(data)

    [score] = query(db, "SELECT * FROM scores")
    assert (score["split"], score["metric"]) == ("validation", "ndcg_at_10")
    assert worker.encodings[0].package is None  # Without what any training left.
    assert f"Untrained model: nDCG@10 {score['value']:.4f}" in result.output
    [note] = query(db, "SELECT summary, details FROM notebook_entries WHERE step = 'evaluate'")
    assert "without any training on all 16 development queries" in note["summary"]
    assert note["details"]["ndcg_at_10"] == score["value"]
    assert set(note["details"]) == {"ndcg_at_10", "recall_at_100"}
    assert len(query(db, "SELECT 1 FROM champions")) == 1


@pytest.mark.slow
def test_repeating_the_command_does_only_the_missing_fits(
    db: Engine, worker: Jobs, data: Path
) -> None:
    worker.fail = lambda job: "ran out of memory" if len(worker.fits) == 2 else None
    first = run(data)

    assert first.exit_code == 1
    assert "training on fold 2 with seed 0 ran out of memory" in first.output
    assert "repeat the mlteam run command" in first.output
    assert query(db, "SELECT 1 FROM champions") == []
    done = len(worker.jobs)
    worker.fail = lambda job: None

    again = run(data)

    assert again.exit_code == 0, again.output
    assert [job.command[0] for job in worker.jobs[done:]] == ["python", "encode"]
    assert [(f["fold"], f["number"]) for f in query(db, FITS)] == [(0, 1), (1, 1), (1, 2)]
    assert len(query(db, "SELECT 1 FROM champions")) == 1
    before = len(worker.jobs)
    assert run(data).exit_code == 0
    assert len(worker.jobs) == before


@pytest.mark.slow
def test_a_fit_that_left_no_model_is_not_scored(db: Engine, worker: Jobs, data: Path) -> None:
    def drop(output: Path) -> None:
        (output / "package" / "model.json").unlink()
        (output / "package").rmdir()

    worker.leave = drop
    result = run(data)

    assert result.exit_code == 1
    assert "left no regular package folder" in result.output
    [fit] = query(db, FITS)
    assert (fit["status"], fit["status_reason"]) == (
        "invalid_package",
        "left no regular package folder",
    )
    assert len(worker.encodings) == 1  # Only the untrained model's.
    assert query(db, "SELECT 1 FROM row_losses") == []


@pytest.mark.slow
def test_a_failed_encoding_is_recorded_and_its_gpu_time_counts(
    db: Engine, worker: Jobs, data: Path
) -> None:
    worker.fail = lambda job: "exited with code 1" if len(worker.encodings) == 2 else None
    result = run(data)

    assert result.exit_code == 1
    [fit] = query(db, FITS)
    assert fit["status"] not in ("evaluated", "finished")
    assert fit["gpu_s"] > 60
    assert query(db, "SELECT 1 FROM row_losses") == []


@pytest.mark.slow
def test_the_gpu_cap_pauses_the_run_and_raising_it_goes_on(
    db: Engine, worker: Jobs, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_GPU_CAP_H", str(50 / 3600))
    paused = run(data)

    assert paused.exit_code == 1
    assert "MLTEAM_GPU_CAP_H" in paused.output
    assert len(worker.fits) == 1
    [record] = query(db, "SELECT status FROM runs")
    assert record["status"] == "succeeded"  # Its own job. The folds are what is missing.
    monkeypatch.setenv("MLTEAM_GPU_CAP_H", "1")
    assert run(data).exit_code == 0
    assert len(worker.fits) == FOLDS


@pytest.mark.slow
def test_the_baseline_can_be_read_back_from_the_records(
    db: Engine, worker: Jobs, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_NEURAL_TIME_LIMIT_S", "600")
    assert run(data).exit_code == 0

    [record] = query(db, "SELECT id FROM runs")
    [experiment] = query(db, "SELECT config_hash FROM experiments")
    with Session(db) as session:
        files = retrieval_cv.baseline_files_of(session, record["id"])
    assert json.loads(files["settings.json"])["time_limit_s"] == 600
    assert hash_files(files) == experiment["config_hash"]


@pytest.mark.slow
def test_the_noise_of_the_queries_is_shown_as_scores(
    db: Engine, worker: Jobs, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_CV_SEEDS", "3")
    monkeypatch.setenv("MLTEAM_THRESHOLD_MIN_SEEDS", "3")
    assert run(data).exit_code == 0
    [record] = query(db, "SELECT run_key FROM runs")

    shown = mlteam("noise", record["run_key"])

    assert shown.exit_code == 0, shown.output
    assert "16 development queries, 2 folds x 3 seeds = 6 fits" in shown.output
    assert "nDCG@10" in shown.output and "log loss" not in shown.output
    [experiment] = query(db, "SELECT id FROM experiments")
    with Session(db) as session:
        _, losses = loss_table(session, experiment["id"], "ndcg_at_10")
    for seed in range(3):
        [line] = [line for line in shown.output.splitlines() if line.startswith(f"Seed {seed}")]
        assert line.split()[2] == f"{1 - losses[:, seed].mean():.5f}"
    # The dataset's thresholds come from it, as for tables.
    assert {row["metric"] for row in query(db, "SELECT metric FROM dataset_thresholds")} == {
        "ndcg_at_10",
        "recall_at_100",
    }


@pytest.mark.slow
def test_the_debug_page_shows_a_retrieval_run(db: Engine, worker: Jobs, data: Path) -> None:
    assert run(data).exit_code == 0
    [record] = query(db, "SELECT id FROM runs")

    shown = AppTest.from_file(str(Path(page.__file__)), default_timeout=60)
    shown.query_params["run"] = str(record["id"])
    shown.run()

    assert not shown.exception
    tables = [table.value for table in shown.dataframe]
    [noise] = [table for table in tables if "Seed noise" in table.columns]
    assert noise["Metric"].tolist() == ["nDCG@10", "Recall@100"]
    [fits] = [table for table in tables if "Fold" in table.columns]
    assert "Log loss" not in fits.columns
    mean = np.mean([float(score) for score in fits["nDCG@10"]])
    assert mean == pytest.approx(float(noise["Mean"][0]), abs=1e-3)


@pytest.mark.slow
def test_what_a_retrieval_run_cannot_do_is_refused_before_it_starts(
    db: Engine, worker: Jobs, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "hand").mkdir()
    assert "not for a retrieval dataset" in run(data, "--package", str(tmp_path / "hand")).output
    monkeypatch.setenv("MLTEAM_GPU_FIT_LIMIT_S", "900")
    assert "MLTEAM_NEURAL_TIME_LIMIT_S" in run(data).output
    monkeypatch.setenv("MLTEAM_WORKER_BACKEND", "local")
    assert "MLTEAM_WORKER_BACKEND=docker" in run(data).output
    assert worker.jobs == [] and query(db, "SELECT 1 FROM runs") == []


@pytest.mark.slow
def test_changed_data_is_not_scored(db: Engine, worker: Jobs, data: Path) -> None:
    worker.fail = lambda job: "stopped" if job in worker.fits else None
    assert run(data).exit_code == 1
    [record] = query(db, "SELECT id FROM runs")
    with Session(db, expire_on_commit=False) as session:
        known = session.get_one(Run, record["id"])
    other = write_dataset(data.parent / "other")
    pq.write_table(pa.table({"passage_id": ["p1"], "text": ["new"]}), other / "corpus.parquet")

    with pytest.raises(Exception, match="not the version this run used"):
        retrieval_cv.Frozen.read(db, data.parent / "evaluation", known, other)
