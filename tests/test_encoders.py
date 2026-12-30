"""Encoder packages (contract v3): checking their vectors and ranking with them."""

import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agentic_ml_team.encoders import Encoder, Vectors, rank, read_vectors
from agentic_ml_team.evaluator import (
    EvaluationError,
    InvalidPackage,
    ScoringJobLost,
    cause_of,
)
from agentic_ml_team.packages import PackageError, build_encoder, prepare_environment
from agentic_ml_team.store import Outcome
from agentic_ml_team.worker import DockerWorker, Job, JobState, JobStatus, Limits

LIMITS = Limits(512, 1, 60)
QUERIES = ["q one", "q two"]
PASSAGES = ["alpha", "beta", "gamma"]
# What the stand-in packages give each text.
VECTORS = {
    "q one": [1.0, 0.0],
    "q two": [0.0, 2.0],
    "alpha": [0.0, 1.0],
    "beta": [3.0, 0.0],
    "gamma": [1.0, 1.0],
}


class EncodingWorker:
    """Answers each job with ``VECTORS``, in reverse order."""

    sandboxed = True

    def __init__(self, status: JobStatus | None = None) -> None:
        self.ended = status or JobStatus(JobState.SUCCEEDED)
        self.jobs: list[Job] = []
        self.inputs: list[pa.Table] = []

    def submit(self, job: Job) -> str:
        self.jobs.append(job)
        table = pq.read_table(job.data)
        self.inputs.append(table)
        job.output.mkdir()
        vectors = [VECTORS[text] for text in table["text"].to_pylist()]
        out = pa.table({"id": table["id"].to_pylist()[::-1], "vector": vectors[::-1]})
        pq.write_table(out, job.output / "vectors.parquet")
        return job.name

    def status(self, job_id: str) -> JobStatus:
        return self.ended

    def logs(self, job_id: str) -> str | None:
        return "out of memory"

    def cancel(self, job_id: str) -> None: ...

    def remove(self, job_id: str) -> None: ...


def test_each_text_gets_its_own_vector(tmp_path: Path) -> None:
    worker = EncodingWorker()
    encoder = Encoder(worker, tmp_path / "work", LIMITS, tmp_path / "models")

    vectors = encoder.encode("image", None, queries=QUERIES, passages=PASSAGES)

    half = np.sqrt(0.5)
    np.testing.assert_allclose(vectors.queries, [[1, 0], [0, 1]])
    np.testing.assert_allclose(vectors.passages, [[0, 1], [1, 0], [half, half]], rtol=1e-6)
    [job], [given] = worker.jobs, worker.inputs
    assert job.gpu and job.models == tmp_path / "models" and job.hosts == ()
    assert job.package is None and "--artifacts" not in job.command
    assert given.column_names == ["id", "text", "role"]
    assert given["id"].to_pylist() == [0, 1, 2, 3, 4]
    roles = dict(zip(given["text"].to_pylist(), given["role"].to_pylist(), strict=True))
    assert roles == dict.fromkeys(QUERIES, "query") | dict.fromkeys(PASSAGES, "passage")
    assert list((tmp_path / "work").iterdir()) == []


def test_the_rows_are_shuffled(tmp_path: Path) -> None:
    worker = EncodingWorker()
    encoder = Encoder(worker, tmp_path / "work", LIMITS, tmp_path / "models")
    for _ in range(20):
        encoder.encode("image", None, queries=QUERIES, passages=PASSAGES)

    assert len({tuple(given["text"].to_pylist()) for given in worker.inputs}) > 1


def test_a_trained_model_reaches_the_package(tmp_path: Path) -> None:
    worker = EncodingWorker()
    encoder = Encoder(worker, tmp_path / "work", LIMITS, tmp_path / "models")

    encoder.encode("image", tmp_path / "fold", queries=QUERIES, passages=PASSAGES)

    [job] = worker.jobs
    assert job.package == tmp_path / "fold"
    assert job.command[-2:] == ("--artifacts", "/package")


def test_a_failed_job_is_not_blamed_on_the_package_when_it_vanished(tmp_path: Path) -> None:
    cases = [
        (JobStatus(JobState.FAILED, "is gone", lost=True), Outcome.INFRASTRUCTURE_FAILED),
        (JobStatus(JobState.FAILED, "exited with code 1"), Outcome.UNDETERMINED),
    ]
    for ended, outcome in cases:
        encoder = Encoder(EncodingWorker(ended), tmp_path / "work", LIMITS, tmp_path / "models")
        with pytest.raises(EvaluationError) as raised:
            encoder.encode("image", None, queries=QUERIES, passages=PASSAGES)
        assert cause_of(raised.value) is outcome
        assert isinstance(raised.value, ScoringJobLost) is ended.lost


GOOD = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]


def fixed(values: list[float | None]) -> pa.Array:
    return pa.FixedSizeListArray.from_arrays(pa.array(values, pa.float32()), 2)


@pytest.mark.parametrize(
    ("columns", "reason"),
    [
        ({"id": [0, 1], "vector": GOOD[:2]}, "expected 3 vectors, got 2"),
        ({"id": [0, 1, 2, 3], "vector": [*GOOD, [1.0, 0.0]]}, "expected 3 vectors, got 4"),
        ({"id": [0, 1, 1], "vector": GOOD}, "IDs differ or repeat"),
        ({"id": [1, 2, 3], "vector": GOOD}, "IDs differ or repeat"),
        ({"id": ["0", "1", "2"], "vector": GOOD}, "must hold the IDs"),
        ({"id": [0, None, 2], "vector": GOOD}, "must hold the IDs"),
        ({"id": [0, 1, 2], "score": GOOD}, "must have the columns id and vector"),
        ({"id": [0, 1, 2], "vector": GOOD, "rank": [1, 2, 3]}, "must have the columns"),
        ({"id": [0, 1, 2], "vector": [1.0, 2.0, 3.0]}, "lists of floating-point numbers"),
        ({"id": [0, 1, 2], "vector": [[1], [2], [3]]}, "lists of floating-point numbers"),
        ({"id": [0, 1, 2], "vector": [[1.0], [1.0, 2.0], [1.0]]}, "the same length"),
        ({"id": [0, 1, 2], "vector": [[1.0], None, [1.0]]}, "the same length"),
        (
            {
                "id": [0, 1, 2],
                "vector": pa.array([[1.0, 1.0], None, [1.0, 1.0]], pa.list_(pa.float32(), 2)),
            },
            "the same length",
        ),
        (
            {"id": [0, 1, 2], "vector": pa.array([[], [], []], pa.list_(pa.float32()))},
            "same length",
        ),
        ({"id": [0, 1, 2], "vector": fixed([1, 0, None, 1, 1, 1])}, "missing values"),
        ({"id": [0, 1, 2], "vector": [[1.0], [float("nan")], [1.0]]}, "not finite"),
        ({"id": [0, 1, 2], "vector": [[1.0], [float("inf")], [1.0]]}, "not finite"),
        ({"id": [0, 1, 2], "vector": [[1.0], [0.0], [1.0]]}, "all zeros"),
        ({"id": [0, 1, 2], "vector": [[1.0] * 4097] * 3}, "at most 4096"),
    ],
)
def test_vectors_that_break_the_contract_are_refused(
    tmp_path: Path, columns: dict[str, object], reason: str
) -> None:
    path = tmp_path / "vectors.parquet"
    pq.write_table(pa.table(columns), path)

    with pytest.raises(InvalidPackage, match=reason) as raised:
        read_vectors(path, 3)

    assert cause_of(raised.value) is Outcome.INVALID_PACKAGE


def test_no_file_or_no_parquet_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "vectors.parquet"
    with pytest.raises(InvalidPackage, match="wrote no vectors file"):
        read_vectors(path, 3)
    path.write_text("x")
    with pytest.raises(InvalidPackage, match="not valid Parquet"):
        read_vectors(path, 3)


@pytest.mark.parametrize("kind", [pa.float16(), pa.float32(), pa.float64()])
def test_any_precision_is_scaled_to_length_1(tmp_path: Path, kind: pa.DataType) -> None:
    values = pa.array(np.array([3, 4, 0, 5, 8, 6], dtype=kind.to_pandas_dtype()))
    path = tmp_path / "vectors.parquet"
    vectors = pa.FixedSizeListArray.from_arrays(values, 2)
    pq.write_table(pa.table({"id": [1, 0, 2], "vector": vectors}), path)

    np.testing.assert_allclose(
        read_vectors(path, 3), np.array([[0, 1], [0.6, 0.8], [0.8, 0.6]]), rtol=1e-6
    )


def test_ranking_is_exact_and_ties_keep_the_order_given() -> None:
    random = np.random.default_rng(0)
    queries = random.normal(size=(300, 8)).astype(np.float32)
    passages = random.normal(size=(500, 8)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    passages /= np.linalg.norm(passages, axis=1, keepdims=True)
    passages[100:200] = passages[0]  # Many passages with the same text.
    queries[0] = passages[0]

    found = rank(Vectors(queries, passages), 20)

    # Pair by pair, so that equal passages get exactly equal scores.
    scores = (queries[:, None].astype(np.float64) * passages[None]).sum(axis=2)
    expected = np.argsort(-scores, axis=1, kind="stable")[:, :20]
    np.testing.assert_array_equal(found, expected)
    assert found[0].tolist() == [0, *range(100, 119)]


def test_ranking_fewer_passages_than_asked_for() -> None:
    vectors = Vectors(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0], [1.0, 0.0]]))
    assert rank(vectors, 10).tolist() == [[1, 0]]


@pytest.mark.parametrize(
    ("files", "reason"),
    [
        ({}, "has no encode.py"),
        ({"encode.py": "", "requirements.txt": ""}, "may not have a requirements.txt"),
    ],
)
def test_a_folder_that_is_no_encoder_package(
    tmp_path: Path, files: dict[str, str], reason: str
) -> None:
    for name, content in files.items():
        (tmp_path / name).write_text(content)
    with pytest.raises(PackageError, match=reason):
        build_encoder(tmp_path, "unused")


# The same contract with real images and containers, on a small image and without a GPU.

ENCODE = """
import argparse, os, socket, pyarrow as pa, pyarrow.parquet as pq
parser = argparse.ArgumentParser()
for name in ('--input', '--output', '--artifacts'):
    parser.add_argument(name)
args = parser.parse_args()
table = pq.read_table(args.input)
assert os.listdir('/data') == ['input.parquet']
assert open(args.artifacts + '/weights').read() == 'w' and os.listdir('/models') == ['tiny']
for path in (args.artifacts, '/models', '/data'):
    try:
        open(path + '/new', 'w')
    except OSError:
        continue
    raise SystemExit(path + ' is writable')
try:
    socket.create_connection(('1.1.1.1', 443), 3)
except OSError:
    pass
else:
    raise SystemExit('network')
ids = table['id'].to_pylist()
vectors = [[float(len(text)), 1.0] for text in table['text'].to_pylist()]
{change}
pq.write_table(pa.table({{'id': ids, 'vector': vectors}}), args.output)
"""

Encode = Callable[[str], Vectors]


@pytest.fixture
def encode(tmp_path: Path) -> Iterator[Encode]:
    """Builds a package with some lines added, and encodes with it."""
    tags: list[str] = []
    for name, file in (("models", "tiny"), ("fold", "weights")):
        (tmp_path / name).mkdir()
        (tmp_path / name / file).write_text("w")

    def encode(change: str) -> Vectors:
        base = prepare_environment(f"pyarrow=={pa.__version__}\n", Limits(2048, 2, 600))
        folder = tmp_path / uuid4().hex
        folder.mkdir()
        (folder / "encode.py").write_text(ENCODE.format(change=change))
        tags.append(f"mlteam-test:{uuid4().hex}")
        package = build_encoder(folder, tags[-1], base)
        encoder = Encoder(DockerWorker(), tmp_path / "work", LIMITS, tmp_path / "models", gpu=False)
        return encoder.encode(package, tmp_path / "fold", queries=["aaa"], passages=["a", "aa"])

    yield encode
    subprocess.run(["docker", "image", "rm", "--force", *tags], capture_output=True)


@pytest.mark.slow
def test_a_real_package_encodes(encode: Encode) -> None:
    vectors = encode("")

    np.testing.assert_allclose(vectors.queries, np.array([[3, 1]]) / np.sqrt(10), rtol=1e-6)
    np.testing.assert_allclose(vectors.passages[0], np.array([1, 1]) / np.sqrt(2), rtol=1e-6)


@pytest.mark.slow
def test_a_real_package_with_a_wrong_count_is_invalid(encode: Encode) -> None:
    with pytest.raises(InvalidPackage, match="expected 3 vectors, got 2"):
        encode("ids.pop(); vectors.pop()")
