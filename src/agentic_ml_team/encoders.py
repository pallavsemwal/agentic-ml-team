"""The evaluator for encoder packages: runs ``encode``, checks the vectors and ranks passages.

- An encoder package is a Docker image with an ``encode`` command (contract v3, ADR 0004), run as
  ``encode --input <parquet> --output <parquet>``, and with ``--artifacts <folder>``, read-only, if
  training left a model. The pretrained models are at ``/models``, read-only.
- The input holds ``id``, ``text`` and ``role``, which is ``query`` or ``passage``. The IDs are row
  numbers of a new shuffle each time, not the dataset's own. It has no labels, split or fold.
- The output must hold ``id`` and ``vector``: one vector for each input row, in any order, all
  of one length.
- The package only encodes. The evaluator ranks the passages itself, by exact cosine similarity.
"""

import gc
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from agentic_ml_team.evaluator import InvalidPackage, run_package
from agentic_ml_team.untrusted import is_plain_file
from agentic_ml_team.worker import Job, Limits, Worker

QUERY = "query"
PASSAGE = "passage"

# More than any model that fits the GPU gives. It bounds the memory that a package can make us use.
_MAX_DIMENSIONS = 4096


@dataclass(frozen=True)
class Vectors:
    """Unit vectors, a row for each text in the order it was given."""

    queries: np.ndarray
    passages: np.ndarray


class Encoder:
    """Runs encoder packages. ``models_dir`` is the model cache. Without ``gpu`` the package gets no
    GPU, which is for tests.
    """

    def __init__(
        self, worker: Worker, work_dir: Path, limits: Limits, models_dir: Path, *, gpu: bool = True
    ) -> None:
        self._worker = worker
        self._work_dir = work_dir
        self._limits = limits
        self._models_dir = models_dir
        self._gpu = gpu

    def encode(
        self,
        package: str,
        artifacts: Path | None,
        *,
        queries: Sequence[str],
        passages: Sequence[str],
    ) -> Vectors:
        """Encode the texts with the package, and with what training left if ``artifacts`` is given.
        Raises ``InvalidPackage`` if what it wrote breaks the contract.
        """
        texts = [*queries, *passages]
        roles = [QUERY] * len(queries) + [PASSAGE] * len(passages)
        # New each time, so that a package cannot tell from a row's place what it is.
        shuffle = np.random.default_rng().permutation(len(texts))
        table = pa.table(
            {
                "id": pa.array(range(len(texts)), pa.int64()),
                "text": pa.array(texts, pa.string()).take(pa.array(shuffle)),
                "role": pa.array(roles, pa.string()).take(pa.array(shuffle)),
            }
        )
        self._work_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="encoding-", dir=self._work_dir, ignore_cleanup_errors=True
        ) as folder:
            source, output = Path(folder) / "input.parquet", Path(folder) / "output"
            pq.write_table(table, source)
            del table
            free_memory()
            command = ["encode", "--input", "/data/input.parquet"]
            command += ["--output", "/output/vectors.parquet"]
            if artifacts is not None:
                command += ["--artifacts", "/package"]
            job = Job(
                f"mlteam-encoding-{uuid4()}",
                package,
                tuple(command),
                source,
                output,
                self._limits,
                package=artifacts,
                gpu=self._gpu,
                models=self._models_dir,
            )
            run_package(self._worker, job)
            shuffled = read_vectors(output / "vectors.parquet", len(texts))
        vectors = np.empty_like(shuffled)
        vectors[shuffle] = shuffled
        return Vectors(vectors[: len(queries)], vectors[len(queries) :])


def free_memory() -> None:
    """Give memory that Arrow has finished with back to the system. It keeps it for later, which can
    be half a GB for a large corpus, and the job that comes next needs it more.
    """
    gc.collect()
    pa.default_memory_pool().release_unused()


def read_vectors(path: Path, rows: int) -> np.ndarray:
    """Read the vector of each ID in order, scaled to length 1. Refuses what is missing, repeated,
    not finite, of another length or all zeros.
    """
    if not is_plain_file(path):
        raise InvalidPackage("the encoder package wrote no vectors file")
    try:
        with pq.ParquetFile(path) as file:
            columns = sorted(file.schema_arrow.names)
            if columns != ["id", "vector"]:
                raise InvalidPackage(f"vectors must have the columns id and vector, not {columns}")
            if file.metadata.num_rows != rows:
                raise InvalidPackage(f"expected {rows} vectors, got {file.metadata.num_rows}")
            kind = file.schema_arrow.field("vector").type
            if not _is_list(kind) or not pa.types.is_floating(kind.value_type):
                raise InvalidPackage(
                    f"vector must hold lists of floating-point numbers, not {kind}"
                )
            if pa.types.is_fixed_size_list(kind) and kind.list_size > _MAX_DIMENSIONS:
                raise _too_long(kind.list_size)
            table = file.read().combine_chunks()
    except (pa.ArrowException, OSError) as error:
        raise InvalidPackage("the vectors file is not valid Parquet") from error

    ids = table.column("id")
    if not pa.types.is_integer(ids.type) or ids.null_count:
        raise InvalidPackage("id must hold the IDs from the input")
    order = pc.sort_indices(ids)
    if not np.array_equal(ids.take(order).to_numpy(), np.arange(rows)):
        raise InvalidPackage("vectors do not match the input rows: IDs differ or repeat")

    column = table.column("vector")
    lengths = pc.unique(pc.list_value_length(column)).to_pylist()
    if column.null_count or len(lengths) != 1 or not lengths[0]:
        raise InvalidPackage("every vector must be there, and all must have the same length")
    [size] = lengths
    if size > _MAX_DIMENSIONS:
        raise _too_long(size)
    values = pc.list_flatten(column.take(order))
    if values.null_count:
        raise InvalidPackage("the vectors contain missing values")
    vectors = values.to_numpy().astype(np.float32).reshape(rows, size)
    if not np.isfinite(vectors).all():
        raise InvalidPackage("the vectors contain values that are not finite numbers")
    # In 64 bits, where the squares of 32-bit numbers can neither overflow nor vanish.
    norms = np.sqrt(np.einsum("ij,ij->i", vectors, vectors, dtype=np.float64))
    if not norms.all():
        raise InvalidPackage("a vector is all zeros, which has no direction to compare")
    unit: np.ndarray = (vectors / norms[:, None]).astype(np.float32)
    return unit


def _is_list(kind: pa.DataType) -> bool:
    return bool(
        pa.types.is_list(kind) or pa.types.is_large_list(kind) or pa.types.is_fixed_size_list(kind)
    )


def _too_long(size: int) -> InvalidPackage:
    return InvalidPackage(f"vectors may have at most {_MAX_DIMENSIONS} numbers, not {size}")


def rank(vectors: Vectors, k: int) -> np.ndarray:
    """The ``k`` passages most similar to each query, best first, as row numbers of the passages.

    This is an exact search over every passage. Of passages that are equally similar, such as two
    with the same text, the one given first comes first.
    """
    # Each different vector is scored once. A matrix product can give two equal rows scores that
    # differ in the last digit, by where they are in the matrix, and then they would not tie.
    places: dict[bytes, int] = {}
    same = [places.setdefault(vector.tobytes(), len(places)) for vector in vectors.passages]
    first = np.unique(same, return_index=True)[1]
    different = vectors.passages[first].T
    count = len(vectors.passages)
    k = min(k, count)
    ranked = np.empty((len(vectors.queries), k), dtype=np.int64)
    for start in range(0, len(ranked), _QUERIES_AT_A_TIME):
        block = (vectors.queries[start : start + _QUERIES_AT_A_TIME] @ different)[:, same]
        for row, scores in enumerate(block, start):
            # Everything that ties with the last place takes part, so the order given decides.
            least = np.partition(scores, count - k)[count - k]
            found = np.flatnonzero(scores >= least)
            ranked[row] = found[np.argsort(-scores[found], kind="stable")[:k]]
    return ranked


_QUERIES_AT_A_TIME = 256
