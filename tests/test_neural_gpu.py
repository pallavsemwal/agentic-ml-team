"""The baseline fine-tune on a real GPU, on a tiny corpus: ``uv run pytest -m gpu``.

Needs what ``test_encoders_gpu`` needs.
"""

import subprocess
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pytest

from agentic_ml_team import neural
from agentic_ml_team.encoders import Encoder, rank
from agentic_ml_team.gpu_check import LIMITS
from agentic_ml_team.packages import build_encoder, neural_base_image
from agentic_ml_team.worker import DockerWorker, Job, JobState, run_job
from test_encoders_gpu import MODELS

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

TOPICS = ["bonds", "taxes", "gold", "rent", "cars", "wine", "chess", "tea"]


def test_a_fit_leaves_a_model_that_encode_accepts(tmp_path: Path) -> None:
    ids = [str(number) for number in range(len(TOPICS))]
    data = neural.RetrievalData(
        queries=pa.table({"query_id": ids, "text": [f"What about {t}?" for t in TOPICS]}),
        pairs=pa.table({"query_id": ids, "passage_id": ids, "relevance": [1] * len(ids)}),
        corpus=pa.table({"passage_id": ids, "text": [f"All about {t}." for t in TOPICS]}),
    )
    neural.write_training_data(data, ids, tmp_path / "data")
    settings = neural.NeuralSettings(epochs=2, batch=4, time_limit_s=120)
    (tmp_path / "package").mkdir()
    for name, content in neural.with_runner(neural.baseline_files(settings, seed=0)).items():
        (tmp_path / "package" / name).write_text(content, encoding="utf-8")
    job = Job(
        f"mlteam-test-{uuid4()}",
        neural_base_image(),
        neural.command(settings.time_limit_s),
        tmp_path / "data",
        tmp_path / "output",
        replace(LIMITS, timeout_s=settings.time_limit_s + neural.OVERHEAD_S),
        package=tmp_path / "package",
        gpu=True,
        models=MODELS.resolve(),
    )

    status, logs = run_job(DockerWorker(), job)

    assert status.state is JobState.SUCCEEDED, logs
    assert neural.fit_problem(tmp_path / "output", settings.time_limit_s) is None
    report = neural.read_report(tmp_path / "output")
    assert report is not None and report.peak_vram_mb is not None and report.peak_vram_mb > 100
    tag = f"mlteam-test:{uuid4().hex}"
    try:
        package = build_encoder(neural.BASELINE, tag)
        encoder = Encoder(DockerWorker(), tmp_path / "work", LIMITS, MODELS.resolve())
        vectors = encoder.encode(
            package,
            tmp_path / "output" / "package",
            queries=data.queries["text"].to_pylist(),
            passages=data.corpus["text"].to_pylist(),
        )
        assert rank(vectors, 1)[:, 0].tolist() == list(range(len(TOPICS)))
    finally:
        subprocess.run(["docker", "image", "rm", "--force", tag], capture_output=True)
