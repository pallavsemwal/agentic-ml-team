"""mlteam's own bge-small package on a real GPU: ``uv run pytest -m gpu``.

Needs an NVIDIA GPU, Docker and the model cache (``mlteam models fetch bge-small-en-v1.5``), found
in ``MLTEAM_MODELS_DIR`` or in ``models/`` of this checkout.
"""

import os
import shutil
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

from agentic_ml_team import encoders
from agentic_ml_team.encoders import Encoder, rank
from agentic_ml_team.evaluator import InvalidPackage
from agentic_ml_team.gpu_check import LIMITS
from agentic_ml_team.model_cache import BGE_SMALL, cached_model
from agentic_ml_team.packages import build_encoder
from agentic_ml_team.worker import DockerWorker

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

# Read here, because tests do not see the developer's settings.
MODELS = Path(os.environ.get("MLTEAM_MODELS_DIR") or Path(__file__).parent.parent / "models")
PACKAGE = Path(encoders.__file__).parent / "neural_baseline"


def test_untrained_bge_small_passes_and_a_wrong_count_does_not(tmp_path: Path) -> None:
    cached_model(MODELS, BGE_SMALL)
    encoder = Encoder(DockerWorker(), tmp_path / "work", LIMITS, MODELS.resolve())
    queries = ["What is a good way to save for retirement?", "How are stock dividends taxed?"]
    passages = [
        "Qualified dividends are taxed at the lower long-term capital gains rate.",
        "",  # FiQA has passages without text.
        "Put money in a 401(k) or an IRA early, so that it compounds until you retire.",
        "The recipe needs two eggs and a cup of flour.",
    ]
    tags = [f"mlteam-test:{uuid4().hex}" for _ in range(2)]
    try:
        package = build_encoder(PACKAGE, tags[0])
        vectors = encoder.encode(package, None, queries=queries, passages=passages)
        assert vectors.queries.shape == (2, 384)
        assert rank(vectors, 1).tolist() == [[2], [0]]

        broken = tmp_path / "broken"
        shutil.copytree(PACKAGE, broken)
        code = (broken / "encode.py").read_text(encoding="utf-8")
        whole = 'pa.table({"id": table["id"], "vector": column})'
        assert code.count(whole) == 1
        (broken / "encode.py").write_text(code.replace(whole, f"{whole}[1:]"), encoding="utf-8")
        with pytest.raises(InvalidPackage, match="expected 6 vectors, got 5"):
            package = build_encoder(broken, tags[1])
            encoder.encode(package, None, queries=queries, passages=passages)
    finally:
        subprocess.run(["docker", "image", "rm", "--force", *tags], capture_output=True)
