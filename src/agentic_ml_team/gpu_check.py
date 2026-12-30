"""``mlteam gpu-check``: a smoke job that shows whether, and how fast, a job can use the GPU."""

import json
import random
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.model_cache import BGE_SMALL, cached_model
from agentic_ml_team.untrusted import is_plain_file
from agentic_ml_team.worker import Job, JobState, Limits, Worker, run_job

# Room for PyTorch with CUDA, within the 8 GB that WSL has on the PC this is for.
LIMITS = Limits(memory_mb=6144, cpus=4, timeout_s=900)
PASSAGES = 10_000
_WORDS_EACH = 132  # The mean length of a FiQA passage.
_MAX_TOKENS = 256
_BATCH = 128
_JOB = Path(__file__).parent / "gpu_smoke"
_WORDS = (  # Made up into passages.
    "the a of to and in for is on that with as if you your it are be have can will not or from "
    "stock bond fund market price share dividend tax income loan mortgage interest rate credit "
    "bank account cash risk return invest trade option company value growth pay debt cost year "
    "retirement savings insurance capital gain loss portfolio broker index yield currency"
)


class GpuCheckError(MlteamError):
    """The smoke job did not pass."""


def gpu_check(worker: Worker, image: str, models_dir: Path) -> dict[str, Any]:
    """Encode made-up passages of FiQA's length, and return the job's report with its run time."""
    cached_model(models_dir, BGE_SMALL)
    with tempfile.TemporaryDirectory(prefix="mlteam-gpu-", ignore_cleanup_errors=True) as work:
        folder = Path(work).resolve()
        data = folder / "passages.txt"
        words = random.Random(0)
        lines = (" ".join(words.choices(_WORDS.split(), k=_WORDS_EACH)) for _ in range(PASSAGES))
        data.write_text("\n".join(lines), encoding="utf-8")
        command = ("python", "/package/smoke.py", BGE_SMALL, str(_MAX_TOKENS), str(_BATCH))
        job = Job(
            f"mlteam-gpu-check-{uuid4()}",
            image,
            command,
            data,
            folder / "output",
            LIMITS,
            package=_JOB,
            gpu=True,
            models=models_dir.resolve(),
        )
        status, logs = run_job(worker, job)
        if status.state is not JobState.SUCCEEDED:
            raise GpuCheckError(f"the smoke job {status.reason}\n{logs.strip()[-2000:]}".strip())
        written = folder / "output" / "report.json"
        if not is_plain_file(written):
            raise GpuCheckError("the smoke job left no report")
        report: dict[str, Any] = json.loads(written.read_text(encoding="utf-8"))
    return report | {"job_s": round(status.runtime_s, 1)}
