"""GPU jobs and the model cache, without a GPU or Docker. ``mlteam gpu-check`` is the real thing."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from agentic_ml_team import gpu_check, worker
from agentic_ml_team.local import LocalPackages, LocalWorker
from agentic_ml_team.model_cache import (
    MODELS,
    ModelCacheError,
    PinnedModel,
    cached_model,
    fetch_model,
)
from agentic_ml_team.packages import neural_image_tag
from agentic_ml_team.worker import (
    DockerWorker,
    Job,
    JobState,
    JobStatus,
    Limits,
    WorkerError,
    run_job,
)
from test_links import link

LIMITS = Limits(512, 1, 60)


def make_job(tmp_path: Path, *, gpu: bool = False, models: Path | None = None) -> Job:
    data = tmp_path / "data.txt"
    data.write_text("x")
    command = ("python", "-c", "pass")
    return Job("job", "image", command, data, tmp_path / "out", LIMITS, gpu=gpu, models=models)


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_only_a_gpu_job_gets_the_gpu_and_the_model_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(worker, "_user", lambda: "1000:1000")
    drivers = "/usr/lib/wsl/drivers"
    models = tmp_path / "models"
    models.mkdir()

    plain = worker._create_args(make_job(tmp_path))
    neural = worker._create_args(make_job(tmp_path, gpu=True, models=models))

    added = [argument for argument in neural if argument not in plain]
    assert added == [
        f"--mount=type=bind,source={models},target=/models,readonly",
        "--gpus=all",
        "--label=mlteam.gpu=1",
        # Docker Desktop leaves out a driver file that CUDA needs.
        *(
            [f"--mount=type=bind,source={drivers},target={drivers},readonly"]
            if platform == "win32"
            else []
        ),
    ]
    assert [argument for argument in neural if argument in plain] == plain
    assert "--network=none" in neural


class FakeDocker:
    """Answers for a Docker with these GPU jobs running, and keeps what it is asked."""

    def __init__(self, *running: str) -> None:
        self.running = running
        self.commands: list[str] = []

    def __call__(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        self.commands.append(args[0])
        if args[:2] == ("container", "inspect"):
            return subprocess.CompletedProcess(args, 1, "Error: No such container")
        output = "\n".join(self.running) if args[0] == "ps" else ""
        return subprocess.CompletedProcess(args, 0, output)


def test_a_second_gpu_job_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    docker = FakeDocker("first")
    monkeypatch.setattr(worker, "docker", docker)

    with pytest.raises(WorkerError, match="in use by job first"):
        DockerWorker().submit(make_job(tmp_path, gpu=True))
    assert "create" not in docker.commands

    DockerWorker().submit(make_job(tmp_path))  # Needs no GPU, so it is not held up.
    assert docker.commands[-2:] == ["create", "start"]


def test_a_gpu_job_starts_when_the_gpu_is_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker = FakeDocker()
    monkeypatch.setattr(worker, "docker", docker)

    DockerWorker().submit(make_job(tmp_path, gpu=True))

    assert docker.commands[-2:] == ["create", "start"]


def test_a_linked_model_cache_is_refused(tmp_path: Path) -> None:
    (tmp_path / "secret").mkdir()
    models = tmp_path / "models"
    link(models, tmp_path / "secret")

    with pytest.raises(WorkerError, match="models folder of job job is a link"):
        worker.refuse_links(make_job(tmp_path, models=models))


def test_a_local_job_finds_the_model_cache(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    (models / "weights").write_text("w", encoding="utf-8")
    data = tmp_path / "data.txt"
    data.write_text("x")
    code = "import os, sys; print(open(sys.argv[1]).read(), os.environ['MLTEAM_JOB_MODELS'])"
    command = ("python", "-c", code, "/models/weights")
    job = Job("job", "unused", command, data, tmp_path / "out", LIMITS, models=models)

    status, logs = run_job(LocalWorker(tmp_path / "l", LocalPackages(tmp_path / "l")), job)

    assert status.state is JobState.SUCCEEDED, logs
    assert logs.split() == ["w", str(models)]


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> PinnedModel:
    """A listed model with two small files, and no waiting between tries."""
    hashes = {name: hashlib.sha256(name.encode()).hexdigest() for name in ("a.json", "1/b.json")}
    model = PinnedModel("owner/tiny", "abc", "MIT", hashes)
    monkeypatch.setitem(MODELS, "tiny", model)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    return model


def hub(lost: int = 0, wrong: str = "") -> httpx.MockTransport:
    """A stand-in for Hugging Face that sends each file's name as its content. It loses the first
    ``lost`` connections.
    """
    left = [lost]

    def answer(request: httpx.Request) -> httpx.Response:
        if left[0]:
            left[0] -= 1
            raise httpx.ConnectError("reset")
        prefix = "/owner/tiny/resolve/abc/"
        assert request.url.path.startswith(prefix)
        name = request.url.path.removeprefix(prefix)
        return httpx.Response(200, content=b"other" if name == wrong else name.encode())

    return httpx.MockTransport(answer)


def test_a_model_is_fetched_at_its_revision(tmp_path: Path, tiny: PinnedModel) -> None:
    fetched = fetch_model(tmp_path / "models", "tiny", timeout_s=5, transport=hub(lost=3))

    assert fetched.files == tiny.files
    assert (cached_model(tmp_path / "models", "tiny") / "1" / "b.json").read_text() == "1/b.json"
    record = json.loads((tmp_path / "models" / "tiny.mlteam.json").read_text(encoding="utf-8"))
    assert (record["revision"], record["license"]) == ("abc", "MIT")


def test_a_file_with_a_wrong_hash_is_not_kept(tmp_path: Path, tiny: PinnedModel) -> None:
    with pytest.raises(ModelCacheError, match=r"1/b\.json of tiny is not the file mlteam knows"):
        fetch_model(tmp_path / "models", "tiny", timeout_s=5, transport=hub(wrong="1/b.json"))

    assert list((tmp_path / "models").iterdir()) == []


def test_giving_up_on_a_lost_connection(tmp_path: Path, tiny: PinnedModel) -> None:
    with pytest.raises(ModelCacheError, match="ConnectError"):
        fetch_model(tmp_path / "models", "tiny", timeout_s=5, transport=hub(lost=1000))


def test_a_changed_or_missing_model_is_not_used(tmp_path: Path, tiny: PinnedModel) -> None:
    models = tmp_path / "models"
    with pytest.raises(ModelCacheError, match="mlteam models fetch tiny"):
        cached_model(models, "tiny")
    fetch_model(models, "tiny", timeout_s=5, transport=hub())
    (models / "tiny" / "a.json").write_text("changed")
    with pytest.raises(ModelCacheError, match="has changed"):
        cached_model(models, "tiny")


def test_a_model_that_is_not_listed_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ModelCacheError, match="not a model mlteam may use"):
        fetch_model(tmp_path, "someone/fiqa-finetuned", timeout_s=5)


class SmokeWorker:
    """Runs no job: leaves the report that the test gives it."""

    sandboxed = True

    def __init__(self, report: str | None) -> None:
        self.report = report
        self.job: Job | None = None

    def submit(self, job: Job) -> str:
        self.job = job
        assert len(job.data.read_text(encoding="utf-8").splitlines()) == 10_000
        job.output.mkdir()
        if self.report is not None:
            (job.output / "report.json").write_text(self.report, encoding="utf-8")
        return job.name

    def status(self, job_id: str) -> JobStatus:
        if self.report is None:
            return JobStatus(JobState.FAILED, "exited with code 1")
        return JobStatus(JobState.SUCCEEDED, runtime_s=12.34)

    def logs(self, job_id: str) -> str | None:
        return "the job has no GPU"

    def cancel(self, job_id: str) -> None: ...

    def remove(self, job_id: str) -> None: ...


def test_the_smoke_job_asks_for_the_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_check, "cached_model", lambda *_: tmp_path)
    stub = SmokeWorker('{"gpu": "RTX"}')

    report = gpu_check.gpu_check(stub, "image", tmp_path)

    assert report == {"gpu": "RTX", "job_s": 12.3}
    assert stub.job is not None
    assert stub.job.gpu and stub.job.models == tmp_path and stub.job.hosts == ()


def test_a_failed_smoke_job_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_check, "cached_model", lambda *_: tmp_path)

    with pytest.raises(gpu_check.GpuCheckError, match=r"exited with code 1\nthe job has no GPU"):
        gpu_check.gpu_check(SmokeWorker(None), "image", tmp_path)


def test_every_neural_requirement_is_pinned_with_a_hash() -> None:
    folder = Path(worker.__file__).parent / "package_base"
    text = (folder / "neural-requirements.txt").read_text(encoding="utf-8").replace("\\\n", " ")
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    assert lines and all("==" in line and "--hash=sha256:" in line for line in lines)
    assert neural_image_tag().startswith("mlteam-neural:")
