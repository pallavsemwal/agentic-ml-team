"""The Modal backend, against a made-up Modal. No test reaches the real one.

The fakes refuse a call that the installed SDK would not take. ``mlteam gpu-check --on modal`` is
the real thing, and only the operator runs it.
"""

import inspect
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import modal
import modal.exception
import pytest
from modal.types import FileEntryType, SandboxState, SandboxTerminationReason
from pydantic import SecretStr
from sqlalchemy import Engine
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from agentic_ml_team import cli, gpu_check, jobs, modal_worker, packages
from agentic_ml_team.config import ConfigError, Settings
from agentic_ml_team.execution import Executor
from agentic_ml_team.modal_worker import ModalWorker, RoutedWorker, usd_per_hour
from agentic_ml_team.packages import neural_image_tag, neural_recipe
from agentic_ml_team.worker import Job, JobState, JobStatus, Limits, WorkerError
from test_links import link
from test_spend import Desk

SECRET = "as-made-up-secret"
Reason = SandboxTerminationReason


@dataclass
class FakeVolume:
    files: dict[str, bytes] = field(default_factory=dict)
    links: set[str] = field(default_factory=set)
    options: dict[str, Any] = field(default_factory=dict)

    def with_mount_options(self, **options: Any) -> "FakeVolume":
        inspect.signature(modal.Volume.with_mount_options).bind(None, **options)
        return replace(self, options=options)  # With the same files.

    @contextmanager
    def batch_upload(self, force: bool = False) -> Iterator[Any]:
        def put_file(source: Path, target: str) -> None:
            self.files[target.strip("/")] = Path(source).read_bytes()

        def put_directory(source: Path, target: str) -> None:
            for path in Path(source).rglob("*"):
                if path.is_file():
                    self.files[path.relative_to(source).as_posix()] = path.read_bytes()

        yield SimpleNamespace(put_file=put_file, put_directory=put_directory)

    def listdir(self, path: str, *, recursive: bool = False) -> list[Any]:
        kinds = {name: FileEntryType.FILE for name in self.files}
        kinds |= dict.fromkeys(self.links, FileEntryType.SYMLINK)
        kinds |= {name.split("/")[0]: FileEntryType.DIRECTORY for name in kinds if "/" in name}
        return [
            SimpleNamespace(path=name, type=kind, size=len(self.files.get(name, b"")))
            for name, kind in kinds.items()
        ]

    def read_file(self, path: str) -> Iterator[bytes]:
        if path not in self.files:
            raise modal.exception.NotFoundError(f"no {path}")
        content = self.files[path]
        yield content[:3]
        yield content[3:]


@dataclass
class FakeSandbox:
    object_id: str
    args: tuple[str, ...]
    options: dict[str, Any]
    state: SandboxState = SandboxState.CREATED
    reason: SandboxTerminationReason | None = None
    code: int | None = None
    message: str | None = None
    since: datetime = field(default_factory=lambda: datetime.now(UTC))

    def status(self) -> Any:
        return SimpleNamespace(
            state=self.state, since=self.since, exit_code=self.code, message=self.message,
            termination_reason=self.reason,
            termination_reason_name=None if self.reason is None else self.reason.value,
        )  # fmt: skip

    def terminate(self, *, wait: bool = False) -> None:
        if self.state is not SandboxState.TERMINATED:
            self.end(Reason.USER_TERMINATED, 137)

    def run(self, seconds_ago: float = 0) -> None:
        self.state = SandboxState.READY
        self.since = datetime.now(UTC) - timedelta(seconds=seconds_ago)

    def end(self, reason: SandboxTerminationReason, code: int | None = None) -> None:
        self.state, self.reason, self.code = SandboxState.TERMINATED, reason, code
        self.since = datetime.now(UTC)


class FakeModal:
    """What an account at Modal holds."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.volumes: dict[str, FakeVolume] = {}
        self.sandboxes: list[FakeSandbox] = []
        self.credentials: list[tuple[str, str]] = []
        self.built: list[dict[str, bytes]] = []
        self.broken = 0  # How many questions about a Sandbox get no answer.
        self.lose_reply = False  # The next Sandbox is made, and its reply is lost.
        self.gpu_free = Event()  # Until then, a Sandbox is made but the SDK does not return it.
        self.gpu_free.set()

        def replace_call(owner: Any, name: str, fake: Callable[..., Any]) -> None:
            real = inspect.signature(getattr(owner, name))
            # The SDK's class methods show their ``cls`` too.
            takes = [one for one in real.parameters.values() if one.name != "cls"]
            real = real.replace(parameters=takes)

            def call(*args: Any, **options: Any) -> Any:
                real.bind(*args, **options)
                return fake(*args, **options)

            monkeypatch.setattr(owner, name, call)

        replace_call(modal.Client, "from_credentials", self._connect)
        replace_call(modal.App, "lookup", lambda name, **_: name)
        replace_call(modal.Image, "from_dockerfile", self._image)
        replace_call(modal.Volume, "from_name", self._volume)
        replace_call(modal.Sandbox, "create", self._create)
        replace_call(modal.Sandbox, "from_id", self._from_id)
        replace_call(modal.Sandbox, "from_name", self._from_name)
        objects = SimpleNamespace(delete=lambda name, **_: self.volumes.pop(name, None))
        monkeypatch.setattr(modal.Volume, "objects", objects)

    def _connect(self, *token: str) -> str:
        self.credentials.append((token[0], token[1]))
        return "client"

    def _image(self, path: Path, *, context_dir: Path) -> Any:
        files = {file.name: file.read_bytes() for file in Path(context_dir).iterdir()}
        return SimpleNamespace(build=lambda app: self.built.append(files) or "image")  # type: ignore[func-returns-value]

    def _volume(self, name: str, **_: Any) -> FakeVolume:
        return self.volumes.setdefault(name, FakeVolume())

    def _create(self, *args: str, **options: Any) -> FakeSandbox:
        if any(one.options["name"] == options["name"] for one in self.sandboxes):
            raise modal.exception.AlreadyExistsError(options["name"])
        self.sandboxes.append(FakeSandbox(f"sb-{len(self.sandboxes)}", args, options))
        if self.lose_reply:
            self.lose_reply = False
            raise modal.exception.ConnectionError("no reply")
        made = self.sandboxes[-1]
        assert self.gpu_free.wait(30)
        return made

    def _answer(self) -> None:
        if self.broken:
            self.broken -= 1
            raise modal.exception.ConnectionError("no answer")

    def _from_id(self, sandbox_id: str, **_: Any) -> Any:
        [found] = [one for one in self.sandboxes if one.object_id == sandbox_id]

        def status() -> Any:
            self._answer()
            return found.status()

        return SimpleNamespace(object_id=sandbox_id, status=status, terminate=found.terminate)

    def _from_name(self, app: str, name: str, **options: Any) -> Any:
        for one in self.sandboxes:
            ended = one.state is SandboxState.TERMINATED
            if one.options["name"] == name and (options.get("include_terminated") or not ended):
                return self._from_id(one.object_id)
        raise modal.exception.NotFoundError(name)


@pytest.fixture
def cloud(monkeypatch: pytest.MonkeyPatch) -> FakeModal:
    monkeypatch.setattr(modal_worker, "_STATUS_KEPT_S", 0)
    return FakeModal(monkeypatch)


@pytest.fixture
def worker(cloud: FakeModal, tmp_path: Path) -> ModalWorker:
    return make_worker(tmp_path)


def make_worker(tmp_path: Path) -> ModalWorker:
    return ModalWorker(tmp_path / "jobs", "ak-made-up", SECRET, "L4", wait=lambda _: None)


@pytest.fixture
def job(tmp_path: Path) -> Job:
    for name in ("data", "package", "models"):
        (tmp_path / name).mkdir()
    (tmp_path / "data" / "corpus.parquet").write_bytes(b"corpus")
    (tmp_path / "package" / "train.py").write_bytes(b"train")
    (tmp_path / "models" / "bge").mkdir()
    (tmp_path / "models" / "bge" / "weights").write_bytes(b"weights")
    return Job(
        "mlteam-run-x1-cv-f0-s0-a1",
        neural_image_tag(),
        ("python", "/package/train.py"),
        tmp_path / "data",
        tmp_path / "out",
        Limits(3072, 4, 600),
        package=tmp_path / "package",
        gpu=True,
        models=tmp_path / "models",
    )


def finish(cloud: FakeModal, files: dict[str, bytes] | None = None, code: int = 0) -> None:
    """End the latest job as the script in its Sandbox does."""
    sandbox = cloud.sandboxes[-1]
    left = {".mlteam.log": b"trained\n", ".mlteam.done": b"0\n"} | (files or {})
    output(cloud).files.update(left)
    sandbox.end(Reason.EXITED if code == 0 else Reason.FAILED, code)


def output(cloud: FakeModal) -> FakeVolume:
    return cloud.volumes[f"{cloud.sandboxes[-1].options['name']}-output"]


# What a job gets.


def test_a_job_has_no_network_no_keys_and_read_only_inputs(
    cloud: FakeModal, worker: ModalWorker, job: Job
) -> None:
    worker.submit(job)
    [sandbox] = cloud.sandboxes
    options = sandbox.options
    assert options["block_network"] is True
    assert options["gpu"] == "L4"
    assert (options["cpu"], options["memory"]) == ((2, 2), (3072, 3072))  # Asked for, and limits.
    assert options["timeout"] > 600
    assert not {"secrets", "env", "include_oidc_identity_token", "encrypted_ports"} & set(options)
    assert SECRET not in str(sandbox)
    mounts = options["volumes"]
    assert set(mounts) == {"/data", "/package", "/models", "/output"}
    read_only = {path for path, one in mounts.items() if one.options.get("read_only")}
    assert read_only == {"/data", "/package", "/models"}
    assert mounts["/data"].files == {"corpus.parquet": b"corpus"}
    assert mounts["/package"].files == {"train.py": b"train"}
    assert mounts["/models"].files["bge/weights"] == b"weights"
    assert sandbox.args[:2] == ("sh", "-c")
    assert sandbox.args[3:] == ("mlteam", "600", "python", "/package/train.py")
    assert cloud.credentials == [("ak-made-up", SECRET)]


def test_data_that_is_one_file_keeps_its_name(
    cloud: FakeModal, worker: ModalWorker, job: Job
) -> None:
    worker.submit(replace(job, data=job.data / "corpus.parquet"))
    assert cloud.sandboxes[0].options["volumes"]["/data"].files == {"corpus.parquet": b"corpus"}


def test_the_model_cache_is_uploaded_once(
    cloud: FakeModal, worker: ModalWorker, job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker.submit(job)
    [name] = [name for name in cloud.volumes if name.startswith("mlteam-models-")]
    cloud.volumes[name].files["bge/weights"] = b"as uploaded"
    worker.submit(replace(job, name="second"))
    assert cloud.volumes[name].files["bge/weights"] == b"as uploaded"
    # An upload that broke off has no mark, and is made again.
    del cloud.volumes[name].files[".mlteam.done"]
    worker.submit(replace(job, name="third"))
    assert cloud.volumes[name].files["bge/weights"] == b"weights"
    assert job.models is not None
    (job.models / "bge" / "weights").write_bytes(b"others")
    worker.submit(replace(job, name="fourth"))
    assert len([one for one in cloud.volumes if one.startswith("mlteam-models-")]) == 2


def test_the_image_is_the_one_that_docker_builds(cloud: FakeModal, worker: ModalWorker) -> None:
    assert worker.prepare() == neural_image_tag()
    worker.prepare()
    [files] = cloud.built
    assert files == neural_recipe()
    recipe = files["Dockerfile"].decode()
    assert "--mount" not in recipe and "@sha256:" in recipe and "--require-hashes" in recipe


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"gpu": False}, "not a neural GPU job"),
        ({"image": "another"}, "not a neural GPU job"),
        ({"hosts": ("pypi.org",)}, "needs the network"),
    ],
)
def test_other_jobs_are_refused(
    cloud: FakeModal, worker: ModalWorker, job: Job, change: dict[str, Any], message: str
) -> None:
    with pytest.raises(WorkerError, match=message):
        worker.submit(replace(job, **change))
    assert not cloud.sandboxes


def test_a_linked_folder_is_not_uploaded(
    cloud: FakeModal, worker: ModalWorker, job: Job, tmp_path: Path
) -> None:
    (tmp_path / "private").mkdir()
    link(tmp_path / "linked", tmp_path / "private")
    with pytest.raises(WorkerError, match="is a link"):
        worker.submit(replace(job, data=tmp_path / "linked"))
    assert not cloud.sandboxes and not cloud.volumes


# One job for one name.


def test_submitting_twice_runs_once(
    cloud: FakeModal, worker: ModalWorker, job: Job, tmp_path: Path
) -> None:
    assert worker.submit(job) == worker.submit(job) == f"modal:{job.name}"
    assert make_worker(tmp_path).submit(job) == f"modal:{job.name}"  # Another command.
    assert len(cloud.sandboxes) == 1


def test_a_submit_whose_reply_was_lost_finds_its_job(
    cloud: FakeModal, worker: ModalWorker, job: Job
) -> None:
    cloud.lose_reply = True
    with pytest.raises(WorkerError, match="no reply"):
        worker.submit(job)
    worker.submit(job)
    assert len(cloud.sandboxes) == 1
    cloud.sandboxes[0].run()
    assert worker.status(job.name).state is JobState.RUNNING


def test_a_removed_job_is_stopped_and_its_name_is_free(
    cloud: FakeModal, worker: ModalWorker, job: Job, tmp_path: Path
) -> None:
    cloud.lose_reply = True
    with pytest.raises(WorkerError):
        worker.submit(job)
    worker.remove(job.name)  # As after Ctrl+C, with no more than the name.
    assert cloud.sandboxes[0].state is SandboxState.TERMINATED
    assert [name for name in cloud.volumes if "models" not in name] == []
    assert not (tmp_path / "jobs" / job.name).exists()
    worker.submit(job)
    assert len(cloud.sandboxes) == 2
    worker.remove("never-there")


# How it ends.


def test_a_job_that_succeeds_leaves_its_output_here(
    cloud: FakeModal, worker: ModalWorker, job: Job, tmp_path: Path
) -> None:
    job_id = worker.submit(job)
    assert worker.status(job_id) == JobStatus(JobState.RUNNING)  # Waiting for a GPU is free.
    cloud.sandboxes[0].run(seconds_ago=50)
    assert 49 < worker.status(job_id).runtime_s < 60
    output(cloud).files[".mlteam.log"] = b"epoch 1\n"
    assert worker.logs(job_id) == "epoch 1\n"

    finish(cloud, {"package/model.bin": b"model", "mlteam_fit.json": b"{}"})

    status = worker.status(job_id)
    assert (status.state, status.reason, status.lost) == (JobState.SUCCEEDED, None, False)
    assert 49 < status.runtime_s < 60
    found = {p.relative_to(job.output).as_posix() for p in job.output.rglob("*") if p.is_file()}
    assert found == {"package/model.bin", "mlteam_fit.json"}
    assert (job.output / "package" / "model.bin").read_bytes() == b"model"
    assert worker.logs(job_id) == "trained\n"
    cloud.volumes.clear()  # All that is needed is here now, for another command too.
    assert make_worker(tmp_path).status(job_id) == status
    assert make_worker(tmp_path).logs(job_id) == "trained\n"


@pytest.mark.parametrize(
    ("reason", "code", "ran_s", "said", "lost"),
    [
        (Reason.FAILED, 3, 10, "exited with code 3", False),
        (Reason.FAILED, 137, 10, "was killed; it most likely exceeded the memory limit", False),
        (Reason.FAILED, 137, 601, "exceeded the time limit of 600 seconds", False),
        (Reason.TIMEOUT, 137, 900, "exceeded the time limit of 600 seconds", False),
        (Reason.MEMORY_LIMIT, 137, 10, "exceeded the memory limit of 3072 MB", False),
        (Reason.USER_TERMINATED, 137, 10, "was stopped", False),
        (Reason.PREEMPTED, 137, 10, "was lost: Modal took its GPU back", True),
        (Reason.SPEND_LIMIT, 137, 10, "was lost: your Modal workspace has reached its", True),
        (Reason.UNKNOWN, None, 10, "was lost: Modal ended it: unknown", True),
    ],
)
def test_each_end_says_whose_fault_it_was(
    cloud: FakeModal, worker: ModalWorker, job: Job,
    reason: SandboxTerminationReason, code: int | None, ran_s: float, said: str, lost: bool,
) -> None:  # fmt: skip
    job_id = worker.submit(job)
    cloud.sandboxes[0].run(seconds_ago=ran_s)
    worker.status(job_id)
    cloud.sandboxes[0].end(reason, code)
    status = worker.status(job_id)
    assert status.state is JobState.FAILED and status.lost is lost
    assert status.reason is not None and status.reason.startswith(said)
    assert ran_s - 1 < status.runtime_s < ran_s + 10


def test_a_job_that_never_got_a_gpu_costs_nothing(
    cloud: FakeModal, worker: ModalWorker, job: Job
) -> None:
    job_id = worker.submit(job)
    cloud.sandboxes[0].end(Reason.SCHEDULING_TIMEOUT)
    status = worker.status(job_id)
    assert (status.lost, status.runtime_s) == (True, 0)


def test_a_start_does_not_wait_for_a_free_gpu(
    cloud: FakeModal, worker: ModalWorker, job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(modal_worker, "_QUEUED_CHECK_S", 0.01)
    cloud.gpu_free.clear()
    try:
        job_id = worker.submit(job)
        assert len(cloud.sandboxes) == 1
        assert worker.status(job_id) == JobStatus(JobState.RUNNING)
        cloud.sandboxes[0].end(Reason.USER_TERMINATED)  # By the SDK, after 21 minutes.
        status = worker.status(job_id)
    finally:
        cloud.gpu_free.set()
    assert (status.lost, status.runtime_s) == (True, 0)
    assert status.reason == "was lost: Modal had no free GPU for it in time"


def test_a_queued_job_that_is_cancelled_is_not_lost(
    cloud: FakeModal, worker: ModalWorker, job: Job
) -> None:
    job_id = worker.submit(job)
    worker.cancel(job_id)
    assert worker.status(job_id) == JobStatus(JobState.FAILED, "was stopped")


@pytest.mark.parametrize("error", [modal.exception.AuthError, TimeoutError, ValueError])
def test_an_error_before_modal_has_the_job_is_raised(
    worker: ModalWorker, job: Job, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    def refuse(*_: Any, **__: Any) -> None:
        raise error("refused")

    monkeypatch.setattr(modal.Sandbox, "create", refuse)
    with pytest.raises(ValueError if error is ValueError else WorkerError):
        worker.submit(job)


def test_a_job_that_nobody_watched_costs_no_more_than_its_limit(
    cloud: FakeModal, worker: ModalWorker, job: Job
) -> None:
    job_id = worker.submit(job)
    finish(cloud)
    cloud.sandboxes[0].since += timedelta(hours=5)
    assert worker.status(job_id).runtime_s == 600


def test_output_that_modal_did_not_keep_is_lost(
    cloud: FakeModal, worker: ModalWorker, job: Job
) -> None:
    job_id = worker.submit(job)
    cloud.sandboxes[0].end(Reason.EXITED, 0)  # Without the file that says all is saved.
    status = worker.status(job_id)
    assert status.lost and "did not keep its output" in str(status.reason)


@pytest.mark.parametrize("name", ["../../evil", "a\\..\\evil", "C:evil", "NUL", "a/./b", "a. "])
def test_an_output_cannot_be_written_elsewhere(
    cloud: FakeModal, worker: ModalWorker, job: Job, tmp_path: Path, name: str
) -> None:
    before = {path for path in tmp_path.rglob("*") if "jobs" not in path.parts}
    job_id = worker.submit(job)
    finish(cloud, {name: b"evil"})
    status = worker.status(job_id)
    assert status.state is JobState.FAILED and not status.lost
    assert "a name that is not allowed" in str(status.reason)
    assert {path for path in tmp_path.rglob("*") if "jobs" not in path.parts} == before


def test_a_link_and_too_much_output_are_refused(
    cloud: FakeModal, worker: ModalWorker, job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_id = worker.submit(job)
    output(cloud).links.add("package")
    finish(cloud)
    assert "left a link" in str(worker.status(job_id).reason)
    monkeypatch.setattr(modal_worker, "_MAX_OUTPUT_BYTES", 3)
    job_id = worker.submit(replace(job, name="large"))
    finish(cloud, {"model": b"1234"})
    assert "left more than" in str(worker.status(job_id).reason)


def test_cancel_stops_the_job(cloud: FakeModal, worker: ModalWorker, job: Job) -> None:
    job_id = worker.submit(job)
    cloud.sandboxes[0].run()
    worker.cancel(job_id)
    assert worker.status(job_id).reason == "was stopped"
    worker.cancel(job_id)
    worker.cancel("never-there")


def test_a_short_break_in_the_connection_is_waited_out(
    cloud: FakeModal, worker: ModalWorker, job: Job
) -> None:
    job_id = worker.submit(job)
    cloud.sandboxes[0].run()
    cloud.broken = 3
    assert worker.status(job_id).state is JobState.RUNNING
    cloud.broken = 100
    with pytest.raises(WorkerError, match="no answer"):  # Not lost: nobody knows.
        worker.status(job_id)


def test_a_refused_key_is_named_without_its_value(
    cloud: FakeModal, worker: ModalWorker, job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: str) -> None:
        raise modal.exception.AuthError(f"bad token {SECRET}")

    monkeypatch.setattr(modal.Client, "from_credentials", refuse)
    with pytest.raises(WorkerError, match="MODAL_TOKEN_ID") as raised:
        worker.submit(job)
    assert SECRET not in str(raised.value)


def test_status_is_not_asked_several_times_a_second(
    cloud: FakeModal, worker: ModalWorker, job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(modal_worker, "_STATUS_KEPT_S", 100)
    job_id = worker.submit(job)
    cloud.sandboxes[0].run()
    worker.status(job_id)
    finish(cloud)
    assert worker.status(job_id).state is JobState.RUNNING
    monkeypatch.setattr(modal_worker, "_STATUS_KEPT_S", 0)
    assert worker.status(job_id).state is JobState.SUCCEEDED


# Which backend gets a job.


class Here:
    """This machine's backend, which only notes what it is asked."""

    sandboxed = True

    def __init__(self) -> None:
        self.asked: list[str] = []

    def submit(self, job: Job) -> str:
        self.asked.append(f"submit {job.name}")
        return job.name

    def status(self, job_id: str) -> JobStatus:
        self.asked.append(f"status {job_id}")
        return JobStatus(JobState.FAILED, "the job's container no longer exists", lost=True)

    def logs(self, job_id: str) -> str | None:
        return None

    def cancel(self, job_id: str) -> None: ...

    def remove(self, job_id: str) -> None: ...


def test_only_neural_training_goes_to_modal(
    cloud: FakeModal, worker: ModalWorker, job: Job, tmp_path: Path
) -> None:
    here = Here()
    routed = RoutedWorker(here, tmp_path / "jobs", worker)
    encoding = replace(job, name="encoding", image="sha256:package")  # Scoring has the GPU too.
    assert routed.submit(encoding) == "encoding"
    assert routed.submit(replace(job, name="plain", gpu=False)) == "plain"
    assert routed.submit(job) == f"modal:{job.name}"
    assert here.asked == ["submit encoding", "submit plain"]
    cloud.sandboxes[0].run()
    for name in (job.name, f"modal:{job.name}"):
        assert routed.status(name).state is JobState.RUNNING
    assert routed.status("encoding").lost


def test_a_modal_job_is_not_lost_when_modal_is_switched_off(
    cloud: FakeModal, worker: ModalWorker, job: Job, tmp_path: Path
) -> None:
    here = Here()
    RoutedWorker(here, tmp_path / "jobs", worker).submit(job)
    off = RoutedWorker(here, tmp_path / "jobs", None)
    for name in (job.name, f"modal:{job.name}"):
        for ask in (off.status, off.logs, off.cancel, off.remove):
            with pytest.raises(WorkerError, match="MLTEAM_GPU_BACKEND=modal"):
                ask(name)
    assert here.asked == []
    assert off.submit(replace(job, name="next")) == "next"


# Money and settings.


def test_the_price_counts_the_gpu_the_cores_and_the_memory() -> None:
    # 0.74 + 2 cores at 0.1419 + 3 GiB at 0.024
    assert usd_per_hour("L4", Limits(3072, 4, 600)) == Decimal("1.0958")
    assert usd_per_hour("A10", Limits(1024, 2, 600)) == Decimal("1.1559")


@pytest.mark.parametrize("on", [None, "modal"])
def test_gpu_check_uses_modal_only_when_asked(
    cloud: FakeModal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on: str | None
) -> None:
    given = settings(
        runs_dir=tmp_path, modal_token_id=SecretStr("ak-made-up"),
        modal_token_secret=SecretStr(SECRET),
    )  # fmt: skip
    used: list[Any] = []

    def check(worker: Any, image: str, models: Path) -> dict[str, Any]:
        used.append((type(worker).__name__, image))
        return {"job_s": 360.0}

    monkeypatch.setattr(cli, "load_settings", lambda: given)
    monkeypatch.setattr(gpu_check, "gpu_check", check)
    monkeypatch.setattr(packages, "neural_base_image", lambda: "built here")
    result = CliRunner().invoke(cli.app, ["gpu-check", *([] if on is None else ["--on", on])])
    assert result.exit_code == 0, result.output
    assert SECRET not in result.output
    if on is None:
        assert used == [("DockerWorker", "built here")]
        assert not cloud.built and "cost_usd" not in result.output
    else:
        assert used == [("ModalWorker", neural_image_tag())]
        # A tenth of an hour: 0.74 + 2 cores at 0.1419 + 6 GiB at 0.024
        assert len(cloud.built) == 1 and "cost_usd: 0.1168" in result.output


@pytest.fixture
def data(tmp_path: Path, freeze: Callable[[Path, str], None]) -> Path:
    path = tmp_path / "titanic.csv"
    path.write_bytes(b"x\n" + b"1\n" * 10)
    freeze(path, "x")
    return path


@pytest.mark.slow  # uses Postgres
def test_gpu_jobs_have_their_own_price(db: Engine, data: Path) -> None:
    desk = Desk(db, data, run_cap=10, month_cap=100, price=0)
    desk.executor = Executor(
        db, desk.worker, None, data.parent / "runs", desk.caps, Decimal(0), Limits(512, 1, 60),
        warn=print, prepare=lambda *_: "image", gpu=True, gpu_usd_per_hour=Decimal(3600),
    )  # fmt: skip
    run_id = desk.run(1)
    own = desk.submit(run_id)  # The run's own job has no GPU, and is free.
    desk.worker.runtime[own], desk.worker.ended[own] = 100, JobState.SUCCEEDED
    desk.executor.refresh(run_id)
    assert desk.remaining(run_id) == 10
    with Session(db) as session, session.begin():
        jobs.plan_folds(session, jobs.current(session, run_id).experiment, 3, 1)

    class Ends(type(desk.worker)):  # type: ignore[misc]
        def status(self, job_id: str) -> JobStatus:
            self.runtime.setdefault(job_id, 4)
            self.ended.setdefault(job_id, JobState.SUCCEEDED)
            return super().status(job_id)  # type: ignore[no-any-return]

    desk.worker.__class__ = Ends
    desk.fit(run_id)

    assert desk.remaining(run_id) == 6
    assert desk.reserved() == [0, 10]  # Before it started, all that the run had left.
    assert [job.limits.timeout_s for job in desk.worker.jobs.values()] == [1800, 15]
    assert desk.executor.price(2) == 2


def settings(**changed: Any) -> Settings:
    given: dict[str, Any] = {"database_url": SecretStr("postgresql://unused"), **changed}
    return Settings.model_construct(**given)


def test_modal_needs_both_keys(tmp_path: Path) -> None:
    for token, secret in ((None, None), ("ak-made-up", None), ("", SECRET)):
        given = settings(
            runs_dir=tmp_path, gpu_backend="modal",
            modal_token_id=None if token is None else SecretStr(token),
            modal_token_secret=None if secret is None else SecretStr(secret),
        )  # fmt: skip
        with pytest.raises(ConfigError, match="MODAL_TOKEN_ID and MODAL_TOKEN_SECRET") as raised:
            cli._backend(given)
        assert SECRET not in str(raised.value)
    assert SECRET not in repr(settings(modal_token_secret=SecretStr(SECRET)))


def test_a_run_keeps_to_one_kind_of_gpu() -> None:
    here, l4 = settings(), settings(gpu_backend="modal", modal_gpu="L4")
    a10 = settings(gpu_backend="modal", modal_gpu="A10")
    assert [cli._gpu_suffix(one) for one in (here, l4, a10)] == ["", "-modal-l4", "-modal-a10"]

    def run(suffix: str) -> Any:
        return SimpleNamespace(run_key=f"fiqa@b43458cf/ft-3222d7cae733{suffix}/s42/full")

    for one in (here, l4, a10):
        cli._refuse_another_gpu(one, run(cli._gpu_suffix(one)))
    with pytest.raises(ConfigError, match="MLTEAM_GPU_BACKEND=local"):
        cli._refuse_another_gpu(l4, run(""))
    with pytest.raises(ConfigError, match="MLTEAM_GPU_BACKEND=modal and MLTEAM_MODAL_GPU=L4"):
        cli._refuse_another_gpu(here, run("-modal-l4"))
    with pytest.raises(ConfigError, match="MLTEAM_MODAL_GPU=L4"):
        cli._refuse_another_gpu(a10, run("-modal-l4"))
