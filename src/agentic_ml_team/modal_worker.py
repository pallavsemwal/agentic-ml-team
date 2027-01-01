"""The Modal backend: runs GPU training jobs in Modal's cloud, one Sandbox for each (ADR 0014).

What a job sees is as with Docker: ``/data``, ``/package`` and ``/models`` read-only, ``/output`` to
write to, the same neural image, and no network. It gets none of this machine's keys.

- The folders are Modal Volumes. A job has its own, which are deleted with it. The model cache has
  one that all jobs share, named by a hash of its files.
- This machine keeps a folder for each job, with its Sandbox and where its output goes. It is made
  before the Sandbox is made, so a submit that was interrupted finds the job it started.
- A job costs money, at the list prices below. Modal takes its free credit off the bill later.

``RoutedWorker`` sends GPU training here and everything else to this machine.
"""

import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import suppress
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from pathlib import Path, PurePosixPath, PureWindowsPath
from threading import Thread
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from agentic_ml_team.local_job import read_json, write_json
from agentic_ml_team.packages import neural_image_tag, neural_recipe
from agentic_ml_team.untrusted import is_plain_file
from agentic_ml_team.worker import (
    Job,
    JobState,
    JobStatus,
    Limits,
    Worker,
    WorkerError,
    refuse_links,
)

if TYPE_CHECKING:
    import modal
    from modal.types import SandboxStatus

# Not T4, which is cheaper: our training computes in bfloat16, which it has no hardware for.
Gpu = Literal["L4", "A10"]

# US dollars an hour, from https://modal.com/pricing (read Jan 1, 2027). Sandboxes pay more for CPU
# and memory than Modal's Functions do. A core is two of Docker's CPUs.
_GPU_USD: dict[str, Decimal] = {"L4": Decimal("0.74"), "A10": Decimal("0.99")}
_CORE_USD = Decimal("0.1419")
_GIB_USD = Decimal("0.024")

APP = "mlteam"
_ID = "modal:"
_JOB = "job.json"
_LOG = ".mlteam.log"
_DONE = ".mlteam.done"
_MAX_LOG_BYTES = 10_000_000
_MAX_OUTPUT_BYTES = 5_000_000_000
# What a Sandbox may live beyond the job's own limit: to start, and to save what the job left.
_SANDBOX_GRACE_S = 300
_QUEUED_CHECK_S = 1.0
_STATUS_KEPT_S = 2.0  # A job is asked about several times a second, and each answer is a request.

# ``timeout`` holds the job to its limit even if mlteam has exited. ``sync`` saves the Volume, so
# the last file says that all the others are there.
_SCRIPT = f"""limit=$1; shift
/usr/bin/timeout --signal=KILL "$limit" "$@" > /output/{_LOG} 2>&1
code=$?
sync /output
echo "$code" > /output/{_DONE}
sync /output
exit "$code"
"""

# How Modal says that a job ended through no fault of its own.
_LOST = {
    "start_failed": "Modal could not start it",
    "scheduling_timeout": "Modal had no free GPU for it in time",
    "app_stopped": "its Modal app was stopped",
    "preempted": "Modal took its GPU back",
    "memory_contention": "its Modal host ran out of memory",
    "platform_error": "Modal had an error",
    "security_policy": "Modal stopped it for a security rule",
    "spend_limit": "your Modal workspace has reached its budget",
}


def usd_per_hour(gpu: Gpu, limits: Limits) -> Decimal:
    """What an hour of a job with these limits costs. It is asked for, and held to, just those."""
    cores, gib = Decimal(str(limits.cpus)) / 2, Decimal(limits.memory_mb) / 1024
    return _GPU_USD[gpu] + cores * _CORE_USD + gib * _GIB_USD


class ModalWorker:
    """Runs each job in a Modal Sandbox. ``root`` is where this machine keeps its side of them."""

    sandboxed = True

    def __init__(
        self,
        root: Path,
        token_id: str,
        token_secret: str,
        gpu: Gpu,
        *,
        wait: Callable[[float], None] = time.sleep,
    ) -> None:
        self._root = root
        self._token = (token_id, token_secret)
        self._gpu = gpu
        self._wait = wait
        self._connected: modal.Client | None = None
        self._built: modal.Image | None = None
        self._seen: dict[str, tuple[float, JobStatus]] = {}

    def prepare(self) -> str:
        """Build the neural image at Modal, unless it is there, and return its name for a job. The
        first time takes some minutes.
        """
        self._image()
        return neural_image_tag()

    def submit(self, job: Job) -> str:
        if not job.gpu or job.image != neural_image_tag():
            raise WorkerError(f"job {job.name} is not a neural GPU job, so it cannot run on Modal")
        if job.hosts:
            raise WorkerError(f"job {job.name} needs the network, which a job on Modal never has")
        record = self._read(job.name)
        if record is not None:
            if self._find(record) is not None:
                return _ID + job.name
        else:
            refuse_links(job)
            # New each time, as Modal still knows a removed job's Sandbox by its name for a while.
            short = f"{hashlib.sha256(job.name.encode()).hexdigest()[:12]}-{uuid4().hex[:8]}"
            record = {
                "sandbox": f"mlteam-{short}",
                "sandbox_id": None,
                "output": str(job.output.resolve()),
                "timeout_s": job.limits.timeout_s,
                "memory_mb": job.limits.memory_mb,
                "submitted": datetime.now(UTC).timestamp(),
                "started": None,
                "cancelled": False,
                "ended": None,
            }
            (self._root / job.name).mkdir(parents=True, exist_ok=True)
            self._write(job.name, record)
        with _explained():
            sandbox = self._create(job, record)
        record["sandbox_id"] = sandbox.object_id
        self._write(job.name, record)
        return _ID + job.name

    def status(self, job_id: str) -> JobStatus:
        name = _name(job_id)
        record = self._read(name)
        if record is None:
            return JobStatus(JobState.FAILED, "this machine has no record of the job", lost=True)
        if record["ended"] is not None:
            ended = record["ended"]
            return JobStatus(
                JobState(ended["state"]), ended["reason"], ended["runtime_s"], ended["lost"]
            )
        at, seen = self._seen.get(name, (float("-inf"), None))
        if seen is not None and time.monotonic() - at < _STATUS_KEPT_S:
            return seen
        sandbox = self._find(record)
        try:
            now = None if sandbox is None else self._ask(sandbox.status)
        except _Missing:
            now = None
        if now is None:
            return JobStatus(JobState.FAILED, "the job's Sandbox no longer exists", lost=True)
        # Modal says only when the present state began, so the first look at a job that has a host
        # is kept. Not before: waiting for a GPU costs nothing.
        if record["started"] is None and now.state.value not in ("created", "terminated"):
            record["started"] = now.since.timestamp()
            self._write(name, record)
        if now.state.value != "terminated":
            started = record["started"]
            runtime_s = 0 if started is None else max(datetime.now(UTC).timestamp() - started, 0)
            status = JobStatus(JobState.RUNNING, runtime_s=runtime_s)
            self._seen[name] = time.monotonic(), status
            return status
        status = self._collected(name, record, _ending(now, record, self._ran(record)))
        record["ended"] = {
            "state": status.state.value, "reason": status.reason,
            "runtime_s": status.runtime_s, "lost": status.lost,
        }  # fmt: skip
        self._write(name, record)
        return status

    def logs(self, job_id: str) -> str | None:
        name = _name(job_id)
        record = self._read(name)
        if record is None:
            return None
        kept = self._root / name / _LOG
        if kept.exists():
            return kept.read_text(encoding="utf-8", errors="replace")
        return self._log(record).decode("utf-8", errors="replace")

    def cancel(self, job_id: str) -> None:
        record = self._read(_name(job_id))
        if record is None or record["ended"] is not None:
            return
        self._seen.pop(_name(job_id), None)
        sandbox = self._find(record)
        if sandbox is not None:
            self._write(_name(job_id), record | {"cancelled": True})
            with suppress(_Missing):
                self._ask(lambda: sandbox.terminate(wait=True))

    def remove(self, job_id: str) -> None:
        import modal

        name = _name(job_id)
        record = self._read(name)
        if record is None:
            return
        self.cancel(name)
        for kind in ("data", "package", "output"):
            volume = f"{record['sandbox']}-{kind}"
            delete = partial(modal.Volume.objects.delete, volume, allow_missing=True)
            self._ask(partial(delete, client=self._client()))
        self._seen.pop(name, None)
        shutil.rmtree(self._root / name)

    def _create(self, job: Job, record: dict[str, Any]) -> "modal.Sandbox":
        import modal

        client, image = self._client(), self._image()
        mounts: dict[str | os.PathLike[str], modal.Volume | modal.CloudBucketMount] = {
            "/data": self._upload(record, "data", job.data),
            "/output": self._volume(f"{record['sandbox']}-output"),
        }
        if job.package is not None:
            mounts["/package"] = self._upload(record, "package", job.package)
        if job.models is not None:
            mounts["/models"] = self._models(job.models)
        cores = job.limits.cpus / 2
        create = partial(
            modal.Sandbox.create,
            "sh", "-c", _SCRIPT, "mlteam", str(job.limits.timeout_s), *job.command,
            app=modal.App.lookup(APP, create_if_missing=True, client=client),
            name=record["sandbox"],
            image=image,
            gpu=self._gpu,
            # What is asked for is also the most it gets, so the price is known.
            cpu=(cores, cores),
            memory=(job.limits.memory_mb, job.limits.memory_mb),
            timeout=job.limits.timeout_s + _SANDBOX_GRACE_S,
            workdir="/",
            block_network=True,
            volumes=mounts,
            client=client,
        )  # fmt: skip
        return self._started(create, record)

    def _started(
        self, create: Callable[[], "modal.Sandbox"], record: dict[str, Any]
    ) -> "modal.Sandbox":
        """Return the job's Sandbox once Modal has it. ``create`` itself returns only once it has a
        GPU, up to 21 minutes later, and whoever submits a job holds a lock on the database.
        """
        made: Future[modal.Sandbox] = Future()

        def run() -> None:
            try:
                made.set_result(create())
            except BaseException as error:  # Raised below, unless the job was found by then.
                made.set_exception(error)

        # Ends with this program. The Sandbox then stays in the queue, or is lost if it is stopped.
        Thread(target=run, name=record["sandbox"], daemon=True).start()
        while True:
            try:
                return made.result(timeout=_QUEUED_CHECK_S)
            except FutureTimeout:
                if made.done():  # Its own error, which can be a timeout too.
                    raise
            sandbox = self._find(record)
            if sandbox is not None:
                return sandbox

    def _find(self, record: dict[str, Any]) -> "modal.Sandbox | None":
        """The job's Sandbox, also after it ended, or None if Modal does not have it."""
        import modal

        if record["sandbox_id"] is not None:
            return modal.Sandbox.from_id(record["sandbox_id"], client=self._client())
        try:
            return self._ask(
                lambda: modal.Sandbox.from_name(
                    APP, record["sandbox"], include_terminated=True, client=self._client()
                )
            )
        except _Missing:
            return None

    def _volume(self, name: str) -> "modal.Volume":
        import modal

        return modal.Volume.from_name(
            name, create_if_missing=True, version=2, client=self._client()
        )

    def _upload(self, record: dict[str, Any], kind: str, source: Path) -> "modal.Volume":
        volume = self._volume(f"{record['sandbox']}-{kind}")
        with volume.batch_upload(force=True) as batch:
            if source.is_dir():
                batch.put_directory(source, "/")
            else:
                batch.put_file(source, f"/{source.name}")
        return volume.with_mount_options(read_only=True)

    def _models(self, folder: Path) -> "modal.Volume":
        """The model cache at Modal, uploaded the first time. Other files make another Volume."""
        files = {
            path.relative_to(folder).as_posix(): path
            for path in sorted(folder.rglob("*"))
            if is_plain_file(path)
        }
        listed = []
        for name, path in files.items():
            with path.open("rb") as file:
                listed.append((name, hashlib.file_digest(file, "sha256").hexdigest()))
        digest = hashlib.sha256(json.dumps(listed).encode()).hexdigest()[:16]
        volume = self._volume(f"mlteam-models-{digest}")
        if _DONE not in {PurePosixPath(entry.path).name for entry in volume.listdir("/")}:
            with volume.batch_upload(force=True) as batch:
                for name, path in files.items():
                    batch.put_file(path, f"/{name}")
            # By itself and last, so that an upload that broke off is made again.
            mark = self._root / _DONE
            mark.write_text("", encoding="utf-8")
            with volume.batch_upload(force=True) as batch:
                batch.put_file(mark, f"/{_DONE}")
        return volume.with_mount_options(read_only=True)

    def _image(self) -> "modal.Image":
        import modal

        if self._built is None:
            folder = self._root / "image"
            folder.mkdir(parents=True, exist_ok=True)
            for name, content in neural_recipe().items():
                (folder / name).write_bytes(content)
            with _explained():
                image = modal.Image.from_dockerfile(folder / "Dockerfile", context_dir=folder)
                app = modal.App.lookup(APP, create_if_missing=True, client=self._client())
                self._built = image.build(app)
        return self._built

    def _client(self) -> "modal.Client":
        import modal

        if self._connected is None:
            # Given by hand, so that it is never another account that this machine is signed in to.
            with _explained():
                self._connected = modal.Client.from_credentials(*self._token)
        return self._connected

    def _ask[T](self, question: Callable[[], T]) -> T:
        """Ask again for about a minute if Modal does not answer, as a campaign runs for hours. Only
        for what is safe to repeat.
        """
        import modal.exception as failures

        passing = (
            failures.ConnectionError, failures.ServiceError, failures.InternalError,
            failures.TimeoutError, OSError,
        )  # fmt: skip
        for pause_s in (1, 4, 15, 40):
            try:
                with _explained(but=passing):
                    return question()
            except passing:
                self._wait(pause_s)
        with _explained():
            return question()

    def _collected(self, name: str, record: dict[str, Any], status: JobStatus) -> JobStatus:
        """Bring the job's log and output to this machine, and return how the job ended, now that
        what it left is known.
        """
        (self._root / name / _LOG).write_bytes(self._log(record))
        volume = self._volume(f"{record['sandbox']}-output")
        for _ in range(5):
            entries = self._ask(lambda: volume.listdir("/", recursive=True))
            done = any(entry.path.strip("/") == _DONE for entry in entries)
            if done or status.state is not JobState.SUCCEEDED:
                break
            self._wait(2)
        else:
            return JobStatus(
                JobState.FAILED, "ended, but Modal did not keep its output", status.runtime_s, True
            )
        files = [entry for entry in entries if entry.type.name != "DIRECTORY"]
        files = [entry for entry in files if entry.path.strip("/") not in (_LOG, _DONE)]
        problem = None
        if sum(entry.size for entry in files) > _MAX_OUTPUT_BYTES:
            problem = f"left more than {_MAX_OUTPUT_BYTES // 10**9} GB in its output"
        elif not all(entry.type.name == "FILE" and _is_safe(entry.path) for entry in files):
            problem = "left a link, or a file with a name that is not allowed, in its output"
        if problem is not None:
            return JobStatus(JobState.FAILED, problem, status.runtime_s)
        arriving, output = self._root / name / "output", Path(record["output"])
        shutil.rmtree(arriving, ignore_errors=True)
        arriving.mkdir()
        for entry in files:
            self._ask(partial(_download, volume, entry.path, arriving))
        output.mkdir(parents=True, exist_ok=True)
        for path in arriving.iterdir():
            shutil.move(path, output / path.name)
        return status

    def _ran(self, record: dict[str, Any]) -> bool:
        """Whether the job's command began, as its log is the first that it leaves."""
        volume = self._volume(f"{record['sandbox']}-output")
        entries = self._ask(lambda: volume.listdir("/"))
        return any(entry.path.strip("/") == _LOG for entry in entries)

    def _log(self, record: dict[str, Any]) -> bytes:
        """The end of what the job has written so far. While it runs, that is some seconds old."""
        volume = self._volume(f"{record['sandbox']}-output")

        def read() -> bytes:
            kept = b""
            for chunk in volume.read_file(_LOG):
                kept = (kept + chunk)[-_MAX_LOG_BYTES:]
            return kept

        try:
            return self._ask(read)
        except _Missing:
            return b""

    def _read(self, name: str) -> dict[str, Any] | None:
        path = self._root / name / _JOB
        return read_json(path) if path.exists() else None

    def _write(self, name: str, record: dict[str, Any]) -> None:
        write_json(self._root / name / _JOB, record)


class RoutedWorker:
    """Sends neural GPU training to Modal, if it is on, and everything else to ``local``. What is
    asked about a job goes to the one that has it, whatever is on now.
    """

    def __init__(self, local: Worker, root: Path, cloud: ModalWorker | None) -> None:
        self._local = local
        self._root = root
        self._cloud = cloud
        self.sandboxed = local.sandboxed

    def submit(self, job: Job) -> str:
        if self._cloud is not None and job.gpu and job.image == neural_image_tag():
            return self._cloud.submit(job)
        return self._local.submit(job)

    def status(self, job_id: str) -> JobStatus:
        return self._of(job_id).status(job_id)

    def logs(self, job_id: str) -> str | None:
        return self._of(job_id).logs(job_id)

    def cancel(self, job_id: str) -> None:
        self._of(job_id).cancel(job_id)

    def remove(self, job_id: str) -> None:
        self._of(job_id).remove(job_id)

    def _of(self, job_id: str) -> Worker:
        # A submit that was interrupted left only the name, and then the job's folder tells.
        if not job_id.startswith(_ID) and not (self._root / job_id / _JOB).exists():
            return self._local
        if self._cloud is None:
            raise WorkerError(
                f"job {_name(job_id)} is on Modal, which is off. Set MLTEAM_GPU_BACKEND=modal in "
                ".env and repeat the command"
            )
        return self._cloud


class _Missing(WorkerError):
    """Modal has no such thing."""


class _explained:
    """Raise Modal's errors as ``WorkerError``, apart from ``but``."""

    def __init__(self, but: tuple[type[Exception], ...] = ()) -> None:
        self._but = but

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: object, error: BaseException | None, trace: object) -> None:
        import modal.exception as failures

        if error is None or isinstance(error, self._but):
            return
        if isinstance(error, failures.NotFoundError):
            raise _Missing(f"Modal: {error}") from error
        if isinstance(error, failures.AuthError):
            raise WorkerError(
                "Modal refused the key. Check MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in .env"
            ) from error
        if isinstance(error, failures.Error | OSError):
            raise WorkerError(f"Modal: {error or type(error).__name__}") from error


def _name(job_id: str) -> str:
    return job_id.removeprefix(_ID)


def _ending(now: "SandboxStatus", record: dict[str, Any], ran: bool) -> JobStatus:
    """How a Sandbox that has ended counts for its job. ``ran`` is whether its command began."""
    ended, started = now.since.timestamp(), record["started"]
    why = now.termination_reason.value if now.termination_reason is not None else "unknown"
    if started is None:
        # Never seen running. If it ran while mlteam was away, count the wait for a GPU too, rather
        # than too little, but no more than the job could run.
        most_s = record["timeout_s"] if ran else 0
        # Modal's SDK stops a job itself once it has waited too long for a GPU.
        if why == "user_terminated" and not ran and not record["cancelled"]:
            why = "scheduling_timeout"
        started = max(record["submitted"], ended - most_s)
    runtime_s = max(ended - started, 0.0)
    memory = f"exceeded the memory limit of {record['memory_mb']} MB"
    limit = f"exceeded the time limit of {record['timeout_s']} seconds"
    if why == "exited":
        return JobStatus(JobState.SUCCEEDED, runtime_s=runtime_s)
    if why == "failed":
        reason = f"exited with code {now.exit_code}"
        if now.exit_code == 137:
            late = runtime_s > record["timeout_s"] - 1
            reason = limit if late else f"was killed; it most likely {memory}"
    elif why in ("memory_limit", "memory_thrashing"):
        reason = memory
    elif why == "timeout":
        reason = limit
    elif why == "user_terminated":
        reason = "was stopped"
    else:
        told = f" ({now.message})" if now.message else ""
        known = _LOST.get(why, f"Modal ended it: {now.termination_reason_name}")
        return JobStatus(JobState.FAILED, f"was lost: {known}{told}", runtime_s, lost=True)
    return JobStatus(JobState.FAILED, reason, runtime_s)


def _is_safe(path: str) -> bool:
    """Whether a file that a job named can be written below a folder, on Windows too."""
    parts = path.strip("/").split("/")
    return all(
        part not in ("", ".", "..")
        and part == part.rstrip(". ")
        and not any(character in '\\:*?"<>|' or ord(character) < 32 for character in part)
        and not PureWindowsPath(part).is_reserved()
        for part in parts
    )


def _download(volume: "modal.Volume", path: str, folder: Path) -> None:
    target = folder.joinpath(*path.strip("/").split("/"))
    target.parent.mkdir(parents=True, exist_ok=True)
    chunks: Iterator[bytes] = iter(volume.read_file(path))
    with target.open("wb") as file:
        for chunk in chunks:
            file.write(chunk)
