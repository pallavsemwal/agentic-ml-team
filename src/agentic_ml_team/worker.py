"""Workers: execute jobs behind one backend interface.

- Docker is the first backend. Behind the same interface, ``modal_worker`` has one that trains on a
  cloud GPU, and ``local`` one without a sandbox, for development.
- Jobs have no network, unless they list the hosts they need; see ``network``.
"""

import csv
import io
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from agentic_ml_team import gateway
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.untrusted import is_plain_file, is_plain_folder

# Runs the gateway. Debian, so it has the same /usr/bin/timeout as every job image.
GATEWAY_IMAGE = "python:3.12-slim-bookworm"

# In Docker Desktop's Linux machine: Windows' own driver folder.
_WSL_DRIVERS = "/usr/lib/wsl/drivers"


class WorkerError(MlteamError):
    """The backend could not be reached or refused a request."""


@dataclass(frozen=True)
class Limits:
    memory_mb: int
    cpus: float
    timeout_s: int


@dataclass(frozen=True)
class Job:
    """One step to execute.

    ``name`` identifies the job: submitting the same name twice runs it once.
    ``data`` is a local file or folder that the backend makes available, read-only, under
    ``/data``. ``output`` is a local folder that receives what the job writes to ``/output``; it
    is complete once ``status`` reports that the job has ended. Both paths are only used while
    submitting and are never part of recorded run state. ``hosts`` are the only hosts the job can
    reach, over HTTPS; normally none. ``package``, if given, is a local folder that the
    backend makes available, read-only, under ``/package``: a hand-built model package's
    files, or a training's. ``gpu`` gives the job this machine's GPU, which one job at a time may
    use. ``models``, if given, is the model cache (``model_cache``), which the job sees under
    ``/models`` and cannot change.
    """

    name: str
    image: str
    command: tuple[str, ...]
    data: Path
    output: Path
    limits: Limits
    hosts: tuple[str, ...] = ()
    package: Path | None = None
    gpu: bool = False
    models: Path | None = None


class JobState(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True)
class JobStatus:
    state: JobState
    reason: str | None = None
    runtime_s: float = 0
    # The job disappeared without recording an end: the backend's fault, not the job's.
    lost: bool = False


class Worker(Protocol):
    """A backend. Where a method takes a job ID, the job's name works too, because an
    interrupted ``submit`` never returns the ID.
    """

    # Whether it keeps a job away from this machine's files and the network.
    sandboxed: bool

    def submit(self, job: Job) -> str:
        """Start the job unless it was already submitted, and return its job ID."""

    def status(self, job_id: str) -> JobStatus: ...

    def logs(self, job_id: str) -> str | None:
        """Return the job's output and which hosts it was refused, or None if the backend no
        longer has the job.
        """

    def cancel(self, job_id: str) -> None:
        """Stop the job if it is running. Does nothing if there is no such job."""

    def remove(self, job_id: str) -> None:
        """Free what the backend keeps for a job, including its logs, if it has any."""


def run_job(worker: Worker, job: Job) -> tuple[JobStatus, str]:
    """Run a job to its end, and return how it ended and its logs."""
    try:
        worker.submit(job)
        while (status := worker.status(job.name)).state is JobState.RUNNING:
            time.sleep(0.2)
        return status, worker.logs(job.name) or ""
    finally:
        worker.remove(job.name)


def refuse_links(job: Job) -> None:
    """Raise if a path that the job is given is a link. An earlier job may have made it, and the
    backend would follow it to other files on this machine.
    """
    paths = {"data": job.data, "output": job.output, "package": job.package, "models": job.models}
    for name, path in paths.items():
        if path is None or not path.exists(follow_symlinks=False):
            continue
        if not is_plain_folder(path) and not (name == "data" and is_plain_file(path)):
            raise WorkerError(f"the {name} folder of job {job.name} is a link or not a folder")


class DockerWorker:
    """Runs each job in a locked-down local container.

    A job that may reach some hosts gets two more containers; see ``gateway``.
    """

    sandboxed = True

    def submit(self, job: Job) -> str:
        container = self._inspect(job.name)
        if container is None or container["State"]["Status"] == "created":
            refuse_links(job)
            if job.gpu:
                _refuse_second_gpu_job(job)
            if job.hosts:
                _start_gateway(job)
        if container is None:
            if docker("image", "inspect", job.image, check=False).returncode != 0:
                docker("pull", "--quiet", job.image)
            _prepare_output(job.output)
            docker("create", *_create_args(job))
        if container is None or container["State"]["Status"] == "created":
            docker("start", job.name)
        return job.name

    def status(self, job_id: str) -> JobStatus:
        container = self._inspect(job_id)
        if container is None:
            return JobStatus(JobState.FAILED, "the job's container no longer exists", lost=True)
        state = container["State"]
        if state["Status"] == "created":
            return JobStatus(JobState.RUNNING)
        started = datetime.fromisoformat(state["StartedAt"])
        if state["Status"] not in ("exited", "dead"):
            runtime_s = (datetime.now(UTC) - started).total_seconds()
            return JobStatus(JobState.RUNNING, runtime_s=max(runtime_s, 0))
        runtime_s = (datetime.fromisoformat(state["FinishedAt"]) - started).total_seconds()
        if state["ExitCode"] == 0:
            return JobStatus(JobState.SUCCEEDED, runtime_s=runtime_s)
        return JobStatus(JobState.FAILED, _failure_reason(container, runtime_s), runtime_s)

    def logs(self, job_id: str) -> str | None:
        container = self._inspect(job_id)
        if container is None:
            return None
        output = docker("logs", job_id).stdout
        if container["Config"]["Labels"].get("mlteam.gateway"):
            lines = docker("logs", _proxy_name(job_id), check=False).stdout.splitlines()
            blocked = [f"{line}\n" for line in lines if line.startswith(gateway.BLOCKED)]
            if blocked and output and not output.endswith("\n"):
                output += "\n"
            output += "".join(blocked)
        return output

    def cancel(self, job_id: str) -> None:
        # Fails if the container is missing, not started or already stopped, which is fine.
        docker("kill", job_id, check=False)
        container = self._inspect(job_id)
        if container and container["State"]["Status"] not in ("created", "exited", "dead"):
            raise WorkerError(f"could not stop job {job_id}")

    def remove(self, job_id: str) -> None:
        # Some Docker versions report what is missing as an error, even with --force.
        for name in (job_id, _relay_name(job_id), _proxy_name(job_id)):
            result = docker("rm", "--force", name, check=False)
            if result.returncode != 0 and "no such container" not in result.stdout.lower():
                raise WorkerError(_message(result.stdout))
        result = docker("volume", "rm", "--force", _proxy_name(job_id), check=False)
        if result.returncode != 0 and "no such volume" not in result.stdout.lower():
            raise WorkerError(_message(result.stdout))

    def _inspect(self, name: str) -> dict[str, Any] | None:
        result = docker("container", "inspect", name, check=False)
        if result.returncode == 0:
            container: dict[str, Any] = json.loads(result.stdout)[0]
            return container
        if "no such container" in result.stdout.lower():
            return None
        raise WorkerError(_message(result.stdout))


def _refuse_second_gpu_job(job: Job) -> None:
    """Raise if another job has the GPU. Two would share its memory, so one could fail or slow
    down because of the other, and be blamed for it.
    """
    listed = docker("ps", "--filter=label=mlteam.gpu", "--format={{.Names}}").stdout.split()
    if others := [name for name in listed if name != job.name]:
        raise WorkerError(
            f"the GPU is in use by job {others[0]}, and only one job at a time may have it. "
            "Wait for it to end or cancel it, then repeat the command"
        )


def _proxy_name(job_id: str) -> str:
    return f"{job_id}-proxy"


def _relay_name(job_id: str) -> str:
    return f"{job_id}-relay"


def _start_gateway(job: Job) -> None:
    """Start the job's way out, unless it is already running."""
    relay = _relay_name(job.name)
    roles = {
        _proxy_name(job.name): ("bridge", "proxy", *job.hosts),
        relay: ("none", "relay"),
    }
    for name, (network, *command) in roles.items():
        if docker("container", "inspect", name, check=False).returncode != 0:
            docker(
                "create",
                f"--name={name}",
                f"--network={network}",
                # Root without any capabilities, only because it owns the new volume.
                "--user=0:0",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--read-only",
                f"--mount=type=volume,source={_proxy_name(job.name)},target=/gateway",
                "--memory=256m",
                "--memory-swap=256m",
                "--pids-limit=64",
                "--log-driver=local",
                "--entrypoint=/usr/bin/timeout",
                GATEWAY_IMAGE,
                # Outlives the job, and then ends even if nothing removes it.
                str(job.limits.timeout_s + 60),
                "python",
                "-c",
                Path(gateway.__file__).read_text(encoding="utf-8"),
                *command,
            )
        docker("start", name)
    deadline = time.monotonic() + 30
    while gateway.READY not in docker("logs", relay).stdout.splitlines():
        if time.monotonic() > deadline:
            raise WorkerError(f"the network gateway of job {job.name} did not start")
        time.sleep(0.1)


def _network_args(job: Job) -> list[str]:
    if not job.hosts:
        return ["--network=none"]
    url = f"http://127.0.0.1:{gateway.PORT}"
    proxies = {"HTTP_PROXY": url, "HTTPS_PROXY": url, "NO_PROXY": "localhost,127.0.0.1"}
    return [
        f"--network=container:{_relay_name(job.name)}",
        "--label=mlteam.gateway=1",
        *(f"--env={n}={value}" for name, value in proxies.items() for n in (name, name.lower())),
    ]


def _create_args(job: Job) -> list[str]:
    target = "/data" if job.data.is_dir() else f"/data/{job.data.name}"
    limits = job.limits
    return [
        f"--name={job.name}",
        *_network_args(job),
        _mount(f"source={job.data}", f"target={target}", "readonly"),
        _mount(f"source={job.output}", "target=/output"),
        *(
            []
            if job.package is None
            else [_mount(f"source={job.package}", "target=/package", "readonly")]
        ),
        *(
            []
            if job.models is None
            else [_mount(f"source={job.models}", "target=/models", "readonly")]
        ),
        *(_gpu_args() if job.gpu else []),
        f"--user={_user()}",
        "--read-only",
        "--tmpfs=/tmp",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--memory={limits.memory_mb}m",
        f"--memory-swap={limits.memory_mb}m",
        f"--cpus={limits.cpus}",
        "--pids-limit=512",
        "--log-driver=local",
        "--log-opt=max-size=10m",
        "--log-opt=max-file=3",
        f"--label=mlteam.memory_mb={limits.memory_mb}",
        f"--label=mlteam.timeout_s={limits.timeout_s}",
        # As the container's first process, `timeout` cannot be killed from inside, and the
        # limit holds even if mlteam itself has exited. The full path matters: a package can
        # install its own `timeout` earlier on the search path.
        "--entrypoint=/usr/bin/timeout",
        job.image,
        "--signal=KILL",
        str(limits.timeout_s),
        *job.command,
    ]


def _gpu_args() -> list[str]:
    arguments = ["--gpus=all", "--label=mlteam.gpu=1"]
    if sys.platform == "win32":
        # Docker Desktop picks the driver files that a container gets. An older one leaves out a
        # file that newer NVIDIA drivers need, and then CUDA fails with error 500. So give the job
        # the whole folder: the drivers of this Windows, and nothing else.
        arguments.append(_mount(f"source={_WSL_DRIVERS}", f"target={_WSL_DRIVERS}", "readonly"))
    return arguments


def _prepare_output(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32" and os.getuid() == 0:
        output.chmod(0o777)  # The job does not run as root; see _user.


def _mount(*fields: str) -> str:
    # Docker parses --mount as a CSV row, so paths containing commas need quoting.
    row = io.StringIO()
    csv.writer(row, lineterminator="").writerow(["type=bind", *fields])
    return f"--mount={row.getvalue()}"


def _user() -> str:
    """Run as the current user, so their files are readable, but never as root."""
    if sys.platform != "win32" and os.getuid() != 0:
        return f"{os.getuid()}:{os.getgid()}"
    return "1000:1000"


def _failure_reason(container: dict[str, Any], runtime_s: float) -> str:
    state, labels = container["State"], container["Config"]["Labels"]
    memory_limit = f"exceeded the memory limit of {labels['mlteam.memory_mb']} MB"
    if state["OOMKilled"]:
        return memory_limit
    timeout_s = int(labels["mlteam.timeout_s"])
    # Docker's timestamps can be slightly off the limit measured inside the container.
    if state["ExitCode"] == 137:
        if runtime_s > timeout_s - 1:
            return f"exceeded the time limit of {timeout_s} seconds"
        # Some Docker versions set OOMKilled only when the first process, `timeout`, is killed.
        return f"was killed; it most likely {memory_limit}"
    return f"exited with code {state['ExitCode']}"


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            ["docker", *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as error:
        raise WorkerError("the docker command was not found; install Docker") from error
    if check and result.returncode != 0:
        raise WorkerError(_message(result.stdout))
    return result


def docker_problem() -> str | None:
    """Why Docker cannot run anything now, or None if it can."""
    try:
        docker("version", "--format", "{{.Server.Version}}")
    except WorkerError as error:
        return str(error)
    return None


def _message(output: str) -> str:
    lines = [line for line in output.splitlines() if line.strip() and line.strip() != "[]"]
    return f"Docker: {lines[-1] if lines else 'command failed'}"
