"""Workers: execute jobs behind one backend interface.

- Docker is the first backend; RunPod comes later behind the same interface.
- Jobs have no network. The agent sandbox will later reach only PyPI and the
  Hugging Face Hub.
"""

import csv
import io
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from agentic_ml_team.errors import MlteamError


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
    submitting and are never part of recorded run state.
    """

    name: str
    image: str
    command: tuple[str, ...]
    data: Path
    output: Path
    limits: Limits


class JobState(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True)
class JobStatus:
    state: JobState
    reason: str | None = None
    runtime_s: float = 0


class Worker(Protocol):
    """A backend. Where a method takes a job ID, the job's name works too, because an
    interrupted ``submit`` never returns the ID.
    """

    def submit(self, job: Job) -> str:
        """Start the job unless it was already submitted, and return its job ID."""

    def status(self, job_id: str) -> JobStatus: ...

    def logs(self, job_id: str) -> str | None:
        """Return the job's output, or None if the backend no longer has the job."""

    def cancel(self, job_id: str) -> None:
        """Stop the job if it is running. Does nothing if there is no such job."""

    def remove(self, job_id: str) -> None:
        """Free what the backend keeps for a job, including its logs, if it has any."""


class DockerWorker:
    """Runs each job in a locked-down local container."""

    def submit(self, job: Job) -> str:
        container = self._inspect(job.name)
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
            return JobStatus(JobState.FAILED, "the job's container no longer exists")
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
        if self._inspect(job_id) is None:
            return None
        return docker("logs", job_id).stdout

    def cancel(self, job_id: str) -> None:
        # Fails if the container is missing, not started or already stopped, which is fine.
        docker("kill", job_id, check=False)
        container = self._inspect(job_id)
        if container and container["State"]["Status"] not in ("created", "exited", "dead"):
            raise WorkerError(f"could not stop job {job_id}")

    def remove(self, job_id: str) -> None:
        result = docker("rm", "--force", job_id, check=False)
        # Some Docker versions report a missing container as an error, even with --force.
        if result.returncode != 0 and "no such container" not in result.stdout.lower():
            raise WorkerError(_message(result.stdout))

    def _inspect(self, name: str) -> dict[str, Any] | None:
        result = docker("container", "inspect", name, check=False)
        if result.returncode == 0:
            container: dict[str, Any] = json.loads(result.stdout)[0]
            return container
        if "no such container" in result.stdout.lower():
            return None
        raise WorkerError(_message(result.stdout))


def _create_args(job: Job) -> list[str]:
    target = "/data" if job.data.is_dir() else f"/data/{job.data.name}"
    limits = job.limits
    return [
        f"--name={job.name}",
        "--network=none",
        _mount(f"source={job.data}", f"target={target}", "readonly"),
        _mount(f"source={job.output}", "target=/output"),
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
        # limit holds even if mlteam itself has exited.
        "--entrypoint=timeout",
        job.image,
        "--signal=KILL",
        str(limits.timeout_s),
        *job.command,
    ]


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


def _message(output: str) -> str:
    lines = [line for line in output.splitlines() if line.strip() and line.strip() != "[]"]
    return f"Docker: {lines[-1] if lines else 'command failed'}"
