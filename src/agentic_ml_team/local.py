"""The local backend: runs jobs and model packages as plain processes, for development only.

There is no sandbox. A job can read and change this user's files and reach the network, and only
its time limit is enforced. What stays the same as with Docker is the contract: the command, the
Parquet files in and out, the logs and the way a job ends.

- A job's ``/data``, ``/output`` and ``/package`` are ordinary folders here. Arguments that name
  them are translated; a step's code finds them in ``MLTEAM_JOB_DATA``, ``MLTEAM_JOB_OUTPUT`` and
  ``MLTEAM_JOB_PACKAGE``. A model cache is used where it is, as ``/models`` and
  ``MLTEAM_JOB_MODELS``. Every job can use the GPU, whether it asks for it or not.
- A model package is a copy of its folder, named by a hash of its files, with a virtual
  environment that holds its requirements. Its ID is ``local:<hash>``.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from agentic_ml_team import local_job
from agentic_ml_team.packages import BUILD_LIMITS, PackageError
from agentic_ml_team.renaming import rename
from agentic_ml_team.untrusted import is_plain_file, is_plain_folder
from agentic_ml_team.worker import Job, JobState, JobStatus, Limits, WorkerError, refuse_links

WARNING = (
    "local mode runs jobs and model packages as plain processes: there is no sandbox and no "
    "network block, and memory and CPU limits are not enforced. Use it for development only"
)
_ID = "local:"
_ENVIRONMENT = "local-env:"
_GONE = "the job's process no longer exists"
_READY = "ready"  # Marks an environment whose requirements are all installed.

# All that a job gets of mlteam's environment, so that no key or password is handed to it.
_PASSED_ON = (
    "PATH", "LANG", "LC_ALL", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
)  # fmt: skip
_PIP_ALSO = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "PIP_INDEX_URL", "PIP_CERT", "SSL_CERT_FILE")


class LocalPackages:
    """Model packages kept in a folder on this machine."""

    def __init__(self, root: Path) -> None:
        self._packages = root / "packages"
        self._environments = root / "envs"

    def build(self, folder: Path, tag: str, limits: Limits = BUILD_LIMITS) -> str:
        """Keep a copy of the package, install its requirements and return its ID.

        ``tag`` is unused: the ID alone names a local package.
        """
        if not is_plain_folder(folder):
            raise PackageError("the model package is not a regular folder")
        files = _read_files(folder)
        for name in ("predict.py", "requirements.txt"):
            if name not in files:
                raise PackageError(f"the model package has no {name}")
        self._install(files["requirements.txt"], limits)
        digest = _hash_files(files)
        kept = self._packages / digest
        if not kept.exists():
            partial = self._packages / f"{digest}.{os.getpid()}"
            for name, content in files.items():
                path = partial / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            rename(partial, kept)
        return _ID + digest

    def prepare(self, requirements: str, limits: Limits) -> str:
        """Install the requirements, and return what a job names as its image to run with them."""
        content = requirements.encode("utf-8")
        self._install(content, limits)
        return _ENVIRONMENT + self._environment(content).name

    def python(self, image: str) -> str:
        """The Python that runs a job's code: mlteam's own, unless ``prepare`` made the image."""
        if not image.startswith(_ENVIRONMENT):
            return sys.executable
        environment = self._environments / image.removeprefix(_ENVIRONMENT)
        if not (environment / _READY).exists():
            raise PackageError(f"there is no environment {image} on this machine")
        return str(_python(environment))

    def resolve(self, reference: str) -> str:
        """Return the ID, after checking that the package is here and unchanged."""
        self.command(reference)
        return reference

    def command(self, package: str) -> tuple[Path, tuple[str, ...]]:
        """The package's folder, and the command that stands for ``predict``."""
        if not package.startswith(_ID):
            raise PackageError(
                f"{package} is not a local model package. If Docker built it, "
                "set MLTEAM_WORKER_BACKEND=docker"
            )
        digest = package.removeprefix(_ID)
        folder = self._packages / digest
        if len(digest) != 64 or not digest.isalnum() or not is_plain_folder(folder):
            raise PackageError(f"there is no model package {package} on this machine")
        files = _read_files(folder)
        if _hash_files(files) != digest:
            raise PackageError(f"the files of model package {package} have changed")
        environment = self._environment(files["requirements.txt"])
        if not (environment / _READY).exists():
            raise PackageError(f"the requirements of model package {package} are not installed")
        return folder, (str(_python(environment)), str(folder / "predict.py"))

    def _environment(self, requirements: bytes) -> Path:
        # Short, because Windows limits the length of paths and packages nest deeply.
        parts = (sys.version.encode(), requirements)
        digest = hashlib.sha256(b"".join(hashlib.sha256(part).digest() for part in parts))
        return self._environments / digest.hexdigest()[:16]

    def _install(self, requirements: bytes, limits: Limits) -> None:
        environment = self._environment(requirements)
        self._environments.mkdir(parents=True, exist_ok=True)
        lock = environment.with_suffix(".lock")
        with local_job.locked(lock, timeout_s=limits.timeout_s) as held:
            if not held:
                raise PackageError("another command is still installing the same requirements")
            if (environment / _READY).exists():
                return
            if environment.exists():
                shutil.rmtree(environment)  # Left by an install that was interrupted.
            _run_tool([sys.executable, "-m", "venv", str(environment)], environment, limits)
            listed = environment / "requirements.txt"
            listed.write_bytes(requirements)
            pip = [str(_python(environment)), "-m", "pip", "install", "--no-input"]
            # Only wheels: installing one copies files and runs none of its code.
            pip += ["--disable-pip-version-check", "--progress-bar=off", "--only-binary=:all:"]
            _run_tool([*pip, "--requirement", str(listed)], environment, limits)
            (environment / _READY).touch()


class LocalWorker:
    """Runs each job as a process, under ``local_job``, which outlives mlteam."""

    sandboxed = False

    def __init__(self, root: Path, packages: LocalPackages) -> None:
        self._jobs = root / "jobs"
        self._packages = packages

    def submit(self, job: Job) -> str:
        folder = self._jobs / job.name
        if not (folder / local_job.JOB).exists():
            self._prepare(folder, job)
        if (folder / local_job.STARTED).exists():
            return job.name
        supervisor = subprocess.Popen(
            [sys.executable, "-m", "agentic_ml_team.local_job", str(folder)],
            # Not the job's folder: Windows does not delete a folder that a process is in, and
            # this one takes a moment to exit after it has released its lock.
            cwd=self._jobs,
            env=_environment(folder),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,  # so that Ctrl+C in mlteam's terminal does not reach it
            creationflags=local_job.NO_WINDOW,
        )
        deadline = time.monotonic() + 30
        while not (folder / local_job.STARTED).exists():
            if time.monotonic() > deadline:
                supervisor.kill()
                raise WorkerError(f"job {job.name} did not start")
            time.sleep(0.02)
        return job.name

    def status(self, job_id: str) -> JobStatus:
        folder = self._jobs / job_id
        if not folder.exists():
            return JobStatus(JobState.FAILED, _GONE, lost=True)
        if not (folder / local_job.STARTED).exists():
            return JobStatus(JobState.RUNNING)
        started = local_job.read_json(folder / local_job.STARTED)["at"]
        # The lock is tried first: a job that ends in between has left its result by then.
        ended = self._has_ended(folder)
        if (folder / local_job.RESULT).exists():
            result = local_job.read_json(folder / local_job.RESULT)
            runtime_s = max(result["at"] - started, 0)
            if result["reason"] is None and result["code"] == 0:
                return JobStatus(JobState.SUCCEEDED, runtime_s=runtime_s)
            reason = result["reason"] or f"exited with code {result['code']}"
            return JobStatus(JobState.FAILED, reason, runtime_s)
        runtime_s = max(time.time() - started, 0)
        if ended:
            return JobStatus(JobState.FAILED, _GONE, runtime_s, lost=True)
        return JobStatus(JobState.RUNNING, runtime_s=runtime_s)

    def logs(self, job_id: str) -> str | None:
        folder = self._jobs / job_id
        if not folder.exists():
            return None
        log = folder / local_job.LOG
        return log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""

    def cancel(self, job_id: str) -> None:
        folder = self._jobs / job_id
        if not folder.exists():
            return
        (folder / local_job.CANCEL).touch()
        if (folder / local_job.STARTED).exists() and not self._has_ended(folder, timeout_s=15):
            raise WorkerError(f"could not stop job {job_id}")

    def remove(self, job_id: str) -> None:
        folder = self._jobs / job_id
        if not folder.exists():
            return
        self.cancel(job_id)
        # Something the job started may still hold a file open, which Windows does not delete.
        shutil.rmtree(folder, ignore_errors=True)

    def _has_ended(self, folder: Path, timeout_s: float = 0) -> bool:
        with local_job.locked(folder / local_job.LOCK, timeout_s) as free:
            return free

    def _prepare(self, folder: Path, job: Job) -> None:
        refuse_links(job)
        if folder.exists():
            shutil.rmtree(folder)  # Left by a submit that was interrupted.
        # Copies, so that the job cannot change the originals through them. The data's own folder
        # is not given either: next to the training rows are the sealed test rows.
        paths = {"/data": folder / "data", "/output": job.output.resolve()}
        (folder / "tmp").mkdir(parents=True)
        paths["/output"].mkdir(parents=True, exist_ok=True)
        if job.data.is_dir():
            shutil.copytree(job.data, paths["/data"])
        else:
            paths["/data"].mkdir()
            shutil.copy(job.data, paths["/data"])
        if job.package is not None:
            paths["/package"] = shutil.copytree(job.package, folder / "package")
        if job.models is not None:
            paths["/models"] = job.models.resolve()  # Not a copy: it is large.

        name, *arguments = job.command
        cwd = folder / "tmp"
        program: tuple[str, ...] = (name,)
        if name == "python":
            program = (self._packages.python(job.image),)
        elif name == "predict":
            cwd, program = self._packages.command(job.image)
        environment = _environment(folder / "tmp")
        for path, local in paths.items():
            environment[f"MLTEAM_JOB_{path[1:].upper()}"] = str(local)
        content = {
            "command": [*program, *(_translate(argument, paths) for argument in arguments)],
            "cwd": str(cwd),
            "env": environment,
            "timeout_s": job.limits.timeout_s,
        }
        local_job.write_json(folder / local_job.JOB, content)


def _translate(argument: str, paths: dict[str, Path]) -> str:
    """The local path for an argument that is a path in a container, or else the argument."""
    for path, local in paths.items():
        if argument == path or argument.startswith(f"{path}/"):
            return str(local / argument[len(path) + 1 :])
    return argument


def _environment(home: Path) -> dict[str, str]:
    passed_on = {name: os.environ[name] for name in _PASSED_ON if name in os.environ}
    folders = dict.fromkeys(("HOME", "USERPROFILE", "TMPDIR", "TEMP", "TMP"), str(home))
    # As in a package's image. Without the second, its folder would change when it runs.
    python = {"PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
    return passed_on | folders | python


def _run_tool(command: list[str], environment: Path, limits: Limits) -> None:
    home = environment.with_suffix(".tmp")
    home.mkdir(exist_ok=True)
    env = _environment(home) | {name: os.environ[name] for name in _PIP_ALSO if name in os.environ}
    try:
        result = subprocess.run(
            command,
            env=env,
            cwd=home,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=limits.timeout_s,
        )
    except subprocess.TimeoutExpired:
        raise PackageError(
            "the model package did not build",
            f"installing its requirements exceeded the time limit of {limits.timeout_s} seconds",
        ) from None
    finally:
        shutil.rmtree(home, ignore_errors=True)
    if result.returncode != 0:
        raise PackageError("the model package did not build", result.stdout.strip()[-3000:])


def _python(environment: Path) -> Path:
    windows = sys.platform == "win32"
    return environment / ("Scripts/python.exe" if windows else "bin/python")


def _read_files(folder: Path) -> dict[str, bytes]:
    """The folder's files by relative path. A job wrote them, so links are refused."""
    files: dict[str, bytes] = {}
    for path in sorted(folder.iterdir()):
        if is_plain_folder(path):
            nested = _read_files(path)
            files |= {f"{path.name}/{name}": content for name, content in nested.items()}
        elif is_plain_file(path):
            files[path.name] = path.read_bytes()
        else:
            raise PackageError(f"{path.name} in the model package is not a regular file")
    return files


def _hash_files(files: dict[str, bytes]) -> str:
    listed = sorted((name, hashlib.sha256(content).hexdigest()) for name, content in files.items())
    return hashlib.sha256(json.dumps(listed).encode()).hexdigest()
