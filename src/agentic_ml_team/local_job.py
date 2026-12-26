"""Runs one local job and records how it ended. Started by ``local.LocalWorker``.

It is a process of its own, so that the time limit holds, and the job's end is recorded, even if
mlteam itself has exited. It holds a lock on the job's folder while it lives; nothing else says
reliably whether it still does, as process IDs are reused.

The folder holds ``job.json`` (the command, folder, environment and time limit), and then gets
``started.json``, ``log.txt`` and, at the end, ``result.json``. A file named ``cancel`` stops the
job.
"""

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

JOB, STARTED, RESULT, CANCEL = "job.json", "started.json", "result.json", "cancel"
LOG, LOCK = "log.txt", "lock"

# How long to wait for a file that Windows keeps out of reach.
FILE_WAIT_S = 5.0

# On Windows, a hidden console of its own: Ctrl+C in mlteam's terminal does not reach the job.
NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


@contextmanager
def locked(path: Path, timeout_s: float) -> Iterator[bool]:
    """Hold a lock on the file, and yield whether that worked in time. It ends with the process."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        deadline = time.monotonic() + timeout_s
        while not (held := _try_lock(descriptor)) and time.monotonic() < deadline:
            time.sleep(0.05)
        yield held
    finally:
        os.close(descriptor)  # which releases the lock


def _try_lock(descriptor: int) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _when_free[T](use: Callable[[], T]) -> T:
    """Use a file as soon as Windows allows it. It refuses to open a file while that is being
    swapped in, and to swap one that is open, both only for a moment. One that stays out of reach
    is an error.
    """
    deadline = time.monotonic() + FILE_WAIT_S
    while True:
        try:
            return use()
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.01)


def write_json(path: Path, content: dict[str, Any]) -> None:
    """Write the file so that nobody reads half of it."""
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(content), encoding="utf-8")
    _when_free(lambda: partial.replace(path))


def read_json(path: Path) -> dict[str, Any]:
    content: dict[str, Any] = json.loads(_when_free(lambda: path.read_text(encoding="utf-8")))
    return content


def supervise(folder: Path) -> None:
    with locked(folder / LOCK, timeout_s=5) as held:
        # An interrupted submit that is repeated can start two of these; one job is enough.
        if not held or (folder / STARTED).exists():
            return
        job = json.loads((folder / JOB).read_text(encoding="utf-8"))
        write_json(folder / STARTED, {"at": time.time()})
        code, reason = _run(folder, job)
        write_json(folder / RESULT, {"at": time.time(), "code": code, "reason": reason})


def _run(folder: Path, job: dict[str, Any]) -> tuple[int | None, str | None]:
    deadline = time.monotonic() + job["timeout_s"]
    if (folder / CANCEL).exists():
        return None, "was cancelled"
    with (folder / LOG).open("wb") as log:
        try:
            process = subprocess.Popen(
                job["command"],
                cwd=job["cwd"],
                env=job["env"],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # so that _kill reaches what the job started, too
                creationflags=NO_WINDOW,
            )
        except OSError as error:
            return None, f"could not start: {error}"
        reason = None
        while process.poll() is None:
            if (folder / CANCEL).exists():
                reason = "was cancelled"
            elif time.monotonic() > deadline:
                reason = f"exceeded the time limit of {job['timeout_s']} seconds"
            if reason is not None:
                _kill(process)
                break
            time.sleep(0.05)
        return process.wait(), reason


def _kill(process: subprocess.Popen[bytes]) -> None:
    """Stop the job and the processes it started."""
    if sys.platform == "win32":
        command = ["taskkill", "/T", "/F", "/PID", str(process.pid)]
        subprocess.run(command, capture_output=True, creationflags=NO_WINDOW)
    else:
        os.killpg(process.pid, signal.SIGKILL)
    process.kill()  # In case that did not work. Does nothing to a process that has ended.


if __name__ == "__main__":
    supervise(Path(sys.argv[1]))
