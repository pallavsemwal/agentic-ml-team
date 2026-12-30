"""Runs the training script next to it, ``train.py``, under a time limit that it cannot change.

mlteam's own code. Every neural training job starts with it: an agent may write ``train.py``, but
not this file. Called as ``mlteam_neural_runner.py --time-limit <seconds>``.

- ``train.py`` runs in a process of its own. At the time limit, that process and all that it started
  are killed, and what it left as its package is removed: half a model is not a model.
- The report, ``mlteam_fit.json``, is written after the script has ended, so nothing that the script
  wrote there stays. It has the script's time as seen from outside. The peak of the GPU's memory is
  the one number that the script's own process has to tell.
- Python runs this with ``-P``, so the folder with the script is not where modules are looked for.
  It is added as the last place, so that no file next to the script replaces another module (#139).

``train.py`` gets no arguments. It finds its inputs in fixed places; see ``neural``.
"""

import argparse
import contextlib
import json
import os
import runpy
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).with_name("train.py")
OUTPUT = Path(os.environ.get("MLTEAM_JOB_OUTPUT", "/output"))
PACKAGE = OUTPUT / "package"
REPORT = OUTPUT / "mlteam_fit.json"
MEMORY = Path("/tmp/mlteam_peak_vram")

CUT_OFF = 124  # The exit code of a job that ran out of time, as `timeout` has it.


def run_script() -> None:
    """In the script's own process: run it, then note the most GPU memory that it held."""
    sys.argv = [str(SCRIPT)]
    sys.path.append(str(SCRIPT.parent))
    try:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    finally:
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            MEMORY.write_text(str(torch.cuda.max_memory_reserved() // 2**20))


def remove(path: Path) -> None:
    """Remove whatever the script put there, without following a link."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def kill_all_of(script: int) -> None:
    """Kill the script and all that it started. A process can leave the script's group, so in a
    job's container this kills every process but this one and the container's first.
    """
    try:
        # The worker starts a container with `timeout`. No other machine has that as process 1,
        # and there, -1 would also kill what isn't ours.
        in_container = Path("/proc/1/comm").read_text().strip() == "timeout"
    except OSError:
        in_container = False
    with contextlib.suppress(ProcessLookupError):
        if in_container:
            os.kill(-1, signal.SIGKILL)
        else:
            os.killpg(script, signal.SIGKILL)


def peak_vram_mb() -> int | None:
    try:
        return int(MEMORY.read_text())
    except (OSError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-limit", type=float)
    parser.add_argument("--script", action="store_true")
    arguments = parser.parse_args()
    if arguments.script:
        run_script()
        return

    started = time.monotonic()
    script = subprocess.Popen([sys.executable, "-P", __file__, "--script"], start_new_session=True)
    try:
        code = script.wait(timeout=arguments.time_limit)
        cut_off = False
    except subprocess.TimeoutExpired:
        code, cut_off = None, True
    seconds = time.monotonic() - started
    kill_all_of(script.pid)  # Also what a script that has ended left running.
    script.wait()
    if cut_off:
        remove(PACKAGE)
        print(f"mlteam: train.py was stopped at its time limit of {arguments.time_limit:g} s")
    report = {
        "seconds": round(seconds, 2),
        "time_limit_s": arguments.time_limit,
        "cut_off": cut_off,
        "exit_code": code,
        "peak_vram_mb": peak_vram_mb(),
    }
    remove(REPORT)
    REPORT.write_text(json.dumps(report), encoding="utf-8")
    if code is None:
        sys.exit(CUT_OFF)
    # A script that a signal killed has a negative code, which no process can end with.
    sys.exit(code if code >= 0 else 1)


if __name__ == "__main__":
    main()
