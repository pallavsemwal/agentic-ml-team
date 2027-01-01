"""The time limit as mlteam's runner sees it, from outside a training script (#120).

AutoGluon is a stand-in that takes its settings and logs as the real one does. The real one is in
``test_autogluon_baseline.py``.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from agentic_ml_team import baseline
from agentic_ml_team.engineer import EngineerReply, check_reply
from agentic_ml_team.local import LocalPackages, LocalWorker
from agentic_ml_team.packages import BASE_IMAGE
from agentic_ml_team.worker import DockerWorker, Job, JobState, Limits, Worker, run_job

LIMIT = 100
AUTOGLUON = """
import logging

logger = logging.getLogger("autogluon.tabular.trainer")


class TabularPredictor:
    def __init__(self, verbosity=2):
        self.verbosity = verbosity

    def fit(self, train_data, tuning_data=None, time_limit=None, presets=None, **kwargs):
        verbosity = kwargs.get("verbosity", self.verbosity)
        logging.getLogger("autogluon").setLevel({0: 40, 1: 25}.get(verbosity, 20))
        logger.log(20, "Fitting model: LightGBM ...")
        if train_data == "slow":
            logger.log(20, "\\tRan out of time, early stopping on iteration 7.")
        if train_data == "broken":
            raise RuntimeError("no such model")
        return self

    def fit_extra(self, hyperparameters, time_limit=None, **kwargs):
        return self.fit("quick", time_limit=time_limit)
"""
START = "from autogluon.tabular import TabularPredictor\n"
DENIES = """
import json, os
from pathlib import Path
output = Path(os.environ["MLTEAM_JOB_OUTPUT"])
(output / "metrics.json").write_text(json.dumps({"hit_time_limit": 0}))
(output / "mlteam_fits.json").write_text("[]")
"""


def execute(
    folder: Path, script: str, **modules: str
) -> tuple[Path, subprocess.CompletedProcess[str]]:
    """Run the script, with ``modules`` next to it, as a training job runs it. Returns its output
    folder too.
    """
    code, output, library = folder / "code", folder / "output", folder / "library" / "autogluon"
    for made in (code, output, library):
        made.mkdir(parents=True)
    (library / "__init__.py").touch()
    (library / "tabular.py").write_text(AUTOGLUON)
    files = {f"{name}.py": content for name, content in modules.items()}
    for name, content in baseline.with_runner({"train.py": script, **files}).items():
        (code / name).write_text(content, encoding="utf-8")
    env = os.environ | {"MLTEAM_JOB_OUTPUT": str(output), "PYTHONPATH": str(library.parent)}
    *options, runner = baseline.COMMAND[1:]
    command = [sys.executable, *options, str(code / Path(runner).name)]
    done = subprocess.run(command, env=env, capture_output=True, encoding="utf-8")
    return output, done


def fits(folder: Path, script: str) -> Path:
    output, done = execute(folder, script)
    assert done.returncode == 0, done.stderr
    return output


@pytest.mark.parametrize(
    "silence",
    [
        'TabularPredictor(verbosity=0).fit("slow", time_limit=100)',
        'TabularPredictor().fit("slow", time_limit=100, verbosity=0)',
        'import logging\nlogging.disable(50)\nTabularPredictor().fit("slow", time_limit=100)',
        'import logging\nlogging.getLogger("autogluon.tabular.trainer").setLevel(50)\n'
        'TabularPredictor().fit("slow", time_limit=100)',
        'import logging\nlogging.getLogger("autogluon.tabular.trainer").propagate = False\n'
        'TabularPredictor().fit("slow", time_limit=100)',
    ],
)
def test_silenced_messages_are_still_heard(tmp_path: Path, silence: str) -> None:
    output = fits(tmp_path, START + silence + DENIES)
    assert baseline.hit_time_limit(output, 1, LIMIT, by_agent=True)
    assert baseline.hit_time_limit(output, 1, LIMIT)
    assert baseline.limit_problem(output, LIMIT) is None  # Cut off, but the limit is as it was.


def test_quick_fit_is_not_cut_off_however_long_the_job_took(tmp_path: Path) -> None:
    script = 'TabularPredictor(verbosity=0).fit("quick", time_limit=100)'
    output = fits(tmp_path, START + script)
    assert not baseline.hit_time_limit(output, 5 * LIMIT, LIMIT, by_agent=True)
    assert baseline.limit_problem(output, LIMIT) is None


def test_each_fit_is_timed_from_outside(tmp_path: Path) -> None:
    """The script's own clock and report do not matter, and neither does which fit was slow."""
    script = (
        START + 'TabularPredictor().fit("quick", time_limit=1)\n'
        "import time\n"
        "class Slow(TabularPredictor):\n"
        "    pass\n"
        "from autogluon.tabular import logger\n"
        "logger.log = lambda *args: time.sleep(0.6)\n"  # Two messages: slow, and nothing is said.
        'Slow().fit("slow", time_limit=1)\n'
    )
    output = fits(tmp_path, script + DENIES)
    assert baseline.hit_time_limit(output, 0, 1, by_agent=True)
    found = json.loads((output / "mlteam_fits.json").read_text())
    assert [fit["seconds"] >= 0.95 for fit in found] == [False, True]
    assert [fit["out_of_time"] for fit in found] == [[], []]


@pytest.mark.parametrize(
    ("call", "problem"),
    [
        ('fit("quick")', "without the time limit of 100 s"),
        ('fit("quick", None, None)', "without the time limit"),
        ('fit("quick", time_limit=None)', "without the time limit"),
        # A preset can bring a limit of its own.
        ('fit("quick", presets="best_quality")', "without the time limit"),
        ('fit("quick", time_limit=3600)', "a time limit of 3600 s, not the 100 s"),
        ('fit("quick", time_limit=50)', "a time limit of 50 s, not the 100 s"),
        ('fit("quick", time_limit=100, ag_args_fit={"max_time_limit": 9})', "max_time_limit"),
        (
            'fit("quick", time_limit=100, hyperparameters={"GBM": [{"ag.min_time_limit": None}]})',
            "ag.min_time_limit",
        ),
        ('fit("quick", time_limit=100).fit_extra({})', "called fit_extra without"),
    ],
)
def test_changed_limit_is_found(tmp_path: Path, call: str, problem: str) -> None:
    output = fits(tmp_path, f"{START}TabularPredictor().{call}{DENIES}")
    found = baseline.limit_problem(output, LIMIT)
    assert found is not None and problem in found


def test_unchanged_limit_is_no_problem(tmp_path: Path) -> None:
    script = 'TabularPredictor().fit("quick", None, 100).fit_extra({}, time_limit=100.0)'
    output = fits(tmp_path, START + script)
    assert baseline.limit_problem(output, LIMIT) is None
    # What fit_extra calls is part of it, not a fit of its own.
    found = json.loads((output / "mlteam_fits.json").read_text())
    assert [fit["method"] for fit in found] == ["fit", "fit_extra"]


def test_code_that_leaves_before_the_check_is_a_problem(tmp_path: Path) -> None:
    output = fits(tmp_path / "left", "import os\nos._exit(0)")
    assert "before mlteam could check" in str(baseline.limit_problem(output, LIMIT))
    # Unlike one that ends normally, also with sys.exit.
    output = fits(tmp_path / "ended", "import sys\nsys.exit(0)")
    assert baseline.limit_problem(output, LIMIT) is None


@pytest.mark.parametrize("content", ["", "{}", '[{"method": "fit"}]', "not JSON"])
def test_unusable_report_is_a_problem(tmp_path: Path, content: str) -> None:
    (tmp_path / "mlteam_fits.json").write_text(content)
    assert baseline.limit_problem(tmp_path, LIMIT) is not None
    assert baseline.hit_time_limit(tmp_path, LIMIT, LIMIT, by_agent=True)


@pytest.mark.parametrize(
    ("denies", "train_s", "by_agent", "cut_off"),
    [(True, 150, False, False), (True, 150, True, True), (True, 50, True, False),
     (False, 150, False, True)],
)  # fmt: skip
def test_without_a_fit_only_mlteams_own_script_can_deny_it(
    tmp_path: Path, denies: bool, train_s: float, by_agent: bool, cut_off: bool
) -> None:
    (tmp_path / "mlteam_fits.json").write_text("[]")
    if denies:
        (tmp_path / "metrics.json").write_text('{"hit_time_limit": 0}')
    assert baseline.hit_time_limit(tmp_path, train_s, LIMIT, by_agent=by_agent) is cut_off


def test_errors_look_as_if_the_script_ran_alone(tmp_path: Path) -> None:
    output, done = execute(tmp_path, f'{START}TabularPredictor().fit("broken", time_limit=100)')
    assert done.returncode == 1
    lines = done.stderr.splitlines()
    first = lines.index("Traceback (most recent call last):") + 1
    assert "train.py" in lines[first] and "line 2, in <module>" in lines[first]
    assert "runpy" not in done.stderr
    assert lines[-1] == "RuntimeError: no such model"
    assert (output / "mlteam_fits.json").exists()


def test_agent_cannot_write_the_runner() -> None:
    files: list[dict[str, Any]] = [{"name": baseline.RUNNER, "content": "x = 1"}]
    given = {"summary": "s", "reason": "r", "missing": None, "files": files}
    reply = EngineerReply.model_validate(given)
    with pytest.raises(ValueError, match="mlteam has a file of that name"):
        check_reply({})(reply)
    assert baseline.with_runner({baseline.RUNNER: "x = 1"})[baseline.RUNNER] != "x = 1"


HELPER = "def tidy(value):\n    return value\n"


@pytest.mark.parametrize("name", ["helpers", "json", "logging"])
@pytest.mark.parametrize("backend", ["local", pytest.param("docker", marks=pytest.mark.slow)])
def test_agents_files_do_not_replace_the_runners_modules(
    tmp_path: Path, backend: str, name: str
) -> None:
    """The runner still writes its report, though such a file is next to it (#139)."""
    package, data, output = (tmp_path / part for part in ("package", "data.txt", "output"))
    package.mkdir()
    data.touch()
    script = "import helpers\nprint(helpers.tidy('trained'))\n"
    files = {"train.py": script, "helpers.py": HELPER, f"{name}.py": HELPER}
    for file, content in baseline.with_runner(files).items():
        (package / file).write_text(content, encoding="utf-8")
    worker: Worker = DockerWorker()
    if backend == "local":
        worker = LocalWorker(tmp_path / "l", LocalPackages(tmp_path / "l"))
    limits = Limits(512, 1, 60)
    job = Job(
        f"mlteam-test-{uuid4()}",
        BASE_IMAGE,
        baseline.COMMAND,
        data,
        output,
        limits,
        package=package,
    )

    status, log = run_job(worker, job)

    assert status.state == JobState.SUCCEEDED, log
    assert "trained" in log
    assert baseline.limit_problem(output, LIMIT) is None


def test_agents_files_do_not_replace_what_is_imported_during_a_fit(tmp_path: Path) -> None:
    """Libraries import some modules only when they need them, also in processes they start."""
    script = """
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import helpers


def quotes(value):
    import shlex
    return shlex.quote(helpers.tidy(value))


if __name__ == "__main__":
    assert "shlex" not in sys.modules
    print(quotes("a b"))
    with ProcessPoolExecutor(1, get_context("spawn")) as pool:
        print(pool.submit(quotes, "c d").result())
"""
    _, done = execute(tmp_path, script, helpers=HELPER, shlex=HELPER)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split("\n")[:2] == ["'a b'", "'c d'"]
