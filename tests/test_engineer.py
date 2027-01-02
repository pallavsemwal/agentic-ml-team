"""The ML engineer: a proposal becomes a candidate package, tried on a small sample first."""

import json
import subprocess
import sys
from collections.abc import Callable
from decimal import Decimal
from importlib.metadata import packages_distributions
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import anthropic
import numpy as np
import openai
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from agentic_ml_team import agents, baseline, engineer, notebook, proposals
from agentic_ml_team.config import load_settings
from agentic_ml_team.cross_validation import hash_files
from agentic_ml_team.engineer import (
    BuildOptions,
    Candidate,
    EngineerReply,
    NotBuildable,
    check_reply,
    diff,
    safe_error,
    sample,
)
from agentic_ml_team.evaluator import Evaluator
from agentic_ml_team.execution import Executor
from agentic_ml_team.llm import Llm, LlmAccess
from agentic_ml_team.local import LocalPackages, LocalWorker
from agentic_ml_team.packages import build_package, prepare_environment, resolve_package
from agentic_ml_team.proposals import LONGEST_REASON, GatedAction, ProposalDraft
from agentic_ml_team.run_key import hash_data
from agentic_ml_team.spec import Data, Evaluation, ModelSpec, Problem, TrainingSettings
from agentic_ml_team.spend import CapError, Caps
from agentic_ml_team.store import (
    Attempt,
    AttemptState,
    Champion,
    Experiment,
    JobSplit,
    LogicalJob,
    Outcome,
    Run,
    Training,
)
from agentic_ml_team.worker import DockerWorker, JobState, JobStatus, Limits
from fake_claude import FakeClaude, Reply

MODEL = "claude-sonnet-5-5"
LIMITS = Limits(memory_mb=2048, cpus=2, timeout_s=600)
OPTIONS = BuildOptions(rows=60, time_limit_s=2, timeout_s=60, repairs=2)
SECRET = "Featherstonehaugh"  # In a text column of every row.

# A stand-in for the baseline: the share of survivors for each value of x.
TRAIN = """\
import json, os, shutil
from pathlib import Path
import pandas as pd

here = Path(__file__).parent
output = Path(os.environ["MLTEAM_JOB_OUTPUT"])
[data] = Path(os.environ["MLTEAM_JOB_DATA"]).iterdir()
settings = json.loads((here / "settings.json").read_text())
table = pd.read_parquet(data)
print(f"rows={len(table)} limit={settings['time_limit_s']} seed={settings['seed']}")
key = table["x"]
rates = table.groupby(key)[settings["target"]].mean()
package = output / "package"
package.mkdir()
(package / "model.json").write_text(json.dumps({str(k): v for k, v in rates.items()}))
for name in ("predict.py", "requirements.txt"):
    shutil.copyfile(here / name, package / name)
"""
PREDICT = """\
import argparse, json
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser()
for name in ("--input", "--output", "--artifacts"):
    parser.add_argument(name)
args = parser.parse_args()
rates = json.loads((Path(args.artifacts) / "model.json").read_text())
rows = pd.read_parquet(args.input)
key = rows["x"]
ones = [rates.get(str(k), 0.5) for k in key]
out = pd.DataFrame({"mlteam_row_id": rows["mlteam_row_id"]})
out["probability_0"] = [1 - p for p in ones]
out["probability_1"] = ones
out.to_parquet(args.output, index=False)
"""
CODE = {"train.py": TRAIN, "predict.py": PREDICT}


def edited(name: str, old: str, new: str) -> dict[str, str]:
    assert old in CODE[name]
    return {"name": name, "content": CODE[name].replace(old, new)}


def reply(*files: dict[str, str], summary: str = "Adds the sum") -> dict[str, Any]:
    said = {"summary": summary, "reason": "It is the least code", "missing": None}
    return said | {"files": list(files)}


WORKS = reply(
    edited("train.py", 'key = table["x"]', 'key = table["x"] + table["z"]'),
    edited("predict.py", 'key = rows["x"]', 'key = rows["x"] + rows["z"]'),
)
# Fails, and names a value of the data in its error.
BREAKS = reply(
    edited("train.py", 'key = table["x"]', 'key = table["name"].astype(float)'),
    summary="Uses the name",
)
BAD_PREDICTIONS = reply(edited("predict.py", "[1 - p for p in ones]", "ones"))


# An operation of TRAIN, and a second check that finds it there.
RATES = 'rates = table.groupby(key)[settings["target"]].mean()'
CONFIRMED = {
    "complete_evidence": {
        "file": "train.py",
        "start_line": TRAIN.splitlines().index(RATES) + 1,
        "end_line": TRAIN.splitlines().index(RATES) + 1,
        "behavior": "Averages the target for each group",
        "assumption": None,
    }
}


# The reply.


def test_both_providers_accept_the_schema() -> None:
    assert anthropic.transform_schema(EngineerReply)
    assert openai.pydantic_function_tool(EngineerReply)["function"]["strict"]


@pytest.mark.parametrize(
    ("files", "problem"),
    [
        ([], "at least one file"),
        ([{"name": "settings.json", "content": "{}"}], "settings.json"),
        ([{"name": "requirements.txt", "content": "x"}], "requirements.txt"),
        ([{"name": "../train.py", "content": "x = 1"}], "train.py"),
        ([{"name": "sub/a.py", "content": "x = 1"}], "sub/a.py"),
        ([{"name": "train.py", "content": "def f(:\n"}], "train.py, line 1"),
        ([{"name": "train.py", "content": "x = '\0'"}], "train.py"),
        ([{"name": "a.py", "content": "x = 1"}] * 2, "a.py twice"),
        ([{"name": "train.py", "content": TRAIN}], "changes nothing"),
        (
            [{"name": "train.py", "content": f'"""Sums x and z."""\n{TRAIN}\n# Done.\n'}],
            "nothing but comments",
        ),
        # These would replace the module for every library that the code uses.
        ([{"name": "json.py", "content": "x = 1"}], "json.py: .* standard library.* another name"),
        ([{"name": "fcntl.py", "content": "x = 1"}], "fcntl.py: .* standard library"),  # Not on
        ([{"name": "winreg.py", "content": "x = 1"}], "winreg.py: .* standard library"),  # both.
        (
            [{"name": "numpy.py", "content": "x = 1"}],
            "numpy.py: .* installed package.* another name",
        ),
        ([{"name": "autogluon.py", "content": "x = 1"}], "autogluon.py: .* installed package"),
        ([{"name": "sklearn.py", "content": "x = 1"}], "sklearn.py: .* installed package"),
    ],
)
def test_unusable_code_is_refused(files: list[dict[str, str]], problem: str) -> None:
    given = EngineerReply.model_validate(reply(*files))
    with pytest.raises(ValueError, match=problem):
        check_reply(CODE)(given)


def test_a_repair_may_not_go_back_to_the_champions_code() -> None:
    """It would train and be scored, and say nothing about the idea."""
    failed = CODE | {"train.py": BREAKS["files"][0]["content"]}
    back = reply({"name": "train.py", "content": f"# The sum of x and z.\n{TRAIN}"})
    with pytest.raises(ValueError, match="same as the champion's, so the proposed change is not"):
        check_reply(failed, champion=CODE)(EngineerReply.model_validate(back))
    check_reply(failed, champion=CODE)(EngineerReply.model_validate(WORKS))


def test_code_that_leaves_part_of_the_idea_out_is_refused() -> None:
    honest = WORKS | {"missing": "The sum is not used yet"}
    with pytest.raises(ValueError, match=r"whole proposed change.* not: The sum is not used yet"):
        check_reply(CODE)(EngineerReply.model_validate(honest))


def test_a_short_reason_is_required() -> None:
    without = {name: value for name, value in WORKS.items() if name != "reason"}
    for bad in (without, WORKS | {"reason": " "}, WORKS | {"reason": "x" * (LONGEST_REASON + 1)}):
        with pytest.raises(ValidationError, match="reason"):
            EngineerReply.model_validate(bad)


def test_changed_and_new_python_files_are_accepted() -> None:
    new = {"name": "features.py", "content": "def add(table):\n    return table\n"}
    check_reply(CODE)(EngineerReply.model_validate(reply(new, *WORKS["files"])))


def test_names_of_installed_packages_are_those_they_are_imported_as() -> None:
    """For the packages that mlteam has too. A slow test compares all with the job's environment."""
    pinned = {line.split("==")[0] for line in baseline.requirements().splitlines()}
    shared = {
        module
        for module, packages in packages_distributions().items()
        if {package.lower().replace("_", "-") for package in packages} & pinned
        and module.isidentifier()
        and not module.endswith("__mypyc")
    }
    assert {"PIL", "dateutil", "pandas", "sklearn", "yaml"} <= shared
    assert shared <= baseline.installed_modules()
    assert "autogluon" in baseline.installed_modules()


def test_diff_shows_changed_and_new_files_only() -> None:
    after = CODE | {"train.py": TRAIN.replace("rates", "means"), "features.py": "x = 1\n"}
    shown = diff(CODE, after)
    assert "--- a/train.py\n+++ b/train.py" in shown
    assert "--- /dev/null\n+++ b/features.py" in shown
    assert "+x = 1" in shown
    assert "predict.py\n+++" not in shown
    assert diff(CODE, CODE) == ""


# The sample.


def test_sample_has_every_class_and_keeps_the_two_parts_apart() -> None:
    labels = pa.chunked_array([[0] * 900 + [1] * 80 + [2] * 20 + [None] * 50])
    fitted, checked = sample(labels, 100)
    assert not set(fitted) & set(checked)
    assert 100 <= len(fitted) + len(checked) <= 130
    values = np.array(labels.to_pylist(), dtype=object)
    assert None not in set(values[fitted]) | set(values[checked])
    # AutoGluon leaves out a class with fewer than 10 rows.
    for name in (0, 1, 2):
        assert (values[fitted] == name).sum() >= 10
    assert len(checked) >= 10
    again = sample(labels, 100)
    assert (again[0] == fitted).all() and (again[1] == checked).all()


def test_sample_of_little_data_uses_all_of_it() -> None:
    fitted, checked = sample(pa.chunked_array([[0, 1, 0, 1]]), 100)
    assert sorted(fitted) == [0, 1, 2, 3]
    assert len(checked)


# What the agent sees of an error.

TABLE = pa.table(
    {"name": [f"{SECRET}, Mr. Owen", None], "fare": [71.2833, 8.05], "ticket": [349909, 17463]}
)


def test_error_names_the_place_and_the_kind_but_no_values() -> None:
    log = f"""\
PRINTED {SECRET}
Traceback (most recent call last):
  File "C:\\Users\\someone\\jobs\\package\\train.py", line 12, in <module>
    key = table["name"].astype(float)
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/lib/python3.12/site-packages/pandas/core/generic.py", line 6643, in astype
    new_data = self._mgr.astype(dtype=dtype)
ValueError: could not convert string to float: '{SECRET}, Mr. Owen' 71.2833 71.28 349909 in fare
"""
    shown = safe_error(log, TABLE, {"train.py": 'key = table["name"].astype(float)'})
    for leaked in (SECRET, "Owen", "71.28", "349909", "someone", "PRINTED"):
        assert leaked not in shown
    assert "train.py, line 12, in <module>" in shown
    assert 'key = table["name"].astype(float)' in shown
    assert "generic.py, line 6643" in shown
    assert "ValueError: could not convert string to float" in shown
    assert "in fare" in shown


def test_error_keeps_names_from_the_code_and_the_columns() -> None:
    log = 'Traceback (most recent call last):\n  File "/package/train.py", line 3, in f\n    x\n'
    shown = safe_error(log + "KeyError: 'fare_per_head'", TABLE, {"a.py": "fare_per_head"})
    assert "KeyError: 'fare_per_head'" in shown
    assert "KeyError: 'ticket'" in safe_error(log + "KeyError: 'ticket'", TABLE, {})


def test_output_without_an_error_is_not_shown() -> None:
    assert SECRET not in safe_error(f"rows of {SECRET}\nKilled", TABLE, {})


def test_long_error_is_shortened() -> None:
    log = "Traceback (most recent call last):\nValueError: " + "very long " * 1000
    assert len(safe_error(log, TABLE, {})) < 3000


# Settings.


def test_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql://unused")
    settings = load_settings()
    assert settings.engineer_model == MODEL
    assert BuildOptions.of(settings) == BuildOptions(200, 20, 300, 3)
    monkeypatch.setenv("MLTEAM_ENGINEER_MODEL", "openai:some-model")
    monkeypatch.setenv("MLTEAM_BUILD_REPAIRS", "0")
    settings = load_settings()
    assert settings.engineer_model == "openai:some-model"
    assert BuildOptions.of(settings).repairs == 0


# The node, on Postgres. Jobs run as processes, with the packages mlteam itself has.


class Packages(LocalPackages):
    """Installs nothing: the stand-in needs only pandas, which the tests have."""

    def _install(self, requirements: bytes, limits: Limits) -> None:
        pass

    def python(self, image: str) -> str:
        return sys.executable

    def command(self, package: str) -> tuple[Path, tuple[str, ...]]:
        folder = self._packages / package.removeprefix("local:")
        return folder, (sys.executable, str(folder / "predict.py"))


class Bench:
    """A run with a champion, and what the node needs to build on it."""

    def __init__(self, db: Engine, run: Run, root: Path, evaluation_dir: Path, usd: int) -> None:
        self.db, self.run, self.evaluation_dir = db, run, evaluation_dir
        packages = Packages(root / "local")
        self.worker = LocalWorker(root / "local", packages)
        self.caps = Caps(Decimal(5), Decimal(50))
        self.executor = Executor(
            db, self.worker, None, root / "runs", self.caps, Decimal(usd), LIMITS,
            warn=print, build=packages.build, prepare=packages.prepare,
        )  # fmt: skip
        self.evaluator = Evaluator(self.worker, root / "work", LIMITS, packages.resolve)

    def propose(
        self, change: dict[str, Any], turn: int = 1, new_method: bool = True, **extra: Any
    ) -> proposals.Proposal:
        draft = ProposalDraft.model_validate(
            {
                **extra,
                "hypothesis": "Relatives matter",
                "change": change,
                "competing_explanation": "c",
                "explanation_kind": "other",
                "disproof": "d",
                "finding_ids": [],
            }
        )
        rules = proposals.Rules(
            frozenset({"x", "z", "name"}),
            "survived",
            baseline.Options(("medium_quality", "good_quality"), 120),
        )
        with Session(self.db) as session, session.begin():
            [made] = proposals.record(
                session, self.run.id, [draft], round=1, turn=turn, rules=rules,
                price=lambda _: Decimal(0), new_method=new_method,
            )  # fmt: skip
        return made

    def build(self, proposal: proposals.Proposal, **more: Any) -> Candidate:
        columns = pq.read_schema(next(self.evaluation_dir.rglob("train.parquet")))
        spec = ModelSpec(
            problem=Problem(brief="Who survived?", target="survived", refs=[]),
            data=Data(
                version=self.run.data_hash,
                training_rows=9,
                columns=agents.describe_columns(columns.empty_table()),
            ),
            evaluation=Evaluation(metric="accuracy", direction="higher", split="s"),
        )
        given: dict[str, Any] = {"options": OPTIONS, "limits": LIMITS} | more
        llm = Llm(self.db, LlmAccess(), lambda: self.executor.check_caps(self.run.id))
        return engineer.run_node(
            self.db, llm, MODEL, self.executor, self.evaluator, self.evaluation_dir,
            run_id=self.run.id, proposal=proposal.id, spec=spec, **given,
        )  # fmt: skip

    def query(self, sql: str) -> list[dict[str, Any]]:
        with self.db.connect() as connection:
            return [dict(row) for row in connection.execute(text(sql)).mappings()]


OTHER = {"type": "other", "description": "Use the sum of x and z", "columns": ["x", "z"]}
FASTER = {"type": "training_settings", "preset": None, "time_limit_s": 30}


@pytest.fixture
def scripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "scripts"
    folder.mkdir()
    for name, content in CODE.items():
        (folder / name).write_text(content, encoding="utf-8")
    (folder / "requirements.txt").write_text("pandas\n")
    monkeypatch.setattr(baseline, "_FOLDER", folder)
    return folder


def champion(db: Engine, tmp_path: Path, freeze: Callable[[Path, str], None]) -> Run:
    """A run whose champion is the baseline, as cross-validation records it."""
    rng = np.random.default_rng(0)
    x, z = rng.integers(0, 3, 300), rng.integers(0, 3, 300)
    data = tmp_path / "titanic.parquet"
    columns = {"x": x, "z": z, "name": [f"{SECRET} {n}" for n in range(300)]}
    survived = ((x + z > 2) ^ (rng.random(300) < 0.1)).astype(int)
    pq.write_table(pa.table({**columns, "survived": survived}), data)
    freeze(data, "survived")
    settings = TrainingSettings(
        preset="medium_quality", time_limit_s=60, drop_columns=[], reason="r"
    )
    files = baseline.job_files(settings, target="survived", metric="log_loss", limits=LIMITS)
    run = Run(
        id=uuid4(), run_key="titanic/made-up", data_hash=hash_data(data), brief="b",
        budget_usd=Decimal(5), status="succeeded",
    )  # fmt: skip
    experiment = Experiment(
        id=uuid4(), run_id=run.id, number=1, hypothesis="h", status=Outcome.EVALUATED,
        config_hash=hash_files(files),
    )  # fmt: skip
    job = LogicalJob(
        id=uuid4(), experiment_id=experiment.id, split=JobSplit.HOLDOUT, fold=0, seed=0
    )
    attempt = Attempt(
        id=uuid4(), logical_job_id=job.id, number=1, submission_id="s",
        state=AttemptState.FINISHED,
    )  # fmt: skip
    training = Training(
        attempt_id=attempt.id, preset="medium_quality", time_limit_s=60, dropped_columns=[],
        reason="r",
    )  # fmt: skip
    crown = Champion(run_id=run.id, number=1, experiment_id=experiment.id)
    with Session(db, expire_on_commit=False) as session, session.begin():
        for row in (run, experiment, job, attempt, training, crown):
            session.add(row)
            session.flush()
    return run


@pytest.fixture
def bench(
    db: Engine,
    tmp_path: Path,
    scripts: Path,
    freeze: Callable[[Path, str], None],
    monkeypatch: pytest.MonkeyPatch,
) -> Bench:
    # The code in these tests is ours, so it may run without a sandbox.
    monkeypatch.setattr(LocalWorker, "sandboxed", True)
    run = champion(db, tmp_path, freeze)
    return Bench(db, run, tmp_path / "bench", tmp_path / "evaluation", usd=1)


def test_change_of_settings_is_built_without_asking_a_model(
    bench: Bench, claude: FakeClaude
) -> None:
    made = bench.build(bench.propose(FASTER))

    assert claude.requests == []
    assert made.status == Outcome.PENDING  # Ready to be cross-validated.
    assert made.package is not None and made.package.startswith("local:")
    # What is kept is the real configuration, not the sample's.
    assert json.loads(made.files["settings.json"])["time_limit_s"] == 30
    assert "seed" not in made.files["settings.json"]
    assert {n: made.files[n] for n in CODE} == CODE
    assert '"time_limit_s": 30' in made.diff
    first, second = bench.query("SELECT * FROM experiments ORDER BY number")
    assert (second["id"], second["number"]) == (made.experiment_id, 2)
    assert (second["parent_id"], second["status"]) == (first["id"], "pending")
    assert (second["package"], second["config_hash"]) == (made.package, hash_files(made.files))
    assert second["data_hash"] == bench.run.data_hash
    assert [row["experiment_id"] for row in bench.query("SELECT * FROM proposals")] == [
        made.experiment_id
    ]
    assert len(bench.query("SELECT * FROM champions")) == 1
    [log] = (bench.executor._runs_dir / str(bench.run.id) / "logs").glob("build-*")
    assert "limit=2 seed=0" in log.read_text()
    # Compute is charged to the run, and nothing stays reserved.
    [run] = bench.query("SELECT cost_usd, status FROM runs")
    assert run["cost_usd"] > 0 and run["status"] == "succeeded"
    assert [r["state"] for r in bench.query("SELECT state FROM reservations")] == ["settled"]


def test_broken_code_is_repaired_from_a_safe_error(bench: Bench, claude: FakeClaude) -> None:
    claude.script("engineer", Reply(BREAKS, input_tokens=1000), Reply(WORKS))
    made = bench.build(bench.propose(OTHER))

    assert made.package is not None
    assert 'table["x"] + table["z"]' in made.files["train.py"]
    assert '+key = table["x"] + table["z"]' in made.diff
    assert claude.nodes() == ["engineer"] * 2
    first, second = (json.dumps(body["messages"]) for _, body in claude.requests)
    assert "Use the sum of x and z" in first and "Relatives matter" in first
    assert "Who survived?" in first
    assert "could not convert string to float" in second
    assert "astype(float)" in second
    assert SECRET not in first + second

    entries = bench.query("SELECT kind, step, status, summary FROM notebook_entries ORDER BY id")
    assert [(e["kind"], e["step"], e["status"]) for e in entries] == [
        ("hypothesis", "build", None),
        ("decision", "build", None),
        ("result", "build", "implementation_failed"),
        ("decision", "build", None),
        ("result", "build", None),
    ]
    assert entries[0]["summary"] == "Relatives matter"
    for why in (entries[1], entries[3]):  # One for each time that it wrote code.
        assert why["summary"] == "Why the ML engineer built it this way: It is the least code"
    assert entries[2]["summary"].startswith("Try 1 failed on the sample: training exited with")
    assert "after 1 repair" in entries[4]["summary"]
    builds = bench.query("SELECT * FROM builds b JOIN attempts a ON a.id = b.attempt_id")
    assert sorted((b["number"], b["problem"] is None) for b in builds) == [(1, False), (2, True)]


def test_code_that_cannot_be_repaired_is_a_failed_implementation(
    bench: Bench, claude: FakeClaude
) -> None:
    other = reply(edited("train.py", 'key = table["x"]', 'key = table["nope"]'))
    claude.script("engineer", Reply(BREAKS), Reply(other), Reply(BREAKS))
    proposal = bench.propose(FASTER | {"time_limit_s": 40})
    proposal = bench.propose(
        {
            "type": "features",
            "steps": [
                {
                    "kind": "add_feature", "name": "both", "operation": "sum",
                    "columns": ["x", "z"], "group_by": [], "bins": None, "pattern": None,
                }
            ],
        },
        turn=2,
    )  # fmt: skip
    made = bench.build(proposal)

    assert (made.status, made.package) == (Outcome.IMPLEMENTATION_FAILED, None)
    assert claude.nodes() == ["engineer"] * 3  # One try and two repairs.
    with Session(bench.db) as session:
        _, compact = notebook.compact_view(session, bench.run.id)
    assert (compact.status, compact.proposal_type) == (Outcome.IMPLEMENTATION_FAILED, "features")
    assert compact.reason is not None and "after 3 tries" in compact.reason
    assert "untested" in notebook.render([compact])
    judged = "SELECT * FROM notebook_entries WHERE status IN ('accepted', 'rejected')"
    assert bench.query(judged) == []
    assert len(bench.query("SELECT * FROM champions")) == 1
    assert bench.query("SELECT status FROM runs") == [{"status": "succeeded"}]
    # It has ended: building it again changes nothing.
    assert bench.build(proposal) == made
    assert len(claude.requests) == 3
    # The idea is untested, but its implementation must change.
    row = bench.query("SELECT draft FROM proposals WHERE number = 2")[0]["draft"]
    assert bench.propose(row["change"], turn=3).repeats == "P2"
    retry = {
        "proposal": "P2",
        "failed_method": "Convert names to floats",
        "replacement": "Calculate row sums from the numeric columns",
    }
    assert (
        bench.propose(row["change"], turn=4, retry=retry | {"replacement": "Try again"}).repeats
        == "P2"
    )
    assert bench.propose(row["change"], turn=5, retry=retry | {"proposal": "P1"}).repeats == "P2"
    # It is compared with what was recorded, whatever the proposer says had failed.
    made_up = {"failed_method": "Train a neural network", "replacement": "Uses the name astype"}
    assert bench.propose(row["change"], turn=7, retry=retry | made_up).repeats == "P2"
    allowed = bench.propose(row["change"], turn=6, retry=retry)
    assert allowed.repeats is None
    claude.script("engineer", Reply(BREAKS), Reply(WORKS))
    assert bench.build(allowed).package is not None
    messages = json.dumps(claude.requests[-1][1]["messages"])
    assert retry["replacement"] in messages
    assert "repeats a failed implementation" in messages


def test_no_valid_reply_is_a_failed_implementation(bench: Bench, claude: FakeClaude) -> None:
    empty = reply()
    claude.script("engineer", *[Reply(empty)] * 3)
    made = bench.build(bench.propose(OTHER))
    assert made.status == Outcome.IMPLEMENTATION_FAILED
    assert len(claude.requests) == 3
    [entry] = bench.query("SELECT * FROM notebook_entries WHERE status IS NOT NULL")
    assert entry["status"] == "implementation_failed"
    assert "no valid reply" in entry["summary"]
    assert bench.query("SELECT * FROM builds") == []


def test_files_that_mlteam_fixes_are_never_tried_when_changed(
    bench: Bench, claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever let them through, as the scores would not be on the baseline's terms."""
    monkeypatch.setattr(engineer.Tables, "fixed", ("predict.py",))
    claude.script("engineer", Reply(WORKS))
    made = bench.build(bench.propose(OTHER))
    assert (made.status, made.package) == (Outcome.IMPLEMENTATION_FAILED, None)
    assert bench.query("SELECT * FROM builds") == []
    [entry] = bench.query("SELECT * FROM notebook_entries WHERE status IS NOT NULL")
    assert "predict.py is not mlteam's" in entry["summary"]


def test_code_that_repeats_what_failed_is_refused(bench: Bench, claude: FakeClaude) -> None:
    claude.script("engineer", Reply(BREAKS), Reply(BREAKS), Reply(WORKS))
    assert bench.build(bench.propose(OTHER)).package is not None
    assert "changes nothing" in json.dumps(claude.requests[2][1]["messages"])
    assert len(bench.query("SELECT * FROM builds")) == 2


def test_package_must_keep_the_evaluators_contract(bench: Bench, claude: FakeClaude) -> None:
    claude.script("engineer", Reply(BAD_PREDICTIONS), Reply(WORKS))
    assert bench.build(bench.propose(OTHER)).package is not None
    assert "must add up to 1" in json.dumps(claude.requests[1][1]["messages"])


def test_failing_prediction_is_reported_without_values(bench: Bench, claude: FakeClaude) -> None:
    fails = reply(edited("predict.py", 'key = rows["x"]', 'key = rows["name"].astype(float)'))
    claude.script("engineer", Reply(fails), Reply(WORKS))
    assert bench.build(bench.propose(OTHER)).package is not None
    second = json.dumps(claude.requests[1][1]["messages"])
    assert "predict.py, line" in second and "could not convert string to float" in second
    assert SECRET not in second


def test_training_without_a_package_is_reported(bench: Bench, claude: FakeClaude) -> None:
    empty = reply(edited("train.py", "package.mkdir()", "raise SystemExit(0)"))
    claude.script("engineer", Reply(empty), Reply(WORKS))
    assert bench.build(bench.propose(OTHER)).package is not None
    assert "not a regular folder" in json.dumps(claude.requests[1][1]["messages"])


def test_vanished_job_is_not_the_agents_failure(
    bench: Bench, claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude.script("engineer", Reply(WORKS))
    gone = JobStatus(JobState.FAILED, "the job's process no longer exists", lost=True)
    monkeypatch.setattr(bench.worker, "status", lambda job: gone)
    made = bench.build(bench.propose(OTHER))
    assert (made.status, made.package) == (Outcome.INFRASTRUCTURE_FAILED, None)
    assert len(claude.requests) == 1
    [entry] = bench.query("SELECT * FROM notebook_entries WHERE status IS NOT NULL")
    assert entry["status"] == "infrastructure_failed"
    assert entry["details"]["execution"] == "infrastructure_failed"
    assert bench.propose(OTHER, turn=2).repeats is None


def test_killed_command_goes_on_with_the_same_job(
    bench: Bench, claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude.script("engineer", Reply(WORKS))
    proposal = bench.propose(OTHER)

    class Killed(BaseException):
        pass

    def die(*_: Any, **__: Any) -> None:
        raise Killed

    with monkeypatch.context() as patch:
        patch.setattr(bench.executor, "_follow_fit", die)
        with pytest.raises(Killed):
            bench.build(proposal)
    assert [a["state"] for a in bench.query(BUILT)] == ["running"]

    made = bench.build(proposal)
    assert made.package is not None
    assert len(claude.requests) == 1
    assert [a["state"] for a in bench.query(BUILT)] == ["finished"]
    assert len(bench.query("SELECT * FROM experiments")) == 2
    assert bench.build(proposal) == made


BUILT = "SELECT a.* FROM attempts a JOIN logical_jobs j ON j.id = a.logical_job_id " \
    "WHERE j.split = 'build' ORDER BY a.number"  # fmt: skip


def test_ctrl_c_uses_up_no_repair(
    bench: Bench, claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude.script("engineer", Reply(WORKS))
    proposal = bench.propose(OTHER)

    def stop(*_: Any) -> JobStatus:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        # Only the first look: stopping the job looks again.
        follow = bench.executor._follow_fit
        calls: list[int] = []

        def once(*args: Any, **more: Any) -> Any:
            calls.append(1)
            return stop() if len(calls) == 1 else follow(*args, **more)

        patch.setattr(bench.executor, "_follow_fit", once)
        with pytest.raises(KeyboardInterrupt):
            bench.build(proposal)
    made = bench.build(proposal, options=BuildOptions(60, 2, 60, repairs=0))
    assert made.package is not None
    assert len(claude.requests) == 1
    assert [a["state"] for a in bench.query(BUILT)] == ["failed", "finished"]


def test_spend_cap_stops_the_build(bench: Bench, claude: FakeClaude) -> None:
    claude.script("engineer", Reply(BREAKS, input_tokens=10_000_000))
    with pytest.raises(CapError):
        bench.build(bench.propose(OTHER))
    [_, experiment] = bench.query("SELECT status FROM experiments ORDER BY number")
    assert experiment["status"] == "stopped"
    assert len(claude.requests) == 1


def test_agent_sees_builds_of_the_same_type_only(bench: Bench, claude: FakeClaude) -> None:
    claude.script("engineer", *[Reply(BREAKS)], *[Reply(reply())] * 3)
    bench.build(bench.propose(OTHER))
    bench.build(bench.propose(FASTER, turn=2))
    claude.requests.clear()
    claude.script("engineer", Reply(WORKS), Reply(WORKS))
    another = {"type": "other", "description": "Another way", "columns": []}
    bench.build(bench.propose(another, turn=3))
    bench.build(bench.propose(another | {"description": "A third"}, turn=4))
    first, second = (json.dumps(body["messages"]) for _, body in claude.requests)
    assert "untested: its code did not work" in first
    assert "could not convert string to float" in first
    assert '\\"time_limit_s\\": 30' not in first  # The other type's.
    assert "+key = table" in second  # Code that worked.


def test_code_of_an_accepted_candidate_is_the_next_start(bench: Bench, claude: FakeClaude) -> None:
    claude.script("engineer", Reply(WORKS))
    first = bench.build(bench.propose(OTHER))
    with Session(bench.db) as session, session.begin():
        session.add(Champion(run_id=bench.run.id, number=2, experiment_id=first.experiment_id))
    second = bench.build(bench.propose(FASTER, turn=2))
    assert second.files["train.py"] == first.files["train.py"]
    assert "table" not in second.diff
    assert json.loads(second.files["settings.json"])["time_limit_s"] == 30


def refused(bench: Bench, proposal: proposals.Proposal, problem: str) -> None:
    before = len(bench.query("SELECT * FROM experiments"))
    with pytest.raises(NotBuildable, match=problem):
        bench.build(proposal)
    assert len(bench.query("SELECT * FROM experiments")) == before


def test_what_the_engineer_may_not_build_is_refused(
    bench: Bench, claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    drop = bench.propose({"type": "drop_columns", "columns": ["name"]})
    refused(bench, drop, "approval: drop_column")
    refused(bench, bench.propose({"type": "change_split", "group_column": "x"}, turn=2), "split")
    refused(
        bench, bench.propose({"type": "drop_columns", "columns": ["name"]}, turn=3), "repeats P1"
    )
    other = bench.propose(OTHER, turn=4)
    with monkeypatch.context() as patch:
        patch.setattr(LocalWorker, "sandboxed", False)
        refused(bench, other, "MLTEAM_WORKER_BACKEND=docker")
        # Nobody but mlteam wrote this code.
        assert bench.build(drop, approved=frozenset({GatedAction.DROP_COLUMN})).package
    with Session(bench.db) as session, session.begin():
        [_, dropped] = bench.query("SELECT id FROM experiments ORDER BY number")
        session.add(Champion(run_id=bench.run.id, number=2, experiment_id=dropped["id"]))
    refused(bench, other, "no longer the champion")
    assert claude.requests == []


def test_champion_code_that_changed_since_is_refused(bench: Bench, scripts: Path) -> None:
    proposal = bench.propose(FASTER)
    (scripts / "train.py").write_text(TRAIN + "# changed\n")
    refused(bench, proposal, "not the code the champion ran")


def test_backends_say_whether_they_have_a_sandbox() -> None:
    assert DockerWorker.sandboxed
    assert not LocalWorker.sandboxed


# With AutoGluon, in Docker.


@pytest.mark.slow  # uses Docker, and installs AutoGluon from PyPI
def test_docker_build_of_the_real_baseline(
    db: Engine, tmp_path: Path, freeze: Callable[[Path, str], None], claude: FakeClaude
) -> None:
    bench = Bench(
        db, champion(db, tmp_path, freeze), tmp_path / "bench", tmp_path / "evaluation", usd=0
    )
    worker = DockerWorker()
    bench.executor = Executor(
        db, worker, None, tmp_path / "runs", bench.caps, Decimal(0), LIMITS,
        warn=print, build=build_package, prepare=prepare_environment,
    )  # fmt: skip
    bench.evaluator = Evaluator(worker, tmp_path / "work", LIMITS, resolve_package)
    files = {
        name: (baseline._FOLDER / name).read_text(encoding="utf-8")
        for name in ("train.py", "predict.py")
    }
    read = "    table = pd.read_parquet(data)\n"
    drop = "    features = rows.drop(columns=[ROW_ID])\n"
    assert read in files["train.py"] and drop in files["predict.py"]
    add = '    {0}["both"] = {0}["x"] + {0}["z"]\n'
    claude.script(
        "engineer",
        Reply(
            reply(
                {
                    "name": "train.py",
                    "content": files["train.py"].replace(read, read + add.format("table")),
                },
                {
                    "name": "predict.py",
                    "content": files["predict.py"].replace(drop, drop + add.format("features")),
                },
            )
        ),
    )
    made = bench.build(bench.propose(OTHER), options=BuildOptions(120, 10, 300, 0), limits=LIMITS)
    try:
        problems = bench.query("SELECT problem FROM builds")
        assert made.package is not None, problems
        assert made.package.startswith("sha256:")
    finally:
        if made.package is not None:
            subprocess.run(["docker", "image", "rm", "--force", made.package], capture_output=True)


@pytest.mark.parametrize(
    ("response", "execution"),
    [
        (reply() | {"already_implemented": RATES}, "already_implemented"),
        (reply({"name": "train.py", "content": TRAIN}), "no_effective_change"),
        (reply({"name": "train.py", "content": "# comment only\n" + TRAIN}), "no_effective_change"),
        (
            reply({"name": "train.py", "content": TRAIN.replace("rates", "means")}),
            "no_effective_change",
        ),
    ],
)
def test_execution_stop_is_not_scientific_evidence(
    bench: Bench, claude: FakeClaude, response: dict[str, Any], execution: str
) -> None:
    # A claim of existing behavior takes one reply and a second check of it.
    existing = execution == "already_implemented"
    claude.script("engineer", *[Reply(response) for _ in range(1 if existing else 3)])
    claude.script("verify", Reply(CONFIRMED))
    attempts = 2 if existing else 3
    first = bench.propose(OTHER)
    made = bench.build(first)
    assert made.status == Outcome.IMPLEMENTATION_FAILED and made.package is None
    assert bench.build(first) == made
    assert len(claude.requests) == attempts
    assert bench.query("SELECT * FROM builds") == []
    [entry] = bench.query("SELECT * FROM notebook_entries WHERE status IS NOT NULL")
    assert entry["details"]["execution"] == execution
    assert response["reason"] in entry["summary"]
    with Session(bench.db) as session:
        rendered = notebook.render(notebook.compact_view(session, bench.run.id))
        assert execution in rendered and "untested" in rendered
    retry = {
        "proposal": "P1",
        "failed_method": "Convert names to floats",
        "replacement": "Calculate row sums from numeric columns",
    }
    assert bench.propose(OTHER, turn=2, retry=retry).repeats == ("P1" if existing else None)
    # A campaign from before the rule takes it back as it was.
    old = bench.propose(OTHER, turn=3, new_method=False)
    assert old.repeats == (None if existing else "P2")


def test_confirmed_behavior_stays_blocked_in_other_words(bench: Bench, claude: FakeClaude) -> None:
    def idea(description: str) -> dict[str, Any]:
        return OTHER | {"description": description}

    claude.script("engineer", Reply(reply() | {"already_implemented": RATES}))
    claude.script("verify", Reply(CONFIRMED))
    text = "Smooth the survival rates of each group of x and z towards the mean with weight 5"
    bench.build(bench.propose(idea(text)))
    retry = {
        "proposal": "P1",
        "failed_method": "Groups with pandas",
        "replacement": "Solve a ridge regression in numpy",
    }
    reworded = text.replace("Smooth", "Shrink")
    for turn, same in enumerate((text, reworded, text.replace(" with weight 5", "")), 2):
        assert bench.propose(idea(same), turn=turn, retry=retry).repeats == "P1"
    # What the champion does with one value says nothing about another.
    other = bench.propose(idea(text.replace("5", "50")), turn=9, retry=retry)
    assert other.repeats is None


def test_second_check_sees_the_values_that_the_champion_uses(
    bench: Bench, claude: FakeClaude, scripts: Path
) -> None:
    """Without them it would confirm any learning rate from ``lr = settings[...]``."""
    source = TRAIN + 'fit(settings["time_limit_s"], rate=3e-05, by="private text")  # A note.\n'
    given = {"time_limit_s": 60, "target": "survived", "drop_columns": [], "password": "hunter2"}
    asked: dict[str, Any] = {}

    class Asked:
        def ask(self, *args: Any, **_: Any) -> Any:
            asked["prompt"] = args[3]
            return engineer.Coverage(complete_evidence=None)

    work: Any = SimpleNamespace(
        champion={"train.py": source, "settings.json": json.dumps(given)},
        draft=SimpleNamespace(change=proposals.OtherChange.model_validate(OTHER)),
        run=SimpleNamespace(id=uuid4()),
    )
    with pytest.raises(ValueError, match="not corroborated"):
        engineer._verify(Asked(), MODEL, work, "x")  # type: ignore[arg-type]
    instructions, facts = asked["prompt"].split("\n", 1)
    shown = json.loads(facts)
    assert "return null if they differ" in instructions
    assert shown["settings"]["time_limit_s"] == 60
    assert "target" in shown["hidden_settings"] and shown["source_is_complete"]
    line = shown["source"]["train.py"][str(len(source.splitlines()))]
    assert '"time_limit_s"' in line and "3e-05" in line
    for private in ("private text", "A note", "hunter2", "password", "survived"):
        assert private not in asked["prompt"]


FUNCTION = "import numpy as np\nfrom extra import scale\n\ndef f(rows):\n    total = rows.sum()\n"
FUNCTION += "    return [scale(np.log(r)) / total for r in rows]\n"


def test_renaming_is_no_new_code() -> None:
    before = {"train.py": FUNCTION, "extra.py": "def scale(x):\n    return 2 * x\n"}
    renamed = before | {
        "train.py": FUNCTION.replace("total", "s").replace("for r in", "for q in")
        .replace("log(r)", "log(q)").replace("rows", "table").replace("def f", "def g")
        .replace("as np", "as num").replace("np.", "num.").replace("scale", "grow"),
        "extra.py": "def grow(value):\n    return 2 * value\n",
    }  # fmt: skip
    assert engineer._same_but_names(before, renamed)
    for old, new in (
        ("/ total", "/ r"),  # Another variable.
        ("np.log", "np.exp"),
        ("rows.sum", "rows.max"),
        ("(np.log(r))", "(rows)"),
    ):
        assert old in FUNCTION
        assert not engineer._same_but_names(
            before, before | {"train.py": FUNCTION.replace(old, new)}
        )
    assert not engineer._same_but_names(before, {"train.py": FUNCTION})
    # A method's name matters to whoever calls it.
    model = "class M(Base):\n    def forward(self, x):\n        return x\n"
    assert not engineer._same_but_names(
        {"a.py": model}, {"a.py": model.replace("forward", "backward")}
    )


def test_a_repair_may_rename_what_was_wrong() -> None:
    wrong = CODE | {"extra.py": "def on_step(m):\n    return m\n"}
    fixed = {"name": "extra.py", "content": "def on_step(model):\n    return model\n"}
    check_reply(wrong, champion=CODE)(EngineerReply.model_validate(reply(fixed)))


def test_a_failed_implementation_with_other_names_is_sent_back(
    bench: Bench, claude: FakeClaude
) -> None:
    claude.script("engineer", *[Reply(BREAKS)] * 3)
    bench.build(bench.propose(OTHER))
    retry = {"proposal": "P1", "failed_method": "f", "replacement": "Sum the numeric columns"}
    again = bench.propose(OTHER, turn=2, retry=retry)
    assert again.repeats is None
    [file] = BREAKS["files"]
    renamed = {"name": file["name"], "content": file["content"].replace("rates", "means")}
    claude.script("engineer", Reply(reply(renamed)), Reply(WORKS))
    assert bench.build(again).package is not None
    assert "repeats a failed implementation" in json.dumps(claude.requests[-1][1]["messages"])


def test_unrelated_operation_gets_corrected(bench: Bench, claude: FakeClaude) -> None:
    claim = reply() | {"already_implemented": "table = pd.read_parquet(data)"}
    claude.script("engineer", Reply(claim), Reply(WORKS))
    claude.script("verify", Reply({"complete_evidence": None}))
    assert bench.build(bench.propose(OTHER)).package
    [request] = [body for node, body in claude.requests if node == "verify"]
    assert str(OTHER["description"]) in str(request)


def test_correct_unchanged(bench: Bench, claude: FakeClaude) -> None:
    same = reply({"name": "train.py", "content": TRAIN})
    claude.script("engineer", Reply(same), Reply(WORKS))
    assert bench.build(bench.propose(OTHER)).package
    assert len(claude.requests) == 2


def test_existing_behavior_requires_source_and_missing_is_not_lost() -> None:
    check = check_reply(CODE)
    for line in ("import json", "unrelated = 1", 'key = table["x"]'):
        with pytest.raises(ValueError, match="unique executable"):
            check_reply({"train.py": line})(
                EngineerReply.model_validate(reply() | {"already_implemented": line})
            )
    with pytest.raises(ValueError, match="exact code line"):
        check(EngineerReply.model_validate(reply() | {"already_implemented": "invented()"}))
    with pytest.raises(ValueError, match="empty files"):
        check(EngineerReply.model_validate(WORKS | {"already_implemented": 'key = table["x"]'}))
    for response in (reply(), reply({"name": "train.py", "content": TRAIN})):
        with pytest.raises(ValueError, match="Needs a second input"):
            check(EngineerReply.model_validate(response | {"missing": "Needs a second input"}))


def test_legacy_claim_allows_new_strategy() -> None:
    from unittest.mock import Mock

    session = Mock()
    session.scalar.return_value = {"execution": "already_implemented"}
    experiment = Experiment(status=Outcome.IMPLEMENTATION_FAILED)
    assert notebook.execution(session, experiment) == notebook.Execution.IMPLEMENTATION_FAILED


def test_retry_text_cannot_change_an_identical_fixed_recipe(bench: Bench) -> None:
    first = bench.propose(FASTER)
    made = bench.build(first)
    with Session(bench.db) as session, session.begin():
        session.get_one(Experiment, made.experiment_id).status = Outcome.IMPLEMENTATION_FAILED
    retry = {
        "proposal": "P1",
        "failed_method": "Fit one tree at a time",
        "replacement": "Parallelize training across multiple workers",
    }
    assert bench.propose(FASTER, turn=2, retry=retry).repeats == "P1"
