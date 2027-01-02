"""The proposal loop, ``mlteam improve``, from the diagnosis to the ruling and back.

The worker and the models are stand-ins: a job runs in this process, and replies are scripted. What
decides (the policy, the approvals, the acceptance rule) and Postgres are real.
"""

import ast
import json
import re
import sys
import traceback
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner, Result

from agentic_ml_team import baseline, cli, jobs, loop, notebook, policy, proposals, worker
from agentic_ml_team.cli import app
from agentic_ml_team.errors import OLD_SCHEMA
from agentic_ml_team.evaluator import Evaluator
from agentic_ml_team.local import LocalPackages
from agentic_ml_team.noise import Noise
from agentic_ml_team.packages import BUILD_LIMITS
from agentic_ml_team.scoring import Entry, ScoringError, score_test_set
from agentic_ml_team.spend import Caps
from agentic_ml_team.store import (
    AUDIT_STEPS,
    LOOP_STEPS,
    Attempt,
    DatasetThreshold,
    Experiment,
    Run,
)
from agentic_ml_team.thresholds import NoiseRule, keep
from agentic_ml_team.ui import queries, rounds
from agentic_ml_team.worker import Job, JobState, JobStatus, Limits
from fake_claude import FakeClaude, Reply
from ui_client import get, tab

FOLDS, SEEDS = 2, 2
FROZEN = SEEDS  # How many seeds the data is frozen with.
ROWS = 600

# The whole "training code": which columns the stand-in model may use. Like AutoGluon's, it asks for
# none that is not in the data.
TRAIN = """\
def columns(seed, rows):
    return ["x"] if "x" in GIVEN else []
"""
GONE = JobStatus(JobState.FAILED, "it vanished", lost=True)


class StubPackages(LocalPackages):
    """Keeps packages in a folder, and installs nothing."""

    def _install(self, requirements: bytes, limits: Limits = BUILD_LIMITS) -> None:
        pass

    def folder(self, package: str) -> Path:
        return self._packages / package.removeprefix("local:")

    def resolve(self, reference: str) -> str:
        assert self.folder(reference).is_dir()
        return reference


class StubWorker:
    """Runs each job at once, in this process. ``fault`` can make one fail instead."""

    sandboxed = True

    def __init__(self, packages: StubPackages) -> None:
        self._packages = packages
        self._ended: dict[str, tuple[JobStatus, str]] = {}
        self.trained: list[str] = []
        self.fits: dict[str, tuple[int, int]] = {}  # The rows and the seed of each.
        self.removed: list[str] = []
        self.seen: list[tuple[str, list[str]]] = []  # Each job's columns: to train, to predict.
        self.fault: Callable[[Job], JobStatus | None] = lambda job: None
        self.cut_off: Callable[[str], bool] = lambda name: False  # By the time limit.
        # The limit that a job's code gives AutoGluon, from that of its settings.
        self.limit: Callable[[str, int], float | None] = lambda name, limit_s: limit_s

    def submit(self, job: Job) -> str:
        if job.name in self._ended:
            return job.name
        status, log = self.fault(job), ""
        if status is None:
            job.output.mkdir(parents=True, exist_ok=True)
            try:
                if job.command[0] == "predict":
                    self._predict(job)
                else:
                    self._train(job)
                status = JobStatus(JobState.SUCCEEDED, runtime_s=1)
            except Exception:
                log = traceback.format_exc()
                status = JobStatus(JobState.FAILED, "exited with code 1", 1)
        self._ended[job.name] = status, log
        return job.name

    def status(self, job_id: str) -> JobStatus:
        return self._ended[job_id][0] if job_id in self._ended else GONE

    def logs(self, job_id: str) -> str | None:
        return self._ended[job_id][1] if job_id in self._ended else None

    def cancel(self, job_id: str) -> None:
        pass

    def remove(self, job_id: str) -> None:
        self.removed.append(job_id)
        self._ended.pop(job_id, None)

    def _train(self, job: Job) -> None:
        self.trained.append(job.output.name)
        assert job.package is not None
        settings = json.loads((job.package / "settings.json").read_text())
        [data] = [job.data] if job.data.is_file() else job.data.iterdir()
        table = pq.read_table(data).to_pandas()
        self.seen.append((job.output.name, list(table.columns)))
        seed = settings.get("seed", 0)
        self.fits[job.output.name] = len(table), seed
        code: dict[str, Any] = {"GIVEN": list(table.columns)}
        exec(compile((job.package / "train.py").read_text(), "train.py", "exec"), code)
        use = [
            name
            for name in code["columns"](seed, len(table))
            if name not in settings.get("drop_columns", [])
        ]
        rates = {}
        for x in (0, 1):
            for z in (0, 1):
                same = np.ones(len(table), bool)
                for name, value in (("x", x), ("z", z)):
                    if name in use:
                        same &= (table[name] == value).to_numpy()
                ones = table[settings["target"]][same]
                rates[f"{x}{z}"] = (ones.sum() + 1) / (len(ones) + 2) * (1 - seed / 10_000)
        report = {"hit_time_limit": int(self.cut_off(job.output.name))}
        (job.output / "metrics.json").write_text(json.dumps(report))
        # As mlteam's runner leaves it.
        limit_s = self.limit(job.output.name, settings["time_limit_s"])
        fit = {"method": "fit", "time_limit_s": limit_s, "seconds": 1}
        fits: list[dict[str, Any]] = [{**fit, "other_limits": [], "out_of_time": []}]
        (job.output / "mlteam_fits.json").write_text(json.dumps(fits))
        package = job.output / "package"
        package.mkdir()
        (package / "model.json").write_text(json.dumps(rates))
        for name in ("predict.py", "requirements.txt"):
            (package / name).write_text((job.package / name).read_text())

    def _predict(self, job: Job) -> None:
        source = job.package or self._packages.folder(job.image)
        rates = json.loads((source / "model.json").read_text())
        table = pq.read_table(job.data)
        assert "survived" not in table.column_names
        self.seen.append(("predict", table.column_names))
        # A model that was trained without a column gives the same for any value of it.
        z = table["z"].to_pylist() if "z" in table.column_names else [0] * len(table)
        x = table["x"].to_pylist() if "x" in table.column_names else [0] * len(table)
        rows = zip(x, z, strict=True)
        ones = np.array([rates[f"{x}{z}"] for x, z in rows])
        out: dict[str, Any] = {"mlteam_row_id": table["mlteam_row_id"]}
        if "--artifacts" not in job.command:
            out["prediction"] = (ones > 0.5).astype(int)
        else:
            out |= {"probability_0": 1 - ones, "probability_1": ones}
        pq.write_table(pa.table(out), job.output / "predictions.parquet")


# What the agents answer.


def code(body: str) -> Reply:
    """The engineer's reply: this as the body of ``columns``."""
    content = f"def columns(seed, rows):\n    {body}\n"
    files = [{"name": "train.py", "content": content}]
    return Reply(
        {"summary": "s", "reason": "A reason of the engineer", "missing": None} | {"files": files}
    )


BETTER = code('return ["x", "z"]')
WORSE = code("return []")


def other(description: str) -> dict[str, Any]:
    return {"type": "other", "columns": [], "description": description}


def drop(*columns: str) -> dict[str, Any]:
    return {"type": "drop_columns", "columns": list(columns)}


def proposed(*changes: dict[str, Any]) -> Reply:
    return Reply(
        {
            "proposals": [
                {
                    "hypothesis": f"Idea {number}",
                    "change": change,
                    "competing_explanation": "The gain may be luck.",
                    "explanation_kind": "luck",
                    "disproof": "No gain in the weak slice.",
                    "finding_ids": ["F1"],
                    "reason": f"A reason of the proposer for idea {number}",
                }
                for number, change in enumerate(changes, 1)
            ]
        }
    )


def picks(proposal: str | None) -> Reply:
    action = "stop" if proposal is None else "run"
    return Reply({"action": action, "proposal_id": proposal, "reason": "A reason of the lead"})


class Bench:
    """A run with a champion, and the stand-ins that improve it."""

    def __init__(self, db: Engine, stub: StubWorker, claude: FakeClaude, data: Path) -> None:
        self.db, self.stub, self.claude, self.data = db, stub, claude, data
        result = mlteam("run", "--data", str(data), "--brief", "Predict survival")
        if "Waiting for your approval to drop column" in result.output:
            [asked] = self.query("SELECT * FROM runs")
            assert mlteam("approve", asked["run_key"]).exit_code == 0
            result = mlteam("run", "--data", str(data), "--brief", "Predict survival")
        assert result.exit_code == 0, result.output
        [run] = self.query("SELECT * FROM runs")
        self.run_id, self.key = str(run["id"]), run["run_key"]
        claude.requests.clear()
        stub.trained.clear()
        stub.seen.clear()

    def improve(self, *extra: str) -> Result:
        return mlteam("improve", self.key, "--data", str(self.data), *extra)

    def final_test(self) -> Result:
        return mlteam("final-test", self.key, "--data", str(self.data))

    def right_on_the_test_set(self, *use: str) -> float:
        """The accuracy there of a model of these columns, by default x and z, that ``BETTER``
        leads to.
        """
        names = list(use or ("x", "z"))
        [manifest] = (self.data.parent / "evaluation").rglob("split.parquet")
        table = pq.read_table(self.data).to_pandas()
        sealed = pq.read_table(manifest)["split"].to_pandas() == "test"
        rates = table[~sealed].groupby(names)["survived"].agg(["sum", "count"])
        likely = (rates["sum"] + 1) / (rates["count"] + 2) > 0.5
        test = table[sealed]
        rows = test[names].itertuples(index=False, name=None)
        said = [likely[row if len(names) > 1 else row[0]] for row in rows]
        return float((np.array(said) == test["survived"].to_numpy()).mean())

    def query(self, sql: str) -> list[dict[str, Any]]:
        with self.db.connect() as connection:
            return [dict(row) for row in connection.execute(text(sql)).mappings()]

    def tested(self) -> dict[str, Any]:
        """The champion's score on the sealed test set, in the frozen metric. It has one in each of
        the others too, all of the same package.
        """
        found = {
            row["metric"]: row
            for row in self.query("SELECT * FROM scores WHERE split = 'test' ORDER BY metric")
        }
        assert list(found) == ["accuracy", "brier", "log_loss"]
        assert len(self.query("SELECT 1 FROM scores WHERE split = 'test'")) == 3
        assert len({(row["run_id"], row["package"]) for row in found.values()}) == 1
        assert {len(row["row_losses"]) for row in found.values()} == {ROWS // 5}
        return found["accuracy"]

    def outcomes(self) -> list[str]:
        """Those of the proposals' experiments, in the order they ran."""
        found = self.query("SELECT status::text FROM experiments WHERE number > 1 ORDER BY number")
        return [row["status"] for row in found]

    def notes(self, step: str) -> list[dict[str, Any]]:
        return self.query(f"SELECT * FROM notebook_entries WHERE step = '{step}' ORDER BY id")

    def champions(self) -> int:
        return len(self.query("SELECT 1 FROM champions"))

    def prompts(self, node: str) -> list[str]:
        """What a node was asked, each time."""
        return [json.dumps(body["messages"]) for name, body in self.claude.requests if name == node]


def mlteam(*args: str) -> Result:
    return CliRunner().invoke(app, args)


@pytest.fixture
def bench(
    request: pytest.FixtureRequest,
    db: Engine,
    claude: FakeClaude,
    freeze: Callable[[Path, str], None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Bench:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name, content in (("train.py", TRAIN), ("predict.py", "X = 1\n"), ("requirements.txt", "")):
        (scripts / name).write_text(content)
    monkeypatch.setattr(baseline, "_FOLDER", scripts)
    packages = StubPackages(tmp_path / "local")
    stub = StubWorker(packages)
    backend = cli._Backend(stub, packages.build, packages.resolve, packages.prepare)
    monkeypatch.setattr(cli, "_backend", lambda settings: backend)
    monkeypatch.setattr(worker, "docker_problem", lambda: None)
    # With a third value, the baseline drops that column.
    folds, mixed, *dropped = getattr(request, "param", (FOLDS, 0.5))
    nodes = ("DETECT", "BASELINE", "DIAGNOSE", "PROPOSE", "LEAD", "ENGINEER", "CRITIQUE")
    settings = {f"{node}_MODEL": "claude-sonnet-5-5" for node in nodes} | {
        "BASELINE": "autogluon", "N_FOLDS": str(folds), "N_SEEDS": str(FROZEN),
        "CV_SEEDS": str(SEEDS), "THRESHOLD_MIN_SEEDS": str(SEEDS),
        "BASELINE_TIME_LIMIT_S": "60", "MIN_GAIN": "0.01", "GUARD_METRICS": "accuracy",
        "GUARD_HARD_LIMITS": "accuracy=0.05", "MAX_PROPOSALS": "1", "NO_PROGRESS_LIMIT": "1",
        "BUILD_REPAIRS": "1", "RUN_CAP_USD": "10", "MONTH_CAP_USD": "150",
        # The baseline knows x alone, so x is as good as all of it. That is for the audit's tests.
        "AUDIT_SOLO_SHARE": "100",
    }  # fmt: skip
    for name, value in settings.items():
        monkeypatch.setenv(f"MLTEAM_{name}", value)
    monkeypatch.delenv("MLTEAM_MLFLOW_URL")  # Off.

    # The target follows x + z, so a model of x alone fails where z differs from it. Above 0.5,
    # ``mixed`` makes z count for more than x there, so that knowing it also gets more rows right.
    rng = np.random.default_rng(0)
    x, z = rng.integers(0, 2, ROWS), rng.integers(0, 2, ROWS)
    y = (rng.random(ROWS) < np.array([[0.1, mixed], [1 - mixed, 0.9]])[x, z]).astype(int)
    data = tmp_path / "titanic.parquet"
    columns = {"x": x, "z": z} | ({"duration": y * 100} if "duration" in dropped else {})
    pq.write_table(pa.table({**columns, "survived": y}), data)
    freeze(data, "survived")
    choice = {"preset": "medium_quality", "time_limit_s": 60, "drop_columns": [], "reason": "r"}
    choice |= {"drop_columns": [{"name": name, "reason": "known afterwards"} for name in dropped]}
    claude.script("baseline", Reply(choice))
    return Bench(db, stub, claude, data)


# A whole round.


def test_better_proposal_becomes_the_champion(bench: Bench) -> None:
    bench.claude.script("engineer", BETTER)
    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert bench.claude.nodes() == [
        "audit", "diagnose", "manifest", "propose", "lead", "engineer", "diff_check", "critique",
    ]  # fmt: skip
    for agent in ("propose", "lead"):
        [prompt] = bench.prompts(agent)
        assert "Selects columns conditionally" in prompt and "train.py:1-2" in prompt
        assert "The function is called." in prompt
    first_manifest, accepted_manifest = bench.notes("implementation_manifest")
    assert first_manifest["details"]["status"] == "summarized"
    assert accepted_manifest["details"]["status"] == "static"
    assert first_manifest["details"]["identity"] != accepted_manifest["details"]["identity"]
    assert "The campaign has ended: evaluated all 1 proposals" in result.output
    assert "Champion 2 of this run is experiment 2" in result.output
    # On a sample first, then every fold with the first seed, then with the other.
    build, *fits = bench.stub.trained
    assert build.startswith("build")
    assert len(fits) == FOLDS * SEEDS
    first, second = bench.query("SELECT * FROM experiments ORDER BY number")
    assert (first["status"], second["status"]) == ("evaluated", "accepted")
    assert second["parent_id"] == first["id"]
    assert [
        (row["number"], row["experiment_id"])
        for row in bench.query("SELECT * FROM champions ORDER BY number")
    ] == [(1, first["id"]), (2, second["id"])]

    # Everything is in the notebook, with the numbers that the ruling came from.
    [scored], [ruled] = bench.notes("score"), bench.notes("decide")
    assert (scored["kind"], ruled["kind"], ruled["status"]) == ("result", "decision", "accepted")
    assert ruled["details"]["seeds"] == [0, 1]
    gain = ruled["details"]["gains"]["log_loss"]
    assert gain["mean"] > 0.01 and gain["t"] > 2
    assert gain["s_row"] > 0 and gain["s_seed"] >= 0
    assert set(ruled["details"]["gains"]) == {"log_loss", "accuracy"}
    for step in ("begin", "diagnose", "propose", "lead", "build", "critique", "end"):
        assert bench.notes(step), step
    [pick] = [note for note in bench.notes("lead") if note["kind"] == "decision"]
    assert "shadow" in json.dumps(pick["details"])
    ran = bench.query("SELECT name, error FROM steps ORDER BY started_at")
    assert [row["name"] for row in ran][-8:] == ["audit", *LOOP_STEPS]
    assert all(row["error"] is None for row in ran)

    the_critic_sees_evidence_only(bench)
    the_page_shows_the_loop(bench)
    the_notebook_says_why(bench)
    status = mlteam("status", bench.key)
    assert status.exit_code == 0, status.output
    assert "Experiment 2 (other): linear model helps" in status.output
    assert "Champion 2 of this run is experiment 2" in status.output

    # The test set would score the baseline's package, which is not the champion any more.
    refused = mlteam("final-test", bench.key)
    assert refused.exit_code == 1
    assert "champion 2" in refused.output.lower()

    # An ended campaign stays so, and costs nothing to ask about.
    asked, notes = len(bench.claude.requests), bench.query("SELECT id FROM notebook_entries")
    again = bench.improve()
    assert again.exit_code == 0, again.output
    assert "The campaign has ended: evaluated all 1 proposals" in again.output
    assert len(bench.claude.requests) == asked
    assert bench.query("SELECT id FROM notebook_entries") == notes


def the_critic_sees_evidence_only(bench: Bench) -> None:
    [prompt] = bench.prompts("critique")
    _, evidence = prompt.split("itself a serious concern, of kind other.")
    assert "return [" in evidence  # the change to the code
    for hidden in ("Accepted as champion", "accepted", "It tests the weak slice", "shadow"):
        assert hidden not in evidence
    for reason in REASONS:  # Those of the other agents would tell it what to think.
        assert reason not in prompt


# Of fake_claude's default replies.
REASONS = (
    "A linear model errs in other places.",
    "It tests the weak slice.",
    "A file of its own is the smallest change.",
)


def the_notebook_says_why(bench: Bench) -> None:
    def shown() -> str:
        result = mlteam("notebook", "show", bench.key)
        assert result.exit_code == 0, result.output
        return result.output

    proposer, lead, _ = REASONS
    lines = shown().splitlines()
    why = lines[lines.index("Why the agents chose what they did:") + 1 :]
    assert why[:2] == ["Round 1", f"  Proposer, P1: {proposer}"]
    assert why[2].startswith("  Proposer, P2: ")
    assert why[3] == f"  Lead, P1: {lead}"
    assert why[4].startswith("  ML engineer, P1: ")
    assert len(why) == 5

    # A round from before the proposer and the engineer gave reasons still has the lead's.
    kept = bench.query("SELECT id, details FROM notebook_entries WHERE step IN ('propose','build')")
    with bench.db.begin() as connection:
        connection.execute(
            text(
                "UPDATE notebook_entries SET details = details - 'reasons' - 'reason' "
                "WHERE step IN ('propose', 'build')"
            )
        )
    assert shown().splitlines()[-2:] == ["Round 1", f"  Lead, P1: {lead}"]
    [first, _] = get(f"/runs/{bench.run_id}/rounds/1/nodes/propose")["proposals"]
    assert first["reason"] is None
    with bench.db.begin() as connection:
        for row in kept:
            connection.execute(
                text(
                    "UPDATE notebook_entries SET details = CAST(:details AS jsonb) WHERE id = :id"
                ),
                {"id": row["id"], "details": json.dumps(row["details"])},
            )


def the_page_shows_the_loop(bench: Bench) -> None:
    [attempt] = [one for one in tab(bench.run_id, "steps")["attempts"] if one["loop"]]
    steps = attempt["loop"]
    assert [step["name"] for step in steps] == ["audit", *LOOP_STEPS]
    assert {step["status"] for step in steps} == {"done"}
    assert all(step["seconds"] is not None for step in steps)
    fits = tab(bench.run_id, "folds")["fits"]
    assert [fit["experiment"] for fit in fits] == [1] * 4 + [2] * 4
    the_page_shows_the_views_of_the_loop(bench)


def the_page_shows_the_views_of_the_loop(bench: Bench) -> None:
    view = queries.load_run(bench.db, UUID(bench.run_id))
    assert view is not None
    [one] = view.rounds
    assert (one.number, one.outcome) == (1, "accepted")
    assert [node.name for node in one.nodes] == list(rounds.NODES)
    assert {node.status for node in one.nodes} == {"done"}
    assert one.lead is not None and one.shadow is not None
    assert (one.lead.proposal, one.shadow.proposal) == ("P1", "P1")
    assert one.node("lead").note == "P1; shadow rule: P1, agrees"
    asked = {node.name: [call.agent for call in node.calls] for node in one.nodes if node.calls}
    assert asked == {
        "diagnose": ["diagnostician"], "propose": ["implementation reader", "proposer"],
        "lead": ["lead"],
        "build": ["ML engineer", "diff checker"], "critique": ["critic"],
    }  # fmt: skip

    # What the loop wrote about its criteria can be read back.
    fixed = rounds.criteria(view.entries)
    assert (fixed["primary_metric"], rounds.min_gain(fixed)) == ("log_loss", 0.01)
    [spread] = rounds.spreads(view.loop, queries.fold_scores(view.fits), "log_loss", FOLDS)
    assert (len(spread.pairs), spread.seeds) == (FOLDS * SEEDS, (0, 1))
    gain = spread.gain("log_loss")
    assert gain is not None
    # Folds of the same size, so their mean is that of the rows, which the ruling went by.
    assert gain["mean"] == pytest.approx(np.mean([pair.gain for pair in spread.pairs]), abs=1e-6)
    [diagnosed] = rounds.diagnoses(view.loop)
    assert diagnosed.causes == {"F1": "Too few examples."}

    # Each view has its numbers and its chart, and each step opens. ``Run.test.tsx`` closes one.
    [candidate] = tab(bench.run_id, "scores")["candidates"]
    assert len(candidate["pairs"]) == FOLDS * SEEDS
    [diagnosis] = tab(bench.run_id, "groups")["diagnoses"]
    assert "F1" in [finding["id"] for finding in diagnosis["findings"]]
    champions = tab(bench.run_id, "champions")
    assert [one["proposal"] for one in champions["champions"]] == ["P1", "baseline"]
    drawn = [candidate["spread"], candidate["gains"], diagnosis["chart"], champions["chart"]]
    assert all(chart["rows"] for chart in drawn)
    for name in rounds.NODES:
        node = get(f"/runs/{bench.run_id}/rounds/1/nodes/{name}")
        assert (node["name"], node["status"]) == (name, "done")
        if name == "propose":
            assert node["proposals"][0]["reason"] == REASONS[0]
        if name == "build":
            given = "Why the ML engineer built it this way: "
            assert any(entry["summary"].startswith(given) for entry in node["entries"])


def test_useless_change_is_dropped_and_the_other_idea_comes_next(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_MAX_PROPOSALS", "5")
    monkeypatch.setenv("MLTEAM_NO_PROGRESS_LIMIT", "2")
    bench.claude.script(
        "propose", proposed(other("a"), other("b")), proposed(other("c"), other("d"))
    )
    bench.claude.script("lead", picks("P1"), picks("P2"))
    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["rejected", "rejected"]
    assert bench.champions() == 1
    # The other seeds are not worth their time: two fits each, after the sample.
    assert len([name for name in bench.stub.trained if name.startswith("cv")]) == 2 * FOLDS
    assert all("Dropped after the first seeds" in note["summary"] for note in bench.notes("decide"))
    # The champion is the same, so its diagnosis still holds; the critic still looks each time.
    nodes = bench.claude.nodes()
    assert (nodes.count("diagnose"), nodes.count("propose"), nodes.count("critique")) == (1, 2, 2)
    assert nodes.count("manifest") == 1
    assert "P2" in bench.prompts("lead")[1]  # proposed in the round before
    assert "2 rounds without progress" in result.output


@pytest.mark.parametrize("bench", [(FOLDS, 0.5, "duration")], indirect=True, ids=["dropped"])
def test_dropped_column_reaches_no_candidate_and_no_agent_that_could_use_it(bench: Bench) -> None:
    """``duration`` gives the outcome away, and the baseline dropped it."""
    bench.claude.script("engineer", BETTER)
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["accepted"]
    assert bench.final_test().exit_code == 1
    assert mlteam("approve", bench.key).exit_code == 0
    scored = bench.final_test()
    assert scored.exit_code == 0, scored.output

    # The sample, each fold, the refit and the sealed test set: to train and to predict.
    kinds = [name.split("-")[0] for name, _ in bench.stub.seen]
    assert {kind: kinds.count(kind) for kind in kinds} == {
        "build": 1, "cv": FOLDS * SEEDS, "final": 1, "predict": 1 + FOLDS * SEEDS + 1,
    }  # fmt: skip
    for name, columns in bench.stub.seen:
        assert {"x", "z"} <= set(columns) and "duration" not in columns, name

    [diagnosed] = bench.prompts("diagnose")
    assert "duration" not in diagnosed
    [written] = bench.prompts("engineer")
    assert '\\"name\\": \\"z\\"' in written
    assert '\\"name\\": \\"duration\\"' not in written
    [reviewed] = bench.prompts("critique")
    assert '\\"dropped_columns\\": [\\n      \\"duration\\"' in reviewed


@pytest.mark.parametrize("bench", [(FOLDS, 0.5, "z")], indirect=True, ids=["dropped"])
def test_code_that_reads_a_dropped_column_fails(bench: Bench) -> None:
    bench.claude.script("engineer", BETTER, code('return ["z", "x"]'))
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["implementation_failed"]
    assert "KeyError: 'z'" in bench.prompts("engineer")[1]


def test_candidate_cut_off_by_the_time_limit_is_untested(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_MAX_PROPOSALS", "5")  # So that the lack of progress ends it.
    bench.claude.script("engineer", BETTER)  # Its gain is real, but not of a complete score.
    bench.stub.cut_off = lambda name: name.startswith("cv-x2-f1-s0")
    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["implementation_failed"]
    assert bench.champions() == 1
    # The first cut-off fit ends it, and it counts as a round without progress.
    fits = [name for name in bench.stub.trained if name.startswith("cv")]
    assert [name.rsplit("-", 2)[0] for name in fits] == ["cv-x2-f0-s0", "cv-x2-f1-s0"]
    assert not bench.notes("decide")
    [note] = bench.notes("score")
    assert note["status"] == "implementation_failed"
    assert "cut off by the time limit" in note["summary"]
    assert "P1 is untested" in result.output
    assert "1 rounds without progress" in result.output


def test_fold_whose_code_switched_the_time_limit_off_is_not_scored(bench: Bench) -> None:
    bench.claude.script("engineer", BETTER)
    bench.stub.limit = lambda name, limit_s: None if name.startswith("cv-x2-f1") else limit_s
    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["implementation_failed"]
    assert bench.champions() == 1
    # The fold before it has a score. This one has none, and ends the proposal.
    scored = bench.query(
        "SELECT j.fold FROM results r JOIN logical_jobs j ON j.id = r.logical_job_id "
        "JOIN experiments e ON e.id = j.experiment_id WHERE e.number = 2 AND j.split = 'cv'"
    )
    assert [row["fold"] for row in scored] == [0]
    assert not bench.notes("decide")
    [note] = bench.notes("score")
    assert note["status"] == "implementation_failed"
    assert "invalid, so it was not scored" in note["summary"]
    assert "without the time limit of 60 s" in note["summary"]


def test_time_limit_changed_on_the_sample_goes_back_to_the_engineer(bench: Bench) -> None:
    bench.claude.script("engineer", BETTER, code('return ["x", "z"][:2]'))
    bench.stub.limit = lambda name, limit_s: 3600 if name.startswith("build-x2-a1") else limit_s
    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["accepted"]
    assert "the run is invalid: the code called fit with a time limit of 3600 s" in " ".join(
        bench.prompts("engineer")[1].split()
    )


def test_champion_cut_off_by_the_time_limit_is_not_improved(bench: Bench) -> None:
    [fit] = bench.query(
        "SELECT a.id, j.experiment_id FROM attempts a JOIN logical_jobs j "
        "ON j.id = a.logical_job_id WHERE j.split = 'cv' AND j.fold = 1 AND j.seed = 0"
    )
    with Session(bench.db) as session, session.begin():
        attempt = session.get_one(Attempt, fit["id"])
        notebook.record_cut_off(session, attempt, "cross_validate", "Fold 2, seed 0", 60)
    result = bench.improve()

    assert result.exit_code == 1
    assert "cut off 1 of the baseline's" in " ".join(result.output.split())
    assert "MLTEAM_BASELINE_TIME_LIMIT_S" in result.output
    assert bench.claude.requests == []
    assert bench.outcomes() == []


def test_gain_that_the_second_seed_does_not_confirm_is_rejected(bench: Bench) -> None:
    bench.claude.script("engineer", code('return ["x", "z"] if seed == 0 else []'))
    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["rejected"]
    assert bench.champions() == 1
    [ruled] = bench.notes("decide")
    assert ruled["details"]["seeds"] == [0, 1]
    assert ruled["summary"].startswith("Rejected; champion 1 stands")


def test_new_champion_is_diagnosed_and_built_upon(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_MAX_PROPOSALS", "2")
    # The better model may have no weak slice left, so nothing is cited in round 2.
    second = proposed(other("c"), other("d"))
    for proposal in second.content["proposals"]:
        proposal["finding_ids"] = []
    bench.claude.script("propose", proposed(other("a"), other("b")), second)
    bench.claude.script("lead", picks("P1"), picks("P3"))
    bench.claude.script("engineer", BETTER, WORSE)
    bench.claude.script("diagnose", Reply(), Reply({"summary": "Nothing.", "failures": []}))
    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["accepted", "rejected"]
    _, second_row, third = bench.query("SELECT * FROM experiments ORDER BY number")
    assert third["parent_id"] == second_row["id"]
    assert bench.claude.nodes().count("manifest") == 2
    old, snapshot, current = bench.notes("implementation_manifest")
    assert current["experiment_id"] == second_row["id"]
    assert current["details"]["identity"] == snapshot["details"]["identity"]
    # Validation retries must also see the current champion.
    start, changed = [i for i, (node, _) in enumerate(bench.claude.requests) if node == "manifest"]
    for calls, entry in (
        (bench.claude.requests[start:changed], old),
        (bench.claude.requests[changed:], current),
    ):
        for agent in ("propose", "lead"):
            prompts = [json.dumps(body["messages"]) for node, body in calls if node == agent]
            assert prompts and all(entry["details"]["identity"] in text for text in prompts)
    assert 'return [\\"x\\", \\"z\\"]' in bench.prompts("engineer")[1].replace("\\\\", "\\")
    assert bench.champions() == 2


# The final test of the champion.


def test_final_test_scores_the_baseline_trained_on_every_development_row(bench: Bench) -> None:
    """As for a champion from a proposal, though the run has a package of its own: that one saw only
    the training split, for the frozen metric (#134).
    """
    bench.claude.script("engineer", WORSE)
    assert bench.improve().exit_code == 0
    assert bench.champions() == 1
    notes = bench.query("SELECT id FROM notebook_entries")
    fits = list(bench.stub.trained)

    assert "--data" in mlteam("final-test", bench.key).output
    assert bench.query("SELECT id FROM decisions") == []

    refused = bench.final_test()
    assert refused.exit_code == 1, refused.output
    development = ROWS - ROWS // 5
    [refit] = bench.stub.trained[len(fits) :]
    assert refit.startswith("final-x1-a1")
    assert bench.stub.fits[refit] == (development, 0)
    # The job gets just what the first seed's folds got.
    [settings] = bench.data.parent.rglob(f"{refit}/package/settings.json")
    [fold] = bench.data.parent.rglob("cv-f0-s0-a1-*/package/settings.json")
    assert json.loads(settings.read_text()) == json.loads(fold.read_text())
    assert json.loads(settings.read_text())["metric"] == "log_loss"
    said = " ".join(refused.output.split())
    assert "needs your approval to open the sealed test set" in said
    assert f"champion 1 (experiment 1), trained on all {development} development rows" in said
    [asked] = bench.query("SELECT * FROM decisions")
    [run] = bench.query("SELECT package FROM runs")
    assert asked["subject"] != run["package"]

    # The package is made once, so the approval stays about the same one. No data is needed now.
    assert mlteam("approve", bench.key).exit_code == 0
    scored = mlteam("final-test", bench.key)
    assert scored.exit_code == 0, scored.output
    assert bench.stub.trained[len(fits) :] == [refit]
    assert len(bench.query("SELECT id FROM decisions")) == 1
    score = bench.tested()
    assert (score["package"], score["metric"]) == (asked["subject"], "accuracy")
    assert score["value"] == bench.right_on_the_test_set("x")
    assert bench.query("SELECT id FROM notebook_entries") == notes


@pytest.mark.parametrize("bench", [(FOLDS, 0.5, "duration")], indirect=True, ids=["dropped"])
def test_final_test_of_the_baseline_leaves_out_what_it_dropped(bench: Bench) -> None:
    assert bench.final_test().exit_code == 1
    assert mlteam("approve", bench.key).exit_code == 0
    scored = mlteam("final-test", bench.key)
    assert scored.exit_code == 0, scored.output
    [(refit, trained), (predicted, given)] = bench.stub.seen
    assert refit.startswith("final-x1") and predicted == "predict"
    assert set(trained) == {"x", "z", "survived"}
    assert set(given) == {"x", "z", "mlteam_row_id"}


def test_baseline_is_refit_only_as_it_was_cross_validated(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The limits are among the settings that a job gets, so other limits make another model."""
    monkeypatch.setenv("MLTEAM_WORKER_CPUS", "1")
    refused = bench.final_test()
    assert refused.exit_code == 1
    assert "this is not the code the champion ran" in " ".join(refused.output.split())
    assert bench.stub.trained == []
    assert bench.query("SELECT id FROM decisions") == []

    # Once it is trained, they no longer matter.
    monkeypatch.delenv("MLTEAM_WORKER_CPUS")
    assert "needs your approval" in bench.final_test().output
    monkeypatch.setenv("MLTEAM_WORKER_CPUS", "1")
    assert mlteam("approve", bench.key).exit_code == 0
    scored = bench.final_test()
    assert scored.exit_code == 0, scored.output
    assert len(bench.stub.trained) == 1


def test_refit_does_not_count_once_the_folds_are_done_again(bench: Bench) -> None:
    """They are done again for other settings, and the refit was of the old ones."""
    assert bench.final_test().exit_code == 1
    counted = (
        "SELECT r.authoritative FROM results r JOIN logical_jobs j ON j.id = r.logical_job_id "
        "WHERE j.split = 'final'"
    )
    assert [row["authoritative"] for row in bench.query(counted)] == [True]
    with Session(bench.db) as session, session.begin():
        jobs.supersede_folds(session, session.scalars(select(Experiment)).one())
    assert [row["authoritative"] for row in bench.query(counted)] == [False]
    assert bench.champions() == 0


def test_final_test_scores_the_champion_trained_on_every_development_row(bench: Bench) -> None:
    bench.claude.script("engineer", BETTER)
    assert bench.improve().exit_code == 0
    notes = bench.query("SELECT id FROM notebook_entries")
    fits = list(bench.stub.trained)

    # Without the data there is nothing to train on, and the test set is not even asked for.
    assert "--data" in mlteam("final-test", bench.key).output
    assert bench.query("SELECT id FROM decisions") == []

    refused = bench.final_test()
    assert refused.exit_code == 1, refused.output
    development = ROWS - ROWS // 5
    [refit] = bench.stub.trained[len(fits) :]
    assert refit.startswith("final-x2-a1")
    assert bench.stub.fits[refit] == (development, 0)
    said = " ".join(refused.output.split())
    assert "needs your approval to open the sealed test set" in said
    assert f"champion 2 (experiment 2), trained on all {development} development rows" in said
    [asked] = bench.query("SELECT * FROM decisions")
    [baseline] = bench.query("SELECT package FROM runs")
    [built] = bench.query("SELECT package FROM experiments WHERE number = 2")
    assert asked["subject"] not in (baseline["package"], built["package"])
    assert bench.query("SELECT 1 FROM scores WHERE split = 'test'") == []

    # The package is made once, so the approval stays about the same one. No data is needed now.
    assert mlteam("final-test", bench.key).exit_code == 1
    assert len(bench.query("SELECT id FROM decisions")) == 1
    assert mlteam("approve", bench.key).exit_code == 0
    scored = mlteam("final-test", bench.key)
    assert scored.exit_code == 0, scored.output
    assert bench.stub.trained[len(fits) :] == [refit]
    score = bench.tested()
    assert score["package"] == asked["subject"]
    assert score["value"] == bench.right_on_the_test_set()
    assert "accuracy on test" in scored.output

    again = bench.final_test()
    assert again.exit_code == 1
    assert "already scored" in again.output
    # Agents read the notebook, so none of this is there.
    assert bench.query("SELECT id FROM notebook_entries") == notes


def test_final_test_runs_no_agent_code_without_a_sandbox(bench: Bench) -> None:
    bench.claude.script("engineer", BETTER)
    assert bench.improve().exit_code == 0

    def refused() -> None:
        jobs = list(bench.stub.seen)
        decisions = bench.query("SELECT * FROM decisions")
        bench.stub.sandboxed = False
        result = bench.final_test()
        bench.stub.sandboxed = True
        assert result.exit_code == 1
        assert "champion 2 came from a proposal" in result.output
        assert "MLTEAM_WORKER_BACKEND=docker" in result.output
        assert bench.stub.seen == jobs  # Nothing was trained, and no package ran.
        assert bench.query("SELECT * FROM decisions") == decisions
        assert bench.query("SELECT 1 FROM scores WHERE split = 'test'") == []

    refused()
    assert bench.query("SELECT id FROM decisions") == []
    # Nor once the package is there, before and after the approval.
    assert "needs your approval" in bench.final_test().output
    refused()
    assert mlteam("approve", bench.key).exit_code == 0
    refused()
    scored = bench.final_test()
    assert scored.exit_code == 0, scored.output


def test_final_test_of_a_baseline_needs_no_sandbox(bench: Bench) -> None:
    bench.stub.sandboxed = False
    assert "needs your approval" in bench.final_test().output
    assert mlteam("approve", bench.key).exit_code == 0
    scored = bench.final_test()
    assert scored.exit_code == 0, scored.output
    bench.tested()


def test_failed_refit_is_tried_again_and_opens_nothing(bench: Bench) -> None:
    bench.claude.script("engineer", BETTER)
    assert bench.improve().exit_code == 0
    broken = JobStatus(JobState.FAILED, "exited with code 1", 1)
    bench.stub.fault = lambda job: broken if job.output.name.startswith("final") else None
    failed = bench.final_test()
    assert failed.exit_code == 1
    assert "training on all the development rows exited with code 1" in " ".join(
        failed.output.split()
    )
    assert bench.query("SELECT id FROM decisions") == []

    bench.stub.fault = lambda job: None
    assert "needs your approval" in bench.final_test().output
    assert bench.stub.trained[-1].startswith("final-x2-a2")
    states = bench.query(
        "SELECT a.state::text FROM attempts a JOIN logical_jobs j ON j.id = a.logical_job_id "
        "WHERE j.split = 'final' ORDER BY a.number"
    )
    assert [row["state"] for row in states] == ["failed", "finished"]


def test_nothing_is_trained_for_a_test_set_that_has_changed(bench: Bench) -> None:
    bench.claude.script("engineer", BETTER)
    assert bench.improve().exit_code == 0
    fits = list(bench.stub.trained)
    [sealed] = (bench.data.parent / "evaluation").rglob("test.parquet")
    pq.write_table(pq.read_table(bench.data), sealed)
    result = bench.final_test()
    assert result.exit_code == 1
    assert "test rows have changed since they were frozen" in result.output
    assert bench.stub.trained == fits
    assert bench.query("SELECT id FROM decisions") == []


def test_own_package_of_a_run_with_a_champion_is_not_scored(bench: Bench) -> None:
    with Session(bench.db, expire_on_commit=False) as session:
        run = session.scalars(select(Run)).one()
    evaluator = Evaluator(bench.stub, bench.data.parent, Limits(64, 1, 1))
    with pytest.raises(ScoringError, match="champion 1 is this run's champion now"):
        score_test_set(bench.db, bench.data.parent / "evaluation", evaluator, [Entry(run)])
    assert bench.query("SELECT id FROM decisions") == []


def test_package_of_a_former_champion_is_not_scored(bench: Bench) -> None:
    bench.claude.script("engineer", BETTER)
    assert bench.improve().exit_code == 0
    with Session(bench.db, expire_on_commit=False) as session:
        run = session.scalars(select(Run)).one()
    evaluator = Evaluator(bench.stub, bench.data.parent, Limits(64, 1, 1))
    with pytest.raises(ScoringError, match="champion 2 is this run's champion now"):
        score_test_set(bench.db, bench.data.parent / "evaluation", evaluator, [Entry(run)])
    assert bench.query("SELECT id FROM decisions") == []


# The leakage audit, before the first round.


def unknown(**answers: str) -> Reply:
    """The auditor's reply on x and z: known at prediction time, unless ``answers`` says else."""
    return Reply(
        {
            "answers": [
                {
                    "column": name,
                    "known_at_prediction": answers.get(name, "yes"),
                    "reason": f"A reason of the auditor for {name}",
                }
                for name in ("x", "z")
            ]
        }
    )


def answer(bench: Bench, verdict: str, column: str) -> None:
    [asked] = bench.query(f"SELECT id FROM decisions WHERE subject = 'column: {column}'")
    result = mlteam(verdict, bench.key, "--request", str(asked["id"]))
    assert result.exit_code == 0, result.output


def test_flagged_column_is_dropped_only_with_approval_and_the_rounds_start_without_it(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MLTEAM_AUDIT_SOLO_SHARE")  # x alone nearly matches the baseline.
    bench.claude.script("audit", unknown(z="no"))
    for _ in range(2):  # The second command finds what the first one asked.
        paused = bench.improve()
        assert paused.exit_code == 1, paused.output
        assert "Paused: the leakage audit flagged x, z" in " ".join(paused.output.split())
        assert bench.claude.nodes() == ["audit"]
        assert bench.stub.trained == []
        asked = bench.query("SELECT * FROM decisions ORDER BY id")
        assert [(row["gate"], row["subject"]) for row in asked] == [
            ("drop_column", "column: x"),
            ("drop_column", "column: z"),
        ]
    # Each check flags by itself: the script x, and the auditor z.
    assert "solo score" in asked[0]["why"] and "review" not in asked[0]["why"]
    assert "A reason of the auditor for z" in asked[1]["why"]
    assert "solo score" not in asked[1]["why"]

    answer(bench, "approve", "x")
    half = bench.improve()  # One is still open.
    assert half.exit_code == 1
    assert "the leakage audit flagged z." in " ".join(half.output.split())
    assert bench.stub.trained == []
    answer(bench, "reject", "z")

    bench.claude.script("lead", picks("P2"))  # P1 is what the audit dropped.
    bench.claude.script("engineer", code('return ["z"]'))
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert bench.claude.nodes() == [
        "audit", "diagnose", "manifest", "propose", "lead", "engineer", "diff_check", "critique",
    ]  # fmt: skip
    first, second, third = bench.query("SELECT * FROM experiments ORDER BY number")
    assert [row["status"] for row in (first, second, third)] == [
        "evaluated", "evaluated", "accepted",
    ]  # fmt: skip
    assert (second["parent_id"], third["parent_id"]) == (first["id"], second["id"])
    assert bench.champions() == 3
    # It took none of the campaign's one proposal, and has every fold and seed.
    assert "The campaign has ended: evaluated all 1 proposals" in result.output
    fits = [name for name in bench.stub.trained if name.startswith("cv-x2")]
    assert len(fits) == FOLDS * SEEDS
    for name, columns in bench.stub.seen:
        assert "z" in columns and "x" not in columns, name
    # The proposer is not told that the drop is an idea that was tried or is queued.
    with Session(bench.db) as session:
        ideas = {idea.id for idea in proposals.ideas(session, UUID(bench.run_id))}
    assert "P1" not in ideas and "P2" in ideas
    # The score got worse, and no rule turned that into a rejection.
    [scored, crowned] = bench.notes("rescore")
    now, before = map(float, re.findall(r"\d\.\d{4}", scored["summary"]))
    assert now > before
    assert "champion 1 without x" in crowned["summary"]
    assert [note["experiment_id"] for note in bench.notes("decide")] == [third["id"]]
    assert [note["experiment_id"] for note in bench.notes("diagnose")] == [second["id"]]

    [attempt] = [one for one in tab(bench.run_id, "steps")["attempts"] if one["loop"]]
    assert [step["name"] for step in attempt["loop"]] == [*AUDIT_STEPS, *LOOP_STEPS]
    view = queries.load_run(bench.db, UUID(bench.run_id))
    assert view is not None and [one.number for one in view.rounds] == [1]


def test_rejected_drop_keeps_the_column(bench: Bench) -> None:
    bench.claude.script("audit", unknown(x="no", z="cannot_tell"))
    assert bench.improve().exit_code == 1
    [note] = bench.notes("audit")
    assert "flagged x, of 2. The auditor could not tell for z" in note["summary"]
    answer(bench, "reject", "x")
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert bench.champions() == 1
    assert all({"x", "z"} <= set(columns) for _, columns in bench.stub.seen)
    assert not bench.notes("rescore")


def test_champion_without_a_leak_is_scored_again_after_a_failure(bench: Bench) -> None:
    bench.claude.script("audit", unknown(z="no"))
    assert bench.improve().exit_code == 1
    answer(bench, "approve", "z")

    # A build that vanished is tried afresh, and a lost fold alone is done again.
    bench.stub.fault = lambda job: GONE if job.output.name.startswith("build") else None
    lost = bench.improve()
    assert lost.exit_code == 1 and "repeat the mlteam improve command" in lost.output
    assert bench.outcomes() == ["infrastructure_failed"]
    bench.stub.fault = lambda job: GONE if "cv-x3-f1" in job.output.name else None
    assert "Finished folds are kept" in bench.improve().output
    assert bench.champions() == 1
    assert bench.claude.nodes() == ["audit"]

    bench.stub.fault = lambda job: None
    bench.claude.script("lead", picks("P3"))
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["infrastructure_failed", "evaluated", "rejected"]
    assert bench.champions() == 2
    assert bench.claude.nodes().count("audit") == 1
    builds = [name for name in bench.stub.trained if name.startswith("build-x3")]
    fits = [name for name in bench.stub.trained if name.startswith("cv-x3")]
    assert (len(builds), len(fits)) == (1, FOLDS * SEEDS)


def test_campaign_ends_if_nothing_is_left_without_the_leaks(bench: Bench) -> None:
    bench.claude.script("audit", unknown(x="no", z="no"))
    assert bench.improve().exit_code == 1
    for column in ("x", "z"):
        answer(bench, "approve", column)
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert "no column is left" in result.output
    assert bench.stub.trained == [] and bench.champions() == 1


def test_old_database_stops_improve_before_a_model_is_asked(bench: Bench) -> None:
    """One migration behind, all went well until Postgres refused the audit's proposal, which was
    after a model call and the user's approval."""
    config = Config(Path(__file__).parent.parent / "alembic.ini")
    before = bench.query("SELECT * FROM decisions")
    try:
        command.downgrade(config, "-1")
        bench.claude.script("audit", unknown(x="no"))
        result = bench.improve()
    finally:
        command.upgrade(config, "head")

    assert result.exit_code == 1
    assert result.output.strip() == f"Error: {OLD_SCHEMA}"
    assert bench.claude.nodes() == []
    assert bench.query("SELECT * FROM decisions") == before
    assert bench.stub.trained == []


def test_auditor_reads_what_the_user_says_the_columns_are(bench: Bench, tmp_path: Path) -> None:
    told = tmp_path / "columns.json"
    told.write_text(json.dumps({"q": "no such column"}))
    refused = bench.improve("--descriptions", str(told))
    assert refused.exit_code == 1 and "not a column: q" in refused.output
    assert bench.claude.requests == []
    told.write_text(json.dumps({"z": "the deck number"}))
    assert bench.improve("--descriptions", str(told)).exit_code == 0
    [asked] = bench.prompts("audit")
    assert "the deck number" in asked and "survived" in asked


# What the policy, the lead and the user decide.


def test_lead_may_stop(bench: Bench) -> None:
    bench.claude.script("lead", picks(None))
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert "The campaign has ended: the lead chose to stop" in result.output
    assert bench.stub.trained == []
    assert bench.outcomes() == []


def test_repeats_are_refused_until_they_end_the_round(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_MAX_PROPOSALS", "5")
    monkeypatch.setenv("MLTEAM_NO_PROGRESS_LIMIT", "3")
    same = [{"type": "training_settings", "preset": None, "time_limit_s": s} for s in (30, 40)]
    bench.claude.script("propose", *[proposed(*same)] * 6)
    bench.claude.script("lead", picks("P1"), picks("P2"))
    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["rejected", "rejected"]
    [ended] = bench.notes("end_round")
    assert "repeats in a row" in ended["summary"]
    assert "asking for others" in result.output
    # A round that repeats ended made no progress, and used no slot.
    assert "The campaign has ended: 3 rounds without progress" in result.output


def test_a_proposer_without_a_valid_reply_skips_the_round(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_NO_PROGRESS_LIMIT", "2")
    bench.claude.script("propose", *[Reply("not JSON")] * 3)  # The call and its 2 retries.
    bench.claude.script("engineer", BETTER)
    result = bench.improve()

    assert result.exit_code == 0, result.output
    [ended] = bench.notes("end_round")
    assert ended["summary"].startswith("Round 1 ended without an experiment: the proposer gave no")
    assert bench.query("SELECT DISTINCT round FROM proposals WHERE round >= 1") == [{"round": 2}]
    assert bench.outcomes() == ["accepted"]
    assert bench.claude.nodes().count("propose") == 4


def test_a_skipped_round_counts_once_if_the_command_stops_right_after_it(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_NO_PROGRESS_LIMIT", "2")
    bench.claude.script("propose", *[Reply("not JSON")] * 3)
    bench.claude.script("engineer", BETTER)
    end_round = loop._end_round

    def stop(*args: Any) -> Any:
        end_round(*args)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(loop, "_end_round", stop)
        assert bench.improve().exit_code != 0
    assert len(bench.notes("end_round")) == 1

    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert len(bench.notes("end_round")) == 1
    assert bench.query("SELECT DISTINCT round FROM proposals WHERE round >= 1") == [{"round": 2}]
    assert bench.claude.nodes().count("propose") == 4


def test_rounds_without_a_valid_proposal_end_the_campaign_at_its_limit(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_NO_PROGRESS_LIMIT", "2")
    bench.claude.script("propose", *[Reply("not JSON")] * 6)
    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert "The campaign has ended: 2 rounds without progress" in result.output
    assert len(bench.notes("end_round")) == 2 and bench.outcomes() == []
    assert bench.claude.nodes().count("propose") == 6


def test_approval_pauses_the_campaign_until_the_user_answers(bench: Bench) -> None:
    bench.claude.script("propose", proposed(drop("z"), drop("x")))
    paused = bench.improve()
    assert paused.exit_code == 1, paused.output
    assert "Paused: every proposal is blocked" in paused.output
    assert "Waiting for your approval to" in paused.output
    assert bench.claude.nodes() == ["audit", "diagnose", "manifest", "propose"]

    waiting = bench.improve()  # Nothing changed, so nothing is asked again.
    assert waiting.exit_code == 1, waiting.output
    assert bench.claude.nodes() == ["audit", "diagnose", "manifest", "propose"]

    request = bench.query("SELECT id FROM decisions ORDER BY id")[0]["id"]
    approved = mlteam("approve", bench.key, "--request", str(request))
    assert approved.exit_code == 0, approved.output
    result = bench.improve()
    assert result.exit_code == 0, result.output
    # Dropping a column needs no new code, so no engineer is asked.
    # It lost, so the diagnostician says why.
    assert bench.claude.nodes() == [
        "audit",
        "diagnose",
        "manifest",
        "propose",
        "lead",
        "critique",
        "reflect",
    ]
    assert bench.outcomes() == ["rejected"]
    # The request that no one answered goes with the campaign.
    assert "Waiting for your approval" not in mlteam("status", bench.key).output


def test_campaign_ends_if_the_user_rejects_all_there_is(bench: Bench) -> None:
    bench.claude.script("propose", proposed(drop("z"), drop("x")))
    assert bench.improve().exit_code == 1
    for request in bench.query("SELECT id FROM decisions ORDER BY id"):
        assert mlteam("reject", bench.key, "--request", str(request["id"])).exit_code == 0
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert "The campaign has ended: every proposal is blocked" in result.output
    assert bench.outcomes() == []


# Failures.


def test_code_that_never_works_leaves_the_idea_untested(bench: Bench) -> None:
    bench.claude.script("engineer", *[code('raise ValueError("no")')] * 2)
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["implementation_failed"]
    assert bench.champions() == 1
    # No score was seen, so it is not one of the campaign's proposals; but it is no progress.
    assert "1 rounds without progress" in result.output
    assert "untested: its code did not work" in result.output


def test_code_that_fails_on_a_fold_leaves_the_idea_untested(bench: Bench) -> None:
    bench.claude.script("engineer", code('return ["x"] if rows < 210 else [][0]'))
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["implementation_failed"]
    [note] = bench.notes("score")
    assert note["summary"].startswith("Its code worked on the sample, but training on a fold")
    # There is nothing for the critic, and no loss to explain.
    assert bench.claude.nodes()[-2:] == ["engineer", "diff_check"]


def test_unknown_scoring_failure_pauses_until_the_user_has_looked(bench: Bench) -> None:
    def cannot_score(job: Job) -> JobStatus | None:
        candidates = job.package is not None and "cv-x" in str(job.package)
        broken = job.command[0] == "predict" and candidates
        return JobStatus(JobState.FAILED, "exited with code 1") if broken else None

    bench.stub.fault = cannot_score
    result = bench.improve()
    assert result.exit_code == 1, result.output
    assert bench.outcomes() == ["undetermined"]
    assert "repeat the command with --reviewed" in " ".join(result.output.split())
    asked = len(bench.claude.requests)
    assert bench.improve().exit_code == 1
    assert len(bench.claude.requests) == asked

    # It goes on from there. The same failure again pauses it again, as that one is new.
    bench.claude.script("propose", proposed(other("c"), other("d")))
    bench.claude.script("lead", picks("P3"))
    again = bench.improve("--reviewed")
    assert again.exit_code == 1, again.output
    assert bench.outcomes() == ["undetermined"] * 2
    assert len(bench.notes("review")) == 1


def test_infrastructure_failure_of_a_build_waits_for_the_command(bench: Bench) -> None:
    bench.stub.fault = lambda job: GONE if job.output.name.startswith("build") else None
    result = bench.improve()
    assert result.exit_code == 1, result.output
    assert bench.outcomes() == ["infrastructure_failed"]
    assert "a fault of the infrastructure" in result.output

    bench.stub.fault = lambda job: None
    bench.claude.script("propose", proposed(other("c"), other("d")))
    bench.claude.script("lead", picks("P3"))
    again = bench.improve()
    assert again.exit_code == 0, again.output
    assert bench.outcomes() == ["infrastructure_failed", "rejected"]
    assert "evaluated all 1 proposals" in again.output  # The first used no slot.


def test_lost_fold_is_done_again_and_finished_ones_are_kept(bench: Bench) -> None:
    bench.claude.script("engineer", BETTER)
    bench.stub.fault = lambda job: GONE if "cv-x2-f1" in job.output.name else None
    result = bench.improve()
    assert result.exit_code == 1, result.output
    assert "Finished folds are kept" in result.output
    done = list(bench.stub.trained)

    bench.stub.fault = lambda job: None
    again = bench.improve()
    assert again.exit_code == 0, again.output
    assert bench.outcomes() == ["accepted"]
    assert len(bench.stub.trained) == len(done) + FOLDS * SEEDS - 1
    assert bench.claude.nodes().count("engineer") == 1


def test_a_node_without_a_valid_reply_is_asked_again_by_the_next_command(bench: Bench) -> None:
    bench.claude.script("engineer", BETTER)
    bench.claude.script("critique", *[Reply("not JSON")] * 3)  # The call and its 2 retries.
    result = bench.improve()
    assert result.exit_code == 1, result.output
    assert bench.claude.nodes().count("critique") == 3
    assert bench.champions() == 2  # The ruling came first, and stays.

    again = bench.improve()
    assert again.exit_code == 0, again.output
    assert bench.claude.nodes().count("critique") == 4
    assert bench.champions() == 2
    assert len(bench.notes("decide")) == 1


def test_manifest_is_metered_before_asking_for_proposals(bench: Bench) -> None:
    bench.claude.script("manifest", Reply(input_tokens=20_000_000))
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert bench.claude.nodes() == ["audit", "diagnose", "manifest"]
    [charge] = bench.query("SELECT cost_usd FROM llm_calls WHERE agent='implementation reader'")
    assert charge["cost_usd"] > 0
    assert bench.stub.trained == []


def test_spend_cap_ends_the_campaign_and_the_champion_stands(bench: Bench) -> None:
    costly = proposed(other("a"), other("b"))
    costly.input_tokens = 20_000_000
    bench.claude.script("propose", costly)
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert "The campaign has ended:" in result.output
    assert bench.stub.trained == []
    assert bench.champions() == 1


def test_cancel_stops_a_candidates_fold(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    status = StubWorker.status

    def killed(self: StubWorker, job_id: str) -> JobStatus:
        if not bench.stub.trained[-1].startswith("cv-x2"):
            return status(self, job_id)
        self._ended[job_id] = JobStatus(JobState.RUNNING), ""
        raise RuntimeError("mlteam was killed")

    with monkeypatch.context() as patch:
        patch.setattr(StubWorker, "status", killed)
        assert isinstance(bench.improve().exception, RuntimeError)
    [left] = bench.query("SELECT * FROM attempts WHERE state = 'running'")
    result = mlteam("cancel", bench.key)
    assert result.exit_code == 0, result.output
    assert left["submission_id"] in bench.stub.removed or left["backend_id"] in bench.stub.removed
    [ended] = bench.query(f"SELECT state::text FROM attempts WHERE id = '{left['id']}'")
    assert ended["state"] == "failed"

    # The idea is as good as before: the next command goes on with its folds.
    again = bench.improve()
    assert again.exit_code == 0, again.output
    assert bench.outcomes() == ["rejected"]


# What is refused before a model is asked.


def test_no_sandbox_is_refused_plainly(bench: Bench) -> None:
    bench.stub.sandboxed = False
    result = bench.improve()
    assert result.exit_code == 1
    assert "mlteam improve needs Docker, and Docker is off" in result.output
    assert bench.claude.requests == []


def test_docker_that_is_not_running_is_refused_plainly(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker, "docker_problem", lambda: "Docker: cannot connect")
    result = bench.improve()
    assert result.exit_code == 1
    assert "mlteam improve needs Docker, and Docker is off" in result.output
    assert "cannot connect" in result.output
    assert bench.claude.requests == []


def seed_noise(bench: Bench, metric: str, number: int = 1) -> float:
    """That of the baseline, or of another experiment, from its stored losses."""
    parts = bench.query(
        "SELECT j.seed, l.losses FROM row_losses l JOIN results r ON r.id = l.result_id "
        "JOIN logical_jobs j ON j.id = r.logical_job_id JOIN experiments e ON e.id = "
        f"j.experiment_id WHERE l.metric = '{metric}' AND e.number = {number} AND r.authoritative "
        f"AND e.run_id = '{bench.run_id}'"
    )
    means = [
        np.mean(np.concatenate([part["losses"] for part in parts if part["seed"] == seed]))
        for seed in range(SEEDS)
    ]
    return float(np.std(means, ddof=1))


def test_thresholds_come_from_the_dataset_unless_they_are_set(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As for a baseline from before thresholds were stored.
    with bench.db.begin() as connection:
        connection.execute(text("DELETE FROM dataset_thresholds"))
    monkeypatch.delenv("MLTEAM_MIN_GAIN")
    monkeypatch.setenv("MLTEAM_THRESHOLD_FLOOR", "0")
    result = bench.improve()

    assert result.exit_code == 0, result.output
    stored = bench.query("SELECT * FROM dataset_thresholds")
    assert {row["metric"] for row in stored} == {"log_loss", "brier", "accuracy"}
    for row in stored:
        assert row["seed_noise"] == pytest.approx(seed_noise(bench, row["metric"]), abs=1e-12)
        assert row["value"] == pytest.approx(3 * row["seed_noise"], rel=0.005)
    [derived] = [row["value"] for row in stored if row["metric"] == "log_loss"]
    assert derived > 0
    [begun] = bench.notes("begin")
    assert f"min_gain {derived}," in begun["summary"]
    # The one that is set wins.
    assert "guard_hard_limits {'accuracy': 0.05}" in begun["summary"]
    for output in (result.output, mlteam("status", bench.key).output):
        assert f"min_gain, log loss: {derived:g}, 3 x the seed noise" in output
        assert "Guard limit, accuracy: 0.05, set by MLTEAM_GUARD_HARD_LIMITS" in output


def test_every_run_on_the_data_uses_the_stored_thresholds(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = bench.query("SELECT * FROM dataset_thresholds ORDER BY metric")
    assert len(kept) == 3
    for name in ("MIN_GAIN", "GUARD_HARD_LIMITS"):
        monkeypatch.delenv(f"MLTEAM_{name}")
    monkeypatch.setenv("MLTEAM_THRESHOLD_MULTIPLIER", "1000")
    result = second_run(bench)
    assert result.exit_code == 0, result.output

    values = {row["metric"]: row["value"] for row in kept}
    assert bench.improve().exit_code == 0
    [begun] = bench.notes("begin")
    assert f"min_gain {values['log_loss']}," in begun["summary"]
    assert f"guard_hard_limits {{'accuracy': {values['accuracy']}}}" in begun["summary"]
    assert bench.query("SELECT * FROM dataset_thresholds ORDER BY metric") == kept
    assert "The dataset keeps them" in mlteam("status", bench.key).output


def second_run(bench: Bench) -> Result:
    """Another run on the same data, which ``bench`` improves from then on."""
    choice = {"preset": "medium_quality", "time_limit_s": 60, "drop_columns": [], "reason": "r"}
    bench.claude.script("baseline", Reply(choice))
    args = ("run", "--data", str(bench.data), "--brief", "Predict survival", "--seed", "7")
    result = mlteam(*args)
    [run] = bench.query(f"SELECT * FROM runs WHERE id <> '{bench.run_id}'")
    bench.run_id, bench.key = str(run["id"]), run["run_key"]
    bench.claude.requests.clear()
    return result


def test_min_gain_is_needed_first(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    # One seed has no seed noise, so nothing can be worked out from it.
    with bench.db.begin() as connection:
        connection.execute(text("DELETE FROM dataset_thresholds"))
    monkeypatch.setenv("MLTEAM_CV_SEEDS", "1")
    assert second_run(bench).exit_code == 0
    assert bench.query("SELECT 1 FROM dataset_thresholds") == []
    monkeypatch.delenv("MLTEAM_MIN_GAIN")
    result = bench.improve()
    assert result.exit_code == 1
    assert "MLTEAM_MIN_GAIN" in result.output
    assert bench.claude.requests == []


def test_criteria_cannot_change_once_the_campaign_has_begun(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench.claude.script("propose", proposed(drop("z"), drop("x")))
    assert bench.improve().exit_code == 1  # Paused, for an approval.
    asked = len(bench.claude.requests)
    monkeypatch.setenv("MLTEAM_MIN_GAIN", "0")
    result = bench.improve()
    assert result.exit_code == 1
    assert re.search(r"MLTEAM_MIN_GAIN\s+was\s+0.01\s+and\s+is\s+0", result.output)
    assert len(bench.claude.requests) == asked


# Whose noise the limits come from (#135).


@pytest.fixture
def leaky(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> Bench:
    """A campaign without limits set by hand, that waits for an answer about a leak in x."""
    with bench.db.begin() as connection:
        connection.execute(text("DELETE FROM dataset_thresholds"))
    for name in ("MIN_GAIN", "GUARD_HARD_LIMITS"):
        monkeypatch.setenv(f"MLTEAM_{name}", "")
    monkeypatch.setenv("MLTEAM_THRESHOLD_FLOOR", "0")
    bench.claude.script("audit", unknown(x="no"))
    assert bench.improve().exit_code == 1
    assert {row["experiment_id"] for row in stored(bench)} == {experiment(bench, 1)}
    answer(bench, "approve", "x")
    bench.claude.script("lead", picks("P2"))  # P1 is what the audit dropped.
    bench.claude.script("engineer", code('return ["z"]'))
    return bench


def stored(bench: Bench) -> list[dict[str, Any]]:
    return bench.query("SELECT * FROM dataset_thresholds ORDER BY metric")


def experiment(bench: Bench, number: int) -> UUID:
    [row] = bench.query(
        f"SELECT id FROM experiments WHERE run_id = '{bench.run_id}' AND number = {number}"
    )
    found: UUID = row["id"]
    return found


def limits(bench: Bench) -> tuple[float, dict[str, float]]:
    """The smallest gain and the guards' limits that the notebook says are fixed."""
    [begun] = bench.notes("begin")
    fixed = begun["details"]["criteria"]
    assert f"min_gain {fixed['min_gain']}," in begun["summary"]
    written = re.search(r"guard_hard_limits (\{.*?\})", begun["summary"])
    assert written is not None and ast.literal_eval(written[1]) == fixed["guard_hard_limits"]
    return fixed["min_gain"], fixed["guard_hard_limits"]


def the_limits_are_those_of_the_clean_champion(bench: Bench) -> None:
    found = {row["metric"]: row["value"] for row in stored(bench)}
    assert set(found) == {"log_loss", "brier", "accuracy"}
    assert {row["experiment_id"] for row in stored(bench)} == {experiment(bench, 2)}
    for metric, value in found.items():
        assert value == pytest.approx(3 * seed_noise(bench, metric, 2), rel=0.005)
    assert found["log_loss"] != pytest.approx(3 * seed_noise(bench, "log_loss", 1), rel=0.01)
    assert limits(bench) == (found["log_loss"], {"accuracy": found["accuracy"]})
    # The critic is given what the ruling goes by.
    [case] = bench.prompts("critique")
    assert f'\\"min_gain\\": {found["log_loss"]}' in case


def test_limits_are_measured_again_without_the_leak(leaky: Bench) -> None:
    result = leaky.improve()
    assert result.exit_code == 0, result.output
    the_limits_are_those_of_the_clean_champion(leaky)
    [min_gain] = [row["value"] for row in stored(leaky) if row["metric"] == "log_loss"]
    after = result.output.split("Without what may leak, the limits are:")[1]
    assert f"min_gain, log loss: {min_gain:g}, 3 x the seed noise" in after

    # A later baseline has the leak again, so it does not take their place.
    kept = stored(leaky)
    assert second_run(leaky).exit_code == 0
    assert stored(leaky) == kept


def test_limits_set_by_hand_win_over_those_without_the_leak(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_GUARD_METRICS", "accuracy,brier")  # Brier's is measured.
    bench.claude.script("audit", unknown(x="no"))
    assert bench.improve().exit_code == 1
    answer(bench, "approve", "x")
    bench.claude.script("lead", picks("P2"))
    assert bench.improve().exit_code == 0
    assert {row["experiment_id"] for row in stored(bench)} == {experiment(bench, 2)}
    [brier] = [row["value"] for row in stored(bench) if row["metric"] == "brier"]
    assert limits(bench) == (0.01, {"accuracy": 0.05, "brier": brier})


@pytest.mark.parametrize("before", ["_fix_criteria", "_go_by"])
def test_stop_around_fixing_the_criteria_changes_nothing(
    leaky: Bench, monkeypatch: pytest.MonkeyPatch, before: str
) -> None:
    def killed(*_: object) -> None:
        raise RuntimeError("mlteam was killed")

    with monkeypatch.context() as patch:
        patch.setattr(loop, before, killed)
        assert isinstance(leaky.improve().exception, RuntimeError)
    assert leaky.champions() == 2
    # The crowning brought the new ones with it.
    kept = stored(leaky)
    assert {row["experiment_id"] for row in kept} == {experiment(leaky, 2)}
    result = leaky.improve()
    assert result.exit_code == 0, result.output
    the_limits_are_those_of_the_clean_champion(leaky)
    assert [row["value"] for row in stored(leaky)] == [row["value"] for row in kept]


def test_limits_cannot_be_set_while_the_audit_waits(
    leaky: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = len(leaky.claude.requests)
    for name, value, change in (
        ("MIN_GAIN", "0.2", "MLTEAM_MIN_GAIN was not set and is 0.2"),
        ("THRESHOLD_MULTIPLIER", "1", "MLTEAM_THRESHOLD_MULTIPLIER was 3.0 and is 1.0"),
        ("FAMILY_ALPHA", "0.5", "MLTEAM_FAMILY_ALPHA was 0.05 and is 0.5"),
    ):
        with monkeypatch.context() as patch:
            patch.setenv(f"MLTEAM_{name}", value)
            result = leaky.improve()
        assert result.exit_code == 1
        assert change in " ".join(result.output.split())
    assert len(leaky.claude.requests) == asked and leaky.stub.trained == []


@pytest.mark.parametrize("begun_before", [True, False])
def test_only_a_new_campaign_asks_for_a_new_method_after_a_failed_build(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, begun_before: bool
) -> None:
    monkeypatch.setenv("MLTEAM_MAX_PROPOSALS", "3")
    monkeypatch.setenv("MLTEAM_NO_PROGRESS_LIMIT", "3")
    monkeypatch.setenv("MLTEAM_BUILD_REPAIRS", "0")
    bench.claude.script(
        "propose", proposed(drop("z"), drop("x")), *[proposed(other("a"), other("b"))] * 2
    )
    last = picks("P5" if begun_before else None)
    bench.claude.script("lead", picks("P1"), picks("P3"), last)
    bench.claude.script("engineer", code('raise ValueError("no")'))
    chosen = loop._chosen

    def then(*args: Any) -> dict[str, Any]:
        return {n: v for n, v in chosen(*args).items() if n != "failed_builds"}

    with monkeypatch.context() as patch:
        if begun_before:
            patch.setattr(loop, "_chosen", then)
        assert bench.improve().exit_code == 1  # It waits for an answer.
    request = bench.query("SELECT id FROM decisions ORDER BY id")[0]["id"]
    assert mlteam("approve", bench.key, "--request", str(request)).exit_code == 0
    result = bench.improve()
    assert result.exit_code == 0, result.output

    assert bench.outcomes()[:2] == ["rejected", "implementation_failed"]
    [begun] = bench.notes("begin")
    assert ("failed_builds" in begun["details"]["criteria"]) != begun_before
    again = bench.query("SELECT repeats_id FROM proposals WHERE number = 5")[0]
    assert (again["repeats_id"] is None) == begun_before
    told = bench.prompts("propose")
    assert all(("so you may propose it again" in text) == begun_before for text in told)
    assert all(("- retry: null unless" in text) != begun_before for text in told)


@pytest.fixture
def started_before_135(monkeypatch: pytest.MonkeyPatch) -> None:
    """Campaigns start with the state that they had then: criteria with every limit, and no word on
    which of them the user had set.
    """
    build = loop._build

    def old(team: loop.Team, saver: Any) -> Any:
        built = build(team, saver)
        invoke = built.invoke

        def started(start: dict[str, Any] | None, *args: Any, **options: Any) -> Any:
            if start is not None:
                criteria = team.resolved.model_dump(mode="json", include=set(loop._FIXED))
                criteria["seeds"] = list(team.judge.seeds)
                start = {"criteria": criteria, "round": 0, "turn": 0}
            return invoke(start, *args, **options)

        built.invoke = started
        return built

    monkeypatch.setattr(loop, "_build", old)


def test_campaign_paused_in_the_audit_before_135_gets_the_clean_limits(
    started_before_135: None, leaky: Bench
) -> None:
    result = leaky.improve()
    assert result.exit_code == 0, result.output
    the_limits_are_those_of_the_clean_champion(leaky)


def test_campaign_paused_in_the_audit_before_135_with_too_few_seeds_can_go_on(
    started_before_135: None, leaky: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_THRESHOLD_MIN_SEEDS", "5")
    refused = leaky.improve()
    assert refused.exit_code == 1 and "MLTEAM_MIN_GAIN" in refused.output
    monkeypatch.setenv("MLTEAM_MIN_GAIN", "0.02")
    monkeypatch.setenv("MLTEAM_GUARD_HARD_LIMITS", "accuracy=0.04")
    result = leaky.improve()
    assert result.exit_code == 0, result.output
    assert limits(leaky) == (0.02, {"accuracy": 0.04})


def paused_in_round_1(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> float:
    """Begun with the measured limits, which the dataset has lost since. Returns its min_gain."""
    for name in ("MIN_GAIN", "GUARD_HARD_LIMITS"):
        monkeypatch.setenv(f"MLTEAM_{name}", "")
    bench.claude.script("propose", proposed(drop("z"), drop("x")))
    assert bench.improve().exit_code == 1
    with bench.db.begin() as connection:
        connection.execute(text("UPDATE dataset_thresholds SET value = 9"))
    # Nor would it be measured from so few seeds any more.
    monkeypatch.setenv("MLTEAM_THRESHOLD_MIN_SEEDS", "5")
    request = bench.query("SELECT id FROM decisions ORDER BY id")[0]["id"]
    assert mlteam("approve", bench.key, "--request", str(request)).exit_code == 0
    return limits(bench)[0]


def test_begun_campaign_keeps_its_criteria(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    min_gain = paused_in_round_1(bench, monkeypatch)
    assert min_gain < 1
    result = bench.improve()
    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["rejected"]
    assert limits(bench)[0] == min_gain
    [case] = bench.prompts("critique")
    assert f'\\"min_gain\\": {min_gain}' in case


def test_campaign_begun_before_135_keeps_its_criteria(
    started_before_135: None, bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    min_gain = paused_in_round_1(bench, monkeypatch)
    for name, value in (("MIN_GAIN", "9"), ("GUARD_HARD_LIMITS", "accuracy=9"), ("GUARD_T", "1")):
        with monkeypatch.context() as patch:
            patch.setenv(f"MLTEAM_{name}", value)
            refused = bench.improve()
        assert refused.exit_code == 1 and f"MLTEAM_{name} was" in refused.output
    result = bench.improve()
    assert result.exit_code == 0, result.output
    [case] = bench.prompts("critique")
    assert f'\\"min_gain\\": {min_gain}' in case


@pytest.fixture
def five_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "FROZEN", 5)


def test_more_seeds_replace_fewer(
    five_frozen: None, bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert {(row["seeds"], row["experiment_id"]) for row in stored(bench)} == {
        (2, experiment(bench, 1))
    }
    monkeypatch.setenv("MLTEAM_CV_SEEDS", "5")
    assert second_run(bench).exit_code == 0
    assert {(row["seeds"], row["experiment_id"]) for row in stored(bench)} == {
        (5, experiment(bench, 1))
    }

    with Session(bench.db) as session:
        first, second = session.scalars(select(Experiment).order_by(Experiment.created_at))

        def after(champion: Experiment, seeds: int, least: int = 2) -> tuple[UUID, int]:
            noise = {"log_loss": Noise(0.5, 0.1, 0.01, ROWS, seeds)}
            keep(session, champion, noise, NoiseRule(min_seeds=least))
            row = session.get_one(
                DatasetThreshold, (first.data_hash, "log_loss"), populate_existing=True
            )
            return row.experiment_id, row.seeds

        for seeds in (2, 5):  # Fewer, and as many.
            assert after(first, seeds) == (second.id, 5)
        assert after(first, 6, least=7) == (second.id, 5)  # Too few.
        assert after(first, 6) == (first.id, 6)
        # One that lost its leaks always replaces, and no baseline does it to that one...
        second.parent_id = first.id
        session.flush()
        assert after(second, 3) == (second.id, 3)
        assert after(first, 9) == (second.id, 3)
        # ...unless it is of too few seeds to be used at all.
        assert after(first, 9, least=5) == (first.id, 9)


def test_too_few_seeds_are_refused_before_a_model_is_asked(
    five_frozen: None, bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_THRESHOLD_MIN_SEEDS", "5")
    monkeypatch.setenv("MLTEAM_MIN_GAIN", "")
    result = bench.improve()  # What 2 seeds set for the dataset is there, and is not used.
    assert result.exit_code == 1
    assert "MLTEAM_CV_SEEDS=5" in result.output and "MLTEAM_MIN_GAIN" in result.output
    assert bench.claude.requests == [] and bench.stub.trained == []
    assert "min_gain, log loss: not set" in mlteam("status", bench.key).output

    # mlteam run says so before it trains.
    warned = second_run(bench)
    assert warned.exit_code == 0, warned.output
    before, _ = warned.output.split("Cross-validating:")
    assert "Warning: mlteam improve needs" in before and "MLTEAM_CV_SEEDS=5" in before

    # With both set by hand it can start.
    monkeypatch.setenv("MLTEAM_MIN_GAIN", "0.01")
    assert bench.improve().exit_code == 0


def test_counters_come_from_postgres(bench: Bench) -> None:
    def now() -> policy.Campaign:
        with Session(bench.db) as session:
            run_id = session.scalars(select(Run.id)).one()
            return loop.counters(session, run_id, 1, caps, FOLDS, (0,))

    caps = Caps(Decimal(10), Decimal(150))
    before = now()
    assert (before.evaluated, before.rounds_without_progress) == (0, 0)
    assert bench.improve().exit_code == 0
    after = now()
    assert (after.evaluated, after.rounds_without_progress) == (1, 1)
    # An idea of free text has no fingerprint: a near-repeat is refused when it is recorded.
    assert after.judged == frozenset()


# The gate of phase 2 (#105): from the baseline to the sealed test set, by way of a repair, a
# rejection, a pause, a stop and a second champion's round.


@pytest.mark.parametrize("bench", [(5, 0.65)], indirect=True, ids=["5 folds"])
def test_gate_campaign_from_the_baseline_to_the_sealed_test_set(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    folds = 5
    monkeypatch.setenv("MLTEAM_MAX_PROPOSALS", "3")
    monkeypatch.setenv("MLTEAM_NO_PROGRESS_LIMIT", "5")
    ideas = [proposed(other(f"{turn}a"), other(f"{turn}b")) for turn in range(1, 5)]
    for reply in ideas:
        reply.input_tokens = 1000
    bench.claude.script("propose", *ideas)
    bench.claude.script("lead", *(picks(name) for name in ("P1", "P3", "P5", "P7")))
    broken = code('raise ValueError("no such column")')
    bench.claude.script("engineer", broken, WORSE, BETTER, BETTER, WORSE)

    # Round 1: code that needs a repair, and then does not help. Round 2: the sandbox vanishes, so
    # the campaign pauses.
    bench.stub.fault = lambda job: GONE if job.output.name.startswith("build-x3") else None
    paused = bench.improve()
    assert paused.exit_code == 1, paused.output
    assert "Paused:" in paused.output and "a fault of the infrastructure" in paused.output
    assert bench.outcomes() == ["rejected", "infrastructure_failed"]
    tries = [note["details"].get("try") for note in bench.notes("build") if note["details"]]
    assert tries.count(1) == 1 and tries.count(2) == 1
    assert "after 1 repair" in " ".join(note["summary"] for note in bench.notes("build"))
    assert bench.champions() == 1

    # Round 3: a better idea. The command is stopped in the middle of the second seed.
    status = StubWorker.status

    def stopped(self: StubWorker, job_id: str) -> JobStatus:
        if self.trained[-1].startswith("cv-x4-f2-s1"):
            raise KeyboardInterrupt
        return status(self, job_id)

    bench.stub.fault = lambda job: None
    with monkeypatch.context() as patch:
        patch.setattr(StubWorker, "status", stopped)
        assert bench.improve().exit_code == 130
    assert bench.champions() == 1
    asked = bench.claude.nodes()

    # It goes on with that fold, and round 4 builds on the new champion.
    ended = bench.improve()
    assert ended.exit_code == 0, ended.output
    assert "The campaign has ended: evaluated all 3 proposals" in ended.output
    assert bench.claude.nodes()[len(asked) :] == [
        "critique", "diagnose", "manifest", "propose", "lead", "engineer", "diff_check",
        "critique", "reflect",
    ]  # fmt: skip
    assert bench.outcomes() == ["rejected", "infrastructure_failed", "accepted", "rejected"]
    rows = bench.query("SELECT * FROM experiments ORDER BY number")
    baseline, champion = rows[0]["id"], rows[3]["id"]
    assert [row["parent_id"] for row in rows[1:]] == [baseline, baseline, baseline, champion]
    assert bench.champions() == 2
    assert [note["experiment_id"] for note in bench.notes("diagnose")] == [baseline, champion]

    # No fit that counts was done twice: one seed for what did not gain, both for what did.
    counted = bench.query(
        "SELECT e.number, j.seed, count(*) AS fits FROM results r "
        "JOIN logical_jobs j ON j.id = r.logical_job_id "
        "JOIN experiments e ON e.id = j.experiment_id "
        "WHERE j.split = 'cv' AND r.authoritative GROUP BY 1, 2 ORDER BY 1, 2"
    )
    assert [(row["number"], row["seed"], row["fits"]) for row in counted] == [
        (1, 0, folds), (1, 1, folds), (2, 0, folds), (4, 0, folds), (4, 1, folds), (5, 0, folds),
    ]  # fmt: skip
    again = [name for name in bench.stub.trained if name.startswith("cv-x4-f2-s1")]
    assert len([name for name in bench.stub.trained if name.startswith("cv-x4")]) == (
        2 * folds + len(again) - 1
    )
    steps = [row["name"] for row in bench.query("SELECT name FROM steps ORDER BY started_at")]
    assert steps.count("decide") == 3 and steps.count("build") == 4
    # Every call was charged, once.
    [cost] = bench.query(
        "SELECT r.cost_usd, sum(c.cost_usd) AS calls FROM runs r "
        "JOIN llm_calls c ON c.run_id = r.id GROUP BY r.id"
    )
    assert cost["cost_usd"] == cost["calls"] > 0

    # The champion is trained on every development row, and scored once the user says so.
    assert "needs your approval to open the sealed test set" in bench.final_test().output
    assert bench.query("SELECT 1 FROM scores WHERE split = 'test'") == []
    assert mlteam("approve", bench.key).exit_code == 0
    scored = bench.final_test()
    assert scored.exit_code == 0, scored.output
    score = bench.tested()
    assert score["value"] == bench.right_on_the_test_set()
    [refit] = [name for name in bench.stub.trained if name.startswith("final")]
    assert bench.stub.fits[refit] == (ROWS - ROWS // 5, 0)
    assert "already scored" in bench.final_test().output
