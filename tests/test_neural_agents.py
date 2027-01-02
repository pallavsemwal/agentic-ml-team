"""``mlteam improve`` on a retrieval run: proposals become encoder packages, and the gate rules.

The models' replies are scripted and the worker is a stand-in, so nothing here has Docker or a GPU.
A candidate's ``train.py`` is one line that says how good its model is.
"""

import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session
from typer.testing import Result

import test_retrieval_cv
from agentic_ml_team import encoding_setup, neural, proposals, proposer
from agentic_ml_team import worker as workers
from agentic_ml_team.worker import Job, JobState, JobStatus
from fake_claude import FakeClaude, Reply
from test_retrieval_cv import Jobs, data, mlteam, query, run, worker  # noqa: F401

pytestmark = pytest.mark.slow  # uses Postgres

SEEDS = 2
# How much a model minds the first word of a text, which is what its answers are about.
BASELINE, BETTER, WORSE = 0.0, 5.0, -0.9


class Trainer(Jobs):
    """Plays the candidates' code: ``WEIGHT = 5.0`` in train.py, or an error in either script."""

    def __init__(self) -> None:
        super().__init__()
        self.logs_of: dict[str, str] = {}
        self.weights: list[float] = []

    def submit(self, job: Job) -> str:
        name = super().submit(job)
        if name in self.logs_of:
            self.ended[name] = JobStatus(JobState.FAILED, "exited with code 1", 60)
        return name

    def train(self, job: Job) -> None:
        assert job.package is not None
        code = (job.package / "train.py").read_text(encoding="utf-8")
        if "raise" in code:
            asked = pq.read_table(job.data / "queries.parquet").to_pylist()[0]
            self.logs_of[job.name] = (
                f"seen {asked['text']}\nTraceback (most recent call last):\n"
                f'  File "/package/train.py", line 1, in <module>\n    {code.splitlines()[0]}\n'
                f"ValueError: too long: {asked['text']}\n"
            )
            return
        super().train(job)
        found = re.search(r"^WEIGHT = (\S+)$", code, re.MULTILINE)
        weight = BASELINE if found is None else float(found[1])
        self.weights.append(weight)
        (job.output / "package" / "model.json").write_text(json.dumps(weight))

    def encode(self, job: Job) -> None:
        super().encode(job)
        if self.short and job.package is not None:
            path = job.output / "vectors.parquet"
            pq.write_table(pq.read_table(path).slice(1), path)

    # Whether trained packages leave out a vector.
    short = False

    def logs(self, job_id: str) -> str | None:
        return self.logs_of.get(job_id, "")


# What code must read if it mines negatives.
READS = 'USED = [settings["negatives"], settings["negatives_per_query"]]\n'


def reply(*files: tuple[str, str], reads: str = READS) -> Reply:
    written = [{"name": name, "content": content + reads} for name, content in files]
    said = {"summary": "Mines negatives", "reason": "It is short", "missing": None}
    return Reply(said | {"files": written})


def proposed(*changes: dict[str, Any]) -> Reply:
    return Reply(
        {
            "proposals": [
                {
                    "hypothesis": f"Idea {number}",
                    "change": change,
                    "competing_explanation": "The gain may be luck.",
                    "explanation_kind": "luck",
                    "disproof": "No gain.",
                    "finding_ids": ["F1"],
                    "reason": "Other ideas cost more.",
                }
                for number, change in enumerate(changes, 1)
            ]
        }
    )


MINED = {"type": "negatives", "source": "bm25", "per_query": 4}
LONGER = {"type": "epochs", "epochs": 3}


class Lab:
    """A retrieval run with a champion."""

    def __init__(self, db: Engine, stand_in: Trainer, claude: FakeClaude, folder: Path) -> None:
        self.db, self.worker, self.claude, self.data = db, stand_in, claude, folder
        result = run(folder)
        assert result.exit_code == 0, result.output
        [record] = query(db, "SELECT * FROM runs")
        self.key = record["run_key"]
        assert claude.requests == []  # The baseline has no agents.
        stand_in.jobs.clear()
        stand_in.inputs.clear()
        stand_in.weights.clear()

    def improve(self, *changes: dict[str, Any], code: tuple[Reply, ...] = ()) -> Result:
        self.claude.script("propose", proposed(*changes))
        self.claude.script("engineer", *code)
        return mlteam("improve", self.key, "--data", str(self.data))

    def candidates(self) -> list[dict[str, Any]]:
        return query(self.db, "SELECT * FROM experiments WHERE number > 1 ORDER BY number")

    def builds(self) -> list[dict[str, Any]]:
        return query(
            self.db,
            "SELECT b.* FROM builds b JOIN attempts a ON a.id = b.attempt_id ORDER BY a.number",
        )

    def prompts(self) -> str:
        """All that any agent was told."""
        return json.dumps([body["messages"] for _, body in self.claude.requests])


@pytest.fixture
def lab(
    request: pytest.FixtureRequest,
    db: Engine,
    claude: FakeClaude,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Lab:
    monkeypatch.setattr(test_retrieval_cv, "Jobs", Trainer)
    monkeypatch.setattr(test_retrieval_cv, "SIZES", {"train": 70, "dev": 30, "test": 10})
    monkeypatch.setattr(workers, "docker_problem", lambda: None)
    settings = {
        "PRIMARY_METRIC": "ndcg_at_10", "GUARD_METRICS": "recall_at_100", "MIN_GAIN": "0.01",
        "GUARD_HARD_LIMITS": "recall_at_100=0.05", "MAX_PROPOSALS": "1", "NO_PROGRESS_LIMIT": "1",
        # The rule on every proposal. ``test_exploring`` has the campaigns that explore.
        "EXPLORE": "false",
        "BUILD_REPAIRS": "1", "RUN_CAP_USD": "10", "MONTH_CAP_USD": "150", "BUILD_ROWS": "20",
        **{
            f"{node}_MODEL": "claude-sonnet-5-5"
            for node in ("DETECT", "BASELINE", "DIAGNOSE", "PROPOSE", "LEAD", "ENGINEER",
                         "CRITIQUE")
        },
    }  # fmt: skip
    for name, value in settings.items():
        monkeypatch.setenv(f"MLTEAM_{name}", value)
    stand_in = request.getfixturevalue("worker")
    folder = request.getfixturevalue("data")
    monkeypatch.setenv("MLTEAM_CV_SEEDS", str(SEEDS))
    return Lab(db, stand_in, claude, folder)


def test_a_proposal_becomes_a_package_that_passes_and_the_champion(lab: Lab) -> None:
    result = lab.improve(MINED, LONGER, code=(reply(("train.py", f"WEIGHT = {BETTER}\n")),))

    assert result.exit_code == 0, result.output
    [candidate] = lab.candidates()
    assert candidate["status"] == "accepted", result.output
    [build] = lab.builds()
    assert build["problem"] is None and build["package"] == candidate["package"]
    assert set(build["files"]) == {"train.py", "encode.py", "settings.json"}
    settings = json.loads(build["files"]["settings.json"])
    assert (settings["negatives"], settings["negatives_per_query"]) == ("bm25", 4)
    assert "seed" not in settings
    # One try on the sample, then each fold and seed. An encoding with its model follows each.
    assert lab.worker.weights == [BETTER] * (1 + test_retrieval_cv.FOLDS * SEEDS)
    assert len(lab.worker.encodings) == 1 + test_retrieval_cv.FOLDS * SEEDS
    assert all(job.gpu for job in lab.worker.jobs)
    assert "Champion 2 of this run is experiment 2" in result.output
    # There is no table to audit.
    assert "audit" not in lab.claude.nodes()
    assert lab.claude.nodes()[-5:] == ["propose", "lead", "engineer", "diff_check", "critique"]


def test_the_sample_has_the_gpu_time_of_both_its_jobs_counted(lab: Lab) -> None:
    lab.improve(MINED, LONGER, code=(reply(("train.py", f"WEIGHT = {BETTER}\n")),))

    [own] = query(
        lab.db,
        "SELECT a.gpu_s FROM attempts a JOIN builds b ON b.attempt_id = a.id",
    )
    assert own["gpu_s"] > 60  # The stand-in's training takes 60 s, and encoding a moment.


def test_no_agent_is_told_a_text_or_an_id_of_the_data(lab: Lab) -> None:
    lab.improve(
        MINED, LONGER,
        code=(reply(("train.py", "raise ValueError(text)\n")),
              reply(("train.py", f"WEIGHT = {BETTER}\n"))),
    )  # fmt: skip

    told = lab.prompts()
    assert "ValueError: too long: " in told and "<hidden>" in told
    assert "train.py, line 1" in told
    # Texts are like "train7: tea or gold?", and passages like "gold and wine".
    assert not re.search(r"(train|dev|test)\d+", told)
    assert not re.search(r"\b(bonds|gold|wine|chess) (or|and) ", told)
    [candidate] = lab.candidates()
    assert candidate["status"] == "accepted"
    assert [bool(build["problem"]) for build in lab.builds()] == [True, False]


def refusals(lab: Lab) -> str:
    """What the engineer was told of its replies that were not accepted."""
    return json.dumps([b["messages"] for node, b in lab.claude.requests if node == "engineer"])


@pytest.mark.parametrize(
    ("bad", "why"),
    [
        (reply(("encode.py", "MAX_TOKENS = 256\n")), "files may not have encode.py"),
        (reply(("train.py", f"WEIGHT = {BETTER}\n"), reads=""), "never reads negatives and"),
    ],
)
def test_a_try_with_its_own_scoring_or_without_its_idea_never_trains(
    lab: Lab, bad: Reply, why: str
) -> None:
    result = lab.improve(MINED, LONGER, code=(bad,) * 3)

    [candidate] = lab.candidates()
    assert candidate["status"] == "implementation_failed", result.output
    assert why in candidate["status_reason"] and why in refusals(lab)
    assert lab.worker.jobs == [] and lab.builds() == []
    assert len(query(lab.db, "SELECT 1 FROM champions")) == 1


def test_the_engineer_sees_the_settings_that_its_code_gets(lab: Lab) -> None:
    """The champion's file has none of the names that the code must read."""
    lab.improve(MINED, LONGER, code=(reply(("train.py", f"WEIGHT = {BETTER}\n")),))

    [body] = [body for node, body in lab.claude.requests if node == "engineer"]
    text = body["messages"][0]["content"]
    text = text if isinstance(text, str) else text[0]["text"]
    facts, _ = json.JSONDecoder().raw_decode(text[text.index("The facts:\n") + 11 :])
    [build] = lab.builds()
    assert facts["settings_json"] == json.loads(build["files"]["settings.json"])
    assert facts["settings_json"]["negatives"] == "bm25"


def test_every_try_is_encoded_by_mlteams_own_script(lab: Lab) -> None:
    lab.improve(MINED, LONGER, code=(reply(("train.py", f"WEIGHT = {BETTER}\n")),))

    [build] = lab.builds()
    assert build["files"]["encode.py"] == (neural.BASELINE / "encode.py").read_text("utf-8")


@pytest.mark.parametrize("on_sample", [True, False])
def test_a_model_with_its_own_pooling_is_never_scored(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, on_sample: bool
) -> None:
    """Found on the sample, or only on the folds, where the code could do something else."""
    name = "1_Pooling/config.json"
    cls, mean = (json.dumps({"pooling_mode": mode}).encode() for mode in ("cls", "mean"))
    monkeypatch.setattr(encoding_setup, "EXPECTED", {name: encoding_setup.digest(name, cls)})

    def pool(output: Path) -> None:
        (output / "package" / "1_Pooling").mkdir()
        other = on_sample or "build-" not in output.name
        (output / "package" / name).write_bytes(mean if other else cls)

    lab.worker.leave = pool
    code = tuple(reply(("train.py", f"WEIGHT = {BETTER + n}\n")) for n in range(2))
    result = lab.improve(MINED, LONGER, code=code)

    [candidate] = lab.candidates()
    assert candidate["status"] not in ("accepted", "rejected", "evaluated"), result.output
    assert "encoded differently from the baseline's" in candidate["status_reason"]
    # On the sample it goes back to the engineer once. On a fold, the first fit ends it.
    assert len(lab.worker.fits) == 2
    assert len(lab.worker.encodings) == (0 if on_sample else 1)
    assert lab.claude.nodes().count("engineer") == (2 if on_sample else 1)
    assert len(query(lab.db, "SELECT 1 FROM champions")) == 1


def test_new_numbers_need_no_engineer(lab: Lab) -> None:
    result = lab.improve(LONGER, MINED)

    assert result.exit_code == 0, result.output
    assert "engineer" not in lab.claude.nodes()
    [build] = lab.builds()
    assert json.loads(build["files"]["settings.json"])["epochs"] == 3
    before = query(lab.db, "SELECT config_hash FROM experiments ORDER BY number")
    assert before[0]["config_hash"] != before[1]["config_hash"]
    # The same model, so there is nothing to gain.
    assert [c["status"] for c in lab.candidates()] == ["rejected"]


def test_vectors_that_break_the_contract_go_back_and_then_it_is_untested(lab: Lab) -> None:
    lab.worker.short = True
    code = tuple(reply(("train.py", f"WEIGHT = {weight}\n")) for weight in (BETTER, BETTER + 1))
    result = lab.improve(MINED, LONGER, code=code)

    [candidate] = lab.candidates()
    assert candidate["status"] == "implementation_failed", result.output
    assert re.search(r"encoding failed: expected \d+ vectors, got \d+", candidate["status_reason"])
    assert lab.claude.nodes().count("engineer") == 2
    assert "encoding failed: expected" in lab.prompts()
    # It never got to a fold, and the champion stands.
    assert len(lab.worker.fits) == 2
    assert len(query(lab.db, "SELECT 1 FROM champions")) == 1


def test_a_worse_model_is_rejected(lab: Lab) -> None:
    lab.improve(MINED, LONGER, code=(reply(("train.py", f"WEIGHT = {WORSE}\n")),))

    assert [c["status"] for c in lab.candidates()] == ["rejected"]
    assert len(query(lab.db, "SELECT 1 FROM champions")) == 1


def test_an_idea_with_a_close_number_is_refused(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLTEAM_MAX_PROPOSALS", "2")
    monkeypatch.setenv("MLTEAM_NO_PROGRESS_LIMIT", "2")
    warmer = {"type": "loss", "loss": "contrastive", "temperature": 0.05, "margin": None}
    lab.claude.script("propose", proposed(warmer), proposed(warmer | {"temperature": 0.051}))
    monkeypatch.setenv("MLTEAM_PROPOSE_MIN", "1")
    result = mlteam("improve", lab.key, "--data", str(lab.data))

    assert "Refused: it repeats P1" in result.output, result.output


def test_the_settings_and_the_data_must_be_for_retrieval(
    lab: Lab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = tmp_path / "table.parquet"
    pq.write_table(pa.table({"x": [1]}), table)
    refused = mlteam("improve", lab.key, "--data", str(table))
    assert refused.exit_code == 1 and "folder of its retrieval dataset" in refused.output

    monkeypatch.setenv("MLTEAM_PRIMARY_METRIC", "log_loss")
    refused = mlteam("improve", lab.key, "--data", str(lab.data))
    assert refused.exit_code == 1 and "MLTEAM_PRIMARY_METRIC=ndcg_at_10" in refused.output
    assert lab.claude.requests == []


def test_diagnose_shows_groups_of_queries(lab: Lab) -> None:
    result = mlteam("diagnose", lab.key, "--data", str(lab.data))

    assert result.exit_code == 0, result.output
    assert "100 development queries, 2 seeds: nDCG@10" in result.output
    assert "The sealed test set was not used" in result.output
    assert not re.search(r"(train|dev|test)\d+", result.output)


def test_existing_training_behavior_needs_no_patch_or_job(lab: Lab) -> None:
    behavior = "Excludes other relevant passages from the negative pool."
    lab.claude.script(
        "manifest",
        Reply(
            {
                "behaviors": [
                    {
                        "file": "train.py",
                        "start_line": 82,
                        "end_line": 85,
                        "behavior": behavior,
                        "assumption": "The mapping contains training positives.",
                    }
                ]
            }
        ),
    )
    response = Reply(
        {
            "summary": "The loss already excludes these passages",
            "reason": "The mask removes their logits before cross entropy",
            "missing": None,
            "files": [],
            "already_implemented": 'scores = scores.masked_fill(also.to("cuda"), -math.inf)',
        }
    )
    change = {
        "type": "other",
        "description": (
            "For each training query, mask other passages marked relevant to it in the training "
            "fold from the in-batch contrastive denominator; keep its selected target unchanged."
        ),
    }
    lab.claude.script(
        "verify",
        Reply(
            {
                "complete_evidence": {
                    "file": "train.py",
                    "start_line": 82,
                    "end_line": 85,
                    "behavior": behavior,
                    "assumption": None,
                }
            }
        ),
    )
    result = lab.improve(change, LONGER, code=(response,))
    [candidate] = lab.candidates()
    assert candidate["status"] == "implementation_failed", result.output
    assert "already_implemented" in candidate["status_reason"]
    assert "mask removes their logits" in candidate["status_reason"]
    for node in ("propose", "lead"):
        [prompt] = [
            json.dumps(body["messages"]) for agent, body in lab.claude.requests if agent == node
        ]
        assert behavior in prompt and "train.py:82-85" in prompt
    assert lab.worker.jobs == [] and lab.builds() == []
    [check] = [
        json.dumps(body["messages"]) for node, body in lab.claude.requests if node == "verify"
    ]
    assert re.search(r"learning_rate\W+: [\d.e-]+", check)

    with Session(lab.db) as session, session.begin():
        run_id = candidate["run_id"]
        original = proposals.find(session, run_id, "P1")
        history = proposer._earlier(session, run_id)
        assert "already_implemented" in history[0]["outcome"]
        rephrased = {
            "type": "other",
            "description": (
                "For each training query, mask other training-fold marked relevant passages "
                "from its in-batch contrastive denominator; keep its selected target unchanged."
            ),
        }
        drafts = [
            proposals.NeuralDraft.model_validate(original.draft | {"change": idea})
            for idea in (rephrased, change)
        ]
        again = proposals.record(
            session,
            run_id,
            drafts,
            round=2,
            turn=1,
            rules=proposals.NeuralRules(frozenset({"F1"})),
            price=lambda _: Decimal(0),
            close_at=0.36,
            new_method=True,
        )
        assert [item.repeats for item in again] == ["P1", "P1"]
        assert proposals.refusals(session, run_id, 2).total == 2
