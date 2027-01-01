"""Whole campaigns that learn from their dataset's notebook (#203), and a replay of the proposer.

The models are fakes and the worker is a stand-in, as in ``test_loop`` and ``test_neural_agents``.
"""

import json
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

import test_retrieval_cv
from agentic_ml_team.cli import app
from fake_claude import Reply, asked
from test_loop import (
    BETTER,
    WORSE,
    Bench,
    bench,  # noqa: F401
    drop,
    mlteam,
    other,
    proposed,
)
from test_neural_agents import BETTER as GOOD
from test_neural_agents import LONGER, MINED, Lab, lab, reply  # noqa: F401
from test_neural_agents import WORSE as BAD
from test_neural_agents import proposed as proposed_neural
from test_retrieval_cv import data, query, worker  # noqa: F401

pytestmark = pytest.mark.slow  # uses Postgres


# The diff check.


def flag(start: int, end: int, file: str = "train.py") -> Reply:
    why = "It changes the order of the rows."
    return Reply({"outside": [{"file": file, "start_line": start, "end_line": end, "reason": why}]})


def test_a_flagged_change_is_recorded_and_trains(bench: Bench) -> None:  # noqa: F811
    bench.claude.script("engineer", BETTER)
    # The first line of the file did not change, so the flag is cut to the one that did.
    bench.claude.script("diff_check", flag(1, 2))
    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["accepted"]
    [baseline, *_] = bench.query("SELECT id FROM experiments ORDER BY number")
    [found] = bench.notes("diff_check")
    assert found["kind"] == "result"
    assert found["details"] == {
        "against": str(baseline["id"]),
        "checked": True,
        "flagged": [
            {
                "file": "train.py",
                "start_line": 2,
                "end_line": 2,
                "reason": "It changes the order of the rows.",
            }
        ],
    }
    [step] = bench.query("SELECT started_at FROM steps WHERE name = 'score'")
    assert found["created_at"] < step["started_at"]
    assert "flagged 1 change outside the idea of P1" in result.output
    # The critic judges the code itself, and is not told.
    assert "It changes the order" not in bench.prompts("critique")[0]
    [told] = bench.prompts("engineer")
    assert "smallest" in told


@pytest.mark.parametrize(
    "bad", [Reply("not JSON"), flag(1, 1), flag(1, 9, "other.py")], ids=["invalid", "same", "file"]
)
def test_a_diff_check_that_fails_stops_nothing(bench: Bench, bad: Reply) -> None:  # noqa: F811
    bench.claude.script("engineer", BETTER)
    bench.claude.script("diff_check", bad)
    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert bench.outcomes() == ["accepted"]
    assert bench.claude.nodes().count("diff_check") == 1  # One call, and no second one.
    [found] = bench.notes("diff_check")
    assert (found["details"]["checked"], found["details"]["flagged"]) == (False, [])
    assert found["details"]["problem"]


# From one campaign to the next.


def second_campaign(bench: Bench) -> Bench:  # noqa: F811
    """The same bench with a new run on the same data and with the same baseline."""
    choice = {"preset": "medium_quality", "time_limit_s": 60, "drop_columns": [], "reason": "r"}
    bench.claude.script("baseline", Reply(choice))
    result = mlteam("run", "--data", str(bench.data), "--brief", "Predict survival", "--seed", "7")
    assert result.exit_code == 0, result.output
    [run] = [r for r in bench.query("SELECT * FROM runs") if str(r["id"]) != bench.run_id]
    bench.run_id, bench.key = str(run["id"]), run["run_key"]
    bench.claude.reset()
    return bench


STACK = "Stack a linear model on top"


def test_the_next_campaign_learns_from_the_last(bench: Bench) -> None:  # noqa: F811
    bench.claude.script("propose", proposed(other(STACK), other("Round the ages")))
    bench.claude.script("engineer", WORSE)
    said = {"cause": "idea", "why": "Stacking adds nothing here.", "evidence_ids": ["E1"]}
    bench.claude.script("reflect", Reply(said))
    assert bench.improve().exit_code == 0
    assert bench.outcomes() == ["rejected"]
    name = f"{bench.run_id[:8]}/P1"

    second_campaign(bench)
    bench.claude.script(
        "propose", proposed(other(STACK), other("Round the ages"), other("Hash the names"))
    )
    bench.claude.script("lead", Reply({"action": "run", "proposal_id": "P2", "reason": "r"}))
    bench.claude.script("engineer", BETTER)
    result = bench.improve()

    assert result.exit_code == 0, result.output
    assert f"repeats P1 of campaign {name[:8]}" in " ".join(result.output.split())
    for node in ("propose", "lead"):
        [prompt] = bench.prompts(node)
        for part in (name, STACK, "+    return []", "Status of the idea: refuted, cause idea",
                     "Guess, which may be wrong: Stacking adds nothing here."):  # fmt: skip
            assert part in prompt, (node, part)
    # The judge does not read the notebook (planning doc 9.2), and neither does the engineer.
    for node in ("critique", "engineer", "diff_check"):
        for prompt in bench.prompts(node):
            assert name not in prompt and STACK not in prompt and "Guess" not in prompt


def test_a_campaign_can_go_by_its_own_run(
    bench: Bench,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench.claude.script("propose", proposed(other(STACK)))
    monkeypatch.setenv("MLTEAM_PROPOSE_MIN", "1")
    bench.claude.script("engineer", WORSE)
    assert bench.improve().exit_code == 0

    second_campaign(bench)
    monkeypatch.setenv("MLTEAM_NOTEBOOK_SCOPE", "run")
    bench.claude.script("propose", proposed(other(STACK)))
    bench.claude.script("engineer", WORSE)
    assert bench.improve().exit_code == 0

    the_old_rules_held(bench)
    assert all(STACK not in prompt for prompt in bench.prompts("diagnose"))


def the_old_rules_held(bench: Bench) -> None:  # noqa: F811
    assert not {"diff_check", "reflect"} & set(bench.claude.nodes())
    assert all("The notebook of this dataset" not in p for p in bench.prompts("propose"))
    own = f"e.run_id = '{bench.run_id}'"
    steps = bench.query(
        "SELECT DISTINCT n.step FROM notebook_entries n JOIN experiments e "
        f"ON e.id = n.experiment_id WHERE {own}"
    )
    assert not {"diff_check", "reflect", "duplicate_check", "prediction"} & {
        row["step"] for row in steps
    }


def test_a_begun_campaign_keeps_its_scope(
    bench: Bench,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench.claude.script("propose", proposed(drop("z"), drop("x")))
    assert bench.improve().exit_code == 1  # It waits for an approval.

    monkeypatch.setenv("MLTEAM_NOTEBOOK_SCOPE", "run")
    refused = bench.improve()

    assert refused.exit_code == 1 and "MLTEAM_NOTEBOOK_SCOPE was" in refused.output


# Embedding models: slices and predictions.


@pytest.fixture
def long_and_short(monkeypatch: pytest.MonkeyPatch) -> None:
    """A third of the queries get more words, so that there are slices by length."""
    write = test_retrieval_cv.write_dataset

    def longer(folder: Path) -> Path:
        write(folder)
        table = pq.read_table(folder / "queries.parquet")
        texts = [
            f"{text} Please say it in full" if n % 3 == 0 else text
            for n, text in enumerate(table["text"].to_pylist())
        ]
        at = table.column_names.index("text")
        pq.write_table(table.set_column(at, "text", [texts]), folder / "queries.parquet")
        return folder

    monkeypatch.setattr(test_retrieval_cv, "write_dataset", longer)


@pytest.fixture
def campaign(long_and_short: None, request: pytest.FixtureRequest) -> Lab:
    made: Lab = request.getfixturevalue("lab")
    return made


def predicting(direction: str, *changes: dict[str, Any]) -> Reply:
    made = proposed_neural(*changes)
    for one in made.content["proposals"]:
        one |= {"slice": "long_queries", "direction": direction, "cites": ["R1", "long_queries"]}
    return made


def improve(lab: Lab, direction: str, weight: float) -> None:  # noqa: F811
    lab.claude.script("propose", predicting(direction, MINED, LONGER))
    lab.claude.script("engineer", reply(("train.py", f"WEIGHT = {weight}\n")))
    result = mlteam("improve", lab.key, "--data", str(lab.data))
    assert result.exit_code == 0, result.output


def entries(lab: Lab, step: str) -> list[dict[str, Any]]:  # noqa: F811
    return query(
        lab.db,
        "SELECT e.number, n.kind::text, n.summary, n.details FROM notebook_entries n "
        f"JOIN experiments e ON e.id = n.experiment_id WHERE n.step = '{step}' ORDER BY n.id",
    )


def test_a_prediction_is_recorded_and_then_checked(campaign: Lab) -> None:
    improve(campaign, "up", GOOD)

    first, second, checked = entries(campaign, "prediction")
    assert (first["number"], first["kind"]) == (1, "hypothesis")
    assert first["details"] == {
        "proposal": "P1", "slice": "long_queries", "direction": "up",
        "cites": ["R1", "long_queries"],
    }  # fmt: skip
    assert second["details"]["proposal"] == "P2"
    assert (checked["number"], checked["kind"]) == (2, "result")
    change = checked["details"].pop("change")
    assert change > 0.01
    assert checked["details"] == {
        "proposal": "P1", "slice": "long_queries", "direction": "up", "held": True,
    }  # fmt: skip
    [judged] = entries(campaign, "reflect")
    assert judged["details"]["idea_status"] == "supported"

    [body] = [body for node, body in campaign.claude.requests if node == "propose"]
    prompt = asked(body)
    for part in ("Recipe card", "- R1: ", '"name": "long_queries"', '"queries": 34',
                 "The rank of a single passage is not stored"):  # fmt: skip
        assert part in prompt, part
    told = campaign.prompts()
    assert not re.search(r"(train|dev|test)\d+", told)
    assert "Please say it in full" not in told
    assert not re.search(r"\b(bonds|gold|wine|chess) (or|and) ", told)


def test_a_loss_gets_its_cause_from_evidence_by_slice(campaign: Lab) -> None:
    improve(campaign, "up", BAD)

    *_, checked = entries(campaign, "prediction")
    assert checked["details"]["held"] is False and checked["details"]["change"] < 0
    [judged] = entries(campaign, "reflect")
    assert judged["kind"] == "hypothesis"
    assert set(judged["details"]) == {
        "guess", "written_by_run", "cause", "idea_status", "evidence",
    }  # fmt: skip
    [prompt] = [asked(body) for node, body in campaign.claude.requests if node == "reflect"]
    assert "The change on each slice of the queries: " in prompt and "long_queries nDCG" in prompt
    # It comes after the critic, who sees none of it.
    assert campaign.claude.nodes()[-2:] == ["critique", "reflect"]


# The replay.


def everything(lab: Lab) -> dict[str, int]:  # noqa: F811
    tables = query(
        lab.db,
        "SELECT relname FROM pg_stat_user_tables WHERE schemaname = 'public' ORDER BY relname",
    )
    return {
        row["relname"]: query(lab.db, f"SELECT count(*) AS n FROM {row['relname']}")[0]["n"]
        for row in tables
    }


def replay(lab: Lab, *extra: str, says: str = "") -> Any:  # noqa: F811
    arguments = ["replay-proposer", lab.key, "--data", str(lab.data), *extra]
    return CliRunner().invoke(app, arguments, input=says)


def test_a_replay_compares_what_the_proposer_does_with_more_context(
    campaign: Lab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    improve(campaign, "up", BAD)
    monkeypatch.setenv("MLTEAM_REPLAY_IDEAS", "2")
    before, jobs = everything(campaign), len(campaign.worker.jobs)
    campaign.claude.reset()

    declined = replay(campaign, says="n\n")
    assert declined.exit_code == 1 and "No model was asked" in declined.output
    assert "4 calls to claude-sonnet-5-5: about $" in declined.output
    assert "at most $" in declined.output and campaign.claude.requests == []

    other_loss = {"type": "loss", "loss": "contrastive", "temperature": 0.05, "margin": None}
    campaign.claude.script("propose", *[proposed_neural(MINED, other_loss)] * 4)
    result = replay(campaign, "--yes")

    assert result.exit_code == 0, result.output
    assert campaign.claude.nodes() == ["propose"] * 4
    facts, card, slices, causes = (asked(body) for _, body in campaign.claude.requests)
    for prompt, has in (
        (facts, (False, False, False)),
        (card, (True, False, False)),
        (slices, (True, True, False)),
        (causes, (True, True, True)),
    ):
        parts = ("Recipe card", '"name": "long_queries"', "Status of the idea: ")
        assert tuple(part in prompt for part in parts) == has
        assert not re.search(r"(train|dev|test)\d+", prompt)
    # Nothing was trained or recorded.
    assert everything(campaign) == before and len(campaign.worker.jobs) == jobs

    [path] = (tmp_path / "runs" / "replays").iterdir()
    written = json.loads(path.read_text(encoding="utf-8"))
    assert [one["variant"] for one in written["batches"]] == [
        "digest",
        "digest + recipe card",
        "digest + recipe card + slices",
        "digest + recipe card + slices + causes",
    ]
    for one in written["batches"]:
        assert (one["duplicates"], one["refused"]) == (1, 1)
        assert one["ideas"][0]["close_to"][0].endswith("/P1") and not one["ideas"][1]["close_to"]
    assert [one["cite_recipe"] for one in written["batches"]] == [0, 2, 2, 2]
    assert [one["cite_try"] for one in written["batches"]] == [2, 0, 0, 0]


def test_a_replay_stops_at_its_own_limit(campaign: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    improve(campaign, "up", BAD)
    campaign.claude.reset()
    monkeypatch.setenv("MLTEAM_REPLAY_IDEAS", "2")
    monkeypatch.setenv("MLTEAM_REPLAY_CAP_USD", "1")
    costly = proposed_neural(MINED, LONGER)
    costly.input_tokens = 450_000  # Nearly all of it.
    campaign.claude.script("propose", costly)
    spent = query(campaign.db, "SELECT cost_usd FROM runs")

    result = replay(campaign, "--yes")

    assert result.exit_code == 0, result.output
    assert campaign.claude.nodes() == ["propose"]
    assert "Stopped before digest + recipe card: " in result.output
    # It is on no run's books.
    assert query(campaign.db, "SELECT cost_usd FROM runs") == spent
