"""Campaigns that explore: loose tries on one seed, and the strict rule for a nominated one.

Whole campaigns of ``mlteam improve`` on a retrieval run, with scripted models and a stand-in worker
(``test_neural_agents``).
"""

import json
from decimal import Decimal
from typing import Any
from uuid import uuid4

import anthropic
import openai
import pytest
from pydantic import ValidationError

from agentic_ml_team.exploring import Nomination, Try
from agentic_ml_team.lead import Exploration, NominatingReply, check_reply
from agentic_ml_team.neural_changes import NeuralConfig
from agentic_ml_team.policy import Campaign, Review
from agentic_ml_team.proposals import Parent
from fake_claude import Reply
from test_neural_agents import (
    BETTER,
    LONGER,
    MINED,
    SEEDS,
    WORSE,
    Lab,
    lab,  # noqa: F401
    proposed,
    reply,
)
from test_retrieval_cv import FOLDS, data, mlteam, query, worker  # noqa: F401

FRESH = tuple(range(SEEDS, 2 * SEEDS))
GOOD = reply(("train.py", f"WEIGHT = {BETTER}\n"))
BAD = reply(("train.py", f"WEIGHT = {WORSE}\n"))


def says(action: str, name: str | None) -> Reply:
    return Reply({"action": action, "proposal_id": name, "reason": "A reason of the lead"})


@pytest.fixture
def explorer(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> Lab:  # noqa: F811
    monkeypatch.delenv("MLTEAM_EXPLORE")  # It is the default.
    return lab


def seeds_of(lab: Lab, experiment: int) -> set[tuple[int, int]]:  # noqa: F811
    rows = query(
        lab.db,
        "SELECT j.seed, j.fold FROM logical_jobs j JOIN experiments e ON e.id = j.experiment_id "
        f"WHERE e.number = {experiment} AND j.split = 'cv' AND j.status = 'evaluated'",
    )
    return {(row["seed"], row["fold"]) for row in rows}


def rulings(lab: Lab) -> list[dict[str, Any]]:  # noqa: F811
    found = query(lab.db, "SELECT details FROM notebook_entries WHERE step = 'decide' ORDER BY id")
    return [row["details"] for row in found]


def champions(lab: Lab) -> int:  # noqa: F811
    return len(query(lab.db, "SELECT 1 FROM champions"))


@pytest.mark.slow
def test_a_try_becomes_champion_only_by_a_nomination_on_fresh_seeds(explorer: Lab) -> None:
    explorer.claude.script("lead", says("run", "P1"), says("nominate", "P1"))
    result = explorer.improve(MINED, LONGER, code=(GOOD,))

    assert result.exit_code == 0, result.output
    [candidate] = explorer.candidates()
    assert candidate["status"] == "accepted", result.output
    assert champions(explorer) == 2
    looked, ruled = rulings(explorer)
    assert (looked["decision"], looked["flag"], looked["seeds"]) == ("keep", "above", [0])
    assert looked["margin"] == 0.01  # The smallest gain, as nothing else was set.
    assert (ruled["decision"], ruled["policy"]) == ("accept", "statistical")
    # The seed that it was tried on is not in the ruling, and every fold was trained again.
    assert ruled["seeds"] == list(FRESH)
    assert seeds_of(explorer, 2) == {(s, f) for s in (0, *FRESH) for f in range(FOLDS)}
    assert len(explorer.worker.weights) == 1 + FOLDS * (1 + SEEDS)
    # The one proposal was used, and still the lead was asked about the try. The critic saw both.
    assert "so only a live try can still be nominated" in result.output
    assert explorer.claude.nodes()[-7:] == [
        "propose", "lead", "engineer", "diff_check", "critique", "lead", "critique",
    ]  # fmt: skip
    [begun] = query(explorer.db, "SELECT details FROM notebook_entries WHERE step = 'begin'")
    assert begun["details"]["criteria"]["explore"] is True
    assert begun["details"]["criteria"]["explore_margin"] == 0.01


@pytest.mark.slow
def test_the_lead_is_told_the_flag_and_what_a_nomination_costs(explorer: Lab) -> None:
    explorer.claude.script("lead", says("run", "P1"), says("stop", None))
    result = explorer.improve(MINED, LONGER, code=(GOOD,))

    # Above the bar, and still no champion without a nomination.
    assert [c["status"] for c in explorer.candidates()] == ["evaluated"], result.output
    assert champions(explorer) == 1
    assert "evaluated all 1 proposals, and no live try was nominated" in result.output
    asked = [body for node, body in explorer.claude.requests if node == "lead"]
    text = asked[-1]["messages"][0]["content"]
    text = text if isinstance(text, str) else text[0]["text"]
    facts, _ = json.JSONDecoder().raw_decode(text[text.index("{") :])
    [told] = facts["live_tries"]
    assert (told["id"], told["flag"]) == ("P1", "above")
    assert facts["allowed"] == []
    nomination = facts["exploration"]["nomination"]
    assert nomination["fits"] == FOLDS * SEEDS
    assert nomination["gpu_hours"] > nomination["gpu_hours_of_one_try"] > 0
    assert "Nominate sparingly" in text


@pytest.mark.slow
def test_a_clearly_worse_try_is_dropped_after_its_first_seed(explorer: Lab) -> None:
    result = explorer.improve(MINED, LONGER, code=(BAD,))

    assert [c["status"] for c in explorer.candidates()] == ["rejected"], result.output
    [looked] = rulings(explorer)
    assert (looked["decision"], looked["flag"]) == ("drop", "below")
    assert seeds_of(explorer, 2) == {(0, fold) for fold in range(FOLDS)}
    # Nothing is alive, so there is nothing to ask the lead.
    assert explorer.claude.nodes().count("lead") == 1


@pytest.mark.slow
def test_the_bar_is_a_setting_and_a_nomination_without_a_gain_is_rejected(
    explorer: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLTEAM_EXPLORE_MARGIN", "1")
    explorer.claude.script("lead", says("run", "P1"), says("nominate", "P1"))
    result = explorer.improve(MINED, LONGER, code=(BAD,))

    looked, ruled = rulings(explorer)
    assert (looked["decision"], looked["flag"]) == ("keep", "within"), result.output
    assert ruled["decision"] == "reject"
    assert [c["status"] for c in explorer.candidates()] == ["rejected"]
    assert champions(explorer) == 1


@pytest.mark.slow
def test_a_proposal_can_build_on_a_live_try(explorer: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLTEAM_MAX_PROPOSALS", "2")
    monkeypatch.setenv("MLTEAM_PROPOSE_MIN", "1")
    on_top = proposed(LONGER)
    on_top.content["proposals"][0]["builds_on"] = "P1"
    explorer.claude.script("propose", proposed(MINED), on_top)
    explorer.claude.script("engineer", GOOD)
    explorer.claude.script(
        "lead", says("run", "P1"), says("run", "P2"), says("nominate", "P2"), says("stop", None)
    )
    result = mlteam("improve", explorer.key, "--data", str(explorer.data))

    assert result.exit_code == 0, result.output
    first, second = explorer.candidates()
    assert (first["status"], second["status"]) == ("evaluated", "accepted"), result.output
    settings = json.loads(explorer.builds()[-1]["files"]["settings.json"])
    assert (settings["negatives"], settings["epochs"]) == ("bm25", 3)
    # It has the code of the try, and is compared with the champion.
    assert set(explorer.worker.weights) == {BETTER}
    assert second["parent_id"] == first["parent_id"]
    [record] = query(explorer.db, "SELECT base_id FROM proposals WHERE number = 2")
    assert record["base_id"] == first["id"]
    assert [one["decision"] for one in rulings(explorer)] == ["keep", "keep", "accept"]
    assert "It builds on an earlier candidate" in explorer.prompts()


@pytest.mark.slow
def test_a_nomination_goes_on_after_the_gpu_hours_ran_out(
    explorer: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    [used] = query(explorer.db, "SELECT sum(gpu_s) AS s FROM attempts")
    # Enough for the sample, the try and one fold of the nomination: a fit takes 60 s.
    cap_h = (float(used["s"]) + 60 * (1 + FOLDS + 1) - 20) / 3600
    monkeypatch.setenv("MLTEAM_GPU_CAP_H", str(cap_h))
    explorer.claude.script("lead", says("run", "P1"), says("nominate", "P1"))
    paused = explorer.improve(MINED, LONGER, code=(GOOD,))
    assert paused.exit_code == 1 and "GPU hours" in paused.output, paused.output
    assert champions(explorer) == 1

    monkeypatch.setenv("MLTEAM_GPU_CAP_H", "6")
    monkeypatch.setenv("MLTEAM_EXPLORE_MARGIN", "0.5")
    again = ("improve", explorer.key, "--data", str(explorer.data))
    refused = mlteam(*again)
    assert refused.exit_code == 1 and "MLTEAM_EXPLORE_MARGIN" in refused.output

    monkeypatch.delenv("MLTEAM_EXPLORE_MARGIN")
    result = mlteam(*again)
    assert result.exit_code == 0, result.output
    assert [c["status"] for c in explorer.candidates()] == ["accepted"]
    assert explorer.claude.nodes().count("lead") == 2


# What the lead may say. No database.

TRY = Try(
    id="P2",
    experiment_id=uuid4(),
    experiment=3,
    hypothesis="It helps",
    change={},
    builds_on=None,
    flag="above",
    reasons="",
    gains={},
    parent=Parent(uuid4(), None, NeuralConfig()),
)
NOTHING = Review((), ())


def nominating(cost: str = "0") -> Exploration:
    return Exploration([TRY], Nomination(25, Decimal(cost), 1.2, 0.2, 3.0), 0.0026, 1)


def test_both_providers_accept_the_schema() -> None:
    anthropic.transform_schema(NominatingReply)
    openai.pydantic_function_tool(NominatingReply)


def test_only_a_live_try_can_be_nominated() -> None:
    check = check_reply(NOTHING, [TRY])
    check(NominatingReply(action="nominate", proposal_id="P2", reason="r"))
    check(NominatingReply(action="stop", proposal_id=None, reason="r"))
    with pytest.raises(ValueError, match=r"P1 is not a live try\. To nominate, it must be one of"):
        check(NominatingReply(action="nominate", proposal_id="P1", reason="r"))
    with pytest.raises(ValueError, match="no proposal P2"):
        check(NominatingReply(action="run", proposal_id="P2", reason="r"))
    with pytest.raises(ValidationError, match="proposal_id"):
        NominatingReply(action="nominate", proposal_id=None, reason="r")


def test_a_nomination_needs_the_money_for_it() -> None:
    campaign = Campaign(remaining_usd=Decimal(1))
    assert nominating("1").affordable(campaign) == [TRY]
    assert not nominating("1.01").affordable(campaign)
    assert not nominating().affordable(Campaign(remaining_usd=Decimal(0)))
