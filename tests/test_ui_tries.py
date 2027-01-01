"""One try in full, and a dataset's ideas, over made-up records in the format of #204: what was
made of a try stays apart from its facts, and what is not recorded is said to be so.
"""

from collections.abc import Iterable
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, text

import made_up
from agentic_ml_team.campaigns import Judged
from agentic_ml_team.engineer import diff
from agentic_ml_team.notebook import EntryKind
from agentic_ml_team.store import NotebookEntry
from agentic_ml_team.ui import code_view, judgements
from agentic_ml_team.ui.code_view import Flag, NotRecorded
from made_up import BASE, FINAL, NEW, OLD, uid
from ui_client import client, get, texts

BASELINE = str(uid("new baseline"))


def note(step: str, kind: EntryKind = EntryKind.RESULT, **details: Any) -> NotebookEntry:
    return NotebookEntry(step=step, kind=kind.value, summary="s", details=details)


def lines(numbers: Iterable[int]) -> str:
    return "".join(f"{number}\n" for number in numbers)


# The code that a try started from.


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (BASE, FINAL),
        (BASE, BASE),
        ({"a": "1\n2\n3\n"}, {"a": "1\n3\n"}),
        ({"a": "1\n"}, {"a": "0\n1\n2\n"}),
        ({"a": "1\n"}, {"a": "1\n", "b": "new\nfile\n"}),
        ({"a": "1\n", "b": "gone\n"}, {"a": "1\n"}),
        ({"a": "--- x\n+++ y\n@@ -1 +1 @@\n"}, {"a": "@@ -1 +1 @@\n--- z\n"}),
        ({"a": "\n\n1\n\n"}, {"a": "\n2\n\n"}),
        ({"a": lines(range(60))}, {"a": lines(n for n in range(3, 70) if n != 30)}),
    ],
)
def test_the_code_before_a_change_is_worked_out(old: dict[str, str], new: dict[str, str]) -> None:
    assert code_view.before(new, diff(old, new)) == old


def test_a_change_that_does_not_fit_is_not_guessed_at() -> None:
    change = diff(BASE, FINAL)
    for files, recorded in (
        (BASE, change), ({}, change), (FINAL, "not a diff"), (FINAL, change[:-3]),
    ):  # fmt: skip
        with pytest.raises(NotRecorded):
            code_view.before(files, recorded)


def test_flags_stay_inside_the_file() -> None:
    [one] = code_view.files({"a": "1\n2\n"}, {"a": "1\n"}, [Flag("a", 2, 2, "removed")])
    assert (one["before"], one["after"], one["changed"]) == ("1\n2\n", "1\n", True)
    assert one["flags"] == [{"start_line": 1, "end_line": 1, "reason": "removed"}]


# Entries that cannot be read.


@pytest.mark.parametrize(
    "details",
    [
        {}, {"checked": True}, {"checked": True, "flagged": [{"file": "a"}]},
        {"checked": True, "flagged": [], "against": "x"}, {"checked": True, "flagged": 3},
    ],
)  # fmt: skip
def test_a_diff_check_that_cannot_be_read_is_not_a_clean_one(details: dict[str, Any]) -> None:
    found = code_view.diff_check([note("diff_check", **details)])
    assert found is not None and not found.checked and found.problem


def test_the_latest_judgement_counts_and_an_unknown_word_is_shown() -> None:
    reflect = EntryKind.HYPOTHESIS
    assert judgements.assessment([note("reflect"), note("score", reflect)]) is None
    found = judgements.assessment(
        [note("reflect", reflect, idea_status=word) for word in ("refuted", "new word")]
    )
    assert found is not None
    assert (found["status"], found["status_said"], found["cause"]) == ("new word", "new word", None)
    assert found["guess"]  # As it does not say that it is none.


def test_a_prediction_belongs_to_its_proposal() -> None:
    said: dict[str, Any] = {"slice": "short ones", "direction": "down"}
    entries = [
        note("prediction", EntryKind.HYPOTHESIS, proposal="P1", **said),
        note("prediction", proposal="P2", change=1, held=True, **said),
    ]
    first = judgements.prediction(entries, "P1")
    assert first is not None and (first["change"], first["held"]) == (None, None)
    second = judgements.prediction(entries, "P2")
    assert second is not None and second["held"] is True
    assert judgements.prediction(entries, "P3") is None
    assert judgements.duplicates(entries, "P1") is None


def test_a_status_from_the_other_records_is_told_from_a_recorded_one() -> None:
    entry = note(
        "reflect", EntryKind.HYPOTHESIS, guess=True, cause="recipe", idea_status="confounded"
    )
    same = judgements.judged([entry], Judged("confounded", "recipe", "s", True))
    assert same is not None and same["recorded"] and same["guess"]
    # What the entry says does not count if the try was scored by other code.
    other = judgements.judged([entry], Judged("confounded", "harness", "It says nothing", False))
    assert other is not None and not other["recorded"]
    assert (other["cause_said"], other["summary"]) == ("a bug in the harness", "It says nothing")


# On the page.


@pytest.fixture
def records(db: Engine) -> None:
    made_up.write(db)


@pytest.mark.slow
def test_a_try_shows_its_facts_apart_from_what_was_made_of_it(records: None) -> None:
    page = get(f"/runs/{NEW}/tries/P1")
    proposal = page["proposal"]
    assert proposal["change"] == {"method": "Method 1: change it."}
    assert proposal["reason"] == "The loss jumps." and proposal["builds_on"] == "baseline"

    made = proposal["assessment"]
    assert (made["guess"], made["cause_said"]) == (True, "the training recipe")
    assert (made["status"], made["status_said"]) == (
        "confounded", "lost for another reason, open to retest",
    )  # fmt: skip
    assert made["evidence"] == ["The loss was still falling.", "The epochs changed too."]
    # The notebook of the try has the facts only.
    assert not any(entry["guess"] or entry["judgement"] for entry in page["notebook"])
    assert made["summary"] not in texts(page["notebook"])

    assert proposal["prediction"] == {
        "slice": "long questions", "direction": "up", "cites": ["F1"], "change": -0.01,
        "held": False,
    }  # fmt: skip
    assert proposal["duplicates"] == {"flagged": False, "matches": []}
    assert page["diff_check"] == {
        "recorded": True, "checked": True, "problem": None, "flagged": 2,
    }  # fmt: skip


@pytest.mark.slow
def test_a_try_says_where_it_ran_how_long_and_what_it_took(records: None) -> None:
    page = get(f"/runs/{NEW}/tries/P1")
    jobs = page["jobs"]
    assert [(job["what"], job["fold"], job["number"], job["state"]) for job in jobs] == [
        ("code on a sample", None, 1, "failed"), ("code on a sample", None, 2, "finished"),
        ("fold", 1, 1, "finished"), ("fold", 2, 1, "failed"), ("fold", 2, 2, "finished"),
    ]  # fmt: skip
    assert {job["where"] for job in jobs} == {"Modal"}
    assert all(job["seconds"] == 240 and job["gpu_s"] == 200 for job in jobs)
    totals = page["totals"]
    assert (totals["jobs"], totals["retries"], totals["repairs"]) == (5, 1, 1)
    assert (totals["compute_usd"], totals["agents_usd"]) == (1.25, pytest.approx(0.1))

    scores = {score["metric"]: score for score in page["scores"]}
    assert scores["ndcg_at_10"]["value"] == pytest.approx(0.675)
    assert scores["ndcg_at_10"]["champion"] == pytest.approx(0.70)
    assert scores["recall_at_100"]["value"] == pytest.approx(0.885)
    [ruling] = page["rulings"]
    assert ruling["gains"][0]["mean"] == -0.02
    errors = {error["what"]: error["detail"] for error in page["errors"]}
    assert errors["Code on a sample, try 1"] == "NameError: slow"
    assert errors["Fold 2, seed 0, try 1: failed"] == "The container was lost"


@pytest.mark.slow
def test_the_code_is_beside_the_baseline_with_the_flagged_lines(records: None) -> None:
    code = get(f"/runs/{NEW}/tries/P1/code")
    assert code["problem"] is None and code["against"] == BASELINE
    assert code["options"] == [{"id": BASELINE, "name": "the baseline"}]
    files = {file["name"]: file for file in code["files"]}
    for name, file in files.items():
        assert (file["before"], file["after"]) == (BASE[name], FINAL[name])
    [flag] = files["train.py"]["flags"]
    assert (flag["start_line"], flag["end_line"]) == (6, 6)
    assert FINAL["train.py"].splitlines()[5] == "    return 4"
    assert "not the epochs" in flag["reason"]

    own = get(f"/runs/{NEW}/tries/baseline/code")
    assert {file["name"]: file["after"] for file in own["files"]} == BASE
    assert not any(file["changed"] for file in own["files"])


@pytest.mark.slow
def test_a_refused_idea_names_the_earlier_campaign_and_its_result(records: None) -> None:
    page = get(f"/runs/{NEW}/tries/P2")
    assert page["experiment"] is None and page["proposal"]["state"] == "refused as a repeat"
    refusal = page["proposal"]["refusal"]
    assert refusal["because"] == "Both make the texts longer."
    earlier = refusal["earlier"]
    assert (earlier["name"], earlier["run_id"], earlier["same_campaign"]) == ("P1", str(OLD), False)
    assert earlier["status"] == "rejected"
    assert earlier["result"] == "It was worse on every fold."  # As the entry says.
    assert refusal["more"] == {"earlier gain": "-0.02"}  # Whatever else the notebook has of it.
    [match] = page["proposal"]["duplicates"]["matches"]
    assert (match["run_id"], match["proposal"], match["similarity"]) == (str(OLD), "P1", 0.91)
    assert match["status"] == "refuted"
    assert get(f"/runs/{NEW}/tries/P2/code")["problem"] == "It was never built, so it has no code."


@pytest.mark.slow
def test_an_idea_that_was_let_through_names_the_earlier_one(records: None) -> None:
    proposal = get(f"/runs/{NEW}/tries/P3")["proposal"]
    assert proposal["refusal"] is None
    assert proposal["let_through"] == {
        "because": None, "different": "The loss is another one.", "run_id": str(OLD),
        "proposal": "P1", "result": "It was worse on every fold.",
    }  # fmt: skip
    assert get(f"/runs/{NEW}/tries/P1")["proposal"]["let_through"] is None


@pytest.mark.slow
def test_the_same_data_under_two_names_is_one_dataset(db: Engine, records: None) -> None:
    with db.begin() as connection:
        connection.execute(
            text("UPDATE runs SET run_key = replace(run_key, :new, 'meals') WHERE id = :id"),
            {"new": made_up.NAME, "id": OLD},
        )
    [listed] = get("/home")["datasets"]
    assert (listed["name"], listed["also"]) == (made_up.NAME, ["meals"])
    assert [one["runs"] for one in listed["versions"]] == [2]
    for name, other in ((made_up.NAME, "meals"), ("meals", made_up.NAME)):
        page = get(f"/datasets/{name}")
        assert (page["name"], page["also"]) == (name, [other])
        assert {one["run_id"] for one in get(f"/datasets/{name}/history")["tries"]} == {
            str(OLD), str(NEW),
        }  # fmt: skip
        version = get(f"/datasets/{name}/versions/{made_up.HASH[:8]}")
        assert (version["name"], len(version["runs"])) == (name, 2)


@pytest.mark.slow
def test_what_is_not_recorded_is_said_to_be_so(records: None) -> None:
    for run, name in ((NEW, "P3"), (OLD, "P4")):
        page = get(f"/runs/{run}/tries/{name}")
        for what in ("prediction", "duplicates"):
            assert page["proposal"][what] is None
        made = page["proposal"]["assessment"]
        assert made is None if run == NEW else not made["recorded"]  # P4 of the old one lost.
        assert page["diff_check"]["recorded"] is False
    code = get(f"/runs/{OLD}/tries/P4/code")
    assert code["problem"] == "Its code is not there: the engineer left none that was kept."
    assert code["files"] == [] and code["check"]["recorded"] is False


@pytest.mark.slow
def test_a_failed_check_and_a_status_set_by_a_rule_are_told_apart(records: None) -> None:
    page = get(f"/runs/{NEW}/tries/P4")
    assert page["diff_check"] == {
        "recorded": True, "checked": False, "problem": "The reply could not be read.", "flagged": 0,
    }  # fmt: skip
    made = page["proposal"]["assessment"]
    assert (made["guess"], made["cause"], made["status"]) == (False, None, "untested")
    assert {"what": "How it ended", "detail": "No code worked."} in page["errors"]


@pytest.mark.slow
def test_the_dataset_has_the_ideas_of_every_campaign_with_their_status(records: None) -> None:
    tries = get(f"/datasets/{made_up.NAME}/history")["tries"]
    found = {
        (one["run_id"] == str(NEW), one["name"]): one["assessment"] and one["assessment"]["status"]
        for one in tries
    }
    assert found == {
        (True, "P1"): "confounded", (True, "P2"): None, (True, "P3"): None,
        (True, "P4"): "untested",
        (False, "P1"): "refuted", (False, "P2"): "confounded", (False, "P3"): "supported",
        (False, "P4"): "confounded",
    }  # fmt: skip
    first = next(one for one in tries if one["run_id"] == str(NEW) and one["name"] == "P1")
    assert (first["gain"], first["se"], first["flagged"]) == (-0.02, 0.004, 2)
    assert first["cost_usd"] == 1.25 and first["prediction"]["held"] is False
    lost = next(one for one in tries if one["run_id"] == str(OLD) and one["name"] == "P4")
    worked_out = lost["assessment"]
    assert (worked_out["recorded"], worked_out["guess"], worked_out["at"]) == (False, False, None)
    assert worked_out["cause"] == "unknown" and "open to retest" in worked_out["status_said"]
    repeat = next(one for one in tries if one["run_id"] == str(NEW) and one["name"] == "P2")
    assert repeat["state"] == "refused as a repeat" and repeat["duplicates"]["flagged"]
    assert repeat["reason"] == "P2 repeats an idea of an earlier campaign."


@pytest.mark.slow
def test_the_notebook_of_a_dataset_covers_its_runs_and_can_be_searched(records: None) -> None:
    path = f"/datasets/{made_up.NAME}/notebook"
    everything = get(path)
    assert {entry["run_id"] for entry in everything["entries"]} == {str(OLD), str(NEW)}
    found = get(f"{path}?words=stopped+early")
    assert [(one["try_name"], one["guess"]) for one in found["entries"]] == [("P1", True)]
    assert get(f"{path}?kind=decision&limit=2")["total"] > 2
    assert len(get(f"{path}?kind=decision&limit=2")["entries"]) == 2


@pytest.mark.slow
def test_what_there_is_none_of_is_not_found(records: None) -> None:
    for path in (
        "/datasets/other", f"/datasets/{made_up.NAME}/versions/other", f"/runs/{NEW}/tries/P99",
        f"/runs/{NEW}/tries/P99/code", f"/runs/{NEW}/rounds/9/nodes/lead",
        f"/runs/{NEW}/rounds/1/nodes/other", f"/runs/{NEW}/tabs/other",
        f"/runs/{NEW}/calls/{uuid4()}", f"/runs/{NEW}/jobs/{uuid4()}/log",
        f"/runs/{NEW}/attempts/9/log",
    ):  # fmt: skip
        reply = client().get(f"/api{path}")
        assert reply.status_code == 404 and "There is no such" in reply.json()["error"], path
    call = uid("new call lead")
    assert get(f"/runs/{NEW}/calls/{call}")["prompt"] == "Asked of the lead"
    assert client().get(f"/api/runs/{OLD}/calls/{call}").status_code == 404
    assert isinstance(NEW, UUID)
