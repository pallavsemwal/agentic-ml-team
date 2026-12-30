"""The check of a champion's refit before it is packaged for the final test (#152).

The worker and the models are stand-ins, as in ``test_loop``. Postgres is real.
"""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from typer.testing import Result

from agentic_ml_team import refit
from agentic_ml_team.execution import Executor
from agentic_ml_team.worker import Job, JobState, JobStatus
from test_links import assert_labels_are_there, link_packages
from test_loop import BETTER, Bench, bench, mlteam  # noqa: F401
from test_test_opening import another_run, approve, final_test, improve, scores_of

CUT_OFF = "was cut off by the time limit of 60 s, so it is not used"
NO_PACKAGE = "left no regular package folder, so it is not used"
CHANGED = "was invalid, so it is not used: the code called fit without the time limit of 60 s"


def is_refit(name: str) -> bool:
    return name.startswith("final")


@pytest.fixture
def packaged(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> list[str]:  # noqa: F811
    """The refits that were packaged, by the names of their outputs."""
    found: list[str] = []
    real = Executor.package

    def package(self: Executor, folder: Path, tag: str) -> str:
        if is_refit(folder.parent.name):
            found.append(folder.parent.name)
        return real(self, folder, tag)

    monkeypatch.setattr(Executor, "package", package)
    return found


def spoil(bench: Bench, how: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Make every refit from now on a bad one."""
    if how == "cut off":
        bench.stub.cut_off = is_refit
    elif how == "limit off":
        bench.stub.limit = lambda name, limit_s: None if is_refit(name) else limit_s
    elif how == "link":
        link_packages(bench, "final", monkeypatch)
    else:
        train = bench.stub._train

        def without_package(job: Job) -> None:
            train(job)
            if is_refit(job.output.name):
                shutil.rmtree(job.output / "package")

        monkeypatch.setattr(bench.stub, "_train", without_package)


def repair(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    bench.stub.cut_off = lambda name: False
    bench.stub.limit = lambda name, limit_s: limit_s
    monkeypatch.setattr(bench.stub, "_train", type(bench.stub)._train.__get__(bench.stub))


def refits(bench: Bench) -> list[str]:  # noqa: F811
    """The refits that ran, as experiment and attempt."""
    return [name.rsplit("-", 1)[0] for name in bench.stub.trained if is_refit(name)]


def recorded(bench: Bench) -> list[dict[str, Any]]:  # noqa: F811
    """Each attempt at a refit, with its job's status and whether its result counts."""
    return bench.query(
        "SELECT a.reason, j.status::text, j.status_reason, r.authoritative FROM attempts a "
        "JOIN logical_jobs j ON j.id = a.logical_job_id LEFT JOIN results r ON r.attempt_id = a.id "
        "WHERE j.split = 'final' ORDER BY a.created_at"
    )


def assert_sealed(bench: Bench) -> None:  # noqa: F811
    assert bench.query("SELECT * FROM test_openings") == []
    assert scores_of(bench) == {}
    assert "predict" not in [name for name, _ in bench.stub.seen]


def said(result: Result) -> str:
    return " ".join(result.output.split())


@pytest.mark.parametrize(
    ("champion", "how", "status", "why"),
    [
        (1, "cut off", "implementation_failed", CUT_OFF),
        (1, "no package", "invalid_package", NO_PACKAGE),
        (1, "link", "invalid_package", NO_PACKAGE),
        (2, "cut off", "implementation_failed", CUT_OFF),
        (2, "limit off", "implementation_failed", CHANGED),
        (2, "no package", "invalid_package", NO_PACKAGE),
        (2, "link", "invalid_package", NO_PACKAGE),
    ],
)
def test_bad_refit_is_refused_and_done_again(
    champion: int, how: str, status: str, why: str,
    bench: Bench, packaged: list[str], monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:  # fmt: skip
    if champion == 2:
        improve(bench, bench.key)
    bench.stub.seen.clear()
    notes = bench.query("SELECT id FROM notebook_entries")
    spoil(bench, how, monkeypatch)

    # A refused refit is neither resumed nor used by the next command.
    for number in (1, 2):
        refused = bench.final_test()
        assert refused.exit_code == 1, refused.output
        assert f"champion {champion} on all the 480 development rows {why}" in said(refused)
        assert "The test set is still sealed" in said(refused)
        assert ("MLTEAM_BASELINE_TIME_LIMIT_S" in refused.output) is (how == "cut off")
        assert refits(bench) == [f"final-x{champion}-a{n + 1}" for n in range(number)]
        last = recorded(bench)[-1]
        assert last == {
            "reason": why, "status": status, "status_reason": why, "authoritative": None,
        }  # fmt: skip
    assert packaged == []
    assert bench.query("SELECT id FROM decisions") == []
    assert_sealed(bench)
    assert_labels_are_there(bench)

    repair(bench, monkeypatch)
    assert "needs your approval" in bench.final_test().output
    assert [name.rsplit("-", 1)[0] for name in packaged] == [f"final-x{champion}-a3"]
    # Agents read the notebook.
    assert bench.query("SELECT id FROM notebook_entries") == notes
    approve(bench.key)
    scored = bench.final_test()
    assert scored.exit_code == 0, scored.output
    assert len(refits(bench)) == 3


def test_changed_limit_of_a_baseline_is_not_an_agents(bench: Bench) -> None:  # noqa: F811
    """As in cross-validation: mlteam wrote its code, so the limit is not checked."""
    bench.stub.limit = lambda name, limit_s: None
    assert "needs your approval" in bench.final_test().output


def test_one_refused_refit_stops_the_whole_opening(
    bench: Bench,  # noqa: F811
    packaged: list[str],
) -> None:
    first, second = bench.key, another_run(bench, 7)
    improve(bench, second)
    bench.stub.seen.clear()
    bench.stub.cut_off = lambda name: name.startswith("final-x2")
    refused = final_test(bench, first, second)

    assert refused.exit_code == 1
    assert f"run {second}: the training of champion 2" in said(refused)
    assert len(packaged) == 1 and packaged[0].startswith("final-x1")
    assert bench.query("SELECT id FROM decisions") == []
    assert_sealed(bench)

    # The first run's is kept.
    bench.stub.cut_off = lambda name: False
    assert "0 of 2 runs are approved" in final_test(bench, first, second).output
    assert refits(bench) == ["final-x1-a1", "final-x2-a1", "final-x2-a2"]


def test_command_killed_before_the_check_leaves_nothing_unchecked(
    bench: Bench,  # noqa: F811
    packaged: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench.stub.cut_off = is_refit

    def killed(*args: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(refit, "_problem", killed)
        assert bench.final_test().exit_code != 0
    assert [row["status"] for row in recorded(bench)] == ["finished"]

    refused = bench.final_test()
    assert refused.exit_code == 1 and CUT_OFF in said(refused)
    assert packaged == [] and bench.query("SELECT id FROM decisions") == []
    assert_sealed(bench)


def output_of(bench: Bench, name: str) -> Path:  # noqa: F811
    [found] = [
        path for path in bench.data.parent.rglob(f"{name}-*") if path.parent.name == "outputs"
    ]
    return found


@pytest.mark.parametrize("champion", [1, 2])
@pytest.mark.parametrize(
    ("how", "why"),
    [
        ("cut off", CUT_OFF),
        ("no package", NO_PACKAGE),
        ("gone", "cannot be checked, as its files are gone, so it is not used"),
    ],
)
def test_recorded_bad_refit_is_not_used(
    champion: int,
    how: str,
    why: str,
    bench: Bench,  # noqa: F811
    packaged: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An earlier version recorded it without a check, and the user even approved it."""
    if champion == 2:
        improve(bench, bench.key)
    bench.stub.seen.clear()
    train = bench.stub._train

    def another_model(job: Job) -> None:
        train(job)
        (job.output / "package" / "cut_off.txt").write_text("A smaller model")

    with monkeypatch.context() as patch:
        patch.setattr(bench.stub, "_train", another_model)
        assert bench.final_test().exit_code == 1
    approve(bench.key)
    output = output_of(bench, f"final-x{champion}-a1")
    if how == "cut off":
        (output / "metrics.json").write_text(json.dumps({"hit_time_limit": 1}))
    else:
        shutil.rmtree(output if how == "gone" else output / "package")

    # Without the data nothing can take its place, so it still counts, but it is not scored.
    waiting = mlteam("final-test", bench.key)
    assert waiting.exit_code == 1
    assert why in said(waiting) and "--data" in waiting.output
    assert recorded(bench)[0]["authoritative"] is True
    assert_sealed(bench)

    again = bench.final_test()
    assert again.exit_code == 1, again.output
    assert why in said(again) and "needs your approval" in again.output
    assert refits(bench) == [f"final-x{champion}-a1", f"final-x{champion}-a2"]
    old, new = recorded(bench)
    assert (old["reason"], old["authoritative"]) == (why, False)
    assert (new["reason"], new["authoritative"]) == (None, True)
    assert_sealed(bench)

    # The new one is a good one, and is not made again.
    approve(bench.key)
    scored = bench.final_test()
    assert scored.exit_code == 0, scored.output
    assert len(packaged) == len(refits(bench)) == 2


def test_recorded_refit_is_withdrawn_even_if_the_next_one_fails(
    bench: Bench,  # noqa: F811
) -> None:
    assert bench.final_test().exit_code == 1
    approve(bench.key)
    shutil.rmtree(output_of(bench, "final-x1-a1") / "package")
    broken = JobStatus(JobState.FAILED, "exited with code 1", 1)
    bench.stub.fault = lambda job: broken if is_refit(job.output.name) else None
    assert "exited with code 1" in said(bench.final_test())
    assert [row["authoritative"] for row in recorded(bench)] == [False, None]
    assert_sealed(bench)
