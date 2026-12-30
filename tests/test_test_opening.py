"""One opening of the sealed test set for several runs: its approvals, its scores, and no other.

The worker and the models are stand-ins, as in ``test_loop``. Postgres is real.
"""

import re
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import pyarrow.parquet as pq
import pytest
from sqlalchemy import event, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from typer.testing import Result

from agentic_ml_team import approvals, audit, cli, graph, refit
from agentic_ml_team.config import load_settings
from agentic_ml_team.scoring import ScoringError
from agentic_ml_team.spend import CapError
from agentic_ml_team.store import Run
from agentic_ml_team.ui import queries
from agentic_ml_team.worker import Job, JobState, JobStatus
from fake_claude import Reply
from test_loop import (  # noqa: F401
    BETTER,
    ROWS,
    Bench,
    answer,
    bench,
    code,
    mlteam,
    picks,
    unknown,
)

BROKEN = JobStatus(JobState.FAILED, "exited with code 1", 1)
METRICS = {"accuracy", "log_loss", "brier"}


def another_run(bench: Bench, seed: int, data: Path | None = None) -> str:  # noqa: F811
    """The run key of another run on the same data, or on other data."""
    choice = {"preset": "medium_quality", "time_limit_s": 60, "drop_columns": [], "reason": "r"}
    bench.claude.script("baseline", Reply(choice))
    args = ("run", "--data", str(data or bench.data), "--brief", "b", "--seed", str(seed))
    result = mlteam(*args)
    assert result.exit_code == 0, result.output
    [key] = [line.split()[-1] for line in result.output.splitlines() if "Run key:" in line]
    return key


def final_test(bench: Bench, *keys: str) -> Result:  # noqa: F811
    return mlteam("final-test", *keys, "--data", str(bench.data))


def approve(*keys: str) -> None:
    for key in keys:
        assert mlteam("approve", key).exit_code == 0


def improve(bench: Bench, key: str) -> None:  # noqa: F811
    bench.claude.script("engineer", BETTER)
    result = mlteam("improve", key, "--data", str(bench.data))
    assert result.exit_code == 0, result.output


def predictions(bench: Bench) -> int:  # noqa: F811
    return [name for name, _ in bench.stub.seen].count("predict")


def scores_of(bench: Bench) -> dict[str, dict[str, dict[str, Any]]]:  # noqa: F811
    """By run key and metric."""
    found: dict[str, dict[str, dict[str, Any]]] = {}
    for row in bench.query(
        "SELECT r.run_key, s.* FROM scores s JOIN runs r ON r.id = s.run_id WHERE split = 'test'"
    ):
        found.setdefault(row["run_key"], {})[row["metric"]] = row
    return found


def expected_losses(bench: Bench, *use: str) -> dict[str, np.ndarray]:  # noqa: F811
    """What a model of these columns loses on each sealed row, worked out apart from mlteam."""
    [manifest] = (bench.data.parent / "evaluation").rglob("split.parquet")
    table = pq.read_table(bench.data).to_pandas()
    sealed = pq.read_table(manifest)["split"].to_pandas() == "test"
    seen = table[~sealed].groupby(list(use))["survived"].agg(["sum", "count"])
    rate = ((seen["sum"] + 1) / (seen["count"] + 2)).rename("rate").reset_index()
    test = table[sealed].merge(rate, on=list(use), how="left")
    one, truth = test["rate"].to_numpy(), test["survived"].to_numpy()
    return {
        "log_loss": -np.log(np.where(truth == 1, one, 1 - one)),
        "brier": (one - truth) ** 2,
        "accuracy": ((one > 0.5) != truth).astype(float),
    }


def test_one_opening_scores_every_champion_on_every_metric(bench: Bench) -> None:  # noqa: F811
    first, second, third = bench.key, another_run(bench, 7), another_run(bench, 8)
    improve(bench, second)
    bench.stub.seen.clear()

    # Each is refitted first, and each is asked about, with the others named.
    refused = final_test(bench, first, second)
    assert refused.exit_code == 1, refused.output
    asked = bench.query(
        "SELECT r.run_key, d.* FROM decisions d JOIN runs r ON r.id = d.run_id ORDER BY d.id"
    )
    assert [row["run_key"] for row in asked] == [first, second]
    packages = [row["subject"] for row in asked]
    for row, other, package in zip(asked, (second, first), reversed(packages), strict=True):
        assert row["what"] == (
            f"open the sealed test set and score model package {row['subject']} on it, once, "
            f"together with {other} (model package {package})"
        )
        assert row["what"] in refused.output
        assert f"mlteam approve {row['run_key']} --request {row['id']}" in refused.output
    assert "champion 1 (experiment 1)" in asked[0]["why"]
    assert "champion 2 (experiment 2)" in asked[1]["why"]

    # One approval is not enough, and only the missing one is asked for.
    approve(first)
    waiting = final_test(bench, first, second)
    assert waiting.exit_code == 1
    assert "1 of 2 runs are approved" in waiting.output
    assert f"mlteam approve {second}" in waiting.output
    assert f"mlteam approve {first}" not in waiting.output
    assert predictions(bench) == 0
    assert scores_of(bench) == {} and bench.query("SELECT * FROM test_openings") == []

    approve(second)
    notes = bench.query("SELECT id FROM notebook_entries")
    scored = final_test(bench, first, second)
    assert scored.exit_code == 0, scored.output
    assert predictions(bench) == 2  # Once for each package, not for each metric.
    assert len(bench.query("SELECT id FROM decisions")) == 2
    assert bench.query("SELECT id FROM notebook_entries") == notes
    [opening] = bench.query("SELECT * FROM test_openings")
    found = scores_of(bench)
    assert set(found) == {first, second}
    for key, package, use in ((first, packages[0], ["x"]), (second, packages[1], ["x", "z"])):
        said = scored.output[scored.output.rindex(f"Run {key}") :]
        assert set(found[key]) == METRICS
        for metric, losses in expected_losses(bench, *use).items():
            score = found[key][metric]
            mean = 1 - losses.mean() if metric == "accuracy" else losses.mean()
            assert score["value"] == pytest.approx(mean)
            assert len(losses) == ROWS // 5
            assert score["row_losses"] == pytest.approx(losses.tolist())
            assert (score["package"], score["data_hash"]) == (package, opening["data_hash"])
            better = "higher" if metric == "accuracy" else "lower"
            assert f"{metric} on test: {score['value']:.6g} ({better} is better)" in said

    # It was the only one, for these runs and for any other.
    bench.stub.trained.clear()
    for keys in ((first,), (second, first), (third,), (first, third)):
        again = final_test(bench, *keys)
        assert again.exit_code == 1
        assert "already scored" in again.output and "happens only once" in again.output
    assert bench.stub.trained == []
    postgres_refuses_more(bench, third)
    assert scores_of(bench) == found
    # A run is still listed once, with its validation score.
    with Session(bench.db) as session:
        listed = queries._rows(session, None)
    assert [row.score and row.score.metric for row in listed] == ["accuracy"] * 3
    assert len(bench.query("SELECT 1 FROM scores WHERE split = 'validation'")) == 3
    assert mlteam("status", first).exit_code == 0


def postgres_refuses_more(bench: Bench, other: str) -> None:  # noqa: F811
    """Whatever the code does."""
    copy = (
        "INSERT INTO scores (run_id, split, data_hash, package, metric, value) "
        "SELECT {run}, split, data_hash, package, {metric}, 0.5 FROM scores "
        "WHERE split = 'test' AND metric = 'accuracy' LIMIT 1"
    )
    other_run = f"(SELECT id FROM runs WHERE run_key = '{other}')"
    only_then = "only in the transaction that opens the test set"
    final, stays = "cannot be changed or deleted", "opening of the test set cannot be changed"
    for sql, why in (
        (copy.format(run="run_id", metric="'f1_macro'"), only_then),
        (copy.format(run=other_run, metric="metric"), only_then),
        (f"UPDATE scores SET split = 'test' WHERE run_id = {other_run}", only_then),
        ("UPDATE scores SET value = 1 WHERE split = 'test'", final),
        ("UPDATE scores SET split = 'validation' WHERE split = 'test'", final),
        ("DELETE FROM scores WHERE split = 'test'", final),
        ("DELETE FROM test_openings", stays),
        ("UPDATE test_openings SET transaction_id = pg_current_xact_id()", stays),
        ("INSERT INTO test_openings (data_hash) SELECT data_hash FROM runs", "pk_test_openings"),
    ):
        with pytest.raises(IntegrityError, match=why), bench.db.begin() as connection:
            connection.execute(text(sql))


def test_approval_counts_for_its_own_list_only(bench: Bench) -> None:  # noqa: F811
    first, second, third = bench.key, another_run(bench, 7), another_run(bench, 8)

    # Each alone, which says nothing about both together.
    for key in (first, second):
        assert final_test(bench, key).exit_code == 1
        approve(key)
    both = final_test(bench, first, second)
    assert both.exit_code == 1 and "0 of 2 runs are approved" in both.output
    assert "together with" in both.output
    approve(first, second)

    # Nor do the approvals for both count for three, or the third's for less.
    three = final_test(bench, first, second, third)
    assert three.exit_code == 1 and "0 of 3 runs are approved" in three.output
    approve(third)
    alone = final_test(bench, third)
    assert alone.exit_code == 1 and "needs your approval" in alone.output
    assert scores_of(bench) == {}

    # The order makes no difference.
    scored = final_test(bench, second, first)
    assert scored.exit_code == 0, scored.output
    assert set(scores_of(bench)) == {first, second}


def test_list_approval_does_not_cover_a_run_alone(bench: Bench) -> None:  # noqa: F811
    first, second = bench.key, another_run(bench, 7)
    assert final_test(bench, first, second).exit_code == 1
    approve(first, second)
    alone = final_test(bench, first)
    assert alone.exit_code == 1 and "needs your approval" in alone.output
    assert "together with" not in alone.output
    assert scores_of(bench) == {}


def test_new_champion_of_one_run_needs_every_approval_again(bench: Bench) -> None:  # noqa: F811
    """The others were approved together with the package that it had then."""
    first, second = bench.key, another_run(bench, 7)
    assert final_test(bench, first, second).exit_code == 1
    approve(first, second)
    improve(bench, second)
    again = final_test(bench, first, second)
    assert again.exit_code == 1 and "0 of 2 runs are approved" in again.output
    assert scores_of(bench) == {}


def test_one_failed_package_leaves_the_test_set_sealed(bench: Bench) -> None:  # noqa: F811
    first, second = bench.key, another_run(bench, 7)
    assert final_test(bench, first, second).exit_code == 1
    approve(first, second)
    bench.stub.seen.clear()
    started: list[str] = []

    def second_fails(job: Job) -> JobStatus | None:
        started.append(job.name)
        return BROKEN if len(started) == 2 else None

    bench.stub.fault = second_fails
    failed = final_test(bench, first, second)

    assert failed.exit_code == 1
    assert len(started) == 2 and predictions(bench) == 1  # The first one did predict.
    assert f"run {second}: the model package exited with code 1" in failed.output
    # Nothing is said about the first.
    assert "on test" not in failed.output
    assert not re.search(r"\b0\.\d", failed.output)
    assert scores_of(bench) == {} and bench.query("SELECT * FROM test_openings") == []

    # The approvals still stand.
    bench.stub.fault = lambda job: None
    scored = final_test(bench, first, second)
    assert scored.exit_code == 0, scored.output
    assert len(bench.query("SELECT id FROM decisions")) == 2


def test_runs_that_share_no_opening_are_refused_first(
    bench: Bench,  # noqa: F811
    freeze: Callable[[Path, str], None],
    tmp_path: Path,
) -> None:
    other_data = tmp_path / "other.parquet"
    pq.write_table(pq.read_table(bench.data).slice(1), other_data)
    freeze(other_data, "survived")
    other = another_run(bench, 7, other_data)
    bench.stub.trained.clear()

    twice = final_test(bench, bench.key, bench.run_id)
    assert twice.exit_code == 1 and "same run is named twice" in twice.output
    mixed = final_test(bench, bench.key, other)
    assert mixed.exit_code == 1 and "different data" in mixed.output
    assert bench.stub.trained == []
    assert bench.query("SELECT id FROM decisions") == []


def test_run_with_unfinished_cross_validation_is_refused(bench: Bench) -> None:  # noqa: F811
    """It has no champion yet, and its own package saw only the training split."""
    choice = {"preset": "medium_quality", "time_limit_s": 60, "drop_columns": [], "reason": "r"}
    bench.claude.script("baseline", Reply(choice))
    run = ("run", "--data", str(bench.data), "--brief", "b", "--seed", "7")
    bench.stub.fault = lambda job: BROKEN if job.output.name.startswith("cv-f1") else None
    stopped = mlteam(*run)
    assert stopped.exit_code == 1 and "cross-validation stopped" in stopped.output
    bench.stub.fault = lambda job: None
    [half] = bench.query(f"SELECT * FROM runs WHERE id <> '{bench.run_id}'")
    assert half["status"] == "succeeded" and half["package"] is not None
    bench.stub.seen.clear()

    for keys in ((half["run_key"],), (bench.key, half["run_key"])):
        refused = final_test(bench, *keys)
        assert refused.exit_code == 1
        assert "cross-validation has not finished" in refused.output
        assert "repeat its mlteam run command" in refused.output
    assert bench.stub.seen == []  # The other run was not trained for it either.
    assert bench.query("SELECT id FROM decisions") == []

    finished = mlteam(*run)
    assert finished.exit_code == 0, finished.output
    asked = final_test(bench, half["run_key"])
    assert "champion 1 (experiment 1), trained on all" in " ".join(asked.output.split())


def test_run_that_is_never_cross_validated_gets_the_frozen_metric_only(
    bench: Bench,  # noqa: F811
    tmp_path: Path,
) -> None:
    numbers = tmp_path / "numbers.parquet"
    pq.write_table(pq.read_table(bench.data).slice(1), numbers)
    frozen = mlteam("freeze", "--data", str(numbers), "--target", "survived", "--metric", "mae")
    assert frozen.exit_code == 0, frozen.output
    key = another_run(bench, 7, numbers)
    assert mlteam("final-test", key).exit_code == 1  # It needs no data.
    approve(key)
    scored = mlteam("final-test", key)
    assert scored.exit_code == 0, scored.output
    [run] = bench.query(f"SELECT package FROM runs WHERE run_key = '{key}'")
    [(metric, score)] = scores_of(bench)[key].items()
    assert (metric, score["row_losses"], score["package"]) == ("mae", None, run["package"])


def test_two_commands_at_once_open_it_once(
    bench: Bench,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same runs in another order: neither waits for a lock that the other holds."""
    first, second = bench.key, another_run(bench, 7)
    assert final_test(bench, first, second).exit_code == 1
    approve(first, second)
    settings = load_settings()
    with Session(bench.db, expire_on_commit=False) as session:
        runs = [cli._find_run(session, key) for key in (first, second)]
    real = graph._run_lock

    def slow_lock(*args: Any) -> Any:
        time.sleep(0.3)  # Time for the other to take its first.
        return real(*args)

    monkeypatch.setattr(graph, "_run_lock", slow_lock)
    ended: list[object] = []

    def command(order: Sequence[Run]) -> None:
        try:
            ended.append(
                refit.score_champions(
                    bench.db,
                    cli._executor(settings, bench.db),
                    cli._evaluator(settings),
                    settings.evaluation_dir.resolve(),
                    runs=order,
                    data=None,
                    limits=cli._limits(settings),
                    say=lambda line: None,
                    waiting=lambda: None,
                )
            )
        except ScoringError as error:
            ended.append(error)

    threads = [
        threading.Thread(target=command, args=(order,), daemon=True) for order in (runs, runs[::-1])
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert len(ended) == 2, "they wait for each other"
    [refused] = [one for one in ended if isinstance(one, ScoringError)]
    assert "already scored" in str(refused)
    assert {key: set(found) for key, found in scores_of(bench).items()} == {
        first: METRICS,
        second: METRICS,
    }


def test_agents_see_nothing_of_an_opened_test_set(bench: Bench) -> None:  # noqa: F811
    first, second = bench.key, another_run(bench, 7)
    assert final_test(bench, first, second).exit_code == 1
    approve(first, second)
    assert final_test(bench, first, second).exit_code == 0
    bench.claude.requests.clear()
    statements: list[str] = []

    def keep(connection: Any, cursor: Any, statement: str, *rest: Any) -> None:
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", keep)
    try:
        improve(bench, second)
    finally:
        event.remove(Engine, "before_cursor_execute", keep)

    # The whole campaign never looks at them, so no agent can have been told.
    assert statements and bench.claude.requests
    assert [sql for sql in statements if re.search(r"\b(scores|test_openings)\b", sql)] == []
    told = str([body for _, body in bench.claude.requests])
    told += str(bench.query("SELECT summary, details FROM notebook_entries"))
    for score in scores_of(bench)[second].values():
        if score["metric"] != "accuracy":  # Too coarse a number to be sure where it is from.
            assert f"{score['value']:.4f}" not in told


def test_tracking_gets_each_test_metric_but_no_rows(bench: Bench) -> None:  # noqa: F811
    assert bench.final_test().exit_code == 1
    approve(bench.key)
    assert bench.final_test().exit_code == 0

    class Tracker:
        def publish(self, run: Run, output: Path, scores: dict[str, float]) -> None:
            self.scores = scores

    tracker = Tracker()
    executor = cli._executor(load_settings(), bench.db)
    executor._tracker = tracker
    with Session(bench.db, expire_on_commit=False) as session:
        executor.publish(cli._find_run(session, bench.key))
    [found] = scores_of(bench).values()
    test = {name: value for name, value in tracker.scores.items() if name.startswith("test_")}
    assert test == {f"test_{metric}": score["value"] for metric, score in found.items()}
    assert set(test) == {"test_accuracy", "test_log_loss", "test_brier"}
    assert set(tracker.scores) - set(test) == {"validation_accuracy"}


# The leakage audit has to be settled first.


def refused(bench: Bench, *keys: str) -> str:  # noqa: F811
    """What the final test says. It trains nothing, asks nothing and opens nothing."""
    before, asked = len(bench.stub.seen), bench.query("SELECT * FROM decisions ORDER BY id")
    result = final_test(bench, *(keys or (bench.key,)))
    assert result.exit_code == 1, result.output
    assert len(bench.stub.seen) == before
    assert bench.query("SELECT * FROM decisions ORDER BY id") == asked
    assert scores_of(bench) == {} and bench.query("SELECT * FROM test_openings") == []
    return " ".join(result.output.split())


def flag(bench: Bench, *columns: str) -> None:  # noqa: F811
    """An audit that flags these columns of the bench's run, which then waits for the answers."""
    bench.claude.script("audit", unknown(**dict.fromkeys(columns, "no")))
    paused = bench.improve()
    assert paused.exit_code == 1 and "the leakage audit flagged" in paused.output, paused.output


def asks_for_approval(bench: Bench, champion: int) -> None:  # noqa: F811
    asked = final_test(bench, bench.key)
    said = " ".join(asked.output.split())
    assert asked.exit_code == 1 and "needs your approval to open the sealed test set" in said, said
    assert f"It is champion {champion} " in said


def test_flagged_columns_need_an_answer_before_the_final_test(bench: Bench) -> None:  # noqa: F811
    flag(bench, "x", "z")
    said = refused(bench)
    assert "leakage audit flagged x, z" in said
    for row in bench.query("SELECT id FROM decisions"):
        assert f"mlteam approve {bench.key} --request {row['id']}" in said
        assert f"mlteam reject {bench.key} --request {row['id']}" in said

    answer(bench, "reject", "x")
    assert "leakage audit flagged z," in refused(bench)
    answer(bench, "reject", "z")
    asks_for_approval(bench, champion=1)


def test_approved_drop_needs_its_rescored_champion_before_the_final_test(
    bench: Bench,  # noqa: F811
) -> None:
    flag(bench, "x", "z")
    answer(bench, "approve", "x")
    answer(bench, "reject", "z")
    assert "approved dropping x" in refused(bench)

    # The build of the new champion fails, and then one of its folds.
    bench.stub.fault = lambda job: BROKEN if job.output.name.startswith("build") else None
    assert bench.improve().exit_code == 1
    assert "repeat its mlteam improve command" in refused(bench)
    bench.stub.fault = lambda job: BROKEN if "-f1" in job.output.name else None
    assert bench.improve().exit_code == 1
    assert "repeat its mlteam improve command" in refused(bench)

    bench.stub.fault = lambda job: None
    bench.claude.script("lead", picks(None))
    assert bench.improve().exit_code == 0
    asks_for_approval(bench, champion=2)
    approve(bench.key)
    assert final_test(bench, bench.key).exit_code == 0


def test_champion_built_on_the_rescored_one_can_be_tested(bench: Bench) -> None:  # noqa: F811
    flag(bench, "x")
    answer(bench, "approve", "x")
    bench.claude.script("lead", picks("P2"))  # P1 is what the audit dropped.
    bench.claude.script("engineer", code('return ["z"]'))
    assert bench.improve().exit_code == 0
    asks_for_approval(bench, champion=3)


def test_run_that_is_all_leaks_gets_no_final_test(bench: Bench) -> None:  # noqa: F811
    flag(bench, "x", "z")
    for column in ("x", "z"):
        answer(bench, "approve", column)
    assert bench.improve().exit_code == 0  # The campaign has ended.
    said = refused(bench)
    assert "approved dropping x, z" in said and "no column is left" in said
    assert "another run" in said and "repeat its mlteam improve" not in said


@pytest.mark.parametrize("stopped", [KeyboardInterrupt(), CapError("the run's cap is used up")])
def test_unfinished_audit_blocks_the_final_test(
    bench: Bench,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    stopped: BaseException,
) -> None:
    def stops(*args: Any, **kwargs: Any) -> Any:
        raise stopped

    with monkeypatch.context() as patch:
        patch.setattr(audit, "run_node", stops)
        bench.improve()
    said = refused(bench)
    assert "leakage audit has not finished" in said
    if isinstance(stopped, CapError):  # That ended the campaign.
        assert "the run's cap is used up" in said and "another run" in said
        return
    assert "repeat its mlteam improve command" in said
    with bench.db.begin() as connection:  # As a killed command leaves it.
        connection.execute(text("UPDATE steps SET ended_at = NULL, error = NULL"))
    assert "leakage audit has not finished" in refused(bench)

    bench.claude.script("lead", picks(None))
    assert bench.improve().exit_code == 0
    asks_for_approval(bench, champion=1)


def test_campaign_from_before_the_audit_can_be_tested(bench: Bench) -> None:  # noqa: F811
    bench.claude.script("lead", picks(None))
    assert bench.improve().exit_code == 0
    with bench.db.begin() as connection:
        connection.execute(text("DELETE FROM llm_calls"))
        connection.execute(text("DELETE FROM steps WHERE name = 'audit'"))
        connection.execute(text("DELETE FROM notebook_entries WHERE step = 'audit'"))
    asks_for_approval(bench, champion=1)


def test_one_run_with_an_open_audit_stops_them_all(bench: Bench) -> None:  # noqa: F811
    other = another_run(bench, 7)
    flag(bench, "z")
    said = refused(bench, other, bench.key)
    assert f"run {bench.key}: " in said and "leakage audit flagged z" in said
    assert f"run {other}: " not in said
    answer(bench, "approve", "z")
    assert f"run {bench.key}: " in refused(bench, other, bench.key)


def test_audit_after_the_approval_still_blocks_the_opening(bench: Bench) -> None:  # noqa: F811
    asks_for_approval(bench, champion=1)
    approve(bench.key)
    flag(bench, "z")
    assert "leakage audit flagged z" in refused(bench)
    answer(bench, "approve", "z")
    assert "approved dropping z" in refused(bench)


@pytest.mark.parametrize("verdict", [None, "approve"])
def test_audit_is_checked_again_right_before_the_opening(
    bench: Bench,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    verdict: str | None,
) -> None:
    asks_for_approval(bench, champion=1)
    approve(bench.key)
    real = refit._refit

    def meanwhile(*args: Any) -> Any:
        found = real(*args)
        with Session(bench.db) as session, session.begin():
            approvals.audited_drop(session, UUID(bench.run_id), "z", "It may leak")
        if verdict is not None:
            answer(bench, verdict, "z")
        return found

    monkeypatch.setattr(refit, "_refit", meanwhile)
    result = final_test(bench, bench.key)
    assert result.exit_code == 1
    expected = "leakage audit flagged z" if verdict is None else "approved dropping z"
    assert expected in " ".join(result.output.split())
    assert predictions(bench) == 0 and scores_of(bench) == {}
    assert bench.query("SELECT * FROM test_openings") == []
