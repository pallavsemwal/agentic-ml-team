"""The lab notebook: what runs write in it, what the user finds, and what agents may see.

Runs are in local mode with scripted Claude replies. A run's job is the small stand-in below, so
nothing is installed but, for the runs that are scored, pyarrow.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, event, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner, Result

from agentic_ml_team import execution, jobs, notebook
from agentic_ml_team.cli import app
from agentic_ml_team.evaluator import EvaluationError, Evaluator
from agentic_ml_team.local import LocalPackages
from agentic_ml_team.notebook import CompactEntry, EntryKind
from agentic_ml_team.store import Outcome, Run
from agentic_ml_team.ui import page
from fake_claude import FakeClaude, Reply

FINDINGS = [{"what": "fare has missing values", "evidence": "3 of 12 training rows"}]
SECRET = "row 17 has label 1"  # What an evaluator's error could give away.


def test_every_status_says_whether_the_idea_was_tested() -> None:
    assert set(notebook.MEANING) == set(Outcome)
    tested = {status for status, meaning in notebook.MEANING.items() if meaning[:7] == "tested:"}
    assert tested == {Outcome.ACCEPTED, Outcome.REJECTED}


def test_rendered_view_tells_a_failure_from_a_rejection() -> None:
    entries = [
        CompactEntry(1, "baseline", "a baseline", Outcome.EVALUATED, "log loss 0.45", None),
        CompactEntry(2, "proposal", "add age^2", Outcome.IMPLEMENTATION_FAILED, None, "exit 1"),
        CompactEntry(3, "proposal", "drop fare", Outcome.REJECTED, "log loss 0.46", "t is 0.3"),
    ]
    assert notebook.render(entries).splitlines() == [
        "Experiment 1 (baseline): a baseline",
        "  Status: evaluated (scored, not judged)",
        "  Result: log loss 0.45",
        "Experiment 2 (proposal): add age^2",
        "  Status: implementation_failed (untested: its code did not work)",
        "  Reason: exit 1",
        "Experiment 3 (proposal): drop fare",
        "  Status: rejected (tested: it did not beat the champion)",
        "  Result: log loss 0.46",
        "  Reason: t is 0.3",
    ]
    assert notebook.render([]) == "The notebook is empty."


# Over real runs.


def mlteam(*args: str) -> Result:
    return CliRunner().invoke(app, args)


def found(*args: str) -> str:
    result = mlteam("notebook", "search", *args)
    assert result.exit_code == 0, result.output
    return result.output


def query(db: Engine, sql: str) -> list[dict[str, Any]]:
    with db.connect() as connection:
        return [dict(row) for row in connection.execute(text(sql)).mappings()]


ENTRIES = "SELECT attempt, kind, step, status::text, summary FROM notebook_entries ORDER BY id"


def entries(db: Engine) -> list[tuple[Any, ...]]:
    return [tuple(row.values()) for row in query(db, ENTRIES)]


@pytest.fixture
def data(
    db: Engine,
    runs_root: Path,
    tmp_path: Path,
    freeze: Callable[[Path, str], None],
    claude: FakeClaude,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    monkeypatch.setenv("MLTEAM_WORKER_BACKEND", "local")
    for name in ("DETECT", "BASELINE"):  # whatever .env says
        monkeypatch.setenv(f"MLTEAM_{name}_MODEL", "claude-sonnet-5-5")
    # Scoring is replaced, so that a package needs no environment of its own.
    monkeypatch.setattr(LocalPackages, "resolve", lambda _, package: package)
    monkeypatch.setattr(Evaluator, "score", lambda *_: 0.75)
    claude.script("detect", *[Reply({"summary": "Ages and fares.", "findings": FINDINGS})] * 2)
    path = tmp_path / "titanic.parquet"
    pq.write_table(pa.table({"x": range(20), "survived": [1, 1, 1, 0] * 5}), path)
    freeze(path, "survived")
    return path


def run(data: Path, *extra: str) -> Result:
    return mlteam("run", "--data", str(data), "--brief", "Predict survival", *extra)


def build(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept any package the job leaves, without installing what it needs."""
    monkeypatch.setattr(LocalPackages, "build", lambda *_: "local:package")


@pytest.mark.slow
def test_completed_run_says_what_each_step_did(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build(monkeypatch)
    result = run(data)
    assert result.exit_code == 0, result.output

    written = entries(db)
    assert [entry[:4] for entry in written] == [
        (1, "hypothesis", "start", None),
        (1, "result", "detect", None),
        (1, "decision", "baseline", None),
        (1, "result", "run", "finished"),
        (1, "result", "evaluate", "evaluated"),
    ]
    hypothesis, detect, choice, job, score = [entry[4] for entry in written]
    [experiment] = query(db, "SELECT hypothesis FROM experiments")
    assert hypothesis == experiment["hypothesis"]
    assert detect == "Ages and fares.\n- fare has missing values (3 of 12 training rows)"
    assert choice.startswith("most_frequent baseline: ")
    assert job == "The job finished and left a model package"
    assert score == "Validation accuracy 0.75 (higher is better)"
    assert query(db, "SELECT details FROM notebook_entries ORDER BY id")[-1]["details"] == {
        "accuracy": 0.75
    }

    # Repeating a finished run adds nothing.
    assert run(data).exit_code == 0
    assert entries(db) == written

    [key] = [row["run_key"] for row in query(db, "SELECT run_key FROM runs")]
    shown = mlteam("notebook", "show", key).output
    assert "Status: evaluated (scored, not judged)" in shown
    assert "Result: Validation accuracy 0.75 (higher is better)" in shown


@pytest.mark.slow
def test_failed_job_reads_as_untested_and_a_retry_starts_afresh(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-c", "raise SystemExit(3)"))
        assert run(data).exit_code == 1

    assert entries(db)[-1] == (
        1, "result", "run", "implementation_failed", "exited with code 3",
    )  # fmt: skip
    [key] = [row["run_key"] for row in query(db, "SELECT run_key FROM runs")]
    shown = mlteam("notebook", "show", key).output
    assert "implementation_failed (untested: its code did not work)" in shown
    assert "Reason: exited with code 3" in shown
    assert "rejected" not in shown

    assert run(data, "--retry").exit_code == 0
    assert [e[0] for e in entries(db)].count(2) == 4  # Every step again, but one hypothesis.
    shown = mlteam("notebook", "show", key).output
    assert "Status: evaluated" in shown
    assert "exited with code 3" not in shown
    # The first attempt's failure is still there to find.
    assert "exited with code 3" in found("--status", "implementation_failed")


@pytest.mark.slow
def test_entry_is_committed_together_with_the_end_it_describes(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_when_recording_the_end(session: Session) -> None:
        if any(isinstance(item, Run) and item.status == "succeeded" for item in session.dirty):
            raise OperationalError("COMMIT", {}, Exception("connection lost"))

    build(monkeypatch)
    event.listen(Session, "before_commit", fail_when_recording_the_end)
    try:
        assert run(data).exit_code == 1
    finally:
        event.remove(Session, "before_commit", fail_when_recording_the_end)
    [row] = query(db, "SELECT id, status FROM runs")
    assert row["status"] == "running"
    assert "finished" not in [entry[3] for entry in entries(db)]

    assert "Status: succeeded" in mlteam("status", str(row["id"])).output
    assert entries(db)[-1][:4] == (1, "result", "run", "finished")


@pytest.mark.slow
def test_evaluator_error_is_for_the_user_only(
    db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: Any) -> float:
        raise EvaluationError(SECRET)

    build(monkeypatch)
    monkeypatch.setattr(Evaluator, "score", fail)
    assert run(data).exit_code == 1

    [row] = query(db, "SELECT id FROM runs")
    assert f"Not shown to agents: validation failed: {SECRET}" in found("label")
    with Session(db) as session:
        compact = notebook.compact_view(session, row["id"])
        every = notebook.search_run(session, row["id"], limit=50)
        assert notebook.search_run(session, row["id"], words="label", limit=50) == []
    assert [entry.status for entry in compact] == [Outcome.UNDETERMINED]
    assert compact[0].reason == "Scoring the model package failed"
    assert len(every) == 5
    assert SECRET not in repr(every) + repr(compact)
    views = query(
        db,
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_name IN ('notebook_for_agents', 'notebook_compact')",
    )
    assert {view["table_name"] for view in views} == {"notebook_for_agents", "notebook_compact"}
    assert "private_note" not in {view["column_name"] for view in views}


@pytest.mark.slow
def test_unusable_replies_are_in_the_notebook(db: Engine, data: Path, claude: FakeClaude) -> None:
    claude.script("baseline", *[Reply({"strategy": "mean", "reason": "x"})] * 3)
    assert run(data).exit_code == 1
    [*_, (_, kind, step, status, summary)] = entries(db)
    assert (kind, step, status) == ("result", "baseline", "implementation_failed")
    assert "gave no valid reply in 3 tries" in summary


@pytest.fixture
def experiment(db: Engine, data: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[UUID, UUID]:
    """A finished run and its experiment."""
    build(monkeypatch)
    assert run(data).exit_code == 0
    [row] = query(db, "SELECT id, run_id FROM experiments")
    return row["run_id"], row["id"]


@pytest.mark.slow
def test_user_searches_by_words_kind_status_and_run(
    db: Engine, experiment: tuple[UUID, UUID], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, _ = experiment
    assert "fare has missing values" in found("missing", "value")  # Another form of the word.
    assert "No entries match" in found("missing", "unicorns")
    assert "No entries match" in found("'; DROP TABLE runs; --")
    assert "Ages and fares" not in found("--kind", "decision")
    assert found("--status", "evaluated").count("experiment 1, attempt 1") == 1
    assert found("--run", str(run_id)) == found()
    assert mlteam("notebook", "search", "--run", str(uuid4())).exit_code == 1
    assert mlteam("notebook", "show", str(uuid4())).exit_code == 1

    newest = found("--limit", "2")
    assert "Validation accuracy" in newest and "The job finished" in newest
    assert "Ages and fares" not in newest
    assert "Only the newest 2 are shown" in newest
    monkeypatch.setenv("MLTEAM_NOTEBOOK_LIMIT", "2")
    assert found() == newest


@pytest.mark.slow
def test_later_steps_can_record_entries(db: Engine, experiment: tuple[UUID, UUID]) -> None:
    run_id, experiment_id = experiment
    with Session(db) as session, session.begin():
        assert jobs.current(session, run_id).experiment.id == experiment_id
        for _ in range(2):  # The repeat adds nothing.
            notebook.record(
                session,
                experiment_id,
                EntryKind.RESULT,
                "diagnose",
                "Errors are highest where age is missing\0",
                details={"slices": [{"where": "age is missing", "error": 0.4}]},
            )
        notebook.record(
            session,
            experiment_id,
            EntryKind.DECISION,
            "accept",
            "t is 0.30, not above 2.58",
            status=Outcome.REJECTED,
        )
        session.execute(text("UPDATE experiments SET status = 'rejected'"))
    with Session(db) as session:
        [diagnosis] = notebook.search_run(session, run_id, words="missing age error", limit=5)
        [compact] = notebook.compact_view(session, run_id)
        other = notebook.search_run(session, uuid4(), limit=5)
    assert diagnosis.details == {"slices": [{"where": "age is missing", "error": 0.4}]}
    assert (diagnosis.step, diagnosis.status) == ("diagnose", None)
    assert compact.status == Outcome.REJECTED
    assert compact.reason == "t is 0.30, not above 2.58"
    assert compact.key_result == "Validation accuracy 0.75 (higher is better)"
    assert other == []


@pytest.mark.slow
def test_failure_cannot_be_recorded_as_a_rejection(
    db: Engine, experiment: tuple[UUID, UUID]
) -> None:
    _, experiment_id = experiment
    with Session(db) as session:
        for kind, status in (
            (EntryKind.RESULT, Outcome.REJECTED),
            (EntryKind.RESULT, Outcome.ACCEPTED),
            (EntryKind.HYPOTHESIS, Outcome.EVALUATED),
            (EntryKind.RESULT, Outcome.RUNNING),
        ):
            with pytest.raises(ValueError):
                notebook.record(session, experiment_id, kind, "run", "x", status=status)
    # Postgres refuses it too, whatever writes it.
    with pytest.raises(IntegrityError, match="ck_notebook_entries_judged"), db.begin() as raw:
        raw.execute(
            text(
                "INSERT INTO notebook_entries (experiment_id, attempt, kind, step, status, summary)"
                " VALUES (:id, 1, 'result', 'run', 'rejected', 'x')"
            ),
            {"id": experiment_id},
        )


@pytest.mark.slow
def test_page_shows_the_notebook(db: Engine, experiment: tuple[UUID, UUID]) -> None:
    test = AppTest.from_file(str(Path(page.__file__)), default_timeout=30)
    test.query_params["run"] = str(experiment[0])
    test.run()
    assert not test.exception
    [table] = [t.value for t in test.dataframe if "Summary" in t.value.columns]
    assert table["Step"].tolist() == ["evaluate", "run", "baseline", "detect", "start"]
    assert "fare has missing values" in table["Summary"][3]


@pytest.mark.slow
def test_sealed_test_score_never_enters_the_notebook(
    db: Engine, experiment: tuple[UUID, UUID], monkeypatch: pytest.MonkeyPatch
) -> None:
    before = entries(db)
    monkeypatch.setattr(Evaluator, "score", lambda *_: 0.123)
    run_id = str(experiment[0])
    assert mlteam("final-test", run_id).exit_code == 1  # It asks for approval first.
    assert mlteam("approve", run_id).exit_code == 0
    result = mlteam("final-test", run_id)
    assert result.exit_code == 0, result.output
    assert "0.123" in result.output
    assert entries(db) == before
