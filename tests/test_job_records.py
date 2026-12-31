"""Experiments, logical jobs and attempts: how ``mlteam run`` records its work (ADR 0009)."""

import json
from collections.abc import Callable, Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import URL, Engine, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import Session
from typer.testing import CliRunner, Result

from agentic_ml_team.cli import app
from agentic_ml_team.proposals import ProposalDraft
from agentic_ml_team.scoring import ScoringError, _refuse_if_opened
from agentic_ml_team.store import Outcome, connect
from fake_claude import FakeClaude, Reply

pytestmark = pytest.mark.slow  # uses Postgres

Freeze = Callable[[Path, str], None]
ROOT = Path(__file__).parent.parent


@pytest.fixture
def data(tmp_path: Path, freeze: Freeze) -> Path:
    path = tmp_path / "titanic.csv"
    path.write_bytes(b"age,survived\n" + b"22,0\n38,1\n40,1\n" * 4)
    freeze(path, "survived")
    return path


def mlteam(*args: str) -> Result:
    return CliRunner().invoke(app, args)


def mlteam_run(data: Path, *extra: str) -> Result:
    return mlteam("run", "--data", str(data), "--brief", "Predict survival", *extra)


def query(db: Engine, sql: str, **params: Any) -> list[dict[str, Any]]:
    with db.connect() as connection:
        return [dict(row) for row in connection.execute(text(sql), params).mappings()]


def records(db: Engine) -> list[dict[str, Any]]:
    """Every attempt with its logical job and experiment, oldest first."""
    return query(
        db,
        """
        SELECT r.id AS run_id, e.id AS experiment_id, e.number AS experiment, e.hypothesis,
               e.parent_id, e.status::text AS experiment_status, j.id AS job_id, j.fold, j.seed,
               j.status::text AS job_status, a.number AS attempt, a.state::text AS state,
               a.submission_id, a.backend_id, a.reason
        FROM runs r
        JOIN experiments e ON e.run_id = r.id
        JOIN logical_jobs j ON j.experiment_id = e.id
        JOIN attempts a ON a.logical_job_id = j.id
        ORDER BY a.number
        """,
    )


def test_a_run_is_one_experiment_with_one_logical_job(
    db: Engine, runs_root: Path, data: Path
) -> None:
    result = mlteam_run(data, "--seed", "7")

    assert result.exit_code == 0, result.output
    [record] = records(db)
    [run] = query(db, "SELECT * FROM runs")
    assert record["run_id"] == run["id"]
    assert (record["experiment"], record["hypothesis"], record["parent_id"]) == (1, "h000", None)
    assert (record["fold"], record["seed"]) == (0, 7)
    assert (record["attempt"], record["state"]) == (1, "finished")
    assert (record["experiment_status"], record["job_status"]) == ("evaluated", "finished")
    assert record["submission_id"] == f"mlteam-{run['id']}-x1-f0-s7-a1"
    assert record["backend_id"] is not None

    [result_row] = query(db, "SELECT * FROM results")
    assert result_row["logical_job_id"] == record["job_id"]
    assert result_row["package"] == run["package"]
    assert result_row["authoritative"] is True

    [reservation] = query(db, "SELECT * FROM reservations")
    assert reservation["state"] == "settled"
    assert reservation["settled_usd"] == 0
    assert reservation["closed_at"] is not None
    assert "Outcome: evaluated" in result.output


def test_a_retry_adds_an_attempt_under_the_same_logical_job(
    db: Engine, runs_root: Path, data: Path
) -> None:
    code = "import sys; sys.exit(3)"
    failed = mlteam_run_with_step(data, code)
    assert failed.exit_code == 1, failed.output
    [first] = records(db)
    assert (first["state"], first["experiment_status"]) == ("failed", "implementation_failed")
    assert first["reason"] == "exited with code 3"

    retried = mlteam_run(data, "--retry")

    assert retried.exit_code == 0, retried.output
    earlier, latest = records(db)
    # The first attempt is kept as it ended.
    for field in ("attempt", "state", "submission_id", "backend_id", "reason"):
        assert earlier[field] == first[field]
    # Same experiment and logical job: the attempt number is not part of the key.
    for field in ("run_id", "experiment_id", "job_id", "fold", "seed"):
        assert latest[field] == first[field]
    assert (latest["attempt"], latest["state"]) == (2, "finished")
    assert latest["submission_id"] == first["submission_id"].removesuffix("-a1") + "-a2"
    assert (latest["experiment_status"], latest["job_status"]) == ("evaluated", "finished")
    [run] = query(db, "SELECT attempt, status FROM runs")
    assert (run["attempt"], run["status"]) == (2, "succeeded")
    assert len(query(db, "SELECT 1 FROM reservations WHERE state = 'settled'")) == 2


def mlteam_run_with_step(data: Path, code: str) -> Result:
    from agentic_ml_team import execution

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-c", code))
        return mlteam_run(data)


def execute(db: Engine, sql: str, **params: Any) -> None:
    with db.begin() as connection:
        connection.execute(text(sql), params)


ADD_RESULT = (
    "INSERT INTO results (logical_job_id, attempt_id, package, authoritative) "
    "SELECT logical_job_id, id, :package, :authoritative FROM attempts WHERE number = :number"
)


def test_postgres_refuses_a_second_authoritative_result(
    db: Engine, runs_root: Path, data: Path
) -> None:
    failed = mlteam_run_with_step(data, "import sys; sys.exit(1)")
    assert failed.exit_code == 1, failed.output
    # A second attempt, as a supervisor that took over would add.
    execute(
        db,
        "INSERT INTO attempts (id, logical_job_id, number, state, submission_id) "
        "SELECT :id, logical_job_id, 2, 'finished', 'second' FROM attempts",
        id=uuid4(),
    )
    execute(db, ADD_RESULT, package="sha256:first", authoritative=True, number=1)

    with pytest.raises(IntegrityError, match="uq_results_one_authoritative"):
        execute(db, ADD_RESULT, package="sha256:second", authoritative=True, number=2)

    # A late output is kept for the record, as long as it does not count.
    execute(db, ADD_RESULT, package="sha256:second", authoritative=False, number=2)
    found = query(db, "SELECT package FROM results WHERE authoritative")
    assert found == [{"package": "sha256:first"}]


def test_a_logical_job_has_one_active_attempt_and_one_key(
    db: Engine, runs_root: Path, data: Path
) -> None:
    failed = mlteam_run_with_step(data, "import sys; sys.exit(1)")
    assert failed.exit_code == 1, failed.output
    [record] = records(db)

    with pytest.raises(IntegrityError, match="uq_logical_jobs_key"):
        execute(
            db,
            "INSERT INTO logical_jobs (id, experiment_id, fold, seed) "
            "VALUES (:id, :experiment, :fold, :seed)",
            id=uuid4(),
            experiment=record["experiment_id"],
            fold=record["fold"],
            seed=record["seed"],
        )
    add_attempt = (
        "INSERT INTO attempts (id, logical_job_id, number, state, submission_id) "
        "VALUES (:id, :job, :number, 'queued', :submission)"
    )
    execute(db, add_attempt, id=uuid4(), job=record["job_id"], number=2, submission="b")
    with pytest.raises(IntegrityError, match="uq_attempts_one_active"):
        execute(db, add_attempt, id=uuid4(), job=record["job_id"], number=3, submission="c")


def test_statuses_are_an_enum(db: Engine) -> None:
    [row] = query(db, "SELECT enum_range(NULL::outcome)::text[] AS values")
    assert set(row["values"]) == {outcome.value for outcome in Outcome}
    for required in (
        "rejected",
        "implementation_failed",
        "invalid_package",
        "infrastructure_failed",
        "evaluation_failed",
    ):
        assert required in row["values"]
    with pytest.raises(DBAPIError, match="invalid input value for enum outcome"):
        query(db, "SELECT 'failed'::outcome")
    [states] = query(db, "SELECT enum_range(NULL::attempt_state)::text[] AS values")
    assert states["values"] == ["queued", "running", "unknown", "finished", "failed", "lost"]


def test_reservations_close_only_by_settling_or_reconciling(
    db: Engine, runs_root: Path, data: Path
) -> None:
    failed = mlteam_run_with_step(data, "import sys; sys.exit(1)")
    assert failed.exit_code == 1, failed.output
    [reservation] = query(db, "SELECT * FROM reservations")
    assert (reservation["state"], reservation["usd"]) == ("settled", 0)
    [states] = query(db, "SELECT enum_range(NULL::reservation_state)::text[] AS values")
    assert states["values"] == ["open", "settled", "reconciled"]

    with pytest.raises(IntegrityError, match="ck_reservations_closed"):
        execute(db, "UPDATE reservations SET state = 'open'")
    # Reconciling names who did it and why.
    reconcile = "UPDATE reservations SET state = 'reconciled', closed_by = :by, reason = :reason"
    with pytest.raises(IntegrityError, match="ck_reservations_reconciled"):
        execute(db, reconcile, by="pallav", reason=None)
    execute(db, reconcile, by="pallav", reason="charge confirmed")


def test_an_unusable_agent_reply_is_an_implementation_failure(
    db: Engine, runs_root: Path, data: Path, claude: FakeClaude
) -> None:
    # The baseline builder never gives a usable reply, so the job is never submitted.
    claude.script("baseline", *[Reply({"strategy": "mean", "reason": "x"})] * 3)
    assert mlteam_run(data).exit_code == 1
    [record] = records(db)
    assert (record["state"], record["backend_id"]) == ("failed", None)
    assert record["experiment_status"] == record["job_status"] == "implementation_failed"
    assert query(db, "SELECT * FROM reservations") == []

    run_key = query(db, "SELECT run_key FROM runs")[0]["run_key"]
    status = mlteam("status", run_key)
    assert "Outcome: implementation_failed" in status.output


def test_validation_failure_is_not_a_rejection(
    db: Engine, runs_root: Path, data: Path, tmp_path: Path
) -> None:
    package = tmp_path / "package"
    package.mkdir()
    (package / "requirements.txt").write_text("")
    (package / "predict.py").write_text("raise SystemExit('no predictions')\n")

    result = mlteam_run(data, "--package", str(package))

    assert result.exit_code == 1, result.output
    [record] = records(db)
    # The job ran and left its package. Nothing says yet whether the package or the evaluator is
    # to blame for the failed evaluation, and it is not a rejected hypothesis either way.
    assert (record["state"], record["job_status"]) == ("finished", "finished")
    assert record["experiment_status"] == "undetermined"
    assert record["experiment_status"] != "rejected"
    assert len(query(db, "SELECT 1 FROM results WHERE authoritative")) == 1


def test_a_reservation_is_settled_at_what_the_job_cost(
    db: Engine, runs_root: Path, data: Path
) -> None:
    from agentic_ml_team import execution

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-c", "import time; time.sleep(5)"))
        patch.setenv("MLTEAM_DOCKER_USD_PER_HOUR", "3.6")
        started = mlteam_run(data)
    assert started.exit_code == 0, started.output
    [reservation] = query(db, "SELECT * FROM reservations")
    [attempt] = query(db, "SELECT cost_usd FROM attempts")
    # Reserved for the whole time limit, settled at what the job cost.
    assert reservation["usd"] == Decimal("1.8")  # 30 minutes at $3.60 an hour
    assert reservation["state"] == "settled"
    assert reservation["settled_usd"] == attempt["cost_usd"] > 0


# Migrating runs recorded before this change.


@pytest.fixture
def old_schema(postgres_server: URL) -> Iterator[Engine]:
    """A throwaway database at the revision before job records."""
    server = postgres_server
    name = f"mlteam_test_{uuid4().hex}"
    url = server.set(database=name).render_as_string(hide_password=False)
    admin = connect(server.render_as_string(hide_password=False)).execution_options(
        isolation_level="AUTOCOMMIT"
    )
    with admin.connect() as connection:
        connection.execute(text(f"CREATE DATABASE {name}"))
    engine = connect(url)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("MLTEAM_DATABASE_URL", url)
            command.upgrade(Config(ROOT / "alembic.ini"), "0005")
            yield engine
    finally:
        engine.dispose()
        with admin.connect() as connection:
            connection.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
        admin.dispose()


OLD_RUNS = [
    # status, attempt, reason, job ID, package, validation score
    ("created", 1, None, None, None, False),
    ("running", 1, None, "abc123", None, False),
    ("succeeded", 2, None, "def456", "sha256:pkg", True),
    ("succeeded", 1, None, "ghi789", None, False),
    ("failed", 1, "exited with code 1", "jkl012", None, False),
    ("failed", 1, "reached the run cap of $3.00", "mno345", None, False),
    ("cancelled", 3, "cancelled by the user", "pqr678", None, False),
]


def test_migration_moves_existing_runs(old_schema: Engine) -> None:
    ids = {}
    with old_schema.begin() as connection:
        for number, (status, attempt, reason, job, package, scored) in enumerate(OLD_RUNS):
            run_id = uuid4()
            ids[status, attempt, reason] = run_id
            connection.execute(
                text(
                    "INSERT INTO runs (id, run_key, data_hash, brief, budget_usd, attempt, "
                    "status, status_reason, job_id, package) VALUES (:id, :key, 'h', 'b', 5, "
                    ":attempt, :status, :reason, :job, :package)"
                ),
                {
                    "id": run_id,
                    "key": f"titanic@abcdef12/h00{number}/s{40 + number}/full",
                    "attempt": attempt,
                    "status": status,
                    "reason": reason,
                    "job": job,
                    "package": package,
                },
            )
            connection.execute(
                text(
                    "INSERT INTO costs (run_id, attempt, month, kind, usd) "
                    "VALUES (:id, :attempt, '2026-12-01', 'compute', 0.25)"
                ),
                {"id": run_id, "attempt": attempt},
            )
            if scored:
                connection.execute(
                    text(
                        "INSERT INTO scores (run_id, split, data_hash, package, metric, value) "
                        "VALUES (:id, 'validation', 'h', :package, 'accuracy', 0.8)"
                    ),
                    {"id": run_id, "package": package},
                )

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MLTEAM_DATABASE_URL", old_schema.url.render_as_string(hide_password=False))
        command.upgrade(Config(ROOT / "alembic.ini"), "0006")

    every = records(old_schema)
    # Ordered by attempt number, so each run's latest attempt comes last.
    latest = {row["run_id"]: row for row in every}
    assert set(latest) == set(ids.values())
    expected = {
        ("created", 1, None): ("pending", "pending", "queued"),
        ("running", 1, None): ("running", "running", "running"),
        ("succeeded", 2, None): ("evaluated", "finished", "finished"),
        ("succeeded", 1, None): ("finished", "finished", "finished"),
        ("failed", 1, "exited with code 1"): ("undetermined", "undetermined", "failed"),
        ("failed", 1, "reached the run cap of $3.00"): ("stopped", "stopped", "failed"),
        ("cancelled", 3, "cancelled by the user"): ("cancelled", "cancelled", "failed"),
    }
    for old, (experiment, job, state) in expected.items():
        row = latest[ids[old]]
        assert (row["experiment_status"], row["job_status"], row["state"]) == (
            experiment,
            job,
            state,
        ), old
        assert row["attempt"] == old[1]
        assert row["submission_id"] == f"mlteam-{ids[old]}-{old[1]}"
        assert row["fold"] == 0

    cancelled_id = ids["cancelled", 3, "cancelled by the user"]
    cancelled = [row for row in every if row["run_id"] == cancelled_id]
    assert [(row["attempt"], row["state"]) for row in cancelled] == [
        (1, "failed"),
        (2, "failed"),
        (3, "failed"),
    ]
    assert {row["experiment_id"] for row in cancelled} == {cancelled[0]["experiment_id"]}
    assert {row["job_id"] for row in cancelled} == {cancelled[0]["job_id"]}
    running = latest[ids["running", 1, None]]
    assert running["backend_id"] == "abc123"
    assert running["seed"] == 41
    assert running["hypothesis"] == "h001"

    [result] = query(old_schema, "SELECT * FROM results")
    assert result["package"] == "sha256:pkg"
    assert result["authoritative"] is True
    assert result["logical_job_id"] == latest[ids["succeeded", 2, None]]["job_id"]
    queued = "SELECT cost_usd FROM attempts WHERE state = 'queued'"
    assert query(old_schema, queued) == [{"cost_usd": Decimal("0.25")}]
    assert "job_id" not in query(old_schema, "SELECT * FROM runs")[0]

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MLTEAM_DATABASE_URL", old_schema.url.render_as_string(hide_password=False))
        command.downgrade(Config(ROOT / "alembic.ini"), "0005")
    jobs = {row["id"]: row["job_id"] for row in query(old_schema, "SELECT id, job_id FROM runs")}
    assert jobs[ids["running", 1, None]] == "abc123"
    assert jobs[ids["cancelled", 3, "cancelled by the user"]] == "pqr678"


def test_proposals_migration_can_be_undone_and_keeps_the_compact_view(
    old_schema: Engine,
) -> None:
    def view() -> str:
        [row] = query(old_schema, "SELECT pg_get_viewdef('notebook_compact'::regclass) AS sql")
        return str(row["sql"])

    with pytest.MonkeyPatch.context() as patch:
        url = old_schema.url.render_as_string(hide_password=False)
        patch.setenv("MLTEAM_DATABASE_URL", url)
        config = Config(ROOT / "alembic.ini")
        command.upgrade(config, "0011")
        before = view()
        command.upgrade(config, "0012")
        assert view() != before
        command.downgrade(config, "0011")
        assert view() == before
        command.upgrade(config, "0012")


def test_builds_migration_can_be_undone_after_a_build(old_schema: Engine) -> None:
    ids = {name: uuid4() for name in ("run", "experiment", "job", "attempt")}

    def view() -> str:
        [row] = query(old_schema, "SELECT pg_get_viewdef('notebook_compact'::regclass) AS sql")
        return str(row["sql"])

    with pytest.MonkeyPatch.context() as patch:
        url = old_schema.url.render_as_string(hide_password=False)
        patch.setenv("MLTEAM_DATABASE_URL", url)
        config = Config(ROOT / "alembic.ini")
        command.upgrade(config, "0012")
        before = view()
        command.upgrade(config, "0013")
        for sql in (
            "INSERT INTO runs (id, run_key, data_hash, brief, budget_usd) "
            "VALUES (:run, 'k', 'h', 'b', 5)",
            "INSERT INTO experiments (id, run_id, number, hypothesis, status) "
            "VALUES (:experiment, :run, 1, 'h', 'implementation_failed')",
            "INSERT INTO logical_jobs (id, experiment_id, split, fold, seed) "
            "VALUES (:job, :experiment, 'build', 0, 0)",
            "INSERT INTO attempts (id, logical_job_id, number, submission_id) "
            "VALUES (:attempt, :job, 1, 's')",
            "INSERT INTO builds (attempt_id, files, diff, summary) "
            "VALUES (:attempt, '{}', 'd', 's')",
            "INSERT INTO notebook_entries (experiment_id, attempt, kind, step, status, summary) "
            "VALUES (:experiment, 1, 'result', 'build', 'implementation_failed', 'broken')",
        ):
            used = {name: value for name, value in ids.items() if f":{name}" in sql}
            execute(old_schema, sql, **used)
        # An experiment that never got to a holdout job shows why it failed.
        assert query(old_schema, "SELECT reason FROM notebook_compact") == [{"reason": "broken"}]
        command.downgrade(config, "0012")
        assert view() == before
    assert query(old_schema, "SELECT id FROM attempts") == []
    assert query(old_schema, "SELECT id FROM experiments") == [{"id": ids["experiment"]}]


def test_final_refit_migration_can_be_undone_after_a_refit(old_schema: Engine) -> None:
    ids = {name: uuid4() for name in ("run", "experiment", "job", "attempt")}
    with pytest.MonkeyPatch.context() as patch:
        url = old_schema.url.render_as_string(hide_password=False)
        patch.setenv("MLTEAM_DATABASE_URL", url)
        config = Config(ROOT / "alembic.ini")
        command.upgrade(config, "0016")
        for sql in (
            "INSERT INTO runs (id, run_key, data_hash, brief, budget_usd) "
            "VALUES (:run, 'k', 'h', 'b', 5)",
            "INSERT INTO experiments (id, run_id, number, hypothesis, status) "
            "VALUES (:experiment, :run, 2, 'h', 'accepted')",
            "INSERT INTO logical_jobs (id, experiment_id, split, fold, seed) "
            "VALUES (:job, :experiment, 'final', 0, 0)",
            "INSERT INTO attempts (id, logical_job_id, number, submission_id) "
            "VALUES (:attempt, :job, 1, 's')",
            "INSERT INTO results (logical_job_id, attempt_id, package, authoritative) "
            "VALUES (:job, :attempt, 'p', true)",
            "INSERT INTO trainings (attempt_id, preset, time_limit_s, dropped_columns, reason) "
            "VALUES (:attempt, 'medium_quality', 60, '[]', 'r')",
            "INSERT INTO reservations (attempt_id, run_id, usd) VALUES (:attempt, :run, 0)",
        ):
            used = {name: value for name, value in ids.items() if f":{name}" in sql}
            execute(old_schema, sql, **used)
        command.downgrade(config, "0015")
    for table in ("logical_jobs", "attempts", "results", "trainings", "reservations"):
        assert query(old_schema, f"SELECT 1 FROM {table}") == [], table
    assert query(old_schema, "SELECT id FROM experiments") == [{"id": ids["experiment"]}]


def test_openings_migration_counts_an_old_test_score_as_the_opening(old_schema: Engine) -> None:
    ids = {name: uuid4() for name in ("old", "later", "first", "second")}
    score = (
        "INSERT INTO scores (run_id, split, data_hash, package, metric, value) "
        "VALUES (:run, :split, :data, 'p', :metric, :value)"
    )

    def add(run: str, split: str, data: str, metric: str, value: float) -> None:
        execute(old_schema, score, run=ids[run], split=split, data=data, metric=metric, value=value)

    def tests() -> list[tuple[Any, ...]]:
        found = query(
            old_schema,
            "SELECT run_id, data_hash, metric, value FROM scores WHERE split = 'test' "
            "ORDER BY data_hash, run_id, metric",
        )
        return [tuple(row.values()) for row in found]

    with pytest.MonkeyPatch.context() as patch:
        url = old_schema.url.render_as_string(hide_password=False)
        patch.setenv("MLTEAM_DATABASE_URL", url)
        config = Config(ROOT / "alembic.ini")
        command.upgrade(config, "0020")
        for data in ("opened", "sealed"):
            execute(
                old_schema,
                "INSERT INTO evaluation_rules (data_hash, target, metric, seed, manifest_hash, "
                "training_hash) VALUES (:data, 'y', 'roc_auc', 1, 'm', 't')",
                data=data,
            )
        for number, name in enumerate(ids):
            execute(
                old_schema,
                "INSERT INTO runs (id, run_key, data_hash, brief, budget_usd) "
                "VALUES (:run, :key, :data, 'b', 5)",
                run=ids[name], key=f"k{number}", data="opened" if number < 2 else "sealed",
            )  # fmt: skip
        add("old", "validation", "opened", "roc_auc", 0.7)
        add("old", "test", "opened", "roc_auc", 0.8)
        before = query(old_schema, "SELECT * FROM scores ORDER BY split")

        command.upgrade(config, "0021")

        # The score is as it was, and its data's test set counts as opened then.
        after = query(old_schema, "SELECT * FROM scores ORDER BY split")
        assert after == [{**row, "row_losses": None} for row in before]
        [opening] = query(old_schema, "SELECT * FROM test_openings")
        assert opening == {
            "data_hash": "opened",
            "opened_at": before[0]["created_at"],
            "transaction_id": None,
        }
        # Today's code reads today's schema.
        command.upgrade(config, "head")
        with Session(old_schema) as session, pytest.raises(ScoringError, match=r"roc_auc 0\.8 for"):
            _refuse_if_opened(session, "opened")
        with Session(old_schema) as session:
            _refuse_if_opened(session, "sealed")
        command.downgrade(config, "0021")
        assert query(old_schema, "SELECT * FROM scores ORDER BY split") == after
        for run, data in (("old", "opened"), ("later", "opened"), ("first", "sealed")):
            with pytest.raises(IntegrityError, match="only in the transaction that opens"):
                add(run, "test", data, "log_loss", 0.4)
        with pytest.raises(IntegrityError, match="pk_test_openings"):
            execute(old_schema, "INSERT INTO test_openings (data_hash) VALUES ('opened')")
        with pytest.raises(IntegrityError, match="uq_scores_one_validation_score"):
            add("old", "validation", "opened", "accuracy", 0.7)

        # The old schema keeps one score of an opening, in the frozen metric. That closes it too.
        with old_schema.begin() as connection:
            connection.execute(text("INSERT INTO test_openings (data_hash) VALUES ('sealed')"))
            for run in ("first", "second"):
                for metric, value in (("roc_auc", 0.9), ("log_loss", 0.3), ("accuracy", 0.8)):
                    values = {"split": "test", "data": "sealed", "metric": metric, "value": value}
                    connection.execute(text(score), {"run": ids[run], **values})
        command.downgrade(config, "0020")
        kept = min(ids["first"], ids["second"])
        one_each = [(ids["old"], "opened", "roc_auc", 0.8), (kept, "sealed", "roc_auc", 0.9)]
        assert tests() == one_each
        with pytest.raises(IntegrityError, match="uq_scores_one_test_score"):
            add("later", "test", "opened", "roc_auc", 0.9)

        command.upgrade(config, "0021")
        assert tests() == one_each
        opened = query(old_schema, "SELECT data_hash FROM test_openings ORDER BY data_hash")
        assert [row["data_hash"] for row in opened] == ["opened", "sealed"]

        # An opening that the old schema could not hold is not forgotten.
        execute(old_schema, "INSERT INTO test_openings (data_hash) VALUES ('no score')")
        with pytest.raises(DBAPIError, match="opened without a score"):
            command.downgrade(config, "0020")


def test_baseline_test_scores_are_not_taken_for_the_champions(old_schema: Engine) -> None:
    run = uuid4()
    with pytest.MonkeyPatch.context() as patch:
        url = old_schema.url.render_as_string(hide_password=False)
        patch.setenv("MLTEAM_DATABASE_URL", url)
        config = Config(ROOT / "alembic.ini")
        command.upgrade(config, "0024")
        execute(
            old_schema,
            "INSERT INTO evaluation_rules (data_hash, target, metric, seed, manifest_hash, "
            "training_hash) VALUES ('d', 'relevance', 'ndcg_at_10', 1, 'm', 't')",
        )
        execute(
            old_schema,
            "INSERT INTO runs (id, run_key, data_hash, brief, budget_usd) "
            "VALUES (:run, 'k', 'd', 'b', 5)",
            run=run,
        )
        with old_schema.begin() as connection:
            connection.execute(text("INSERT INTO test_openings (data_hash) VALUES ('d')"))
            for of_baseline, value in ((False, 0.5), (True, 0.4)):
                connection.execute(
                    text(
                        "INSERT INTO scores (run_id, split, data_hash, package, metric, value, "
                        "of_baseline) VALUES (:run, 'test', 'd', 'p', 'ndcg_at_10', :value, :of)"
                    ),
                    {"run": run, "value": value, "of": of_baseline},
                )

        # The old schema cannot tell them apart, so it is refused and nothing is lost.
        with pytest.raises(DBAPIError, match="test scores of baselines"):
            command.downgrade(config, "0023")
        kept = query(old_schema, "SELECT of_baseline, value FROM scores ORDER BY value")
        assert [tuple(row.values()) for row in kept] == [(True, 0.4), (False, 0.5)]


def test_explanation_kind_migration_keeps_old_proposals_open(old_schema: Engine) -> None:
    ids = {name: uuid4() for name in ("run", "experiment", "proposal")}
    old = {
        "hypothesis": "h",
        "change": {"type": "other", "description": "d"},
        "competing_explanation": "c",
        "disproof": "d",
        "finding_ids": [],
    }

    def stored() -> dict[str, Any]:
        [row] = query(old_schema, "SELECT draft FROM proposals")
        return dict(row["draft"])

    with pytest.MonkeyPatch.context() as patch:
        url = old_schema.url.render_as_string(hide_password=False)
        patch.setenv("MLTEAM_DATABASE_URL", url)
        config = Config(ROOT / "alembic.ini")
        command.upgrade(config, "0013")
        for sql in (
            "INSERT INTO runs (id, run_key, data_hash, brief, budget_usd) "
            "VALUES (:run, 'k', 'h', 'b', 5)",
            "INSERT INTO experiments (id, run_id, number, hypothesis, status) "
            "VALUES (:experiment, :run, 1, 'h', 'evaluated')",
            "INSERT INTO proposals (id, run_id, number, round, turn, parent_id, type, hypothesis, "
            "draft, config, cost_usd, gated_actions) VALUES (:proposal, :run, 1, 1, 1, "
            ":experiment, 'other', 'h', CAST(:draft AS jsonb), '{}', 0, '{}')",
        ):
            values = {**ids, "draft": json.dumps(old)}
            used = {name: value for name, value in values.items() if f":{name}" in sql}
            execute(old_schema, sql, **used)
        command.upgrade(config, "0014")
        # The ML engineer and the lead read recorded drafts, so an old one must still be valid.
        assert ProposalDraft.model_validate(stored()).explanation_open
        command.downgrade(config, "0013")
        assert stored() == old


def test_migration_adds_lineage_and_can_be_undone_after_cross_validation(
    old_schema: Engine,
) -> None:
    ids = {name: uuid4() for name in ("run", "experiment", "holdout", "fold", "a1", "a2")}

    def migrate(step: Callable[[Config, str], None], revision: str) -> None:
        with pytest.MonkeyPatch.context() as patch:
            url = old_schema.url.render_as_string(hide_password=False)
            patch.setenv("MLTEAM_DATABASE_URL", url)
            step(Config(ROOT / "alembic.ini"), revision)

    migrate(command.upgrade, "0009")
    for sql in (
        "INSERT INTO evaluation_rules (data_hash, target, metric, seed, manifest_hash, "
        "training_hash, test_hash, n_folds, n_seeds, folds_hash) "
        "VALUES ('h', 'y', 'accuracy', 1, 'm', 't', 'sealed', 5, 5, 'folds')",
        "INSERT INTO runs (id, run_key, data_hash, brief, budget_usd) "
        "VALUES (:run, 'k', 'h', 'b', 5)",
        "INSERT INTO experiments (id, run_id, number, hypothesis) "
        "VALUES (:experiment, :run, 1, 'h000')",
        "INSERT INTO logical_jobs (id, experiment_id, fold, seed) "
        "VALUES (:holdout, :experiment, 0, 0)",
        "INSERT INTO attempts (id, logical_job_id, number, submission_id) "
        "VALUES (:a1, :holdout, 1, 's1')",
    ):
        with old_schema.begin() as connection:
            used = {name: value for name, value in ids.items() if f":{name}" in sql}
            connection.execute(text(sql), used)

    migrate(command.upgrade, "0010")

    [experiment] = query(old_schema, "SELECT * FROM experiments")
    lineage = [experiment[name] for name in ("data_hash", "folds_hash", "test_hash")]
    assert lineage == ["h", "folds", "sealed"]
    assert query(old_schema, "SELECT split FROM logical_jobs") == [{"split": "holdout"}]
    # Fold 0 with seed 0 is another job than the holdout one with seed 0.
    execute(
        old_schema,
        "INSERT INTO logical_jobs (id, experiment_id, split, fold, seed) "
        "VALUES (:fold, :experiment, 'cv', 0, 0)",
        fold=ids["fold"],
        experiment=ids["experiment"],
    )
    execute(
        old_schema,
        "INSERT INTO attempts (id, logical_job_id, number, submission_id) "
        "VALUES (:a2, :fold, 1, 's2')",
        a2=ids["a2"],
        fold=ids["fold"],
    )

    migrate(command.downgrade, "0009")

    assert query(old_schema, "SELECT id FROM logical_jobs") == [{"id": ids["holdout"]}]
    assert query(old_schema, "SELECT id FROM attempts") == [{"id": ids["a1"]}]
