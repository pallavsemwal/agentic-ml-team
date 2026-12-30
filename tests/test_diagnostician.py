"""The diagnostician on a champion recorded in Postgres, with scripted Claude replies."""

from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from agentic_ml_team import diagnostics
from agentic_ml_team.cli import app
from agentic_ml_team.diagnostician import Diagnosis, run_node
from agentic_ml_team.diagnostics import Options, Report
from agentic_ml_team.frozen import development_folds, require_rules
from agentic_ml_team.llm import InvalidOutput, Llm, LlmAccess
from agentic_ml_team.metrics import ROW_LOSSES
from agentic_ml_team.run_key import hash_data
from agentic_ml_team.scoring import ScoringError
from agentic_ml_team.store import (
    Attempt,
    AttemptState,
    Champion,
    Experiment,
    FoldPrediction,
    JobSplit,
    LogicalJob,
    Result,
    RowLoss,
    Run,
    Training,
)
from fake_claude import FakeClaude, Reply

pytestmark = pytest.mark.slow  # uses Postgres

ROWS, SEEDS = 500, 2
MODEL = "claude-sonnet-5-5"


@pytest.fixture
def data(tmp_path: Path, runs_root: Path, freeze: Callable[[Path, str], None]) -> Path:
    rng = np.random.default_rng(0)
    path = tmp_path / "titanic.parquet"
    city = rng.choice(["Oslo", "Rome", "Lima"], ROWS)
    table = pa.table({"city": city, "id": np.arange(ROWS), "survived": rng.integers(0, 2, ROWS)})
    pq.write_table(table, path)
    freeze(path, "survived")
    return path


@pytest.fixture
def run(db: Engine, data: Path, runs_root: Path) -> Run:
    """A run whose champion is good everywhere but in Rome, where it guesses."""
    table = pq.read_table(data)
    truth = table.column("survived").to_numpy()
    rome = np.array(table.column("city").to_pylist()) == "Rome"
    run = Run(
        id=uuid4(), run_key="titanic/made-up", data_hash=hash_data(data), brief="b",
        budget_usd=Decimal(1), status="succeeded",
    )  # fmt: skip
    experiment = Experiment(id=uuid4(), run_id=run.id, number=1, hypothesis="h")
    with Session(db, expire_on_commit=False) as session, session.begin():
        session.add(run)
        session.flush()
        session.add(experiment)
        session.flush()
        rules = require_rules(session, run.data_hash)
        folds = development_folds(data.parent / "evaluation", rules)
        assert rules.n_folds is not None
        for seed in range(SEEDS):
            for fold in range(rules.n_folds):
                rows = folds.rows_in(fold)
                right = np.where(rome[rows], 0.5 + 0.01 * seed, 0.9)
                positive = np.where(truth[rows] == 1, right, 1 - right)
                probabilities = np.column_stack([1 - positive, positive])
                _record(session, experiment.id, fold, seed, rows, truth[rows], probabilities)
        session.add(Champion(run_id=run.id, number=1, experiment_id=experiment.id))
        job = LogicalJob(
            id=uuid4(), experiment_id=experiment.id, split=JobSplit.HOLDOUT, fold=0, seed=0
        )
        attempt = Attempt(
            id=uuid4(), logical_job_id=job.id, number=1, state=AttemptState.FINISHED,
            submission_id=str(uuid4()),
        )  # fmt: skip
        training = Training(
            attempt_id=attempt.id, preset="medium_quality", time_limit_s=60, dropped_columns=[],
            reason="r",
        )  # fmt: skip
        for row in (job, attempt, training):
            session.add(row)
            session.flush()
    return run


def _record(
    session: Session,
    experiment_id: UUID,
    fold: int,
    seed: int,
    rows: np.ndarray,
    truth: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    job = LogicalJob(
        id=uuid4(), experiment_id=experiment_id, split=JobSplit.CV, fold=fold, seed=seed
    )
    session.add(job)
    session.flush()
    attempt = Attempt(
        id=uuid4(), logical_job_id=job.id, number=1, state=AttemptState.FINISHED,
        submission_id=str(uuid4()),
    )  # fmt: skip
    session.add(attempt)
    session.flush()
    result = Result(logical_job_id=job.id, attempt_id=attempt.id, package="p", authoritative=True)
    session.add(result)
    session.flush()
    session.add(
        FoldPrediction(
            result_id=result.id, rows=rows.tolist(), classes=["0", "1"],
            probabilities=probabilities.tolist(),
        )
    )  # fmt: skip
    session.flush()
    for name, loss in ROW_LOSSES.items():
        losses = loss(probabilities, truth).tolist()
        session.add(RowLoss(result_id=result.id, metric=name, losses=losses))


def ask(db: Engine, run: Run, data: Path, **more: Any) -> Diagnosis:
    llm = Llm(db, LlmAccess(), lambda: None)
    return run_node(db, llm, MODEL, run=run, data=data, options=Options(), **more)


def test_node_explains_the_findings_and_hands_them_on(
    db: Engine, run: Run, data: Path, claude: FakeClaude
) -> None:
    saved: list[tuple[UUID, str, dict[str, Any]]] = []
    diagnosis = ask(db, run, data, save=lambda *entry: saved.append(entry))

    assert claude.nodes() == ["diagnose"]
    [failure] = diagnosis.failures
    assert failure.evidence.where == "city = Rome"
    with db.connect() as connection:
        experiment_id = connection.execute(text("SELECT id FROM experiments")).scalar_one()
    assert saved == [(experiment_id, diagnosis.summary, diagnosis.model_dump())]


def test_only_development_rows_are_read(db: Engine, run: Run, data: Path) -> None:
    with Session(db) as session:
        evidence = diagnostics.load(session, run, data)
        folds = development_folds(data.parent / "evaluation", require_rules(session, run.data_hash))
    assert evidence.features.column("id").to_pylist() == folds.rows.tolist()
    assert "survived" not in evidence.features.column_names
    assert len(folds.rows) == ROWS * 0.8
    # Each row's probabilities belong to it: its loss follows from them.
    for seed in range(SEEDS):
        expected = ROW_LOSSES["log_loss"](
            evidence.predictions.probabilities[:, seed], evidence.predictions.truth
        )
        assert evidence.predictions.losses["log_loss"][:, seed] == pytest.approx(expected)


def test_columns_that_the_champion_drops_are_left_out(
    db: Engine, run: Run, data: Path, claude: FakeClaude
) -> None:
    # The model fails in Rome, but no model may use the city.
    with Session(db) as session, session.begin():
        [training] = session.scalars(select(Training))
        training.dropped_columns = [{"name": "city", "reason": "known only afterwards"}]
    with Session(db) as session:
        evidence = diagnostics.load(session, run, data)
    assert evidence.features.column_names == ["id"]
    report = ask(db, run, data).report
    assert not [finding for finding in report.findings if "city" in finding.columns]
    assert isinstance(report, Report)
    assert "city" not in report.not_covered
    assert all("city" not in str(body["messages"]) for _, body in claude.requests)


def test_unusable_reply_is_asked_for_twice_more_and_then_fails(
    db: Engine, run: Run, data: Path, claude: FakeClaude
) -> None:
    unknown = {"summary": "s", "failures": [{"finding_id": "F99", "likely_cause": "c"}]}
    claude.script("diagnose", Reply(unknown), Reply("not JSON"))
    assert ask(db, run, data).failures
    assert len(claude.requests) == 3
    assert "finding_id must be only one of: F1" in str(claude.requests[1][1]["messages"])

    claude.script("diagnose", *[Reply(unknown)] * 3)
    with pytest.raises(InvalidOutput, match="diagnostician"):
        ask(db, run, data)
    assert len(claude.requests) == 6


def test_command_shows_the_findings_and_writes_nothing(
    db: Engine, run: Run, data: Path, claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = CliRunner().invoke(app, ["diagnose", run.run_key, "--data", str(data)])
    assert result.exit_code == 0, result.output
    assert "F1 weak slice: city = Rome" in result.output
    assert claude.requests == []

    monkeypatch.setenv("MLTEAM_DIAGNOSE_MIN_ROWS", "180")  # More than Rome has.
    monkeypatch.setenv("MLTEAM_DIAGNOSE_COMBINE", "1")
    result = CliRunner().invoke(app, ["diagnose", run.run_key, "--data", str(data)])
    assert result.exit_code == 0, result.output
    assert "Rome" not in result.output

    monkeypatch.setenv("MLTEAM_DIAGNOSE_MIN_ROWS", "9")
    result = CliRunner().invoke(app, ["diagnose", run.run_key, "--data", str(data)])
    assert "MLTEAM_DIAGNOSE_MIN_ROWS" in result.output


def test_other_data_or_no_champion_is_refused(
    db: Engine, run: Run, data: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other.parquet"
    pq.write_table(pa.table({"x": [1]}), other)
    with Session(db) as session:
        with pytest.raises(ScoringError, match="not the version"):
            diagnostics.load(session, run, other)
        session.execute(text("DELETE FROM champions"))
        with pytest.raises(ScoringError, match="no champion yet"):
            diagnostics.load(session, run, data)
