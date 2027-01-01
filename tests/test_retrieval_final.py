"""The final test of a retrieval run, on small made-up data. The worker is a stand-in, as in
``test_retrieval_cv``. Postgres is real.
"""

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import Engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from typer.testing import Result

from agentic_ml_team import cli, neural, query_folds, retrieval_cv
from agentic_ml_team.config import load_settings
from agentic_ml_team.cross_validation import hash_files
from agentic_ml_team.frozen import require_rules
from agentic_ml_team.jobs import current
from agentic_ml_team.store import (
    Attempt,
    AttemptState,
    Build,
    Champion,
    Experiment,
    JobSplit,
    LogicalJob,
    Outcome,
    Run,
    Score,
)
from agentic_ml_team.worker import Job
from test_retrieval_cv import SIZES, Jobs, data, mlteam, query, run, worker  # noqa: F401

DEVELOPMENT = SIZES["train"] + SIZES["dev"]
METRICS = {"ndcg_at_10", "recall_at_100"}


@pytest.fixture
def key(db: Engine, worker: Jobs, data: Path) -> str:  # noqa: F811
    """A run whose champion is its baseline."""
    result = run(data)
    assert result.exit_code == 0, result.output
    worker.jobs.clear()
    worker.inputs.clear()
    [found] = query(db, "SELECT run_key FROM runs")
    return str(found["run_key"])


@pytest.fixture
def improved(db: Engine, key: str) -> str:
    """The same run, with a second champion: other settings, and an encoder package of its own."""
    with Session(db) as session, session.begin():
        record = session.scalars(select(Run)).one()
        first = current(session, record.id).experiment
        files = retrieval_cv.baseline_files_of(session, record.id)
        settings = json.loads(files["settings.json"]) | {"epochs": 2, "time_limit_s": 700}
        files["settings.json"] = json.dumps(settings)
        experiment = Experiment(
            id=uuid4(), run_id=record.id, number=2, parent_id=first.id, hypothesis="Two epochs",
            status=Outcome.ACCEPTED, data_hash=record.data_hash, config_hash=hash_files(files),
        )  # fmt: skip
        session.add(experiment)
        session.flush()
        job = LogicalJob(
            id=uuid4(), experiment_id=experiment.id, split=JobSplit.BUILD.value, fold=0, seed=0
        )
        session.add(job)
        session.flush()
        attempt = Attempt(
            id=uuid4(), logical_job_id=job.id, number=1, state=AttemptState.FINISHED,
            submission_id=f"build-{uuid4()}",
        )  # fmt: skip
        session.add(attempt)
        session.flush()
        session.add(
            Build(attempt_id=attempt.id, files=files, diff="", summary="", package="other-encoder")
        )
        session.add(Champion(run_id=record.id, number=2, experiment_id=experiment.id))
    return key


def final_test(key: str, data: Path | None) -> Result:  # noqa: F811
    return mlteam("final-test", key, *(() if data is None else ("--data", str(data))))


def approve(key: str) -> None:
    result = mlteam("approve", key)
    assert result.exit_code == 0, result.output


def said(result: Result) -> str:
    return " ".join(result.output.split())


def opened(db: Engine) -> list[dict[str, Any]]:
    return query(db, "SELECT * FROM test_openings")


def scores_of(db: Engine) -> dict[bool, dict[str, dict[str, Any]]]:
    """By whether they are the baseline's, and by metric."""
    found: dict[bool, dict[str, dict[str, Any]]] = {}
    for row in query(db, "SELECT * FROM scores WHERE split = 'test'"):
        found.setdefault(row["of_baseline"], {})[row["metric"]] = row
    return found


def assert_sealed(db: Engine, worker: Jobs) -> None:  # noqa: F811
    """Nothing was opened or scored, and no job got anything of a test query."""
    assert opened(db) == [] and scores_of(db) == {}
    assert worker.encodings == []
    assert all("test" not in given.replace("pytest", "") for given in worker.inputs)


@pytest.mark.slow
def test_one_approval_opens_it_once_for_champion_and_baseline(
    db: Engine, worker: Jobs, data: Path, improved: str  # noqa: F811
) -> None:  # fmt: skip
    asked = final_test(improved, data)

    # Both are fine-tuned first, on every development query, with their own settings.
    assert asked.exit_code == 1, asked.output
    assert len(worker.fits) == 2
    for fit, epochs, limit_s in zip(worker.fits, (2, 1), (700, 900), strict=True):
        assert fit.package is not None
        settings = json.loads((fit.package / "settings.json").read_text())
        assert (settings["epochs"], settings["seed"]) == (epochs, 0)
        assert fit.limits.timeout_s == limit_s + neural.OVERHEAD_S
        given = worker.inputs[worker.jobs.index(fit)]
        for name in [f"train{n}" for n in range(12)] + [f"dev{n}" for n in range(4)]:
            assert f"'{name}'" in given
    assert_sealed(db, worker)
    assert "needs your approval to open the sealed test set" in said(asked)
    assert "champion 2 (experiment 2), fine-tuned on all 16 development queries" in said(asked)
    assert "together with the run's baseline, champion 1" in said(asked)
    [request] = query(db, "SELECT * FROM decisions")
    assert request["gate"] == "open_test_set"

    approve(improved)
    assert_sealed(db, worker)  # An approval alone opens nothing.
    scored = final_test(improved, data)

    assert scored.exit_code == 0, scored.output
    assert len(worker.fits) == 2  # Not trained again.
    assert [job.image for job in worker.encodings] == ["other-encoder", "encoder-image"]
    assert len(opened(db)) == 1
    found = scores_of(db)
    assert set(found) == {False, True}
    for of_baseline, by_metric in found.items():
        assert set(by_metric) == METRICS
        whose = "Baseline" if of_baseline else "Champion"
        for metric, score in by_metric.items():
            assert len(score["row_losses"]) == SIZES["test"]
            assert score["value"] == pytest.approx(1 - np.mean(score["row_losses"]))
            assert f"{whose}: {metric} on test: {score['value']:.6g}" in scored.output
    assert found[False]["ndcg_at_10"]["package"].startswith("other-encoder with model ")
    assert found[True]["ndcg_at_10"]["package"].startswith("encoder-image with model ")

    # Never again.
    done = len(worker.jobs)
    again = final_test(improved, data)
    assert again.exit_code == 1 and "already scored, and that happens only once" in said(again)
    assert "for the baseline of run" in said(again)
    assert len(worker.jobs) == done and len(opened(db)) == 1


@pytest.mark.slow
def test_scores_are_those_of_an_exact_ranking_of_the_sealed_queries(
    db: Engine, worker: Jobs, data: Path, key: str  # noqa: F811
) -> None:  # fmt: skip
    """A champion that is the baseline is trained, approved and scored alone."""
    asked = final_test(key, data)
    assert "It is the run's baseline too" in said(asked)
    approve(key)
    assert final_test(key, data).exit_code == 0

    assert len(worker.fits) == len(worker.encodings) == 1
    found = scores_of(db)
    assert set(found) == {False}
    [encoding] = worker.encodings
    settings = load_settings()
    executor = cli._executor(settings, db, neural=True)
    with Session(db) as session:
        record = session.scalars(select(Run)).one()
        sealed = query_folds.sealed_queries(
            settings.evaluation_dir.resolve(), require_rules(session, record.data_hash)
        )
    tuned = cli._fine_tune(settings, cli._fine_tune_settings(settings))
    losses = retrieval_cv.query_losses(
        tuned.encoder, "encoder-image", encoding.package, sealed, retrieval_cv.Corpus.read(data)
    )
    assert sealed.num_rows == SIZES["test"]
    for metric, score in found[False].items():
        assert score["row_losses"] == pytest.approx(losses[metric].tolist())

    # The tracker's names keep champion and baseline apart, and it gets no rows.
    kept: dict[str, float] = {}

    class Tracker:
        def publish(self, run: Run, output: Path, scores: dict[str, float]) -> None:
            kept.update(scores)

    executor._tracker = Tracker()
    executor.publish(record)
    assert {name for name in kept if name.startswith("test_")} == {f"test_{m}" for m in METRICS}


@pytest.mark.slow
def test_no_job_gets_a_test_label(
    db: Engine, worker: Jobs, data: Path, improved: str  # noqa: F811
) -> None:  # fmt: skip
    final_test(improved, data)
    approve(improved)
    assert final_test(improved, data).exit_code == 0

    assert len(worker.encodings) == 2
    for job, given in zip(worker.jobs, worker.inputs, strict=True):
        assert job.data != data and data not in job.data.parents
        if job in worker.encodings:
            assert "relevance" not in given and "passage_id" not in given
            assert all(f"test{n}: " in given for n in range(SIZES["test"]))
        else:
            assert "test" not in given.replace("pytest", "")


@pytest.mark.slow
@pytest.mark.parametrize("bad", ["failed", "cut off", "no package", "empty"])
def test_a_bad_refit_asks_for_nothing_and_is_done_again(
    bad: str, db: Engine, worker: Jobs, data: Path, improved: str  # noqa: F811
) -> None:  # fmt: skip
    def spoil(output: Path) -> None:
        if bad == "cut off":
            report = json.loads((output / "mlteam_fit.json").read_text()) | {"cut_off": True}
            (output / "mlteam_fit.json").write_text(json.dumps(report))
        elif bad in ("no package", "empty"):
            (output / "package" / "model.json").unlink()
            if bad == "no package":
                (output / "package").rmdir()

    worker.leave = spoil
    if bad == "failed":
        worker.fail = lambda job: "ran out of memory"
    refused = final_test(improved, data)

    assert refused.exit_code == 1, refused.output
    assert "The test set is still sealed" in said(refused)
    assert query(db, "SELECT 1 FROM decisions") == []
    assert len(worker.fits) == 1  # It stops at the champion.
    assert_sealed(db, worker)

    worker.leave, worker.fail = lambda output: None, lambda job: None
    assert "needs your approval" in said(final_test(improved, data))
    assert len(worker.fits) == 3


@pytest.mark.slow
def test_a_champion_that_was_scored_in_another_way_is_not_tested(
    db: Engine, worker: Jobs, data: Path, improved: str  # noqa: F811
) -> None:  # fmt: skip
    with Session(db) as session, session.begin():
        build = session.scalars(select(Build)).one()
        shorter = build.files["encode.py"].replace("MAX_TOKENS = 512", "MAX_TOKENS = 256")
        build.files = build.files | {"encode.py": shorter}
    refused = final_test(improved, data)

    assert refused.exit_code == 1
    assert "experiment 2 cannot be tested: its encode.py is not the baseline's" in said(refused)
    assert worker.jobs == [] and query(db, "SELECT 1 FROM decisions") == []
    assert_sealed(db, worker)


@pytest.mark.slow
def test_an_approval_does_not_cover_another_model(
    db: Engine, worker: Jobs, data: Path, improved: str  # noqa: F811
) -> None:  # fmt: skip
    """The baseline's model is covered as the champion's is."""
    assert final_test(improved, data).exit_code == 1
    approve(improved)
    (worker.fits[1].output / "package" / "model.json").write_text("3.0")

    changed = final_test(improved, data)

    assert changed.exit_code == 1 and "needs your approval" in said(changed)
    assert len(query(db, "SELECT 1 FROM decisions")) == 2
    assert_sealed(db, worker)


@pytest.mark.slow
def test_a_model_that_cannot_encode_leaves_the_test_set_sealed(
    db: Engine, worker: Jobs, data: Path, improved: str  # noqa: F811
) -> None:  # fmt: skip
    assert final_test(improved, data).exit_code == 1
    approve(improved)

    def second(job: Job) -> str | None:
        return "exited with code 1" if len(worker.encodings) == 2 else None

    worker.fail = second
    failed = final_test(improved, data)

    # The champion was scored by then, and nothing of that is said or kept.
    assert failed.exit_code == 1 and "on test" not in failed.output
    assert opened(db) == [] and scores_of(db) == {}

    worker.fail = lambda job: None
    assert final_test(improved, data).exit_code == 0  # The approval still stands.
    assert len(opened(db)) == 1


@pytest.mark.slow
def test_a_run_that_is_not_ready_is_refused_before_any_job(
    db: Engine, worker: Jobs, data: Path  # noqa: F811
) -> None:  # fmt: skip
    worker.fail = lambda job: "ran out of memory" if len(worker.fits) == 2 else None
    assert run(data).exit_code == 1
    [record] = query(db, "SELECT run_key FROM runs")
    done = len(worker.jobs)

    unfinished = final_test(record["run_key"], data)
    assert unfinished.exit_code == 1
    assert "cross-validation has not finished" in said(unfinished)

    worker.fail = lambda job: None
    assert run(data).exit_code == 0
    trained = len(worker.jobs)
    assert trained > done
    without = final_test(record["run_key"], None)
    assert without.exit_code == 1 and "--data <the run's data folder>" in said(without)
    assert len(worker.jobs) == trained
    assert query(db, "SELECT 1 FROM decisions") == [] and opened(db) == []


@pytest.mark.slow
def test_only_test_scores_can_be_a_baselines(db: Engine, key: str) -> None:
    with Session(db) as session, pytest.raises(IntegrityError, match="ck_scores_baseline_on_test"):
        record = session.scalars(select(Run)).one()
        session.add(
            Score(
                run_id=record.id,
                split="validation",
                data_hash=record.data_hash,
                package="p",
                metric="recall_at_100",
                value=1.0,
                of_baseline=True,
            )
        )
        session.flush()
