"""Freezing how a dataset is evaluated, and recording the scores of runs."""

from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
from sqlalchemy import Engine, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.evaluator import ROW_ID, Evaluator
from agentic_ml_team.frozen import manifest_path, require_rules, training_path
from agentic_ml_team.metrics import METRICS, MetricError
from agentic_ml_team.packages import resolve_package
from agentic_ml_team.run_key import hash_data
from agentic_ml_team.splits import (
    Split,
    load_manifest,
    read_table,
    rows_in,
    write_manifest,
    write_training_rows,
)
from agentic_ml_team.store import EvaluationRules, Run, RunStatus, Score


class ScoringError(MlteamError):
    """A run cannot be scored, for a reason the user can act on."""


@dataclass(frozen=True)
class Outcome:
    score: Score
    created: bool


def freeze_rules(
    engine: Engine, evaluation_dir: Path, *, data: Path, target: str, metric: str, seed: int
) -> tuple[EvaluationRules, bool]:
    """Fix the target, metric and split for a dataset version. They cannot change afterwards."""
    if metric not in METRICS:
        raise ScoringError(f"unknown metric {metric}; choose from {', '.join(METRICS)}")
    data_hash, table = hash_data(data), read_table(data)
    if target not in table.column_names:
        raise ScoringError(f"the data has no column {target}")
    if ROW_ID in table.column_names:
        raise ScoringError(f"the data may not have a column named {ROW_ID}")

    with Session(engine, expire_on_commit=False) as session, session.begin():
        # Holding the new row keeps a second command from writing the manifest too.
        inserted = session.scalars(
            insert(EvaluationRules)
            .values(
                data_hash=data_hash,
                target=target,
                metric=metric,
                seed=seed,
                manifest_hash="",
                training_hash="",
            )
            .on_conflict_do_nothing()
            .returning(EvaluationRules)
        ).one_or_none()
        if inserted is None:
            rules = session.get_one(EvaluationRules, data_hash)
            if (rules.target, rules.metric, rules.seed) != (target, metric, seed):
                raise ScoringError(
                    "this data is already frozen with other rules: "
                    f"target {rules.target}, metric {rules.metric}, seed {rules.seed}"
                )
            return rules, False
        path = manifest_path(evaluation_dir, data_hash)
        inserted.manifest_hash = write_manifest(path, table.num_rows, seed)
        manifest = load_manifest(path, inserted.manifest_hash)
        _check_labels(table.column(target), manifest, inserted)
        training = training_path(evaluation_dir, data_hash)
        inserted.training_hash = write_training_rows(training, table, manifest)
    return inserted, True


def _check_labels(
    labels: pa.ChunkedArray, manifest: pa.ChunkedArray, rules: EvaluationRules
) -> None:
    """Make sure perfect predictions can be scored, so a later failure is the package's."""
    for split in (Split.VALIDATION, Split.TEST):
        truth = labels.take(pa.array(rows_in(manifest, split)))
        try:
            METRICS[rules.metric].score(truth, truth)
        except MetricError as error:
            raise ScoringError(
                f"{rules.metric} does not suit target {rules.target} ({split} rows): {error}"
            ) from error


def score_run(
    engine: Engine,
    evaluation_dir: Path,
    evaluator: Evaluator,
    *,
    run: Run,
    data: Path,
    package: str | None = None,
) -> Outcome:
    """Score the model package a run produced on validation, once.

    If ``package`` is given, it must be that package.
    """
    if run.status != RunStatus.SUCCEEDED:
        raise ScoringError(f"only a run that succeeded can be scored; this one is {run.status}")
    if hash_data(data) != run.data_hash:
        raise ScoringError("the data is not the version this run used")
    with Session(engine, expire_on_commit=False) as session:
        rules = require_rules(session, run.data_hash)
        existing = _find_score(session, run)
    manifest = load_manifest(manifest_path(evaluation_dir, run.data_hash), rules.manifest_hash)
    if run.package is None:
        raise ScoringError("this run did not produce a model package")
    if package is not None and package != run.package:
        raise ScoringError("this run produced a different model package; only that one is scored")
    if existing is not None:
        return Outcome(existing, created=False)

    value = evaluator.score(
        resolve_package(run.package),
        read_table(data),
        rows_in(manifest, Split.VALIDATION),
        rules.target,
        rules.metric,
    )
    with Session(engine, expire_on_commit=False) as session, session.begin():
        created = session.scalars(
            insert(Score)
            .values(
                run_id=run.id,
                split=Split.VALIDATION.value,
                package=run.package,
                metric=rules.metric,
                value=value,
            )
            .on_conflict_do_nothing()
            .returning(Score)
        ).one_or_none()
        if created is not None:
            return Outcome(created, created=True)
        existing = _find_score(session, run)
        assert existing is not None
        return Outcome(existing, created=False)


def _find_score(session: Session, run: Run) -> Score | None:
    return session.scalars(
        select(Score).where(Score.run_id == run.id, Score.split == Split.VALIDATION.value)
    ).one_or_none()
