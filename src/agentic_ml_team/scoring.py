"""Freezing how a dataset is evaluated, and recording the scores of runs."""

from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
from sqlalchemy import Engine, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.evaluator import ROW_ID, Evaluator
from agentic_ml_team.metrics import METRICS, MetricError
from agentic_ml_team.run_key import hash_data
from agentic_ml_team.splits import Split, load_manifest, read_table, rows_in, write_manifest
from agentic_ml_team.store import EvaluationRules, Run, RunStatus, Score


class ScoringError(MlteamError):
    """A run cannot be scored, for a reason the user can act on."""


@dataclass(frozen=True)
class Outcome:
    score: Score
    created: bool


def manifest_path(evaluation_dir: Path, data_hash: str) -> Path:
    return evaluation_dir / data_hash / "split.parquet"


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
            .values(data_hash=data_hash, target=target, metric=metric, seed=seed, manifest_hash="")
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
        _check_labels(table.column(target), path, inserted)
    return inserted, True


def _check_labels(labels: pa.ChunkedArray, path: Path, rules: EvaluationRules) -> None:
    """Make sure perfect predictions can be scored, so a later failure is the package's."""
    manifest = load_manifest(path, rules.manifest_hash)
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
    package: str,
) -> Outcome:
    """Score a run's model package on validation, once."""
    if run.status != RunStatus.SUCCEEDED:
        raise ScoringError(f"only a run that succeeded can be scored; this one is {run.status}")
    with Session(engine, expire_on_commit=False) as session:
        existing = _find_score(session, run)
        rules = session.get(EvaluationRules, run.data_hash)
    if existing is not None:
        return Outcome(_same_package(existing, package), created=False)
    if rules is None:
        raise ScoringError("freeze the evaluation rules for this data first: mlteam freeze")
    if hash_data(data) != run.data_hash:
        raise ScoringError("the data is not the version this run used")

    manifest = load_manifest(manifest_path(evaluation_dir, run.data_hash), rules.manifest_hash)
    value = evaluator.score(
        package, read_table(data), rows_in(manifest, Split.VALIDATION), rules.target, rules.metric
    )
    with Session(engine, expire_on_commit=False) as session, session.begin():
        created = session.scalars(
            insert(Score)
            .values(
                run_id=run.id,
                split=Split.VALIDATION.value,
                package=package,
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
        return Outcome(_same_package(existing, package), created=False)


def _find_score(session: Session, run: Run) -> Score | None:
    return session.scalars(
        select(Score).where(Score.run_id == run.id, Score.split == Split.VALIDATION.value)
    ).one_or_none()


def _same_package(score: Score, package: str) -> Score:
    if score.package != package:
        raise ScoringError("this run already has a validation score from a different model package")
    return score
