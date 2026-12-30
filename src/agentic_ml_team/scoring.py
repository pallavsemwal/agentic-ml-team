"""Freezing how a dataset is evaluated, and recording the scores of runs."""

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import Engine, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agentic_ml_team import jobs, notebook
from agentic_ml_team.approvals import Gate, require_approval
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.evaluator import ROW_ID, Evaluator
from agentic_ml_team.frozen import (
    folds_path,
    manifest_path,
    require_rules,
    sealed_test_set,
    test_set_path,
    training_path,
)
from agentic_ml_team.metrics import METRICS, MetricError
from agentic_ml_team.run_key import hash_data
from agentic_ml_team.splits import (
    Split,
    SplitError,
    assign_folds,
    development_rows,
    load_manifest,
    read_table,
    rows_in,
    write_folds,
    write_manifest,
    write_rows,
)
from agentic_ml_team.store import (
    Champion,
    EvaluationRules,
    Outcome,
    Run,
    RunStatus,
    Score,
    lock_run,
)


class ScoringError(MlteamError):
    """A run cannot be scored, for a reason the user can act on."""


@dataclass(frozen=True)
class Scored:
    score: Score
    created: bool


@dataclass(frozen=True)
class FoldRules:
    """How the development rows are split for cross-validation (D-002)."""

    n_folds: int
    n_seeds: int
    group_column: str | None = None


def freeze_rules(
    engine: Engine,
    evaluation_dir: Path,
    *,
    data: Path,
    target: str,
    metric: str,
    seed: int,
    folds: FoldRules,
) -> tuple[EvaluationRules, bool]:
    """Fix the target, metric, split and folds for a dataset version. They cannot change."""
    if metric not in METRICS:
        raise ScoringError(f"unknown metric {metric}; choose from {', '.join(METRICS)}")
    data_hash, table = hash_data(data), read_table(data)
    if target not in table.column_names:
        raise ScoringError(f"the data has no column {target}")
    if ROW_ID in table.column_names:
        raise ScoringError(f"the data may not have a column named {ROW_ID}")
    _check_group_column(table, target, folds.group_column)

    with Session(engine, expire_on_commit=False) as session, session.begin():
        # Holding the new row keeps a second command from writing the manifests too.
        inserted = session.scalars(
            insert(EvaluationRules)
            .values(
                data_hash=data_hash,
                target=target,
                metric=metric,
                seed=seed,
                manifest_hash="",
                training_hash="",
                n_folds=folds.n_folds,
                n_seeds=folds.n_seeds,
                group_column=folds.group_column,
                folds_hash="",
            )
            .on_conflict_do_nothing()
            .returning(EvaluationRules)
        ).one_or_none()
        if inserted is None:
            rules = session.get_one(EvaluationRules, data_hash)
            if rules.test_hash is None or rules.folds_hash is None:
                # Frozen before test sets were sealed, or before folds were added.
                session.refresh(rules, with_for_update=True)
            _refuse_other_rules(rules, target, metric, seed, folds)
            if rules.test_hash is None or rules.folds_hash is None:
                manifest = load_manifest(
                    manifest_path(evaluation_dir, data_hash), rules.manifest_hash
                )
                if rules.test_hash is None:
                    sealed = test_set_path(evaluation_dir, data_hash)
                    rules.test_hash = write_rows(sealed, table, manifest, Split.TEST)
                if rules.folds_hash is None:
                    rules.n_folds, rules.n_seeds = folds.n_folds, folds.n_seeds
                    rules.group_column = folds.group_column
                    rules.folds_hash = _write_folds(evaluation_dir, table, manifest, rules)
            return rules, False
        path = manifest_path(evaluation_dir, data_hash)
        inserted.manifest_hash = write_manifest(path, table.num_rows, seed)
        manifest = load_manifest(path, inserted.manifest_hash)
        _check_labels(table.column(target), manifest, inserted)
        training = training_path(evaluation_dir, data_hash)
        inserted.training_hash = write_rows(training, table, manifest, Split.TRAIN)
        sealed = test_set_path(evaluation_dir, data_hash)
        inserted.test_hash = write_rows(sealed, table, manifest, Split.TEST)
        inserted.folds_hash = _write_folds(evaluation_dir, table, manifest, inserted)
    return inserted, True


def _check_group_column(table: pa.Table, target: str, group_column: str | None) -> None:
    if group_column is None:
        return
    if group_column not in table.column_names:
        raise ScoringError(f"the data has no group column {group_column}")
    if group_column == target:
        raise ScoringError("the group column cannot be the target")


def _refuse_other_rules(
    rules: EvaluationRules, target: str, metric: str, seed: int, folds: FoldRules
) -> None:
    if (rules.target, rules.metric, rules.seed) != (target, metric, seed):
        raise ScoringError(
            "this data is already frozen with other rules: "
            f"target {rules.target}, metric {rules.metric}, seed {rules.seed}"
        )
    if rules.folds_hash is None:
        return
    assert rules.n_folds is not None and rules.n_seeds is not None
    frozen = FoldRules(rules.n_folds, rules.n_seeds, rules.group_column)
    if frozen != folds:
        raise ScoringError(
            "this data is already frozen with other rules: "
            f"{_describe_folds(frozen)}. Set MLTEAM_N_FOLDS, MLTEAM_N_SEEDS and "
            "MLTEAM_GROUP_COLUMN to match"
        )


def _describe_folds(folds: FoldRules) -> str:
    grouping = f"grouped by {folds.group_column}" if folds.group_column else "not grouped"
    return f"{folds.n_folds} folds, {grouping}, {folds.n_seeds} seeds"


def _write_folds(
    evaluation_dir: Path, table: pa.Table, manifest: pa.ChunkedArray, rules: EvaluationRules
) -> str:
    """Split the development rows into folds; the sealed test rows are never part of them."""
    assert rules.n_folds is not None
    rows = development_rows(manifest)
    groups = None
    if rules.group_column is not None:
        groups = table.column(rules.group_column).take(pa.array(rows))
    try:
        fold = assign_folds(rows, rules.n_folds, rules.seed, groups)
    except SplitError as error:
        raise ScoringError(f"the development rows cannot be split into folds: {error}") from error
    labels = table.column(rules.target)
    for number in range(rules.n_folds):
        _check_scorable(labels.take(pa.array(rows[fold == number])), rules, f"fold {number}")
    return write_folds(folds_path(evaluation_dir, rules.data_hash), rows, fold)


def _check_labels(
    labels: pa.ChunkedArray, manifest: pa.ChunkedArray, rules: EvaluationRules
) -> None:
    """Make sure perfect predictions can be scored, so a later failure is the package's."""
    for split in (Split.VALIDATION, Split.TEST):
        _check_scorable(labels.take(pa.array(rows_in(manifest, split))), rules, f"{split} rows")


def _check_scorable(truth: pa.ChunkedArray, rules: EvaluationRules, where: str) -> None:
    try:
        METRICS[rules.metric].score(truth, truth)
    except MetricError as error:
        raise ScoringError(
            f"{rules.metric} does not suit target {rules.target} ({where}): {error}"
        ) from error


def score_run(
    engine: Engine,
    evaluation_dir: Path,
    evaluator: Evaluator,
    *,
    run: Run,
    data: Path,
    package: str | None = None,
) -> Scored:
    """Score the model package a run produced on validation, once.

    If ``package`` is given, it must be that package.
    """
    _check_succeeded(run)
    if hash_data(data) != run.data_hash:
        raise ScoringError("the data is not the version this run used")
    with Session(engine, expire_on_commit=False) as session:
        rules = require_rules(session, run.data_hash)
        existing = _find_score(session, run)
    manifest = load_manifest(manifest_path(evaluation_dir, run.data_hash), rules.manifest_hash)
    own_package = _package_of(run)
    if package is not None and package != own_package:
        raise ScoringError("this run produced a different model package; only that one is scored")
    if existing is not None:
        return Scored(existing, created=False)

    value = evaluator.score(
        evaluator.resolve(own_package),
        read_table(data),
        rows_in(manifest, Split.VALIDATION),
        rules.target,
        rules.metric,
    )
    with Session(engine, expire_on_commit=False) as session, session.begin():
        # Taken first, as every change to a run's records does.
        lock_run(session, run.id)
        created = session.scalars(
            insert(Score)
            .values(
                run_id=run.id,
                split=Split.VALIDATION.value,
                data_hash=run.data_hash,
                package=own_package,
                metric=rules.metric,
                value=value,
            )
            .on_conflict_do_nothing()
            .returning(Score)
        ).one_or_none()
        if created is not None:
            experiment = jobs.current(session, run.id).experiment
            experiment.status, experiment.status_reason = Outcome.EVALUATED, None
            notebook.record(
                session,
                experiment.id,
                notebook.EntryKind.RESULT,
                "evaluate",
                f"Validation {rules.metric} {value:.6g} "
                f"({METRICS[rules.metric].direction} is better)",
                status=Outcome.EVALUATED,
                details={rules.metric: value},
            )
            return Scored(created, created=True)
        existing = _find_score(session, run)
        assert existing is not None
        return Scored(existing, created=False)


@dataclass(frozen=True)
class Refit:
    """A run's champion, trained on every development row (``refit``)."""

    champion: int
    experiment: int
    rows: int
    classes: list[str]  # The target's, as cross-validation named them.
    package: str
    dropped: tuple[str, ...]  # Columns that its code never gets.


def latest_champion(session: Session, run_id: UUID) -> Champion | None:
    return session.scalars(
        select(Champion).where(Champion.run_id == run_id).order_by(Champion.number.desc()).limit(1)
    ).one_or_none()


def check_sealed(engine: Engine, evaluation_dir: Path, run: Run) -> None:
    """Refuse a run that cannot be scored on the sealed test set, before any work for it."""
    _check_succeeded(run)
    _package_of(run)
    with Session(engine, expire_on_commit=False) as session:
        rules = require_rules(session, run.data_hash)
        _refuse_if_opened(session, run.data_hash)
    sealed_test_set(evaluation_dir, rules)


def score_test_set(
    engine: Engine,
    evaluation_dir: Path,
    evaluator: Evaluator,
    *,
    run: Run,
    refit: Refit | None = None,
) -> Score:
    """Score the champion's model package on the sealed test set, if the user approved exactly that.
    It is that of the champion's ``refit``, or for a run without a champion the run's own.

    This happens once per dataset version. Only a recorded score uses up that one time: if the
    package fails, nothing about the labels was revealed, and the approval still stands.
    """
    _check_succeeded(run)
    package = _package_of(run)
    with Session(engine, expire_on_commit=False) as session:
        rules = require_rules(session, run.data_hash)
        _refuse_if_opened(session, run.data_hash)
        champion = latest_champion(session, run.id)
    number = None if champion is None else champion.number
    if number != (None if refit is None else refit.champion):
        which = "none" if number is None else f"champion {number}"
        raise ScoringError(
            f"{which} is this run's champion now, and the model package is of another. "
            "The test set is opened only once, so it is not used on that one instead"
        )
    test_set = sealed_test_set(evaluation_dir, rules)
    why = None
    if refit is not None:
        package = refit.package
        why = (
            f"It is champion {refit.champion} (experiment {refit.experiment}), trained on all "
            f"{refit.rows} development rows"
        )
    require_approval(engine, run.id, Gate.OPEN_TEST_SET, package, why)

    with Session(engine, expire_on_commit=False) as session, session.begin():
        # Held until the score is recorded, so two commands cannot both open the test set. If
        # this process dies, Postgres releases it.
        locked = session.scalars(
            select(EvaluationRules)
            .where(EvaluationRules.data_hash == run.data_hash)
            .with_for_update(skip_locked=True)
        ).one_or_none()
        if locked is None:
            raise ScoringError("another command is scoring this data's test set right now")
        _refuse_if_opened(session, run.data_hash)
        table = pq.read_table(test_set)
        rows, resolved = np.arange(table.num_rows), evaluator.resolve(package)
        if refit is None:
            value = evaluator.score(resolved, table, rows, locked.target, locked.metric)
        else:
            table = table.drop_columns(list(refit.dropped))
            value = evaluator.score_classes(
                resolved, table, rows, locked.target, locked.metric, refit.classes
            )
        score = Score(
            run_id=run.id,
            split=Split.TEST.value,
            data_hash=run.data_hash,
            package=package,
            metric=locked.metric,
            value=value,
        )
        session.add(score)
    return score


def _refuse_if_opened(session: Session, data_hash: str) -> None:
    score = session.scalars(
        select(Score).where(Score.data_hash == data_hash, Score.split == Split.TEST.value)
    ).one_or_none()
    if score is not None:
        raise ScoringError(
            "this data's test set was already scored, and that happens only once: "
            f"{score.metric} {score.value:.6g} for run {score.run_id}"
        )


def _check_succeeded(run: Run) -> None:
    if run.status != RunStatus.SUCCEEDED:
        raise ScoringError(f"only a run that succeeded can be scored; this one is {run.status}")


def _package_of(run: Run) -> str:
    if run.package is None:
        raise ScoringError("this run did not produce a model package")
    return run.package


def _find_score(session: Session, run: Run) -> Score | None:
    return session.scalars(
        select(Score).where(Score.run_id == run.id, Score.split == Split.VALIDATION.value)
    ).one_or_none()
