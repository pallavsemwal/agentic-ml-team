"""Frozen data: a run may only start once its data's evaluation rules are fixed.

The split manifest, the training rows and the sealed test set are files; Postgres holds their
hashes. Only the training rows are ever given to a run. The test set, with its labels, is read
by the evaluator alone, which never passes the labels on.
"""

from pathlib import Path

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from agentic_ml_team.errors import MlteamError
from agentic_ml_team.run_key import hash_file
from agentic_ml_team.store import EvaluationRules


class FrozenDataError(MlteamError):
    """The data is not frozen, or its frozen files cannot be trusted."""


def manifest_path(evaluation_dir: Path, data_hash: str) -> Path:
    return evaluation_dir / data_hash / "split.parquet"


def training_path(evaluation_dir: Path, data_hash: str) -> Path:
    return evaluation_dir / data_hash / "train.parquet"


def test_set_path(evaluation_dir: Path, data_hash: str) -> Path:
    return evaluation_dir / data_hash / "test.parquet"


def require_rules(session: Session, data_hash: str) -> EvaluationRules:
    rules = session.get(EvaluationRules, data_hash)
    if rules is None:
        raise FrozenDataError(
            "this data is not frozen yet. Fix its target, metric and split first: "
            "mlteam freeze (one .csv or .parquet file; folders of tables are not supported yet)"
        )
    return rules


def training_rows(engine: Engine, evaluation_dir: Path, data_hash: str) -> Path:
    """Return the file holding the training rows, after checking it is the frozen one."""
    with Session(engine) as session:
        expected = require_rules(session, data_hash).training_hash
    return _unchanged(training_path(evaluation_dir, data_hash), expected, "training rows")


def sealed_test_set(evaluation_dir: Path, rules: EvaluationRules) -> Path:
    """Return the file holding the test rows and labels, after checking it is the frozen one."""
    if rules.test_hash is None:
        raise FrozenDataError(
            "this data was frozen before test sets were sealed. "
            "Repeat its mlteam freeze command to seal it; the rules and split stay the same"
        )
    return _unchanged(test_set_path(evaluation_dir, rules.data_hash), rules.test_hash, "test rows")


def _unchanged(path: Path, expected: str, what: str) -> Path:
    if not path.is_file():
        raise FrozenDataError(f"the frozen {what} are missing: {path}")
    if hash_file(path) != expected:
        raise FrozenDataError(f"the {what} have changed since they were frozen")
    return path
