"""The leakage audit's script and its agent's reply, on made-up data with planted leaks."""

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pytest

from agentic_ml_team import audit
from agentic_ml_team.audit import Answer, Audit, AuditReply, Options, Scan
from agentic_ml_team.config import load_settings
from agentic_ml_team.diagnostics import Evidence, Predictions
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.metrics import ROW_LOSSES

ROWS = 2000
RNG = np.random.default_rng(0)
TRUTH = RNG.integers(0, 2, ROWS)
FOLD = np.arange(ROWS) % 5
# A baseline that is right about four rows in five, as sure as it should be.
RIGHT = RNG.random(ROWS) < 0.8


def scanned(columns: dict[str, Any], truth: np.ndarray = TRUTH, **options: Any) -> Scan:
    classes = int(truth.max()) + 1
    probabilities = np.full((ROWS, classes), 0.2 / (classes - 1))
    said = np.where(RIGHT, truth, (truth + 1) % classes)
    probabilities[np.arange(ROWS), said] = 0.8
    losses = {name: loss(probabilities, truth)[:, None] for name, loss in ROW_LOSSES.items()}
    names = [str(n) for n in range(classes)]
    predictions = Predictions(names, truth, probabilities[:, None, :], losses)
    evidence = Evidence(1, uuid4(), pa.table(columns), predictions)
    return audit.scan(evidence, FOLD, Options(**options), {})


def noisy(right: float, truth: np.ndarray = TRUTH) -> np.ndarray:
    """The truth, or its opposite for some rows."""
    return np.where(RNG.random(ROWS) < right, truth, 1 - truth)


def test_column_as_good_as_the_baseline_is_suspicious_and_a_weaker_one_is_not() -> None:
    found = scanned(
        {
            "leak": TRUTH * 3.5 + RNG.random(ROWS),
            "as_good": noisy(0.8),
            "strong": noisy(0.7),
            "noise": RNG.random(ROWS),
            "id": np.arange(ROWS),
            "name": [f"person {n}" for n in range(ROWS)],
        }
    )
    assert found.suspicious == ["leak", "as_good"]
    share = {column.name: column.solo_share or 0 for column in found.columns}
    assert share["leak"] > 1
    assert 0.2 < share["strong"] < 0.6
    assert max(share[name] for name in ("noise", "id", "name")) < 0.05


@pytest.mark.parametrize(
    "column",
    [
        pa.array([None if y else "x" for y in TRUTH]),  # Only whether it is missing says it.
        pa.array(np.where(TRUTH == 1, np.nan, RNG.random(ROWS)), from_pandas=True),
        pa.array(TRUTH == 1),
        pa.array(TRUTH * 86_400_000 + np.arange(ROWS), pa.timestamp("ms")),
        pa.array(["yes" if y else "no" for y in TRUTH]),
    ],
    ids=["missing text", "missing number", "boolean", "time", "text"],
)
def test_leak_is_found_in_any_type_of_column(column: pa.Array) -> None:
    assert scanned({"c": column}).suspicious == ["c"]


def test_value_next_to_one_that_most_rows_share_is_not_hidden() -> None:
    truth = (RNG.random(ROWS) < 0.02).astype(int)  # All other rows have a 0.
    found = scanned({"paid": truth * (100 + np.arange(ROWS))}, truth)
    [paid] = found.columns
    assert paid.solo_loss < found.constant_loss / 2


def test_leak_among_three_classes() -> None:
    truth = RNG.integers(0, 3, ROWS)
    assert scanned({"leak": truth * 10, "noise": RNG.random(ROWS)}, truth).suspicious == ["leak"]


def test_threshold_is_a_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    weak = {"strong": noisy(0.7)}
    assert scanned(weak).suspicious == []
    assert scanned(weak, solo_share=0.2).suspicious == ["strong"]
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql://x")
    monkeypatch.setenv("MLTEAM_AUDIT_SOLO_SHARE", "0.5")
    assert Options.from_settings(load_settings()).solo_share == 0.5


def test_agent_sees_no_value_of_a_few_rows() -> None:
    rare = ["Oslo"] * (ROWS - 29) + ["secret"] * 29
    found = scanned({"city": rare, "age": 1234.5678 + np.arange(ROWS), "id": np.arange(ROWS)})
    text = audit.prompt("the brief", "y", found)
    assert "Oslo" in text and "secret" not in text
    city, age, id_ = found.columns
    assert city.common_values == {"Oslo": round(1 - 29 / ROWS, 4)}
    assert (age.common_values, id_.common_values) == ({}, {})
    assert age.quartiles == [1730.0, 2230.0, 2730.0]
    # What the script made of it is not for the agent: it should judge by the meaning.
    assert "suspicious" not in text


def answered(**known: Any) -> AuditReply:
    return AuditReply(
        answers=[Answer(column=c, known_at_prediction=k, reason="r") for c, k in known.items()]
    )


def test_reply_must_cover_every_column_once() -> None:
    check = audit.check_reply(scanned({"a": TRUTH, "b": TRUTH}))
    check(answered(a="yes", b="no"))
    with pytest.raises(ValueError, match="leaves out: b"):
        check(answered(a="yes"))
    with pytest.raises(ValueError, match="not a column: c"):
        check(answered(a="yes", b="no", c="no"))
    twice = answered(a="yes", b="no")
    twice.answers.append(twice.answers[0])
    with pytest.raises(ValueError, match="twice"):
        check(twice)


def test_either_check_flags_and_doubt_alone_does_not() -> None:
    found = scanned({"both": TRUTH, "script": TRUTH, "agent": noisy(0.6), "doubt": noisy(0.6)})
    reply = answered(both="no", script="yes", agent="no", doubt="cannot_tell")
    flagged = Audit(scan=found, answers=reply.answers).flagged
    assert list(flagged) == ["both", "script", "agent"]
    assert "solo score" in flagged["both"] and "review" in flagged["both"]
    assert "solo score" in flagged["script"] and "review" not in flagged["script"]
    assert "solo score" not in flagged["agent"] and "of its gain" in flagged["agent"]


def test_descriptions_must_be_texts_by_name(tmp_path: Path) -> None:
    path = tmp_path / "columns.json"
    path.write_text(json.dumps({"age": "in years"}))
    assert audit.read_descriptions(path) == {"age": "in years"}
    for wrong in ('["age"]', '{"age": 3}', "age"):
        path.write_text(wrong)
        with pytest.raises(MlteamError, match=r"columns\.json must be a JSON object"):
            audit.read_descriptions(path)
