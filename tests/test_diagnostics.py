"""The diagnostician's scripts, on made-up predictions with planted failures."""

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from agentic_ml_team import diagnostics
from agentic_ml_team.config import Settings
from agentic_ml_team.diagnostician import (
    DiagnosisReply,
    Failure,
    check_reply,
    explain,
    prompt,
)
from agentic_ml_team.diagnostics import Options, Predictions, Report
from agentic_ml_team.metrics import ROW_LOSSES
from agentic_ml_team.scoring import ScoringError

ROWS = 800


def predictions(positive: np.ndarray, truth: np.ndarray, seeds: int = 2) -> Predictions:
    """Predictions of class 1 that differ a little between seeds."""
    rng = np.random.default_rng(99)
    by_seed = np.clip(positive[:, None] + rng.normal(0, 0.01, (len(truth), seeds)), 0.01, 0.99)
    return of_classes(np.stack([1 - by_seed, by_seed], axis=2), truth, ["no", "yes"])


def of_classes(probabilities: np.ndarray, truth: np.ndarray, classes: list[str]) -> Predictions:
    losses = {
        name: np.column_stack(
            [loss(probabilities[:, seed], truth) for seed in range(probabilities.shape[1])]
        )
        for name, loss in ROW_LOSSES.items()
    }
    return Predictions(classes, truth, probabilities, losses)


def made_up(
    seed: int = 0,
    true_rate: Callable[[dict[str, np.ndarray], np.ndarray], np.ndarray] | None = None,
) -> tuple[pa.Table, Predictions]:
    """A model that is right about its own odds, except where ``true_rate`` says otherwise."""
    rng = np.random.default_rng(seed)
    columns: dict[str, Any] = {
        "city": rng.choice(["Oslo", "Rome", "Lima"], ROWS),
        "class": rng.integers(1, 4, ROWS),
        "age": rng.uniform(0, 80, ROWS),
        "id": np.arange(ROWS),
        "name": np.array([f"person {i}" for i in range(ROWS)]),
    }
    positive = rng.choice([0.1, 0.2, 0.8, 0.9], ROWS)
    rate = positive if true_rate is None else true_rate(columns, positive)
    truth = (rng.random(ROWS) < rate).astype(int)
    return pa.table(columns), predictions(positive, truth)


def test_weak_subgroup_is_found_with_its_numbers() -> None:
    table, made = made_up(true_rate=lambda c, p: np.where(c["city"] == "Rome", 0.5, p))
    report = diagnostics.diagnose(table, made, Options())

    first = report.findings[0]
    rome = np.array(table.column("city").to_pylist()) == "Rome"
    loss = made.losses["log_loss"]
    assert (first.kind, first.where, first.columns) == ("weak_slice", "city = Rome", ["city"])
    assert first.rows == rome.sum()
    assert first.loss == pytest.approx(loss[rome].mean(), abs=1e-4)
    assert first.loss_elsewhere == pytest.approx(loss[~rome].mean(), abs=1e-4)
    assert first.error_rate == pytest.approx(made.losses["accuracy"][rome].mean(), abs=1e-4)
    assert first.share_of_loss == pytest.approx(loss[rome].sum() / loss.sum(), abs=1e-4)
    # The model is sure of itself there, and wrong: the rows are not just hard.
    assert first.error_rate > first.expected_error_rate + 0.2
    assert first.z > report.z_needed


def test_weak_pair_of_features_is_found_and_not_only_its_parts() -> None:
    def rate(c: dict[str, np.ndarray], p: np.ndarray) -> np.ndarray:
        return np.where((c["city"] == "Rome") & (c["class"] == 3), 1 - p, p)

    table, made = made_up(true_rate=rate)
    first = diagnostics.diagnose(table, made, Options()).findings[0]
    assert (first.where, first.columns) == ("city = Rome and class = 3", ["city", "class"])
    for finding in diagnostics.diagnose(table, made, Options(combine=1)).findings:
        assert " and " not in finding.where


def test_ranges_and_missing_values_are_slices() -> None:
    table, made = made_up(true_rate=lambda c, p: np.where(c["age"] >= 60, 0.5, p))
    first = diagnostics.diagnose(table, made, Options(combine=1)).findings[0]
    assert first.where.startswith("age >= ")

    age = table.column("age").to_numpy()
    table = table.set_column(2, "age", pa.array(np.where(age >= 60, np.nan, age), from_pandas=True))
    first = diagnostics.diagnose(table, made, Options(combine=1)).findings[0]
    assert first.where == "age is missing"


def test_probabilities_that_are_off_are_found_by_slice_and_by_range() -> None:
    table, made = made_up(true_rate=lambda c, p: np.where(c["city"] == "Lima", p - 0.1, p))
    found = diagnostics.diagnose(table, made, Options(combine=1)).findings
    assert ("miscalibrated", "city = Lima") in [(f.kind, f.where) for f in found]

    table, made = made_up(true_rate=lambda c, p: np.where(p > 0.85, 0.6, p))
    report = diagnostics.diagnose(table, made, Options(combine=1))
    off = [f for f in report.findings if f.kind == "miscalibrated" and not f.columns]
    assert "predicted probability of yes" in off[0].where
    assert off[0].calibration_gap is not None and off[0].calibration_gap > 0.2


def test_errors_on_one_true_class_are_found() -> None:
    # Its odds are right, but "yes" is rarer, so it misses many of them.
    rng = np.random.default_rng(0)
    positive = rng.choice([0.05, 0.1, 0.2, 0.4, 0.7], ROWS)
    truth = (rng.random(ROWS) < positive).astype(int)
    made = predictions(positive, truth)
    table = pa.table({"noise": rng.integers(0, 2, ROWS)})
    [finding] = [
        f for f in diagnostics.diagnose(table, made, Options()).findings if f.kind == "class_errors"
    ]
    assert (finding.where, finding.rows, finding.columns) == ("true class = yes", truth.sum(), [])
    assert finding.calibration_gap is None


def test_more_than_two_classes_are_judged_by_the_class_picked() -> None:
    rng = np.random.default_rng(0)
    truth, city = rng.integers(0, 3, ROWS), rng.choice(["Oslo", "Rome"], ROWS)
    picked = np.where(rng.random(ROWS) < np.where(city == "Rome", 0.4, 0.8), truth, (truth + 1) % 3)
    probabilities = np.full((ROWS, 2, 3), 0.1)
    probabilities[np.arange(ROWS), :, picked] = 0.8
    made = of_classes(probabilities, truth, ["a", "b", "c"])
    report = diagnostics.diagnose(pa.table({"city": city}), made, Options())
    assert report.gap_of == "predicted probability of the class it picks"
    [off] = [f for f in report.findings if f.kind == "miscalibrated" and f.columns]
    assert off.where == "city = Rome"
    assert off.calibration_gap == pytest.approx(0.4, abs=0.08)


def test_noise_alone_rarely_gives_a_finding() -> None:
    reports = [diagnostics.diagnose(*made_up(seed), Options()) for seed in range(40)]
    # The odds are at most 5% for each: 7 or more of 40 would happen once in 300 times.
    assert sum(bool(report.findings) for report in reports) < 7


def test_every_outcome_the_same_by_luck_is_not_miscalibrated() -> None:
    # 40 rows given 1%, none of which happened. The gaps have almost no spread of their own.
    truth = np.array([0] * 40 + [0, 1] * 100)
    made = predictions(np.array([0.01] * 40 + [0.5] * 200), truth)
    table = pa.table({"part": [0] * 40 + [1] * 200})
    kinds = [f.kind for f in diagnostics.diagnose(table, made, Options()).findings]
    assert "miscalibrated" not in kinds
    # Nor would its gap stand out, if it had enough rows of both classes to be tested.
    predicted = made.probabilities[:, :, 1]
    assert abs(diagnostics._z_gap(predicted, predicted - truth[:, None], np.arange(240) < 40)) < 2


def test_small_groups_are_never_reported_however_bad() -> None:
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 2, ROWS)
    code = np.array(["common"] * ROWS, dtype=object)
    code[:25] = "secret"
    positive = np.where(truth == 1, 0.9, 0.1)
    positive[:25] = 1 - positive[:25]
    table, made = pa.table({"code": code}), predictions(positive, truth)

    report = diagnostics.diagnose(table, made, Options(min_rows=30))
    assert "secret" not in report.model_dump_json()
    # Nor the rows outside it, which would give it away: all rows are known too.
    assert [f for f in report.findings if f.columns] == []
    assert report.not_covered == ["code"]

    lower = diagnostics.diagnose(table, made, Options(min_rows=20))
    assert lower.findings[0].where == "code = secret"


def test_finding_is_withheld_if_it_gives_a_few_rows_away() -> None:
    # The "yes" rows are predicted badly, and all have the flag, with 10 "no". Either the class or
    # the flag can be reported, but both would describe those 10.
    truth = np.repeat([0, 1], [600, 200])
    made = predictions(np.where(truth == 0, 0.1, np.tile([0.2, 0.8], 400)), truth)
    flag, noise = (np.arange(800) >= 590).astype(int), np.random.default_rng(0).permutation(800) % 2

    masks = [c.slice.mask for c in _chosen(pa.table({"flag": flag}), made, Options())]
    regions = np.unique(np.column_stack(masks), axis=0, return_counts=True)[1]
    assert regions.min() >= 30

    def reported(column: np.ndarray) -> set[str]:
        report = diagnostics.diagnose(pa.table({"flag": column}), made, Options())
        return {f.where for f in report.findings} & {"true class = yes", "flag = 1"}

    assert len(reported(flag)) == 1
    # Without such a flag, nothing keeps the class from being reported; nor the flag without it.
    assert "true class = yes" in reported(noise)
    assert diagnostics._z_loss(made.losses["log_loss"], flag == 1) > 10


def _chosen(table: pa.Table, made: Predictions, options: Options) -> list[diagnostics._Candidate]:
    """What ``diagnose`` reports, with the rows it is about."""
    chosen: list[diagnostics._Candidate] = []
    choose = diagnostics._choose

    def spy(*args: Any) -> list[diagnostics._Candidate]:
        chosen.extend(choose(*args))
        return chosen

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(diagnostics, "_choose", spy)
        diagnostics.diagnose(table, made, options)
    return chosen


def slice_of(where: str, by: str, rows: range, total: int = 100) -> diagnostics._Slice:
    mask = np.zeros(total, dtype=bool)
    mask[rows.start : rows.stop] = True
    return diagnostics._Slice(where, (by,), (by,), mask)


def test_small_group_cannot_be_worked_out_by_subtraction() -> None:
    a, b = slice_of("a", "x", range(0, 50)), slice_of("b", "x", range(50, 95))
    # Each is fine alone; together they give away the last 5 rows.
    assert not diagnostics._leaves_small_group([a], 100, 10)
    assert not diagnostics._leaves_small_group([b], 100, 10)
    assert diagnostics._leaves_small_group([a, b], 100, 10)
    # The same within another reported slice, in either order.
    inner = slice_of("inner", "y", range(0, 45))
    assert diagnostics._leaves_small_group([a, inner], 100, 10)
    assert diagnostics._leaves_small_group([inner, a], 100, 10)
    # Nothing left over, or enough, is fine.
    c = slice_of("c", "x", range(50, 100))
    assert not diagnostics._leaves_small_group([a, c], 100, 10)
    assert not diagnostics._leaves_small_group([a, slice_of("d", "y", range(0, 30))], 100, 10)


def test_small_group_cannot_be_worked_out_from_different_features() -> None:
    # Women, and men in 1st class: apart from each other, and 5 rows are in neither.
    women = diagnostics._Slice("w", ("sex",), ("sex",), np.arange(100) < 50)
    men = np.arange(100)
    first_class = diagnostics._Slice(
        "m", ("sex", "class"), ("sex", "class"), (men >= 50) & (men < 95)
    )
    assert diagnostics._leaves_small_group([women, first_class], 100, 10)
    # A + B - (A and B) leaves 5 rows too.
    a, b = slice_of("a", "x", range(0, 60)), slice_of("b", "y", range(30, 95))
    both = diagnostics._Slice("a and b", ("x", "y"), ("x", "y"), a.mask & b.mask)
    assert diagnostics._leaves_small_group([a, b, both], 100, 10)

    found = [diagnostics._Candidate("weak_slice", s, z) for s, z in ((women, 9), (first_class, 8))]
    assert diagnostics._choose(found, 100, Options(min_rows=10)) == found[:1]


def test_rare_target_class_is_not_named_or_counted() -> None:
    truth = np.zeros(600, dtype=int)
    truth[:4] = 1
    city = np.array(["Rome"] * 100 + ["Oslo"] * 500)
    made = predictions(np.where(city == "Rome", 0.3, 0.02), truth)
    report = diagnostics.diagnose(pa.table({"city": city}), made, Options())
    assert "yes" not in report.model_dump_json()
    # A gap, with the expected error rate, would say how many of the 4 are in the slice.
    assert report.findings
    assert [f.calibration_gap for f in report.findings] == [None] * len(report.findings)
    assert "miscalibrated" not in {f.kind for f in report.findings}


def test_calibration_needs_enough_rows_of_both_classes_in_the_slice() -> None:
    # Both classes are common, but Rome has only 5 "yes".
    rng = np.random.default_rng(0)
    city = np.array(["Rome"] * 200 + ["Oslo"] * 600)
    truth = np.concatenate([np.arange(200) < 5, rng.random(600) < 0.5]).astype(int)
    made = predictions(np.where(city == "Rome", 0.4, 0.5), truth)
    report = diagnostics.diagnose(pa.table({"city": city}), made, Options())
    for chosen in _chosen(pa.table({"city": city}), made, Options()):
        yes = truth[chosen.slice.mask]
        assert chosen.kind != "miscalibrated" or min(yes.sum(), (1 - yes).sum()) >= 30
    for finding in report.findings:
        if "Rome" in finding.where:
            assert finding.kind != "miscalibrated" and finding.calibration_gap is None
    assert ("miscalibrated", "city = Rome") in [
        (f.kind, f.where)
        for f in diagnostics.diagnose(
            pa.table({"city": city}),
            predictions(
                np.where(city == "Rome", 0.9, 0.5), np.where(np.arange(800) < 40, 1, truth)
            ),
            Options(),
        ).findings
    ]


def test_slice_that_is_always_wrong_is_found_when_the_rest_never_is() -> None:
    bad = np.arange(400) < 100
    truth = np.random.default_rng(0).integers(0, 2, 400)
    made = predictions(np.where((truth == 1) ^ bad, 0.9, 0.1), truth)
    table = pa.table({"part": bad.astype(int)})
    first = diagnostics.diagnose(table, made, Options(metric="accuracy")).findings[0]
    assert (first.kind, first.where, first.error_rate) == ("weak_slice", "part = 1", 1)
    assert np.isfinite(first.z)
    # No difference and no noise is still nothing.
    assert diagnostics._z_loss(np.ones((400, 2)), bad) == 0


def test_share_of_a_loss_that_is_zero_is_zero() -> None:
    # Never wrong, but far less sure than it could be.
    truth = np.random.default_rng(0).integers(0, 2, 400)
    part = np.where(truth == 1, "a", "b")
    part[:80] = "a"
    made = predictions(np.where(truth == 1, 0.6, 0.4), truth)
    report = diagnostics.diagnose(pa.table({"part": part}), made, Options(metric="accuracy"))
    assert report.findings
    assert [f.share_of_loss for f in report.findings] == [0] * len(report.findings)


def test_choice_skips_what_repeats_a_stronger_finding_or_leaves_a_small_group() -> None:
    def candidate(part: diagnostics._Slice, z: float) -> diagnostics._Candidate:
        return diagnostics._Candidate("weak_slice", part, z)

    big = candidate(slice_of("big", "x", range(0, 50)), 9)
    inside = candidate(slice_of("inside", "y", range(5, 20)), 8)
    leaves_five = candidate(slice_of("rest", "x", range(50, 95)), 7)
    other = candidate(slice_of("other", "y", range(60, 80)), 6)
    options = Options(min_rows=10)
    assert diagnostics._choose([big, inside, leaves_five, other], 100, options) == [big, other]


def test_floor_of_the_group_size_is_in_code() -> None:
    with pytest.raises(ValueError, match="at least 10"):
        Options(min_rows=9)
    assert "diagnose_min_rows" in Settings.model_fields


def test_text_with_only_rare_values_is_listed_as_not_covered() -> None:
    report = diagnostics.diagnose(*made_up(), Options())
    assert report.not_covered == ["name"]
    assert "person" not in report.model_dump_json()


def test_pairs_are_left_out_when_there_are_too_many() -> None:
    report = diagnostics.diagnose(*made_up(), Options(max_tests=100))
    assert report.tests < 100
    assert "Pairs of features were not tried" in report.notes[0]


def test_one_seed_works_and_says_what_is_missing() -> None:
    table, made = made_up()
    one = of_classes(made.probabilities[:, :1], made.truth, made.classes)
    assert "only 1 seed" in " ".join(diagnostics.diagnose(table, one, Options()).notes)


def test_metric_without_row_losses_is_refused() -> None:
    with pytest.raises(ScoringError, match="log_loss"):
        Options(metric="roc_auc")


@pytest.fixture(scope="module")
def weak_report() -> Report:
    table, made = made_up(true_rate=lambda c, p: np.where(c["city"] == "Rome", 0.5, p))
    return diagnostics.diagnose(table, made, Options())


def test_agent_gets_the_aggregates_and_nothing_else(weak_report: Report) -> None:
    request = prompt(weak_report)
    facts = json.loads(request[request.index("{") :])
    assert facts == weak_report.model_dump()
    # No lists by row: the only lists are of findings, columns and notes.
    assert len(request) < 10_000


def test_diagnosis_takes_its_numbers_from_the_scripts(weak_report: Report) -> None:
    reply = DiagnosisReply(
        summary="Rome is weak.", failures=[Failure(finding_id="F1", likely_cause="Few examples.")]
    )
    diagnosis = explain(weak_report, lambda request: reply)
    [failure] = diagnosis.failures
    assert failure.evidence == weak_report.findings[0]
    assert (diagnosis.summary, failure.likely_cause) == ("Rome is weak.", "Few examples.")


def test_no_agent_is_asked_when_nothing_stands_out(weak_report: Report) -> None:
    def ask(request: str) -> DiagnosisReply:
        raise AssertionError("asked")

    quiet = weak_report.model_copy(update={"findings": []})
    assert explain(quiet, ask).failures == []


@pytest.mark.parametrize(
    ("named", "problem"),
    [([], "at least one"), (["F99"], "must be only one of: F1"), (["F1", "F1"], "twice")],
)
def test_reply_must_name_the_scripts_findings(
    weak_report: Report, named: list[str], problem: str
) -> None:
    failures = [Failure(finding_id=name, likely_cause="c") for name in named]
    with pytest.raises(ValueError, match=problem):
        check_reply(weak_report)(DiagnosisReply(summary="s", failures=failures))
