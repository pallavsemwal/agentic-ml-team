"""Which ideas count as the same, on the Bank Marketing campaign of Dec 28, 2026."""

from itertools import combinations

import pytest

from agentic_ml_team.near_repeats import (
    new_method,
    same_values,
    why_features,
    why_settings,
    why_words,
)


def test_concise_replacements() -> None:
    assert new_method("Use float32", ["Use float64"])
    assert new_method("Batch the encoding", ["Encode all rows at once"])
    for empty in ("", "Try again", "Use a different approach", "Do something else", "retry 3"):
        assert not new_method(empty, ["Use float64"])
    assert not new_method("Use float32 instead", ["Use float64", "Use float32"])
    assert not new_method("Batch the encoding", ["Batch the encoding again"])
    assert new_method("Calculate row sums from the numeric columns", ["Uses the name"])


@pytest.mark.parametrize(
    "empty",
    ["Carefully", "carefully!", "Vectorize", "Be more careful this time", "Do it very carefully",
     "Properly and robustly", "Fix the bug correctly", "Make sure the code works", "Encodings"],
)  # fmt: skip
def test_a_word_or_a_promise_is_no_method(empty: str) -> None:
    assert not new_method(empty, [])


def test_another_form_of_a_recorded_word_is_not_new() -> None:
    failed = ["Uses the name", "ValueError: could not convert string to float"]
    assert not new_method("Carefully converting the strings to floats", failed)
    assert new_method("Hash the strings into buckets", failed)


def test_same_values() -> None:
    assert same_values("a rate of 3e-5 for 2 epochs", "2 epochs at 0.00003")
    assert same_values("bag the model", "bag 5 models")
    assert not same_values("a rate of 3e-5", "a rate of 1e-5")
    assert same_values("use float32", "use float64")  # Part of a name.


BANK = {
    "P1": "Fit a regularized sigmoid calibrator on out-of-fold champion predictions from each "
    "outer training fold, then apply it to that fold's held-out predictions. Retain the "
    "champion's features and excluded columns.",
    "P2": "Fit regularized probability calibrators by poutcome using out-of-fold champion "
    "predictions within each outer training fold, with a global calibrator fallback for "
    "insufficiently represented groups. Evaluate on untouched outer folds; use duration only to "
    "report the retrospective F5 slice, never as a model or calibration input.",
    "P4": "Train a candidate using inverse-class-frequency weights computed within each training "
    "fold, keeping the champion's pre-call features, preset, and time limit. Correct the "
    "resulting predicted probabilities for the class weights before scoring, and select models "
    "using unweighted validation log loss. Evaluate on untouched outer folds.",
    "P7": "Within each outer training fold, generate out-of-fold champion probabilities and fit a "
    "regularized logistic calibrator using their clipped logits, one-hot contact categories, and "
    "logit-by-contact interactions. Select regularization within the outer training fold. Apply "
    "the calibrator to the outer held-out predictions, using contact only if it is known before "
    "the call. Keep duration excluded from all prediction and calibration inputs; use it only to "
    "report F2 and its complement.",
    "P8": "Within each outer training fold, generate out-of-fold champion probabilities and fit "
    "an isotonic regression calibrator on those probabilities and labels. Apply it to the outer "
    "held-out probabilities. Keep duration excluded and evaluate overall log loss as well as "
    "loss on true yes cases.",
    "P9": "Train AutoGluon with five-fold bagging and no stacking, keeping the medium_quality "
    "preset, 120-second time limit, all existing input columns except duration, and log-loss "
    "model selection. Evaluate the bagged predictor on untouched outer folds against the "
    "champion.",
    "P10": "If day and month are available before calling and their values can be mapped "
    "unambiguously to a calendar date, add sine and cosine of the day-of-year angle using a "
    "fixed non-leap-year calendar. Retain the original columns, exclude duration, and retrain "
    "with the champion's settings. If the date values cannot be mapped unambiguously, do not run "
    "the change.",
    "P11": "Within each outer training fold, train a specialist on rows with poutcome=unknown "
    "using the champion's pre-call inputs and training settings. For that group, blend "
    "specialist and champion probabilities with a single weight selected using inner held-out "
    "predictions to minimize overall log loss; use champion probabilities for other groups. "
    "Evaluate on untouched outer folds. Keep duration out of training, blending, and weight "
    "selection; use it only to report F5 and its complement.",
}
# The columns that each one is for. The rest are for none in particular.
FOR = {"P2": ["poutcome"], "P7": ["contact"], "P10": ["day", "month"], "P11": ["poutcome"]}


def bank(name: str, extra: str = "") -> tuple[str, list[str]]:
    return BANK[name] + extra, FOR.get(name, [])


def test_the_bank_campaign_has_one_near_repeat() -> None:
    found = {
        pair: why
        for pair in combinations(BANK, 2)
        if (why := why_words(bank(pair[0]), bank(pair[1])))
    }
    assert found == {("P1", "P8"): "both are probability calibration"}


@pytest.mark.parametrize(
    "extra",
    [
        " The previous sigmoid calibrator did not help.",
        " The earlier sigmoid calibrator did not help.",
        " Use scikit-learn's default settings.",
        " This was not tried in this campaign.",
        " Each job fits one calibrator.",
        " Each job of the day fits one, whatever the month, age or balance.",
    ],
)
def test_everyday_words_that_name_columns_make_no_other_idea(extra: str) -> None:
    """`previous`, `default`, `campaign`, `job` and the others are columns there (#140)."""
    why = "both are probability calibration"
    assert why_words(bank("P1"), bank("P8", extra)) == why
    assert why_words(bank("P8", extra), bank("P1")) == why
    # Calibration for each group of one column is still another idea.
    assert why_words(bank("P2", extra), bank("P8")) is None
    assert why_words(bank("P2", extra), bank("P7")) is None


@pytest.mark.parametrize(
    ("one", "other", "columns", "why"),
    [
        ("Add x times z", "Add x times z", ["x", "z"], "it says nearly the same"),
        ("Stack a linear model", "stack the linear model.", [], "it says nearly the same"),
        (
            "Average 5 models over seeds",
            "Average 10 models over seeds",
            [],
            "it says nearly the same",
        ),
        ("Bag five models", "Use bootstrap aggregating", [], "both are bagging"),
        ("Oversample the rare class", "Use class weights", [], "both are class rebalancing"),
        (
            "Calibrate by contact",
            "Isotonic fit by contact",
            ["contact"],
            "both are probability calibration by contact",
        ),
    ],
)  # fmt: skip
def test_the_same_idea_in_other_words(one: str, other: str, columns: list[str], why: str) -> None:
    first, second = (one, columns), (other, columns)
    assert why_words(first, second) == why_words(second, first) == why


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("Stack a linear model", "Stack a nearest-neighbour model"),
        ("Calibrate the probabilities", ("Calibrate the probabilities by contact", ["contact"])),
        (("Take the log of balance", ["balance"]), ("Take the log of age", ["age"])),
        ("Bag five models", "Train one deep network, without bagging"),
        ("Bag and calibrate the models", "Bag the models"),
        (
            "Train the whole ensemble again on every row with early stopping",
            "Train the whole ensemble again on every row without early stopping",
        ),
        ("1", "2"),
        ("a", "b"),
    ],
)
def test_another_idea(one: str | tuple[str, list[str]], other: str | tuple[str, list[str]]) -> None:
    first, second = ((idea, []) if isinstance(idea, str) else idea for idea in (one, other))
    assert why_words(first, second) is None
    assert why_words(second, first) is None


LONG = "Before training, clip the extreme values of {} at quantiles learned from each training fold"


def test_the_columns_decide_unless_the_text_is_the_same() -> None:
    age, balance = (LONG.format(name) for name in ("age", "balance"))
    assert why_words((age, ["age"]), (balance, ["balance"])) is None
    assert why_words((age, ["age", "job"]), (age + " again", ["job", "age"])) is not None
    # Giving other columns with the same text does not make it another idea.
    assert why_words((age, ["age"]), (age.upper(), ["job"])) == "it says nearly the same"


def test_a_change_recorded_without_its_columns() -> None:
    old = (LONG.format("age"), None)
    assert why_words((LONG.format("age"), ["age"]), old) == "it says nearly the same"
    assert why_words(("Average 5 models", None), ("Average 10 models", [])) is not None
    # A word that differs may be the column, and one technique may be for other columns.
    assert why_words((LONG.format("balance"), ["balance"]), old) is None
    assert why_words(("Calibrate by contact", None), ("Isotonic regression", [])) is None


def test_typed_changes_are_near_only_by_their_numbers() -> None:
    def made(operation: str, column: str, bins: int | None) -> dict[str, object]:
        return {"features": [[operation, [["column", column]], [], bins, None]], "filled": {}}

    assert why_features(made("bin", "age", 4), made("bin", "age", 5)) is not None
    assert why_features(made("bin", "age", 4), made("bin", "balance", 4)) is None
    assert why_features(made("log", "age", None), made("is_missing", "age", None)) is None

    assert why_settings(("good_quality", 100), ("good_quality", 110)) is not None
    assert why_settings(("good_quality", 100), ("good_quality", 120)) is None
    assert why_settings(("good_quality", 100), ("medium_quality", 100)) is None
