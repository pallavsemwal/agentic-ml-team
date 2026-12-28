"""Which ideas count as the same, on the Bank Marketing campaign of Dec 28, 2026."""

from itertools import combinations

import pytest

from agentic_ml_team.near_repeats import why_features, why_settings, why_words

# What a change could use there: `duration` was dropped.
COLUMNS = frozenset(
    {
        "age", "job", "marital", "education", "default", "balance", "housing", "loan", "contact",
        "day", "month", "campaign", "pdays", "previous", "poutcome",
    }
)  # fmt: skip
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


def test_the_bank_campaign_has_one_near_repeat() -> None:
    found = {
        pair: why
        for pair in combinations(BANK, 2)
        if (why := why_words(BANK[pair[0]], BANK[pair[1]], COLUMNS))
    }
    assert found == {("P1", "P8"): "both are probability calibration"}


@pytest.mark.parametrize(
    ("one", "other", "why"),
    [
        ("Add x times z", "Add x times z", "it says nearly the same"),
        ("Stack a linear model", "stack the linear model.", "it says nearly the same"),
        ("Average 5 models over seeds", "Average 10 models over seeds", "it says nearly the same"),
        ("Bag five models", "Use bootstrap aggregating", "both are bagging"),
        ("Oversample the rare class", "Use class weights", "both are class rebalancing"),
        (
            "Calibrate by contact",
            "Isotonic fit by contact",
            "both are probability calibration by contact",
        ),
    ],
)  # fmt: skip
def test_the_same_idea_in_other_words(one: str, other: str, why: str) -> None:
    assert why_words(one, other, COLUMNS) == why_words(other, one, COLUMNS) == why


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("Stack a linear model", "Stack a nearest-neighbour model"),
        ("Calibrate the probabilities", "Calibrate the probabilities by contact"),
        ("Take the log of balance", "Take the log of age"),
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
def test_another_idea(one: str, other: str) -> None:
    assert why_words(one, other, COLUMNS) is None
    assert why_words(other, one, COLUMNS) is None


def test_typed_changes_are_near_only_by_their_numbers() -> None:
    def made(operation: str, column: str, bins: int | None) -> dict[str, object]:
        return {"features": [[operation, [["column", column]], [], bins, None]], "filled": {}}

    assert why_features(made("bin", "age", 4), made("bin", "age", 5)) is not None
    assert why_features(made("bin", "age", 4), made("bin", "balance", 4)) is None
    assert why_features(made("log", "age", None), made("is_missing", "age", None)) is None

    assert why_settings(("good_quality", 100), ("good_quality", 110)) is not None
    assert why_settings(("good_quality", 100), ("good_quality", 120)) is None
    assert why_settings(("good_quality", 100), ("medium_quality", 100)) is None
