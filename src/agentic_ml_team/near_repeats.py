"""Whether a proposed change is nearly the same as an earlier one, and why.

``proposals.fingerprint`` finds exact repeats. This finds the same idea with another number or in
other words. It is plain logic, so the same two changes always get the same answer, and each answer
says why in words that the user can check. It leans towards letting an idea through: a repeat costs
one experiment, and a wrong refusal loses an idea.

**Typed changes** are near-repeats if they differ only in a number: the bins of a feature, or a time
limit within ``CLOSE_LIMIT``. Columns, operations, methods and patterns make another idea.

**Changes in words** are near-repeats if they name the same columns and either

- say the same, but for numbers and a word here and there (``SAME_WORDS``), or
- name the same technique of ``TECHNIQUES``. These are ideas whose variants stand or fall together:
  in the Bank Marketing campaign, a sigmoid calibrator was rejected and an isotonic one was tried
  next. Counting shared words cannot tell those from unrelated ideas, as most words of a proposal
  are about folds and held-out rows. Stacking and blending are left out: what is stacked matters.

Calibration for each group of one column is another idea than calibration of everything.
"""

import re
from collections.abc import Collection, Mapping
from typing import Any

# Two time limits this close, as a share of the longer one, train nearly the same model.
CLOSE_LIMIT = 0.1

# The share of their words that two descriptions of one idea have in common (Dice).
SAME_WORDS = 0.9

TECHNIQUES = {
    "probability calibration": r"(?:re)?calibrat\w*|isotonic|platt|temperature[- ]scal\w*",
    "class rebalancing": (
        r"class[- ]weight\w*|class[- ]balanc\w*|inverse[- ]class[- ]frequenc\w*|"
        r"(?:over|under)[- ]?sampl\w*|smote"
    ),
    "bagging": r"bag|bags|bagged|bagging|bootstrap[- ]aggregat\w*",
    "target encoding": r"target[- ]encod\w*|mean[- ]encod\w*",
}
_TECHNIQUES = {
    name: re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE) for name, pattern in TECHNIQUES.items()
}
# "without bagging" does not propose bagging.
_LEFT_OUT = re.compile(r"\b(?:no|not|without|instead of|rather than)\s+[\w-]+", re.IGNORECASE)

# They say nothing about the idea.
_FILLER = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "its",
        "of", "on", "that", "the", "then", "to", "with",
    }
)  # fmt: skip
# One of these turns an idea around, however many other words are the same.
_NEGATIONS = frozenset(("no", "not", "never", "without", "except"))


def why_words(one: str, other: str, columns: Collection[str]) -> str | None:
    """Why two changes in words are nearly the same, or None if they are not.

    ``columns`` are those that a change could use. One that the champion drops is best left out:
    proposals name it only to say that they do not use it.
    """
    named = _columns(one, columns)
    if named != _columns(other, columns):
        return None
    if _same_words(one, other):
        return "it says nearly the same"
    techniques = _techniques(one)
    if techniques and techniques == _techniques(other):
        where = f" by {', '.join(sorted(named))}" if named else ""
        return f"both are {' and '.join(sorted(techniques))}{where}"
    return None


def why_features(one: Mapping[str, Any], other: Mapping[str, Any]) -> str | None:
    """The same for what two feature changes make, in normal form (``proposals.Config``)."""
    if _without_numbers(one) == _without_numbers(other):
        return "it makes the same features with other numbers"
    return None


def why_settings(one: tuple[str, int], other: tuple[str, int]) -> str | None:
    """The same for the preset and time limit that two changes of settings lead to."""
    (preset, limit), (other_preset, other_limit) = one, other
    if preset == other_preset and abs(limit - other_limit) <= CLOSE_LIMIT * max(limit, other_limit):
        return f"its time limit of {limit} s is close to {other_limit} s"
    return None


def _columns(description: str, columns: Collection[str]) -> frozenset[str]:
    return frozenset(
        name
        for name in columns
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", description, re.IGNORECASE)
    )


def _techniques(description: str) -> frozenset[str]:
    proposed = _LEFT_OUT.sub(" ", description)
    return frozenset(name for name, pattern in _TECHNIQUES.items() if pattern.search(proposed))


def _same_words(one: str, other: str) -> bool:
    every, others = (re.findall(r"\w+", text.lower()) for text in (one, other))
    if every == others:
        return True
    mine, theirs = (
        {word for word in words if word not in _FILLER and not word.isdigit()}
        for words in (every, others)
    )
    if not mine or not theirs or mine & _NEGATIONS != theirs & _NEGATIONS:
        return False
    return 2 * len(mine & theirs) / (len(mine) + len(theirs)) >= SAME_WORDS


def _without_numbers(value: Any) -> Any:
    """In normal form, only the options of an operation are numbers."""
    if isinstance(value, Mapping):
        return {name: _without_numbers(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_without_numbers(item) for item in value]
    return None if isinstance(value, int) else value
