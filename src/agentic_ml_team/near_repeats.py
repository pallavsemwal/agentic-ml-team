"""Whether a proposed change is nearly the same as an earlier one, and why.

``proposals.fingerprint`` finds exact repeats. This finds the same idea with another number or in
other words. It is plain logic, so the same two changes always get the same answer, and each answer
says why in words that the user can check. It leans towards letting an idea through: a repeat costs
one experiment, and a wrong refusal loses an idea.

**Typed changes** are near-repeats if they differ only in a number: the bins of a feature, or a time
limit within ``CLOSE_LIMIT``. Columns, operations, methods and patterns make another idea.

**Changes in words** are near-repeats if they are for the same columns and either

- say the same, but for numbers and a word here and there (``SAME_WORDS``), or
- name the same technique of ``TECHNIQUES``. These are ideas whose variants stand or fall together:
  in the Bank Marketing campaign, a sigmoid calibrator was rejected and an isotonic one was tried
  next. Counting shared words cannot tell those from unrelated ideas, as most words of a proposal
  are about folds and held-out rows. Stacking and blending are left out: what is stacked matters.

Calibration for each group of one column is another idea than calibration of everything. A change
says which columns it is for in a field of its own (``proposals.OtherChange``). The text is not
searched for them, as a column can have the name of an everyday word, such as ``previous`` (#140).
Two exceptions:

- The very same text is a repeat, whatever columns are given with it. Otherwise a proposer could get
  the same change through by giving others.
- A change recorded before the field existed has unknown columns. It counts only if all the words
  are the same, but for numbers and fillers, as then the columns in them are too.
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


def why_words(
    one: tuple[str, Collection[str] | None], other: tuple[str, Collection[str] | None]
) -> str | None:
    """Why two changes in words are nearly the same, or None if they are not.

    Each is its description and the columns that it is for: none if it is for no column in
    particular, and None if that is not known.
    """
    (text, columns), (other_text, other_columns) = one, other
    if _words(text) == _words(other_text):
        return "it says nearly the same"
    if columns is None or other_columns is None:
        return "it says nearly the same" if _same_words(text, other_text, share=1) else None
    if set(columns) != set(other_columns):
        return None
    if _same_words(text, other_text):
        return "it says nearly the same"
    techniques = _techniques(text)
    if techniques and techniques == _techniques(other_text):
        where = f" by {', '.join(sorted(columns))}" if columns else ""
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


def why_close(one: Mapping[str, Any], other: Mapping[str, Any]) -> str | None:
    """The same for the settings of two embedding recipes (``neural_changes``)."""
    apart = []
    for name in sorted({*one, *other}):
        mine, theirs = one.get(name), other.get(name)
        if mine == theirs:
            continue
        if not all(isinstance(value, int | float) for value in (mine, theirs)):
            return None
        assert mine is not None and theirs is not None
        if abs(mine - theirs) > CLOSE_LIMIT * max(abs(mine), abs(theirs)):
            return None
        apart.append(f"its {name} of {mine:g} is close to {theirs:g}")
    return " and ".join(apart) or "it leads to the same settings"


def _techniques(description: str) -> frozenset[str]:
    proposed = _LEFT_OUT.sub(" ", description)
    return frozenset(name for name, pattern in _TECHNIQUES.items() if pattern.search(proposed))


def _words(description: str) -> list[str]:
    return re.findall(r"\w+", description.lower())


def _same_words(one: str, other: str, share: float = SAME_WORDS) -> bool:
    mine, theirs = (
        {word for word in _words(text) if word not in _FILLER and not word.isdigit()}
        for text in (one, other)
    )
    if not mine or not theirs or mine & _NEGATIONS != theirs & _NEGATIONS:
        return False
    return 2 * len(mine & theirs) / (len(mine) + len(theirs)) >= share


def _without_numbers(value: Any) -> Any:
    """In normal form, only the options of an operation are numbers."""
    if isinstance(value, Mapping):
        return {name: _without_numbers(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_without_numbers(item) for item in value]
    return None if isinstance(value, int) else value
