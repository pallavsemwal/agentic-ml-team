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

**Close matches** (#203) are not repeats. ``similarities`` and ``same_but_for_numbers`` find what is
worth telling the lead: an idea in quite other words, or the same one with a much different number.
They are never a reason to refuse. Of the 39 proposals of the first three FiQA campaigns, 15 pairs
of changes in words are the same idea. At the default threshold of 0.36
(``MLTEAM_DUPLICATE_SIMILARITY``) 11 of them match, and 3 pairs that are not the same: one idea that
weights other questions by the same technique.
"""

import re
from collections.abc import Collection, Mapping, Sequence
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


# They say that another attempt is made, or how carefully, but not what it does.
_NO_METHOD = frozenset(
    {
        "try", "again", "different", "another", "new", "strategy", "approach", "retry", "way",
        "method", "instead", "use", "uses", "used", "implementation", "fix", "better", "code",
        "this", "time",
        "change", "do", "something", "else", "solution", "alternative", "improve", "more", "other",
        "please", "just", "modify", "attempt", "rework", "reimplement", "rewrite", "make", "sure",
        "care", "careful", "correct", "proper", "robust", "clean", "simple", "error", "bug", "work",
        "idea", "should", "will", "must", "i", "we", "very", "much", "all", "same",
    }
)  # fmt: skip
# They end like "carefully", but can name a method.
_NO_ADVERBS = frozenset(
    ("anomaly", "apply", "assembly", "family", "multiply", "poly", "reply", "supply")
)


def _stem(word: str) -> str:
    return re.sub(r"(?:ings?|ed|es|s|e)$", "", word) if len(word) > 4 else word


_NO_METHOD_STEMS = frozenset(_stem(word) for word in _NO_METHOD)


def _method_words(text: str) -> set[str]:
    return {
        _stem(word)
        for word in _words(text)
        if word not in _FILLER
        and not word.isdigit()
        and _stem(word) not in _NO_METHOD_STEMS
        and (word in _NO_ADVERBS or not re.fullmatch(r"\w{2,}ly", word))
    }


def new_method(replacement: str, recorded: Sequence[str]) -> bool:
    """Whether a replacement names a method, and one that is in none of the recorded texts on what
    failed. It needs two words that say what it does, or one that only code has, such as float32.
    New numbers and restatements are no method. The code is checked separately (``engineer``).
    """
    terms = _method_words(replacement)
    if len(terms) < 2 and not any(re.search(r"[a-z]+\d|[a-z]_[a-z]", term) for term in terms):
        return False
    return all(
        not _same_words(replacement, old) and bool(terms - _method_words(old)) for old in recorded
    )


def same_values(one: str, other: str) -> bool:
    """Whether two descriptions name the same numbers, or one of them names none. What the code does
    with one value says nothing about another.
    """
    mine, theirs = (
        {float(number) for number in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?:e[+-]?\d+)?", text)}
        for text in (one.lower(), other.lower())
    )
    return not mine or not theirs or mine == theirs


def _without_numbers(value: Any) -> Any:
    """In normal form, only the options of an operation are numbers."""
    if isinstance(value, Mapping):
        return {name: _without_numbers(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_without_numbers(item) for item in value]
    return None if isinstance(value, int) else value


def same_but_for_numbers(one: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    """Whether two changes make the same choices and differ in numbers alone, however much. That is
    no repeat, but close enough to say so.
    """

    def choices(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {name: choices(item) for name, item in value.items()}
        if isinstance(value, list):
            return [choices(item) for item in value]
        return None if isinstance(value, int | float) else value

    return bool(choices(one) == choices(other))


def similarities(text: str, others: Sequence[str]) -> list[float]:
    """How alike a text is to each of the others, from 0 to 1: the cosine of their TF-IDF vectors
    over runs of 3 to 5 letters. Those also match other forms of a word. What all of them say, such
    as "training pairs", counts for little.
    """
    if not others:
        return []
    from sklearn.feature_extraction.text import TfidfVectorizer  # Slow to load.

    vectors = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
    ).fit_transform([text, *others])
    return [round(float(one), 2) for one in (vectors[1:] @ vectors[0].T).toarray()[:, 0]]
