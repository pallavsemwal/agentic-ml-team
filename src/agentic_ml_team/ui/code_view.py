"""The code of a try beside the code that it started from, and what the diff check flagged in it.

The code that a try started from is not recorded, but the change from it is (``Build.diff``). So it
is worked out backwards, from the try's own files and that change. That needs nothing but Postgres,
and still works after mlteam's own training code has changed.

Nothing here reads the database.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from agentic_ml_team.engineer import diff
from agentic_ml_team.notebook import EntryKind
from agentic_ml_team.store import NotebookEntry

DIFF_CHECK = "diff_check"
_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_NONE = "/dev/null"


class NotRecorded(Exception):
    """The records do not say what the code was."""


def before(after: Mapping[str, str], change: str) -> dict[str, str]:
    """The files that ``change``, a diff by ``engineer.diff``, turned into ``after``."""
    found = dict(after)
    lines = _lines(change)
    at = 0
    try:
        while at < len(lines):
            old, new = _name(lines[at], "--- ", "a/"), _name(lines[at + 1], "+++ ", "b/")
            at += 2
            name = new if old is None else old
            if name is None:
                raise NotRecorded("the recorded change names no file")
            kept = [] if new is None else after[new].splitlines()
            made: list[str] = []
            taken = 0  # How many lines of the new file are dealt with.
            while at < len(lines) and (hunk := _HUNK.match(lines[at])):
                at += 1
                old_left, new_left = int(hunk[2] or 1), int(hunk[4] or 1)
                # An empty range names the line before it.
                start = int(hunk[3]) - (1 if new_left else 0)
                made += kept[taken:start]
                taken = start + new_left
                while old_left or new_left:
                    sign, line = lines[at][:1], lines[at][1:]
                    at += 1
                    old_left -= sign != "+"
                    new_left -= sign != "-"
                    if sign != "+":
                        made.append(line)
            made += kept[taken:]
            if old is None:
                found.pop(name)
            else:
                found[old] = "\n".join(made) + "\n"
    except (IndexError, KeyError):
        raise NotRecorded("the recorded change does not fit the recorded code") from None
    if _lines(diff(found, after)) != _lines(change):
        raise NotRecorded("the recorded change does not fit the recorded code")
    return found


def _lines(change: str) -> list[str]:
    """Without empty ones, which come only from a file whose last line break alone changed."""
    return [line for line in change.split("\n") if line]


def _name(line: str, sign: str, side: str) -> str | None:
    if not line.startswith(sign):
        raise NotRecorded("the recorded change cannot be read")
    name = line.removeprefix(sign)
    return None if name == _NONE else name.removeprefix(side)


# What the loop's diff check records on a try (the format is in #204).


@dataclass(frozen=True)
class Flag:
    """Lines of the final code that the diff check holds to be outside the idea."""

    file: str
    start_line: int  # From 1. Both are included.
    end_line: int
    reason: str


@dataclass(frozen=True)
class DiffCheck:
    checked: bool
    against: UUID | None  # The experiment that the code was compared with.
    flagged: Sequence[Flag] = ()
    problem: str | None = None  # Why the check itself failed.


def diff_check(entries: Iterable[NotebookEntry]) -> DiffCheck | None:
    """The latest of a try's entries, which are oldest first. None: it is from before there was one.

    One that cannot be read counts as a check that failed, and never as one that found nothing.
    """
    kind = EntryKind.RESULT.value
    found = [one for one in entries if one.step == DIFF_CHECK and one.kind == kind]
    if not found:
        return None
    details = found[-1].details
    try:
        against = None if details.get("against") is None else UUID(details["against"])
        if details["checked"] is not True:
            return DiffCheck(False, against, problem=details.get("problem") or "no reason recorded")
        flagged = [
            Flag(str(one["file"]), int(one["start_line"]), int(one["end_line"]), str(one["reason"]))
            for one in details["flagged"]
        ]
    except (KeyError, TypeError, ValueError, AttributeError):
        return DiffCheck(False, None, problem="what it recorded cannot be read")
    return DiffCheck(True, against, flagged)


def files(
    old: Mapping[str, str], new: Mapping[str, str], flagged: Sequence[Flag]
) -> list[dict[str, Any]]:
    """Every file of either side: the changed ones first, then by name. Line numbers are kept inside
    the file, as lines removed at its end are flagged at the line after it.
    """

    def last(name: str) -> int:
        return max(1, len(new.get(name, "").splitlines()))

    found = [
        {
            "name": name,
            "before": old.get(name),
            "after": new.get(name),
            "changed": old.get(name, "").splitlines() != new.get(name, "").splitlines()
            or (name in old) != (name in new),
            "flags": [
                {
                    "start_line": min(max(1, flag.start_line), last(name)),
                    "end_line": min(max(1, flag.start_line, flag.end_line), last(name)),
                    "reason": flag.reason,
                }
                for flag in flagged
                if flag.file == name
            ],
        }
        for name in sorted({*old, *new})
    ]
    return sorted(found, key=lambda file: not file["changed"])
