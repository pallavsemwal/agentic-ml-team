"""What agents and checks made of a try, next to its facts: why it lost, what that says of the idea,
what its proposal predicted, and which earlier idea it may repeat.

The notebook has each as an entry, in the format of #204. Older runs have none, which is None here
and "not recorded" in the app. An entry that cannot be read counts as not recorded. The status of an
older try is worked out by ``campaigns`` from the other records, which is said too. Nothing here
reads the database or decides anything.
"""

from collections.abc import Iterable
from typing import Any

from agentic_ml_team.campaigns import Judged
from agentic_ml_team.notebook import EntryKind
from agentic_ml_team.store import NotebookEntry

Json = dict[str, Any]

REFLECT, PREDICTION, DUPLICATES = "reflect", "prediction", "duplicate_check"
# What a campaign found out about the losses of earlier ones, before its first proposals.
LOOKED_BACK = "look_back"

CAUSES = {
    "idea": "the idea itself",
    "recipe": "the training recipe",
    "harness": "a bug in the harness",
    "compute": "too little compute",
    "measurement": "the measurement",
    "unknown": "not known",
}
# What each status says to a reader. A confounded idea lost, but not by its own fault.
STATUSES = {
    "supported": "the result supports it",
    "refuted": "tested, and it did not help",
    "confounded": "lost for another reason, open to retest",
    "untested": "not judged yet, or never given a fair test",
}
# Said of a confounded idea whose loss has no known cause.
_UNEXPLAINED = "lost, and it is not known why: open to retest"


def is_judgement(entry: NotebookEntry) -> bool:
    """Whether the entry is a guess or a prediction, to be kept apart from the facts."""
    return entry.step in (REFLECT, LOOKED_BACK) or entry.details.get("guess") is True


def assessment(entries: Iterable[NotebookEntry]) -> Json | None:
    """Why a try lost and where that leaves its idea: its latest such entry, given oldest first.

    ``guess``: an agent judged it. Otherwise plain code set the status.
    """
    found = [e for e in entries if e.step == REFLECT and e.kind == EntryKind.HYPOTHESIS.value]
    if not found:
        return None
    entry, details = found[-1], found[-1].details
    cause, status = details.get("cause"), details.get("idea_status")
    evidence = details.get("evidence")
    return {
        "recorded": True,
        "summary": entry.summary,
        "at": entry.created_at,
        "guess": details.get("guess") is not False,  # Unless it says so, it is a guess.
        "written_by_run": details.get("written_by_run"),
        **_said(status, cause),
        "evidence": [str(one) for one in evidence] if isinstance(evidence, list) else [],
    }


def judged(entries: Iterable[NotebookEntry], now: Judged | None) -> Json | None:
    """The same, as the next campaign goes by it: ``now`` is what ``campaigns`` says of the try,
    from its entry or, without one that counts, from the other records. Then ``recorded`` is
    false.
    """
    found = assessment(entries)
    if now is None:
        return found
    if found is not None and (found["status"], found["cause"]) == (now.status, now.cause):
        return found
    return {
        "recorded": False,
        "summary": now.why,
        "at": None,
        "guess": now.guess,
        "written_by_run": None,
        **_said(now.status, now.cause),
        "evidence": list(now.evidence),
    }


def _said(status: Any, cause: Any) -> Json:
    """Both, and each in words."""
    said = None if status is None else STATUSES.get(status, str(status))
    return {
        "cause": cause,
        "cause_said": None if cause is None else CAUSES.get(cause, str(cause)),
        "status": status,
        "status_said": _UNEXPLAINED if (status, cause) == ("confounded", "unknown") else said,
    }


def about(entries: Iterable[NotebookEntry], step: str, kind: EntryKind, name: str) -> Any:
    """The details of the latest entry of that step about a proposal of the run, such as P3."""
    found = [
        e.details
        for e in entries
        if e.step == step and e.kind == kind.value and e.details.get("proposal") == name
    ]
    return found[-1] if found else None


def prediction(entries: Iterable[NotebookEntry], name: str) -> Json | None:
    """What the proposal predicted, and whether that held. ``held`` is None until it is known."""
    entries = list(entries)
    forecast = about(entries, PREDICTION, EntryKind.HYPOTHESIS, name)
    became = about(entries, PREDICTION, EntryKind.RESULT, name)
    said = forecast or became
    if said is None or "slice" not in said or "direction" not in said:
        return None
    cites = said.get("cites")
    return {
        "slice": str(said["slice"]),
        "direction": str(said["direction"]),
        "cites": [str(one) for one in cites] if isinstance(cites, list) else [],
        "change": None if became is None else became.get("change"),
        "held": None if became is None else became.get("held"),
    }


def duplicates(entries: Iterable[NotebookEntry], name: str) -> Json | None:
    """Which earlier ideas the proposal is like."""
    found = about(entries, DUPLICATES, EntryKind.RESULT, name)
    if found is None or "flagged" not in found:
        return None
    matches = found.get("matches")
    return {
        "flagged": bool(found["flagged"]),
        "matches": [
            {
                "run_id": str(one.get("run")),
                "proposal": str(one.get("proposal")),
                "similarity": one.get("similarity"),
                "status": one.get("idea_status"),
                "status_said": STATUSES.get(str(one.get("idea_status")), one.get("idea_status")),
            }
            for one in (matches if isinstance(matches, list) else [])
            if isinstance(one, dict)
        ],
    }
