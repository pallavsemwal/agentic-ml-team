"""The digest of a dataset's notebook: what every campaign on the data tried and what came of it,
for the proposer and the lead before each pick (#203).

**Facts.** For each try: the idea, what its code changed against the baseline, its scores against
the baseline and why it ended. What the code changed is worked out from the recorded code and
settings, never from what an agent says about it. The reason is the one in the view for agents,
which has no private notes.

**Causes.** Under the facts, each try has the status of its idea and why it lost
(``campaigns.Judged``). Where that is a judgement, all of it is on a line that calls it a guess.
Ideas that lost for another cause than themselves, or for an unknown one, are listed as open to
retest. Nothing that judges a score reads any of it.

**One dataset.** ``campaigns`` gives only the tries of runs on the same data. A result that cannot
be compared with this run's is named, and its numbers are left out.

**Size.** ``Size.characters`` is the most that the digest may have. This campaign's tries come
first, then those of the others, the latest first. A try that does not fit loses its lines of code
first, and the digest says what was left out.

**What goes with it.** ``for_proposer`` adds the general lessons, the recipe card of the model's
family (``recipe``) and the slices of the development queries (``slices``), and says what a proposal
must take from them.

The critic gets none of it (planning doc 9.2).
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Self
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agentic_ml_team import campaigns, diff_check, engineer, lessons, neural_changes, notebook
from agentic_ml_team.campaigns import PastTry
from agentic_ml_team.config import Settings
from agentic_ml_team.metrics import LABELS
from agentic_ml_team.neural_changes import NeuralConfig
from agentic_ml_team.proposals import PREDICT
from agentic_ml_team.recipe import Card
from agentic_ml_team.slices import Report
from agentic_ml_team.store import (
    Champion,
    Experiment,
    JobSplit,
    LogicalJob,
    NotebookEntry,
    Outcome,
    ProposalRecord,
    Result,
    RowLoss,
    Run,
)


@dataclass(frozen=True)
class Size:
    characters: int
    # Of each try's code, the most changed lines that are shown.
    code_lines: int

    @classmethod
    def of(cls, settings: Settings) -> Self:
        return cls(settings.digest_characters, settings.digest_code_lines)


@dataclass(frozen=True)
class Memory:
    """What agents learn from in a campaign that goes by its dataset's notebook."""

    size: Size
    # The most that the recipe card may take.
    recipe_characters: int
    # How similar two changes in words are at least, to count as a close match.
    close_at: float

    @classmethod
    def of(cls, settings: Settings) -> Self:
        return cls(Size.of(settings), settings.recipe_characters, settings.duplicate_similarity)


@dataclass(frozen=True)
class Digest:
    text: str
    # The names of the tries in it, which a proposal can cite.
    tries: tuple[str, ...]


# What the code changed, from the records.


def unapply(after: Mapping[str, str], diff: str) -> dict[str, str]:
    """The files before a diff of ``engineer.diff`` was made, from those after it."""
    before = dict(after)
    for part in re.split(r"^(?=--- .+\n\+\+\+ )", diff, flags=re.MULTILINE):
        header = re.match(r"--- (?:a/)?(.+)\n\+\+\+ (?:b/)?(.+)\n", part)
        if header is None:
            continue
        old, new = header[1], header[2]
        if old == "/dev/null":  # It was added.
            del before[new]
            continue
        lines = [] if new == "/dev/null" else after[new].splitlines()
        found: list[str] = []
        at = 0
        for line in part[header.end() :].split("\n"):
            if hunk := re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", line):
                # An empty part starts after the line that it names.
                start = int(hunk[1]) - (hunk[2] != "0")
                found += lines[at:start]
                at = start
            elif line.startswith("-"):
                found.append(line[1:])
            elif line.startswith("+"):
                at += 1
            elif line.startswith(" "):
                found.append(line[1:])
                at += 1
        before[old] = "\n".join([*found, *lines[at:]])
    return before


@dataclass(frozen=True)
class _Code:
    """A try's code against its run's baseline."""

    settings: list[str]
    # How many lines of code were added to each file and how many taken away, without comments.
    counts: dict[str, tuple[int, int]]
    lines: list[str]


def _baseline_files(session: Session, past: PastTry) -> dict[str, str] | None:
    """The code of the run's baseline, from the recorded diffs of what was built on it."""
    record, build = past.record, past.build
    while build is not None:
        before = unapply(build.files, build.diff)
        base = record.base_id or record.parent_id
        earlier = session.scalar(select(ProposalRecord).where(ProposalRecord.experiment_id == base))
        if earlier is None:
            return before
        record, build = earlier, campaigns.last_build(session, base)
    return None


def _code(session: Session, past: PastTry) -> _Code | None:
    """None if no code of it was ever run."""
    before = _baseline_files(session, past)
    if before is None or past.build is None:
        return None
    after = past.build.files
    old, new = (json.loads(files.get(engineer.SETTINGS, "{}")) for files in (before, after))
    usual = NeuralConfig().settings if neural_changes.is_neural(past.record.config) else {}
    settings = [
        f"{name} {_value(old.get(name, usual.get(name)))} -> {_value(new.get(name))}"
        for name in sorted({*old, *new})
        if old.get(name, usual.get(name)) != new.get(name, usual.get(name))
    ]
    counts, lines = {}, []
    for name in sorted(name for name in {*before, *after} if name != engineer.SETTINGS):
        one, other = (
            {name: engineer.bare(files[name]) if name.endswith(".py") else files[name]}
            if name in files
            else {}
            for files in (before, after)
        )
        changed = [
            line for line in engineer.diff(one, other).splitlines()[2:] if line[:1] in ("+", "-")
        ]
        if changed:
            added = sum(line[0] == "+" for line in changed)
            counts[name] = added, len(changed) - added
            lines += [line for line in changed if line[1:].strip()]
    return _Code(settings, counts, lines)


def _value(value: Any) -> str:
    return "not set" if value is None else json.dumps(value)


# Its scores.


def _mean_losses(session: Session, experiment_id: UUID) -> dict[str, float]:
    """The mean loss over all that counts of its cross-validation, by metric."""
    each = (
        select(RowLoss.metric, func.unnest(RowLoss.losses).label("loss"))
        .join(Result, Result.id == RowLoss.result_id)
        .join(LogicalJob, LogicalJob.id == Result.logical_job_id)
        .where(
            LogicalJob.experiment_id == experiment_id,
            LogicalJob.split == JobSplit.CV,
            Result.authoritative,
        )
        .subquery()
    )
    rows = session.execute(select(each.c.metric, func.avg(each.c.loss)).group_by(each.c.metric))
    return {metric: loss for metric, loss in rows}


def _scores(session: Session, past: PastTry) -> str | None:
    """Its gains over its run's baseline. None if it was never scored."""
    ruled = session.scalar(
        select(NotebookEntry.details)
        .where(NotebookEntry.experiment_id == past.experiment.id, NotebookEntry.step == "decide")
        .order_by(NotebookEntry.id.desc())
        .limit(1)
    )
    if ruled is None:
        return None
    gains = {metric: gain["mean"] for metric, gain in ruled["gains"].items()}
    how = f"seeds {', '.join(map(str, ruled['seeds']))}"
    number = session.scalar(
        select(Champion.number).where(Champion.experiment_id == past.record.parent_id)
    )
    if number != 1:  # The ruling was against a later champion.
        baseline = session.scalars(
            select(Experiment.id).where(Experiment.run_id == past.run.id, Experiment.number == 1)
        ).one()
        before, after = (_mean_losses(session, one) for one in (baseline, past.experiment.id))
        against = ", ".join(_gain(metric, gain) for metric, gain in gains.items())
        gains = {name: before[name] - after[name] for name in gains if {name} <= {*before, *after}}
        how = f"the means over all seeds of each; against champion {number}: {against}"
    return f"{', '.join(_gain(metric, gain) for metric, gain in gains.items())} ({how})"


def _gain(metric: str, gain: float) -> str:
    return f"{LABELS.get(metric, metric)} {gain:+.4f}"


# The other entries on it.


def _entry(session: Session, experiment_id: UUID, step: str) -> NotebookEntry | None:
    return session.scalar(
        select(NotebookEntry)
        .where(NotebookEntry.experiment_id == experiment_id, NotebookEntry.step == step)
        .order_by(NotebookEntry.id.desc())
        .limit(1)
    )


def _check(session: Session, past: PastTry) -> str:
    entry = _entry(session, past.experiment.id, diff_check.STEP)
    if entry is None:
        return "not recorded"
    flagged = [
        f"{one['file']} lines {one['start_line']}-{one['end_line']}: {one['reason'].rstrip('.')}"
        for one in entry.details["flagged"]
    ]
    if flagged:
        return f"flagged, so the score is not only about the idea. {'; '.join(flagged)}"
    return "none found" if entry.details["checked"] else "the check failed"


def _ended(past: PastTry, reason: str | None, *, own: bool) -> str:
    status = past.experiment.status
    if status == Outcome.EVALUATED:
        said = "tested with few seeds and not dropped, but never nominated, so no rule judged it"
        return f"a live try: {said}. {past.experiment.status_reason or ''}".rstrip(". ")
    if status in (Outcome.PENDING, Outcome.RUNNING, Outcome.FINISHED) and not own:
        return "never finished: its campaign stopped before"
    return ": ".join(part for part in (notebook.meaning(status, reason), reason) if part)


# The digest.


def build(
    session: Session,
    run: Run,
    size: Size,
    *,
    causes: bool = True,
    until: datetime | None = None,
) -> Digest:
    """The digest for a campaign of this run. It is the same for the same records. Only a replay
    leaves out the ``causes``, or the runs that began after ``until``.
    """
    found = campaigns.tries(session, run, until=until)
    reasons = {
        (one.id, entry.experiment): entry.reason
        for one in {past.run.id: past.run for past in found}.values()
        for entry in notebook.compact_view(session, one.id)
    }
    own = [past for past in found if past.run.id == run.id]
    # The latest campaign first, and each one's tries in order.
    others = sorted(
        (past for past in found if past.run.id != run.id),
        key=lambda past: (past.incomparable is not None, -past.run.created_at.timestamp()),
    )
    left_out: list[str] = []
    shortened: list[str] = []
    parts: list[str] = []
    told: list[PastTry] = []
    # What follows the tries, so that it always has room.
    room = size.characters - len(_HEAD) - _ROOM_FOR_THE_END
    for past in [*own, *others]:
        reason = reasons.get((past.run.id, past.experiment.number))
        whole, short = _render(
            session, past, reason, lines=size.code_lines, own=past.run.id == run.id, causes=causes
        )
        if len(short) + 2 > room:
            left_out.append(past.name)
            continue
        fits = len(whole) + 2 <= room
        if not fits:
            shortened.append(past.name)
        parts.append(whole if fits else short)
        room -= len(parts[-1]) + 2
        told.append(past)
    if not parts and not left_out:
        parts.append("Nothing was tried on this dataset yet.")
    untested = _never_tested(session, run, found, until)
    # One that another try refuted since is not open: a repeat of it is refused.
    refuted = [past.record.draft["change"] for past in found if past.refuted]
    again = [
        past.name
        for past in told
        if causes
        and past.judged.status == "confounded"
        and past.record.draft["change"] not in refuted
    ]
    end = _end(left_out, shortened, again, untested, room + _ROOM_FOR_THE_END)
    return Digest("\n\n".join([_HEAD, *parts, *end]), tuple(past.name for past in told))


_HEAD = """Every try on this dataset, in this campaign and the earlier ones. A try is named by its \
campaign and proposal. Gains are against the baseline: above zero is better. All lines are facts \
from the records, but for those that begin with "Guess"."""
_ROOM_FOR_THE_END = 1_000


def _render(
    session: Session,
    past: PastTry,
    reason: str | None,
    *,
    lines: int,
    own: bool,
    causes: bool,
) -> tuple[str, str]:
    """The try with at most ``lines`` of its changed code, and without any."""
    which = "this campaign" if own else "an earlier campaign"
    said = [
        f"{past.name} ({which}, {past.record.type})",
        f"  Idea: {' '.join(past.record.hypothesis.split())}",
        f"  Change: {json.dumps(past.record.draft['change'], ensure_ascii=False)}",
    ]
    if past.incomparable is not None:
        said.append(f"  Result left out, as it cannot be compared: {past.incomparable}")
        said += _judged(past) if causes else []
        return "\n".join(said), "\n".join(said)
    code = _code(session, past)
    shown: list[str] = []
    if code is None:
        said.append("  Code against the baseline: none was built")
    else:
        counts = [f"{name} +{more} -{less} lines" for name, (more, less) in code.counts.items()]
        settings = [f"settings {'; '.join(code.settings)}"] if code.settings else []
        said.append(f"  Code against the baseline: {', '.join([*settings, *counts])}")
        shown = [f"    {line}" for line in code.lines[:lines]]
        if more := len(code.lines) - len(shown):
            shown.append(f"    ({more} changed lines are not shown)")
    rest = []
    if scores := _scores(session, past):
        rest.append(f"  Gain over the baseline: {scores}")
    rest.append(f"  Ended: {_ended(past, reason, own=own)}")
    if past.build is not None:
        rest.append(f"  Changes outside the idea: {_check(session, past)}")
    rest += _prediction(session, past)
    rest += _judged(past) if causes else []
    return "\n".join([*said, *shown, *rest]), "\n".join([*said, *rest])


def _judged(past: PastTry) -> list[str]:
    """What became of its idea, for a try that has ended."""
    if past.experiment.status in (Outcome.PENDING, Outcome.RUNNING, Outcome.FINISHED):
        return []
    judged = past.judged
    cause = "" if judged.cause is None else f", cause {judged.cause}"
    why = " ".join(judged.why.split())
    if judged.guess:
        return [f"  Guess, which may be wrong: the idea is {judged.status}{cause}. {why}"]
    said = [f"  Status of the idea: {judged.status}{cause}"]
    if judged.status != "untested":  # Else how it ended says all.
        said.append(f"  Why: {why}")
    return said


def _prediction(session: Session, past: PastTry) -> list[str]:
    entry = session.scalar(
        select(NotebookEntry)
        .where(
            NotebookEntry.experiment_id == past.experiment.id,
            NotebookEntry.step == PREDICT,
            NotebookEntry.kind == notebook.EntryKind.RESULT.value,
        )
        .order_by(NotebookEntry.id.desc())
        .limit(1)
    )
    if entry is None:
        return []
    said = entry.details
    held = "held" if said["held"] else "did not hold"
    return [
        f"  Predicted: {said['slice']} {said['direction']}. It changed by {said['change']:+.4f}: "
        f"that {held}"
    ]


def _never_tested(
    session: Session, run: Run, found: Sequence[PastTry], until: datetime | None
) -> list[str]:
    """What earlier campaigns proposed and no one tried, each change once. For this campaign, the
    list of ideas has them.
    """
    others = campaigns.runs_on_the_data(session, run, until=until)
    rows = session.execute(
        select(ProposalRecord.draft)
        .join(Run, Run.id == ProposalRecord.run_id)
        .where(
            Run.id.in_(one.id for one in others if one.id != run.id),
            ProposalRecord.round >= 1,
            ProposalRecord.experiment_id.is_(None),
            ProposalRecord.repeats_id.is_(None),
        )
        .order_by(Run.created_at.desc(), ProposalRecord.number)
    ).scalars()
    changes = dict.fromkeys(json.dumps(row["change"], ensure_ascii=False) for row in rows)
    tested = {json.dumps(past.record.draft["change"], ensure_ascii=False) for past in found}
    return [change for change in changes if change not in tested]


def _end(
    left_out: list[str], shortened: list[str], again: list[str], untested: list[str], room: int
) -> list[str]:
    """What was left out, the ideas that are open to retest, and those that were never tried for as
    far as there is room.
    """

    def listed(names: Sequence[str], most: int = 12) -> str:
        more = len(names) - most
        return ", ".join(names[:most]) + (f" and {more} more" if more > 0 else "")

    end = []
    if left_out:
        end.append(f"Left out for lack of room, {len(left_out)} tries: {listed(left_out)}.")
    if shortened:
        end.append(f"Their changed lines were left out for lack of room: {listed(shortened)}.")
    if again:
        end.append(
            "Open to retest, as their losses say little about the ideas, and no reason is needed: "
            f"{listed(again)}."
        )
    room -= sum(len(part) + 2 for part in end)
    title = "Proposed by an earlier campaign and never tested, so each may be proposed again:"
    note = "({} more were left out for lack of room)"
    room -= len(title) + 2 + len(note) + 4
    shown: list[str] = []
    for change in untested:
        if len(change) + 3 > room:
            break
        shown.append(f"- {change}")
        room -= len(change) + 3
    if untested and room >= 0:
        cut = len(untested) - len(shown)
        end.append("\n".join([title, *shown, *([note.format(cut)] if cut else [])]))
    return end


# What agents are told with it.

# What a proposal cites in place of a slice if there are none.
WHOLE_SET = "whole_set"


@dataclass(frozen=True)
class Learned:
    """What the proposer gets besides its own run, and what a proposal can take from it."""

    text: str
    # What a proposal can cite: lines of the recipe card, tries and slices. Without slices, it can
    # also cite the whole set and say why. If there is nothing, it need not cite anything.
    recipe: tuple[str, ...] = ()
    tries: tuple[str, ...] = ()
    # Also what it can predict. Without slices, it need not predict anything.
    slices: tuple[str, ...] = ()

    def problem(
        self,
        slice: str | None,
        direction: str | None,
        cites: Sequence[str],
        whole_set_reason: str | None = None,
    ) -> str | None:
        """What a proposal lacks, or None."""
        if self.slices and (slice not in self.slices or direction is None):
            return f"slice must be one of: {', '.join(self.slices)}; and direction up or down"
        if not self.slices and (slice is not None or direction is not None):
            return "slice and direction must be null: this task has no slices"
        there = (*self.recipe, *self.slices, *self.tries)
        citable = there if self.slices else (WHOLE_SET, *there)
        if unknown := [name for name in cites if name not in citable]:
            return f"cites names what is not there: {', '.join(unknown)}"
        if there and not cites:
            if self.slices:
                return (
                    "cites must name at least one line of the recipe card, slice or try, such as "
                    f"{self.slices[0]}"
                )
            return (
                "cites must name at least one thing that is there. This task has no slices, so "
                f'cite the whole set: cites ["{WHOLE_SET}"], with one line in whole_set_reason'
            )
        if WHOLE_SET in cites and whole_set_reason is None:
            return f"whole_set_reason must say in one line why it cites {WHOLE_SET}"
        return None


def for_proposer(
    digest: Digest | None,
    card: Card | None = None,
    slices: Report | None = None,
    *,
    recipe_characters: int = 0,
    new_method: bool = False,
) -> Learned:
    """The part of the proposer's prompt on what was learned so far. Without a digest, the campaign
    began before there was one, and it gets only the general lessons.
    """
    general = f"General lessons, which hold for every task:\n{lessons.render()}\n\n"
    if digest is None:
        return Learned(general)
    shown, lines = ("", ()) if card is None else card.render(recipe_characters)
    names = () if slices is None else slices.names
    asked = [
        "- different, for each proposal: null, unless it is an idea that an earlier campaign "
        "refuted, in the same or nearly the same form. Such a proposal is refused unless different "
        "says what is new about it this time, in one or two short sentences: what makes it another "
        "test, and not only that it deserves another chance. "
        + (
            "A confounded idea may come back as it was. So may an untested one, unless the rule "
            "for retry says otherwise."
            if new_method
            else "A confounded or untested idea may come back as it was."
        )
    ]
    if names:
        asked.append(
            "- slice and direction: the slice below that the change should move most, by its name, "
            "and whether its score will go up or down against the champion. We check that after it "
            "is scored."
        )
    else:
        asked.append("- slice and direction: null.")
    kinds = [
        *([f"a line of the recipe card, such as {lines[0]}"] if lines else []),
        *(["a slice, by its name"] if names else []),
        *(
            [f"a try of the notebook, by its name, such as {digest.tries[0]}"]
            if digest.tries
            else []
        ),
    ]
    if names:
        asked.append(
            f"- cites: what the proposal goes by, at least one of: {'; '.join(kinds)}. Cite only "
            "what led you to it.\n"
            "- whole_set_reason: null."
        )
    elif kinds:
        asked.append(
            f'- cites: this task has no slices, so cite the whole set: "{WHOLE_SET}". Add what '
            f"else led you to the proposal, if anything did: {'; '.join(kinds)}.\n"
            "- whole_set_reason: one line on why the change should help on the whole set."
        )
    else:
        asked.append(
            "- cites: an empty list, as there is nothing to cite yet.\n- whole_set_reason: null."
        )
    parts = [
        general.rstrip(),
        "You are also the researcher of this dataset. Read what follows before you choose: what "
        "was tried, what the code really changed, and how it ended. A guess may be wrong, and a "
        "proposal that tests a guess is welcome. Besides the above, give:\n" + "\n".join(asked),
        shown,
    ]
    if slices is not None:
        facts = json.dumps(slices.facts, indent=2, ensure_ascii=False)
        parts.append(f"Where the model fails, by slices of the development queries:\n{facts}")
    parts.append(f"The notebook of this dataset:\n{digest.text}")
    return Learned("\n\n".join(part for part in parts if part) + "\n\n", lines, digest.tries, names)


def for_lead(digest: Digest | None) -> str:
    if digest is None:
        return ""
    return (
        "\n\nThe notebook of this dataset follows, with the tries of earlier campaigns. A guess in "
        "it may be wrong. Prefer a proposal that learns from it. One with repeats_earlier is an "
        "idea that an earlier campaign refuted. It may run because the proposer says in different "
        "what is new: judge whether that is a real difference. close_matches are earlier proposals "
        "that look much the same: judge whether the new one would teach the team anything more.\n"
        f"{digest.text}"
    )
