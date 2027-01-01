"""The datasets, and what was done on each, over all of its runs.

Two runs are on the same data if its hash is the same. The name that they were given does not count,
as the same data was recorded under two names. Such data is listed once, under its newest name, and
every name leads to it.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from agentic_ml_team import campaigns, notebook
from agentic_ml_team.store import (
    Attempt,
    Champion,
    DatasetThreshold,
    EvaluationRules,
    Experiment,
    LogicalJob,
    NotebookEntry,
    Opening,
    ProposalRecord,
    Score,
    Step,
)
from agentic_ml_team.ui import code_view, judgements, queries, sequence, views
from agentic_ml_team.ui.rounds import proposal_name
from agentic_ml_team.ui.views import Json, label


def on_dataset(
    rows: Iterable[queries.RunRow], name: str, version: str | None = None
) -> list[queries.RunRow]:
    """The runs on the data that has the name, those under another name too."""
    rows = list(rows)
    data = {
        row.run.data_hash
        for row in rows
        if row.dataset.partition("@")[0] == name
        and version in (None, row.dataset.partition("@")[2])
    }
    return [row for row in rows if row.run.data_hash in data]


def _newest_names(rows: Iterable[queries.RunRow]) -> dict[str, list[str]]:
    """The names of each data hash, the newest first. ``rows`` are newest first."""
    found: dict[str, list[str]] = {}
    for row in rows:
        names = found.setdefault(row.run.data_hash, [])
        if (name := row.dataset.partition("@")[0]) not in names:
            names.append(name)
    return found


def dataset(engine: Engine, rows: Sequence[queries.RunRow], name: str) -> Json:
    """One dataset under the name that was asked for, with every version in ``rows``."""
    found = datasets(engine, rows)
    versions = [version for one in found for version in one["versions"]]
    others = {other for one in found for other in (one["name"], *one["also"])} - {name}
    return {"name": name, "also": sorted(others), "versions": versions}


def datasets(engine: Engine, rows: Sequence[queries.RunRow]) -> list[Json]:
    """Every dataset with a run, and its versions. Those with the newest run come first."""
    with Session(engine) as session:
        tried = _tries_by_run(session)
        rules = {one.data_hash: one for one in session.scalars(select(EvaluationRules))}
        opened = {one.data_hash: one.opened_at for one in session.scalars(select(Opening))}
    names = _newest_names(rows)
    found: dict[str, dict[str, list[queries.RunRow]]] = {}
    for row in rows:  # Newest first.
        name, version = names[row.run.data_hash][0], row.dataset.partition("@")[2]
        found.setdefault(name, {}).setdefault(version, []).append(row)
    return [
        {
            "name": name,
            "also": sorted(
                {other for runs in versions.values() for other in names[runs[0].run.data_hash]}
                - {name}
            ),
            "versions": [
                {
                    "version": version,
                    "rules": rules_row(rules.get(runs[0].run.data_hash)),
                    "opened": opened.get(runs[0].run.data_hash),
                    "runs": len(runs),
                    "tries": sum(tried.get(row.run.id, 0) for row in runs),
                    "cost_usd": float(sum(row.run.cost_usd for row in runs)),
                    "running": sum(row.driven for row in runs),
                    "latest": runs[0].run.created_at,
                }
                for version, runs in versions.items()
            ],
        }
        for name, versions in found.items()
    ]


def _tries_by_run(session: Session) -> Mapping[UUID, int]:
    counted = session.execute(
        select(ProposalRecord.run_id, func.count(ProposalRecord.experiment_id)).group_by(
            ProposalRecord.run_id
        )
    )
    return {run_id: count for run_id, count in counted}


def rules_row(rules: EvaluationRules | None) -> Json | None:
    if rules is None:
        return None
    return {
        "target": rules.target,
        "metric": rules.metric,
        "label": label(rules.metric),
        "n_folds": rules.n_folds,
        "n_seeds": rules.n_seeds,
        "group_column": rules.group_column,
        "frozen": rules.created_at,
    }


def version(engine: Engine, rows: Sequence[queries.RunRow], name: str) -> Json:
    """One version of a dataset: its rules, its runs, and whether its test set was opened."""
    data_hash = rows[0].run.data_hash
    ids = [row.run.id for row in rows]
    short = rows[0].dataset.partition("@")[2]
    with Session(engine) as session:
        tried = _tries_by_run(session)
        proposed = session.execute(
            select(ProposalRecord.run_id, func.count())
            .where(ProposalRecord.run_id.in_(ids))
            .group_by(ProposalRecord.run_id)
        ).all()
        last_rounds = session.execute(
            select(Step.run_id, func.max(Step.round))
            .where(Step.run_id.in_(ids), Step.round.is_not(None))
            .group_by(Step.run_id)
        ).all()
        champions = session.execute(
            select(Champion.run_id, func.max(Champion.number))
            .where(Champion.run_id.in_(ids))
            .group_by(Champion.run_id)
        ).all()
        thresholds = session.scalars(
            select(DatasetThreshold)
            .where(DatasetThreshold.data_hash == data_hash)
            .order_by(DatasetThreshold.metric)
        ).all()
        opening = session.get(Opening, data_hash)
        # Each only once the test set is open, and never the loss of a row.
        scores = session.execute(
            select(Score.run_id, Score.metric, Score.of_baseline, Score.value)
            .where(Score.data_hash == data_hash, Score.split == "test")
            .order_by(Score.run_id, Score.of_baseline, Score.metric)
        ).all()
        rules = session.get(EvaluationRules, data_hash)
    ideas = {run_id: count for run_id, count in proposed}
    rounds = {run_id: last for run_id, last in last_rounds}
    crowned = {run_id: number for run_id, number in champions}
    keys = {row.run.id: row.run.run_key for row in rows}
    return {
        "name": name,
        "also": [one for one in _newest_names(rows)[data_hash] if one != name],
        "version": short,
        "data_hash": data_hash,
        "rules": rules_row(rules),
        "thresholds": [
            {"metric": one.metric, "label": label(one.metric), "value": one.value,
             "seed_noise": one.seed_noise, "seeds": one.seeds}
            for one in thresholds
        ],
        "test_set": {
            "opened": None if opening is None else opening.opened_at,
            "scores": [
                {
                    "run_id": str(run_id),
                    "run_key": keys.get(run_id, str(run_id)),
                    "label": label(metric),
                    "of_baseline": of_baseline,
                    "value": value,
                }
                for run_id, metric, of_baseline, value in scores
            ],
        },
        "runs": [
            views.run_row(row)
            | {
                "tries": tried.get(row.run.id, 0),
                "ideas": ideas.get(row.run.id, 0),
                "rounds": rounds.get(row.run.id, 0),
                "champion": crowned.get(row.run.id),
            }
            for row in rows
        ],
    }  # fmt: skip


def history(engine: Engine, rows: Sequence[queries.RunRow]) -> Json:
    """Every idea that any run on the dataset had, newest first, with what came of it.

    ``assessment`` says why it lost and where that leaves the idea, as the newest campaign on the
    same data sees it, and ``flagged`` how many places
    of its code the diff check flagged. Each is None for a try that has none recorded.
    """
    runs = {row.run.id: row for row in rows}
    with Session(engine) as session:
        proposals = session.execute(
            select(ProposalRecord, Experiment)
            .outerjoin(Experiment, Experiment.id == ProposalRecord.experiment_id)
            .where(ProposalRecord.run_id.in_(runs))
            .order_by(ProposalRecord.created_at.desc(), ProposalRecord.number.desc())
        ).all()
        entries: dict[UUID, list[NotebookEntry]] = {}
        for entry in session.scalars(
            select(NotebookEntry)
            .join(Experiment, Experiment.id == NotebookEntry.experiment_id)
            .where(Experiment.run_id.in_(runs))
            .order_by(NotebookEntry.id)
        ):
            entries.setdefault(entry.experiment_id, []).append(entry)
        costs = {
            experiment_id: float(usd)
            for experiment_id, usd in session.execute(
                select(LogicalJob.experiment_id, func.sum(Attempt.cost_usd))
                .join(Attempt, Attempt.logical_job_id == LogicalJob.id)
                .join(Experiment, Experiment.id == LogicalJob.experiment_id)
                .where(Experiment.run_id.in_(runs))
                .group_by(LogicalJob.experiment_id)
            )
        }
        owners = {
            experiment_id: run_id
            for experiment_id, run_id in session.execute(
                select(Experiment.id, Experiment.run_id).where(Experiment.run_id.in_(runs))
            )
        }
        alike: dict[str, list[queries.RunRow]] = {}
        for row in rows:
            alike.setdefault(row.run.data_hash, []).append(row)
        judged = {
            experiment_id: one
            for mine in alike.values()
            for experiment_id, one in queries.judged_in(session, mine).items()
        }
    metrics = {run_id: _metric(run_id, entries, owners) for run_id in runs}
    notes: dict[UUID, list[NotebookEntry]] = {run_id: [] for run_id in runs}
    for entry in sorted((one for found in entries.values() for one in found), key=lambda e: e.id):
        notes[owners[entry.experiment_id]].append(entry)
    refusals = {
        (owners[entry.experiment_id], entry.details["proposal"]): entry.summary
        for found in entries.values()
        for entry in found
        if entry.step == "propose" and "repeats" in entry.details
    }
    return {
        "tries": [
            _tried(
                runs[record.run_id],
                record,
                experiment,
                [] if experiment is None else entries.get(experiment.id, []),
                notes[record.run_id],
                metrics[record.run_id],
                refusals.get((record.run_id, proposal_name(record))),
                None if experiment is None else costs.get(experiment.id, 0.0),
                None if experiment is None else judged.get(experiment.id),
            )
            for record, experiment in proposals
        ]
    }


def _metric(
    run_id: UUID, entries: Mapping[UUID, list[NotebookEntry]], owners: Mapping[UUID, UUID]
) -> str:
    begun = [
        notebook.Found(entry, 1, "")
        for experiment_id, found in entries.items()
        if owners[experiment_id] == run_id
        for entry in found
    ]
    return sequence.criteria(begun).metric


def _tried(
    row: queries.RunRow,
    record: ProposalRecord,
    experiment: Experiment | None,
    entries: list[NotebookEntry],
    notes: list[NotebookEntry],
    metric: str,
    refused: str | None,
    cost: float | None,
    judged: campaigns.Judged | None,
) -> Json:
    ruled = [entry for entry in entries if entry.step == "decide"]
    gains: Mapping[str, Any] = ruled[-1].details.get("gains", {}) if ruled else {}
    check = code_view.diff_check(entries)
    ended = ruled[-1].summary if ruled else None if experiment is None else experiment.status_reason
    state = (
        "not tested" if experiment is None else views.state_of(experiment.status, driven=row.driven)
    )
    if refused is not None or record.repeats_id is not None:
        state = "refused as a repeat"
    return {
        "run_id": str(row.run.id),
        "run_key": row.run.run_key,
        "version": row.dataset.partition("@")[2],
        "run_started": row.run.created_at,
        "name": proposal_name(record),
        "round": record.round,
        "type": record.type,
        "hypothesis": record.hypothesis,
        "tested": experiment is not None,
        "state": state,
        "meaning": None if experiment is None else notebook.MEANING[experiment.status],
        "reason": refused or ended,
        "metric": label(metric),
        "gain": gains.get(metric, {}).get("mean"),
        "se": gains.get(metric, {}).get("se"),
        "others": [
            {"label": label(name), "gain": gain.get("mean")}
            for name, gain in gains.items()
            if name != metric
        ],
        "assessment": judgements.judged(entries, judged),
        "prediction": judgements.prediction(notes, proposal_name(record)),
        "duplicates": judgements.duplicates(notes, proposal_name(record)),
        "flagged": None if check is None or not check.checked else len(check.flagged),
        "cost_usd": cost,
        "at": record.created_at,
    }


def notebook_of(
    engine: Engine,
    rows: Iterable[queries.RunRow],
    *,
    words: str,
    kind: notebook.EntryKind | None,
    limit: int,
) -> Json:
    """The dataset's notebook over all of its runs, newest first, as ``mlteam notebook search``."""
    runs = {row.run.run_key: str(row.run.id) for row in rows}
    with Session(engine) as session:
        found = [
            one
            for one in notebook.search(session, words=words, kind=kind, limit=None)
            if one.run_key in runs
        ]
        made = session.execute(
            select(ProposalRecord.run_id, Experiment.number, ProposalRecord.number)
            .join(Experiment, Experiment.id == ProposalRecord.experiment_id)
            .where(ProposalRecord.run_id.in_([UUID(run_id) for run_id in runs.values()]))
        )
        names = {(str(run_id), number): f"P{proposal}" for run_id, number, proposal in made}
    return {
        "entries": [
            views.found_row(one)
            | {
                "run_id": runs[one.run_key],
                "try_name": names.get((runs[one.run_key], one.experiment), "baseline"),
            }
            for one in found[:limit]
        ],
        "total": len(found),
    }
