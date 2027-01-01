"""One try in full: the idea, what the notebook says of it, its code, its jobs and its scores.

A try is named after its proposal, such as P12, and the run's own first experiment is ``baseline``.
A proposal that was refused or never picked has a page too, with what there is.
"""

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentic_ml_team import notebook
from agentic_ml_team.store import (
    Attempt,
    Build,
    Experiment,
    LogicalJob,
    NotebookEntry,
    Outcome,
    ProposalRecord,
    Run,
    Training,
)
from agentic_ml_team.ui import code_view, explain, judgements, queries, rounds, views
from agentic_ml_team.ui.rounds import RoundView, proposal_name
from agentic_ml_team.ui.views import Json, label, words

BASELINE = "baseline"


def names(view: queries.RunView) -> list[str]:
    return [BASELINE, *(proposal_name(record) for record in view.loop.proposals)]


def find(view: queries.RunView, name: str) -> tuple[ProposalRecord | None, Experiment | None]:
    """The proposal and its experiment. Neither: there is no such try."""
    if name == BASELINE:
        first = (one for one in view.loop.experiments.values() if one.number == 1)
        return None, next(first, None)
    record = next((one for one in view.loop.proposals if proposal_name(one) == name), None)
    if record is None or record.experiment_id is None:
        return record, None
    return record, view.loop.experiments[record.experiment_id]


def page(engine: Engine, view: queries.RunView, name: str) -> Json | None:
    record, experiment = find(view, name)
    if record is None and experiment is None:
        return None
    entries = [] if experiment is None else entries_on(view, experiment.id)
    mine = [] if record is None else rounds_of(view, record)
    fixed = views.criteria_of(view)
    jobs = [] if experiment is None else jobs_of(engine, view, experiment)
    builds = [] if experiment is None else builds_of(view, experiment)
    spread = None
    if experiment is not None:
        found = [s for s in views.spreads_of(view, fixed.metric) if s.candidate.id == experiment.id]
        spread = (
            views.spread_row(engine, view, found[0], fixed.metric, fixed.min_gain)
            if found
            else None
        )
    reviews = [entry for entry in entries if entry.step == "critique"]
    everyone = names(view)
    at = everyone.index(name)
    return {
        "run": views.run_row(view.row),
        "name": name,
        "previous": everyone[at - 1] if at else None,
        "next": everyone[at + 1] if at + 1 < len(everyone) else None,
        "proposal": None if record is None else proposal_row(engine, view, record),
        "experiment": None
        if experiment is None
        else {
            "id": str(experiment.id),
            "number": experiment.number,
            "status": views.state_of(experiment.status, driven=view.row.driven),
            "meaning": notebook.MEANING[experiment.status],
            "reason": experiment.status_reason,
            "hypothesis": experiment.hypothesis,
            "code_commit": experiment.code_commit,
            "config_hash": experiment.config_hash,
            "package": experiment.package,
        },
        "stages": [
            views.item_row(engine, view, item, fixed.metric)
            for item in views.experiment_items(view)
            if experiment is not None and item.experiment_id == experiment.id
        ],
        "metric": {"name": fixed.metric, "label": label(fixed.metric)},
        "scores": [] if experiment is None else score_rows(engine, view, experiment, record),
        "rulings": [ruling for one in mine if (ruling := ruling_row(view, one)) is not None],
        "picks": [
            {"round": one.number, "picks": views.picks(one)} for one in mine if one.lead is not None
        ],
        "notebook": [
            views.entry_row(entry)
            for entry in entries
            # Of the try itself. What it says of others stays, marked as a judgement.
            if entry.step == judgements.LOOKED_BACK or not judgements.is_judgement(entry)
        ],
        "diff_check": check_row(code_view.diff_check(entries)),
        "builds": views.build_rows(engine, builds),
        "review": views.review_row(reviews[-1]) if reviews else None,
        "jobs": jobs,
        "errors": errors_of(view, experiment, builds, jobs, mine),
        "spread": spread,
        "totals": totals(jobs, builds, mine),
        "calls": [
            views.call_row(call, driven=view.row.driven)
            for one in reversed(mine)
            for node in one.nodes
            if node.name in ("build", "critique")
            for call in node.calls
        ],
    }


def rounds_of(view: queries.RunView, record: ProposalRecord) -> list[RoundView]:
    """The rounds that ran it, newest first: a try and its nomination are two."""
    return [one for one in view.rounds if one.proposal is not None and one.proposal.id == record.id]


def entries_on(view: queries.RunView, experiment_id: UUID) -> list[NotebookEntry]:
    """Oldest first."""
    return [one.entry for one in reversed(view.entries) if one.entry.experiment_id == experiment_id]


def builds_of(view: queries.RunView, experiment: Experiment) -> list[rounds.Tried]:
    return [tried for tried in view.loop.builds if tried.experiment_id == experiment.id]


def proposal_row(engine: Engine, view: queries.RunView, record: ProposalRecord) -> Json:
    name, draft = proposal_name(record), record.draft
    base = view.loop.experiments[record.base_id or record.parent_id]
    reasons = [
        found.entry.details["reasons"].get(name)
        for found in view.entries
        if found.entry.step == "propose" and found.entry.details.get("reasons", {}).get(name)
    ]
    return views.idea_row(view, record) | {
        "reason": reasons[0] if reasons else None,
        "competing_explanation": draft.get("competing_explanation"),
        "explanation_kind": draft.get("explanation_kind"),
        "disproof": draft.get("disproof"),
        "finding_ids": draft.get("finding_ids") or [],
        "change": views.change_of(record),
        "builds_on": views.experiment_name(view, base),
        "settings": settings_changed(view, record),
        "refusal": refusal(engine, view, record),
        "let_through": let_through(view, name),
    }


def settings_changed(view: queries.RunView, record: ProposalRecord) -> list[Json]:
    """Which effective settings differ from those of what it builds on. Empty too if that is a
    baseline, whose settings are in the code alone.
    """
    base = record.base_id or record.parent_id
    source = next((p for p in view.loop.proposals if p.experiment_id == base), None)
    if source is None:
        return []
    old, new = source.config, record.config
    return [
        {
            "name": words(key),
            "before": views.as_text(old.get(key)),
            "after": views.as_text(new.get(key)),
        }
        for key in new
        if old.get(key) != new[key]
    ]


# What the notebook's entry about a refusal has of its own, beside what is shown in words.
_KNOWN = {
    "proposal", "repeats", "nearly_because", "type", "round", "refusals", "turn",
    "earlier_campaign",
}  # fmt: skip


def let_through(view: queries.RunView, name: str) -> Json | None:
    """Which idea that an earlier campaign dropped it repeats, and what it says is different. None
    for one that repeats nothing, or that was refused for it.
    """
    for found in view.entries:
        said = found.entry.details
        if found.entry.step == "propose" and said.get("let_through") == name:
            earlier = said.get("earlier_campaign") or {}
            return {
                "because": said.get("nearly_because"),
                "different": said.get("different"),
                "run_id": earlier.get("run_id"),
                "proposal": earlier.get("proposal"),
                "result": earlier.get("result"),
            }
    return None


def refusal(engine: Engine, view: queries.RunView, record: ProposalRecord) -> Json | None:
    """Which earlier idea it repeats, also one of another campaign, and what came of that."""
    entry = views.refusal_entries(view).get(proposal_name(record))
    if entry is None and record.repeats_id is None:
        return None
    earlier = None
    if record.repeats_id is not None:
        with Session(engine) as session:
            earlier = _earlier(session, record.repeats_id, view.row.run.id)
    details = {} if entry is None else entry.details
    named = details.get("earlier_campaign") or {}
    if earlier is not None and named.get("result"):
        earlier["result"] = named["result"]
    return {
        "summary": None if entry is None else entry.summary,
        "because": details.get("nearly_because"),
        "repeats": details.get("repeats"),
        "earlier": earlier,
        "more": {
            words(key): views.as_text(value)
            for key, value in details.items()
            if key not in _KNOWN and isinstance(value, str | int | float)
        },
    }


def _earlier(session: Session, proposal_id: UUID, this_run: UUID) -> Json:
    record = session.get_one(ProposalRecord, proposal_id)
    run = session.get_one(Run, record.run_id)
    experiment = (
        None if record.experiment_id is None else session.get_one(Experiment, record.experiment_id)
    )
    ruling = None
    if experiment is not None:
        ruling = session.scalars(
            select(NotebookEntry)
            .where(NotebookEntry.experiment_id == experiment.id, NotebookEntry.step == "decide")
            .order_by(NotebookEntry.id.desc())
            .limit(1)
        ).one_or_none()
    return {
        "name": proposal_name(record),
        "run_id": str(run.id),
        "run_key": run.run_key,
        "same_campaign": run.id == this_run,
        "hypothesis": record.hypothesis,
        "status": "not tested" if experiment is None else words(experiment.status),
        "meaning": "not run yet" if experiment is None else notebook.MEANING[experiment.status],
        "result": None if ruling is None else ruling.summary,
    }


# What came of it.


def ruling_row(view: queries.RunView, one: RoundView) -> Json | None:
    entries = one.node("decide").entries
    if not entries:
        return None
    fixed = rounds.criteria(view.entries)
    metric = fixed.get("primary_metric") or views.criteria_of(view).metric
    explained = views.ruling_of(one, explain.rule(view.entries), metric)
    gains = entries[-1].details.get("gains", {})
    return {
        "round": one.number,
        "nomination": one.lead is not None and one.lead.nominates,
        "outcome": None if one.outcome is None else words(one.outcome),
        "explained": views.explained_row(explained),
        "summary": entries[-1].summary,
        "gains": [
            {
                "metric": name,
                "label": label(name),
                "mean": gain.get("mean"),
                "se": gain.get("se"),
                "t": gain.get("t"),
            }
            for name, gain in gains.items()
        ],
    }


def score_rows(
    engine: Engine, view: queries.RunView, experiment: Experiment, record: ProposalRecord | None
) -> list[Json]:
    """Every metric, recall included, beside the champion's over the same seeds."""
    import numpy as np

    from agentic_ml_team.metrics import direction, mean_score

    seeds = views.scored_seeds(view, experiment.number)
    champion = None if record is None else view.loop.experiments[record.parent_id]
    if champion is not None:
        known = views.scored_seeds(view, champion.number)
        shared = tuple(seed for seed in seeds if seed in known)
    else:
        shared = ()

    def score(of: UUID, metric: str, over: Sequence[int]) -> float:
        loss = views.measured(engine, view, of, metric, over).mean
        return mean_score(metric, np.array([loss]))

    if not seeds:
        return []
    return [
        {
            "metric": metric,
            "label": label(metric),
            "direction": str(direction(metric)),
            "value": score(experiment.id, metric, shared or seeds),
            "champion": score(champion.id, metric, shared)
            if champion is not None and shared
            else None,
            "seeds": list(shared or seeds),
        }
        for metric in views.metrics_of(view)
    ]


def check_row(check: code_view.DiffCheck | None) -> Json:
    """``recorded`` is false for a try from before there was a check."""
    if check is None:
        return {"recorded": False, "checked": False, "problem": None, "flagged": 0}
    return {
        "recorded": True,
        "checked": check.checked,
        "problem": check.problem,
        "flagged": len(check.flagged),
    }


# Its jobs.


def jobs_of(engine: Engine, view: queries.RunView, experiment: Experiment) -> list[Json]:
    """Every attempt at every job of the experiment, oldest first."""
    fits = {fit.attempt.id: fit for fit in view.fits}
    metrics = [name for name in views.metrics_of(view) if name != "brier"]
    with Session(engine) as session:
        found = session.execute(
            select(LogicalJob, Attempt, Training.train_s)
            .join(Attempt, Attempt.logical_job_id == LogicalJob.id)
            .outerjoin(Training, Training.attempt_id == Attempt.id)
            .where(LogicalJob.experiment_id == experiment.id)
            .order_by(Attempt.created_at, LogicalJob.fold)
        ).all()
    rows = []
    for job, attempt, train_s in found:
        if attempt.id in fits:
            rows.append(views.fit_row(view, fits[attempt.id], metrics))
            continue
        rows.append(
            views.job_row(view, job.split, attempt)
            | {
                "experiment": experiment.number,
                "seed": None,
                "fold": None,
                "train_s": train_s,
                "cut_off": False,
                "counts": False,
                "scores": {},
            }
        )
    return rows


def errors_of(
    view: queries.RunView,
    experiment: Experiment | None,
    builds: Sequence[rounds.Tried],
    jobs: Sequence[Json],
    mine: Sequence[RoundView],
) -> list[Json]:
    found: list[Json] = []
    judged = (Outcome.EVALUATED, Outcome.ACCEPTED, Outcome.REJECTED)  # So nothing went wrong.
    if experiment is not None and experiment.status_reason and experiment.status not in judged:
        found.append({"what": "How it ended", "detail": experiment.status_reason})
    for tried in builds:
        if tried.build.problem:
            found.append(
                {"what": f"Code on a sample, try {tried.number}", "detail": tried.build.problem}
            )
    for job in jobs:
        said = job["reason"] in [one["detail"] for one in found if one["what"].startswith("Code")]
        if job["state"] in ("failed", "lost") and not said:
            place = "" if job["fold"] is None else f" {job['fold']}, seed {job['seed']}"
            what = f"{job['what'].capitalize()}{place}, try {job['number']}: {job['state']}"
            found.append({"what": what, "detail": job["reason"] or "no reason was recorded"})
    for one in reversed(mine):
        for node in one.nodes:
            if node.name in ("build", "score", "decide", "critique"):
                found += [
                    {"what": f"Round {one.number}, {node.name}", "detail": error}
                    for error in node.errors
                ]
            found += [
                {"what": f"{call.agent}, try {call.number}", "detail": call.error or call.problem}
                for call in node.calls
                if node.name in ("build", "critique") and (call.error or call.problem)
            ]
    return found


def totals(jobs: Sequence[Json], builds: Sequence[rounds.Tried], mine: Sequence[RoundView]) -> Json:
    """What it took. The agents' cost is that of the engineer and the critic: the diagnosis, the
    proposals and the pick are for the whole round.
    """
    calls = [
        call
        for one in mine
        for node in one.nodes
        if node.name in ("build", "critique")
        for call in node.calls
    ]
    gpu = [job["gpu_s"] for job in jobs if job["gpu_s"] is not None]
    return {
        "compute_usd": sum(job["cost_usd"] for job in jobs),
        "agents_usd": float(queries.total_cost(calls)),
        "gpu_s": sum(gpu) if gpu else None,
        "jobs_s": sum(job["seconds"] or 0 for job in jobs),
        "jobs": len(jobs),
        "retries": sum(job["number"] > 1 and job["what"] != "code on a sample" for job in jobs),
        "repairs": rounds.repairs(builds),
        "where": sorted({job["where"] for job in jobs if job["where"] != "not recorded"}),
    }


# Its code.


def code(engine: Engine, view: queries.RunView, name: str, against: UUID | None) -> Json | None:
    """Its last code beside that of another experiment of the run: the one that the diff check
    names, or else the one that it was built on.
    """
    record, experiment = find(view, name)
    if record is None and experiment is None:
        return None
    check = None if experiment is None else code_view.diff_check(entries_on(view, experiment.id))
    said: Json = {
        "problem": None,
        "against": None,
        "options": [],
        "files": [],
        "check": check_row(check),
    }
    if experiment is None:
        return said | {"problem": "It was never built, so it has no code."}
    with Session(engine) as session:
        try:
            final = files_of(session, view, experiment.id)
        except code_view.NotRecorded as error:
            return said | {"problem": f"Its code is not there: {error}."}
        if record is None:  # The baseline is what the others are compared with.
            return said | {"files": code_view.files(final, final, ())}
        others = comparable(view, record, experiment)
        wanted = against or (None if check is None else check.against)
        chosen = wanted if wanted in others else record.base_id or record.parent_id
        said["options"] = [{"id": str(one), "name": text} for one, text in others.items()]
        said["against"] = str(chosen)
        flagged = () if check is None else check.flagged
        try:
            old = files_of(session, view, chosen)
        except code_view.NotRecorded as error:
            problem = f"The code of {others[chosen]} is not there: {error}. This is its own code."
            return said | {"problem": problem, "files": code_view.files(final, final, flagged)}
    return said | {"files": code_view.files(old, final, flagged)}


def comparable(
    view: queries.RunView, record: ProposalRecord, experiment: Experiment
) -> dict[UUID, str]:
    """The baseline, every champion before it, and the try that it was built on."""
    first = next(one.id for one in view.loop.experiments.values() if one.number == 1)
    found = {first: "the baseline"}
    for champion in view.loop.champions:
        if champion.experiment_id not in (first, experiment.id):
            one = view.loop.experiments[champion.experiment_id]
            if one.number < experiment.number:
                found[one.id] = f"champion {champion.number} ({views.experiment_name(view, one)})"
    for other in (record.parent_id, record.base_id):
        if other is not None and other not in found:
            found[other] = views.experiment_name(view, view.loop.experiments[other])
    return found


def files_of(session: Session, view: queries.RunView, experiment_id: UUID) -> dict[str, str]:
    """An experiment's last code. That of one that no engineer built, such as a baseline, is worked
    out from the first one that was built on it.
    """
    builds = [tried for tried in view.loop.builds if tried.experiment_id == experiment_id]
    if builds:
        return dict(session.get_one(Build, builds[-1].build.attempt_id).files)
    if any(record.experiment_id == experiment_id for record in view.loop.proposals):
        raise code_view.NotRecorded("the engineer left none that was kept")
    for record in view.loop.proposals:
        if record.experiment_id is None or (record.base_id or record.parent_id) != experiment_id:
            continue
        for tried in view.loop.builds:
            if tried.experiment_id == record.experiment_id:
                build = session.get_one(Build, tried.build.attempt_id)
                try:
                    return code_view.before(build.files, build.diff)
                except code_view.NotRecorded:
                    continue
    raise code_view.NotRecorded("no try was built on it, and its own code is not recorded")
