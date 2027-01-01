"""What the API says about a run, made from the records that ``queries`` reads.

Numbers and times go out as they are, and the app formats them. Losses and gains are as the
acceptance rule counts them, so a positive gain is always better. Text of agents, jobs and briefs
goes out as plain text, which the app must never draw as HTML or Markdown.
"""

import json
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from functools import lru_cache
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy import Engine

from agentic_ml_team import approvals, notebook, reuse
from agentic_ml_team.acceptance import StatisticalRule
from agentic_ml_team.approvals import Gate, Pending
from agentic_ml_team.metrics import LABELS, PLUGINS, Direction, mean_score
from agentic_ml_team.noise import Noise
from agentic_ml_team.query_diagnostics import QueryReport
from agentic_ml_team.records import now
from agentic_ml_team.store import (
    Attempt,
    Decision,
    Experiment,
    JobSplit,
    LlmCall,
    NotebookEntry,
    Outcome,
    ProposalRecord,
)
from agentic_ml_team.ui import charts, explain, judgements, queries, rounds, sequence
from agentic_ml_team.ui.rounds import NODES, RoundView, proposal_name

Json = dict[str, Any]

NO_ROUNDS = "No round has run. `mlteam improve` starts them, on a run that succeeded."


def words(name: str) -> str:
    return name.replace("_", " ")


def state_of(status: str, *, driven: bool) -> str:
    """How a try stands. Only a run that a command drives has a try that runs."""
    if status in (Outcome.PENDING, Outcome.RUNNING) and not driven:
        return "stopped before its end"
    return words(status)


def dollars(amount: Decimal | None) -> float | None:
    return None if amount is None else float(amount)


def span(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    return max(0.0, (end - start).total_seconds())


# Small pieces.


def run_row(row: queries.RunRow) -> Json:
    run = row.run
    name, _, version = row.dataset.partition("@")
    return {
        "id": str(run.id),
        "run_key": run.run_key,
        "dataset": name,
        "version": version,
        "status": row.status,
        # The plain state, for its look. A run has succeeded once its baseline is scored, also
        # while a campaign goes on.
        "state": "running" if row.driven else str(run.status),
        "driven": row.driven,
        "problem": run.status_reason,
        "brief": run.brief,
        "score": None
        if row.score is None
        else {
            "metric": row.score.metric,
            "label": label(row.score.metric),
            "value": row.score.value,
        },
        "cost_usd": float(run.cost_usd),
        "budget_usd": float(run.budget_usd),
        "attempt": run.attempt,
        "started": run.created_at,
        "trains_on": reuse.gpu_of(run.run_key) if run.trains_on is None else run.trains_on,
    }


def label(metric: str) -> str:
    return LABELS.get(metric, words(metric))


def heading(metric: str) -> str:
    """Its name as a heading: with a capital, unless one comes right after, as in nDCG."""
    name = label(metric)
    return name if name[1:2].isupper() else name[:1].upper() + name[1:]


def request_row(request: Decision, run_key: str) -> Json:
    answer = request.verdict or "none yet"
    if request.withdrawn_at is not None:
        answer = "withdrawn"
    return {
        "id": request.id,
        "run_id": str(request.run_id),
        "run_key": run_key,
        "gate": request.gate,
        "subject": request.subject,
        "what": approvals.describe(request),
        "why": request.why,
        "asked": request.requested_at,
        "expires": request.expires_at,
        "answer": answer,
        "opens_test_set": request.gate == Gate.OPEN_TEST_SET,
        "how": approvals.how_to_answer(run_key, request),
    }


def pending(item: Pending) -> Json:
    return request_row(item.request, item.run_key) | {
        "cost_usd": dollars(item.cost_usd),
        "champion": item.champion,
        "hypothesis": item.hypothesis,
    }


def step_row(step: queries.StepRow) -> Json:
    ended = step.ended or (now() if step.status == "running" else None)
    return {
        "name": step.name,
        "status": step.status,
        "started": step.started,
        "seconds": span(step.started, ended),
        "times": step.times,
    }


def call_row(call: LlmCall, *, driven: bool) -> Json:
    """Without its texts, which are long."""
    return {
        "id": str(call.id),
        "agent": call.agent,
        "number": call.number,
        "status": queries.call_status(call, driven=driven),
        "model": call.model,
        "cost_usd": dollars(call.cost_usd),
        "input_tokens": call.input_tokens,
        "output_tokens": call.output_tokens,
        "started": call.started_at,
        "seconds": span(call.started_at, call.ended_at),
        "problem": call.error or call.problem,
    }


def call_texts(call: LlmCall) -> Json:
    return {
        "reply": None if call.reply is None else pretty(call.reply),
        "prompt": call.prompt,
        "reasoning": call.reasoning,
        "reply_schema": json.dumps(call.reply_schema, indent=2),
    }


def pretty(reply: str) -> str:
    try:
        return json.dumps(json.loads(reply), indent=2, ensure_ascii=False)
    except ValueError:
        return reply


def entry_row(entry: NotebookEntry) -> Json:
    guess = entry.details.get("guess") is True
    return {
        "id": entry.id,
        "at": entry.created_at,
        "attempt": entry.attempt,
        "kind": entry.kind,
        "step": entry.step,
        "status": None if entry.status is None else words(entry.status),
        "summary": entry.summary,
        "private_note": entry.private_note,
        "details": json.dumps(entry.details, indent=2, ensure_ascii=False)
        if entry.details
        else None,
        "guess": guess,
        "judgement": judgements.is_judgement(entry),
    }


def found_row(found: notebook.Found) -> Json:
    return entry_row(found.entry) | {"experiment": found.experiment, "run_key": found.run_key}


def explained_row(one: explain.Explained | None) -> Json | None:
    if one is None:
        return None
    checks = [
        {"name": c.name, "passed": c.passed, "measured": c.measured, "needed": c.needed}
        for c in one.checks
    ]
    return {"headline": one.headline, "checks": checks}


# One run.


def criteria_of(view: queries.RunView) -> sequence.Criteria:
    """Before its campaign begins, a run has only the metrics that its baseline was scored by."""
    fixed = sequence.criteria(view.entries)
    scored = [metric for fit in view.fits for metric in fit.losses]
    if scored and fixed.metric not in scored:
        return replace(fixed, metric=scored[0])
    return fixed


def run_page(engine: Engine, view: queries.RunView) -> Json:
    """What the page of a run shows at first. Everything else is asked for when it is opened."""
    fixed = criteria_of(view)
    items = experiment_items(view)
    rule = explain.rule(view.entries)
    ruled = explain.campaign(view.rounds, fixed.metric)
    chart = None
    if ruled:
        chart = (
            charts.campaign(ruled, fixed.min_gain, fixed.metric)
            if fixed.bar is None
            else charts.tries(ruled, fixed.bar, fixed.metric)
        )
    key = view.row.run.run_key
    ended = [found.entry.summary for found in view.entries if found.entry.step == "end"]
    outcomes = [str(one.outcome) for one in view.rounds if one.outcome is not None]
    current = view.current
    latest = view.attempts[0] if view.attempts else None
    return {
        "run": run_row(view.row),
        "reused": view.reused,
        "outcome": words(view.outcome),
        "facts": [{"name": name, "value": value} for name, value in facts(view)],
        "headline": sequence.headline(items, view.rounds[0].number) if view.rounds else None,
        "champion": view.loop.champions[-1].number if view.loop.champions else None,
        "accepted": outcomes.count("accepted"),
        "ruled": len(outcomes),
        "now": None
        if current is None
        else {
            "step": current.step,
            "title": (charts.SETUP | rounds.PLAIN).get(current.step or "", "Between two steps"),
            "round": current.round,
            "seconds": current.seconds,
            "doing": current.doing,
        },
        "activity": [{"at": event.at, "text": event.text} for event in view.activity],
        "job": view.jobs[-1].label if view.jobs else None,
        "waiting": [request_row(request, key) for request in view.waiting],
        "setup": charts.flow(setup_nodes(view)),
        "rounds": [round_row(one, rule, fixed.metric) for one in view.rounds],
        "ended": ended[0] if ended else None,
        "metric": {"name": fixed.metric, "label": label(fixed.metric)},
        "explores": fixed.explores,
        "bar": fixed.bar,
        "min_gain": fixed.min_gain,
        "experiments": [item_row(engine, view, item, fixed.metric) for item in items],
        "ideas": [idea_row(view, record) for record in view.loop.proposals],
        "chart": chart,
        "problems": len(view.problems),
        "attempts": [
            {"number": one.record.number, "state": one.record.state, "reason": one.record.reason}
            for one in view.attempts
        ],
        "cut_off": None if latest is None else _cut_off(view),
    }


def _cut_off(view: queries.RunView) -> str | None:
    folds = view.folds
    if folds is None or not folds.cut_off:
        return None
    return (
        f"The baseline's score is not complete: the time limit cut off {folds.cut_off} of "
        f"{folds.done} fits."
    )


def round_row(one: RoundView, rule: StatisticalRule | None, metric: str) -> Json:
    """A round as the graph shows it. ``node`` has what a node left."""
    explained = ruling_of(one, rule, metric)
    nominates = one.lead is not None and one.lead.nominates
    return {
        "number": one.number,
        "proposal": None if one.proposal is None else proposal_name(one.proposal),
        "nomination": nominates,
        "hypothesis": None if one.proposal is None else one.proposal.hypothesis,
        "outcome": None if one.outcome is None else words(one.outcome),
        "headline": None if explained is None else explained.headline,
        "graph": charts.flow(one.nodes),
    }


def ruling_of(
    one: RoundView, rule: StatisticalRule | None, metric: str
) -> explain.Explained | None:
    entries = one.node("decide").entries
    return explain.decision(entries[-1], rule, metric) if entries else None


def setup_nodes(view: queries.RunView) -> list[rounds.NodeView]:
    """The supervisor's own steps, before the rounds, as the run's latest attempt left them."""
    if not view.attempts:
        return []
    attempt = view.attempts[0]
    nodes = []
    for step in attempt.steps:
        calls = setup_calls(attempt, step)
        costs = [call.cost_usd for call in calls if call.cost_usd is not None]
        nodes.append(
            rounds.NodeView(
                name=step.name,
                status=step.status,
                seconds=step_row(step)["seconds"],
                cost=sum(costs, Decimal(0)) if costs else None,
                times=step.times,
                entries=[
                    found.entry
                    for found in reversed(view.entries)
                    if found.entry.step == step.name and found.experiment == 1
                ],
                calls=calls,
                errors=[
                    problem.detail
                    for problem in view.problems
                    if problem.what == f"Step {step.name}"
                    and problem.attempt == attempt.record.number
                ],
            )
        )
    return nodes


def setup_calls(attempt: queries.AttemptView, step: queries.StepRow) -> list[LlmCall]:
    """Those of its latest time. One clock wrote both."""
    if step.started is None:
        return []
    return [
        call
        for call in attempt.calls
        if call.started_at >= step.started and (step.ended is None or call.started_at <= step.ended)
    ]


def node(engine: Engine, view: queries.RunView, number: int, name: str) -> Json | None:
    """All that one node of a round left. Round 0: the steps before the rounds."""
    driven = view.row.driven
    if number == 0:
        found = next((one for one in setup_nodes(view) if one.name == name), None)
        return None if found is None else _node(found, driven=driven)
    one = next((one for one in view.rounds if one.number == number), None)
    if one is None or name not in NODES:
        return None
    chosen = one.node(name)
    said = _node(chosen, driven=driven)
    match name:
        case "propose":
            said["proposals"] = [
                idea_row(view, record)
                | {
                    "reason": one.reasons.get(proposal_name(record)),
                    "change": change_of(record),
                }
                for record in chosen.proposals
            ]
        case "lead":
            said["picks"] = picks(one)
        case "gates":
            said["policy"] = [
                {"proposal": name, "ruling": "allowed", "why": ""} for name in one.allowed
            ] + [
                {"proposal": name, "ruling": "blocked", "why": ", ".join(map(words, why))}
                for name, why in one.blocked.items()
            ]
            key = view.row.run.run_key
            said["requests"] = [request_row(request, key) for request in chosen.requests]
        case "build":
            said["builds"] = build_rows(engine, chosen.tries)
        case "decide":
            fixed = rounds.criteria(view.entries)
            metric = fixed.get("primary_metric") or criteria_of(view).metric
            ruling = ruling_of(one, explain.rule(view.entries), metric)
            said["decision"] = explained_row(ruling)
        case "critique" if chosen.entries:
            said["review"] = review_row(chosen.entries[-1])
    return said


def _node(one: rounds.NodeView, *, driven: bool) -> Json:
    return {
        "name": one.name,
        "title": (charts.SETUP | rounds.PLAIN)[one.name],
        "who": charts.WHO[one.name],
        "status": one.status,
        "note": one.note,
        "times": one.times,
        "seconds": one.seconds,
        "cost_usd": dollars(one.cost),
        "errors": list(one.errors),
        "entries": [entry_row(entry) for entry in one.entries],
        "calls": [call_row(call, driven=driven) for call in one.calls],
        # Each only for the node that has it.
        "proposals": None,
        "picks": None,
        "policy": None,
        "requests": None,
        "builds": None,
        "decision": None,
        "review": None,
    }


def picks(one: RoundView) -> list[Json]:
    """The lead's pick, and beside it that of the shadow rule, which runs nothing."""
    named = (("The lead", one.lead), ("The shadow rule, which runs nothing", one.shadow))
    return [
        {
            "who": who,
            "proposal": pick.proposal,
            "nominates": pick.nominates,
            "reason": pick.reason,
        }
        for who, pick in named
        if pick is not None
    ]


def build_rows(engine: Engine, tries: Sequence[rounds.Tried]) -> list[Json]:
    """Each try at the code. After a failure, what the next one changed is the fix."""
    rows = []
    for before, tried in zip([None, *tries], tries, strict=False):
        build = tried.build
        ended = "did not work" if build.problem else "worked" if build.package else "no result yet"
        fix = (
            None
            if before is None
            else _code_change(engine, before.build.attempt_id, build.attempt_id)
        )
        rows.append(
            {
                "attempt_id": str(build.attempt_id),
                "number": tried.number,
                "status": ended,
                "summary": build.summary,
                "problem": build.problem,
                "diff": build.diff,
                "fix": fix,
                "after_a_failure": before is not None and before.build.problem is not None,
            }
        )
    return rows


@lru_cache(maxsize=200)
def _code_change(engine: Engine, before: UUID, after: UUID) -> str:
    """Kept between refreshes: the files of a try never change."""
    return queries.code_change(engine, before, after)


def review_row(entry: NotebookEntry) -> Json | None:
    found = explain.review(entry)
    if found is None:
        return None
    return {
        "answers": [
            {"title": title, "question": question, "answer": answer, "reason": reason}
            for title, question, answer, reason in explain.answers(found)
        ],
        "concerns": [
            {
                "kind": words(concern.kind),
                "severity": concern.severity,
                "what": concern.what,
                "quote": concern.quote,
            }
            for concern in found.concerns
        ],
    }


# Ideas and experiments.


def refusal_entries(view: queries.RunView) -> dict[str, NotebookEntry]:
    """The notebook's entry about each refused idea, by proposal."""
    return {
        found.entry.details["proposal"]: found.entry
        for found in reversed(view.entries)
        if found.entry.step == "propose" and "repeats" in found.entry.details
    }


def idea_row(view: queries.RunView, record: ProposalRecord) -> Json:
    name = proposal_name(record)
    experiment = (
        None if record.experiment_id is None else view.loop.experiments[record.experiment_id]
    )
    refused = record.repeats_id is not None or name in refusal_entries(view)
    judged = None if experiment is None else view.judged.get(experiment.id)
    notes = [found.entry for found in reversed(view.entries)]
    own = [] if experiment is None else [n for n in notes if n.experiment_id == experiment.id]
    return {
        "name": name,
        "type": record.type,
        "round": record.round,
        "hypothesis": record.hypothesis,
        "max_cost_usd": float(record.cost_usd),
        "gated_actions": [words(action) for action in record.gated_actions],
        "refused": refused,
        "state": "refused as a repeat"
        if refused
        else "not tested"
        if experiment is None
        else state_of(experiment.status, driven=view.row.driven),
        # Each is None if it is not recorded.
        "assessment": judgements.judged(own, judged),
        "prediction": judgements.prediction(notes, name),
        "duplicates": judgements.duplicates(notes, name),
    }


def as_text(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, list):
        return "; ".join(map(as_text, value)) or "none"
    return str(value)


def change_of(record: ProposalRecord) -> dict[str, str]:
    """What the idea would do, in the proposer's words."""
    return {
        words(key): value if isinstance(value, str) else as_text(value)
        for key, value in (record.draft.get("change") or {}).items()
        if value is not None and key != "type"
    }


def experiment_items(view: queries.RunView) -> list[sequence.Item]:
    if view.folds is None:
        return []
    fixed = criteria_of(view)
    scores = queries.fold_scores(view.fits)
    return sequence.sequence(view.loop, view.rounds, scores, fixed, view.folds.n_folds)


def item_row(engine: Engine, view: queries.RunView, item: sequence.Item, metric: str) -> Json:
    # A score only with every fold done: some folds are easier than others.
    score = None
    if item.seeds:
        loss = measured(engine, view, item.experiment_id, metric, item.seeds).mean
        score = mean_score(metric, np.array([loss]))
    return {
        "round": item.round,
        "name": item.name,
        "what": item.what,
        "state": state_of(item.state, driven=view.row.driven),
        "score": score,
        "gain": item.gain,
        "fits": item.fits,
        "planned": item.planned,
        "builds_on": item.builds_on,
        "idea": item.idea,
    }


def measured(
    engine: Engine, view: queries.RunView, experiment_id: UUID, metric: str, seeds: Sequence[int]
) -> Noise:
    """Kept between refreshes, since it reads a loss for every row, until a result changes."""
    results = [
        fit.result_id
        for fit in view.fits
        if fit.job.experiment_id == experiment_id and fit.result_id is not None
    ]
    return _measured(engine, experiment_id, metric, tuple(seeds), tuple(results))


@lru_cache(maxsize=500)
def _measured(
    engine: Engine,
    experiment_id: UUID,
    metric: str,
    seeds: tuple[int, ...],
    results: tuple[int, ...],
) -> Noise:
    return queries.measured(engine, experiment_id, metric, seeds)


def scored_seeds(view: queries.RunView, experiment: int) -> tuple[int, ...]:
    """The seeds with a result that counts for every fold."""
    done = [s.seed for s in queries.fold_scores(view.fits) if s.experiment == experiment]
    n_folds = 0 if view.folds is None else view.folds.n_folds
    return tuple(seed for seed in sorted(set(done)) if done.count(seed) == n_folds)


def metrics_of(view: queries.RunView) -> list[str]:
    """The metrics of the run's folds, in the order that they are shown in."""
    if any(fit.ndcg_at_10 is not None for fit in view.fits):
        return ["ndcg_at_10", "recall_at_100"]
    return ["log_loss", "brier", "accuracy"]


def facts(view: queries.RunView) -> list[tuple[str, str]]:
    found = []
    if view.rounds:
        champions = view.loop.champions
        champion = f", champion {champions[-1].number}" if champions else ""
        found.append(("Campaign", f"round {view.rounds[0].number}{champion}"))
    if view.current is not None:
        found.append(("Step", view.current.step or "between two steps"))
        found.append(("Doing", view.current.doing))
    if view.jobs:
        found.append(("Fit", view.jobs[-1].label))
    undecided = (None, Outcome.PENDING, Outcome.RUNNING)
    ruled = next((one for one in view.rounds if one.outcome not in undecided), None)
    if ruled is not None:
        name = "" if ruled.proposal is None else f", {proposal_name(ruled.proposal)}"
        outcome = words(str(ruled.outcome))
        found.append(("Last ruling", f"round {ruled.number}{name}: {outcome}"))
    scored = [fit for fit in view.fits if fit.result_id is not None]
    if scored:
        fit = max(scored, key=lambda fit: fit.attempt.ended_at or fit.attempt.created_at)
        losses = ", ".join(f"{metric} {loss:.4f}" for metric, loss in fit.losses.items())
        place = f"experiment {fit.experiment}, fold {fit.job.fold + 1}, seed {fit.job.seed}"
        found.append(("Last result", f"{place}: loss {losses}"))
    elif view.row.score is not None:
        found.append(("Last result", f"{view.row.score.metric} {view.row.score.value:.4f}"))
    return found


# The tabs of a run.


def steps(view: queries.RunView) -> Json:
    return {
        "attempts": [
            {
                "number": one.record.number,
                "recorded": any(step.started is not None for step in one.steps),
                "steps": [step_row(step) for step in one.steps],
                "loop": [step_row(step) for step in one.loop],
                "training": None
                if one.training is None
                else {
                    "preset": one.training.preset,
                    "time_limit_s": one.training.time_limit_s,
                    "train_s": one.training.train_s,
                    "reason": one.training.reason,
                    "dropped_columns": one.training.dropped_columns,
                },
            }
            for one in view.attempts
        ]
    }


def agents(view: queries.RunView) -> Json:
    return {
        "attempts": [
            {
                "number": one.record.number,
                "cost_usd": float(queries.total_cost(one.calls)),
                "calls": [
                    call_row(
                        call, driven=view.row.driven and one.record.number == view.row.run.attempt
                    )
                    for call in one.calls
                ],
            }
            for one in view.attempts
        ]
    }


def scores(engine: Engine, view: queries.RunView) -> Json:
    fixed = rounds.criteria(view.entries)
    metric = fixed.get("primary_metric") or criteria_of(view).metric
    return {
        "candidates": [
            spread_row(engine, view, spread, metric, rounds.min_gain(fixed))
            for spread in spreads_of(view, metric)
        ],
        "nothing": "No candidate has a scored fold yet." if view.rounds else NO_ROUNDS,
    }


def spreads_of(view: queries.RunView, metric: str) -> list[rounds.Spread]:
    n_folds = 0 if view.folds is None else view.folds.n_folds
    return rounds.spreads(view.loop, queries.fold_scores(view.fits), metric, n_folds)


def spread_row(
    engine: Engine, view: queries.RunView, spread: rounds.Spread, metric: str, least: float | None
) -> Json:
    """A candidate beside the champion that it was compared with, on the same rows."""
    champion = candidate = mean = None
    if spread.seeds:
        champion, candidate = (
            charts.Bar(noise.mean, rounds.error_bar(noise))
            for experiment in (spread.champion, spread.candidate)
            for noise in [measured(engine, view, experiment.id, metric, spread.seeds)]
        )
    gain = spread.gain(metric)
    if gain is not None and gain["mean"] is not None and gain["se"] is not None:
        mean = charts.Bar(gain["mean"], gain["se"])
    if spread.ruling is not None:
        said = spread.ruling.summary
    elif spread.proposal.round == 0:
        said = "No rule judged it: you approved dropping what may leak the target."
    else:
        said = "Not decided."
    note = "Error bars are one standard error to each side."
    if len(spread.seeds) == 1:
        note += " With one seed they leave out the noise of seeds, so the real ones are longer."
    if mean is not None and gain is not None:
        t = "none" if gain["t"] is None else f"{gain['t']:.2f}"
        note += f" The gain is {mean.mean:.5f}, with standard error {mean.se:.5f} and t {t}."
    if least is not None:
        note += f" To be accepted it must reach min_gain, {least:g}, and be clear of the noise."
    number = spread.candidate.number
    return {
        "experiment": number,
        "name": proposal_name(spread.proposal),
        "status": words(spread.candidate.status),
        "hypothesis": spread.proposal.hypothesis,
        "champion": spread.champion_number,
        "ruling": said,
        "note": note,
        "cut_off": any(fit.cut_off for fit in view.fits if fit.experiment == number),
        "spread": charts.spread(spread.pairs, champion, candidate, metric),
        "gains": charts.gains(spread.pairs, mean, least, metric),
        "pairs": [
            {
                "seed": pair.seed,
                "fold": pair.fold + 1,
                "champion": pair.champion,
                "candidate": pair.candidate,
                "gain": pair.gain,
            }
            for pair in spread.pairs
        ],
    }


def groups(view: queries.RunView) -> Json:
    """Where each champion fails."""
    found = []
    for item in rounds.diagnoses(view.loop):
        report, causes = item.diagnosis.report, item.causes
        of_queries = isinstance(report, QueryReport)
        rows: list[Json] = []
        chart = None
        if isinstance(report, QueryReport):
            note = (
                f"Mean scores over {report.queries} queries and {report.seeds} seed(s), where "
                "higher is better. Groups may overlap."
            )
            rows = [
                {
                    "id": finding.id,
                    "where": finding.where,
                    "kind": words(finding.kind),
                    "size": finding.queries,
                    "z": finding.z,
                    "cause": causes.get(finding.id),
                    "scores": [
                        {
                            "label": label(metric),
                            "value": value,
                            "elsewhere": finding.scores_elsewhere.get(metric),
                        }
                        for metric, value in finding.scores.items()
                    ],
                }
                for finding in report.findings
            ]
        else:
            note = (
                f"The share of wrong predictions over {report.rows} rows and {report.seeds} "
                "seed(s). Groups may overlap. If a group's error rate is close to the expected "
                "one, its rows are hard and the model knows it."
            )
            if report.findings:
                chart = charts.error_groups(report.findings, report.error_rate)
            rows = [
                {
                    "id": finding.id,
                    "where": finding.where,
                    "kind": words(finding.kind),
                    "size": finding.rows,
                    "z": finding.z,
                    "cause": causes.get(finding.id),
                    "scores": [
                        {
                            "label": "error rate",
                            "value": finding.error_rate,
                            "elsewhere": finding.error_rate_elsewhere,
                        },
                        {
                            "label": "expected error rate",
                            "value": finding.expected_error_rate,
                            "elsewhere": None,
                        },
                        {
                            "label": "share of the loss",
                            "value": finding.share_of_loss,
                            "elsewhere": None,
                        },
                    ],
                }
                for finding in report.findings
            ]
        found.append(
            {
                "champion": item.champion,
                "experiment": item.experiment,
                "summary": item.diagnosis.summary,
                "of_queries": of_queries,
                "note": note,
                "findings": rows,
                "chart": chart,
            }
        )
    return {"diagnoses": found}


def champions(engine: Engine, view: queries.RunView) -> Json:
    metric = criteria_of(view).metric
    names = {p.experiment_id: proposal_name(p) for p in view.loop.proposals}
    shown = metrics_of(view)
    rows, crowned = [], []
    for champion in view.loop.champions:
        experiment = view.loop.experiments[champion.experiment_id]
        seeds = scored_seeds(view, experiment.number)
        noise = {
            name: measured(engine, view, experiment.id, name, seeds)
            for name in dict.fromkeys([*shown, metric])
            if seeds and (name in shown)
        }
        if metric in noise:
            bar = charts.Bar(noise[metric].mean, rounds.error_bar(noise[metric]))
            crowned.append((champion.number, champion.created_at, bar))
        rows.append(
            {
                "champion": champion.number,
                "since": champion.created_at,
                "experiment": experiment.number,
                "proposal": names.get(experiment.id, "baseline"),
                "hypothesis": experiment.hypothesis,
                "scores": [
                    {
                        "label": label(name),
                        "value": mean_score(name, np.array([found.mean])),
                        "se": rounds.error_bar(found),
                    }
                    for name, found in noise.items()
                ],
            }
        )
    chart = charts.champions(crowned, metric) if len(crowned) > 1 else None
    return {"champions": rows[::-1], "chart": chart}


def folds(view: queries.RunView) -> Json:
    found = view.folds
    summary = None
    if found is not None:
        summary = {
            "done": found.done,
            "total": found.total,
            "failed": found.failed,
            "n_seeds": found.n_seeds,
            "frozen_seeds": found.frozen_seeds,
            "champion": found.champion,
            "cut_off": _cut_off(view),
            "noise": [
                {
                    "metric": name,
                    "label": heading(name),
                    "mean": found.score(name),
                    "row_noise": noise.s_row,
                    "seed_noise": noise.s_seed,
                    "se": noise.se,
                    "reseed_gain": noise.reseed_gain,
                }
                for name in metrics_of(view)
                if (noise := found.noise.get(name)) is not None
            ],
        }
    metrics = [name for name in metrics_of(view) if name != "brier"]
    return {
        "summary": summary,
        "metrics": [{"name": name, "label": label(name)} for name in metrics],
        "fits": [fit_row(view, fit, metrics) for fit in view.fits],
    }


def fit_row(view: queries.RunView, fit: queries.FitRow, metrics: Iterable[str]) -> Json:
    scores = {name: 1 - fit.losses[name] if _higher(name) else fit.losses[name]
              for name in metrics if name in fit.losses}  # fmt: skip
    return job_row(view, fit.job.split, fit.attempt) | {
        "experiment": fit.experiment,
        "seed": fit.job.seed,
        "fold": fit.job.fold + 1,
        "train_s": fit.train_s,
        "cut_off": fit.cut_off,
        "counts": fit.result_id is not None,
        "scores": scores,
    }


def _higher(metric: str) -> bool:
    return PLUGINS[metric].direction == Direction.HIGHER


def job_row(view: queries.RunView, split: str, attempt: Attempt) -> Json:
    what = {
        JobSplit.HOLDOUT: "training",
        JobSplit.CV: "fold",
        JobSplit.BUILD: "code on a sample",
        JobSplit.FINAL: "refit on every development row",
    }
    ended = attempt.ended_at
    return {
        "attempt_id": str(attempt.id),
        "what": what[JobSplit(split)],
        "number": attempt.number,
        "state": str(attempt.state),
        "where": where(view, attempt),
        "started": attempt.created_at,
        "seconds": span(attempt.created_at, ended),
        "gpu_s": attempt.gpu_s,
        "cost_usd": float(attempt.cost_usd),
        "reason": attempt.reason,
    }


def where(view: queries.RunView, attempt: Attempt) -> str:
    """Where a job ran, by the ID that its backend gave it."""
    backend = attempt.backend_id or ""
    if backend.startswith("modal:"):
        gpu = view.row.run.trains_on or reuse.gpu_of(view.row.run.run_key)
        return reuse.gpu_text(gpu) if gpu != reuse.LOCAL else "Modal"
    if not backend:
        return "not recorded"
    return "this machine, with its GPU" if attempt.gpu_s is not None else "this machine"


def problems(view: queries.RunView) -> Json:
    return {
        "problems": [
            {"at": one.at, "attempt": one.attempt, "what": one.what, "detail": one.detail}
            for one in view.problems
        ],
        "attempts": [
            {
                "number": one.record.number,
                "state": str(one.record.state),
                "reason": one.record.reason,
                "retry": one.record.number > 1,
            }
            for one in view.attempts
        ],
    }


def experiment_name(view: queries.RunView, experiment: Experiment) -> str:
    made = (p for p in view.loop.proposals if p.experiment_id == experiment.id)
    record = next(made, None)
    return "baseline" if record is None else proposal_name(record)
