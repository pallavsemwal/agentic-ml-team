"""The debug page. Streamlit runs this file; start it with ``mlteam ui``.

Text from agents, jobs and briefs is shown with ``st.code``, never as Markdown: Markdown could
load an image from another server, or pass for part of the page.
"""

import json
from collections.abc import Callable, Sequence
from datetime import datetime
from decimal import Decimal
from functools import wraps
from typing import Any
from uuid import UUID

import psycopg
import streamlit as st
from sqlalchemy import Engine
from sqlalchemy.exc import OperationalError, ProgrammingError

from agentic_ml_team import approvals
from agentic_ml_team.cli import _backend
from agentic_ml_team.config import Settings, load_settings
from agentic_ml_team.errors import NO_POSTGRES, OLD_SCHEMA, MlteamError
from agentic_ml_team.execution import read_logs
from agentic_ml_team.metrics import ROW_LOSSES
from agentic_ml_team.noise import Noise
from agentic_ml_team.records import now
from agentic_ml_team.store import Decision, LlmCall, Training, connect
from agentic_ml_team.ui import charts, queries, rounds

REFRESH_S = 3
MAX_LOG_CHARS = 100_000

STATUS_ICONS = {
    "done": ":material/check_circle:",
    "failed": ":material/error:",
    "interrupted": ":material/error:",
    "blocked": ":material/block:",
    "running": ":material/pending:",
    "waiting for you": ":material/front_hand:",
}
NOT_STARTED_ICON = ":material/radio_button_unchecked:"


def main() -> None:
    st.set_page_config(page_title="mlteam debug", layout="wide")
    if "run" in st.query_params:
        run_page()
    else:
        runs_page()


def explained(draw: Callable[[], None]) -> Callable[[], None]:
    """Show an error the developer can act on as a message. The next refresh tries again."""

    @wraps(draw)
    def drawn() -> None:
        try:
            draw()
        except (OperationalError, psycopg.OperationalError):
            st.error(NO_POSTGRES)
        except ProgrammingError:
            st.error(OLD_SCHEMA)
        except MlteamError as error:
            st.error("Something is wrong with the settings or the job backend.")
            block(str(error))

    return drawn


@st.fragment(run_every=REFRESH_S)
@explained
def runs_page() -> None:
    if "run" in st.query_params:
        st.rerun()  # A run was picked: draw the whole page again.
    st.title("Runs")
    rows = queries.list_runs(database(load_settings()))
    if not rows:
        st.write("No runs yet. Start one with `mlteam run`.")
        return
    st.caption("Select a row to open the run.")
    st.session_state["listed"] = [str(row.run.id) for row in rows]
    st.dataframe(
        [
            {
                "Dataset": row.dataset,
                "Status": row.status,
                "Score": "" if row.score is None else score_text(row.score.metric, row.score.value),
                "Cost": dollars(row.run.cost_usd),
                "Started": clock(row.run.created_at),
                "Attempt": row.run.attempt,
                "Problem": row.run.status_reason or "",
                "Brief": row.run.brief,
                "Run ID": str(row.run.id),
            }
            for row in rows
        ],
        hide_index=True,
        height="content",
        key="runs",
        on_select=open_selected,
        selection_mode="single-row",
    )


def open_selected() -> None:
    """Runs before the list is read again, so the row number still fits the list on screen."""
    selected = st.session_state["runs"].selection.rows
    if selected:
        st.query_params["run"] = st.session_state["listed"][selected[0]]


@st.fragment(run_every=REFRESH_S)
@explained
def run_page() -> None:
    if st.button("All runs", icon=":material/arrow_back:"):
        st.query_params.clear()
        st.rerun()
    settings = load_settings()
    view = find_run(database(settings), st.query_params.get("run", ""))
    if view is None:
        st.error("There is no such run.")
        return
    header(view)
    if len(view.attempts) > 1:
        number = st.selectbox(
            "Attempt",
            [attempt.record.number for attempt in view.attempts],
            format_func=lambda n: f"{n} (latest)" if n == view.row.run.attempt else str(n),
        )
    else:
        number = view.attempts[0].record.number
    attempt = next(a for a in view.attempts if a.record.number == number)
    driven = view.row.driven and number == view.row.run.attempt

    steps, timeline, scores, groups, champions, folds, agents, entries, problems = st.tabs(
        [
            "Steps",
            "Rounds",
            "Scores",
            "Error groups",
            "Champions",
            "Cross-validation",
            "Agents",
            "Notebook",
            f"Problems ({len(view.problems)})",
        ]
    )
    with steps:
        steps_tab(attempt)
    with timeline:
        rounds_tab(view)
    with scores:
        scores_tab(database(settings), view)
    with groups:
        groups_tab(view)
    with champions:
        champions_tab(database(settings), view)
    with folds:
        folds_tab(view)
    with agents:
        agents_tab(attempt, driven=driven)
    with entries:
        notebook_tab(view)
    with problems:
        problems_tab(settings, view)


def header(view: queries.RunView) -> None:
    run, score = view.row.run, view.row.score
    st.title(view.row.dataset)
    facts = {
        "Status": view.row.status,
        "Outcome": str(view.outcome),
        "Validation": "none yet" if score is None else score_text(score.metric, score.value),
        "Cost": dollars(run.cost_usd),
        "Started": clock(run.created_at),
        "Attempt": str(run.attempt),
    }
    st.text("   |   ".join(f"{name}: {value}" for name, value in facts.items()))
    st.text(f"Brief: {run.brief}\nRun key: {run.run_key}\nRun ID: {run.id}")
    for request in view.waiting:
        st.warning("The run asks for your approval. Answer in a terminal.")
        why = "" if request.why is None else f"Why: {request.why}\n"
        answer = approvals.how_to_answer(run.run_key, request)
        block(f"To {approvals.describe(request)}\n{why}{answer}")
    if run.status_reason:
        st.error("The run ended with a problem. The Problems tab has the details and the logs.")
        block(run.status_reason)


def steps_tab(attempt: queries.AttemptView) -> None:
    if all(step.started is None for step in attempt.steps):
        st.info("No step is recorded for this attempt: none has started, or it is an older run.")
    st.dataframe(
        [
            {
                "Step": step.name,
                "Status": step.status,
                "Started": "" if step.started is None else clock(step.started),
                "Took": took(step),
                "Times run": step.times,
            }
            for step in attempt.steps
        ],
        hide_index=True,
    )
    if attempt.loop:
        st.subheader("Improving the champion")
        st.dataframe(
            [
                {
                    "Step": step.name,
                    "Status": step.status,
                    "Started": "" if step.started is None else clock(step.started),
                    "Took": took(step),
                }
                for step in attempt.loop
            ],
            hide_index=True,
        )
    st.subheader("Training settings")
    if attempt.training is None:
        st.write("None recorded: no training has started in this attempt.")
    else:
        training_settings(attempt.training)


NO_ROUNDS = "No round has run. `mlteam improve` starts them, on a run that succeeded."


def rounds_tab(view: queries.RunView) -> None:
    if not view.rounds:
        st.info(NO_ROUNDS)
        return
    ended = [found.entry.summary for found in view.entries if found.entry.step == "end"]
    if ended:
        block(ended[0])
    st.caption(
        "Newest round first. Select a step to see its output. The gates are part of the lead's "
        "step, so their time is what your answer took."
    )
    for one in view.rounds:
        round_view(one, driven=view.row.driven)


def round_view(one: rounds.RoundView, *, driven: bool) -> None:
    title = f"Round {one.number}"
    if one.proposal is not None:
        title += f": {rounds.proposal_name(one.proposal)}"
        title += "" if one.outcome is None else f", {words(one.outcome)}"
    with st.container(border=True):
        st.subheader(title, anchor=False)
        if one.proposal is not None:
            st.text(one.proposal.hypothesis)
        for column, node in zip(st.columns(len(one.nodes)), one.nodes, strict=True):
            with column:
                st.button(
                    node.name,
                    key=f"node-{one.number}-{node.name}",
                    icon=STATUS_ICONS.get(node.status, NOT_STARTED_ICON),
                    type="primary" if opened(one.number) == node.name else "secondary",
                    width="stretch",
                    on_click=open_node,
                    args=(one.number, node.name),
                )
                time = "" if node.seconds is None else seconds(node.seconds)
                cost = "" if node.cost is None else dollars(node.cost)
                facts = [node.status, " | ".join(filter(None, (time, cost))), node.note]
                st.text("\n".join(filter(None, facts)))
        name = opened(one.number)
        if name is not None:
            node_output(one, one.node(name), driven=driven)


def opened(number: int) -> str | None:
    """The node of this round whose output is shown."""
    name: str | None = st.session_state.get("nodes", {}).get(number)
    return name


def open_node(number: int, name: str) -> None:
    """Selecting an open node closes it."""
    nodes = dict(st.session_state.get("nodes", {}))
    nodes[number] = None if nodes.get(number) == name else name
    st.session_state["nodes"] = nodes


def node_output(one: rounds.RoundView, node: rounds.NodeView, *, driven: bool) -> None:
    st.divider()
    again = f", run {node.times} times" if node.times > 1 else ""
    st.text(f"Round {one.number}, {node.name}: {node.status}{again}")
    for error in node.errors:
        st.write("Problem:")
        block(error)
    match node.name:
        case "propose":
            proposals_table(one, node)
        case "lead":
            picks(one)
        case "gates":
            gates_output(one, node)
        case "build":
            for tried in node.tries:
                try_output(tried)
    if node.entries:
        st.write("In the notebook:")
    for entry in node.entries:
        block(entry.summary)
        if entry.private_note:
            st.write("Not shown to agents:")
            block(entry.private_note)
        if entry.details:
            with st.expander("Details", key=f"details-{one.number}-{node.name}-{entry.id}"):
                block(json.dumps(entry.details, indent=2, ensure_ascii=False))
    for call in node.calls:
        call_view(call, driven=driven, place=f"round-{one.number}")
    left = (node.errors, node.entries, node.calls, node.tries, node.proposals)
    if not any(left) and node.name not in ("lead", "gates"):
        st.write("It has no output.")


def proposals_table(one: rounds.RoundView, node: rounds.NodeView) -> None:
    if node.proposals:
        st.dataframe(
            [
                {
                    "Proposal": rounds.proposal_name(record),
                    "Kind": record.type,
                    "Hypothesis": record.hypothesis,
                    "Most it can cost": dollars(record.cost_usd),
                    "Needs approval for": ", ".join(record.gated_actions),
                    "Refused as a repeat": "yes" if record.repeats_id is not None else "",
                }
                for record in node.proposals
            ],
            hide_index=True,
        )


def picks(one: rounds.RoundView) -> None:
    if one.lead is None or one.shadow is None:
        st.write("No pick is recorded: nothing was allowed, or the step has not finished.")
        return
    named = (("The lead", one.lead), ("The shadow rule, which runs nothing", one.shadow))
    for column, (who, pick) in zip(st.columns(2), named, strict=True):
        with column:
            st.text(f"{who}: {pick.proposal or 'stop'}")
            block(pick.reason)


def gates_output(one: rounds.RoundView, node: rounds.NodeView) -> None:
    ruled = [{"Proposal": name, "Policy": "allowed", "Why": ""} for name in one.allowed]
    ruled += [
        {"Proposal": name, "Policy": "blocked", "Why": ", ".join(map(words, why))}
        for name, why in one.blocked.items()
    ]
    if ruled:
        st.dataframe(ruled, hide_index=True)
    else:
        st.write("No ruling is recorded: nothing was allowed, or the lead has not finished.")
    if node.requests:
        st.write("What you were asked:")
        st.dataframe(
            [
                {
                    "Request": request.id,
                    "About": request.subject,
                    "To": approvals.describe(request),
                    "Asked": clock(request.requested_at),
                    "Answer": answer(request),
                }
                for request in node.requests
            ],
            hide_index=True,
        )


def answer(request: Decision) -> str:
    if request.withdrawn_at is not None:
        return "withdrawn"
    return request.verdict or "none yet"


def try_output(tried: rounds.Tried) -> None:
    build = tried.build
    ended = "did not work" if build.problem else "worked" if build.package else "no result yet"
    st.text(f"Try {tried.number} on the sample: {ended}")
    block(build.summary)
    if build.problem:
        st.write("Problem:")
        block(build.problem)
    with st.expander("Changes to the champion's code", key=f"diff-{build.attempt_id}"):
        st.code(build.diff or "None.", language="diff")


def scores_tab(engine: Engine, view: queries.RunView) -> None:
    fixed = rounds.criteria(view.entries)
    metric = fixed.get("primary_metric", "log_loss")
    n_folds = 0 if view.folds is None else view.folds.n_folds
    found = rounds.spreads(view.loop, queries.fold_scores(view.fits), metric, n_folds)
    if not found:
        st.info("No candidate has a scored fold yet." if view.rounds else NO_ROUNDS)
        return
    by_number = {spread.candidate.number: spread for spread in found}
    chosen = st.selectbox(
        "Candidate",
        list(by_number),
        format_func=lambda n: (
            f"Experiment {n}, {rounds.proposal_name(by_number[n].proposal)}: "
            f"{words(by_number[n].candidate.status)}"
        ),
    )
    spread = by_number[chosen]
    champion = candidate = None
    if spread.seeds:
        champion, candidate = (
            charts.Bar(noise.mean, rounds.error_bar(noise))
            for experiment in (spread.champion, spread.candidate)
            for noise in [score(engine, view, experiment.id, metric, spread.seeds)]
        )
    gain = spread.gain(metric)
    mean = None
    if gain is not None and gain["mean"] is not None and gain["se"] is not None:
        mean = charts.Bar(gain["mean"], gain["se"])
    least = rounds.min_gain(fixed)

    st.text(spread.proposal.hypothesis)
    if spread.ruling is None:
        st.write("Not decided.")
    else:
        block(spread.ruling.summary)
    left, right = st.columns(2)
    with left:
        st.write(f"Candidate and champion {spread.champion_number} on the same rows")
        draw_chart(charts.spread, spread.pairs, champion, candidate, metric)
    with right:
        st.write("What the candidate gained")
        draw_chart(charts.gains, spread.pairs, mean, least, metric)
    note = "Error bars are one standard error to each side."
    if len(spread.seeds) == 1:
        note += " With one seed they leave out the noise of seeds, so the real ones are longer."
    if mean is not None and gain is not None:
        t = "none" if gain["t"] is None else f"{gain['t']:.2f}"
        note += f" The gain is {mean.mean:.5f}, with standard error {mean.se:.5f} and t {t}."
    if least is not None:
        note += f" To be accepted it must reach min_gain, {least:g}, and be clear of the noise."
    st.caption(note)
    st.dataframe(
        [
            {
                "Seed": pair.seed,
                "On fold": pair.fold + 1,
                "Champion": number(pair.champion),
                "Candidate": number(pair.candidate),
                "Gain": number(pair.gain),
            }
            for pair in spread.pairs
        ],
        hide_index=True,
    )


def groups_tab(view: queries.RunView) -> None:
    found = {item.champion: item for item in rounds.diagnoses(view.loop)}
    if not found:
        st.info("No diagnosis is recorded. `mlteam improve` makes one for each champion.")
        return
    number = st.selectbox(
        "Diagnosis of",
        list(found),
        format_func=lambda n: f"Champion {n} (experiment {found[n].experiment})",
    )
    diagnosis, causes = found[number].diagnosis, found[number].causes
    report = diagnosis.report
    block(diagnosis.summary)
    if not report.findings:
        st.write("The scripts found no group that stands out from the noise.")
        return
    draw_chart(charts.error_groups, report.findings, report.error_rate)
    st.caption(
        f"The share of wrong predictions over {report.rows} rows and {report.seeds} seed(s). "
        "Groups may overlap. If a group's error rate is close to the expected one, its rows are "
        "hard and the model knows it."
    )
    st.dataframe(
        [
            {
                "Finding": finding.id,
                "Group": finding.where,
                "Kind": words(finding.kind),
                "Rows": finding.rows,
                "Error rate": share(finding.error_rate),
                "All other rows": share(finding.error_rate_elsewhere),
                "Expected": share(finding.expected_error_rate),
                "Share of the loss": share(finding.share_of_loss),
                "Standard errors": f"{finding.z:.1f}",
                "Likely cause (the agent's guess)": causes.get(finding.id, ""),
            }
            for finding in report.findings
        ],
        hide_index=True,
    )


def champions_tab(engine: Engine, view: queries.RunView) -> None:
    if not view.loop.champions:
        st.info("No champion yet. The baseline becomes the first, after cross-validation.")
        return
    metric = rounds.criteria(view.entries).get("primary_metric", "log_loss")
    seeds = {
        champion.number: scored_seeds(view, view.loop.experiments[champion.experiment_id].number)
        for champion in view.loop.champions
    }
    noise = {
        (champion.number, name): score(
            engine, view, champion.experiment_id, name, seeds[champion.number]
        )
        for champion in view.loop.champions
        if seeds[champion.number]
        for name in ROW_LOSSES
    }
    crowned = [
        (c.number, c.created_at, charts.Bar(found.mean, rounds.error_bar(found)))
        for c in view.loop.champions
        if (found := noise.get((c.number, metric))) is not None
    ]
    if len(crowned) > 1:
        draw_chart(charts.champions, crowned, metric)
        st.caption("Error bars are one standard error to each side.")
    else:
        st.write("The baseline is the only champion so far, so there is no history to draw.")
    names = {p.experiment_id: rounds.proposal_name(p) for p in view.loop.proposals}

    def value(number: int, name: str) -> str:
        found = noise.get((number, name))
        if found is None:
            return ""
        mean = 1 - found.mean if name == "accuracy" else found.mean
        return f"{mean:.5f} ± {rounds.error_bar(found):.5f}"

    st.dataframe(
        [
            {
                "Champion": champion.number,
                "Since": clock(champion.created_at),
                "Experiment": experiment.number,
                "Proposal": names.get(experiment.id, "baseline"),
                "Log loss": value(champion.number, "log_loss"),
                "Brier score": value(champion.number, "brier"),
                "Accuracy": value(champion.number, "accuracy"),
                "Hypothesis": experiment.hypothesis,
            }
            for champion in reversed(view.loop.champions)
            for experiment in [view.loop.experiments[champion.experiment_id]]
        ],
        hide_index=True,
    )


def scored_seeds(view: queries.RunView, experiment: int) -> tuple[int, ...]:
    """The seeds with a result that counts for every fold."""
    done = [s.seed for s in queries.fold_scores(view.fits) if s.experiment == experiment]
    n_folds = 0 if view.folds is None else view.folds.n_folds
    return tuple(seed for seed in sorted(set(done)) if done.count(seed) == n_folds)


def score(
    engine: Engine, view: queries.RunView, experiment_id: UUID, metric: str, seeds: Sequence[int]
) -> Noise:
    """Kept between refreshes, since it reads a loss for every row, until a result changes."""
    results = [
        fit.result_id
        for fit in view.fits
        if fit.job.experiment_id == experiment_id and fit.result_id is not None
    ]
    return _measured(engine, experiment_id, metric, tuple(seeds), tuple(results))


@st.cache_data(max_entries=200, show_spinner=False)
def _measured(
    _engine: Engine,
    experiment_id: UUID,
    metric: str,
    seeds: tuple[int, ...],
    results: tuple[int, ...],
) -> Noise:
    return queries.measured(_engine, experiment_id, metric, seeds)


def draw_chart(chart: Callable[..., charts.Spec], *numbers: Any) -> None:
    theme = charts.DARK if st.context.theme.type == "dark" else charts.LIGHT
    st.vega_lite_chart(_made(chart.__name__, chart, numbers, theme), width="stretch")


@st.cache_data(max_entries=200, show_spinner=False)
def _made(
    name: str, _chart: Callable[..., charts.Spec], numbers: tuple[Any, ...], theme: charts.Theme
) -> charts.Spec:
    """Kept between refreshes: making a chart takes longer than reading its numbers. Streamlit
    cannot tell functions apart, so ``name`` does.
    """
    return _chart(*numbers, theme)


def folds_tab(view: queries.RunView) -> None:
    folds = view.folds
    if folds is None:
        st.info("Not started. It follows the evaluate step, for a trained baseline.")
        return
    st.progress(folds.done / folds.total, f"{folds.done} of {folds.total} fits done")
    if folds.noise:
        if folds.champion is not None:
            st.text(f"This baseline is champion {folds.champion} of the run.")
        names = {"log_loss": "Log loss", "brier": "Brier", "accuracy": "Accuracy"}
        st.dataframe(
            [
                {
                    "Metric": name,
                    "Mean": number(1 - n.mean if metric == "accuracy" else n.mean),
                    "Row noise": number(n.s_row),
                    "Seed noise": number(n.s_seed),
                    "Standard error": number(n.se),
                    "Reseed gain": number(n.reseed_gain),
                }
                for metric, name in names.items()
                for n in [folds.noise[metric]]
            ],
            hide_index=True,
        )
        st.caption(
            f"From {folds.n_seeds} of the {folds.frozen_seeds} frozen seeds. "
            "`mlteam noise` explains each number, and shows each seed."
        )
    st.dataframe(
        [
            {
                "Experiment": fit.experiment,
                "Seed": fit.job.seed,
                "Fold": fit.job.fold + 1,
                "Try": fit.attempt.number,
                "Status": str(fit.attempt.state),
                "Started": clock(fit.attempt.created_at),
                "Training": "" if fit.train_s is None else seconds(fit.train_s),
                "Log loss": number(fit.log_loss),
                "Accuracy": number(fit.accuracy),
            }
            for fit in view.fits
        ],
        hide_index=True,
    )


def words(name: str) -> str:
    return name.replace("_", " ")


def share(value: float) -> str:
    return f"{value:.1%}"


def number(value: float | None) -> str:
    return "" if value is None else f"{value:.5f}"


def training_settings(training: Training) -> None:
    trained = "not finished" if training.train_s is None else seconds(training.train_s)
    st.text(
        f"Preset: {training.preset}   |   Time limit: {training.time_limit_s} s   |   "
        f"Training job: {trained}"
    )
    st.write("Why these settings:")
    block(training.reason)
    if training.dropped_columns:
        st.write("Dropped columns:")
        st.dataframe(
            [{"Column": c["name"], "Why": c["reason"]} for c in training.dropped_columns],
            hide_index=True,
        )
    else:
        st.write("No columns were dropped.")


def agents_tab(attempt: queries.AttemptView, *, driven: bool) -> None:
    if not attempt.calls:
        st.info("No agent call is recorded for this attempt.")
        return
    st.text(f"{len(attempt.calls)} call(s), {dollars(queries.total_cost(attempt.calls))} in all")
    for call in attempt.calls:
        call_view(call, driven=driven)


def call_view(call: LlmCall, *, driven: bool, place: str = "agents") -> None:
    """``place`` tells apart the same call in two tabs."""
    status = queries.call_status(call, driven=driven)
    with st.container(border=True):
        st.subheader(f"{call.agent}, try {call.number}: {status}", anchor=False)
        cost = "not known" if call.cost_usd is None else dollars(call.cost_usd)
        time = "" if call.ended_at is None else f" for {elapsed(call.started_at, call.ended_at)}"
        tokens = "Tokens: not known"
        if call.input_tokens is not None:
            tokens = f"Tokens: {call.input_tokens} in, {call.output_tokens} out"
        st.text(
            f"Model: {call.model}   |   Cost: {cost}   |   {tokens}   |   "
            f"{clock(call.started_at)}{time}"
        )
        if call.problem or call.error:
            st.write("Problem:")
            block(call.error or call.problem or "")
        st.write("Reply:")
        if call.reply is None:
            st.write("None yet." if status.startswith("waiting") else "None.")
        else:
            block(pretty(call.reply))
        with st.expander("What it was given", key=f"prompt-{place}-{call.id}"):
            block(call.prompt)
            st.write("The reply had to fit this schema:")
            block(json.dumps(call.reply_schema, indent=2))


def notebook_tab(view: queries.RunView) -> None:
    if not view.entries:
        st.info("The notebook has nothing on this run: it is from before there was one.")
        return
    st.dataframe(
        [
            {
                "When": clock(found.entry.created_at),
                "Experiment": found.experiment,
                "Attempt": found.entry.attempt,
                "Kind": found.entry.kind,
                "Step": found.entry.step,
                "Status": str(found.entry.status or ""),
                "Summary": found.entry.summary,
                "Not shown to agents": found.entry.private_note or "",
            }
            for found in view.entries
        ],
        hide_index=True,
    )
    st.caption("Newest first. `mlteam notebook search` searches the entries of every run.")


def problems_tab(settings: Settings, view: queries.RunView) -> None:
    if not view.problems:
        st.write("No problems recorded.")
    for problem in view.problems:
        st.text(f"{clock(problem.at)}   |   attempt {problem.attempt}   |   {problem.what}")
        block(problem.detail)
    st.subheader("Attempts and job logs", anchor=False)
    worker = _backend(settings).worker
    for attempt in view.attempts:
        record = attempt.record
        retry = " (a retry)" if record.number > 1 else ""
        reason = f": {record.reason}" if record.reason else ""
        st.text(f"Attempt {record.number}{retry}, {record.state}{reason}")
        latest = record.number == view.row.run.attempt
        with st.expander(
            f"Logs of attempt {record.number}", expanded=latest, key=f"logs-{record.id}"
        ):
            logs = read_logs(worker, settings.runs_dir.resolve(), view.row.run.id, record)
            if len(logs) > MAX_LOG_CHARS:
                st.write("Only the end is shown. `mlteam logs` prints all of the latest attempt.")
            block(logs[-MAX_LOG_CHARS:] or "The job has left no logs.")


@st.cache_resource
def _engine(url: str) -> Engine:
    return connect(url, read_only=True)


def database(settings: Settings) -> Engine:
    return _engine(settings.database_url.get_secret_value())


def find_run(engine: Engine, run_id: str) -> queries.RunView | None:
    try:
        parsed = UUID(run_id)
    except ValueError:
        return None
    return queries.load_run(engine, parsed)


def block(content: str) -> None:
    st.code(content, language=None, wrap_lines=True)


def pretty(reply: str) -> str:
    try:
        return json.dumps(json.loads(reply), indent=2, ensure_ascii=False)
    except ValueError:
        return reply


def score_text(metric: str, value: float) -> str:
    return f"{metric} {value:.4f}"


def dollars(amount: Decimal) -> str:
    return f"${amount:.6f}"


def clock(at: datetime) -> str:
    return f"{at.astimezone():%Y-%m-%d %H:%M:%S}"


def took(step: queries.StepRow) -> str:
    if step.started is None or step.status == "interrupted":
        return ""
    return elapsed(step.started, step.ended or now())


def elapsed(start: datetime, end: datetime) -> str:
    return seconds((end - start).total_seconds())


def seconds(count: float) -> str:
    return f"{count:.1f} s" if count < 60 else f"{int(count // 60)} min {int(count % 60)} s"


if __name__ == "__main__":
    main()
