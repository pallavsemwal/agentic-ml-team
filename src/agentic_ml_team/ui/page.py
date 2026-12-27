"""The debug page. Streamlit runs this file; start it with ``mlteam ui``.

Text from agents, jobs and briefs is shown with ``st.code``, never as Markdown: Markdown could
load an image from another server, or pass for part of the page.
"""

import json
from collections.abc import Callable
from datetime import datetime
from decimal import Decimal
from functools import wraps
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
from agentic_ml_team.records import now
from agentic_ml_team.store import LlmCall, Training, connect
from agentic_ml_team.ui import queries

REFRESH_S = 3
MAX_LOG_CHARS = 100_000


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

    steps, folds, agents, entries, problems = st.tabs(
        ["Steps", "Cross-validation", "Agents", "Notebook", f"Problems ({len(view.problems)})"]
    )
    with steps:
        steps_tab(attempt)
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


def call_view(call: LlmCall, *, driven: bool) -> None:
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
        with st.expander("What it was given", key=f"prompt-{call.id}"):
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
