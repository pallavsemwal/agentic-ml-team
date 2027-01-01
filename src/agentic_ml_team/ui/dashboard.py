"""The dashboard: what waits for the user's approval, with a button for each answer, and what each
run is doing: its agents' actions, its experiments, logs and lab notebook. Streamlit runs this file;
start it with ``mlteam ui``.

A run is drawn with the parts of the debug page (``page``): what matters at a glance on top, and the
details closed until they are picked.

A click is an operator command, like ``mlteam approve``: it calls the same function, for exactly
the request on screen. So the page needs the key that ``mlteam ui`` made when it started and gave
only to the user's browser. Without it the page shows nothing and answers nothing. The key is
checked again at each click.

As on the debug page, text from agents is never drawn as Markdown.
"""

import getpass
import hmac
import os

import streamlit as st

if __name__ == "__main__":
    # Before the imports below: they can take over ten seconds the first time, and until something
    # is drawn the browser shows an empty page.
    st.set_page_config(page_title="mlteam", layout="wide")
    loading = st.empty()
    loading.text("Loading mlteam. The first time can take up to a minute.")

import numpy as np
import psycopg
from sqlalchemy import Engine
from sqlalchemy.exc import OperationalError

from agentic_ml_team import approvals
from agentic_ml_team.approvals import Gate, Pending, Verdict
from agentic_ml_team.cli import UI_KEY
from agentic_ml_team.config import load_settings
from agentic_ml_team.errors import NO_POSTGRES, MlteamError
from agentic_ml_team.metrics import mean_score
from agentic_ml_team.store import Outcome, connect
from agentic_ml_team.ui import charts, explain, page, queries, rounds, sequence
from agentic_ml_team.ui.page import REFRESH_S, badge, block, clock, database, explained, seconds
from agentic_ml_team.ui.rounds import NODES, RoundView, proposal_name

STEPS, LOGS, NOTEBOOK = "What a step did", "Logs", "Notebook"
LATEST = "latest"  # The choice that follows the campaign as it goes on.
NOW = "now"


def main() -> None:
    dashboard()


def has_key() -> bool:
    """Whether the browser came with the key of this start."""
    key, given = os.environ.get(UI_KEY, ""), st.query_params.get("key", "")
    return bool(key) and hmac.compare_digest(key.encode(), given.encode())


@st.fragment(run_every=REFRESH_S)
@explained
def dashboard() -> None:
    if not has_key():  # Here, as a refresh or a click runs only this function.
        st.error("This page needs the link that `mlteam ui` opens. Run it again for a new one.")
        return
    engine = database(load_settings())
    st.title("mlteam", anchor=False)
    if said := st.session_state.get("said"):
        st.info("Your last answer:")
        block(said)
    waiting = approvals.all_waiting(engine)
    st.subheader(f"Waiting for you ({len(waiting)})", anchor=False)
    if not waiting:
        st.text("Nothing needs your approval.")
    for item in waiting:
        request_card(item)
    st.subheader("Running now", anchor=False)
    running_now(engine)


# Approvals.


def request_card(item: Pending) -> None:
    request = item.request
    opens_test = request.gate == Gate.OPEN_TEST_SET
    with st.container(border=True):
        st.text(f"{item.run_key}   |   asked {clock(request.requested_at)}")
        block(f"To {approvals.describe(request)}")
        if request.why is not None:
            st.text(f"Why: {request.why}")
        if item.cost_usd is not None:
            st.text(f"Cost: ${item.cost_usd:.2f}")
        if request.expires_at is not None:
            st.text(f"No answer by {clock(request.expires_at)} counts as a no.")
        if opens_test and st.session_state.get("confirm") == request.id:
            st.warning("The sealed test set opens only once for this data. This cannot be undone.")
            champion = "The run has no champion on record."
            if item.champion is not None:
                champion = f"It scores champion {item.champion}: {item.hypothesis}"
            st.text(champion)
            # "Go back" is where "Approve" was, so that a double click opens nothing.
            back, sure = st.columns(2)
            back.button("Go back", key=f"back-{request.id}", width="stretch", on_click=go_back)
            sure.button(
                "Yes, open the test set",
                key=f"sure-{request.id}",
                type="primary",
                width="stretch",
                on_click=answer,
                args=(item, Verdict.APPROVED),
            )
            return
        yes, no = st.columns(2)
        yes.button(
            "Approve",
            key=f"approve-{request.id}",
            type="primary",
            width="stretch",
            on_click=confirm if opens_test else answer,
            args=(item,) if opens_test else (item, Verdict.APPROVED),
        )
        no.button(
            "Reject",
            key=f"reject-{request.id}",
            width="stretch",
            on_click=answer,
            args=(item, Verdict.REJECTED),
        )


def confirm(item: Pending) -> None:
    st.session_state["confirm"] = item.request.id


def go_back() -> None:
    st.session_state.pop("confirm", None)


def answer(item: Pending, verdict: Verdict) -> None:
    """What a click does: the same as ``mlteam approve`` or ``mlteam reject``."""
    if not has_key():
        return
    confirmed = st.session_state.pop("confirm", None) == item.request.id
    if (item.request.gate, verdict) == (Gate.OPEN_TEST_SET, Verdict.APPROVED) and not confirmed:
        return
    try:
        engine = _operator_engine(load_settings().database_url.get_secret_value())
        decision = approvals.decide(
            engine, item.run_id, verdict, getpass.getuser(), item.request.id
        )
    except (OperationalError, psycopg.OperationalError):
        st.session_state["said"] = f"Not saved. {NO_POSTGRES}"
    except MlteamError as error:
        st.session_state["said"] = f"Not saved: {error}"
    else:
        st.session_state["said"] = (
            f"{verdict.capitalize()}: {approvals.describe(decision)}\n"
            "If the run is paused, repeat its mlteam command to go on."
        )


@st.cache_resource
def _operator_engine(url: str) -> Engine:
    """It can write. All that the page shows is read through one that cannot."""
    return connect(url)


# What is running.


def running_now(engine: Engine) -> None:
    rows = queries.list_runs(engine)
    driven = [row for row in rows if row.driven]
    if not driven:
        st.text("Nothing is running." if rows else "No runs yet. Start one with mlteam run.")
    # With nothing running, the latest run shows how things were left.
    shown = driven or rows[:1]
    if len(rows) > len(shown):
        names = {str(row.run.id): f"{row.run.run_key} ({row.status})" for row in rows}
        chosen = st.selectbox(
            "Run",
            [NOW, *names],
            format_func=lambda one: names.get(one, "What is running, or else the latest"),
            key="run",
        )
        shown = [row for row in rows if str(row.run.id) == chosen] or shown
    for row in shown:
        view = queries.load_run(engine, row.run.id)
        if view is not None:
            run_card(engine, view)


def run_card(engine: Engine, view: queries.RunView) -> None:
    """The story at a glance: where it stands, the steps, the experiments. The rest is closed."""
    run, current = view.row.run, view.current
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.text(run.run_key, width="content")
            # A run has succeeded once its baseline is scored, also while a campaign goes on.
            badge("running" if view.row.driven else view.row.status)
        if run.status_reason:
            block(run.status_reason)
        if view.reused is not None:
            block(view.reused)
        if not view.rounds:
            run_facts(view)
            details(engine, view, None)
            return
        items = experiment_items(view)
        st.subheader(sequence.headline(items, view.rounds[0].number), anchor=False)
        if current is not None:
            since = "" if current.seconds is None else f" (for {seconds(current.seconds)})"
            st.text(f"Now: {rounds.PLAIN.get(current.step or '', 'Between two steps')}{since}")
        one = steps_graph(view)
        experiments(engine, view, items)
        with st.expander("More facts"):
            run_facts(view)
        details(engine, view, one)


def run_facts(view: queries.RunView) -> None:
    st.text("\n".join(f"{name}: {value}" for name, value in facts(view)))
    if view.current is not None and view.current.seconds is not None:
        st.caption(f"This step has run for {seconds(view.current.seconds)}.")


def details(engine: Engine, view: queries.RunView, one: RoundView | None) -> None:
    """Closed until one is picked. Only that one is drawn, so that a refresh stays cheap."""
    chosen = st.segmented_control(
        "Details",
        [LOGS, NOTEBOOK] if one is None else [STEPS, LOGS, NOTEBOOK],
        key=f"show-{view.row.run.id}",
    )
    if chosen == STEPS and one is not None:
        step_details(engine, view, one)
    elif chosen == LOGS:
        logs(view)
    elif chosen == NOTEBOOK:
        page.notebook_tab(view)


def steps_graph(view: queries.RunView) -> RoundView:
    """A round as a graph of its steps. The latest, unless another is picked."""
    by_number = {one.number: one for one in view.rounds}
    choice = st.selectbox(
        "Round",
        [LATEST, *by_number],
        format_func=lambda one: (
            f"Latest: {_round_name(view.rounds[0])}"
            if one == LATEST
            else _round_name(by_number[one])
        ),
        key=f"round-{view.row.run.id}",
    )
    one = by_number[choice] if isinstance(choice, int) else view.rounds[0]
    theme = charts.DARK if st.context.theme.type == "dark" else charts.LIGHT
    st.graphviz_chart(charts.flow(one.nodes, theme), width="stretch")
    if one.proposal is not None:
        block(f"The idea, {proposal_name(one.proposal)}: {one.proposal.hypothesis}")
    return one


def step_details(engine: Engine, view: queries.RunView, one: RoundView) -> None:
    """What the chosen step of the round did, as on the debug page."""
    step = st.segmented_control(
        "Step",
        [LATEST, *NODES],
        format_func=lambda name: "Latest step" if name == LATEST else rounds.PLAIN[name],
        default=LATEST,
        required=True,
        key=f"step-{view.row.run.id}",
    )
    name = _latest_step(one) if step in (LATEST, None) else step
    fixed = sequence.criteria(view.entries)
    ruling = one.node("decide").entries
    rule = explain.rule(view.entries)
    explained_ruling = explain.decision(ruling[-1], rule, fixed.metric) if ruling else None
    page.node_output(engine, one, one.node(name), explained_ruling, driven=view.row.driven)


def _round_name(one: RoundView) -> str:
    if one.proposal is None:
        return f"round {one.number}"
    what = " (nomination)" if one.lead is not None and one.lead.nominates else ""
    return f"round {one.number}, {proposal_name(one.proposal)}{what}"


def _latest_step(one: RoundView) -> str:
    """The one that runs, or else the last that ran."""
    running = [node.name for node in one.nodes if node.status == "running"]
    ran = [node.name for node in one.nodes if node.status not in ("not run", "waiting")]
    return (running or ran or [NODES[0]])[-1]


def experiment_items(view: queries.RunView) -> list[sequence.Item]:
    if view.folds is None:
        return []
    fixed = sequence.criteria(view.entries)
    scores = queries.fold_scores(view.fits)
    return sequence.sequence(view.loop, view.rounds, scores, fixed, view.folds.n_folds)


def experiments(engine: Engine, view: queries.RunView, items: list[sequence.Item]) -> None:
    """The baseline, then each try and nomination in order, against the bar."""
    fixed = sequence.criteria(view.entries)
    st.text("Experiments, in order")
    if not items:
        st.text("There is no champion yet: the baseline is still being cross-validated.")
        return

    def score(item: sequence.Item) -> str:
        # Only with every fold done: some folds are easier than others.
        if not item.seeds:
            return ""
        loss = page.score(engine, view, item.experiment_id, fixed.metric, item.seeds).mean
        return f"{mean_score(fixed.metric, np.array([loss])):.4f}"

    st.dataframe(
        [
            {
                "Round": "" if item.round is None else str(item.round),
                "Experiment": item.name,
                "What": item.what,
                "Status": item.state,
                f"Score ({fixed.metric})": score(item),
                "Better by": "" if item.gain is None else f"{item.gain:+.4f}",
                "Fits done": f"{item.fits} of {item.planned}",
                "Built on": item.builds_on,
                "Idea": item.idea,
            }
            for item in items
        ],
        hide_index=True,
        height="content",
    )
    if fixed.bar is not None:
        st.caption(
            "Better by: compared with the best model at that time. A try is dropped if it is "
            f"worse by more than {fixed.bar:g}. A nominated try is trained again from "
            "scratch and must pass the strict gate."
        )
    ruled = explain.campaign(view.rounds, fixed.metric)
    if not ruled:
        return
    with st.expander("Chart of the gains"):
        if fixed.bar is not None:
            page.draw_chart(charts.tries, ruled, fixed.bar, fixed.metric)
        else:
            page.draw_chart(charts.campaign, ruled, fixed.min_gain, fixed.metric)


def logs(view: queries.RunView) -> None:
    """What happened lately, and the running job's own log."""
    st.text("Activity")
    with st.container(height=260, autoscroll=True, border=False):
        lines = [f"{one.at.astimezone():%H:%M:%S}  {one.text}" for one in view.activity]
        block("\n".join(lines) or "Nothing yet.")
    job = view.jobs[-1] if view.jobs else None
    if job is None:
        doing = "No command is running it." if view.current is None else view.current.doing
        st.text(f"No job of the run has a log now. {doing}")
        return
    st.text(f"Job log: {job.label}")
    try:
        text = page.live_log(load_settings(), view, job)
    except MlteamError as error:
        text = f"The log cannot be read: {error}"
    with st.container(height=260, autoscroll=True, border=False):
        block(text)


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
        outcome = str(ruled.outcome).replace("_", " ")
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


if __name__ == "__main__":
    loading.empty()
    main()
