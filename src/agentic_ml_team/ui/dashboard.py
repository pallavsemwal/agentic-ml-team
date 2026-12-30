"""The dashboard: what is running, and what waits for the user's approval, with a button for each
answer. Streamlit runs this file; start it with ``mlteam ui``.

A click is an operator command, like ``mlteam approve``: it calls the same function, for exactly
the request on screen. So the page needs the key that ``mlteam ui`` made when it started and gave
only to the user's browser. Without it the page shows nothing and answers nothing. The key is
checked again at each click.

As on the debug page, text from agents is never drawn as Markdown.
"""

import getpass
import hmac
import os

import psycopg
import streamlit as st
from sqlalchemy import Engine
from sqlalchemy.exc import OperationalError

from agentic_ml_team import approvals
from agentic_ml_team.approvals import Gate, Pending, Verdict
from agentic_ml_team.cli import UI_KEY
from agentic_ml_team.config import load_settings
from agentic_ml_team.errors import NO_POSTGRES, MlteamError
from agentic_ml_team.store import connect
from agentic_ml_team.ui import queries
from agentic_ml_team.ui.page import REFRESH_S, badge, block, clock, database, explained, seconds
from agentic_ml_team.ui.rounds import proposal_name


def main() -> None:
    st.set_page_config(page_title="mlteam", layout="centered")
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
    for row in driven or rows[:1]:
        view = queries.load_run(engine, row.run.id)
        if view is not None:
            run_card(view)


def run_card(view: queries.RunView) -> None:
    run, current = view.row.run, view.current
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.text(run.run_key, width="content")
            badge("running" if view.row.driven else view.row.status)
        st.text("\n".join(f"{name}: {value}" for name, value in facts(view)))
        if current is not None and current.seconds is not None:
            st.caption(f"This step has run for {seconds(current.seconds)}.")
        if run.status_reason:
            block(run.status_reason)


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
    ruled = next((one for one in view.rounds if one.outcome is not None), None)
    if ruled is not None and ruled.outcome is not None:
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
    main()
