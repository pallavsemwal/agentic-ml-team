"""Every POST of the API: what the user does, as with the command line.

An answer to a request is given here, with the function that ``mlteam approve`` calls. All else is
an ``mlteam`` command, which ``launcher`` runs in a process of its own. So the caps, the approvals
and every other check are those of the command.

What spends money, uses the GPU or cannot be undone must come with ``confirmed``, which the app
sends only after it has asked. What opens the sealed test set needs the run's name instead.
"""

import getpass
from collections.abc import Sequence
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentic_ml_team import approvals
from agentic_ml_team.approvals import ApprovalError, Gate, Verdict
from agentic_ml_team.config import load_settings
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.run_key import dataset_name, hash_data
from agentic_ml_team.schema import check_schema
from agentic_ml_team.store import Decision, Run, connect
from agentic_ml_team.ui import queries
from agentic_ml_team.ui.launcher import BusyError, Commands
from agentic_ml_team.ui.reads import database, missing
from agentic_ml_team.ui.views import Json

Money = Annotated[Decimal, Field(gt=0, lt=1_000_000)]
Words = Annotated[str, Field(pattern=r"\S")]


class UnconfirmedError(MlteamError):
    """The user has not said yes to it."""


class Asked(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Confirmed(Asked):
    confirmed: bool = False

    def check(self, why: str) -> None:
        if not self.confirmed:
            raise UnconfirmedError(f"Not done: {why}, so it needs your confirmation.")


class Answer(Confirmed):
    verdict: Literal["approved", "rejected"]
    name: str = ""  # The run's, typed in. Only to open the test set.


class NewRun(Confirmed):
    """``mlteam run``. Given again for the same data and seed, it goes on with that run."""

    data: Words
    brief: Words
    refs: list[Words] = []
    budget_usd: Money = Decimal(10)
    seed: int = Field(default=42, ge=0)
    retry: bool = False
    package: Words | None = None
    run_id: UUID | None = None  # The run that it goes on with, if it is known.


class FromBaseline(Confirmed):
    """``mlteam run --baseline``: a new run from the finished baseline of this one."""

    run_id: UUID
    data: Words
    budget_usd: Money = Decimal(10)


class Improve(Confirmed):
    run_id: UUID
    data: Words
    reviewed: bool = False
    descriptions: Words | None = None


class OfRun(Confirmed):
    run_id: UUID


class FinalTest(Asked):
    run_id: UUID
    name: str  # Its run key, typed in.
    with_runs: list[UUID] = []  # Others on the same data, scored together with it.
    data: Words | None = None


@lru_cache(maxsize=4)
def _operator_engine(url: str) -> Engine:
    """It can write. All that the page shows is read through one that cannot."""
    return connect(url)


def operator() -> Engine:
    engine = _operator_engine(load_settings().database_url.get_secret_value())
    check_schema(engine)
    return engine


def router(commands: Commands) -> APIRouter:
    api = APIRouter()

    def found_run(run_id: UUID) -> Run:
        with Session(database(load_settings()), expire_on_commit=False) as session:
            run = session.get(Run, run_id)
        if run is None:
            raise missing("run")
        return run

    def not_driven(run_id: UUID) -> None:
        """A second command would only wait for the first."""
        rows = queries.list_runs(database(load_settings()))
        if any(row.driven for row in rows if row.run.id == run_id):
            raise BusyError("another mlteam command is running this run")

    def start(name: str, args: Sequence[str], run_id: UUID | None) -> Json:
        return commands.start(name, args, run_id).row()

    @api.post("/runs/{run_id}/requests/{request_id}")
    def answer(run_id: UUID, request_id: int, given: Answer) -> Json:
        run, verdict = found_run(run_id), Verdict(given.verdict)
        with Session(database(load_settings())) as session:
            gate = session.scalar(
                select(Decision.gate).where(Decision.id == request_id, Decision.run_id == run_id)
            )
        if gate is None:
            raise ApprovalError(f"request {request_id} is not one of this run")
        given.check("your answer cannot be changed")
        if (gate, verdict) == (Gate.OPEN_TEST_SET, Verdict.APPROVED):
            check_name(run, given.name)
        decision = approvals.decide(operator(), run_id, verdict, getpass.getuser(), request_id)
        return {"said": f"{verdict.capitalize()}: {approvals.describe(decision)}"}

    @api.post("/commands/run")
    def run(asked: NewRun) -> Json:
        asked.check("a run asks paid models and may use the GPU")
        if asked.run_id is not None:
            check_same(found_run(asked.run_id), asked)
            not_driven(asked.run_id)
        args = [f"--data={asked.data}", f"--brief={asked.brief}"]
        args += [f"--refs={ref}" for ref in asked.refs]
        args += [f"--budget={asked.budget_usd}", f"--seed={asked.seed}"]
        if asked.retry:
            args.append("--retry")
        if asked.package is not None:
            args.append(f"--package={asked.package}")
        return start("run", args, asked.run_id)

    @api.post("/commands/run-from-baseline")
    def run_from_baseline(asked: FromBaseline) -> Json:
        asked.check("it makes a new run, which cannot be deleted")
        found_run(asked.run_id)
        args = [f"--data={asked.data}", f"--baseline={asked.run_id}"]
        return start("run", [*args, f"--budget={asked.budget_usd}"], None)

    @api.post("/commands/improve")
    def improve(asked: Improve) -> Json:
        asked.check("a campaign asks paid models and trains on the GPU")
        found_run(asked.run_id)
        not_driven(asked.run_id)
        args = [str(asked.run_id), f"--data={asked.data}"]
        if asked.reviewed:
            args.append("--reviewed")
        if asked.descriptions is not None:
            args.append(f"--descriptions={asked.descriptions}")
        return start("improve", args, asked.run_id)

    @api.post("/commands/cancel")
    def cancel(asked: OfRun) -> Json:
        asked.check("what runs now is lost")
        found_run(asked.run_id)
        return start("cancel", [str(asked.run_id)], asked.run_id)

    @api.post("/commands/publish")
    def publish(asked: OfRun) -> Json:
        """It copies what is there, and can be repeated, so it needs no confirmation."""
        found_run(asked.run_id)
        return start("publish", [str(asked.run_id)], asked.run_id)

    @api.post("/commands/final-test")
    def final_test(asked: FinalTest) -> Json:
        """Like the command, it asks for your approval first if it does not have it."""
        run = found_run(asked.run_id)
        check_name(run, asked.name)
        others = [found_run(one) for one in dict.fromkeys(asked.with_runs) if one != run.id]
        if any(other.data_hash != run.data_hash for other in others):
            raise MlteamError("the runs of one final test must be of the same data")
        for one in (run, *others):
            not_driven(one.id)
        args = [str(one.id) for one in (run, *others)]
        if asked.data is not None:
            args.append(f"--data={asked.data}")
        return start("final-test", args, asked.run_id)

    @api.post("/commands/{command_id}/stop")
    def stop(command_id: UUID, asked: Confirmed) -> Json:
        asked.check("the step that runs now is lost")
        if commands.find(command_id) is None:
            raise missing("command")
        if not commands.stop(command_id):
            raise MlteamError("it has already ended")
        return {"said": "Asked it to stop. It stops at the next point where it can."}

    return api


def check_same(run: Run, asked: NewRun) -> None:
    """The command finds a run by its data and seed. With others it would make a new one."""
    data = Path(asked.data)
    if not data.exists():
        raise MlteamError(f"there is no {data}")
    dataset, _, seed, _ = run.run_key.split("/")
    if (dataset, seed) != (f"{dataset_name(data)}@{hash_data(data)[:8]}", f"s{asked.seed}"):
        raise MlteamError(
            "these are not the data and the seed of this run, so it would be a new one"
        )


def check_name(run: Run, typed: str) -> None:
    if typed.strip() != run.run_key:
        raise UnconfirmedError(
            "Not done: the sealed test set opens only once for this data, and that cannot be "
            f"undone. Type the run's name to confirm: {run.run_key}"
        )
