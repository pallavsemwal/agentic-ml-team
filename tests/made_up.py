"""Two campaigns on a made-up dataset, with every kind of record that a try can have.

Nothing of it comes from a real dataset or run. Every ID and time is the same each time, so the
API's replies to it can be compared with those that the app's tests use (``test_ui_replies``).
"""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid5

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from agentic_ml_team.engineer import diff
from agentic_ml_team.store import (
    Attempt,
    AttemptState,
    Base,
    Build,
    Champion,
    DatasetThreshold,
    EvaluationRules,
    Experiment,
    FoldPrediction,
    LlmCall,
    LogicalJob,
    NotebookEntry,
    Outcome,
    ProposalRecord,
    Result,
    RowLoss,
    Run,
    RunStatus,
    Score,
    Step,
    Training,
)
from fake_claude import DEFAULT_REPLIES

NAME, HASH = "recipes", "c0" * 32
DATASET = f"{NAME}@{HASH[:8]}"
START = datetime(2026, 3, 1, 9, tzinfo=UTC)
METRICS = ("ndcg_at_10", "recall_at_100")
FOLDS = 2

BASE = {
    "train.py": "def rate():\n    return 1e-5\n\n\ndef epochs():\n    return 1\n\nprint(rate())\n",
    "encode.py": "LENGTH = 256\n",
}
FIRST = BASE | {"train.py": BASE["train.py"].replace("1e-5", "slow")}
FINAL = {
    "train.py": BASE["train.py"].replace("1e-5", "3e-6").replace("return 1\n", "return 4\n"),
    "encode.py": "LENGTH = 128\n",
}
FLAGS = [
    {
        "file": "train.py", "start_line": 6, "end_line": 6,
        "reason": "The idea changes the learning rate, and not the epochs. <b>x</b>",
    },
    {"file": "encode.py", "start_line": 1, "end_line": 1, "reason": "Encoding is no part of it."},
]  # fmt: skip


def uid(name: str) -> UUID:
    return uuid5(UUID(int=204), name)


OLD, NEW = uid("old campaign"), uid("new campaign")


class Campaign:
    """Writes one campaign's records, each a minute after the one before."""

    def __init__(self, session: Session, name: str, run: UUID, day: int) -> None:
        self.session, self.name, self.run = session, name, run
        self.time = START + timedelta(days=day)

    def now(self, minutes: float = 1) -> datetime:
        self.time += timedelta(minutes=minutes)
        return self.time

    def add(self, *records: Base) -> None:
        for record in records:
            self.session.add(record)
            self.session.flush()

    def id(self, name: str) -> UUID:
        return uid(f"{self.name} {name}")

    def begin(self, status: str = RunStatus.SUCCEEDED) -> None:
        key = f"{DATASET}/ft-{self.name}/s42/full"
        self.add(
            Run(
                id=self.run, run_key=key, data_hash=HASH, brief="Find the recipe for a question.",
                budget_usd=Decimal(20), cost_usd=Decimal("3.5"), status=status,
                created_at=self.now(),
            )
        )  # fmt: skip
        self.experiment("baseline", 1, None, Outcome.EVALUATED, "The fine-tuned baseline")
        self.job("baseline", "holdout", 0)
        self.add(
            Score(
                run_id=self.run, split="validation", data_hash=HASH, package="sha256:base",
                metric=METRICS[0], value=0.71, created_at=self.now(),
            ),
            Champion(
                run_id=self.run, number=1, experiment_id=self.id("baseline"), created_at=self.now()
            ),
        )  # fmt: skip
        criteria = {
            "accept_policy": "statistical", "primary_metric": METRICS[0], "screen_seeds": 1,
            "seeds": [0, 1], "min_gain": 0.01, "explore": True, "explore_margin": 0.01,
        }  # fmt: skip
        self.note("baseline", "decision", "begin", "The criteria are fixed.", criteria=criteria)

    def experiment(
        self, name: str, number: int, parent: str | None, status: Outcome, idea: str,
        reason: str | None = None,
    ) -> None:  # fmt: skip
        self.add(
            Experiment(
                id=self.id(name), run_id=self.run, number=number, hypothesis=idea, status=status,
                parent_id=None if parent is None else self.id(parent), status_reason=reason,
                data_hash=HASH, config_hash="f" * 64, code_commit="0" * 40, folds_hash="f" * 64,
                package="sha256:x", created_at=self.now(),
            )
        )  # fmt: skip

    def proposal(self, number: int, idea: str, **more: Any) -> None:
        draft = {
            "change": {"type": "neural", "method": f"Method {number}: change it."},
            "competing_explanation": "The data is noisy.",
            "disproof": "The score falls on every fold.",
            "finding_ids": ["F1"],
        }
        self.add(
            ProposalRecord(
                id=self.id(f"P{number}"), run_id=self.run, number=number, round=1, turn=1,
                parent_id=self.id("baseline"), type="neural", hypothesis=idea, draft=draft,
                config={"n": number}, cost_usd=Decimal("1.5"), gated_actions=[],
                created_at=self.now(), **more,
            )
        )  # fmt: skip

    def note(
        self, on: str, kind: str, step: str, summary: str, *, status: Outcome | None = None,
        private_note: str | None = None, **details: Any,
    ) -> None:  # fmt: skip
        self.add(
            NotebookEntry(
                experiment_id=self.id(on), attempt=1, kind=kind, step=step, summary=summary,
                status=status, details=details, private_note=private_note, created_at=self.now(),
            )
        )  # fmt: skip

    def job(
        self, on: str, split: str, fold: int, number: int = 1, *, problem: str | None = None,
        **more: Any,
    ) -> UUID:  # fmt: skip
        """One attempt at a job. Its ID."""
        job_id = self.id(f"{on} {split} {fold}")
        if number == 1:
            self.add(
                LogicalJob(
                    id=job_id, experiment_id=self.id(on), split=split, fold=fold, seed=0,
                    status=Outcome.EVALUATED, created_at=self.now(),
                )
            )  # fmt: skip
        attempt = self.id(f"{on} {split} {fold} {number}")
        began = self.now()
        state = AttemptState.FAILED if problem else AttemptState.FINISHED
        self.add(
            Attempt(
                id=attempt, logical_job_id=job_id, number=number, state=state,
                submission_id=str(attempt), backend_id=f"modal:{attempt.hex[:6]}", reason=problem,
                cost_usd=Decimal("0.25"), gpu_s=200, created_at=began, ended_at=self.now(4),
                **more,
            )
        )  # fmt: skip
        return attempt

    def fold(self, on: str, fold: int, losses: tuple[float, float], number: int = 1) -> None:
        attempt = self.job(on, "cv", fold, number)
        job_id = self.id(f"{on} cv {fold}")
        result = Result(
            logical_job_id=job_id, attempt_id=attempt, package="sha256:x", authoritative=True,
            created_at=self.now(),
        )  # fmt: skip
        self.add(
            Training(
                attempt_id=attempt, preset="neural", time_limit_s=900, dropped_columns=[],
                reason="The baseline's settings", settings={}, train_s=180, created_at=self.now(),
            ),
            result,
        )  # fmt: skip
        self.add(
            FoldPrediction(
                result_id=result.id, rows=[4 * fold + n for n in range(4)], classes=[],
                probabilities=[],
            ),
        )  # fmt: skip
        for metric, loss in zip(METRICS, losses, strict=True):
            spread = [loss - 0.02, loss - 0.01, loss + 0.01, loss + 0.02]
            self.add(RowLoss(result_id=result.id, metric=metric, losses=spread))

    def step(self, name: str, agent: str | None = None, reply: str = "{}") -> None:
        began = self.now()
        step_id = self.id(f"step {name}")
        self.add(
            Step(
                id=step_id, run_id=self.run, attempt=1, name=name, round=1, started_at=began,
                ended_at=self.now(2),
            )
        )  # fmt: skip
        if agent is not None:
            self.add(
                LlmCall(
                    id=self.id(f"call {name}"), run_id=self.run, attempt=1, step_id=step_id,
                    agent=agent, model="a-model", number=1, prompt=f"Asked of the {agent}",
                    reply_schema={}, reply=reply, reasoning="Thought", input_tokens=1200,
                    output_tokens=300, cost_usd=Decimal("0.05"), started_at=began,
                    ended_at=self.time,
                )
            )  # fmt: skip

    def ruled(self, on: str, number: int, mean: float) -> None:
        gains = {
            METRICS[0]: {"mean": mean, "se": 0.004, "t": mean / 0.004},
            METRICS[1]: {"mean": mean / 2, "se": 0.003, "t": mean / 0.006},
        }
        self.note(
            on, "decision", "decide", f"Dropped: nDCG@10 fell by {-mean}.",
            status=Outcome.REJECTED, round=1, decision="drop", flag="below", margin=0.01,
            seeds=[0], gains=gains, proposal=f"P{number}",
        )  # fmt: skip


def write(engine: Engine) -> None:
    with Session(engine) as session, session.begin():
        session.add(
            EvaluationRules(
                data_hash=HASH, target="relevance", metric=METRICS[0], seed=42, manifest_hash="m",
                training_hash="t", test_hash="s", n_folds=FOLDS, n_seeds=5, folds_hash="f",
                created_at=START,
            )
        )  # fmt: skip
        session.flush()
        old = Campaign(session, "old", OLD, 0)
        _old(old)
        _new(Campaign(session, "new", NEW, 3), old)


def _old(run: Campaign) -> None:
    """Its ideas have their statuses. Nothing is recorded of the last one's, which lost."""
    run.begin()
    statuses: list[tuple[str, str, str | None]] = [
        ("Longer texts", "refuted", "idea"),
        ("Harder negatives", "confounded", "compute"),
        ("A warm start", "supported", None),
        ("Bigger batches", "", None),
    ]
    for number, (idea, status, cause) in enumerate(statuses, 1):
        name = f"x{number}"
        ended = Outcome.ACCEPTED if status == "supported" else Outcome.REJECTED
        run.experiment(name, number + 1, "baseline", ended, idea)
        run.proposal(number, idea, experiment_id=run.id(name))
        if status:
            run.note(
                name, "hypothesis", "reflect", f"What is made of {idea.lower()}.",
                guess=status != "supported", written_by_run=str(OLD), cause=cause,
                idea_status=status, evidence=["The loss fell at first."],
            )  # fmt: skip
    session = run.session
    session.add(
        DatasetThreshold(
            data_hash=HASH, metric=METRICS[0], experiment_id=run.id("baseline"), seeds=5,
            seed_noise=0.003, multiplier=3, floor=0.0005, value=0.009, created_at=run.now(),
        )
    )  # fmt: skip
    session.flush()


def _new(run: Campaign, old: Campaign) -> None:
    """P1 has everything. P2 repeats an idea of the old campaign. P3 was never picked, and nothing
    is recorded of it. P4 could not be built, and its diff check failed.
    """
    run.begin()
    for fold in range(FOLDS):
        run.fold("baseline", fold, (0.29 + fold / 50, 0.1))
    run.step("diagnose", "diagnostician")
    run.step("propose", "proposer")
    run.proposal(2, "Texts that are longer", repeats_id=old.id("P1"))
    run.proposal(3, "Another loss")
    run.note(
        "baseline", "decision", "propose", "P2 repeats an idea of an earlier campaign.",
        proposal="P2", repeats=f"P1 of campaign {str(OLD)[:8]}",
        nearly_because="Both make the texts longer.", type="neural", round=1,
        refusals={"in_a_row": 1, "total": 1}, earlier_gain=-0.02,
        earlier_campaign={
            "run_id": str(OLD), "run_key": f"{DATASET}/ft-old/s42/full", "proposal": "P1",
            "result": "It was worse on every fold.",
        },
    )  # fmt: skip
    run.note(
        "baseline", "result", "duplicate_check", "P2 is close to an earlier idea.", proposal="P2",
        flagged=True,
        matches=[
            {"run": str(OLD), "proposal": "P1", "similarity": 0.91, "idea_status": "refuted"}
        ],
    )  # fmt: skip
    run.note(
        "baseline", "decision", "propose", "P3 may go on, though it is like an earlier idea.",
        let_through="P3", nearly_because=None, different="The loss is another one.", round=1,
        earlier_campaign={
            "run_id": str(OLD), "run_key": f"{DATASET}/ft-old/s42/full", "proposal": "P1",
            "result": "It was worse on every fold.",
        },
    )  # fmt: skip
    run.note(
        "baseline", "result", "look_back", "Why earlier tries on this dataset lost: P2, compute."
    )
    _first_try(run)
    run.experiment(
        "x4", 3, "baseline", Outcome.IMPLEMENTATION_FAILED, "A new pooling", "No code worked."
    )
    run.proposal(4, "A new pooling", experiment_id=run.id("x4"))
    run.note(
        "x4", "result", "diff_check", "The diff check failed.", against=str(run.id("baseline")),
        checked=False, problem="The reply could not be read.",
    )  # fmt: skip
    run.note(
        "x4", "hypothesis", "reflect", "No code ran, so the idea was not tested.", guess=False,
        written_by_run=str(NEW), cause=None, idea_status="untested", evidence=[],
    )  # fmt: skip


def _first_try(run: Campaign) -> None:
    run.experiment("x1", 2, "baseline", Outcome.REJECTED, "A slower learning rate")
    run.proposal(1, "A slower learning rate", experiment_id=run.id("x1"))
    run.note(
        "baseline", "decision", "propose", "Three ideas.", round=1,
        reasons={"P1": "The loss jumps.", "P3": "It is cheap."},
    )  # fmt: skip
    run.note(
        "baseline",
        "result",
        "duplicate_check",
        "P1 is new.",
        proposal="P1",
        flagged=False,
        matches=[],
    )
    run.note(
        "baseline", "hypothesis", "prediction", "Long questions should gain.", proposal="P1",
        slice="long questions", direction="up", cites=["F1"],
    )  # fmt: skip
    run.step("lead", "lead")
    run.note(
        "baseline", "decision", "lead", "The lead picked P1.", round=1,
        lead={"action": "run", "proposal_id": "P1", "reason": "It is the clearest test."},
        shadow={"proposal_id": "P1", "reason": "it is the cheapest"}, allowed=["P1", "P3"],
        blocked={},
    )  # fmt: skip
    run.step("build", "ML engineer")
    for number, files, problem in ((1, FIRST, "NameError: slow"), (2, FINAL, None)):
        attempt = run.job("x1", "build", 0, number, problem=problem)
        run.add(
            Build(
                attempt_id=attempt, files=files, diff=diff(BASE, files), problem=problem,
                summary=f"Version {number} of the code", created_at=run.now(),
                package=None if problem else "sha256:x",
            )
        )  # fmt: skip
    run.note(
        "x1", "result", "diff_check", "Two places are outside the idea.",
        against=str(run.id("baseline")), checked=True, flagged=FLAGS,
    )  # fmt: skip
    run.step("score")
    run.fold("x1", 0, (0.32, 0.11))
    run.job("x1", "cv", 1, problem="The container was lost")
    run.fold("x1", 1, (0.33, 0.12), number=2)
    run.step("decide")
    run.ruled("x1", 1, -0.02)
    run.note(
        "x1", "result", "prediction", "Long questions fell.", proposal="P1",
        slice="long questions", direction="up", change=-0.01, held=False,
    )  # fmt: skip
    run.step("critique", "critic")
    review = {key: value for key, value in DEFAULT_REPLIES["critique"].items() if key != "summary"}
    run.note("x1", "result", "critique", "Nothing stands out.", **review)
    run.note(
        "x1", "hypothesis", "reflect", "Training may have stopped too early.",
        guess=True, written_by_run=str(NEW), cause="recipe", idea_status="confounded",
        evidence=["The loss was still falling.", "The epochs changed too."],
    )  # fmt: skip
