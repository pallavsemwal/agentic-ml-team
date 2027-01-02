"""The notebook of a dataset: who sees which campaigns, what a repeat of an idea leads to, and how
a loss is explained (#203). Records are in Postgres, and the models are fakes.
"""

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentic_ml_team import campaigns, digest, notebook, proposals, proposer, reflection
from agentic_ml_team.baseline import Options
from agentic_ml_team.digest import Memory, Size
from agentic_ml_team.llm import Llm, LlmAccess
from agentic_ml_team.notebook import EntryKind
from agentic_ml_team.proposals import ProposalDraft, Rules
from agentic_ml_team.spend import CapError
from agentic_ml_team.store import (
    Attempt,
    AttemptState,
    Champion,
    EvaluationRules,
    Experiment,
    JobSplit,
    LogicalJob,
    NotebookEntry,
    Opening,
    Outcome,
    ProposalRecord,
    Run,
    Score,
    Training,
)
from fake_claude import FakeClaude, Reply, asked
from test_proposer import diagnosis, finding

pytestmark = pytest.mark.slow  # uses Postgres

MODEL = "claude-sonnet-5-5"
RULES = Rules(
    columns=frozenset({"age", "fare", "ticket"}),
    target="survived",
    options=Options(("medium_quality", "good_quality"), 120),
)
CLOSE_AT = 0.36
MEMORY = Memory(Size(30_000, 20), 8_000, CLOSE_AT)
SIGMOID = "Fit a sigmoid calibrator on out-of-fold predictions"
ISOTONIC = "Correct the probabilities by isotonic regression"
STACK = "Stack a linear model on top"


def other(description: str) -> dict[str, Any]:
    return {"type": "other", "description": description, "columns": []}


def draft(change: dict[str, Any], **more: Any) -> ProposalDraft:
    content = {
        "hypothesis": "It helps",
        "change": change,
        "competing_explanation": "Luck",
        "explanation_kind": "luck",
        "disproof": "No gain",
        "finding_ids": [],
    }
    return ProposalDraft.model_validate_json(json.dumps(content | more))


class Notebook:
    """Campaigns in Postgres, made by hand."""

    def __init__(self, db: Engine) -> None:
        self.db = db
        self.made = 0

    def run(self, data: str = "a", name: str = "shop", *, folds: str = "f") -> Run:
        """A run whose baseline is its champion, later than those before it."""
        self.made += 1
        run = Run(
            id=uuid4(), run_key=f"{name}/made-up-{self.made}", data_hash=data, brief="Who buys?",
            budget_usd=Decimal(5), status="succeeded",
            created_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=self.made),
        )  # fmt: skip
        experiment = Experiment(
            id=uuid4(), run_id=run.id, number=1, hypothesis="baseline", config_hash="c",
            folds_hash=folds, status=Outcome.EVALUATED,
        )  # fmt: skip
        job = LogicalJob(
            id=uuid4(), experiment_id=experiment.id, split=JobSplit.HOLDOUT, fold=0, seed=0
        )
        attempt = Attempt(
            id=uuid4(), logical_job_id=job.id, number=1, submission_id=f"s{self.made}",
            state=AttemptState.FINISHED,
        )  # fmt: skip
        training = Training(
            attempt_id=attempt.id, preset="medium_quality", time_limit_s=60, dropped_columns=[],
            reason="r",
        )  # fmt: skip
        champion = Champion(run_id=run.id, number=1, experiment_id=experiment.id)
        with Session(self.db, expire_on_commit=False) as session, session.begin():
            if session.get(EvaluationRules, data) is None:
                session.add(
                    EvaluationRules(
                        data_hash=data, target="survived", metric="accuracy", seed=0,
                        manifest_hash="m", training_hash="t",
                    )
                )  # fmt: skip
                session.flush()
            for row in (run, experiment, job, attempt, training, champion):
                session.add(row)
                session.flush()
            notebook.record(
                session, experiment.id, EntryKind.DECISION, "begin", "It began",
                details={"criteria": {"primary_metric": "log_loss"}},
            )  # fmt: skip
        return run

    def propose(
        self, run: Run, *drafts: ProposalDraft, turn: int = 1, close_at: float | None = CLOSE_AT
    ) -> list[proposals.Proposal]:
        with Session(self.db) as session, session.begin():
            return proposals.record(
                session, run.id, drafts, round=1, turn=turn, rules=RULES,
                price=lambda config: Decimal(1), close_at=close_at,
            )  # fmt: skip

    def end(
        self,
        run: Run,
        name: str = "P1",
        status: Outcome = Outcome.REJECTED,
        *,
        gain: float = -0.02,
        se: float = 0.001,
        said: str = "It lost log loss",
        private: str | None = None,
        judged: tuple[str, str] | None = None,
    ) -> UUID:
        """Give a proposal an experiment that ended, and its idea a status and a cause."""
        with Session(self.db) as session, session.begin():
            row = proposals.find(session, run.id, name)
            experiment = Experiment(
                id=uuid4(), run_id=run.id, number=row.number + 1, hypothesis=row.hypothesis,
                parent_id=row.parent_id, status=status, folds_hash="f",
            )  # fmt: skip
            session.add(experiment)
            session.flush()
            row.experiment_id = experiment.id
            if status not in campaigns.UNTESTED:
                gains = {"log_loss": {"mean": gain, "se": se, "s_seed": 0.0}}
                notebook.record(
                    session, experiment.id, EntryKind.DECISION, "decide", said, status=status,
                    details={"seeds": [0, 1], "gains": gains}, private_note=private,
                )  # fmt: skip
            if judged is not None:
                idea, cause = judged
                notebook.record(
                    session, experiment.id, EntryKind.HYPOTHESIS, "reflect", "Said of it",
                    details={
                        "guess": True, "written_by_run": str(run.id), "cause": cause,
                        "idea_status": idea, "evidence": ["A fact"],
                    },
                )  # fmt: skip
            return experiment.id

    def tried(self, run: Run, what: str, **more: Any) -> None:
        """An idea that was proposed first in a run and then ended."""
        hypothesis = more.pop("hypothesis", "It helps")
        self.propose(run, draft(other(what), hypothesis=hypothesis))
        self.end(run, **more)

    def digest(self, run: Run, size: Size = MEMORY.size) -> digest.Digest:
        with Session(self.db) as session:
            return digest.build(session, session.get_one(Run, run.id), size)

    def notes(self, run: Run, step: str) -> list[NotebookEntry]:
        with Session(self.db) as session:
            return list(
                session.scalars(
                    select(NotebookEntry)
                    .join(Experiment, Experiment.id == NotebookEntry.experiment_id)
                    .where(Experiment.run_id == run.id, NotebookEntry.step == step)
                    .order_by(NotebookEntry.id)
                )
            )


@pytest.fixture
def book(db: Engine) -> Notebook:
    return Notebook(db)


def ask(book: Notebook, run: Run, memory: Memory | None = MEMORY) -> list[proposals.Proposal]:
    return proposer.run_node(
        book.db, Llm(book.db, LlmAccess(), lambda: None), MODEL, run_id=run.id, round=1, turn=1,
        diagnosis=diagnosis(finding("F1", "age is missing")), columns=[],
        options=RULES.options, size=proposer.Size(1, 3), price=lambda config: Decimal(1),
        memory=memory,
    )  # fmt: skip


# One dataset never sees another.


def test_each_dataset_has_its_own_notebook_whatever_its_name(
    book: Notebook, claude: FakeClaude
) -> None:
    """The data's hash decides: the same name can be other data, and other names the same data."""
    lost = {"judged": ("refuted", "idea")}
    shop, same_name, renamed = book.run("a", "shop"), book.run("b", "shop"), book.run("a", "store")
    book.tried(shop, SIGMOID, hypothesis="ALPHA", said="Alpha lost", **lost)
    book.tried(same_name, STACK, hypothesis="BETA", said="Beta lost", **lost)
    book.tried(renamed, "Bag five models", hypothesis="GAMMA", said="Gamma lost", **lost)
    on_a, on_b = book.run("a", "shop"), book.run("b", "shop")
    of_a = ("ALPHA", "GAMMA", SIGMOID, "Bag five models", str(shop.id)[:8], str(renamed.id)[:8])
    of_b = ("BETA", STACK, str(same_name.id)[:8])

    for run, own, foreign in ((on_a, of_a, of_b), (on_b, of_b, of_a)):
        claude.reset()
        ask(book, run)
        prompt, text = asked(claude.requests[0][1]), book.digest(run).text
        for part in own:
            assert part in prompt and part in text, part
        for part in foreign:
            assert part not in prompt and part not in text, part


def test_an_idea_refuted_on_another_dataset_is_no_repeat(book: Notebook) -> None:
    book.tried(book.run("a"), SIGMOID, judged=("refuted", "idea"))
    there = book.run("b")

    [made] = book.propose(there, draft(other(SIGMOID)))

    assert made.repeats is None
    [check] = book.notes(there, "duplicate_check")
    assert check.details == {"proposal": "P1", "flagged": False, "matches": []}


# What a repeat leads to.


@pytest.mark.parametrize("again", [SIGMOID, ISOTONIC], ids=["exact", "near"])
def test_a_refuted_idea_comes_back_only_with_what_is_different(book: Notebook, again: str) -> None:
    earlier = book.run()
    book.tried(earlier, SIGMOID, said="It lost 0.02", judged=("refuted", "idea"))
    run = book.run()
    name = f"P1 of campaign {str(earlier.id)[:8]}"

    refused, let_through = book.propose(
        run, draft(other(again)), draft(other(again), different="It now has more folds")
    )

    assert refused.repeats == name
    assert let_through.repeats is None
    no, yes = book.notes(run, "propose")
    assert name in no.summary and "does not say what is different" in no.summary
    assert no.details["earlier_campaign"]["proposal"] == "P1"
    assert no.details["earlier_campaign"]["result"] == "It lost 0.02"
    assert yes.details["let_through"] == "P2"
    assert yes.details["different"] == "It now has more folds"
    with Session(book.db) as session:
        kept = proposals.find(session, run.id, "P2").draft
        assert kept["different"] == "It now has more folds"
        assert set(proposals.let_through(session, run.id)) == {"P2"}


@pytest.mark.parametrize(
    ("status", "judged"),
    [
        (Outcome.REJECTED, ("confounded", "recipe")),
        (Outcome.REJECTED, ("confounded", "unknown")),
        (Outcome.IMPLEMENTATION_FAILED, None),
    ],
)
def test_an_idea_that_was_not_refuted_may_come_back_without_a_reason(
    book: Notebook, status: Outcome, judged: tuple[str, str] | None
) -> None:
    earlier = book.run()
    book.tried(earlier, SIGMOID, status=status, judged=judged)
    run = book.run()

    [made] = book.propose(run, draft(other(SIGMOID)))

    assert made.repeats is None
    # The lead is told all the same.
    [check] = book.notes(run, "duplicate_check")
    assert check.kind == "result"
    assert check.details == {
        "proposal": "P1",
        "flagged": True,
        "matches": [
            {
                "run": str(earlier.id),
                "proposal": "P1",
                "similarity": 1.0,
                "idea_status": "untested" if judged is None else "confounded",
            }
        ],
    }
    with Session(book.db) as session:
        [match] = proposals.close_matches(session, run.id)["P1"]
    assert match["run"] == str(earlier.id)[:8]


def test_a_confounded_idea_of_this_campaign_is_open_again(book: Notebook) -> None:
    run = book.run()
    book.tried(run, SIGMOID, judged=("confounded", "recipe"))
    assert book.propose(run, draft(other(SIGMOID)), turn=2)[0].repeats is None

    run = book.run("b")
    book.tried(run, SIGMOID, judged=("refuted", "idea"))
    # Its own refuted idea stays refused, whatever it says is different.
    again = draft(other(SIGMOID), different="Another try")
    assert book.propose(run, again, turn=2)[0].repeats == "P1"


def test_an_idea_in_other_words_is_flagged_and_not_refused(book: Notebook) -> None:
    earlier = book.run()
    words = "Give rows with a missing age more weight when the model trains on them"
    book.tried(earlier, words, judged=("refuted", "idea"))
    run = book.run()

    close, unlike = book.propose(
        run,
        draft(other("More weight in training for the rows where age is missing")),
        draft(other("Round the fare to whole numbers")),
    )

    assert (close.repeats, unlike.repeats) == (None, None)
    first, second = book.notes(run, "duplicate_check")
    assert first.details["flagged"] and not second.details["flagged"]
    assert CLOSE_AT <= first.details["matches"][0]["similarity"] < 1


def test_a_campaign_from_before_goes_by_its_own_run(book: Notebook, claude: FakeClaude) -> None:
    book.tried(book.run(), SIGMOID, hypothesis="ALPHA", judged=("refuted", "idea"))
    run = book.run()

    made = book.propose(run, draft(other(SIGMOID)), close_at=None)
    assert made[0].repeats is None
    assert book.notes(run, "duplicate_check") == []

    ask(book, book.run(), memory=None)
    prompt = asked(claude.requests[0][1])
    assert "ALPHA" not in prompt and "notebook of this dataset" not in prompt
    assert "Change one thing at a time" in prompt  # General lessons are not about a dataset.


# The digest.


def test_the_digest_has_facts_and_marks_guesses(book: Notebook) -> None:
    run = book.run()
    book.tried(run, SIGMOID, said="It lost 0.02", judged=("refuted", "idea"))
    found = book.digest(book.run())

    name = f"{str(run.id)[:8]}/P1"
    assert found.tries == (name,)
    lines = found.text.splitlines()
    assert f"{name} (an earlier campaign, other)" in lines
    assert "  Gain over the baseline: log loss -0.0200 (seeds 0, 1)" in lines
    assert "  Guess, which may be wrong: the idea is refuted, cause idea. Said of it" in lines
    assert "Status of the idea" not in found.text  # That would be told as a fact.
    assert "Open to retest" not in found.text


def test_the_digest_says_what_is_open(book: Notebook) -> None:
    run = book.run()
    book.propose(run, draft(other(SIGMOID)), draft(other(STACK)))
    book.end(run, "P1", judged=("confounded", "recipe"))

    text = book.digest(book.run()).text

    [line] = [line for line in text.splitlines() if line.startswith("Open to retest")]
    assert f"{str(run.id)[:8]}/P1" in line
    never = text.split("never tested, so each may be proposed again:\n")[1]
    assert STACK in never and SIGMOID not in never


def test_a_result_that_cannot_be_compared_is_named_without_its_numbers(book: Notebook) -> None:
    earlier = book.run(folds="other")
    book.tried(earlier, SIGMOID, said="It lost 0.02", judged=("refuted", "idea"))
    run = book.run()

    text = book.digest(run).text

    assert SIGMOID in text and "it was scored on other folds" in text
    assert "-0.0200" not in text and "0.02" not in text
    assert "Status of the idea: confounded, cause measurement" in text
    # So it may be tried again, and the old record stays as it was.
    assert book.propose(run, draft(other(SIGMOID)))[0].repeats is None
    [kept] = book.notes(earlier, "reflect")
    assert kept.details["idea_status"] == "refuted"


@pytest.mark.parametrize("characters", [2_000, 3_000, 4_000])
def test_the_digest_keeps_to_its_size_and_says_what_it_leaves_out(
    book: Notebook, characters: int
) -> None:
    run = book.run()
    for turn, what in enumerate(IDEAS, 1):
        book.propose(run, draft(other(what)), turn=turn, close_at=None)
        book.end(run, f"P{turn}", judged=("confounded", "recipe"))

    found = book.digest(book.run(), Size(characters, 20))

    assert len(found.text) <= characters
    missing = len(IDEAS) - len(found.tries)
    assert missing > 0
    assert f"Left out for lack of room, {missing} tries: " in found.text


# No two share a word, or they would repeat each other.
VERBS = "round clip square halve sort hash swap split merge count rank shift scale floor rotate"
NOUNS = "ages fares cabins decks titles names ports tickets prefixes initials suffixes letters "
NOUNS += "digits groups prices"
IDEAS = [f"{verb} {noun}" for verb, noun in zip(VERBS.split(" "), NOUNS.split(" "), strict=True)]


def test_no_test_score_and_no_private_note_reaches_the_proposer(
    book: Notebook, claude: FakeClaude
) -> None:
    earlier = book.run()
    book.tried(
        earlier, SIGMOID, hypothesis="ALPHA", private="PRIVATE row 17", judged=("refuted", "idea")
    )
    with Session(book.db) as session, session.begin():
        session.add(Opening(data_hash="a"))
        session.flush()
        session.add(
            Score(
                run_id=earlier.id, split="test", data_hash="a", metric="accuracy", value=0.98765,
                package="p", row_losses=[0.43219],
            )
        )  # fmt: skip

    ask(book, book.run())

    prompt = asked(claude.requests[0][1])
    assert "ALPHA" in prompt
    for hidden in ("PRIVATE", "0.98765", "0.43219"):
        assert hidden not in prompt


def test_a_proposal_must_cite_what_is_there(book: Notebook, claude: FakeClaude) -> None:
    earlier = book.run()
    book.tried(earlier, SIGMOID, judged=("refuted", "idea"))
    name = f"{str(earlier.id)[:8]}/P1"
    run = book.run()

    def reply(cites: Sequence[str]) -> Reply:
        one = draft(other(STACK)).model_dump(mode="json")
        one |= {"reason": "r", "finding_ids": ["F1"], "cites": list(cites)}
        return Reply({"proposals": [one]})

    claude.script("propose", reply([]), reply(["R99"]), reply([name]))
    [made] = ask(book, run)

    assert made.repeats is None and len(claude.requests) == 3
    assert "cites must name at least one" in asked(claude.requests[1][1])
    assert "cites names what is not there: R99" in asked(claude.requests[2][1])
    with Session(book.db) as session:
        assert proposals.find(session, run.id, "P1").draft["cites"] == [name]


def test_without_slices_a_proposal_may_cite_the_whole_set(
    book: Notebook, claude: FakeClaude
) -> None:
    book.tried(book.run(), SIGMOID, judged=("refuted", "idea"))
    run = book.run()

    def reply(**said: str) -> Reply:
        one = draft(other(STACK)).model_dump(mode="json")
        one |= {"reason": "r", "finding_ids": ["F1"], "cites": ["whole_set"], **said}
        return Reply({"proposals": [one]})

    claude.script("propose", reply(), reply(whole_set_reason="It helps every row."))
    ask(book, run)

    assert len(claude.requests) == 2
    assert "whole_set_reason must say in one line" in asked(claude.requests[1][1])
    with Session(book.db) as session:
        kept = proposals.find(session, run.id, "P1").draft
    assert (kept["cites"], kept["whole_set_reason"]) == (["whole_set"], "It helps every row.")


# Why a try lost.

Judge = Callable[..., campaigns.Judged | None]
LIMITS = reflection.Limits(noise=2, diff_characters=1_000, min_gain=0.01, primary_metric="log_loss")


@pytest.fixture
def judge(book: Notebook) -> Judge:
    def judge(run: Run) -> campaigns.Judged | None:
        with Session(book.db, expire_on_commit=False) as session:
            record = proposals.find(session, run.id, "P1")
        llm = Llm(book.db, LlmAccess(), lambda: None)
        return reflection.run_node(book.db, llm, MODEL, run_id=run.id, record=record, limits=LIMITS)

    return judge


def test_the_diagnostician_judges_a_clear_loss_once(
    book: Notebook, judge: Judge, claude: FakeClaude
) -> None:
    run = book.run()
    book.tried(run, SIGMOID)
    said = {"cause": "recipe", "why": "It trained too long.", "evidence_ids": ["E2"]}
    claude.script("reflect", Reply(said))

    found = judge(run)
    assert judge(run) == found  # Resumed.

    assert claude.nodes() == ["reflect"]
    [entry] = book.notes(run, "reflect")
    assert (entry.kind, entry.summary) == ("hypothesis", "It trained too long.")
    [evidence] = entry.details.pop("evidence")
    assert "-0.0200" in evidence and "standard error" in evidence
    assert entry.details == {
        "guess": True,
        "written_by_run": str(run.id),
        "cause": "recipe",
        "idea_status": "confounded",
    }


def test_only_the_cause_idea_refutes(book: Notebook, judge: Judge) -> None:
    run = book.run()
    book.tried(run, SIGMOID)
    found = judge(run)
    assert found is not None
    assert (found.status, found.cause, found.guess) == ("refuted", "idea", True)


def test_a_loss_within_the_noise_needs_no_model(
    book: Notebook, judge: Judge, claude: FakeClaude
) -> None:
    run = book.run()
    book.tried(run, SIGMOID, gain=-0.001, se=0.01)

    found = judge(run)

    assert claude.nodes() == []
    assert found is not None
    assert (found.status, found.cause, found.guess) == ("confounded", "measurement", False)
    assert "+0.0190" in found.evidence[0]


@pytest.mark.parametrize(
    "bad",
    [
        Reply("not JSON"),
        Reply({"cause": "idea", "why": "w", "evidence_ids": ["E77"]}),
        Reply({"cause": "idea", "why": "w", "evidence_ids": []}),
    ],
    ids=["not valid", "unknown evidence", "no evidence"],
)
def test_without_a_usable_answer_the_cause_is_unknown(
    book: Notebook, judge: Judge, claude: FakeClaude, bad: Reply
) -> None:
    run = book.run()
    book.tried(run, SIGMOID)
    claude.script("reflect", bad)

    found = judge(run)

    assert claude.nodes() == ["reflect"]  # It is not asked again.
    assert found is not None
    assert (found.status, found.cause, found.guess) == ("confounded", "unknown", False)
    [entry] = book.notes(run, "reflect")
    assert entry.details["evidence"]


def test_an_accepted_idea_is_supported_and_a_live_one_is_left_open(
    book: Notebook, judge: Judge, claude: FakeClaude
) -> None:
    won, live = book.run("a"), book.run("b")
    book.tried(won, SIGMOID, status=Outcome.ACCEPTED)
    book.tried(live, SIGMOID, status=Outcome.EVALUATED)

    found = judge(won)

    assert found is not None and (found.status, found.cause) == ("supported", None)
    assert judge(live) is None and book.notes(live, "reflect") == []
    assert claude.nodes() == []


# Losses from before causes were recorded.


def test_an_old_loss_is_unknown_and_not_a_failed_idea(book: Notebook) -> None:
    earlier = book.run()
    book.tried(earlier, SIGMOID)
    run = book.run()

    with Session(book.db) as session:
        [past] = campaigns.tries(session, session.get_one(Run, run.id))
    assert (past.judged.status, past.judged.cause) == ("confounded", "unknown")
    lines = book.digest(run).text.splitlines()
    assert "  Status of the idea: confounded, cause unknown" in lines
    assert "  Why: It lost, and no one has looked at why yet" in lines
    assert not [line for line in lines if line.startswith("  Guess")]
    assert f"{past.name}" in lines[-1] and lines[-1].startswith("Open to retest")
    assert book.propose(run, draft(other(SIGMOID)))[0].repeats is None
    assert book.notes(earlier, "reflect") == []


def look_back(
    book: Notebook, run: Run, before_call: Callable[[], None] = lambda: None
) -> list[tuple[str, str | None]]:
    """Each old try that was looked at, with the cause that was found."""
    found = reflection.look_back(
        book.db, Llm(book.db, LlmAccess(), before_call), MODEL, run_id=run.id, limits=LIMITS,
        where=lambda past: ["Where it lost"],
    )  # fmt: skip
    return [(past.name, None if judged is None else judged.cause) for past, judged in found]


def test_an_old_loss_is_looked_at_on_the_books_of_the_new_campaign(
    book: Notebook, claude: FakeClaude
) -> None:
    earlier = book.run()
    book.tried(earlier, SIGMOID)
    [ruled] = book.notes(earlier, "decide")
    run = book.run()
    claude.script(
        "reflect",
        Reply(
            {"cause": "idea", "why": "It does not help.", "evidence_ids": ["E1"]},
            input_tokens=1_000_000,
        ),
    )

    assert look_back(book, run) == [(f"{str(earlier.id)[:8]}/P1", "idea")]
    assert look_back(book, run) == []  # It is on record now.

    assert claude.nodes() == ["reflect"]
    assert "Where it lost" in asked(claude.requests[0][1])
    [entry] = book.notes(earlier, "reflect")
    assert entry.details["written_by_run"] == str(run.id)
    assert (entry.details["guess"], entry.details["idea_status"]) == (True, "refuted")
    with Session(book.db) as session:
        assert session.get_one(Run, run.id).cost_usd == 2
        assert session.get_one(Run, earlier.id).cost_usd == 0
    # What was there is as it was, and the idea is refused from now on.
    [kept] = book.notes(earlier, "decide")
    assert (kept.summary, kept.details) == (ruled.summary, ruled.details)
    assert book.propose(run, draft(other(SIGMOID)))[0].repeats is not None


def test_only_comparable_losses_without_a_cause_are_looked_at(
    book: Notebook, claude: FakeClaude
) -> None:
    book.tried(book.run(folds="other"), SIGMOID)
    book.tried(book.run(), SIGMOID, judged=("confounded", "recipe"))
    book.tried(book.run(), SIGMOID, status=Outcome.ACCEPTED)
    book.tried(book.run(), SIGMOID, status=Outcome.IMPLEMENTATION_FAILED)
    book.tried(book.run("b"), SIGMOID)
    noisy = book.run()
    book.tried(noisy, SIGMOID, gain=-0.001, se=0.01)

    # Plain code settles that one.
    assert look_back(book, book.run()) == [(f"{str(noisy.id)[:8]}/P1", "measurement")]
    assert claude.nodes() == []


def test_a_failed_look_records_nothing_and_goes_on(book: Notebook, claude: FakeClaude) -> None:
    first, second = book.run(), book.run()
    book.tried(first, SIGMOID)
    book.tried(second, STACK)
    claude.script("reflect", Reply("not JSON"))

    found = look_back(book, book.run())

    assert [cause for _, cause in found] == [None, "idea"]
    assert claude.nodes() == ["reflect"] * 2  # One call for each.
    assert book.notes(first, "reflect") == [] and len(book.notes(second, "reflect")) == 1


def test_a_cap_stops_the_look_and_keeps_what_was_found(book: Notebook, claude: FakeClaude) -> None:
    first, second = book.run(), book.run()
    book.tried(first, SIGMOID)
    book.tried(second, STACK)

    def cap() -> None:
        if claude.nodes():
            raise CapError("the run cap is reached")

    with pytest.raises(CapError):
        look_back(book, book.run(), cap)

    assert len(book.notes(first, "reflect")) == 1 and book.notes(second, "reflect") == []


def test_only_tries_on_the_same_data_are_found(book: Notebook) -> None:
    book.tried(book.run("b"), SIGMOID)
    run = book.run("a")
    book.tried(run, STACK)
    with Session(book.db) as session:
        found = campaigns.tries(session, session.get_one(Run, run.id))
        every = session.scalars(select(ProposalRecord)).all()
    assert len(every) == 2
    assert [past.run.data_hash for past in found] == ["a"]
