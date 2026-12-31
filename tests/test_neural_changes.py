"""Changes to a fine-tune, what the engineer tries them on, and what agents may see. No database."""

import json
from typing import Any

import anthropic
import numpy as np
import openai
import pyarrow as pa
import pytest
from pydantic import TypeAdapter

from agentic_ml_team import critic, engineer, neural_changes, neural_engineer, query_diagnostics
from agentic_ml_team.diagnostics import Options
from agentic_ml_team.engineer import EngineerReply
from agentic_ml_team.neural_changes import NeuralChange, NeuralConfig, apply, needs_code, why_near
from agentic_ml_team.neural_engineer import hide_texts, sample
from agentic_ml_team.proposer import NeuralProposerReply
from agentic_ml_team.scoring import ScoringError
from test_critic import DIFF, METHOD, build

BASE = NeuralConfig()
CHANGES: TypeAdapter[NeuralChange] = TypeAdapter(NeuralChange)


def change(kind: str, **given: Any) -> NeuralChange:
    empty: dict[str, dict[str, Any]] = {
        "loss": {"loss": "contrastive", "temperature": None, "margin": None},
        "negatives": {"source": "bm25", "per_query": 4},
        "schedule": dict.fromkeys(
            ("learning_rate", "warmup_share", "weight_decay", "batch", "shape")
        ),
        "epochs": {"epochs": 2},
        "other": {"description": "Average the last three checkpoints"},
    }
    return CHANGES.validate_python({"type": kind} | empty[kind] | given)


# Changes.


def test_both_providers_accept_the_schema() -> None:
    for schema in (
        anthropic.transform_schema(NeuralProposerReply),
        openai.pydantic_function_tool(NeuralProposerReply)["function"]["parameters"],
    ):
        assert "oneOf" not in json.dumps(schema)
        assert "discriminator" not in json.dumps(schema)


@pytest.mark.parametrize(
    ("made", "expected", "code"),
    [
        (change("loss", temperature=0.05), {"temperature": 0.05}, False),
        (change("loss", loss="symmetric_contrastive"), {"loss": "symmetric_contrastive"}, True),
        (
            change("loss", loss="triplet_margin", margin=0.2),
            {"loss": "triplet_margin", "margin": 0.2},
            True,
        ),
        (change("negatives"), {"negatives": "bm25", "negatives_per_query": 4}, True),
        (change("schedule", learning_rate=1e-5, batch=32), {"learning_rate": 1e-5, "batch": 32},
         False),
        (change("schedule", shape="cosine"), {"shape": "cosine"}, True),
        (change("epochs"), {"epochs": 2}, False),
        (change("other"), {"other": ["Average the last three checkpoints"]}, True),
    ],
)  # fmt: skip
def test_a_change_sets_only_what_it_names(
    made: NeuralChange, expected: dict[str, Any], code: bool
) -> None:
    assert apply(made, BASE).model_dump() == BASE.model_dump() | expected
    assert needs_code(made, BASE) is code


@pytest.mark.parametrize(
    ("made", "problem"),
    [
        (change("loss", loss="triplet_margin"), "needs margin"),
        (change("loss", margin=0.1), "no other loss takes it"),
        (change("loss", loss="triplet_margin", margin=0.1, temperature=0.1), "no temperature"),
        (change("negatives", per_query=0), "at least 1"),
        (change("negatives", source="in_batch"), "must be 0 for in_batch"),
        (change("negatives", per_query=17), "negatives_per_query"),
        (change("epochs", epochs=21), "epochs"),
        (change("schedule", batch=2048), "batch"),
        (change("schedule", learning_rate=0.5), "learning_rate"),
    ],
)
def test_what_cannot_be_done_is_refused(made: NeuralChange, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        apply(made, BASE)


def test_going_back_to_the_baselines_loss_needs_code_again() -> None:
    """The champion's code has another loss by then."""
    champion = apply(change("loss", loss="symmetric_contrastive"), BASE)
    assert needs_code(change("loss"), champion)
    assert not needs_code(change("epochs"), champion)


def test_close_numbers_are_near_repeats() -> None:
    def near(one: NeuralChange, two: NeuralChange) -> bool:
        return why_near(one, apply(one, BASE), two, apply(two, BASE)) is not None

    assert near(change("loss", temperature=0.05), change("loss", temperature=0.052))
    assert not near(change("loss", temperature=0.05), change("loss", temperature=0.1))
    assert not near(change("negatives"), change("negatives", source="random"))
    assert not near(change("epochs"), change("epochs", epochs=3))


def test_settings_leave_out_what_is_only_words() -> None:
    settings = apply(change("other"), BASE).settings
    assert "other" not in settings and "task" not in settings
    assert settings["negatives"] == "in_batch" and settings["time_limit_s"] == BASE.time_limit_s
    assert neural_changes.is_neural(BASE.model_dump())
    assert not neural_changes.is_neural({"preset": "medium_quality"})


# The sample.


def dataset(queries: int, passages: int) -> tuple[pa.Table, pa.Table]:
    development = pa.table(
        {
            "query": list(range(queries)),
            "query_id": [f"q{n}" for n in range(queries)],
            "text": [f"question {n}" for n in range(queries)],
            "passage_ids": [[f"p{n % passages}", f"p{(n + 1) % passages}"] for n in range(queries)],
            "relevance": [[1, 0]] * queries,
        }
    )
    corpus = pa.table(
        {
            "passage_id": [f"p{n}" for n in range(passages)],
            "text": [f"passage {n}" for n in range(passages)],
        }
    )
    return development, corpus


def test_the_sample_keeps_what_it_encodes_out_of_training() -> None:
    development, corpus = dataset(500, 5000)
    found = sample(development, corpus, 128)

    assert len(found.training) == 128 and len(found.checked) == 20
    trained = set(found.data.queries["text"].to_pylist())
    assert not trained & set(found.checked)
    assert found.data.corpus.num_rows == 2000
    assert set(found.data.pairs["passage_id"].to_pylist()) <= set(
        found.data.corpus["passage_id"].to_pylist()
    )
    assert set(found.data.pairs["query_id"].to_pylist()) == set(found.training)
    again = sample(development, corpus, 128)
    assert again.training == found.training and again.checked == found.checked


@pytest.mark.parametrize("queries", [1, 2, 10, 30])
def test_a_sample_of_little_data_still_has_a_question_to_train_on(queries: int) -> None:
    found = sample(*dataset(queries, 8), 128)
    assert found.training
    assert len(found.checked) == min(queries - len(found.training), 20)
    assert found.data.corpus.num_rows == 8


# What the agent sees of an error.

TEXTS = ["Should I refinance my mortgage before rates rise?", "Gold prices"]
IDS = ["18850", "64"]


def test_an_error_shows_no_text_and_no_id_of_the_data() -> None:
    error = "KeyError: '18850' in 'should I refinance my mortgage' and gold prices, batch 64"
    shown = hide_texts(error, TEXTS, IDS, {})
    for leaked in ("18850", "refinance", "mortgage", "gold"):
        assert leaked not in shown
    assert shown.startswith("KeyError: '<hidden>' in '")
    assert shown.endswith("batch 64")  # Too short to be known for an ID.


def test_an_ordinary_error_stays_as_it_is() -> None:
    error = "RuntimeError: mat1 and mat2 shapes cannot be multiplied (64x384 and 768x64)"
    assert hide_texts(error, TEXTS, IDS, {}) == error
    assert hide_texts("KeyError: 18850", TEXTS, IDS, {"train.py": "seed = 18850"}).endswith("18850")


@pytest.mark.parametrize("name", ["settings.json", "extra.py", "mlteam_neural_runner.py"])
def test_only_the_two_scripts_may_be_written(name: str) -> None:
    check = engineer.check_reply({"train.py": "x = 1\n"}, only=neural_engineer.CODE)
    file = {"name": name, "content": "x = 2\n"}
    given = {"summary": "s", "reason": "r", "files": [file]}
    with pytest.raises(ValueError, match=r"only train\.py and encode\.py"):
        check(EngineerReply.model_validate(given))
    file["name"] = "encode.py"
    check(EngineerReply.model_validate(given))


# Where the champion fails.

OPTIONS = Options(metric="ndcg_at_10", min_rows=20, alpha=0.05)


def test_queries_are_described_by_their_words() -> None:
    found = query_diagnostics.describe(
        ["How do I buy gold?", "gold"], [["You buy gold at a shop"], ["silver", "gold bars"]]
    ).to_pylist()
    assert found == [
        {"words": 5, "question": "how", "relevant_passages": 1, "words_shared": 0.4},
        {"words": 1, "question": "none", "relevant_passages": 2, "words_shared": 0.5},
    ]


def test_a_weak_group_of_queries_is_found_and_none_is_named() -> None:
    rng = np.random.default_rng(0)
    asks = ["how", "what"] * 200
    texts = [f"{ask} about secret{n}" for n, ask in enumerate(asks)]
    features = query_diagnostics.describe(texts, [["gold"]] * 400)
    losses = rng.uniform(0.2, 0.4, (400, 2)) + np.array([[0.4 * (a == "how")] for a in asks])
    report = query_diagnostics.diagnose(
        features, {"ndcg_at_10": losses, "recall_at_100": losses / 2}, OPTIONS
    )

    [finding] = report.findings
    assert "how" in finding.where and finding.queries == 200
    assert finding.scores["ndcg_at_10"] < finding.scores_elsewhere["ndcg_at_10"]
    assert finding.scores["recall_at_100"] == pytest.approx(1 - losses[::2].mean() / 2, abs=1e-3)
    assert "secret" not in report.model_dump_json()


def test_a_metric_of_rows_does_not_suit_queries() -> None:
    features = query_diagnostics.describe(["gold"], [["gold"]])
    with pytest.raises(ScoringError, match="MLTEAM_PRIMARY_METRIC"):
        query_diagnostics.diagnose(
            features, {"ndcg_at_10": np.zeros((1, 1))}, Options(metric="log_loss")
        )


# The critic.


def test_the_critic_is_told_how_queries_are_scored() -> None:
    of_queries = METHOD.model_copy(update={"primary_metric": "ndcg_at_10", "columns": []})
    prompt = critic.prompt(build().model_copy(update={"method": of_queries}))
    assert DIFF in prompt and "encode.py" in prompt and "cosine similarity" in prompt
    assert "predict.py" not in prompt.replace(DIFF, "")
    for leak in critic.Leak:
        assert f"- {leak}: " in prompt
    assert "encode.py" not in critic.prompt(build())
