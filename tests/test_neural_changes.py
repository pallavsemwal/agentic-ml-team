"""Changes to a fine-tune, what the engineer tries them on, and what agents may see. No database."""

import inspect
import json
from pathlib import Path
from typing import Any

import anthropic
import numpy as np
import openai
import pyarrow as pa
import pytest
from pydantic import TypeAdapter

from agentic_ml_team import (
    critic,
    encoding_setup,
    engineer,
    neural,
    neural_brief,
    neural_changes,
    neural_engineer,
    query_diagnostics,
)
from agentic_ml_team.diagnostics import Options
from agentic_ml_team.engineer import EngineerReply
from agentic_ml_team.neural import NeuralSettings
from agentic_ml_team.neural_changes import (
    NeuralChange,
    NeuralConfig,
    apply,
    must_read,
    needs_code,
    why_near,
)
from agentic_ml_team.neural_engineer import hide_texts, sample
from agentic_ml_team.proposer import NeuralProposerReply
from agentic_ml_team.scoring import ScoringError
from agentic_ml_team.store import ProposalRecord
from test_critic import DIFF, METHOD, build

BASE = NeuralConfig()
_ST = "sentence_transformers"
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


@pytest.mark.parametrize(
    "name", ["settings.json", "extra.py", "mlteam_neural_runner.py", "encode.py"]
)
def test_only_the_training_script_may_be_written(name: str) -> None:
    check = engineer.check_reply({"train.py": "x = 1\n"}, only=neural_engineer.CODE)
    file = {"name": name, "content": "x = 2\n"}
    given = {"summary": "s", "reason": "r", "missing": None, "files": [file]}
    with pytest.raises(ValueError, match=r"only train\.py$"):
        check(EngineerReply.model_validate(given))
    file["name"] = "train.py"
    check(EngineerReply.model_validate(given))


def test_settings_that_need_code_must_be_read_by_it() -> None:
    mined = apply(change("negatives"), BASE).settings
    assert must_read(BASE.settings, mined) == ["negatives", "negatives_per_query"]
    assert must_read(NeuralSettings().model_dump(), mined) == ["negatives", "negatives_per_query"]
    more = apply(change("negatives", per_query=8), NeuralConfig.model_validate(mined)).settings
    assert must_read(mined, more) == ["negatives_per_query"]
    assert must_read(mined, BASE.settings) == []  # Back to what the baseline does.
    assert must_read(BASE.settings, apply(change("epochs"), BASE).settings) == []
    code = '"""Reads negatives."""\n# negatives\nx = settings["loss"]\n'
    assert engineer.names_in(code) == {"loss"}


def test_another_number_for_code_that_reads_it_needs_no_agent(tmp_path: Path) -> None:
    """The agent could only hand back the same code, which is refused."""
    unused: Any = None
    task = neural_engineer.Embeddings(
        unused, unused, unused, tmp_path, tmp_path, unused, unused, unused
    )
    parent = apply(change("negatives"), BASE)

    def needed(made: NeuralChange, script: str) -> bool:
        draft = {
            "hypothesis": "h", "change": made.model_dump(), "competing_explanation": "c",
            "explanation_kind": "luck", "disproof": "d", "finding_ids": ["F1"],
        }  # fmt: skip
        record = ProposalRecord(draft=draft, config=apply(made, parent).model_dump())
        files = {"train.py": script, "settings.json": json.dumps(parent.settings)}
        return task.needs_agent(record, parent, files)

    reads = 'use(settings["negatives"], settings["negatives_per_query"])'
    assert not needed(change("negatives", per_query=8), reads)
    assert needed(change("negatives", per_query=8), "use(4)")
    assert needed(change("negatives", source="random"), reads)
    assert needed(change("other"), reads)
    assert not needed(change("epochs"), "use(4)")


# Scoring, which no candidate changes.


def test_the_prompts_say_that_scoring_is_fixed_and_training_is_free() -> None:
    built = " ".join(neural_brief.build_prompt({}, "", "", "", None).split())
    assert "max_tokens in settings.json is for training only" in built
    assert "encode.py is mlteam's own" in built
    assert "train.py must read each setting that the proposal changes" in built
    assert "in the same way in train.py and encode.py" not in built
    assert "- files: train.py, with its whole content" in built
    proposed = neural_brief.propose_prompt({}, "", "", 1, 2)
    assert "How texts are encoded for scoring is fixed" in proposed


def test_the_engineer_can_build_an_idea_in_words_without_asking() -> None:
    """It once refused one for a weight without a setting, a seed and a feature it did not know."""
    built = " ".join(neural_brief.build_prompt({}, "", "", "", None).split())
    assert "into train.py as named constants" in built
    assert "mlteam adds seed to settings.json when the job runs" in built
    assert "It is not for doubts or questions" in built
    for feature in query_diagnostics.describe(["gold"], [["gold"]]).column_names:
        assert f"{feature}: " in neural_brief.FEATURES
    # The words are those that the diagnosis counts.
    assert r're.findall(r"\w+", text.lower())' in inspect.getsource(query_diagnostics.describe)
    assert r're.findall(r"\w+", text.lower())' in neural_brief.FEATURES


def test_only_mlteams_encoder_is_scored() -> None:
    files = neural.baseline_files(NeuralSettings(max_tokens=128), seed=None)
    assert neural.encoder_problem(files) is None  # Training at another length is free.
    shorter = files["encode.py"].replace("MAX_TOKENS = 512", "MAX_TOKENS = 256")
    assert shorter != files["encode.py"]
    for other in (files | {"encode.py": shorter}, {"train.py": files["train.py"]}):
        assert "not the baseline's" in str(neural.encoder_problem(other))


SAVED: dict[str, Any] = {
    "modules.json": [
        {"idx": 0, "name": "0", "path": "", "type": f"{_ST}.base.modules.transformer.Transformer"},
        {
            "idx": 1, "name": "1", "path": "1_Pooling",
            "type": f"{_ST}.sentence_transformer.modules.pooling.Pooling",
        },
        {
            "idx": 2, "name": "2", "path": "2_Normalize",
            "type": f"{_ST}.base.modules.normalize.Normalize",
        },
    ],
    "1_Pooling/config.json": {
        "embedding_dimension": 384, "pooling_mode": "cls", "include_prompt": True,
    },
    "config_sentence_transformers.json": {
        "__version__": {"sentence_transformers": "6.3.0"}, "default_prompt_name": None,
        "model_type": "SentenceTransformer", "prompts": {"document": "", "query": ""},
        "similarity_fn_name": "cosine",
    },
}  # fmt: skip


@pytest.fixture
def saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """What saving a fine-tuned bge-small leaves, without its weights and its tokenizer."""
    monkeypatch.setattr(
        encoding_setup, "EXPECTED", {name: encoding_setup.EXPECTED[name] for name in SAVED}
    )
    for name, content in SAVED.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(json.dumps(content, indent=2), encoding="utf-8")
    return tmp_path


def test_a_model_saved_as_the_baseline_saves_it_passes(saved: Path) -> None:
    assert encoding_setup.setup_problem(saved) is None


@pytest.mark.parametrize(
    ("name", "changed"),
    [
        ("1_Pooling/config.json", {"pooling_mode": "mean"}),
        ("config_sentence_transformers.json", {"prompts": {"query": "Find: ", "document": ""}}),
        ("config_sentence_transformers.json", {"default_prompt_name": "query"}),
    ],
)
def test_a_model_with_another_scoring_setup_is_refused(
    saved: Path, name: str, changed: dict[str, Any]
) -> None:
    (saved / name).write_text(json.dumps(SAVED[name] | changed), encoding="utf-8")
    problem = encoding_setup.setup_problem(saved)
    assert problem is not None and f"from the baseline's: {name} is missing or differs" in problem


@pytest.mark.parametrize("content", [None, "[]", "{not json", "[" * 100_000])
def test_a_model_with_missing_or_broken_modules_is_refused(saved: Path, content: str) -> None:
    (saved / "modules.json").unlink()  # Without it, the library would pool in its own way.
    if content is not None:
        (saved / "modules.json").write_text(content, encoding="utf-8")
    assert "modules.json" in str(encoding_setup.setup_problem(saved))


def test_the_length_that_a_model_was_trained_at_may_differ() -> None:
    def tokenizer(**given: Any) -> str:
        content = {"model": {"vocab": {"gold": 1}}, "truncation": {"max_length": 256}} | given
        return encoding_setup.digest("tokenizer.json", json.dumps(content).encode())

    assert tokenizer() == tokenizer(truncation={"max_length": 128}) == tokenizer(truncation=None)
    assert tokenizer() != tokenizer(model={"vocab": {"gold": 2}})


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
