"""What agents learn from, without a database: lessons, the recipe card, slices of the queries, the
diff check and how close two ideas are (#203).
"""

import json
import re
from uuid import UUID

import numpy as np
import pytest

from agentic_ml_team import diff_check, digest, engineer, lessons, near_repeats, recipe, slices
from agentic_ml_team.diff_check import Checked, Span
from agentic_ml_team.digest import Digest
from agentic_ml_team.neural_changes import NeuralConfig
from agentic_ml_team.slices import Limits, Prediction, Queries, Report, Slice

# Names of the datasets that there were campaigns on, and of their metrics' values.
DATASETS = re.compile(r"titanic|bank|adult|irony|[0-9a-f]{8}/P\d|\bP\d+\b", re.IGNORECASE)


# The same for every task.


def test_the_general_lessons_are_short_and_name_no_task() -> None:
    assert 1 <= len(lessons.LESSONS) <= 12
    assert all(len(lesson) <= 120 for lesson in lessons.LESSONS)
    assert not DATASETS.search(lessons.render()) and "FiQA" not in lessons.render()
    # Every task gets them, with a notebook or without one.
    for learned in (digest.for_proposer(None), digest.for_proposer(Digest("", ()))):
        assert lessons.render() in learned.text


CARD = recipe.read(recipe.EMBEDDINGS)


def test_every_line_of_the_recipe_card_has_an_id_and_a_source() -> None:
    assert list(CARD.lines) == [f"R{n}" for n in range(1, len(CARD.lines) + 1)]
    for line in CARD.lines.values():
        source = line.split("Source: ")[1]
        assert "https://arxiv.org/abs/" in source or "this project's own observation" in source
    assert not DATASETS.search(" ".join(CARD.lines.values()))


def test_the_card_starts_with_the_three_lines_and_marks_what_was_tuned_on_test_data() -> None:
    first, second, third = (CARD.lines[name] for name in ("R1", "R2", "R3"))
    assert "negative that scores close to the positive" in first
    assert "Tuned on test data" in first and "FiQA" in first and "2407.15831" in first
    assert "recall@100" in second and "forgets" in second
    assert "maximum length, pooling and normalization" in third


def test_the_card_says_that_it_is_a_draft_and_keeps_to_its_size() -> None:
    whole, names = CARD.render(8_000)
    assert CARD.draft and "draft" in whole
    assert names == tuple(CARD.lines) and "Left out" not in whole

    short, kept = CARD.render(1_500)
    assert len(short) <= 1_500 and 0 < len(kept) < len(names)
    assert short.endswith(f"(Left out for lack of room: {', '.join(names[len(kept) :])})")


def test_only_an_embedding_model_has_a_card() -> None:
    assert recipe.card_for(NeuralConfig().model_dump()) is not None
    assert recipe.card_for({"preset": "medium_quality"}) is None


# What a proposal must take from them.


def test_a_proposal_names_a_slice_and_cites_what_it_goes_by() -> None:
    facts = {"slices": [{"name": "long_queries"}]}
    learned = digest.for_proposer(
        Digest("The digest", ("aaaaaaaa/P1",)), CARD, Report(facts), recipe_characters=8_000
    )

    assert "R1" in learned.recipe and learned.slices == ("long_queries",)
    for cites in (["R1"], ["long_queries"], ["aaaaaaaa/P1"]):
        assert learned.problem("long_queries", "up", cites) is None
    assert "must name at least one" in str(learned.problem("long_queries", "up", []))
    assert "not there: R99" in str(learned.problem("long_queries", "up", ["R1", "R99"]))
    for name, direction in ((None, None), ("long_queries", None), ("another", "up")):
        assert "slice must be one of" in str(learned.problem(name, direction, ["R1"]))


def test_without_slices_or_a_notebook_nothing_is_asked() -> None:
    learned = digest.for_proposer(Digest("Nothing was tried", ()))
    assert learned.problem(None, None, []) is None
    assert "no slices" in str(learned.problem("long_queries", "up", []))


def test_the_error_for_no_citation_has_an_example_that_is_accepted() -> None:
    learned = digest.for_proposer(
        Digest("The digest", ("aaaaaaaa/P1",)),
        slices=Report({"slices": [{"name": "long_queries"}]}),
    )
    said = str(learned.problem("long_queries", "up", []))
    example = said.split("such as ")[1]
    assert learned.problem("long_queries", "up", [example]) is None
    # With slices, the whole set is no way around naming one.
    for name, direction in ((None, None), ("long_queries", "up")):
        assert (
            learned.problem(name, direction, [digest.WHOLE_SET], "It helps everywhere") is not None
        )


@pytest.mark.parametrize("found", [None, Report({"slices": []})], ids=["table", "all too small"])
def test_without_slices_a_proposal_cites_the_whole_set_and_says_why(found: Report | None) -> None:
    learned = digest.for_proposer(Digest("The digest", ("aaaaaaaa/P1",)), slices=found)

    assert learned.problem(None, None, ["whole_set"], "It helps everywhere") is None
    assert learned.problem(None, None, ["whole_set", "aaaaaaaa/P1"], "It helps") is None
    assert "whole_set_reason must say" in str(learned.problem(None, None, ["whole_set"]))
    assert 'cites ["whole_set"], with one line' in str(learned.problem(None, None, []))
    assert "not there: R1" in str(learned.problem(None, None, ["R1"]))
    # It is told of nothing that is not there.
    asked = learned.text[learned.text.index("- cites: ") :]
    assert '"whole_set"' in asked and "aaaaaaaa/P1" in asked
    assert "R1" not in asked and "a slice, by its name" not in asked


def test_the_rule_for_untested_ideas_is_the_campaigns() -> None:
    before, now = (
        digest.for_proposer(Digest("", ()), new_method=new).text for new in (False, True)
    )
    assert "A confounded or untested idea may come back as it was." in before
    assert "unless the rule for retry says otherwise" in now


# Slices.

LIMITS = Limits("ndcg_at_10", min_queries=10, share=0.25)


def test_slices_are_about_words_and_marked_passages() -> None:
    texts = ["What is the tax on gold", "Sell?", "the of"]
    passages = [["Gold is taxed"], ["Buying a house", "Selling"], ["The price of it"]]
    found = Queries.made_of(texts, passages, ("ndcg_at_10",))
    assert found.words.tolist() == [6, 1, 2]
    assert found.relevant.tolist() == [1, 2, 1]
    assert found.shares_a_word.tolist() == [True, False, False]


def picked(*chosen: range) -> list[Slice]:
    masks = [np.isin(np.arange(100), one) for one in chosen]
    return [Slice(f"s{n}", "what", mask) for n, mask in enumerate(masks)]


@pytest.mark.parametrize(
    ("chosen", "kept"),
    [
        ([range(9)], []),  # Too small.
        ([range(91)], []),  # The rest is too small.
        ([range(10)], ["s0"]),
        # Their difference is about 5 queries.
        ([range(30), range(35)], ["s0"]),
        ([range(30), range(20, 60)], ["s0", "s1"]),
    ],
)
def test_no_slice_gives_a_few_queries_away(chosen: list[range], kept: list[str]) -> None:
    usable, left = slices._usable(picked(*chosen), LIMITS)
    assert [one.name for one in usable] == kept
    assert sorted([*kept, *left]) == [f"s{n}" for n in range(len(chosen))]


@pytest.mark.parametrize(
    ("direction", "change", "held"),
    [("up", 0.01, True), ("up", -0.01, False), ("down", -0.01, True), ("down", 0.0, False)],
)
def test_a_prediction_holds_if_the_score_went_that_way(
    direction: slices.Direction, change: float, held: bool
) -> None:
    assert Prediction("long_queries", direction, change).held is held


# What the code changed.

BEFORE = "import torch\nLR = 1e-5\n\nfit(LR)\nsave()\n"
AFTER = "import torch\nLR = 2e-5\nLOSS = 1\n\nfit(LR)\n"


def test_changed_lines_are_those_of_the_new_file() -> None:
    # Two lines in place of one, and what was removed from the end.
    assert diff_check.changed_lines(BEFORE, AFTER) == [Span(2, 3), Span(5, 5)]
    assert diff_check.changed_lines(BEFORE, BEFORE) == []


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({"a.py": BEFORE}, {"a.py": AFTER}),
        ({"a.py": BEFORE}, {"a.py": BEFORE, "b.py": "X = 1\n"}),
        ({"a.py": "1\n2\n3\n4\n5\n6\n7\n8\n9\n"}, {"a.py": "0\n1\n2\n3\n4\n5\n6\n7\n9\n"}),
    ],
)
def test_the_code_from_before_comes_out_of_a_recorded_diff(
    before: dict[str, str], after: dict[str, str]
) -> None:
    found = digest.unapply(after, engineer.diff(before, after))
    assert {name: text.splitlines() for name, text in found.items()} == {
        name: text.splitlines() for name, text in before.items()
    }


def test_a_setting_that_the_proposal_does_not_name_is_flagged_by_code() -> None:
    def settings(**values: object) -> dict[str, str]:
        return {"settings.json": json.dumps(values, indent=2)}

    given = Checked(
        experiment_id=UUID(int=2), against=UUID(int=1), proposal="P1", hypothesis="h", change={},
        before=settings(epochs=1, batch=16),
        after=settings(epochs=3, batch=32, warmup=0.1, seed=0),
        settings_file="settings.json", allowed={"epochs"}, usual={"seed": 0},
    )  # fmt: skip

    assert diff_check.check_settings(given) == [
        {
            "file": "settings.json", "start_line": 3, "end_line": 3,
            "reason": "batch is 32, not 16, and the proposal does not say so",
        },
        {
            "file": "settings.json", "start_line": 4, "end_line": 4,
            "reason": "warmup is 0.1, not null, and the proposal does not say so",
        },
    ]  # fmt: skip


# How close two ideas are.


def test_similar_words_score_high_and_others_low() -> None:
    idea = "Mine hard negatives with BM25 and leave out those close to the positive"
    same, near, unlike = near_repeats.similarities(
        idea,
        [idea, "Leave out BM25 hard negatives that are close to a positive", "Train for 3 epochs"],
    )
    assert same == 1.0
    assert 0.36 <= near < 1 and unlike < 0.2
    assert near_repeats.similarities(idea, []) == []


def test_typed_changes_are_close_if_only_their_numbers_differ() -> None:
    warm = {"loss": "contrastive", "temperature": 0.05}
    assert near_repeats.same_but_for_numbers(warm, warm | {"temperature": 0.5})
    assert not near_repeats.same_but_for_numbers(warm, warm | {"loss": "margin"})
    assert not near_repeats.same_but_for_numbers(warm, {"epochs": 3})
