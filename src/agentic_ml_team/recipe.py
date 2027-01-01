"""Recipe cards: known good settings and pitfalls of a family of models, for the proposer (#203).

A card is a page of ``recipes/``, one for each family. Its numbered lines each have an ID, such as
R1, which a proposal can cite, and a source. Only a person changes a card, in a pull request.
Nothing about a dataset's campaigns belongs on it: those are in the dataset's notebook.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources

from agentic_ml_team import neural_changes

EMBEDDINGS = "embedding_fine_tuning"


@dataclass(frozen=True)
class Card:
    lines: dict[str, str]  # By ID, in order.
    draft: bool

    def render(self, characters: int) -> tuple[str, tuple[str, ...]]:
        """The card in at most so many characters, and the IDs of the lines that are in it."""
        head = "Recipe card for this family of models"
        head += " (a draft that nobody has reviewed yet):" if self.draft else ":"
        said, kept = [head], []
        # Room for the last line.
        room = characters - len(head) - 80
        for name, line in self.lines.items():
            shown = f"- {name}: {line}"
            if len(shown) + 1 > room:
                break
            said.append(shown)
            kept.append(name)
            room -= len(shown) + 1
        if left := [name for name in self.lines if name not in kept]:
            said.append(f"(Left out for lack of room: {', '.join(left)})")
        return "\n".join(said), tuple(kept)


def read(family: str) -> Card:
    page = resources.files("agentic_ml_team").joinpath("recipes", f"{family}.md")
    text = page.read_text(encoding="utf-8")
    lines = {
        found[1]: " ".join(found[2].split())
        for found in re.finditer(r"^- \*\*(R\d+)\*\* (.+?)(?=^- |\Z)", text, re.M | re.S)
    }
    return Card(lines, draft=re.search(r"^Status: draft\b", text, re.M) is not None)


def card_for(config: Mapping[str, object]) -> Card | None:
    """The card for a champion's configuration. None if its family has none."""
    return read(EMBEDDINGS) if neural_changes.is_neural(config) else None
