"""The API's replies to made-up records are those that the app's tests use, and that its types are
checked against. So a change of the API that the app does not know of fails here or there.

``RECORD_REPLIES=1 uv run pytest tests/test_ui_replies.py`` writes them anew.
"""

import json
import os
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine

import made_up
from made_up import NAME, NEW, OLD
from ui_client import get

REPLIES = Path(__file__).parents[1] / "frontend" / "src" / "test" / "replies"
PATHS = {
    "home": "/home",
    "dataset": f"/datasets/{NAME}",
    "history": f"/datasets/{NAME}/history",
    "dataset-notebook": f"/datasets/{NAME}/notebook?limit=8",
    "version": f"/datasets/{NAME}/versions/{made_up.HASH[:8]}",
    "run": f"/runs/{NEW}",
    "lead": f"/runs/{NEW}/rounds/1/nodes/lead",
    "propose": f"/runs/{NEW}/rounds/1/nodes/propose",
    "build": f"/runs/{NEW}/rounds/1/nodes/build",
    "critique": f"/runs/{NEW}/rounds/1/nodes/critique",
    "steps": f"/runs/{NEW}/tabs/steps",
    "agents": f"/runs/{NEW}/tabs/agents",
    "scores": f"/runs/{NEW}/tabs/scores",
    "groups": f"/runs/{NEW}/tabs/groups",
    "champions": f"/runs/{NEW}/tabs/champions",
    "folds": f"/runs/{NEW}/tabs/folds",
    "problems": f"/runs/{NEW}/tabs/problems",
    "notebook": f"/runs/{NEW}/tabs/notebook",
    "call": f"/runs/{NEW}/calls/{made_up.uid('new call lead')}",
    "log": f"/runs/{NEW}/log",
    "try": f"/runs/{NEW}/tries/P1",
    "try-refused": f"/runs/{NEW}/tries/P2",
    "try-bare": f"/runs/{NEW}/tries/P3",
    "try-failed": f"/runs/{NEW}/tries/P4",
    "try-older": f"/runs/{OLD}/tries/P4",
    "try-baseline": f"/runs/{NEW}/tries/baseline",
    "code": f"/runs/{NEW}/tries/P1/code",
    "code-none": f"/runs/{NEW}/tries/P2/code",
}


def numbered(reply: Any) -> Any:
    """Postgres goes on counting from test to test, so each such number is told by its order, and
    the last digits of a sum depend on the computer.
    """
    ids = sorted(set(_ids(reply)))

    def walk(part: Any) -> Any:
        if isinstance(part, dict):
            return {
                key: ids.index(value) + 1 if key == "id" and isinstance(value, int) else walk(value)
                for key, value in part.items()
            }
        if isinstance(part, list):
            return [walk(one) for one in part]
        return round(part, 9) if isinstance(part, float) else part

    return walk(reply)


def _ids(part: Any) -> list[int]:
    if isinstance(part, dict):
        own = [value for key, value in part.items() if key == "id" and isinstance(value, int)]
        return own + [found for value in part.values() for found in _ids(value)]
    return [found for one in part for found in _ids(one)] if isinstance(part, list) else []


@pytest.mark.slow
def test_the_replies_that_the_app_is_tested_with_are_those_of_the_api(db: Engine) -> None:
    made_up.write(db)
    found = {name: numbered(get(path)) for name, path in PATHS.items()}
    if os.environ.get("RECORD_REPLIES"):
        REPLIES.mkdir(parents=True, exist_ok=True)
        for name, one in found.items():
            text = json.dumps(one, indent=1, ensure_ascii=False) + "\n"
            (REPLIES / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")
    for name, one in found.items():
        kept = json.loads((REPLIES / f"{name}.json").read_text(encoding="utf-8"))
        assert one == kept, f"{name}: see the top of this file"
    assert {path.stem for path in REPLIES.glob("*.json")} == found.keys()
