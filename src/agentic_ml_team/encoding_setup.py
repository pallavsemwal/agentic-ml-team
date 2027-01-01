"""What a trained embedding model brings along that decides how texts are encoded.

Scoring is the same for the baseline and every candidate (#187). ``encode.py`` is mlteam's own, and
it sets the instruction, the length and the precision. But it loads the folder that ``train.py``
left, which has more than weights: the pooling, prompts to put before texts, the modules that a text
goes through, and the tokenizer. An agent's ``train.py`` could save others. So after every fit this
compares them with what the start model's own setup looks like when it is saved.

The length that a model was trained at is saved too. It is left out, as ``encode.py`` overrules it
and training may use another.
"""

import hashlib
import json
from pathlib import Path

from agentic_ml_team.untrusted import is_plain_file, is_plain_folder

# The sha256 of each file's content without ``_FREE``, for bge-small-en-v1.5 as saved by the
# libraries of the neural base image. Other versions may write other content: the baseline's fits
# are checked too, so that would show at once.
EXPECTED = {
    "modules.json": "cc0ca13314c76e602989152a0df77145b17c777ec1563a45a3ec79f8eedb7aa5",
    "config_sentence_transformers.json": (
        "69c284c81f3a07ba9f21b6c09cc6a930a242dde8170f8baeb373c25d6b0a9a35"
    ),
    "sentence_bert_config.json": "4ef0448fba7c4787c0d054fc2a30bb3fc26237af09a642e0257d0acb788d0f9d",
    "1_Pooling/config.json": "85d81488eb7120b1bb2b3d1f17daedcd0083737200f8e5b5d93c9905026dff1b",
    "2_Normalize/config.json": "4412903d0d4248da37367f4d405409b429acdb3f6e18d4fe9fe29f9074e3f1b7",
    "tokenizer.json": "421c94a3c0441a2f384ed3d2f7309a44afe1611fb6234717bb860b64e2480f6d",
    "tokenizer_config.json": "1a666d2265b5f81f43053b6e79c64fc17aba3f84c5e632ef7c387b077edf1e58",
}
# What may differ: versions, where it was loaded from, and what ``encode.py`` sets itself.
_FREE = {
    "config_sentence_transformers.json": ("__version__",),
    "tokenizer.json": ("version", "truncation", "padding"),
    "tokenizer_config.json": ("model_max_length", "is_local", "local_files_only"),
}
_MAX_BYTES = 10_000_000


def digest(name: str, content: bytes) -> str:
    """The hash of a setup file without what may differ. Raises ValueError if it is not JSON."""
    found = json.loads(content)
    if isinstance(found, dict):
        found = {key: value for key, value in found.items() if key not in _FREE.get(name, ())}
    return hashlib.sha256(json.dumps(found, sort_keys=True).encode()).hexdigest()


def setup_problem(package: Path) -> str | None:
    """Why the model that training left would not be scored as the baseline is, or None."""
    other = [name for name, expected in EXPECTED.items() if _digest(package, name) != expected]
    if not other:
        return None
    return (
        f"left a model that would be encoded differently from the baseline's: {', '.join(other)} "
        "is missing or differs. Pooling, prompts, modules and the tokenizer are part of the "
        "scoring and must stay the start model's. Load it with SentenceTransformer and save it "
        "with save_pretrained, as the baseline does"
    )


def _digest(package: Path, name: str) -> str | None:
    path = package / name
    if not is_plain_folder(path.parent) or not is_plain_file(path):
        return None
    try:
        return digest(name, path.read_bytes()) if path.stat().st_size <= _MAX_BYTES else None
    except (OSError, ValueError, RecursionError):
        return None
