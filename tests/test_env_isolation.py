"""Tests never read the developer's settings: not ``.env``, nor the shell's variables and keys.

The first tests check that wherever the suite runs. The last one runs them again from a folder
with a made-up ``.env`` full of odd values, and with odd variables in the environment.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import SecretStr

from agentic_ml_team.config import Settings, load_settings
from agentic_ml_team.kaggle_data import KaggleSettings, load_kaggle_settings
from conftest import postgres_address

ROOT = Path(__file__).parent.parent
UNUSED = "postgresql://unused"

PRINT_SETTINGS = """
from agentic_ml_team.config import load_settings
from agentic_ml_team.kaggle_data import load_kaggle_settings
print(load_settings().model_dump_json())
print(load_kaggle_settings().model_dump_json())
"""

ODD = {
    "MLTEAM_DATABASE_URL": "postgresql+psycopg://odd:odd@127.0.0.1:1/odd",
    "MLTEAM_MLFLOW_URL": "http://127.0.0.1:1/odd",
    "MLTEAM_LEAD_MODEL": "openai:odd-model",
    "MLTEAM_MIN_GAIN": "0.77",
    "MLTEAM_CV_SEEDS": "7",
    "MLTEAM_BASELINE": "autogluon",
    "MLTEAM_RUNS_DIR": "odd-runs",
    "MLTEAM_DATA_DIR": "odd-data",
    "ANTHROPIC_API_KEY": "odd-key",
    "OPENAI_API_KEY": "odd-key",
    "KAGGLE_API_TOKEN": "odd-key",
}


@pytest.fixture
def expected(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """The defaults, as JSON, with the settings that every test gets."""
    monkeypatch.setenv("MLTEAM_DATABASE_URL", UNUSED)
    settings = Settings.model_construct(
        database_url=SecretStr(UNUSED), baseline="constant", worker_backend="docker"
    )
    defaults = [settings, KaggleSettings.model_construct()]
    return [json.loads(default.model_dump_json()) for default in defaults]


def test_settings_are_the_defaults(expected: list[object]) -> None:
    found = [load_settings().model_dump_json(), load_kaggle_settings().model_dump_json()]
    assert [json.loads(text) for text in found] == expected


def test_a_command_that_a_test_starts_gets_the_defaults(expected: list[object]) -> None:
    command = [sys.executable, "-c", PRINT_SETTINGS]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert [json.loads(line) for line in result.stdout.splitlines()] == expected


def test_the_address_of_the_server_comes_from_the_shell_or_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert postgres_address() is None
    (tmp_path / ".env").write_text("PORT=5433\nMLTEAM_DATABASE_URL=postgresql://file:${PORT}/x\n")
    assert postgres_address() == "postgresql://file:5433/x"
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql://shell/x")
    assert postgres_address() == "postgresql://shell/x"


@pytest.mark.parametrize("where", ["dotenv", "shell"])
def test_odd_settings_do_not_reach_the_tests(tmp_path: Path, where: str) -> None:
    env = {name: value for name, value in os.environ.items() if name not in ODD}
    if where == "dotenv":
        lines = [f"{name}={value}\n" for name, value in ODD.items()]
        (tmp_path / ".env").write_text("".join(lines), encoding="utf-8")
    else:
        env |= ODD
    options = ["-c", str(ROOT / "pyproject.toml"), "-n", "0", "-p", "no:cacheprovider"]
    command = [sys.executable, "-m", "pytest", *options, str(__file__), "-k", "defaults"]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout
    assert "2 passed" in result.stdout
